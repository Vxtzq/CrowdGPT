"""Shared harness for end-to-end golden-path tests.

Provides helpers that install the client into an isolated temporary HOME via
`installer.InstallerAPI`, build seeded tiny model weights and a token shard once per test class,
start a local `FakeCoordinator`, and run or spawn the installed client as a real child process.
"""

from __future__ import annotations

import atexit
import importlib.util
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO), str(REPO / "tests"), str(REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import offline_round

from support import fake_coordinator

# Probe without importing torch/numpy C-extensions into the parent pytest worker (some test
# files also load `stub_client`, which temporarily replaces `sys.modules['torch']`).
FULL_STACK = all(importlib.util.find_spec(pkg) is not None for pkg in ("numpy", "requests", "safetensors", "torch"))

TINY_OVERRIDES = dict(offline_round.TINY)
FAST_STEPS = 4

_WEIGHTS_CACHE_DIR: Path | None = None
_WEIGHTS_CACHE: dict[str, tuple[Path, str, int]] | None = None


def _cached_tiny_weights() -> dict[str, tuple[Path, str, int]]:
    """Build seeded tiny weights once per worker process for fast reuse across E2E tests."""
    global _WEIGHTS_CACHE_DIR, _WEIGHTS_CACHE
    if _WEIGHTS_CACHE is not None and all(p.is_file() for p, _, _ in _WEIGHTS_CACHE.values()):
        return _WEIGHTS_CACHE

    cache_root = Path(tempfile.mkdtemp(prefix="crowdgpt-gp-weights-cache-"))
    _WEIGHTS_CACHE_DIR = cache_root
    atexit.register(shutil.rmtree, cache_root, ignore_errors=True)

    data_dir = cache_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    seed_home = cache_root / "seed-home"
    seed_home.mkdir(parents=True, exist_ok=True)
    seed_app = install_into_temp_home(seed_home)

    env = offline_round._child_env(os.environ)
    code, lines = offline_round._child("_weights", seed_app, TINY_OVERRIDES, str(data_dir), env=env, timeout=180)
    if code != 0:
        raise RuntimeError("failed to build tiny weights:\n" + "\n".join(lines[-30:]))

    built: dict[str, tuple[Path, str, int]] = {}
    for role in ("model", "engram"):
        p = data_dir / f"{role}_bf16.safetensors"
        built[role] = (p, fake_coordinator.sha256_file(p), p.stat().st_size)
    _WEIGHTS_CACHE = built
    return built


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fresh_stub_client(test_case):
    """Load an isolated stubbed client copy and schedule its cleanup."""
    from support.stub_client import _load_client

    mod, tmp = _load_client()
    test_case.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    return mod


def make_args(client_mod, **overrides):
    """Build a parsed CLI Namespace from `client.arguments.parse_args()` with overrides."""
    with mock.patch.object(sys, "argv", ["client.py"]):
        args = client_mod.arguments.parse_args()
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def install_into_temp_home(temp_home: Path) -> Path:
    """Install CrowdGPT into `temp_home/.local/share/crowdgpt` using `installer.InstallerAPI`."""
    import installer

    app_dir = temp_home / ".local" / "share" / "crowdgpt"
    api = installer.InstallerAPI(
        repo_dir=str(REPO),
        backend_override="cpu",
        launch=False,
        integrate=True,
        headless=True,
        standalone=False,
        mode="full",
        lang="en",
    )
    api.os_name = "Linux"
    api.arch = "x86_64"
    api._app_dir = lambda: app_dir
    api.installed_app_dir = app_dir
    api.installed_venv_py = Path(sys.executable)
    app_dir.mkdir(parents=True, exist_ok=True)

    with (
        mock.patch.object(Path, "home", return_value=temp_home),
        mock.patch.object(installer, "run_capture", return_value=(1, "")),
    ):
        for name in ("client.py", "client.html", "uninstall.py", "burn_gui.py"):
            src = REPO / name
            if src.is_file():
                (app_dir / name).write_bytes(src.read_bytes())
        shutil.copytree(REPO / "crowdgpt", app_dir / "crowdgpt", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (app_dir / ".installed-version").write_text("version: 4.99\nmode:   full\n", encoding="utf-8")
        api._install_linux_integration()
    return app_dir


def build_tiny_artifacts(work_dir: Path, steps: int = FAST_STEPS, seed: int = 1234):
    """Generate seeded tiny weights and a token shard once for reuse across golden-path runs."""
    spec = importlib.util.spec_from_file_location("_gp_config", REPO / "crowdgpt" / "client" / "core" / "config.py")
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    offline_round.apply_overrides(cfg, TINY_OVERRIDES)

    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    weights = {}
    for role, (src_path, sha, size) in _cached_tiny_weights().items():
        dst_path = data_dir / src_path.name
        shutil.copy2(src_path, dst_path)
        weights[role] = (dst_path, sha, size)

    tokens_per_sample = cfg.MAX_SEQ_LEN + 1
    windows = max(64, steps * 2 * 2)
    shard = data_dir / "chunk_0000.bin"
    offline_round._write_shard(shard, windows, tokens_per_sample, cfg.VOCAB_SIZE, seed)

    geometry = (cfg.EXPECTED_MODEL_SIZE, cfg.ENG_NUM_BUCKETS, cfg.DIM)
    return cfg, weights, shard, geometry


def make_task_and_files(
    cfg,
    weights,
    shard,
    geometry,
    *,
    steps: int = FAST_STEPS,
    seed: int = 1234,
    codec: str = "sparse",
    autocast: str = "fp32",
):
    files = {f"/datasets/{offline_round.SHARD_REPO}/resolve/main/chunks/chunk_0000.bin": shard}
    weight_files = {}
    for role, (path, sha, size) in weights.items():
        url_path = f"/{cfg.HF_MODEL_REPO_ID}/resolve/{offline_round.REVISION}/{role}_bf16.safetensors"
        files[url_path] = path
        weight_files[role] = {
            "path": f"{role}_bf16.safetensors",
            "url_path": url_path,
            "sha256": sha,
            "size": size,
            "dtype": "bf16",
            "layout": "flat",
            "tensorKey": "weights",
        }
    task = {
        "taskId": f"round_1_gp_{seed}_{steps}",
        "currentRound": 1,
        "globalStep": 0,
        "createdAt": offline_round.CREATED_AT,
        "weightFormat": "bf16",
        "modelSize": geometry[0],
        "engramParams": geometry[1] * geometry[2],
        "modelConfig": dict(cfg.MODEL_CONFIG),
        "crossCheck": {
            "enabled": True,
            "cohortSize": 1,
            "cohortPosition": 1,
            "targetSeed": seed,
            "targetLocalSteps": steps,
            "targetBatchSize": 2,
            "targetAccumSteps": 2,
            "targetAutocast": autocast,
            "targetOptimizer": "adamw_fp32",
            "targetLr": 1e-4,
            "targetWarmupSteps": 2,
            "targetDeltaCodec": "sparse" if codec == "sparse" else "off",
            **({"targetSparseFrac": 0.03125} if codec == "sparse" else {}),
        },
        "datasetConfig": {
            "repoId": offline_round.SHARD_REPO,
            "chunkIdx": 0,
            "epoch": 0,
            "subChunkSize": 10 * 1024 * 1024,
            "tokenBytes": 4,
            "tokensPerSample": cfg.MAX_SEQ_LEN + 1,
            "totalChunks": 1,
        },
        "shardConfig": {"shardId": "offline", "slot": 0, "total": 1},
        "roundConfig": {"maxHours": 3.0, "targetDurationHours": 3.0},
        "weights": {
            "source": "huggingface",
            "format": "bf16",
            "repo": cfg.HF_MODEL_REPO_ID,
            "revision": offline_round.REVISION,
            "step": 0,
            "files": weight_files,
        },
    }
    return task, files, weight_files


def start_coordinator(
    cfg,
    weights,
    shard,
    geometry,
    *,
    scenario="ok",
    steps=FAST_STEPS,
    auth=None,
    codec: str = "sparse",
    autocast: str = "fp32",
):
    task, files, weight_files = make_task_and_files(
        cfg, weights, shard, geometry, steps=steps, codec=codec, autocast=autocast
    )
    coord = fake_coordinator.FakeCoordinator(
        task, files, geometry, scenario=scenario, revision=offline_round.REVISION, auth=auth
    )
    url = coord.start()
    for info in weight_files.values():
        info["url"] = url + info.pop("url_path")
    return coord


def run_installed_client(app_dir: Path, cli_args: list[str], *, env_extra=None, overrides=None, timeout=180):
    """Run the installed client to completion in a child process."""
    ov = dict(TINY_OVERRIDES)
    if overrides:
        ov.update(overrides)
    env = offline_round._child_env(os.environ, env_extra)
    return offline_round._child("_client", app_dir, ov, *cli_args, env=env, timeout=timeout)


def spawn_installed_client(app_dir: Path, cli_args: list[str], *, env_extra=None, overrides=None):
    """Spawn a live child running the installed client, returning `(Popen, line_queue)`."""
    ov = dict(TINY_OVERRIDES)
    if overrides:
        ov.update(overrides)
    env = offline_round._child_env(os.environ, env_extra)
    cmd = [
        sys.executable,
        "-u",
        str(REPO / "scripts" / "offline_round.py"),
        "_client",
        str(app_dir),
        json.dumps(ov),
        *cli_args,
    ]
    proc = subprocess.Popen(
        cmd,
        env=env,
        cwd=str(app_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lines: queue.Queue[str] = queue.Queue()

    def pump():
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line.rstrip("\n"))

    threading.Thread(target=pump, daemon=True).start()
    return proc, lines


def wait_for_training(test_case, proc, lines, coord, timeout=120):
    """Block until the spawned client enters active training."""
    seen = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            line = lines.get(timeout=0.25)
            seen.append(line)
            if ("[train]" in line or "Training started" in line or "[COHORT]" in line) and (
                "[train]" in line or coord.heartbeat_event.is_set()
            ):
                return seen
        except queue.Empty:
            if coord.heartbeat_event.is_set() and any("[COHORT]" in ln or "Preparing model" in ln for ln in seen):
                return seen
            test_case.assertIsNone(proc.poll(), "client exited before training started:\n" + "\n".join(seen[-30:]))
    test_case.fail("client never entered training loop:\n" + "\n".join(seen[-30:]))
