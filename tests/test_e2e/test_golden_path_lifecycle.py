"""Full end-to-end golden path: install -> launch -> login/anon -> log on/off -> train -> SIGTERM/SIGKILL.

Installs CrowdGPT into an isolated temporary HOME via `installer.InstallerAPI`, then launches the
installed client in real child processes against a local `FakeCoordinator` (zero external network):

  * Happy paths: logged-in + file logging ON (secret redaction verified), anonymous + file logging OFF,
    register-then-train, HF weight failure -> inline coordinator fallback, direct submit 503 -> chunked
    async upload, multi-round with matchmaking wait + transient 401 proxy hiccup, --dry-run.
  * Failure paths: wrong credentials (exit 2), saved session for wrong server (exit 2), corrupt session
    file (exit 2), coordinator refusal 403 (exit 7), update-required 426 (exit 7), upload rejected 422.
  * Signal & recovery paths (POSIX): graceful SIGTERM mid-training (exit 0), graceful SIGINT mid-training
    (exit 0), graceful SIGTERM during an in-flight upload (drains upload cleanly -> exit 0), double
    SIGTERM immediate force-exit (130), and hard SIGKILL mid-training followed by clean recovery on
    restart in the exact same install directory.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts"))

import offline_round
from support import fake_coordinator

import installer

try:
    import numpy as np
    import requests as _requests
    import safetensors  # noqa: F401 - availability probe
    import torch  # noqa: F401 - availability probe

    _FULL_STACK = True
except (ImportError, OSError):  # pragma: no cover - stub CI job has no torch/numpy/requests
    np = None
    _requests = None
    _FULL_STACK = False


# Smallest model geometry that runs complete forward/backward/SPK2 steps in ~1-2s on CPU.
TINY_OVERRIDES = dict(offline_round.TINY)
FAST_STEPS = 8


def _install_into_temp_home(temp_home: Path) -> Path:
    """Install CrowdGPT into `temp_home/.local/share/crowdgpt` using `installer.InstallerAPI`."""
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

    # Copy client.py, client.html, crowdgpt/, docs/, uninstall.py cleanly via installer helpers.
    with (
        mock.patch.object(Path, "home", return_value=temp_home),
        mock.patch.object(installer, "run_capture", return_value=(1, "")),
    ):
        # Copy only the runtime payload needed by the installed client (fast, skips .venv/tests/docs assets).
        for name in ("client.py", "client.html", "uninstall.py", "burn_gui.py"):
            src = REPO / name
            if src.is_file():
                (app_dir / name).write_bytes(src.read_bytes())
        import shutil

        shutil.copytree(REPO / "crowdgpt", app_dir / "crowdgpt", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (app_dir / ".installed-version").write_text("version: 4.99\nmode:   full\n", encoding="utf-8")
        api._install_linux_integration()
    return app_dir


def _build_tiny_artifacts(work_dir: Path, steps: int = FAST_STEPS, seed: int = 1234):
    """Generate seeded tiny weights and a token shard once for reuse across golden-path scenarios."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_gp_config", REPO / "crowdgpt" / "client" / "core" / "config.py")
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    offline_round.apply_overrides(cfg, TINY_OVERRIDES)

    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    seed_home = work_dir / "seed-home"
    seed_home.mkdir(parents=True, exist_ok=True)
    seed_app = _install_into_temp_home(seed_home)

    env = offline_round._child_env(os.environ)
    code, lines = offline_round._child("_weights", seed_app, TINY_OVERRIDES, str(data_dir), env=env, timeout=180)
    if code != 0:
        raise RuntimeError("failed to build tiny weights:\n" + "\n".join(lines[-30:]))

    weights = {}
    for role in ("model", "engram"):
        p = data_dir / f"{role}_bf16.safetensors"
        weights[role] = (p, fake_coordinator.sha256_file(p), p.stat().st_size)

    tokens_per_sample = cfg.MAX_SEQ_LEN + 1
    windows = max(64, steps * 2 * 2)
    shard = data_dir / "chunk_0000.bin"
    offline_round._write_shard(shard, windows, tokens_per_sample, cfg.VOCAB_SIZE, seed)

    geometry = (cfg.EXPECTED_MODEL_SIZE, cfg.ENG_NUM_BUCKETS, cfg.DIM)
    return cfg, weights, shard, geometry


def _make_task_and_files(
    cfg, weights, shard, geometry, *, steps: int = FAST_STEPS, seed: int = 1234, codec: str = "sparse"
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
            "targetAccumSteps": 4,
            "targetAutocast": "fp32",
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


def _start_coordinator(cfg, weights, shard, geometry, *, scenario="ok", steps=FAST_STEPS, auth=None):
    task, files, weight_files = _make_task_and_files(cfg, weights, shard, geometry, steps=steps)
    coord = fake_coordinator.FakeCoordinator(
        task, files, geometry, scenario=scenario, revision=offline_round.REVISION, auth=auth
    )
    url = coord.start()
    for info in weight_files.values():
        info["url"] = url + info.pop("url_path")
    return coord


def _run_installed_client(app_dir: Path, cli_args: list[str], *, env_extra=None, overrides=None, timeout=180):
    """Run the installed client in a real child process via `scripts/offline_round.py _client`."""
    ov = dict(TINY_OVERRIDES)
    if overrides:
        ov.update(overrides)
    env = offline_round._child_env(os.environ, env_extra)
    return offline_round._child("_client", app_dir, ov, *cli_args, env=env, timeout=timeout)


def _spawn_installed_client(app_dir: Path, cli_args: list[str], *, env_extra=None, overrides=None):
    """Spawn an interactive child running the installed client, returning `(Popen, line_queue)`."""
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


@unittest.skipUnless(_FULL_STACK, "needs torch, numpy, safetensors, and requests")
class TestGoldenPathTrainingAndFailures(unittest.TestCase):
    """End-to-end combinations of install + auth + logging + training (happy & failure modes)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="crowdgpt-gp-matrix-")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.cfg, cls.weights, cls.shard, cls.geometry = _build_tiny_artifacts(cls.root)

        scenarios = {
            "logged_in_logged": cls._run_logged_in_logged,
            "anon_nolog": cls._run_anon_nolog,
            "register_then_train": cls._run_register_then_train,
            "hf_fallback": cls._run_hf_fallback,
            "submit_503_chunked": cls._run_submit_503_chunked,
            "multi_round_wait": cls._run_multi_round_wait,
            "auth_hiccup": cls._run_auth_hiccup,
            "refused_403": cls._run_refused_403,
            "update_426": cls._run_update_426,
            "submit_422": cls._run_submit_422,
            "auth_failure_cases": cls._run_auth_failure_cases,
            "dry_run_cases": cls._run_dry_run_cases,
        }
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = {name: pool.submit(fn) for name, fn in scenarios.items()}
            cls.out = {name: f.result() for name, f in futs.items()}

    @classmethod
    def _fresh_install(cls, name: str) -> tuple[Path, Path]:
        home = cls.root / f"home-{name}"
        home.mkdir(parents=True, exist_ok=True)
        return home, _install_into_temp_home(home)

    @classmethod
    def _run_logged_in_logged(cls):
        home, app = cls._fresh_install("logged-in")
        auth = {
            "users": {"alice": {"password": "password123", "email": "a@example.com", "token": "tok_secret_alice"}},
            "require_auth": True,
        }
        coord = _start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, auth=auth)
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "1"}
            rc_login, login_lines = _run_installed_client(
                app, ["--login", "--server", coord.url, "--user", "alice", "--password", "password123"], env_extra=env
            )
            rc_run, run_lines = _run_installed_client(
                app,
                [
                    "--headless",
                    "--no-update",
                    "--no-tui",
                    "--no-tokenizer",
                    "--rounds",
                    "1",
                    "--backend",
                    "cpu",
                    "--server",
                    coord.url,
                ],
                env_extra=env,
            )
            log_file = app / "logs" / "client.log"
            log_text = log_file.read_text(encoding="utf-8") if log_file.is_file() else ""
            log_mode = (log_file.stat().st_mode & 0o777) if log_file.is_file() else None
            return {
                "rc_login": rc_login,
                "login_lines": login_lines,
                "rc_run": rc_run,
                "run_lines": run_lines,
                "submissions": list(coord.submissions),
                "problems": list(coord.problems),
                "auth_headers": list(coord.auth_headers),
                "log_exists": log_file.is_file(),
                "log_text": log_text,
                "log_mode": log_mode,
                "token_file_exists": (app / "checkpoints" / "auth_token.json").is_file(),
            }
        finally:
            coord.stop()

    @classmethod
    def _run_anon_nolog(cls):
        home, app = cls._fresh_install("anon-nolog")
        coord = _start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry)
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            rc, lines = _run_installed_client(
                app,
                [
                    "--headless",
                    "--anon",
                    "--no-update",
                    "--no-tui",
                    "--no-tokenizer",
                    "--rounds",
                    "1",
                    "--backend",
                    "cpu",
                    "--server",
                    coord.url,
                ],
                env_extra=env,
            )
            return {
                "rc": rc,
                "lines": lines,
                "submissions": list(coord.submissions),
                "problems": list(coord.problems),
                "auth_headers": list(coord.auth_headers),
                "log_exists": (app / "logs" / "client.log").exists(),
            }
        finally:
            coord.stop()

    @classmethod
    def _run_register_then_train(cls):
        home, app = cls._fresh_install("register-train")
        auth = {"users": {}, "require_auth": True}
        coord = _start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, auth=auth)
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "1"}
            rc_reg, reg_lines = _run_installed_client(
                app,
                [
                    "--register",
                    "--server",
                    coord.url,
                    "--user",
                    "newvol",
                    "--email",
                    "newvol@example.com",
                    "--password",
                    "strongpass1",
                ],
                env_extra=env,
            )
            rc_run, run_lines = _run_installed_client(
                app,
                [
                    "--headless",
                    "--no-update",
                    "--no-tui",
                    "--no-tokenizer",
                    "--rounds",
                    "1",
                    "--backend",
                    "cpu",
                    "--server",
                    coord.url,
                ],
                env_extra=env,
            )
            return {
                "rc_reg": rc_reg,
                "reg_lines": reg_lines,
                "rc_run": rc_run,
                "run_lines": run_lines,
                "submissions": list(coord.submissions),
                "problems": list(coord.problems),
            }
        finally:
            coord.stop()

    @classmethod
    def _run_hf_fallback(cls):
        home, app = cls._fresh_install("hf-fallback")
        coord = _start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, scenario="hf-fallback")
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            rc, lines = _run_installed_client(
                app,
                [
                    "--headless",
                    "--anon",
                    "--no-update",
                    "--no-tui",
                    "--no-tokenizer",
                    "--rounds",
                    "1",
                    "--backend",
                    "cpu",
                    "--server",
                    coord.url,
                ],
                env_extra=env,
            )
            return {
                "rc": rc,
                "lines": lines,
                "submissions": list(coord.submissions),
                "problems": list(coord.problems),
            }
        finally:
            coord.stop()

    @classmethod
    def _run_submit_503_chunked(cls):
        home, app = cls._fresh_install("submit-503")
        coord = _start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, scenario="submit-503")
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            rc, lines = _run_installed_client(
                app,
                [
                    "--headless",
                    "--anon",
                    "--no-update",
                    "--no-tui",
                    "--no-tokenizer",
                    "--rounds",
                    "1",
                    "--backend",
                    "cpu",
                    "--server",
                    coord.url,
                ],
                env_extra=env,
                overrides={"UPLOAD_CHUNK_BYTES": 256 * 1024},
            )
            return {
                "rc": rc,
                "lines": lines,
                "submissions": list(coord.submissions),
                "problems": list(coord.problems),
                "paths": coord.paths(),
            }
        finally:
            coord.stop()

    @classmethod
    def _run_multi_round_wait(cls):
        home, app = cls._fresh_install("multi-wait")
        coord = _start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, scenario="wait-header")
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            rc, lines = _run_installed_client(
                app,
                [
                    "--headless",
                    "--anon",
                    "--no-update",
                    "--no-tui",
                    "--no-tokenizer",
                    "--rounds",
                    "2",
                    "--backend",
                    "cpu",
                    "--server",
                    coord.url,
                ],
                env_extra=env,
            )
            return {
                "rc": rc,
                "lines": lines,
                "submissions": list(coord.submissions),
                "problems": list(coord.problems),
            }
        finally:
            coord.stop()

    @classmethod
    def _run_auth_hiccup(cls):
        home, app = cls._fresh_install("auth-hiccup")
        auth = {
            "users": {"alice": {"password": "password123", "email": "a@e.com", "token": "tok_hiccup"}},
            "require_auth": True,
        }
        coord = _start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, scenario="auth-hiccup", auth=auth)
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            _run_installed_client(
                app, ["--login", "--server", coord.url, "--user", "alice", "--password", "password123"], env_extra=env
            )
            rc, lines = _run_installed_client(
                app,
                [
                    "--headless",
                    "--no-update",
                    "--no-tui",
                    "--no-tokenizer",
                    "--rounds",
                    "1",
                    "--backend",
                    "cpu",
                    "--server",
                    coord.url,
                ],
                env_extra=env,
            )
            return {
                "rc": rc,
                "lines": lines,
                "submissions": list(coord.submissions),
                "token_preserved": (app / "checkpoints" / "auth_token.json").is_file(),
                "paths": coord.paths(),
            }
        finally:
            coord.stop()

    @classmethod
    def _run_refused_403(cls):
        home, app = cls._fresh_install("refused-403")
        coord = _start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, scenario="refused")
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            rc, lines = _run_installed_client(
                app,
                [
                    "--headless",
                    "--anon",
                    "--no-update",
                    "--no-tui",
                    "--no-tokenizer",
                    "--rounds",
                    "1",
                    "--backend",
                    "cpu",
                    "--server",
                    coord.url,
                ],
                env_extra=env,
            )
            return {"rc": rc, "lines": lines, "submissions": list(coord.submissions)}
        finally:
            coord.stop()

    @classmethod
    def _run_update_426(cls):
        home, app = cls._fresh_install("update-426")
        coord = _start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, scenario="update-required")
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            rc, lines = _run_installed_client(
                app,
                [
                    "--headless",
                    "--anon",
                    "--no-update",
                    "--no-tui",
                    "--no-tokenizer",
                    "--rounds",
                    "1",
                    "--backend",
                    "cpu",
                    "--server",
                    coord.url,
                ],
                env_extra=env,
            )
            return {"rc": rc, "lines": lines, "submissions": list(coord.submissions)}
        finally:
            coord.stop()

    @classmethod
    def _run_submit_422(cls):
        home, app = cls._fresh_install("submit-422")
        coord = _start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, scenario="submit-422")
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            rc, lines = _run_installed_client(
                app,
                [
                    "--headless",
                    "--anon",
                    "--no-update",
                    "--no-tui",
                    "--no-tokenizer",
                    "--rounds",
                    "1",
                    "--backend",
                    "cpu",
                    "--server",
                    coord.url,
                ],
                env_extra=env,
            )
            return {"rc": rc, "lines": lines, "submissions": list(coord.submissions), "requests": list(coord.requests)}
        finally:
            coord.stop()

    @classmethod
    def _run_auth_failure_cases(cls):
        home, app = cls._fresh_install("auth-fails")
        auth = {
            "users": {"alice": {"password": "password123", "email": "a@e.com", "token": "tok_a"}},
            "require_auth": True,
        }
        coord = _start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, auth=auth)
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            base = [
                "--headless",
                "--no-update",
                "--no-tui",
                "--no-tokenizer",
                "--rounds",
                "1",
                "--backend",
                "cpu",
                "--server",
                coord.url,
            ]
            # 1) No --anon, no saved session -> exit 2
            rc_no_auth, _ = _run_installed_client(app, base, env_extra=env)
            # 2) Wrong password inline -> exit 2
            rc_bad_pw, _ = _run_installed_client(app, [*base, "--user", "alice", "--password", "wrong"], env_extra=env)
            # 3) --login with wrong password -> exit 1
            rc_cli_bad_pw, _ = _run_installed_client(
                app, ["--login", "--server", coord.url, "--user", "alice", "--password", "wrong"], env_extra=env
            )
            # 4) Saved session for a DIFFERENT server -> exit 2, never leaked to coord
            ckpt = app / "checkpoints"
            ckpt.mkdir(parents=True, exist_ok=True)
            (ckpt / "auth_token.json").write_text(
                json.dumps({"token": "tok_other_srv", "username": "alice", "server": "http://127.0.0.1:1"}),
                encoding="utf-8",
            )
            rc_wrong_srv, _ = _run_installed_client(app, base, env_extra=env)
            # 5) Corrupt JSON in auth_token.json -> exit 2
            (ckpt / "auth_token.json").write_text("{corrupt", encoding="utf-8")
            rc_corrupt, _ = _run_installed_client(app, base, env_extra=env)
            return {
                "rc_no_auth": rc_no_auth,
                "rc_bad_pw": rc_bad_pw,
                "rc_cli_bad_pw": rc_cli_bad_pw,
                "rc_wrong_srv": rc_wrong_srv,
                "rc_corrupt": rc_corrupt,
                "fl_auth_headers": list(coord.auth_headers),
            }
        finally:
            coord.stop()

    @classmethod
    def _run_dry_run_cases(cls):
        home, app = cls._fresh_install("dry-run")
        c_ok = _start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, scenario="ok")
        c_ref = _start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, scenario="refused")
        try:
            rc_ok, _ = _run_installed_client(
                app,
                [
                    "--headless",
                    "--anon",
                    "--no-update",
                    "--no-tui",
                    "--no-tokenizer",
                    "--dry-run",
                    "--backend",
                    "cpu",
                    "--server",
                    c_ok.url,
                ],
                env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": c_ok.url, "CROWDGPT_LOG_FILE": "0"},
            )
            rc_ref, _ = _run_installed_client(
                app,
                [
                    "--headless",
                    "--anon",
                    "--no-update",
                    "--no-tui",
                    "--no-tokenizer",
                    "--dry-run",
                    "--backend",
                    "cpu",
                    "--server",
                    c_ref.url,
                ],
                env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": c_ref.url, "CROWDGPT_LOG_FILE": "0"},
            )
            return {"rc_ok": rc_ok, "rc_ref": rc_ref, "ok_subs": len(c_ok.submissions)}
        finally:
            c_ok.stop()
            c_ref.stop()

    def test_logged_in_with_file_logging_completes_round_and_redacts_token(self):
        r = self.out["logged_in_logged"]
        self.assertEqual(r["rc_login"], 0, "\n".join(r["login_lines"][-20:]))
        self.assertEqual(r["rc_run"], 0, "\n".join(r["run_lines"][-30:]))
        self.assertEqual(r["problems"], [])
        self.assertEqual(len(r["submissions"]), 1)
        self.assertEqual(r["submissions"][0]["problems"], [])
        # Every /fl/* call carried the saved Bearer token.
        self.assertTrue(r["auth_headers"])
        self.assertTrue(all(h == "Bearer tok_secret_alice" for _, _, h in r["auth_headers"]))
        # Log file exists, is private (0o600 on POSIX), has client banner, and never leaks the token.
        self.assertTrue(r["log_exists"])
        self.assertIn("[client] v", r["log_text"])
        self.assertNotIn("tok_secret_alice", r["log_text"])
        if os.name != "nt":
            self.assertEqual(r["log_mode"], 0o600)

    def test_anonymous_with_file_logging_off_completes_round_without_log_file(self):
        r = self.out["anon_nolog"]
        self.assertEqual(r["rc"], 0, "\n".join(r["lines"][-30:]))
        self.assertEqual(r["problems"], [])
        self.assertEqual(len(r["submissions"]), 1)
        self.assertEqual(r["submissions"][0]["problems"], [])
        self.assertTrue(all(h is None for _, _, h in r["auth_headers"]))
        self.assertFalse(r["log_exists"])

    def test_register_then_train_uses_newly_created_session(self):
        r = self.out["register_then_train"]
        self.assertEqual(r["rc_reg"], 0, "\n".join(r["reg_lines"][-20:]))
        self.assertEqual(r["rc_run"], 0, "\n".join(r["run_lines"][-30:]))
        self.assertEqual(r["problems"], [])
        self.assertEqual(len(r["submissions"]), 1)
        self.assertEqual(r["submissions"][0]["problems"], [])

    def test_hf_failure_falls_back_to_coordinator_inline_weights(self):
        r = self.out["hf_fallback"]
        self.assertEqual(r["rc"], 0, "\n".join(r["lines"][-30:]))
        self.assertEqual(r["problems"], [])
        self.assertEqual(len(r["submissions"]), 1)
        self.assertEqual(r["submissions"][0]["problems"], [])
        self.assertTrue(any("Falling back to coordinator weight stream" in ln for ln in r["lines"]))

    def test_direct_submit_503_falls_back_to_chunked_async_upload(self):
        r = self.out["submit_503_chunked"]
        self.assertEqual(r["rc"], 0, "\n".join(r["lines"][-30:]))
        self.assertEqual(r["problems"], [])
        self.assertEqual(len(r["submissions"]), 1)
        sub = r["submissions"][0]
        self.assertTrue(sub["via"].startswith("chunked"))
        self.assertEqual((sub["finalize"], sub["collected"]), ("async", True))
        self.assertIn("GET /fl/submit/status", r["paths"])

    def test_multi_round_recovers_from_wait_header_and_trains_both_rounds(self):
        r = self.out["multi_round_wait"]
        self.assertEqual(r["rc"], 0, "\n".join(r["lines"][-30:]))
        self.assertEqual(r["problems"], [])
        self.assertEqual(len(r["submissions"]), 2)
        self.assertTrue(all(s["problems"] == [] for s in r["submissions"]))

    def test_transient_401_proxy_hiccup_keeps_session_and_completes_round(self):
        r = self.out["auth_hiccup"]
        self.assertEqual(r["rc"], 0, "\n".join(r["lines"][-30:]))
        self.assertEqual(len(r["submissions"]), 1)
        self.assertTrue(r["token_preserved"])
        self.assertIn("GET /auth/me", r["paths"])

    def test_refused_403_and_update_426_exit_7_without_training(self):
        self.assertEqual((self.out["refused_403"]["rc"], self.out["refused_403"]["submissions"]), (7, []))
        self.assertEqual((self.out["update_426"]["rc"], self.out["update_426"]["submissions"]), (7, []))

    def test_upload_rejected_422_does_not_hang_or_crash(self):
        r = self.out["submit_422"]
        self.assertEqual(r["rc"], 0, "\n".join(r["lines"][-30:]))
        self.assertEqual(r["submissions"], [])
        self.assertTrue(any(m == "POST" and p == "/fl/submit" and st == 422 for m, p, st in r["requests"]))

    def test_auth_failure_combinations_exit_cleanly_without_leaking_tokens(self):
        r = self.out["auth_failure_cases"]
        self.assertEqual(r["rc_no_auth"], 2)
        self.assertEqual(r["rc_bad_pw"], 2)
        self.assertEqual(r["rc_cli_bad_pw"], 1)
        self.assertEqual(r["rc_wrong_srv"], 2)
        self.assertEqual(r["rc_corrupt"], 2)
        self.assertEqual(r["fl_auth_headers"], [])

    def test_dry_run_fetches_metadata_without_training(self):
        r = self.out["dry_run_cases"]
        self.assertEqual((r["rc_ok"], r["rc_ref"], r["ok_subs"]), (0, 7, 0))


@unittest.skipUnless(_FULL_STACK and os.name != "nt", "needs torch/numpy/requests and POSIX signals")
class TestGoldenPathSignalsAndRecovery(unittest.TestCase):
    """Graceful SIGTERM/SIGINT, upload drain on SIGTERM, double SIGTERM (130), and SIGKILL + recovery."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="crowdgpt-gp-signals-")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.cfg, cls.weights, cls.shard, cls.geometry = _build_tiny_artifacts(cls.root, steps=600)

    def _fresh_install(self, name: str) -> tuple[Path, Path]:
        home = self.root / f"sig-{name}"
        home.mkdir(parents=True, exist_ok=True)
        return home, _install_into_temp_home(home)

    def _wait_for_training(self, proc, lines, coord, timeout=120):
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
                self.assertIsNone(proc.poll(), "client exited before training started:\n" + "\n".join(seen[-30:]))
        self.fail("client never entered training loop:\n" + "\n".join(seen[-30:]))

    def test_sigterm_gracefully_stops_active_training_with_exit_0(self):
        home, app = self._fresh_install("sigterm")
        coord = _start_coordinator(self.cfg, self.weights, self.shard, self.geometry, steps=2000)
        self.addCleanup(coord.stop)
        proc, lines = _spawn_installed_client(
            app,
            [
                "--headless",
                "--anon",
                "--no-update",
                "--no-tui",
                "--no-tokenizer",
                "--rounds",
                "1",
                "--backend",
                "cpu",
                "--server",
                coord.url,
            ],
            env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "1"},
        )
        self.addCleanup(lambda: proc.poll() is None and proc.kill())

        self._wait_for_training(proc, lines, coord)
        proc.send_signal(signal.SIGTERM)
        code = proc.wait(timeout=30)

        self.assertEqual(code, 0)
        self.assertEqual(coord.submissions, [])
        self.assertTrue((app / "logs" / "client.log").is_file())

    def test_sigint_gracefully_stops_active_training_with_exit_0(self):
        home, app = self._fresh_install("sigint")
        coord = _start_coordinator(self.cfg, self.weights, self.shard, self.geometry, steps=2000)
        self.addCleanup(coord.stop)
        proc, lines = _spawn_installed_client(
            app,
            [
                "--headless",
                "--anon",
                "--no-update",
                "--no-tui",
                "--no-tokenizer",
                "--rounds",
                "1",
                "--backend",
                "cpu",
                "--server",
                coord.url,
            ],
            env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"},
        )
        self.addCleanup(lambda: proc.poll() is None and proc.kill())

        self._wait_for_training(proc, lines, coord)
        proc.send_signal(signal.SIGINT)
        code = proc.wait(timeout=30)

        self.assertEqual(code, 0)
        self.assertEqual(coord.submissions, [])

    def test_sigterm_during_inflight_upload_waits_for_upload_then_exits_0(self):
        home, app = self._fresh_install("sigterm-upload")
        coord = _start_coordinator(
            self.cfg, self.weights, self.shard, self.geometry, scenario="slow-submit", steps=FAST_STEPS
        )
        self.addCleanup(coord.stop)
        proc, _lines = _spawn_installed_client(
            app,
            [
                "--headless",
                "--anon",
                "--no-update",
                "--no-tui",
                "--no-tokenizer",
                "--rounds",
                "2",
                "--backend",
                "cpu",
                "--server",
                coord.url,
            ],
            env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"},
        )
        self.addCleanup(lambda: proc.poll() is None and proc.kill())

        self.assertTrue(coord.submit_started.wait(timeout=120), "upload never reached coordinator")
        # Request graceful stop WHILE the round 1 upload is in flight.
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.3)
        self.assertIsNone(proc.poll(), "client exited before in-flight upload drained")
        coord.submit_release.set()

        code = proc.wait(timeout=30)
        self.assertEqual(code, 0)
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_double_sigterm_during_stalled_upload_force_exits_130(self):
        home, app = self._fresh_install("double-sigterm")
        coord = _start_coordinator(
            self.cfg, self.weights, self.shard, self.geometry, scenario="slow-submit", steps=FAST_STEPS
        )
        self.addCleanup(coord.stop)
        self.addCleanup(coord.submit_release.set)
        proc, _lines = _spawn_installed_client(
            app,
            [
                "--headless",
                "--anon",
                "--no-update",
                "--no-tui",
                "--no-tokenizer",
                "--rounds",
                "1",
                "--backend",
                "cpu",
                "--server",
                coord.url,
            ],
            env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"},
        )
        self.addCleanup(lambda: proc.poll() is None and proc.kill())

        self.assertTrue(coord.submit_started.wait(timeout=120), "upload never reached coordinator")
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.4)
        proc.send_signal(signal.SIGTERM)
        code = proc.wait(timeout=10)
        self.assertEqual(code, 130)

    def test_sigkill_mid_training_and_clean_restart_recovery_in_same_install(self):
        home, app = self._fresh_install("sigkill-recover")
        auth = {
            "users": {"alice": {"password": "password123", "email": "a@e.com", "token": "tok_recover"}},
            "require_auth": True,
        }
        coord_long = _start_coordinator(self.cfg, self.weights, self.shard, self.geometry, steps=2000, auth=auth)
        self.addCleanup(coord_long.stop)
        env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord_long.url, "CROWDGPT_LOG_FILE": "1"}

        # 1) Login once so saved session exists in the install dir.
        rc_login, _ = _run_installed_client(
            app, ["--login", "--server", coord_long.url, "--user", "alice", "--password", "password123"], env_extra=env
        )
        self.assertEqual(rc_login, 0)

        # 2) Start training and hard-kill with SIGKILL mid-round.
        proc, lines = _spawn_installed_client(
            app,
            [
                "--headless",
                "--no-update",
                "--no-tui",
                "--no-tokenizer",
                "--rounds",
                "1",
                "--backend",
                "cpu",
                "--server",
                coord_long.url,
            ],
            env_extra=env,
        )
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        self._wait_for_training(proc, lines, coord_long)
        proc.send_signal(signal.SIGKILL)
        kill_code = proc.wait(timeout=10)
        self.assertEqual(kill_code, -signal.SIGKILL)
        self.assertEqual(coord_long.submissions, [])

        # 3) Relaunch in the EXACT same install directory against a short task on the same coordinator URL
        #    (swap task steps in-place so the saved session's server URL matches!).
        coord_long.task["crossCheck"]["targetLocalSteps"] = FAST_STEPS
        coord_long.task["taskId"] = "round_2_after_sigkill"
        rc_recover, rec_lines = _run_installed_client(
            app,
            [
                "--headless",
                "--no-update",
                "--no-tui",
                "--no-tokenizer",
                "--rounds",
                "1",
                "--backend",
                "cpu",
                "--server",
                coord_long.url,
            ],
            env_extra=env,
        )
        self.assertEqual(rc_recover, 0, "\n".join(rec_lines[-30:]))
        self.assertEqual(len(coord_long.submissions), 1)
        self.assertEqual(coord_long.submissions[0]["problems"], [])
        log_text = (app / "logs" / "client.log").read_text(encoding="utf-8")
        self.assertIn("[client] v", log_text)
        self.assertNotIn("tok_recover", log_text)


if __name__ == "__main__":
    unittest.main()
