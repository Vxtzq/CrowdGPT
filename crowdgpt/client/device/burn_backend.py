"""Run the Rust Burn trainer as a backend of the normal CrowdGPT client.

The normal window keeps its login, dashboard and controls; selecting a `burn-*`
backend starts `crowdgpt-burn run` as a child process and translates its log
lines into the same events the PyTorch rounds emit.

An `rs-*` backend starts crowdgpt-rs (crowdgpt_rs/ in this repository) the
same way. It takes Burn's command line and prints Burn's log lines. The binary
is the one the signed release names (rs_release.py). In Flash mode it is the
default on a device where its check passed, and Burn everywhere else.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from crowdgpt.client.core import storage
from crowdgpt.client.device import rs_release
from crowdgpt.client.model import tokenizer

log = logging.getLogger("client")

BURN_KEYS = ("burn-cuda", "burn-rocm", "burn-vulkan", "burn-metal")
RS_KEYS = ("rs-cuda", "rs-rocm", "rs-metal")
NATIVE_KEYS = BURN_KEYS + RS_KEYS
_DEVICES = {
    "burn-cuda": "cuda",
    "burn-rocm": "rocm",
    "burn-vulkan": "vulkan",
    "burn-metal": "metal",
    "rs-cuda": "cuda",
    "rs-rocm": "rocm",
    "rs-metal": "metal",
}
_RUNTIMES = {
    "burn-cuda": "BURN-CUDA",
    "burn-rocm": "BURN-ROCM",
    "burn-vulkan": "BURN-VULKAN",
    "burn-metal": "BURN-METAL",
    "rs-cuda": "RS-CUDA",
    "rs-rocm": "RS-ROCM",
    "rs-metal": "RS-METAL",
}
_ROOT = Path(__file__).resolve().parents[3]


_TORCH_KEYS = ("cuda", "rocm", "mps", "xpu", "directml", "cpu")


def torch_available() -> bool:
    try:
        import torch
    except Exception:
        return False
    return getattr(torch, "__crowdgpt_stub__", False) is not True


def torch_stub_active() -> bool:
    mod = sys.modules.get("crowdgpt.client.core.torch_stub")
    return getattr(mod, "ACTIVE", False) is True


def is_burn_backend(name) -> bool:
    """Whether `name` trains in a native child process: Burn, or crowdgpt-rs on Burn's command line."""
    return str(name or "").strip().lower() in _DEVICES


def is_rs_backend(name) -> bool:
    return str(name or "").strip().lower() in RS_KEYS


def runtime_name(name) -> str:
    return _RUNTIMES.get(str(name or "").strip().lower(), "BURN")


def engine_name(name) -> str:
    return "crowdgpt-rs" if is_rs_backend(name) else "Burn"


def engine_bin(name):
    return find_rs_bin() if is_rs_backend(name) else find_burn_bin()


def missing_bin_message(name) -> str:
    if is_rs_backend(name):
        return "crowdgpt-rs binary not found; set CROWDGPT_RS_BIN to its path."
    return "Burn binary not found; reinstall with Flash or Everything, or set CROWDGPT_BURN_BIN."


def find_burn_bin():
    candidates = [
        os.environ.get("CROWDGPT_BURN_BIN", ""),
        str(_ROOT / "crowdgpt-burn"),
        str(_ROOT / "crowdgpt-burn.exe"),
        str(_ROOT / "crowdgpt_burn" / "target" / "release" / "crowdgpt-burn"),
        str(_ROOT / "crowdgpt_burn" / "target" / "debug" / "crowdgpt-burn"),
    ]
    for name in candidates:
        if name and Path(name).is_file():
            return str(Path(name))
    return shutil.which("crowdgpt-burn")


def find_rs_bin():
    for name in (os.environ.get("CROWDGPT_RS_BIN", ""), str(_ROOT / "crowdgpt-rs")):
        if name and Path(name).is_file():
            return str(Path(name))
    return shutil.which("crowdgpt-rs")


def _has_nvidia() -> bool:
    if Path("/dev/nvidia0").exists():
        return True
    if os.name == "nt":
        windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
        if (windir / "System32" / "nvcuda.dll").exists():
            return True
    return shutil.which("nvidia-smi") is not None


def _has_amd() -> bool:
    if Path("/dev/kfd").exists():
        return True
    try:
        for card in Path("/sys/class/drm").glob("card*/device/vendor"):
            if card.read_text().strip().lower() == "0x1002":
                return True
    except Exception:
        pass
    if os.name == "nt":
        windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
        return (windir / "System32" / "amdhip64.dll").exists()
    return False


def _gpu_vendors(probe):
    probe = probe or {}
    avail = probe.get("available") or {}
    names = " ".join(str(g.get("name", "")).lower() for g in probe.get("gpus") or [])
    has_nv = (
        bool(avail.get("cuda"))
        or any(k in names for k in ("nvidia", "geforce", "rtx", "quadro", "tesla"))
        or _has_nvidia()
    )
    has_amd = bool(avail.get("rocm")) or any(k in names for k in ("amd", "radeon", "ati ")) or _has_amd()
    return has_nv, has_amd


def available_backends(probe=None):
    """Burn and crowdgpt-rs entries for hwprobe's available dict, one set per installed binary.
    crowdgpt-rs runs on Linux and macOS only."""
    burn = bool(find_burn_bin())
    rs = not sys.platform.startswith("win") and bool(find_rs_bin())
    if not burn and not rs:
        return {}
    darwin = sys.platform == "darwin"
    has_nv, has_amd = (False, False) if darwin else _gpu_vendors(probe)
    out = {}
    if burn:
        out.update({k: False for k in BURN_KEYS})
        if darwin:
            out["burn-metal"] = True
        else:
            out["burn-vulkan"] = True
            out["burn-cuda"] = has_nv
            out["burn-rocm"] = has_amd
    if rs:
        out.update({"rs-cuda": has_nv, "rs-rocm": has_amd, "rs-metal": darwin})
    return out


def preferred_backend(avail=None):
    a = avail or available_backends()
    # Flash mode (no PyTorch): crowdgpt-rs on a device where its check passed, before Burn. With PyTorch,
    # crowdgpt-rs is picked by hand; it is the default only when no Burn backend can run.
    if not torch_available():
        exe = find_rs_bin() if any(a.get(k) for k in RS_KEYS) else None
        for key in ("rs-cuda", "rs-metal", "rs-rocm"):
            if a.get(key) and rs_release.check_passed(_DEVICES[key], exe):
                return key
    for key in ("burn-cuda", "burn-metal", "burn-rocm", "burn-vulkan", "rs-cuda", "rs-rocm", "rs-metal"):
        if a.get(key):
            return key
    return "burn-vulkan"


def with_available(avail=None, probe=None):
    """Copy of `avail` with Burn and crowdgpt-rs keys added for the binaries that are present.
    In a Flash/Burn-only install PyTorch is absent, so every PyTorch backend is marked unavailable."""
    if not torch_available():
        out = {k: False for k in _TORCH_KEYS}
    else:
        out = dict(avail or {"cpu": True})
    out.update(available_backends(probe))
    return out


def prepare_rs():
    """Fetch the signed crowdgpt-rs when needed and check it on this machine's devices. Blocks."""
    try:
        rs_release.prepare(find_rs_bin, available_backends)
    except Exception as e:
        log.warning(f"crowdgpt-rs: {e}")


def fetch_rs():
    """With PyTorch: fetch the signed crowdgpt-rs when needed, so it can be picked by hand. Blocks."""
    try:
        rs_release.ensure_binary()
    except Exception as e:
        log.warning(f"crowdgpt-rs: {e}")


def burn_only_probe():
    prepare_rs()
    avail = {k: False for k in _TORCH_KEYS}
    avail.update(available_backends())
    return {
        "available": avail,
        "gpus": [],
        "preferred": preferred_backend(avail),
        "bnb": False,
        "bnb8": False,
        "bf16": False,
        "cc": "",
        "warmed": False,
        "torch": "",
        "hip": "",
        "error": "torch not installed (Burn-only Flash install)",
    }


def decorate_probe(data):
    if not isinstance(data, dict):
        return data
    got = available_backends(data)
    if not torch_available():
        avail = {k: False for k in _TORCH_KEYS}
        avail.update(got)
        new = dict(data)
        new["available"] = avail
        new["preferred"] = preferred_backend(avail)
        return new
    if not got:
        return data
    new = dict(data)
    avail = dict(data.get("available") or {"cpu": True})
    avail.update(got)
    new["available"] = avail
    return new


def setup_device_state(backend_name):
    from crowdgpt.client.device import device_state

    device_state.train_backend = runtime_name(backend_name)
    device_state.train_device = None


class _LineParser:
    _STATUS_RE = re.compile(r"\[status\]\s+(\w+)")
    _TRAIN_RE = re.compile(r"\[train\]\s+step\s+(\d+)/(\d+)\s+loss=([0-9.]+)\s+tps=(\d+)\s+left=(-?[0-9.]+)m")
    _PROGRESS_RE = re.compile(r"\[progress\]\s+([0-9.]+)%\s+\(([0-9.]+)/([0-9.]+)\s+MB\)")
    _PREVIEW_RE = re.compile(r"\[preview\]\s+(\{.*\})")
    _ROUND_RE = re.compile(r"\bRound\s+(\d+)(?:/\d+)?\b")
    _ROUND_DONE_RE = re.compile(
        r"^(?:Round complete\. Next round in|Round failed \(\d+ in a row\)\. Retrying in)\s+(\d+)s\.\.\."
    )
    _UPLOAD_START_RE = re.compile(r"^Uploading\s+[0-9.]+\s+MB delta to server")
    _UPLOAD_DONE_PREFIXES = (
        "Submitted successfully!",
        "Not counted by server",
        "Upload failed:",
        "Round lost",
    )
    _HANDOVER_DISCARD_PREFIX = "Coordinator refused this client; delta discarded"
    _ACTIVE_STATUSES = ("downloading", "preparing", "training", "uploading")
    _TASK_START_PREFIXES = (
        "Checking weights on Hugging Face",
        "Downloading weights from coordinator",
        "[COHORT]",
        "Previous upload still in progress",
    )
    _LINE_RE = re.compile(r"^\d\d:\d\d:\d\d\s+\[(\w+)\]\s+(.*)$")

    def __init__(self, emit, model_version="v1.6", on_state_change=None):
        self.emit = emit
        self.model_version = model_version
        if model_version == "v1.7":
            tokenizer.start_v17_tokenizer_loader()
        self.round = 0
        self._lock = threading.Lock()
        self._on_state_change = on_state_change
        self.in_task = False
        self.delta_handover = False
        self.upload_queued = False
        self.upload_in_flight = False
        self.between_since = None
        self.between_wait = 0.0

    def _notify_state(self):
        if self._on_state_change is not None:
            self._on_state_change()

    def stop_after_ready(self, now=None, is_windows=None):
        """Whether Burn is at a safe round boundary to honour stop_after_event."""
        with self._lock:
            if self.in_task or self.delta_handover:
                return False
            if not self.upload_queued and not self.upload_in_flight:
                return True
            # On POSIX, SIGINT exits the between-rounds sleep without taking a new task
            # while Burn's uploader.finish(15s) gives the in-flight upload time to land.
            if is_windows is None:
                is_windows = os.name == "nt"
            if not is_windows and self.between_since is not None:
                now = time.monotonic() if now is None else now
                grace = max(0.0, self.between_wait - 1.5)
                if now - self.between_since >= grace:
                    return True
            return False

    def handle(self, line):
        m = self._LINE_RE.match(line)
        msg = m.group(2) if m else line
        m = self._STATUS_RE.search(msg)
        if m:
            st = m.group(1).lower()
            if st in ("waiting", "downloading", "preparing", "training", "uploading", "idle"):
                with self._lock:
                    if st in self._ACTIVE_STATUSES:
                        self.in_task = True
                        self.between_since = None
                        self.between_wait = 0.0
                        if st == "uploading":
                            # Stays set across hand_over's Status::Waiting until Round complete/failed.
                            self.delta_handover = True
                    else:
                        self.in_task = False
                        self.between_since = None
                        self.between_wait = 0.0
                self._notify_state()
                self.emit("status", st)
            return
        m = self._TRAIN_RE.search(msg)
        if m:
            step, target, loss, tps, left = m.groups()
            if self.round == 0:
                self.round = 1
            with self._lock:
                self.in_task = True
                self.between_since = None
                self.between_wait = 0.0
            self.emit(
                "stats",
                {
                    "step": int(step),
                    "target": int(target),
                    "loss": float(loss),
                    "tps": float(tps),
                    "time_left": float(left),
                    "round": self.round,
                },
            )
            return
        m = self._PROGRESS_RE.search(msg)
        if m:
            _pct, done, total = m.groups()
            self.emit(
                "overlay_progress",
                {
                    "done": float(done) * 1048576,
                    "total": float(total) * 1048576,
                },
            )
            return
        m = self._PREVIEW_RE.search(msg)
        if m:
            try:
                data = json.loads(m.group(1))
                cards = []
                for c in data.get("cards", []):
                    tid = int(c.get("target_id", 0))
                    pid = int(c.get("pred_id", 0))
                    cards.append(
                        {
                            **tokenizer.preview_text(c.get("context_ids", []), tid, pid, self.model_version),
                            "match": tid == pid,
                            "prob": c.get("prob", 0.0),
                            "target_id": tid,
                            "pred_id": pid,
                        }
                    )
                self.emit("model_preview", {"step": data.get("step", 0), "cards": cards})
            except Exception:
                pass
            return
        state_changed = False
        m = self._ROUND_DONE_RE.match(msg)
        if m:
            with self._lock:
                self.in_task = False
                if msg.startswith("Round complete."):
                    if self.delta_handover:
                        # Burn logs Round complete before tokio polls the spawned upload task.
                        self.delta_handover = False
                        self.upload_queued = True
                else:
                    # A later round failing never cancels a prior round's in-flight upload.
                    self.delta_handover = False
                self.between_since = time.monotonic()
                self.between_wait = float(m.group(1))
            state_changed = True
        elif self._UPLOAD_START_RE.match(msg):
            with self._lock:
                self.delta_handover = False
                self.upload_queued = False
                self.upload_in_flight = True
            state_changed = True
        elif msg.startswith(self._UPLOAD_DONE_PREFIXES):
            with self._lock:
                self.upload_in_flight = False
            state_changed = True
        elif msg.startswith(self._HANDOVER_DISCARD_PREFIX):
            with self._lock:
                self.delta_handover = False
            state_changed = True
        elif msg.startswith(self._TASK_START_PREFIXES):
            with self._lock:
                self.in_task = True
                self.between_since = None
                self.between_wait = 0.0
            state_changed = True
        m = self._ROUND_RE.search(msg)
        if m:
            self.round = int(m.group(1))
            with self._lock:
                self.between_since = None
                self.between_wait = 0.0
            state_changed = True
        if state_changed:
            self._notify_state()
        self.emit("log", msg)


def burn_layout(device, vram_gb=0.0):
    """CUDA uses head (max OOMs on 12 GB cards); other devices use the safe max planner."""
    return "head" if device == "cuda" else "max"


def run_session(
    backend_name, *, server, token=None, anon=False, max_rounds=0, vram_gb=0.0, stop_event, stop_after_event=None, emit
):
    """Run Burn, or crowdgpt-rs for an `rs-*` backend, until it exits or stopped. Returns its exit code."""
    engine = engine_name(backend_name)
    rs = is_rs_backend(backend_name)
    burn_bin = engine_bin(backend_name)
    if not burn_bin:
        emit("log", missing_bin_message(backend_name))
        return 3
    device = _DEVICES.get(str(backend_name or "").strip().lower(), "vulkan")
    layout = burn_layout(device, vram_gb)
    cmd = [
        burn_bin,
        "run",
        "--server",
        str(server or "").rstrip("/"),
        "--no-tui",
        "--device",
        device,
        "--layout",
        layout,
    ]
    if max_rounds:
        cmd += ["--rounds", str(int(max_rounds))]
    if vram_gb and float(vram_gb) > 0:
        cmd += ["--vram-gb", f"{float(vram_gb):g}"]
    # crowdgpt-rs also gets this venv's CUDA 12 NVRTC and cuBLAS, when the installer added them.
    env = rs_release.engine_env() if rs else os.environ.copy()
    if env.get("CROWDGPT_BURN_V17") == "1":
        # Older binaries must reject the option before requesting a v1.6 task.
        cmd += ["--v17"]
    # Rust already reads this variable. Keep the token out of argv and burn.log.
    if token and not anon:
        env["CROWDGPT_TOKEN"] = str(token)
    else:
        env.pop("CROWDGPT_TOKEN", None)
        cmd += ["--anon"]
    env.setdefault("CUBECL_WGPU_MAX_TASKS", "64")
    if rs:
        # The same device id and Hugging Face weight cache as the rest of the client.
        cmd += ["--state-dir", str(storage.CHECKPOINT_DIR)]
    burn_dir = storage.CHECKPOINT_DIR / ("crowdgpt-rs" if rs else "crowdgpt-burn")
    log_path = burn_dir / ("rs.log" if rs else "burn.log")
    log_file = None
    try:
        burn_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "w", encoding="utf-8", buffering=1)  # noqa: SIM115 - closed in finally
        log_file.write("$ " + " ".join(cmd) + "\n")
    except Exception:
        log_file = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=(os.name != "nt"),
        )
    except Exception as exc:
        if log_file is not None:
            log_file.close()
        emit("log", f"Could not start {engine}: {exc}")
        return 3
    emit("status", "waiting")

    watch_wake = threading.Event()
    done = threading.Event()
    stopped_by_user = threading.Event()
    parser = _LineParser(emit, "v1.7" if "--v17" in cmd else "v1.6", on_state_change=watch_wake.set)

    def _stop_proc(reason):
        stopped_by_user.set()
        emit("log", reason)
        try:
            if os.name == "nt":
                proc.terminate()
            else:
                proc.send_signal(signal.SIGINT)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _watch():
        while not done.is_set() and proc.poll() is None:
            watch_wake.clear()
            immediate = stop_event is not None and stop_event.is_set()
            deferred = stop_after_event is not None and stop_after_event.is_set() and parser.stop_after_ready()
            if immediate or deferred:
                _stop_proc(
                    f"Stopping {engine} at the next safe step..."
                    if immediate
                    else f"Stopping {engine} after the current task..."
                )
                return
            watch_wake.wait(0.05)

    watcher = threading.Thread(target=_watch, daemon=True, name="burn-stop-watch")
    watcher.start()
    recent = []
    try:
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            if log_file is not None:
                try:
                    log_file.write(line + "\n")
                except Exception:
                    pass
            recent.append(line)
            if len(recent) > 40:
                del recent[:-30]
            parser.handle(line)
    finally:
        rc = proc.wait()
        done.set()
        watch_wake.set()
        watcher.join(timeout=1.0)
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass
    if rc not in (0, 2) and not (stop_event is not None and stop_event.is_set()) and not stopped_by_user.is_set():
        text = "\n".join(recent).lower()
        oom = any(k in text for k in ("out of device memory", "out of memory", "cuda_error_out_of_memory", "bad_alloc"))
        if oom:
            emit("log", f"{engine} ran out of VRAM. Full log: {log_path}")
        else:
            detail = next((l for l in reversed(recent) if "panicked" in l or "Error" in l), "")
            extra = f": {detail[:180]}" if detail else ""
            emit("log", f"{engine} exited with code {rc}{extra} (log: {log_path})")
    return rc
