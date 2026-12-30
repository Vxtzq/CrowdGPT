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

from collections import deque
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from crowdgpt.client.core import device_id, launcher, storage, training_opts
from crowdgpt.client.device import gpu_pin, rs_release, v2_release
from crowdgpt.client.model import tokenizer
from crowdgpt.client.transfer import hf_cache

log = logging.getLogger("client")

BURN_KEYS = ("burn-cuda", "burn-rocm", "burn-vulkan", "burn-metal")
RS_KEYS = ("rs-cuda", "rs-rocm", "rs-metal")
V2_KEYS = ("v2-cuda", "v2-rocm", "v2-vulkan", "v2-metal")
NATIVE_KEYS = BURN_KEYS + RS_KEYS + V2_KEYS
_DEVICES = {
    "burn-cuda": "cuda",
    "burn-rocm": "rocm",
    "burn-vulkan": "vulkan",
    "burn-metal": "metal",
    "rs-cuda": "cuda",
    "rs-rocm": "rocm",
    "rs-metal": "metal",
    "v2-cuda": "cuda",
    "v2-rocm": "rocm",
    "v2-vulkan": "vulkan",
    "v2-metal": "metal",
}
_RUNTIMES = {
    "burn-cuda": "BURN-CUDA",
    "burn-rocm": "BURN-ROCM",
    "burn-vulkan": "BURN-VULKAN",
    "burn-metal": "BURN-METAL",
    "rs-cuda": "RS-CUDA",
    "rs-rocm": "RS-ROCM",
    "rs-metal": "RS-METAL",
    "v2-cuda": "V2-CUDA",
    "v2-rocm": "V2-ROCM",
    "v2-vulkan": "V2-VULKAN",
    "v2-metal": "V2-METAL",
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


def is_v2_backend(name) -> bool:
    return str(name or "").strip().lower() in V2_KEYS


def runtime_name(name) -> str:
    return _RUNTIMES.get(str(name or "").strip().lower(), "BURN")


def engine_name(name) -> str:
    if is_v2_backend(name):
        return "CrowdGPT v2"
    return "crowdgpt-rs" if is_rs_backend(name) else "Burn"


def engine_bin(name):
    if is_v2_backend(name):
        return find_v2_bin(name)
    return find_rs_bin() if is_rs_backend(name) else find_burn_bin()


def missing_bin_message(name) -> str:
    if is_v2_backend(name):
        return ("CrowdGPT v2 binary not found; enable 'CrowdGPT v2 Rust Engine' in Settings "
                "to download the verified binary, or set CROWDGPT_V2_BIN to its path.")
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


def find_v2_bin(backend_name=None):
    return v2_release.find_v2_bin(backend_name, base=_ROOT)


def _v2_env_forced() -> bool:
    return any(
        os.environ.get(v)
        for v in (
            "CROWDGPT_V2_BIN",
            "CROWDGPT_V2_CUDA_BIN",
            "CROWDGPT_V2_VULKAN_BIN",
            "CROWDGPT_V2_ROCM_BIN",
            "CROWDGPT_V2_METAL_BIN",
        )
    )


def v2_optin_active() -> bool:
    return training_opts.effective_v2_engine() or _v2_env_forced()


def v2_cache_fingerprint() -> str:
    if not v2_optin_active():
        return "v2-off"
    parts = [find_v2_bin(k) or "" for k in V2_KEYS]
    return "v2-on|" + "|".join(parts)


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
    has_nv = bool(avail.get("cuda")) or any(
        k in names for k in ("nvidia", "geforce", "rtx", "quadro", "tesla")
    ) or _has_nvidia()
    has_amd = bool(avail.get("rocm")) or any(
        k in names for k in ("amd", "radeon", "ati ")
    ) or _has_amd()
    return has_nv, has_amd


def available_backends(probe=None):
    """Burn, crowdgpt-rs, and opt-in CrowdGPT v2 entries for hwprobe's available dict.
    crowdgpt-rs runs on Linux and macOS only; CrowdGPT v2 runs on Windows, Linux, and macOS
    only when explicitly opted in via Settings or CROWDGPT_V2_ENGINE / CROWDGPT_V2_BIN."""
    burn = bool(find_burn_bin())
    rs = not sys.platform.startswith("win") and bool(find_rs_bin())
    v2_on = v2_optin_active()
    darwin = sys.platform == "darwin"
    v2_bins = {}
    if v2_on:
        if darwin:
            v2_bins["v2-metal"] = bool(find_v2_bin("v2-metal"))
        else:
            v2_bins["v2-cuda"] = bool(find_v2_bin("v2-cuda"))
            v2_bins["v2-vulkan"] = bool(find_v2_bin("v2-vulkan"))
            v2_bins["v2-rocm"] = bool(find_v2_bin("v2-rocm"))
    has_v2 = any(v2_bins.values())
    if not burn and not rs and not has_v2:
        return {}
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
    if has_v2:
        out.update({k: False for k in V2_KEYS})
        if darwin:
            out["v2-metal"] = bool(v2_bins.get("v2-metal"))
        else:
            out["v2-cuda"] = bool(has_nv and v2_bins.get("v2-cuda"))
            out["v2-vulkan"] = bool(v2_bins.get("v2-vulkan"))
            out["v2-rocm"] = bool(has_amd and v2_bins.get("v2-rocm"))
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
    for key in ("burn-cuda", "burn-metal", "burn-rocm", "burn-vulkan",
                "rs-cuda", "rs-rocm", "rs-metal",
                "v2-cuda", "v2-metal", "v2-rocm", "v2-vulkan"):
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


def prepare_v2(probe=None, emit=None):
    """Opt-in: download & verify CrowdGPT v2 binaries for this machine's GPUs. Blocks."""
    if not v2_optin_active():
        return []
    darwin = sys.platform == "darwin"
    has_nv, has_amd = (False, False) if darwin else _gpu_vendors(probe)
    try:
        return v2_release.prepare(has_nv, has_amd, darwin, emit=emit)
    except Exception as e:
        log.warning(f"CrowdGPT v2: {e}")
        return []


def burn_only_probe():
    prepare_rs()
    avail = {k: False for k in _TORCH_KEYS}
    avail.update(available_backends())
    return {
        "available": avail, "gpus": [], "preferred": preferred_backend(avail),
        "bnb": False, "bnb8": False, "bf16": False, "cc": "", "warmed": False,
        "torch": "", "hip": "", "error": "torch not installed (Burn-only Flash install)",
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


class _LineParser:
    _STATUS_RE = re.compile(r"\[status\]\s+(\w+)")
    _TRAIN_RE = re.compile(
        r"\[train\]\s+step\s+(\d+)/(\d+)\s+loss=([0-9.]+)\s+tps=(\d+)\s+left=(-?[0-9.]+)m")
    _PROGRESS_RE = re.compile(r"\[progress\]\s+([0-9.]+)%\s+\(([0-9.]+)/([0-9.]+)\s+MB\)")
    _PREVIEW_RE = re.compile(r"\[preview\]\s+(\{.*\})")
    _TASK_RE = re.compile(r"\[task\]\s+(\{.*\})")
    _TASK_END_RE = re.compile(r"\[task_end\]\s+(\{.*\})")
    _COHORT_CHUNK_RE = re.compile(r"\[COHORT\]\s+chunk\s+(\d+):\s+.*?\bfor\s+(\d+)\s+steps\b")
    _COHORT_STEPS_RE = re.compile(r"\[COHORT\]\s+ENABLED:.*?\bsteps=(\d+)\b")
    _ROUND_RE = re.compile(r"\bRound\s+(\d+)(?:/\d+)?\b")
    _ROUND_DONE_RE = re.compile(
        r"^(?:Round complete\. Next round in|Round failed \(\d+ in a row\)\. Retrying in)\s+(\d+)s\.\.\.")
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

    def __init__(self, emit, model_version="v1.6", on_state_change=None,
                 emit_synthetic_tasks=False, on_training_start=None, loss_window=8):
        self.emit = emit
        self.model_version = model_version
        if model_version == "v1.7":
            tokenizer.start_v17_tokenizer_loader()
        self.round = 0
        self._lock = threading.Lock()
        self._on_state_change = on_state_change
        self._on_training_start = on_training_start
        self.in_task = False
        self.delta_handover = False
        self.upload_queued = False
        self.upload_in_flight = False
        self.between_since = None
        self.between_wait = 0.0
        self._emit_synthetic_tasks = bool(emit_synthetic_tasks)
        self._synth_seq = 0
        self._task_open = False
        self._explicit_task = False
        self._current_task_id = None
        self._upload_task_ids = []
        self._pending_chunk = None
        self._pending_steps = None
        self._loss_window = deque(maxlen=max(1, int(loss_window)))
        self._last_train_step = 0

    def _reset_loss_window(self):
        self._loss_window.clear()
        self._last_train_step = 0

    def _maybe_start_synthetic_task(self, *, steps=None):
        if not self._emit_synthetic_tasks or self._task_open:
            return
        self._synth_seq += 1
        tid = f"native-r{self.round or self._synth_seq}-{self._synth_seq}"
        self._current_task_id = tid
        self._task_open = True
        self._explicit_task = False
        self.emit("task", {
            "taskId": tid,
            "pool": None,
            "chunk": self._pending_chunk,
            "steps": steps if steps is not None else self._pending_steps,
            "round": self.round or None,
            "epoch": None,
            "poolSize": None,
            "peers": None,
        })
        self._pending_chunk = None
        self._pending_steps = None

    def _emit_synthetic_task_end(self, msg):
        if not self._emit_synthetic_tasks:
            return
        tid = None
        if self._upload_task_ids:
            tid = self._upload_task_ids.pop(0)
        elif self._task_open and not self._explicit_task:
            tid = self._current_task_id
            self._task_open = False
            self._current_task_id = None
        if not tid:
            return
        if msg.startswith("Submitted successfully!"):
            res, detail = "submitted", ""
        elif msg.startswith("Not counted by server"):
            res, detail = "not_counted", msg
        else:
            res, detail = "lost", msg
        self.emit("task_end", {"taskId": tid, "result": res, "detail": detail[:160]})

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
                is_windows = (os.name == "nt")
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
                if st == "training":
                    self._maybe_start_synthetic_task()
                    if self._on_training_start is not None:
                        try:
                            self._on_training_start()
                        except Exception:
                            pass
                elif st == "uploading":
                    if self._task_open and not self._explicit_task and self._current_task_id:
                        self._upload_task_ids.append(self._current_task_id)
                        self._task_open = False
                        self._current_task_id = None
                elif st in ("waiting", "idle", "downloading", "preparing"):
                    self._reset_loss_window()
                    if st in ("waiting", "idle"):
                        self._task_open = False
                        self._explicit_task = False
                        self._current_task_id = None
                        self._pending_chunk = None
                        self._pending_steps = None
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
                self.emit('status', st)
            return
        m = self._TRAIN_RE.search(msg)
        if m:
            step, target, loss, tps, left = m.groups()
            step_i = int(step)
            if self.round == 0:
                self.round = 1
            if step_i <= self._last_train_step:
                self._reset_loss_window()
            self._last_train_step = step_i
            raw_loss = float(loss)
            if math.isfinite(raw_loss):
                self._loss_window.append(raw_loss)
            smooth_loss = (
                sum(self._loss_window) / len(self._loss_window)
                if self._loss_window else raw_loss
            )
            self._maybe_start_synthetic_task(steps=int(target))
            with self._lock:
                self.in_task = True
                self.between_since = None
                self.between_wait = 0.0
            self.emit('stats', {
                'step': step_i, 'target': int(target), 'loss': smooth_loss,
                'tps': float(tps), 'time_left': float(left), 'round': self.round,
            })
            return
        m = self._PROGRESS_RE.search(msg)
        if m:
            _pct, done, total = m.groups()
            self.emit('overlay_progress', {
                'done': float(done) * 1048576,
                'total': float(total) * 1048576,
            })
            return
        m = self._TASK_RE.search(msg)
        if m:
            try:
                data = json.loads(m.group(1))
                if isinstance(data, dict):
                    payload = {
                        k: data.get(k)
                        for k in ("taskId", "pool", "chunk", "steps", "round", "epoch", "poolSize", "peers")
                    }
                    with self._lock:
                        self.in_task = True
                        self.between_since = None
                        self.between_wait = 0.0
                    self._task_open = True
                    self._explicit_task = True
                    self._current_task_id = payload.get("taskId")
                    self._pending_chunk = None
                    self._pending_steps = None
                    self._reset_loss_window()
                    self._notify_state()
                    self.emit("task", payload)
            except Exception:
                pass
            return
        m = self._TASK_END_RE.search(msg)
        if m:
            try:
                data = json.loads(m.group(1))
                if isinstance(data, dict):
                    tid = data.get("taskId") or self._current_task_id
                    if tid:
                        self.emit("task_end", {
                            "taskId": tid,
                            "result": str(data.get("result") or "lost"),
                            "detail": str(data.get("detail") or "")[:160],
                        })
                    if tid is None or tid == self._current_task_id:
                        self._task_open = False
                        self._explicit_task = False
                        self._current_task_id = None
            except Exception:
                pass
            return
        m = self._PREVIEW_RE.search(msg)
        if m:
            try:
                data = json.loads(m.group(1))
                cards = []
                for c in data.get('cards', []):
                    tid = int(c.get('target_id', 0))
                    pid = int(c.get('pred_id', 0))
                    cards.append({
                        **tokenizer.preview_text(c.get('context_ids', []), tid, pid, self.model_version),
                        'match': tid == pid,
                        'prob': c.get('prob', 0.0),
                        'target_id': tid,
                        'pred_id': pid,
                    })
                self.emit('model_preview', {'step': data.get('step', 0), 'cards': cards})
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
            self._emit_synthetic_task_end(msg)
            state_changed = True
        elif msg.startswith(self._HANDOVER_DISCARD_PREFIX):
            with self._lock:
                self.delta_handover = False
            state_changed = True
        elif msg.startswith(self._TASK_START_PREFIXES):
            cm = self._COHORT_CHUNK_RE.search(msg)
            if cm:
                self._pending_chunk = int(cm.group(1))
                self._pending_steps = int(cm.group(2))
            else:
                sm = self._COHORT_STEPS_RE.search(msg)
                if sm:
                    self._pending_steps = int(sm.group(1))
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
        self.emit('log', msg)


def burn_layout(device, vram_gb=0.0):
    """CUDA uses head (max OOMs on 12 GB cards); other devices use the safe max planner."""
    return "head" if device == "cuda" else "max"


def run_session(backend_name, *, server, token=None, anon=False, max_rounds=0,
                vram_gb=0.0, stop_event, stop_after_event=None, emit):
    """Run Burn, crowdgpt-rs (`rs-*`), or opt-in CrowdGPT v2 (`v2-*`) until exit/stop. Returns exit code."""
    engine = engine_name(backend_name)
    rs = is_rs_backend(backend_name)
    v2 = is_v2_backend(backend_name)
    burn_bin = engine_bin(backend_name)
    if not burn_bin:
        emit('log', missing_bin_message(backend_name))
        return 3
    if not v2 and storage._GPU_PIN is not None and not storage._MULTI_GPU_INDICES:
        # Only the v2 engine takes a device index. Burn and crowdgpt-rs pick their own card, so a
        # --gpu worker would train on that card under the id of the GPU it was pinned to.
        # A --gpus worker also sets the pin but keeps running these engines as it did before.
        emit('log', f"{engine} cannot be told which GPU to use, so --gpu {int(storage._GPU_PIN)} does not work "
                    f"with {backend_name}. Use --gpu with PyTorch or a v2-cuda, v2-rocm or v2-vulkan backend, "
                    f"or restart without --gpu to run {engine}.")
        return 3
    device = _DEVICES.get(str(backend_name or "").strip().lower(), "vulkan")
    device_arg = device
    gpu_idx = None
    if v2 and device in ("cuda", "rocm", "vulkan"):
        gpu_idx = gpu_pin._load_saved_gpu_idx()
        if gpu_idx is not None:
            device_arg = f"{device}:{int(gpu_idx)}"
    layout = burn_layout(device, vram_gb)
    cmd = [burn_bin, "run", "--server", str(server or "").rstrip("/"),
           "--no-tui", "--device", device_arg, "--layout", layout]
    if max_rounds:
        cmd += ["--rounds", str(int(max_rounds))]
    if vram_gb and float(vram_gb) > 0:
        cmd += ["--vram-gb", f"{float(vram_gb):g}"]
    # crowdgpt-rs gets venv CUDA 12 libs; CrowdGPT v2 gets venv CUDA + cuDNN 9 libs on Windows & Linux.
    if v2:
        env = v2_release.engine_env(device)
    elif rs:
        env = rs_release.engine_env()
    else:
        env = os.environ.copy()
    if v2 or env.get("CROWDGPT_BURN_V17") == "1":
        # CrowdGPT v2 targets Crowd-v1.7 unconditionally; Burn/rs require CROWDGPT_BURN_V17=1.
        cmd += ["--v17"]
    # Rust already reads this variable. Keep the token out of argv and logs.
    if token and not anon:
        env["CROWDGPT_TOKEN"] = str(token)
    else:
        env.pop("CROWDGPT_TOKEN", None)
        cmd += ["--anon"]
    env.setdefault("CUBECL_WGPU_MAX_TASKS", "32" if v2 else "64")
    if rs or v2:
        # Share the same device_id.json and Hugging Face weight cache as the rest of the client.
        cmd += ["--state-dir", str(storage.CHECKPOINT_DIR)]
        # The server sees this client's version, not the one built into the binary.
        env["CROWDGPT_CLIENT_VERSION"] = str(launcher.CLIENT_VERSION)
    if v2 and storage._GPU_PIN is not None and getattr(device_id, "DEVICE_ID", None):
        # Forward the per-GPU derived coordinator device ID so multi-GPU `--gpu N` workers share
        # CHECKPOINT_DIR (HF weight cache + auth token) while keeping distinct X-Client-Device IDs.
        env["CROWDGPT_DEVICE_ID"] = str(device_id.DEVICE_ID)
    if v2 and getattr(training_opts, "effective_async_peer", lambda: False)():
        env.setdefault("CROWDGPT_ASYNC_PEER", "1")
    if v2:
        burn_dir = storage.CHECKPOINT_DIR / "crowdgpt-v2"
        log_name = f"v2-gpu{int(storage._GPU_PIN)}.log" if storage._GPU_PIN is not None else "v2.log"
        log_path = burn_dir / log_name
    else:
        burn_dir = storage.CHECKPOINT_DIR / ("crowdgpt-rs" if rs else "crowdgpt-burn")
        log_path = burn_dir / ("rs.log" if rs else "burn.log")
    log_file = None
    try:
        burn_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "w", encoding="utf-8", buffering=1)
        log_file.write("$ " + " ".join(cmd) + "\n")
    except Exception:
        log_file = None
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace",   # the engines write UTF-8; Windows would decode it as cp936, cp1252, ...
            bufsize=1, env=env, start_new_session=(os.name != "nt"),
        )
    except Exception as exc:
        if log_file is not None:
            log_file.close()
        emit('log', f"Could not start {engine}: {exc}")
        return 3
    emit('status', 'waiting')

    watch_wake = threading.Event()
    done = threading.Event()
    stopped_by_user = threading.Event()
    def _prune_native_cache():
        try:
            hf_cache.prune_hf_cache()
        except Exception:
            pass

    parser = _LineParser(emit, "v1.7" if "--v17" in cmd else "v1.6",
                         on_state_change=watch_wake.set,
                         emit_synthetic_tasks=True,
                         on_training_start=_prune_native_cache)

    def _stop_proc(reason):
        stopped_by_user.set()
        emit('log', reason)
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
            deferred = (stop_after_event is not None and stop_after_event.is_set()
                        and parser.stop_after_ready())
            if immediate or deferred:
                _stop_proc(f"Stopping {engine} at the next safe step..." if immediate
                           else f"Stopping {engine} after the current task...")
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
        oom = any(k in text for k in (
            "out of device memory", "out of memory",
            "cuda_error_out_of_memory", "bad_alloc"))
        if oom:
            emit('log', f"{engine} ran out of VRAM. Full log: {log_path}")
        else:
            detail = next((l for l in reversed(recent) if "panicked" in l or "Error" in l), "")
            extra = f": {detail[:180]}" if detail else ""
            emit('log', f"{engine} exited with code {rc}{extra} (log: {log_path})")
    return rc
