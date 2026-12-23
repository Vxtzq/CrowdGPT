"""Hands the client's events to the overview dashboard (dash.py) and feeds the page's GPU box."""

import logging
import os
import shutil
import subprocess
import threading
import time  # noqa: F401 - patched by tests
from pathlib import Path

import torch

from crowdgpt.client.app import dash
from crowdgpt.client.core import storage
from crowdgpt.client.device import device_state, gpu_pin, hwprobe
from crowdgpt.client.transfer import client_headers

log = logging.getLogger("client")


def _dash_start(api):
    """Start the overview dashboard (dash.py) for the desktop window: a local journal of this
    client's tasks plus public coordinator data, pushed to the page as one 'dash' event.
    Optional: CROWDGPT_DASH=0 turns it off, and any failure leaves the client as it was."""
    if os.environ.get("CROWDGPT_DASH", "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    try:
        api._dash = dash.Dash(
            storage.CHECKPOINT_DIR, push=api.emit, server_fn=lambda: api.server_url, user_fn=lambda: api.username
        )
        api._dash.start()
    except Exception as e:
        api._dash = None
        log.warning(f"[dash] overview data disabled: {e}")
    try:
        _gpu_live_start(api)
    except Exception as e:
        log.warning(f"[dash] GPU box readings disabled: {e}")


def _xpu_temp_c(idx, drm_root=Path("/sys/class/drm")):
    """Temperature of Intel GPU `idx` from the hwmon its i915/xe driver exposes at
    /sys/class/drm/cardN/device/hwmon (tempN_input in millidegrees; the companion tempN_label is
    optional -- i915 exposes none, only xe does), or None. Linux only in practice -- Windows/macOS
    have no such tree, so the glob finds nothing. Cards are the Intel-vendor (0x8086) DRM cards
    in numeric card order; None when `idx` is not among them."""
    try:
        cards = []
        for card in drm_root.glob("card[0-9]*"):
            if not card.name[4:].isdigit():
                continue  # skip connectors like card0-DP-1
            try:
                if (card / "device/vendor").read_text().strip().lower() == "0x8086":
                    cards.append(card)
            except Exception:
                pass
        cards.sort(key=lambda card: int(card.name[4:]))
        if not 0 <= int(idx) < len(cards):
            return None
        for hwmon in sorted((cards[int(idx)] / "device/hwmon").glob("hwmon*")):
            pairs = []
            for input_file in sorted(hwmon.glob("temp*_input")):
                try:
                    label_file = input_file.with_name(input_file.name.replace("_input", "_label"))
                    label = label_file.read_text().strip() if label_file.exists() else ""
                    pairs.append((label, int(input_file.read_text().strip())))
                except Exception:
                    pass
            r = dash.parse_hwmon_temp(pairs)
            if r:
                return r["temp_c"]
    except Exception:
        pass
    return None


def _torch_context_ready(backend_mod):
    """True when torch already holds a context on that backend, so reading its memory adds none.
    torch.cuda/xpu.mem_get_info initializes the backend on its first call and keeps that context, and the
    VRAM it takes, for the life of the process; the GPU box is polled every 5 s even while nothing trains.
    False when the check is missing or raises: dashes beat an idle window holding a card."""
    try:
        return bool(backend_mod.is_initialized())
    except Exception:
        return False


def _effective_live_backend(selected):
    """Resolve 'auto'/empty to the active training backend or the probed preferred backend."""
    b = str(selected or "").strip().lower()
    if b and b != "auto":
        return b
    tb = device_state.train_backend
    if tb:
        return str(tb).strip().lower()
    return str(hwprobe._BACKEND_CACHE.get("preferred") or "").strip().lower()


def _gpu_live_reading(backend, idx, several=()):
    """For the overview's GPU box: precision, plus memory in use and temperature of the GPU we train on.
    With `several` GPUs, "gpus" has those two for each of them. NVIDIA: nvidia-smi, which needs no CUDA
    context. ROCm: memory from torch.cuda.mem_get_info only once torch already holds a context on that
    backend (i.e. after the first task's _do_backend_setup), so an idle window never creates one;
    temperature from rocm-smi where that tool exists (Linux/Docker) is always read; the Windows ROCm
    install ships no rocm-smi, so temperature stays unknown there. XPU: torch.xpu.mem_get_info only once
    torch already holds a context on that backend (i.e. after the first task's _do_backend_setup), so an
    idle window never creates one; temperature from the driver hwmon on Linux is always read. MPS:
    unified memory -- torch.mps.driver_allocated_memory over physical RAM; no temperature (macOS exposes
    none without root). None if nothing is known."""
    out = {"precision": client_headers._LAST_AUTOCAST} if client_headers._LAST_AUTOCAST else {}
    backend = _effective_live_backend(backend)
    if backend.startswith("burn-"):
        out["precision"] = "bf16" if backend in ("burn-cuda", "burn-metal") else "fp32"
    if backend in ("cuda", "burn-cuda", "burn-vulkan", "rs-cuda") and shutil.which("nvidia-smi"):

        def uuid_of(i):
            if backend != "cuda":
                return None
            try:
                return str(torch.cuda.get_device_properties(int(i)).uuid) if torch.cuda.is_available() else None
            except Exception:
                return None

        try:
            r = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=uuid,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                creationflags=hwprobe._NO_WINDOW,
                check=False,
            )
            if r.returncode == 0:
                read = lambda i: dash.parse_gpu_query(r.stdout, uuid=uuid_of(i), index=int(i)) or {}
                out.update(read(idx))
                if len(several) > 1:
                    out["gpus"] = [{"idx": i, **read(i)} for i in several]
        except Exception:
            pass
    elif backend in ("rocm", "burn-rocm", "rs-rocm"):

        def read(i):
            try:
                if not _torch_context_ready(torch.cuda):
                    return {}
                free, total = torch.cuda.mem_get_info(int(i))
                if total:
                    return {"used_gb": round((total - free) / 1024**3, 1), "total_gb": round(total / 1024**3, 1)}
            except Exception:
                pass
            return {}

        # rocm-smi lists physical GPUs in its own order; HIP_VISIBLE_DEVICES remaps torch's indices
        # without remapping that list, so on remapped multi-card hosts the temp can name another card
        # (memory still comes from torch at the requested index). Mapping by unique ID would need
        # `rocm-smi --showuniqueid`, not available on the Windows ROCm install either way.
        temps = {}
        if shutil.which("rocm-smi"):
            try:
                r = subprocess.run(
                    ["rocm-smi", "--showtemp"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    creationflags=hwprobe._NO_WINDOW,
                    check=False,
                )
                if r.returncode == 0:
                    temps = {i: dash.parse_rocm_temp(r.stdout, index=int(i)) or {} for i in {idx, *several}}
            except Exception:
                pass
        out.update({**read(idx), **temps.get(idx, {})})
        if len(several) > 1:
            out["gpus"] = [{"idx": i, **read(i), **temps.get(i, {})} for i in several]
    elif backend == "xpu":

        def read(i):
            out_i = {}
            try:
                if _torch_context_ready(torch.xpu):
                    free, total = torch.xpu.mem_get_info(int(i))
                    if isinstance(free, (int, float)) and isinstance(total, (int, float)) and total:
                        out_i = {"used_gb": round((total - free) / 1024**3, 1), "total_gb": round(total / 1024**3, 1)}
            except Exception:
                pass
            temp = _xpu_temp_c(i)
            if temp is not None:
                out_i["temp_c"] = temp
            return out_i

        out.update(read(idx))
        if len(several) > 1:
            out["gpus"] = [{"idx": i, **read(i)} for i in several]
    elif backend == "mps":
        # Unified memory: this process's Metal-driver allocations (cached pools included) over physical
        # RAM, the hw.memsize total auto_detect_vram_budget already trusts.
        try:
            used = torch.mps.driver_allocated_memory()
            r = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
                creationflags=hwprobe._NO_WINDOW,
                check=False,
            )
            total = int(r.stdout.strip()) if r.returncode == 0 else None
            if isinstance(used, (int, float)) and total:
                out.update({"used_gb": round(used / 1024**3, 1), "total_gb": round(total / 1024**3, 1)})
        except Exception:
            pass
    return out or None


def _gpu_live_start(api, every=5.0):
    """Send the GPU box its reading every few seconds, until `_gpu_live_stop(api)` (the window closed
    or the server stopped). The wait is on an event, so stopping ends the thread at once."""
    stop = threading.Event()
    api._gpu_live_stop = stop

    def run():
        while not stop.is_set():
            try:
                now = gpu_pin._gpus_event(hwprobe._BACKEND_CACHE.get("gpus") or [])
                r = _gpu_live_reading(api.selected_backend, now["current"], now["selected"])
                if r and not stop.is_set():
                    api.emit("gpu_live", r)
            except Exception:
                pass
            stop.wait(every)

    threading.Thread(target=run, daemon=True, name="crowdgpt-gpu-live").start()


def _gpu_live_stop(api):
    """End the thread `_gpu_live_start` started for `api`; nothing to do when there is none."""
    stop = getattr(api, "_gpu_live_stop", None)
    if isinstance(stop, threading.Event):
        stop.set()


def _dash_stop(api):
    """Stop the overview dashboard and the GPU box reader started by `_dash_start(api)`."""
    d = getattr(api, "_dash", None)
    if isinstance(d, dash.Dash):
        try:
            d.stop()
        except Exception:
            pass
    _gpu_live_stop(api)


def _dash_observe(api, ev, data):
    d = getattr(api, "_dash", None)
    if d is None or ev == "dash":
        return
    d.observe(ev, data)
