"""Hands the client's events to the overview dashboard (dash.py) and feeds the page's GPU box."""
import logging, os, shutil, subprocess, threading, time
import torch

from crowdgpt.client.core import storage
from crowdgpt.client.device import gpu_pin, hwprobe
from crowdgpt.client.transfer import client_headers
from crowdgpt.client.app import dash

log = logging.getLogger("client")


def _dash_start(api):
    """Start the overview dashboard (dash.py) for the desktop window: a local journal of this
    client's tasks plus public coordinator data, pushed to the page as one 'dash' event.
    Optional: CROWDGPT_DASH=0 turns it off, and any failure leaves the client as it was."""
    if os.environ.get("CROWDGPT_DASH", "1").strip().lower() in {"0", "false", "no", "off"}: return
    try:
        api._dash = dash.Dash(storage.CHECKPOINT_DIR, push=api.emit, server_fn=lambda: api.server_url,
                              user_fn=lambda: api.username)
        api._dash.start()
    except Exception as e:
        api._dash = None; log.warning(f"[dash] overview data disabled: {e}")
    try: _gpu_live_start(api)
    except Exception as e: log.warning(f"[dash] GPU box readings disabled: {e}")

def _gpu_live_reading(backend, idx):
    """For the overview's GPU box: precision, plus memory in use and temperature of the GPU we train on.
    NVIDIA only for the last two, through nvidia-smi, which needs no CUDA context; None if nothing is known."""
    out = {"precision": client_headers._LAST_AUTOCAST} if client_headers._LAST_AUTOCAST else {}
    if str(backend or "").lower() == "cuda" and shutil.which("nvidia-smi"):
        gpu_uuid = None
        try:
            if torch.cuda.is_available(): gpu_uuid = str(torch.cuda.get_device_properties(int(idx)).uuid)
        except Exception: pass
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.used,memory.total,temperature.gpu",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0:
                out.update(dash.parse_gpu_query(r.stdout, uuid=gpu_uuid, index=int(idx)) or {})
        except Exception: pass
    return out or None

def _gpu_live_start(api, every=5.0):
    """Send the GPU box its reading every few seconds, until `_gpu_live_stop(api)` (the window closed
    or the server stopped). The wait is on an event, so stopping ends the thread at once."""
    stop = threading.Event()
    api._gpu_live_stop = stop
    def run():
        while not stop.is_set():
            try:
                gpus = hwprobe._BACKEND_CACHE.get("gpus") or []
                saved = gpu_pin._load_saved_gpu_idx()
                idx = saved if any(g.get("idx") == saved for g in gpus) else (gpus[0]["idx"] if gpus else 0)
                r = _gpu_live_reading(api.selected_backend, idx)
                if r and not stop.is_set(): api.emit('gpu_live', r)
            except Exception: pass
            stop.wait(every)
    threading.Thread(target=run, daemon=True, name="crowdgpt-gpu-live").start()

def _gpu_live_stop(api):
    """End the thread `_gpu_live_start` started for `api`; nothing to do when there is none."""
    stop = getattr(api, "_gpu_live_stop", None)
    if isinstance(stop, threading.Event): stop.set()

def _dash_observe(api, ev, data):
    d = getattr(api, "_dash", None)
    if d is None or ev == "dash": return
    d.observe(ev, data)
