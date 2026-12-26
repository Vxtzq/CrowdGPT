"""Hardware warm-up at desktop start: cached probe, background refresh, update check."""
import logging, os, threading, time
import torch

from crowdgpt.client.core import launcher
from crowdgpt.client.device import device_state, hwprobe, hardware, burn_backend
from crowdgpt.client.transfer import upload
from crowdgpt.client.app import update_policy

log = logging.getLogger("client")


def _prewarm_gpu(api):
    """Warm the driver in a CHILD process. Doing it in-process — even on a worker
    thread — holds the GIL through CUDA init / PTX JIT and freezes the WinForms
    pump. The child fills the shared on-disk kernel cache, so this process's
    later CUDA init is fast. CROWDGPT_PREWARM_GPU=0 disables it."""
    if os.environ.get("CROWDGPT_PREWARM_GPU", "1") == "0":
        return
    if burn_backend.is_burn_backend(getattr(api, "selected_backend", None)):
        return
    if device_state._GUI_MODE:
        hwprobe.hw_probe(warm=True)
        return
    try:
        if not torch.cuda.is_available():
            return
        dev, be = hardware.detect_training_backend(getattr(api, "selected_backend", None))
        if be not in ("CUDA", "ROCM"):
            return
        t0 = time.time()
        with torch.cuda.device(dev):
            a = torch.zeros(16, 16, device=dev); float((a @ a).sum().item()); del a
        torch.cuda.empty_cache()
        log.info(f"[gpu] ready in {time.time() - t0:.1f}s")
    except Exception as e:
        log.warning(f"[gpu] pre-warm skipped: {e}")

def _load_hw_cache():
    """Fill the backend cache from the last hardware probe on disk, so the page lists backends at once."""
    cached = hwprobe._hw_cache_load()
    if cached:
        hwprobe._HW_PROBE["data"] = cached
        hwprobe._BACKEND_CACHE.update(available=dict(cached.get("available") or {"cpu": True}),
                              gpus=list(cached.get("gpus") or []),
                              preferred=cached.get("preferred") or "cpu")

def _hw_warmup(api, check_updates):
    """Probe the hardware and check for an update. The heavy part is a CHILD
    process, so this thread only waits on a pipe (GIL released) and the UI stays live."""
    hwprobe._WARMUP["active"] = True
    try:
        hwprobe._probe_backends_now(api)
    except Exception as e:
        log.warning(f"[hw] startup probe skipped: {e}")
    def _lab_busy():
        lab = getattr(api, "_lab", None)
        return bool(lab is not None and lab.busy())

    try:
        if check_updates and not upload._upload_active() and not update_policy._REPAIR_RUNNING.locked() and not _lab_busy():
            _m = update_policy._update_mode()
            if _m == "ask": update_policy._offer_update(api.emit)
            elif _m == "auto" and launcher.check_for_update():
                # Nothing runs at start, but check anyway: a restart must never cut a round, an upload or a lab job.
                if (getattr(api, "thread", None) is not None and api.thread.is_alive()) or upload._upload_active() or update_policy._REPAIR_RUNNING.locked() or _lab_busy():
                    log.info("[update] new version installed; it takes over at the next round boundary or start")
                else:
                    log.info("[update] new version installed; restarting")
                    launcher._restart_self(resume_training=False)
    except Exception:
        pass
    hwprobe._WARMUP["active"] = False

def _start_hw_warmup(api, check_updates):
    threading.Thread(target=_hw_warmup, args=(api, check_updates), daemon=True, name="hw-warmup").start()
