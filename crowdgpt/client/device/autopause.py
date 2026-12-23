"""Pause training while another application is using the machine."""

import os
import sys
import threading

import torch

from crowdgpt.client.core import config
from crowdgpt.client.device import device_state, offload_plan
from crowdgpt.client.model import kernels


def _activity_pause_enabled():
    return os.environ.get("CROWDGPT_ACTIVITY_PAUSE", "1").strip().lower() not in ("0", "false", "no", "off")


def _activity_env_float(name, default, minv):
    try:
        v = float((os.environ.get(name, "") or "").strip() or default)
    except (TypeError, ValueError):
        v = float(default)
    return max(v, minv)


def _current_accel_index():
    try:
        td = device_state.train_device
        if td is not None and getattr(td, "type", None) == "cuda":
            idx = getattr(td, "index", None)
            if isinstance(idx, int) and not isinstance(idx, bool):
                return idx
    except Exception:
        pass
    try:
        return int(torch.cuda.current_device())
    except Exception:
        return 0


class UserActivityMonitor:
    """Best-effort watchdog: pauses training when the user starts another heavy task (a game,
    a render, …) so the client stops competing for GPU / CPU / RAM.

    Any one of these, when it lasts about two minutes, sets the training stop event — the same path as the
    red Stop button — so the current round stops and the user can press Start to resume.
      - VRAM: another process holds accelerator memory beyond this client's own reservation
      - CPU : total CPU is busy while this client is not the main consumer
      - RAM : free system RAM stays below a floor (2 GB; on a Mac 0.5 GB, because the GPU shares the RAM and a
              round itself takes most of it). Below 0.5 GB it pauses at once.

    Disable with CROWDGPT_ACTIVITY_PAUSE=0. Tunables: CROWDGPT_ACTIVITY_PAUSE_INTERVAL (seconds),
    CROWDGPT_ACTIVITY_PAUSE_CPU (%), CROWDGPT_ACTIVITY_PAUSE_RAM (GB), CROWDGPT_ACTIVITY_PAUSE_VRAM (GB).
    """

    def __init__(self, stop_event, emit):
        self.stop_event = stop_event
        self.emit = emit
        self.interval_s = _activity_env_float("CROWDGPT_ACTIVITY_PAUSE_INTERVAL", 6.0, 2.0)
        self.cpu_busy_pct = _activity_env_float("CROWDGPT_ACTIVITY_PAUSE_CPU", 98.0, 50.0)
        self.ram_floor_gb = _activity_env_float(
            "CROWDGPT_ACTIVITY_PAUSE_RAM",
            config.RAM_CRITICAL_GB if sys.platform == "darwin" else config.HOST_RAM_RESERVE_GB,
            0.25,
        )
        self.vram_other_gb = _activity_env_float("CROWDGPT_ACTIVITY_PAUSE_VRAM", 8.0, 0.25)
        # consecutive busy samples before pausing (default 20 x 6 s = ~2 min), so a short CPU spike does not stop training
        self.samples_needed = int(_activity_env_float("CROWDGPT_ACTIVITY_PAUSE_SAMPLES", 20, 1))
        self._vram_base = None
        self._vram_idx = None
        self._stop = threading.Event()
        self._proc = None
        self._child_procs = {}
        self._busy_streak = 0
        self._fired = False
        self._t = threading.Thread(target=self._run, daemon=True, name="activity-monitor")
        try:
            import psutil

            self._proc = psutil.Process()
            self._sample_own_cpu()
        except Exception:
            self._proc = None
            self._child_procs = {}
        try:
            import psutil

            psutil.cpu_percent(interval=None)
        except Exception:
            pass

    def start(self):
        if not self._t.is_alive():
            self._t.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        while not self._stop.wait(self.interval_s):
            if self.stop_event.is_set():
                self._busy_streak = 0
                continue
            reasons, ram_critical = self._detect()
            if reasons:
                self._busy_streak += 1
                if (ram_critical or self._busy_streak >= self.samples_needed) and not self._fired:
                    self._fired = True
                    self.stop_event.set()
                    try:
                        self.emit("log", "🛑 Paused: " + "; ".join(reasons) + ". Press Start after freeing resources.")
                    except Exception:
                        pass
                    try:
                        self.emit("stopped", {})
                    except Exception:
                        pass
            else:
                self._busy_streak = 0

    def _sample_own_cpu(self):
        """Sample CPU% for this process and all live descendants on the same tick.

        Child Process handles are kept across ticks keyed by (pid, create_time) so
        psutil's cpu_percent(interval=None) has a measurement window between samples.
        """
        if self._proc is None:
            return 0.0
        own_raw = self._proc.cpu_percent(interval=None) or 0.0
        try:
            children = self._proc.children(recursive=True)
        except Exception:
            return own_raw
        next_children = {}
        for child in children:
            try:
                ct = getattr(child, "create_time", None)
                key = (child.pid, ct() if callable(ct) else None)
            except Exception:  # noqa: S112 - child may exit between polls
                continue
            if key in next_children:
                continue
            tracked = self._child_procs.get(key)
            if tracked is not None:
                try:
                    own_raw += tracked.cpu_percent(interval=None) or 0.0
                except Exception:  # noqa: S112 - child may exit between polls
                    continue
                next_children[key] = tracked
            else:
                try:
                    child.cpu_percent(interval=None)
                except Exception:  # noqa: S112 - child may exit between polls
                    continue
                next_children[key] = child
        self._child_procs = next_children
        return own_raw

    def _detect(self):
        reasons = []
        try:
            avail = offload_plan._available_training_ram() / 1024**3
            # The low-VRAM mode keeps the vocabulary and optimizer state in RAM on purpose and plans each
            # update against free RAM itself, so the floor would stop every round on a small laptop.
            if kernels._MX250_ATTN_DEVICE is None and avail < self.ram_floor_gb:
                reasons.append(f"RAM low: {avail:.1f} GiB available")
                if avail < config.RAM_CRITICAL_GB:
                    return reasons, True
        except Exception:
            pass
        try:
            import psutil

            total = psutil.cpu_percent(interval=None) or 0.0
            # Sample our process tree on every tick so its elapsed window matches psutil.cpu_percent().
            own_raw = self._sample_own_cpu()
            if total > self.cpu_busy_pct:
                # psutil.Process.cpu_percent() is already in percent (0..100*ncpu); dividing by
                # cpu_count puts it on the same 0..100% scale as system-wide total.
                own = (own_raw or 0.0) / max(1, psutil.cpu_count() or 1)
                if own < total * 0.5:
                    reasons.append(f"CPU busy: {total:.0f}% total vs {own:.0f}% ours")
        except Exception:
            pass
        try:
            td = device_state.train_device
            tb = device_state.train_backend
            on_cuda = (td is None or getattr(td, "type", None) == "cuda") and tb in (None, "CUDA", "ROCM")
            if not on_cuda:
                self._vram_idx = None
                self._vram_base = None
            elif torch.cuda.is_available():
                idx = _current_accel_index()
                if idx != self._vram_idx:
                    self._vram_idx = idx
                    self._vram_base = None
                free, total = torch.cuda.mem_get_info(idx)
                other = (total - free) - int(torch.cuda.memory_reserved(idx))
                # "other" always contains the CUDA context and the desktop (browser, compositor), which are there before
                # any game starts. Only growth since this monitor started counts as another app taking the GPU.
                if self._vram_base is None or other < self._vram_base:
                    self._vram_base = other
                grown = other - self._vram_base
                if grown > self.vram_other_gb * 1024**3:
                    reasons.append(f"VRAM taken by another app: +{grown / 1024**3:.1f} GB")
        except Exception:
            pass
        return reasons, False
