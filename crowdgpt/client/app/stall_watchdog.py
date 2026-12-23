"""Dumps thread stacks when the UI thread stalls."""

import contextlib
import logging
import os
import sys
import threading
import time
import traceback

from crowdgpt.client.core import storage

log = logging.getLogger("client")


_STALL_FH = None
_MAX_FRAMES = 100
_WATCHDOG_ERRORS = (OSError, RuntimeError, ValueError, ImportError, AttributeError)
_POST_STALL_NOTE = (
    "Note: Python sampler runs after the GIL is released; stacks show post-stall state, "
    "not a native call that held the GIL (set CROWDGPT_STALL_TRACE=faulthandler for mid-stall dumps)."
)


def _watchdog_mode() -> str:
    """Resolve CROWDGPT_STALL_TRACE into 'off', 'python' (default), or 'faulthandler'.

    The default 'python' mode snapshots thread stacks with sys._current_frames() under the GIL.
    CPython's faulthandler.dump_traceback_later() walks live frames from a C thread without holding
    the GIL and masks all signals (including SIGSEGV/SIGBUS) on that thread; when the timer fires
    while threads are actively mutating frames under high CPU load, dump_frame() can fault
    (SIGSEGV crash on Linux, or an infinite fault loop on macOS while the next re-arm holds the
    GIL waiting on thread.running). Opt in explicitly with CROWDGPT_STALL_TRACE=faulthandler.
    """
    raw = (os.environ.get("CROWDGPT_STALL_TRACE", "") or "").strip().lower()
    if raw in ("0", "false", "off", "none", "no"):
        return "off"
    if raw == "faulthandler":
        return "faulthandler"
    return "python"


def _format_python_stacks(elapsed_s: float) -> str:
    """Format every live Python thread's stack safely under the GIL (no linecache disk I/O)."""
    names = {t.ident: t.name for t in threading.enumerate() if t.ident is not None}
    frames = sys._current_frames()
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    parts = [
        f"Stall ({elapsed_s:.2f}s at {ts})!\n",
        f"{_POST_STALL_NOTE}\n",
    ]
    for tid, frame in frames.items():
        name = names.get(tid)
        label = f" [{name}]" if name else ""
        parts.append(f"Thread 0x{tid:016x}{label} (most recent call first):\n")
        for depth, (f, lineno) in enumerate(traceback.walk_stack(frame)):
            if depth >= _MAX_FRAMES:
                parts.append("  ...\n")
                break
            code = f.f_code
            parts.append(f'  File "{code.co_filename}", line {lineno} in {code.co_name}\n')
        parts.append("\n")
    return "".join(parts)


def _dump_python_stacks(fh, elapsed_s: float) -> None:
    fh.write(_format_python_stacks(elapsed_s))
    fh.flush()


def _start_stall_watchdog(
    limit_s: float = 8.0,
    *,
    interval_s: float = 1.0,
    stop_event: threading.Event | None = None,
):
    """Watch for stalls >= `limit_s` seconds and append every thread's stack to
    checkpoints/stall_trace.log.

    Environment `CROWDGPT_STALL_TRACE`:
      - `0` / `off` / `false` / `none` / `no`: disabled
      - unset / `1` / `python` (default): GIL-safe `sys._current_frames()` watchdog
      - `faulthandler`: opt in to C `faulthandler.dump_traceback_later()`
    """
    global _STALL_FH
    mode = _watchdog_mode()
    if mode == "off":
        return None
    try:
        state_dir = storage._state_dir()
        state_dir.mkdir(parents=True, exist_ok=True)
        fh = (state_dir / "stall_trace.log").open("a", buffering=1, encoding="utf-8")
        _STALL_FH = fh
        stop = stop_event or threading.Event()

        if mode == "faulthandler":
            import faulthandler

            def _beat_faulthandler():
                with fh:
                    try:
                        while not stop.is_set():
                            try:
                                # Also armed during the startup warm-up: the child-process wait releases the GIL, so a
                                # dump there is a real stall, and it is exactly where the "Not responding" freeze happens.
                                faulthandler.dump_traceback_later(limit_s, repeat=False, file=fh)
                            except _WATCHDOG_ERRORS:
                                return
                            if stop.wait(interval_s):
                                break
                    finally:
                        with contextlib.suppress(*_WATCHDOG_ERRORS):
                            faulthandler.cancel_dump_traceback_later()

            th = threading.Thread(target=_beat_faulthandler, daemon=True, name="stall-watchdog")
            th.start()
            return th

        def _beat_python():
            last = time.monotonic()
            with fh:
                while not stop.wait(interval_s):
                    now = time.monotonic()
                    elapsed = now - last
                    last = now
                    if elapsed >= limit_s:
                        try:
                            _dump_python_stacks(fh, elapsed)
                        except _WATCHDOG_ERRORS:
                            return

        th = threading.Thread(target=_beat_python, daemon=True, name="stall-watchdog")
        th.start()
        return th
    except _WATCHDOG_ERRORS as e:
        log.warning(f"[ui] stall watchdog unavailable: {e}")
        return None
