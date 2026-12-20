"""Dumps thread stacks when the UI thread stalls."""

import logging
import os
import threading
import time

from crowdgpt.client.core import storage

log = logging.getLogger("client")


_STALL_FH = None


def _start_stall_watchdog(limit_s: float = 8.0):
    """If the whole Python process stops for `limit_s` seconds (what makes the Windows window say "Not responding":
    something holds the GIL, e.g. CUDA initialisation or a driver call), write every thread's stack to
    checkpoints/stall_trace.log. faulthandler's timer runs in C and needs no GIL, so it fires even then.
    A heartbeat thread re-arms it every second; CROWDGPT_STALL_TRACE=0 disables it."""
    global _STALL_FH
    if os.environ.get("CROWDGPT_STALL_TRACE", "1") == "0":
        return
    try:
        import faulthandler

        storage._state_dir().mkdir(parents=True, exist_ok=True)
        _STALL_FH = open(storage._state_dir() / "stall_trace.log", "a", buffering=1)  # noqa: SIM115 - module-level handle for faulthandler

        def _beat():
            while True:
                try:
                    # Also armed during the startup warm-up: the child-process wait releases the GIL, so a
                    # dump there is a real stall, and it is exactly where the "Not responding" freeze happens.
                    faulthandler.dump_traceback_later(limit_s, repeat=False, file=_STALL_FH)
                except Exception:
                    return
                time.sleep(1.0)

        threading.Thread(target=_beat, daemon=True, name="stall-watchdog").start()
    except Exception as e:
        log.warning(f"[ui] stall watchdog unavailable: {e}")
