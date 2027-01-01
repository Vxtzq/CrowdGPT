"""Shared round-loop engine for the GUI and headless training runners."""
from dataclasses import dataclass
import threading, time, traceback, types

from crowdgpt.client.core import errors, training_opts
from crowdgpt.client.device import backend_setup, low_vram, vram_budget
from crowdgpt.client.training import rounds


def retry_wait_seconds(fails):
    """Wait (s) before the next round: 10 s on success, exponential up to 300 s on failures."""
    return 10 if fails <= 0 else min(10 * (2 ** (fails - 1)), 300)


def wait_interruptible(seconds, stop_event, stop_after=None, *, sleep=None):
    """Wait up to ``seconds``, waking early if ``stop_event`` or ``stop_after`` is set.

    Uses ``stop_event.wait`` during normal execution so stops wake promptly; falls back to
    1 s ``time.sleep`` ticks when ``time.sleep`` is mocked (or ``sleep`` is given) so tests
    stay fast and deterministic. Returns True if stopped before the full wait elapsed.
    """
    wait_s = max(0, int(seconds))
    stopped = lambda: (stop_event is not None and stop_event.is_set()) or (stop_after is not None and stop_after.is_set())
    if stopped() or wait_s == 0:
        return stopped()
    if sleep is not None or not isinstance(time.sleep, types.BuiltinFunctionType) or stop_event is None:
        sleep_fn = sleep if sleep is not None else time.sleep
        for _ in range(wait_s):
            if stopped(): return True
            sleep_fn(1)
        return stopped()
    step = 0.25 if stop_after is not None else 1.0
    remaining = float(wait_s)
    while remaining > 0:
        if stopped(): return True
        chunk = min(step, remaining)
        if stop_event.wait(chunk): return True
        remaining -= chunk
    return stopped()


@dataclass
class LoopResult:
    """Summary returned when ``run_round_loop`` finishes without a fatal exception."""
    rounds: int = 0
    consecutive_failures: int = 0
    stopped_by_sac: bool = False
    setup_failed: bool = False


def run_round_loop(
    *, server_url, get_auth_token, get_vram_gb, stop_event, emit,
    stop_after=None, control=None, max_rounds=0, round_cap_reached=None,
    prepare_round=None, on_round_start=None, on_low_vram_switch=None,
    on_kernel_abort=None, on_round_error=None, on_between_rounds_update=None,
    on_wait_start=None, log_sac=None, sleep=None,
):
    """Run the training round loop shared by GUI (``api_training``) and headless modes.

    Fatal domain exceptions (``AuthRejected``, ``CoordinatorRejected``, ``CohortAbort`` —
    including ``CohortMemoryAbort`` when fallback is unavailable — and ``ArchIncompatible``)
    propagate to the caller so each runner keeps its own UI / exit-code handling.
    """
    sac = stop_after if stop_after is not None else threading.Event()
    exit_event = control.quit_event if control is not None else stop_event
    say_sac = log_sac if log_sac is not None else (lambda msg: emit('log', msg))

    def _paused():
        if control is None or not control.pause_event.is_set(): return False
        control.wait_while_paused()
        return True

    round_count = cycle = fails = 0
    stopped_by_sac = False

    def _sac_stop(msg):
        nonlocal stopped_by_sac
        if not sac.is_set(): return False
        say_sac(msg); stopped_by_sac = True; return True

    while not exit_event.is_set():
        if _paused(): continue
        if _sac_stop("⏹ Stopping as requested (stop after current task)."): break
        if prepare_round is not None and not prepare_round():
            return LoopResult(round_count, fails, False, setup_failed=True)
        if not backend_setup._gpu_preflight(get_vram_gb(), stop_event, emit):
            if _paused(): continue
            break
        if _sac_stop("⏹ Stopping as requested (stop after current task)."): break

        round_count += 1; cycle += 1
        vram_budget.apply_vram_override(get_vram_gb())
        if on_round_start is not None: on_round_start(round_count, cycle)

        skip_update = False
        try:
            with training_opts.held_for_round():
                rounds.run_single_round_wrapper(server_url, get_auth_token(), stop_event, emit, stop_after=sac)
        except errors.CohortMemoryAbort as e:
            if not low_vram._low_vram_fallback_ok(): raise
            emit('log', f"⚠️ {e} Switching to the low-VRAM mode (VRAM ≤ {low_vram.LOW_VRAM_GB:g} GB) from the next round.")
            if on_low_vram_switch is not None and on_low_vram_switch(e) is False:
                return LoopResult(round_count - 1, fails, False, setup_failed=True)
            round_count -= 1; fails += 1; skip_update = True
        except errors.CohortKernelAbort as e:
            emit('log', f"⚠️ {e}")
            if on_kernel_abort is not None: on_kernel_abort(e)
            round_count -= 1; fails += 1; skip_update = True
        except (errors.AuthRejected, errors.CoordinatorRejected, errors.CohortAbort, errors.ArchIncompatible):
            raise
        except KeyboardInterrupt:
            if control is None: stop_event.set(); break
            if control.quit_event.is_set(): break
            if _paused(): continue
            control.request_quit(); break
        except Exception as e:
            if on_round_error is not None: on_round_error(e, traceback.format_exc())
            fails += 1
        else:
            fails = 0

        if exit_event.is_set(): break
        if _sac_stop("⏹ Stopping after the current task (as requested)."): break
        if _paused(): continue
        if round_cap_reached is not None:
            if round_cap_reached(round_count): break
        elif max_rounds and round_count >= max_rounds:
            break

        wait_s = retry_wait_seconds(fails)
        if not skip_update and on_between_rounds_update is not None:
            on_between_rounds_update()
        if exit_event.is_set(): break
        if _sac_stop("⏹ Stopping after the current task (as requested)."): break
        if _paused(): continue
        if on_wait_start is not None: on_wait_start(wait_s, fails)
        wait_interruptible(wait_s, stop_event, sac, sleep=sleep)

    return LoopResult(round_count, fails, stopped_by_sac)
