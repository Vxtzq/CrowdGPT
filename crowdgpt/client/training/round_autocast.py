"""Whether a round trains in bf16: what the device can do, and what the pool requires."""
from crowdgpt.client.device import accel


def resolve(backend, cohort_mode, cc_autocast, emit):
    """(use autocast, dtype, ok). `ok` is False when the pool requires bf16 and this device cannot do it."""
    _ua, _ad = accel._pick_autocast(backend)
    if cohort_mode and cc_autocast and cc_autocast != "any":
        wants_bf16 = (cc_autocast == "bf16")
        if wants_bf16 and not _ua:
            emit('log', f"[COHORT] cannot reach bf16 on {backend} — aborting round"); return False, None, False
        elif not wants_bf16 and _ua:
            emit('log', f"[COHORT] server requires fp32 — disabling autocast"); _ua, _ad = False, None
    return _ua, _ad, True


def task_precision(backend, cc_autocast):
    """The precision a task trains at: the pool's, or this device's own when the pool leaves it open."""
    if cc_autocast in ("bf16", "fp32"): return cc_autocast
    try: return "bf16" if accel._pick_autocast(backend)[0] else "fp32"
    except Exception: return "fp32"
