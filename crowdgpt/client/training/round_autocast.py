"""Whether a round trains in bf16: what the device can do, and what the pool requires."""

from crowdgpt.client.device import accel


def resolve(backend, cohort_mode, cc_autocast, emit):
    """(use autocast, dtype, ok). `ok` is False when the pool requires bf16 and this device cannot do it."""
    _ua, _ad = accel._pick_autocast(backend)
    if cohort_mode and cc_autocast and cc_autocast != "any":
        wants_bf16 = cc_autocast == "bf16"
        if wants_bf16 and not _ua:
            emit("log", f"[COHORT] cannot reach bf16 on {backend} — aborting round")
            return False, None, False
        elif not wants_bf16 and _ua:
            emit("log", f"[COHORT] server requires fp32 — disabling autocast")
            _ua, _ad = False, None
    return _ua, _ad, True
