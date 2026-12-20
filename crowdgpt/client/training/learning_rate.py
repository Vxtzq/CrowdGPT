"""Learning rate and warmup length, as set per pool by the coordinator."""

import math


DEFAULT_CLIENT_LR = 1e-4
MAX_TARGET_LR = 1e-2
MAX_TARGET_WARMUP_STEPS = 32


def _parse_target_warmup_steps(md, default=0, emit=None):
    """Parse and validate `crossCheck.targetWarmupSteps` from task metadata.

    Returns `(warmup_steps, from_server)`. Missing (legacy coordinator) or invalid
    values fall back cleanly to `(default, False)`.
    """
    cc_cfg = (md or {}).get("crossCheck") or {}
    raw = cc_cfg.get("targetWarmupSteps")
    if raw is None:
        return int(default), False
    if isinstance(raw, bool):
        if emit is not None:
            emit("log", f"[COHORT] ignoring invalid targetWarmupSteps={raw!r} — using {default}")
        return int(default), False
    try:
        if isinstance(raw, float) and (not math.isfinite(raw) or not raw.is_integer()):
            raise ValueError("non-integer")
        val = int(raw)
    except (TypeError, ValueError):
        if emit is not None:
            emit("log", f"[COHORT] ignoring invalid targetWarmupSteps={raw!r} — using {default}")
        return int(default), False
    if val < 0 or val > MAX_TARGET_WARMUP_STEPS:
        if emit is not None:
            emit("log", f"[COHORT] ignoring out-of-range targetWarmupSteps={raw!r} — using {default}")
        return int(default), False
    return val, True


def _parse_target_lr(md, default=DEFAULT_CLIENT_LR, emit=None):
    """Parse and validate `crossCheck.targetLr` from task metadata.

    Returns `(lr, from_server)`. Missing (legacy coordinator) or out-of-range
    values fall back cleanly to `(default, False)`.
    """
    cc_cfg = (md or {}).get("crossCheck") or {}
    raw = cc_cfg.get("targetLr")
    if raw is None:
        return float(default), False
    if isinstance(raw, bool):
        if emit is not None:
            emit("log", f"[COHORT] ignoring invalid targetLr={raw!r} — using {default:g}")
        return float(default), False
    try:
        val = float(raw)
    except (TypeError, ValueError):
        if emit is not None:
            emit("log", f"[COHORT] ignoring invalid targetLr={raw!r} — using {default:g}")
        return float(default), False
    if not math.isfinite(val) or val <= 0.0 or val > MAX_TARGET_LR:
        if emit is not None:
            emit("log", f"[COHORT] ignoring out-of-range targetLr={raw!r} — using {default:g}")
        return float(default), False
    return val, True
