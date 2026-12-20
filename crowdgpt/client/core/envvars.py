"""Small readers for environment settings."""

import math
import os


def _paradigm_name():
    """The v2 paradigm this run selected, or "" for the stock backprop path."""
    return (os.environ.get("CROWDGPT_PARADIGM", "") or "").strip().lower()


def _env_float_client(name, default):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return float(default)
    try:
        v = float(raw)
        return v if math.isfinite(v) and v > 0 else float(default)
    except (TypeError, ValueError):
        return float(default)
