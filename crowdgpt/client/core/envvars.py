"""Small readers for environment settings."""
import logging, math, os

_FLAG_ON = ("1", "true", "yes", "on")
_FLAG_OFF = ("0", "false", "no", "off")
_FLAG_WARNED = set()


def env_flag(name, default=None):
    """Read a yes/no environment variable.

    1/true/yes/on give True and 0/false/no/off give False, in any case. Unset or empty gives
    `default`. Any other value also gives `default`, with one warning per variable."""
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    if raw in _FLAG_ON:
        return True
    if raw in _FLAG_OFF:
        return False
    if name not in _FLAG_WARNED:
        _FLAG_WARNED.add(name)
        logging.getLogger("client").warning(
            "Ignoring %s=%r. Use 1 or 0 (true/false, yes/no and on/off also work).", name, raw)
    return default


def _paradigm_name():
    """The v2 paradigm this run selected, or "" for the stock backprop path."""
    return (os.environ.get("CROWDGPT_PARADIGM", "") or "").strip().lower()

def _env_float_client(name, default):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip(): return float(default)
    try:
        v = float(raw)
        return v if math.isfinite(v) and v > 0 else float(default)
    except (TypeError, ValueError):
        return float(default)
