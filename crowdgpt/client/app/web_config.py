"""Web UI settings: host, port, authentication mode and allowed hosts, from arguments and environment."""
import ipaddress
from typing import NamedTuple, Optional


WEB_AUTH_MODES = ("auto", "token", "none")

WEB_TOKEN_MIN_LEN = 16


def validate_web_token_chars(token):
    """Raise ValueError if token contains control, whitespace, cookie-delimiter, or non-ASCII characters."""
    if (not isinstance(token, str) or not token or not token.isascii()
            or any(ord(c) <= 0x20 or ord(c) >= 0x7F or c in ';,"\\' for c in token)):
        raise ValueError(
            "web token must contain only printable ASCII characters without spaces, semicolons, quotes, or backslashes"
        )
    return token

class WebConfig(NamedTuple):
    host: str
    port: int
    auth: str
    token: Optional[str]
    allowed_hosts: tuple
    any_host: bool
    autostart: bool = False

def _web_port(raw):
    try: port = 8765 if raw is None else int(raw)
    except (TypeError, ValueError): raise ValueError(f"web port must be a number, got {raw!r}") from None
    if not 1 <= port <= 65535: raise ValueError(f"web port must be 1-65535, got {port}")
    return port

_WEB_BOOLS = {"1": True, "true": True, "yes": True, "on": True,
              "0": False, "false": False, "no": False, "off": False}

def _web_autostart(raw, headless):
    """Start training after login: the flag or env value, else on only with --headless."""
    if raw is None: return bool(headless)
    if isinstance(raw, bool): return raw
    value = _WEB_BOOLS.get(str(raw).strip().lower())
    if value is None: raise ValueError(f"web autostart must be 1 or 0, got {raw!r}")
    return value

def _web_allowed_hosts(raw):
    hosts = []
    for item in (raw or "").split(","):
        h = item.strip().lower()
        if h and h not in hosts: hosts.append(h)
    return tuple(hosts)

def resolve_web_config(args, env):
    """Web UI settings from argparse flags and an env mapping; a flag beats its env variable.

    An empty env value counts as unset. Raises ValueError on a bad auth mode, port or token."""
    def pick(flag, name):
        v = getattr(args, flag, None)
        if v is not None: return v
        return (env.get(name) or "").strip() or None
    host = pick("web_host", "CROWDGPT_WEB_HOST") or "127.0.0.1"
    port = _web_port(pick("web_port", "CROWDGPT_WEB_PORT"))
    auth = str(pick("web_auth", "CROWDGPT_WEB_AUTH") or "auto").strip().lower()
    if auth not in WEB_AUTH_MODES:
        raise ValueError(f"web auth mode must be one of {', '.join(WEB_AUTH_MODES)}, got {auth!r}")
    token = pick("web_token", "CROWDGPT_WEB_TOKEN") or None
    if token is not None:
        if len(token) < WEB_TOKEN_MIN_LEN:
            raise ValueError(f"web token must be at least {WEB_TOKEN_MIN_LEN} characters")
        validate_web_token_chars(token)
    hosts = _web_allowed_hosts(env.get("CROWDGPT_WEB_ALLOWED_HOSTS"))
    autostart = _web_autostart(pick("web_autostart", "CROWDGPT_WEB_AUTOSTART"), getattr(args, "headless", False))
    return WebConfig(host, port, auth, token, hosts, "*" in hosts, autostart)

def is_loopback(host):
    """True for 127.0.0.0/8, ::1 (also bracketed or IPv4-mapped) and `localhost`. No DNS lookup."""
    h = str(host).strip().strip("[]").lower()
    if h == "localhost": return True
    try: ip = ipaddress.ip_address(h)
    except ValueError: return False
    return (getattr(ip, "ipv4_mapped", None) or ip).is_loopback

def auth_required(mode, host):
    """Whether the web UI asks for a token: always for `token`, never for `none`, off loopback for `auto`."""
    if mode == "token": return True
    if mode == "none": return False
    if mode == "auto": return not is_loopback(host)
    raise ValueError(f"web auth mode must be one of {', '.join(WEB_AUTH_MODES)}, got {mode!r}")
