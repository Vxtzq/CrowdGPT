"""The web UI's access token: where it comes from, and the gate that checks it on every request."""
import contextlib
import hmac
import os
import secrets
import tempfile
import time
from pathlib import Path
from urllib.parse import parse_qs

from crowdgpt.client.app import web_asgi, web_config


def _write_private(path, text):
    """Atomically write text to path readable by the owner only (0600)."""
    target = Path(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        try:
            f = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(fd)
            raise
        with f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        with contextlib.suppress(OSError):
            os.chmod(tmp_name, 0o600)
        for attempt in range(5):
            try:
                os.replace(tmp_name, str(target))
                break
            except PermissionError:
                if os.name != "nt" or attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise

def resolve_web_token(override, path):
    """The web UI token: the override, else the saved file, else a new one saved with mode 0600.

    An empty file counts as missing. Read errors other than a missing file propagate."""
    if override: return web_config.validate_web_token_chars(override)
    try: saved = Path(path).read_text(encoding="utf-8").strip()
    except FileNotFoundError: saved = ""
    if saved: return web_config.validate_web_token_chars(saved)
    token = secrets.token_urlsafe(32)
    _write_private(path, token + "\n")
    return token

WEB_AUTH_COOKIE = "crowdgpt_web_token"

_TOKEN_PAGE = (b"<!doctype html><meta charset=utf-8><title>CrowdGPT</title>"
               b"<form method=get action=/><p>Web UI token: <input name=\"token\" type=password autofocus>"
               b" <button>Open</button></p></form>"
               b"<p>Copy the <code>?token=</code> link from the client's log, the line starting with"
               b" <code>[web] open</code> (Docker: <code>docker logs crowdgpt</code>), or read the"
               b" <code>checkpoints/web_token</code> file. If <code>CROWDGPT_WEB_TOKEN</code> is set,"
               b" use that value.</p>")

def _token_matches(candidate, token):
    """Constant-time comparison; an empty or non-ASCII candidate never matches."""
    if not candidate: return False
    try: return hmac.compare_digest(candidate.encode("ascii"), token.encode("ascii"))
    except UnicodeEncodeError: return False

def _cookie_value(raw, name):
    """One cookie's value from a raw Cookie header, or None."""
    for part in raw.split(";"):
        k, _, v = part.strip().partition("=")
        if k == name: return v
    return None

def _safe_redirect_path(path):
    """Local single-slash ASCII redirect target; falls back to '/' for unsafe paths."""
    if (not isinstance(path, str) or not path.startswith("/") or path.startswith("//")
            or "\\" in path or not path.isascii()
            or any(ord(c) <= 0x20 or ord(c) >= 0x7F for c in path)):
        return "/"
    return path

class _TokenGate:
    """ASGI middleware: every HTTP request but /healthz needs the token as a Bearer header, the cookie
    or ?token= (which sets the cookie and redirects). Others get the token page on / or a 401."""
    def __init__(self, app, token):
        self.app, self.token = app, web_config.validate_web_token_chars(token)

    def _authorized(self, headers):
        """A matching Bearer header or cookie."""
        scheme, _, cred = headers.get("authorization", "").partition(" ")
        if scheme.lower() == "bearer" and _token_matches(cred.strip(), self.token): return True
        return _token_matches(_cookie_value(headers.get("cookie", ""), WEB_AUTH_COOKIE), self.token)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] == "/healthz":
            return await self.app(scope, receive, send)
        query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        if scope["method"] == "GET" and _token_matches((query.get("token") or [""])[0], self.token):
            # before the cookie check, so the token leaves the address bar even when the cookie is already set
            cookie = f"{WEB_AUTH_COOKIE}={self.token}; HttpOnly; SameSite=Strict; Path=/"
            location = _safe_redirect_path(scope["path"])
            return await web_asgi._respond(send, 303, [(b"location", location.encode("ascii")), (b"set-cookie", cookie.encode("ascii"))])
        if self._authorized({k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}):
            return await self.app(scope, receive, send)
        if scope["path"] == "/":
            return await web_asgi._respond(send, 401, [(b"content-type", b"text/html; charset=utf-8")], _TOKEN_PAGE)
        await web_asgi._respond(send, 401)
