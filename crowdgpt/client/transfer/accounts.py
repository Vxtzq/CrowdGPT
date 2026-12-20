"""Login, registration, the saved session token, and what to do when the coordinator rejects it."""

import json
import time

import requests

from crowdgpt.client.core import config, storage


def _save_auth_token(server, username, token, remember=True):
    storage._write_private(
        storage.AUTH_TOKEN_FILE,
        json.dumps(
            {
                "token": token,
                "username": username,
                "server": server,
                "remember": bool(remember),
            }
        ),
    )


def _clear_saved_token_if_matches(h):
    """Delete the saved session only when this request actually used it."""
    auth = (h or {}).get("Authorization", "")
    if not auth.startswith("Bearer "):
        return
    token = auth[7:].strip()
    if not token:
        return
    try:
        saved = json.loads(storage.AUTH_TOKEN_FILE.read_text()).get("token")
    except Exception:
        return
    if saved and saved == token:
        try:
            storage.AUTH_TOKEN_FILE.unlink(missing_ok=True)
        except OSError:
            pass


def do_login(srv, u, p):
    try:
        r = requests.post(f"{srv}/auth/login", json={"username": u, "password": p}, timeout=30)
        if r.status_code == 200:
            return r.json().get("token"), None
        return None, "invalid_credentials"
    except Exception:
        return None, "network"


def _register_error_code(r):
    """Map coordinator responses to stable codes the GUI and CLI can share."""
    detail = ""
    try:
        body = r.json()
        if isinstance(body, dict):
            detail = " ".join(str(body.get(k, "")) for k in ("detail", "error", "code", "message")).lower()
    except Exception:
        pass
    if "username" in detail and any(w in detail for w in ("exist", "taken", "already")):
        return "username_taken"
    if "email" in detail and any(w in detail for w in ("exist", "taken", "already", "registered")):
        return "email_taken"
    if "password" in detail and any(w in detail for w in ("weak", "short", "6", "length")):
        return "weak_password"
    if r.status_code == 429:
        return "rate_limited"
    if r.status_code == 409:
        return "account_conflict"
    if r.status_code == 400:
        return "invalid_input"
    if r.status_code >= 500:
        return "server_error"
    return "register_failed"


def do_register(srv, u, email, p):
    try:
        r = requests.post(f"{srv}/auth/register", json={"username": u, "password": p, "email": email}, timeout=30)
        if r.status_code == 200:
            try:
                tok = r.json().get("token")
            except Exception:
                return None, "server_error"
            return (tok, None) if tok else (None, "register_failed")
        return None, _register_error_code(r)
    except Exception:
        return None, "network"


def _auth_really_rejected(srv, h, emit=None):
    """A 401 on /fl/* can come from a proxy, a tunnel hiccup or a stale node, and used to log the user out and delete the
    saved session. Only three 401s in a row from the primary /auth/me count as a real rejection; a 200, a network
    error or a 5xx/429 means the session is fine."""
    token = (h or {}).get("Authorization") or ""
    if not token.startswith("Bearer "):
        return True
    base = str(srv or config.DEFAULT_SERVER).rstrip("/")
    for i in range(3):
        try:
            r = requests.get(f"{base}/auth/me", headers={"Authorization": token}, timeout=15)
        except Exception:
            return False
        if r.status_code != 401:
            return False
        if i < 2:
            time.sleep(3)
    return True


_AUTH_REJECTED_STATE = [0.0, 30.0]  # [last time, backoff s], shared across calls


def _wait_auth_rejected(se, emit, state=None):
    """The coordinator really refuses this session (three 401s from /auth/me). The user is never logged out for it:
    the saved session stays on disk and the dashboard stays up; the client keeps asking, backing off from 30 s to 5 min,
    so it resumes by itself once the server accepts the token again. Only the Logout button signs out."""
    if state is None:
        state = _AUTH_REJECTED_STATE
    now = time.time()
    if now - state[0] > 600:
        state[1] = 30.0  # a quiet spell resets the backoff
    state[0] = now
    emit("status", "waiting")
    emit(
        "log",
        f"⚠️ The server is not accepting your session right now (401). Staying signed in and retrying in {int(state[1])}s. "
        "If this persists, press Logout and sign in again.",
    )
    se.wait(state[1])
    state[1] = min(300.0, state[1] * 2)
