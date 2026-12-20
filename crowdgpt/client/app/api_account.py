"""The dashboard API's account actions: sign in, register, anonymous, sign out."""

import threading

from crowdgpt.client.core import storage
from crowdgpt.client.transfer import accounts


class AccountActions:
    """Dashboard calls that sign in, register, continue anonymously and sign out."""

    def login(self, s, u, p, remember=False):
        self.server_url = s or self.server_url
        threading.Thread(target=self._do_login, args=(u, p, bool(remember)), daemon=True).start()

    def _do_login(self, u, p, remember=False):
        tok, err = accounts.do_login(self.server_url, u, p)
        if tok:
            self.auth_token = tok
            self.username = u
            try:
                accounts._save_auth_token(self.server_url, u, tok, remember)
            except Exception:
                pass
            self.emit("login_success", {"username": u})
        else:
            self.emit("login_error", {"code": err or "login_failed"})

    def register(self, s, u, email, p, remember=False):
        self.server_url = s or self.server_url
        threading.Thread(target=self._do_register, args=(u, email, p, bool(remember)), daemon=True).start()

    def _do_register(self, u, email, p, remember=False):
        tok, err = accounts.do_register(self.server_url, u, email, p)
        if tok:
            self.auth_token = tok
            self.username = u
            try:
                accounts._save_auth_token(self.server_url, u, tok, remember)
            except Exception:
                pass
            self.emit("login_success", {"username": u})
        else:
            self.emit("login_error", {"code": _GUI_REGISTER_CODES.get(err, err or "register_failed")})

    def login_anon(self):
        self.auth_token = None
        self.username = "anonymous"
        try:
            storage.AUTH_TOKEN_FILE.unlink(missing_ok=True)
        except Exception:
            pass
        self.emit("login_success", {"username": "anonymous"})

    def logout(self):
        self.stop_event.set()  # stops training after the current step; a new login can't start until it has ended
        _sac = getattr(self, "stop_after_current_event", None)
        if _sac is not None:
            _sac.clear()
        self._stop_activity_monitor()
        self.auth_token = None
        self.username = None
        try:
            storage.AUTH_TOKEN_FILE.unlink(missing_ok=True)
        except Exception:
            pass
        self.emit("log", "Logged out.")
        self.emit("logged_out", {})


# The desktop UI predates these codes; keep its generic registration message.
_GUI_REGISTER_CODES = {
    "account_conflict": "register_failed",
    "rate_limited": "register_failed",
    "server_error": "register_failed",
}
