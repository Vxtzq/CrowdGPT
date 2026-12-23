"""The API object the dashboard page calls (pywebview js_api and the web UI)."""

import json
import logging
import os
import threading
import time

from crowdgpt.client.app import api_account, api_devices, api_training, api_updates, dash_glue
from crowdgpt.client.core import config, filelog, jsonsafe, storage, ui_prefs

log = logging.getLogger("client")


class Api(
    api_devices.DeviceSettings, api_account.AccountActions, api_training.TrainingControl, api_updates.UpdateActions
):
    def __init__(self):
        self._window = None
        self.stop_event = threading.Event()
        self.thread = None
        self._activity_monitor = None
        self.stop_after_current_event = threading.Event()
        self._hw_changed = False  # GPU/backend picked mid-run; _rs applies it before the next round
        self.auth_token = None
        self.username = None
        self.server_url = config.DEFAULT_SERVER
        self._lp = 0.0
        self._ui_ready = threading.Event()
        # v2.5: a saved session is used ONLY if "Remember me" was ticked, or if we just restarted because of an update
        # while training. A normal start without "Remember me" forgets the token and shows the login screen.
        self._saved = None
        self._resume = os.environ.pop("CROWDGPT_RESUME_TRAINING", "") == "1"
        try:
            if storage.AUTH_TOKEN_FILE.exists():
                j = json.loads(storage.AUTH_TOKEN_FILE.read_text())
                if j.get("token") and (j.get("remember") or self._resume):
                    self._saved = {
                        "token": j["token"],
                        "username": j.get("username"),
                        "server": j.get("server"),
                        "remember": bool(j.get("remember")),
                    }
                else:
                    storage.AUTH_TOKEN_FILE.unlink(missing_ok=True)
        except Exception:
            pass
        self._backend_file = storage.CHECKPOINT_DIR / "selected_backend.json"
        saved = None
        try:
            if self._backend_file.exists():
                saved = json.loads(self._backend_file.read_text()).get("backend")
        except Exception:
            pass
        # Lazy: no accelerator probing on the UI thread. The verdict comes from a
        # child process (hw_probe) plus a disk cache, so the window paints instantly.
        self.selected_backend = saved or "auto"
        self._initial_backend = self.selected_backend
        self._vram_file = storage.CHECKPOINT_DIR / "selected_vram.json"
        self.vram_gb = 0.0
        try:
            if self._vram_file.exists():
                self.vram_gb = max(0.0, float(json.loads(self._vram_file.read_text()).get("vram_gb", 0) or 0))
        except Exception:
            pass

    _sinks = ()  # class default: an Api built with __new__ (tests) has no sinks
    max_rounds = 0  # the web entry point sets it from --rounds; 0 = no cap
    no_update = False  # the web entry point sets it from --no-update
    no_tokenizer = False  # the web and window entry points set it from --no-tokenizer

    def _add_sink(self, sink):
        self._sinks = [*self._sinks, sink]  # copy-on-write: emit() iterates a stable snapshot

    def emit(self, ev, data):
        if not self._sinks:
            return
        if ev in ("log", "status"):
            filelog._FILE_EVENTS.info("[%s] %s", ev, data)
            try:
                print(f"[EMIT {ev}] {data}", flush=True)
            except Exception:
                pass
        if ev == "preview_loss":
            n = time.time()
            if n - self._lp < 0.4:
                return
            self._lp = n
        if ev == "stats":
            n = time.time()
            if n - getattr(self, "_last_stats_emit", 0.0) < 0.10:
                return
            self._last_stats_emit = n
        try:
            data = jsonsafe.sanitize_for_json(data)
        except Exception:
            return
        dash_glue._dash_observe(self, ev, data)
        for sink in self._sinks:
            try:
                sink.send(ev, data)
            except Exception as e:
                log.warning(f"Emit to {type(sink).__name__} failed: {e}")

    def _mark_ui_ready(self):
        if self._ui_ready.is_set():
            # The page loaded AGAIN (a reload, a recovered web view): it starts on the login screen, so put the
            # session back instead of leaving a login form over a client that is still signed in and training.
            # The first 8 s are the normal double notification (loaded event + fallback timer), not a reload.
            if time.time() - getattr(self, "_ui_ready_at", 0.0) > 8.0 and (self.auth_token or self.username):
                try:
                    self.emit("login_success", {"username": self.username or "anonymous", "autologin": True})
                    self.get_backends()
                    if self.thread is not None and self.thread.is_alive():
                        self.emit("started", {})
                except Exception as e:
                    log.warning(f"[ui] could not restore the session after a page reload: {e}")
            return
        self._ui_ready_at = time.time()
        self._ui_ready.set()
        log.info("[ui] page loaded; starting emit pump and training thread")
        try:
            self.get_update_policy()
        except Exception:
            pass
        saved, resume = self._saved, self._resume
        try:
            if saved and saved.get("token"):  # remember-me ticked, or update-resume
                self.auth_token = saved["token"]
                self.username = saved.get("username")
                if saved.get("server"):
                    self.server_url = saved["server"]
                self.emit("login_success", {"username": self.username or "restored", "autologin": True})
            elif resume:  # update-resume of an anonymous session
                self.auth_token = None
                self.username = "anonymous"
                self.emit("login_success", {"username": "anonymous", "autologin": True})
            else:
                return  # normal start: login screen, nothing runs
            if resume and (self.thread is None or not self.thread.is_alive()):
                self.emit("log", "🔄 Updated — resuming training")
                self.start()
        except Exception as e:
            log.warning(f"[auth] auto-login failed: {e}")

    def set_ui_pref(self, key, value):
        """Called by the desktop page when the theme, custom CSS or tab icon changes."""
        ui_prefs._save_ui_pref(key, value)
