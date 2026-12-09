"""The API object the dashboard page calls (pywebview js_api and the web UI) and its event sink."""
import json, logging, os, queue, threading, time

from ..core import launcher, errors, config, storage, filelog
from ..model import tokenizer
from ..device import hardware, placement, autopause, backend_setup
from ..transfer import network, upload
from . import update_policy
from ..training import rounds

log = logging.getLogger("client")


class PywebviewSink:
    """Delivers Api events to the desktop window: a bounded queue drained by one thread once the page has loaded."""
    def __init__(self, window, ready_event):
        self.window, self._ready = window, ready_event
        self._queue = queue.Queue(maxsize=2048)
        self._stuck = []     # evaluate_js calls that never returned
        threading.Thread(target=self._pump, daemon=True, name="ui-emit").start()

    def _eval(self, script, timeout=20.0):
        """evaluate_js with a deadline. One call that never returns (a web view that is reloading or has lost its
        surface) used to wedge the only pump thread for good: the page then never got another event, so a login
        button stayed frozen while training carried on in the background."""
        self._stuck = [t for t in self._stuck if t.is_alive()]
        if len(self._stuck) >= 4: return False        # the view is not answering: drop instead of piling up threads
        box = {}
        def _run():
            try: self.window.evaluate_js(script)
            except Exception as e: box["e"] = e
        th = threading.Thread(target=_run, daemon=True, name="ui-eval"); th.start(); th.join(timeout)
        if th.is_alive():
            self._stuck.append(th); log.warning(f"[ui] evaluate_js did not return within {timeout:.0f}s; skipping this event"); return False
        if "e" in box: log.warning(f"Emit failed: {box['e']}"); return False
        return True


    def send(self, ev, data):
        try: script = f"window.handleEvent({json.dumps(ev)}, {json.dumps(data)});"
        except Exception: return
        try: self._queue.put_nowait(script)
        except queue.Full: pass

    def _pump(self):
        self._ready.wait()
        time.sleep(0.1)
        while True:
            script = self._queue.get()
            self._eval(script)


class Api:
    def __init__(self):
        self.window = None; self.stop_event = threading.Event(); self.thread = None; self._activity_monitor = None
        self._hw_changed = False   # GPU/backend picked mid-run; _rs applies it before the next round
        self.auth_token = None; self.username = None; self.server_url = config.DEFAULT_SERVER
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
                    self._saved = {"token": j["token"], "username": j.get("username"), "server": j.get("server"), "remember": bool(j.get("remember"))}
                else:
                    storage.AUTH_TOKEN_FILE.unlink(missing_ok=True)
        except Exception: pass
        self._backend_file = storage.CHECKPOINT_DIR / "selected_backend.json"; saved = None
        try:
            if self._backend_file.exists(): saved = json.loads(self._backend_file.read_text()).get("backend")
        except Exception: pass
        # Lazy: no accelerator probing on the UI thread. The verdict comes from a
        # child process (hw_probe) plus a disk cache, so the window paints instantly.
        self.selected_backend = saved or "auto"
        self._initial_backend = self.selected_backend
        self._vram_file = storage.CHECKPOINT_DIR / "selected_vram.json"; self.vram_gb = 0.0
        try:
            if self._vram_file.exists(): self.vram_gb = max(0.0, float(json.loads(self._vram_file.read_text()).get("vram_gb", 0) or 0))
        except Exception: pass

    _sinks = ()  # class default: an Api built with __new__ (tests) has no sinks
    max_rounds = 0  # the web entry point sets it from --rounds; 0 = no cap
    no_update = False  # the web entry point sets it from --no-update

    def _add_sink(self, sink):
        self._sinks = [*self._sinks, sink]  # copy-on-write: emit() iterates a stable snapshot

    def emit(self, ev, data):
        if not self._sinks: return
        if ev in ('log', 'status'):
            filelog._FILE_EVENTS.info("[%s] %s", ev, data)
            try: print(f"[EMIT {ev}] {data}", flush=True)
            except Exception: pass
        if ev == 'preview_loss':
            n = time.time()
            if n - self._lp < 0.4: return
            self._lp = n
        if ev == 'stats':
            n = time.time()
            if n - getattr(self, "_last_stats_emit", 0.0) < 0.10: return
            self._last_stats_emit = n
        try: data = config.sanitize_for_json(data)
        except Exception: return
        for sink in self._sinks:
            try: sink.send(ev, data)
            except Exception as e: log.warning(f"Emit to {type(sink).__name__} failed: {e}")

    def _mark_ui_ready(self):
        if self._ui_ready.is_set():
            # The page loaded AGAIN (a reload, a recovered web view): it starts on the login screen, so put the
            # session back instead of leaving a login form over a client that is still signed in and training.
            # The first 8 s are the normal double notification (loaded event + fallback timer), not a reload.
            if time.time() - getattr(self, "_ui_ready_at", 0.0) > 8.0 and (self.auth_token or self.username):
                try:
                    self.emit('login_success', {'username': self.username or 'anonymous', 'autologin': True})
                    self.get_backends()
                    if self.thread is not None and self.thread.is_alive(): self.emit('started', {})
                except Exception as e: log.warning(f"[ui] could not restore the session after a page reload: {e}")
            return
        self._ui_ready_at = time.time()
        self._ui_ready.set()
        log.info("[ui] page loaded; starting emit pump and training thread")
        try: self.get_update_policy()
        except Exception: pass
        saved, resume = self._saved, self._resume
        try:
            if saved and saved.get("token"):                       # remember-me ticked, or update-resume
                self.auth_token = saved["token"]; self.username = saved.get("username")
                if saved.get("server"): self.server_url = saved["server"]
                self.emit('login_success', {'username': self.username or 'restored', 'autologin': True})
            elif resume:                                            # update-resume of an anonymous session
                self.auth_token = None; self.username = "anonymous"
                self.emit('login_success', {'username': 'anonymous', 'autologin': True})
            else:
                return                                              # normal start: login screen, nothing runs
            if resume and (self.thread is None or not self.thread.is_alive()):
                self.emit('log', "🔄 Updated — resuming training"); self.start()
        except Exception as e: log.warning(f"[auth] auto-login failed: {e}")

    def get_backends(self):
        """Non-blocking. Serve the cache; a cold cache is filled by a child process."""
        cached = hardware._BACKEND_CACHE.get("available")
        probing = cached is None
        self.emit('backends', {'available': cached or {"cpu": True},
                               'current': self.selected_backend, 'probing': probing})
        self.emit('vram', {'current': self.vram_gb})
        gpus = hardware._BACKEND_CACHE.get("gpus") or []
        saved = hardware._load_saved_gpu_idx()
        if not gpus:
            current = 0
        elif saved is None or not any(g["idx"] == saved for g in gpus):
            current = gpus[0]["idx"]
        else:
            current = saved
        self.emit('gpus', {'list': gpus, 'current': current})
        if probing:
            hardware.probe_backends_async(self)

    def set_gpu(self, idx):
        try:
            idx = int(idx)
        except (TypeError, ValueError):
            return
        if storage._GPU_PIN is not None:   # a --web --gpu worker: its GPU is its identity, and the saved choice is the window's
            self.emit('log', f"This worker is pinned to GPU {storage._GPU_PIN} by --gpu; start another worker for GPU {idx}.")
            self.get_backends(); return
        hardware._save_saved_gpu_idx(idx)
        busy = self.thread is not None and self.thread.is_alive()
        if busy: self._hw_changed = True   # _rs sets the device up again before the next round
        self.emit('log', f"GPU → {idx}" + (" (applies from the next round)" if busy else ""))
        self.get_backends()

    def set_vram(self, gb):
        try: gb = max(0.0, float(gb))
        except (TypeError, ValueError): gb = 0.0
        self.vram_gb = gb
        try: self._vram_file.write_text(json.dumps({"vram_gb": gb}))
        except Exception: pass
        placement.apply_vram_override(gb); busy = self.thread is not None and self.thread.is_alive()
        self.emit('log', f"VRAM limit: {'Auto' if gb <= 0 else f'{gb:g} GB'}" + (" (applies from the next round)" if busy else ""))

    def set_backend(self, backend_name):
        self.selected_backend = backend_name
        try: self._backend_file.write_text(json.dumps({"backend": backend_name}))
        except Exception: pass
        self.get_backends()
        if self.thread and self.thread.is_alive():
            self._hw_changed = True   # the current round finishes on the old backend
            self.emit('log', f"Backend → {backend_name} (applies from the next round)")

    def login(self, s, u, p, remember=False):
        self.server_url = s or self.server_url
        threading.Thread(target=self._do_login, args=(u, p, bool(remember)), daemon=True).start()

    def _do_login(self, u, p, remember=False):
        tok, err = network.do_login(self.server_url, u, p)
        if tok:
            self.auth_token = tok; self.username = u
            try: storage._save_auth_token(self.server_url, u, tok, remember)
            except Exception: pass
            self.emit('login_success', {'username': u})
        else: self.emit('login_error', {'code': err or 'login_failed'})

    def register(self, s, u, email, p, remember=False):
        self.server_url = s or self.server_url
        threading.Thread(target=self._do_register, args=(u, email, p, bool(remember)), daemon=True).start()

    def _do_register(self, u, email, p, remember=False):
        tok, err = network.do_register(self.server_url, u, email, p)
        if tok:
            self.auth_token = tok; self.username = u
            try: storage._save_auth_token(self.server_url, u, tok, remember)
            except Exception: pass
            self.emit('login_success', {'username': u})
        else: self.emit('login_error', {'code': _GUI_REGISTER_CODES.get(err, err or 'register_failed')})

    def login_anon(self):
        self.auth_token = None; self.username = "anonymous"
        try: storage.AUTH_TOKEN_FILE.unlink(missing_ok=True)
        except Exception: pass
        self.emit('login_success', {'username': 'anonymous'})

    def _stop_activity_monitor(self):
        m = getattr(self, '_activity_monitor', None)
        if m is not None:
            try: m.stop()
            except Exception: pass
            self._activity_monitor = None

    def start(self):
        if self.thread and self.thread.is_alive():
            if self.stop_event.is_set():
                self.emit('log', "Previous run is still shutting down — press Start again in a moment."); self.emit('start_refused', {})
            return
        self._stop_activity_monitor()
        self.stop_event.clear()
        if autopause._activity_pause_enabled():
            self._activity_monitor = autopause.UserActivityMonitor(self.stop_event, self.emit)
            self._activity_monitor.start()
        self.thread = threading.Thread(target=self._rs, daemon=True)
        self.thread.start()
        self.emit('started', {})

    def stop(self):
        self.stop_event.set()
        self._stop_activity_monitor()
        self.emit('stopped', {})
    def set_ui_pref(self, key, value):
        """Called by the desktop page when the theme, custom CSS or tab icon changes."""
        storage._save_ui_pref(key, value)

    # ---- update consent ----
    def get_update_policy(self):
        self.emit('update_policy', {"mode": "off" if self.no_update else update_policy._update_mode(),
                                    "current": launcher.CLIENT_VERSION, "managed": self.no_update})

    def set_update_policy(self, mode):
        if self.no_update:
            return
        saved = update_policy._save_update_mode(mode)
        if not saved: return
        self.emit('log', f"Update policy: {saved}")
        self.emit('update_policy', {"mode": update_policy._update_mode(), "current": launcher.CLIENT_VERSION})
        if saved != "off" and not (self.thread is not None and self.thread.is_alive()):
            threading.Thread(target=lambda: self._check_updates_between_rounds(), daemon=True, name="update-check").start()

    def update_now(self):
        """'Update now' from the notice: idle -> install and restart; training -> install at the end of the round."""
        if self.no_update:
            return
        training = self.thread is not None and self.thread.is_alive()
        if training:
            update_policy._UPDATE_APPROVED.set()
            self.emit('log', "Update approved: it installs when the current round ends."); return
        def _run():
            try:
                for _ in range(600):                      # never restart over an in-flight upload
                    if not upload._upload_active(): break
                    time.sleep(1)
                if launcher.check_for_update():
                    self.emit('log', "🔄 Updated to a new version, restarting..."); time.sleep(1.5); launcher._restart_self(resume_training=False)
                else: self.emit('log', "No update was installed (none available, or it failed signature verification).")
            except Exception as e: self.emit('log', f"Update failed: {e}")
        threading.Thread(target=_run, daemon=True, name="update-now").start()

    def open_github(self, url=None):
        import webbrowser
        u = str(url or update_policy.GITHUB_URL)
        if u != update_policy.GITHUB_URL and not u.startswith(update_policy.GITHUB_URL + "/"): u = update_policy.GITHUB_URL
        try: webbrowser.open(u)
        except Exception as e: log.warning(f"[ui] could not open browser: {e}")

    def logout(self):
        self.stop_event.set()                                      # stops training after the current step; a new login can't start until it has ended
        self._stop_activity_monitor()
        self.auth_token = None; self.username = None
        try: storage.AUTH_TOKEN_FILE.unlink(missing_ok=True)
        except Exception: pass
        self.emit('log', "Logged out.")
        self.emit('logged_out', {})
    def _check_updates_between_rounds(self):
        if not self.no_update: update_policy._check_updates_between_rounds(self.emit)

    def _round_cap_reached(self, round_count):
        if not self.max_rounds or round_count < self.max_rounds: return False
        self.emit('log', f"Reached {self.max_rounds} rounds."); return True

    def _rs(self):
        tokenizer.start_tokenizer_loader()
        if hardware._GUI_MODE and hardware._HW_PROBE.get("data") is None:
            hardware.hw_probe(warm=True)
        self._hw_changed = False
        try: backend_setup._do_backend_setup(self.selected_backend, self.vram_gb, self.emit)
        except Exception as e:
            self.emit('log', f"Error: {e}"); self.emit('status', 'idle'); return
        round_count = 0; fails = 0
        while not self.stop_event.is_set():
            if self._hw_changed:   # GPU or backend picked during the last round: switch between rounds
                self._hw_changed = False
                try: backend_setup._do_backend_setup(self.selected_backend, self.vram_gb, self.emit)
                except Exception as e:
                    self.emit('log', f"Error: {e}"); self.emit('status', 'idle'); return
            if not backend_setup._gpu_preflight(self.vram_gb, self.stop_event, self.emit): break
            round_count += 1; placement.apply_vram_override(self.vram_gb)
            self.emit('log', f"{'='*40}\nStarting Round Cycle #{round_count}\n{'='*40}")
            try: rounds.run_single_round_wrapper(self.server_url, self.auth_token, self.stop_event, self.emit)
            except errors.AuthRejected:
                self.auth_token = None; self.emit('status', 'idle'); self.emit('log', "🔒 Session expired — please log in again.")
                try: storage.AUTH_TOKEN_FILE.unlink(missing_ok=True)
                except Exception: pass
                self.emit('logged_out', {}); break
            except errors.CoordinatorRejected as e:
                if e.status == 426:
                    self.emit('log', f"⛔ This client version is no longer accepted ({e}). Training stopped — checking for an update; if none installs, update the client and press Start again.")
                    self._check_updates_between_rounds()       # installs and restarts if a signed update exists
                else:                                          # 403: the reason may be temporary (e.g. a timed subnet block)
                    self.emit('log', f"⛔ The coordinator refused to hand out work ({e}). Training stopped — press Start again once this is resolved.")
                self.emit('status', 'idle'); return            # idle last: Start must not be re-enabled while the check runs
            except errors.CohortAbort as e:
                self.emit('log', f"Training stopped: {e} Choose another backend or retry when compatible work is available.")
                self.emit('status', 'idle')
                return
            except errors.ArchIncompatible as e:
                self.emit('status', 'idle'); self.emit('log', f"⛔ Cannot train: {e}. Fix the PyTorch/GPU mismatch above, or pick a different GPU/backend, then press Start again."); break
            except KeyboardInterrupt: self.stop_event.set(); break
            except Exception as e:
                import traceback; tb = traceback.format_exc()
                for ln in tb.splitlines()[-14:]: self.emit('log', ln)
                self.emit('log', f"Round failed: {e}")
                fails += 1
            else: fails = 0
            if self.stop_event.is_set(): break
            if self._round_cap_reached(round_count): break
            wait_s = 10 if not fails else min(10 * 2 ** (fails - 1), 300)     # back off on repeated failures: each retry re-downloads the weights
            self._check_updates_between_rounds(); self.emit('status', 'waiting')
            self.emit('log', f"✅ Round complete. Auto-relaunching next round in {wait_s}s..." if not fails
                      else f"⚠️ Round failed ({fails} in a row). Retrying in {wait_s}s...")
            for _ in range(wait_s):
                if self.stop_event.is_set(): break
                time.sleep(1)
        self.emit('status', 'idle'); self.emit('log', "👋 Training stopped by user.")


# The desktop UI predates these codes; keep its generic registration message.
_GUI_REGISTER_CODES = {
    "account_conflict": "register_failed",
    "rate_limited": "register_failed",
    "server_error": "register_failed",
}
