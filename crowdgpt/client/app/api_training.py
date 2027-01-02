"""The dashboard API's training control: start, stop, and the loop that runs the rounds."""
import threading
from crowdgpt.client.core import errors, storage
from crowdgpt.client.device import device_state, hwprobe, autopause, backend_setup, low_vram, burn_backend
from crowdgpt.client.model import tokenizer
from crowdgpt.client.app import session_loop, update_policy


class TrainingControl:
    """Dashboard calls that start and stop training, and the loop that runs the rounds."""

    def _stop_activity_monitor(self):
        m = getattr(self, '_activity_monitor', None)
        if m is not None:
            try: m.stop()
            except Exception: pass
            self._activity_monitor = None

    def start(self):
        lab = getattr(self, "_lab", None)
        if lab is None:
            return self._start_training()
        with lab.lock:
            if lab.busy() or lab.closing:
                self.emit("log", "Cancel the SENECA job before starting training.")
                self.emit("start_refused", {})
                return
            return self._start_training()

    def _desktop_rounds(self):
        try:
            self._rs()
        finally:
            self._lab.training_ended()

    def _start_training(self):
        if self.thread and self.thread.is_alive():
            if self.stop_event.is_set():
                self.emit('log', "Previous run is still shutting down — press Start again in a moment."); self.emit('start_refused', {})
            return
        if update_policy._REPAIR_RUNNING.locked():      # the client restarts when the repair ends
            self.emit('log', "A repair is in progress: training can start again after the restart."); self.emit('start_refused', {}); return
        self._stop_activity_monitor()
        self.stop_event.clear()
        _sac = getattr(self, "stop_after_current_event", None)
        if _sac is None: _sac = self.stop_after_current_event = threading.Event()
        _sac.clear()
        if autopause._activity_pause_enabled():
            self._activity_monitor = autopause.UserActivityMonitor(self.stop_event, self.emit)
            self._activity_monitor.start()
        self.thread = threading.Thread(target=self._desktop_rounds if getattr(self,"_lab",None) else self._rs, daemon=True)
        self.thread.start()
        self.emit('started', {})

    def stop(self):
        self._restart_pending = False
        if getattr(self,"_lab",None):
            self._lab.abort()
        self.stop_event.set()
        _sac = getattr(self, "stop_after_current_event", None)
        if _sac is not None: _sac.clear()
        self._stop_activity_monitor()
        self.emit('stopped', {})
    def _restart_training(self):
        """Stop the current run and start a fresh one after a mid-run backend change."""
        if getattr(self,"_lab",None):
            self._lab.abort()
        t = getattr(self, "thread", None)
        if t is None or not t.is_alive():
            self.start(); return
        self._restart_pending = True
        self.stop_event.set()
        _sac = getattr(self, "stop_after_current_event", None)
        if _sac is not None: _sac.clear()
        self._stop_activity_monitor()
        self.emit('stopped', {})
        def _relaunch():
            t.join()
            if not getattr(self, "_restart_pending", False) or getattr(self, "thread", None) is not t:
                return
            self._restart_pending = False
            self.start()
        threading.Thread(target=_relaunch, daemon=True, name="restart-training").start()
    def stop_after_current(self):
        """Toggle 'stop after the current task': set/clear the deferred flag the
        round loop checks between tasks. Never touches stop_event, so the
        current round trains and uploads normally."""
        lab = getattr(self, "_lab", None)
        if lab and lab.busy():
            owned = lab.owns_stop
            lab.abort()
            if owned:
                return
        ev = getattr(self, "stop_after_current_event", None)
        if ev is None:
            self.stop_after_current_event = ev = threading.Event()
        if not (getattr(self, "thread", None) is not None and self.thread.is_alive()):
            self.emit('log', "Stop after current task: nothing is running.")
            return
        if ev.is_set():
            ev.clear()
            self.emit('log', "▶ Stop-after-current cancelled; training continues.")
            self.emit('stop_after_current', {'pending': False})
        else:
            ev.set()
            self.emit('log', "⏹ Stop after current task armed: training stops when the current task finishes. Click again to cancel.")
            self.emit('stop_after_current', {'pending': True})

    def _check_updates_between_rounds(self):
        if self.no_update: return
        training = getattr(self, "thread", None) is threading.current_thread()
        update_policy._check_updates_between_rounds(self.emit, (lambda: self.stop_event.is_set() or self.stop_after_current_event.is_set()) if training else None,
                                                resume=lambda: self.thread is not None and self.thread.is_alive())

    def _run_burn_session(self):
        self.emit('status', 'waiting')
        rc = burn_backend.run_session(
            self.selected_backend,
            server=self.server_url,
            token=self.auth_token,
            anon=(self.username == "anonymous" or not self.auth_token),
            max_rounds=self.max_rounds,
            vram_gb=self.vram_gb,
            stop_event=self.stop_event,
            stop_after_event=getattr(self, "stop_after_current_event", None),
            emit=self.emit,
        )
        if rc == 2:
            self.emit('status', 'idle')
            self.auth_token = None
            try: storage.AUTH_TOKEN_FILE.unlink(missing_ok=True)
            except Exception: pass
            self.emit('log', "🔒 Session expired — please log in again.")
            self.emit('logged_out', {})
        elif getattr(self, "_restart_pending", False):
            self.emit('status', 'waiting')
            self.emit('log', "↻ Restarting training with the new backend…")
        else:
            by_user = self.stop_event.is_set() or (
                getattr(self, "stop_after_current_event", None) is not None
                and self.stop_after_current_event.is_set())
            # The engine runs every task in one process, so nothing checked for updates in between. A refused
            # version (HTTP 426) also ends it here: look now, before idle re-enables Start. Not after a reached
            # --rounds cap, where a restart would train again.
            if not by_user and not (self.max_rounds and rc == 0):
                self._check_updates_between_rounds()
            self.emit('status', 'idle')
            if by_user:
                self.emit('log', "👋 Training stopped by user.")
            else:
                self.emit('log', f"👋 {burn_backend.engine_name(self.selected_backend)} training stopped.")

    def _round_cap_reached(self, round_count):
        if not self.max_rounds or round_count < self.max_rounds: return False
        self.emit('log', f"Reached {self.max_rounds} rounds."); return True

    def _rs(self):
        # The activity monitor belongs to the run: it must not outlive the round loop,
        # or it fires "Paused: ..." on an idle client and its "stopped" event wedges the
        # dashboard's Start button (no later "status idle" can ever come to unlock it).
        try:
            self._rs_loop()
        finally:
            self._stop_activity_monitor()

    def _rs_loop(self):
        sac = getattr(self, "stop_after_current_event", None)
        if sac is None: sac = self.stop_after_current_event = threading.Event()
        pending = lambda: sac.is_set()
        tokenizer.PREVIEW_ENABLED = not self.no_tokenizer
        if not self.no_tokenizer: tokenizer.start_tokenizer_loader()
        if device_state._GUI_MODE and hwprobe._HW_PROBE.get("data") is None:
            hwprobe.hw_probe(warm=True)
        self._hw_changed = False
        try: backend_setup._do_backend_setup(self.selected_backend, self.vram_gb, self.emit)
        except Exception as e:
            self.emit('log', f"Error: {e}"); self.emit('status', 'idle'); return
        if burn_backend.is_burn_backend(self.selected_backend):
            self._run_burn_session()
            return
        def _prepare():
            if not self._hw_changed: return True
            self._hw_changed = False
            try: backend_setup._do_backend_setup(self.selected_backend, self.vram_gb, self.emit); return True
            except Exception as e: self.emit('log', f"Error: {e}"); self.emit('status', 'idle'); return False

        def _low_vram(_e):
            self.set_vram(low_vram.LOW_VRAM_GB); self.emit('vram', {'current': self.vram_gb})
            self._hw_changed = True; return True

        def _round_error(e, tb):
            for ln in tb.splitlines()[-14:]: self.emit('log', ln)
            self.emit('log', f"Round failed: {e}")

        def _wait_start(wait_s, fails):
            self.emit('status', 'waiting')
            self.emit('log', f"✅ Round complete. Auto-relaunching next round in {wait_s}s..." if not fails
                      else f"⚠️ Round failed ({fails} in a row). Retrying in {wait_s}s...")

        try:
            result = session_loop.run_round_loop(
                server_url=self.server_url, get_auth_token=lambda: self.auth_token,
                get_vram_gb=lambda: self.vram_gb, stop_event=self.stop_event, emit=self.emit,
                stop_after=sac, prepare_round=_prepare,
                on_round_start=lambda _rc, cyc: self.emit('log', f"{'='*40}\nStarting Round Cycle #{cyc}\n{'='*40}"),
                on_low_vram_switch=_low_vram,
                on_kernel_abort=lambda _e: setattr(self, "_hw_changed", True),
                on_round_error=_round_error, round_cap_reached=self._round_cap_reached,
                on_between_rounds_update=self._check_updates_between_rounds, on_wait_start=_wait_start,
            )
        except errors.AuthRejected:
            self.auth_token = None; self.emit('status', 'idle'); self.emit('log', "🔒 Session expired — please log in again.")
            try: storage.AUTH_TOKEN_FILE.unlink(missing_ok=True)
            except Exception: pass
            self.emit('logged_out', {}); return
        except errors.CoordinatorRejected as e:
            if e.status == 426:
                self.emit('log', f"⛔ This client version is no longer accepted ({e}). Training stopped — checking for an update; if none installs, update the client and press Start again.")
                self._check_updates_between_rounds()       # installs and restarts if a signed update exists
            else:                                          # 403: the reason may be temporary (e.g. a timed subnet block)
                self.emit('log', f"⛔ The coordinator refused to hand out work ({e}). Training stopped — press Start again once this is resolved.")
            self.emit('status', 'idle'); return            # idle last: Start must not be re-enabled while the check runs
        except errors.CohortAbort as e:
            self.emit('log', f"Training stopped: {e} Choose another backend or retry when compatible work is available.")
            self.emit('status', 'idle'); return
        except errors.ArchIncompatible as e:
            self.emit('status', 'idle'); self.emit('log', f"⛔ Cannot train: {e}. Fix the PyTorch/GPU mismatch above, or pick a different GPU/backend, then press Start again."); return
        if result.setup_failed: return
        if getattr(self, "_restart_pending", False):
            self.emit('status', 'waiting')
            self.emit('log', "↻ Restarting training with the new backend…")
            return
        if getattr(self,"_lab",None) and pending() and not result.consecutive_failures:
            self._lab.boundary = True
        monitor = getattr(self, "_activity_monitor", None)
        paused = monitor is not None and monitor._fired        # it sets stop_event too, and has logged its reason
        by_user = not paused and (self.stop_event.is_set() or pending())
        self.emit('status', 'idle'); self.emit('log', "👋 Training stopped by user." if by_user else "👋 Training stopped.")
