"""The dashboard API's training control: start, stop, and the loop that runs the rounds."""
import threading, time
from crowdgpt.client.core import errors, storage
from crowdgpt.client.device import device_state, hwprobe, vram_budget, autopause, backend_setup, low_vram, burn_backend
from crowdgpt.client.model import tokenizer
from crowdgpt.client.app import update_policy
from crowdgpt.client.training import broker_verify, rounds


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
            self.emit('status', 'idle')
            if self.stop_event.is_set() or (
                    getattr(self, "stop_after_current_event", None) is not None
                    and self.stop_after_current_event.is_set()):
                self.emit('log', "👋 Training stopped by user.")
            else:
                self.emit('log', f"👋 {burn_backend.engine_name(self.selected_backend)} training stopped.")

    def _round_cap_reached(self, round_count):
        if not self.max_rounds or round_count < self.max_rounds: return False
        self.emit('log', f"Reached {self.max_rounds} rounds."); return True

    def _rs(self):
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
        round_count = 0; fails = 0
        while not self.stop_event.is_set():
            if pending(): self.emit('log', "⏹ Stopping as requested (stop after current task)."); break
            if self._hw_changed:   # GPU or backend picked during the last round: switch between rounds
                self._hw_changed = False
                try: backend_setup._do_backend_setup(self.selected_backend, self.vram_gb, self.emit)
                except Exception as e:
                    self.emit('log', f"Error: {e}"); self.emit('status', 'idle'); return
            if not backend_setup._gpu_preflight(self.vram_gb, self.stop_event, self.emit): break
            if pending(): self.emit('log', "⏹ Stopping as requested (stop after current task)."); break
            round_count += 1; vram_budget.apply_vram_override(self.vram_gb)
            self.emit('log', f"{'='*40}\nStarting Round Cycle #{round_count}\n{'='*40}")
            _round_result = None
            try: _round_result = rounds.run_single_round_wrapper(self.server_url, self.auth_token, self.stop_event, self.emit, stop_after=sac)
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
            except errors.CohortMemoryAbort as e:
                if not low_vram._low_vram_fallback_ok():
                    self.emit('log', f"Training stopped: {e} Choose another backend or retry when compatible work is available.")
                    self.emit('status', 'idle')
                    return
                self.emit('log', f"⚠️ {e} Switching to the low-VRAM mode (VRAM ≤ {low_vram.LOW_VRAM_GB:g} GB) from the next round.")
                self.set_vram(low_vram.LOW_VRAM_GB); self.emit('vram', {'current': self.vram_gb})
                self._hw_changed = True; fails += 1
            except errors.CohortKernelAbort as e:
                self.emit('log', f"⚠️ {e}")
                self._hw_changed = True; fails += 1
            except errors.CohortAbort as e:
                self.emit('log', f"Training stopped: {e} Choose another backend or retry when compatible work is available.")
                self.emit('status', 'idle')
                return
            except errors.ArchIncompatible as e:
                self.emit('status', 'idle'); self.emit('log', f"⛔ Cannot train: {e}. Fix the PyTorch/GPU mismatch above, or pick a different GPU/backend, then press Start again."); return
            except KeyboardInterrupt: self.stop_event.set(); break
            except Exception as e:
                import traceback; tb = traceback.format_exc()
                for ln in tb.splitlines()[-14:]: self.emit('log', ln)
                self.emit('log', f"Round failed: {e}")
                fails += 1
            else:
                if _round_result == broker_verify.VERIFY_ROUND_FAILED:
                    pass
                else:
                    fails = 0
            if self.stop_event.is_set(): break
            if pending(): self.emit('log', "⏹ Stopping after the current task (as requested)."); break
            if _round_result in (broker_verify.VERIFY_ROUND_RESULT, broker_verify.VERIFY_ROUND_FAILED):
                # Do not count a 2-4s forward-only broker verify job against max_rounds
                # or stall the volunteer through the 10s inter-round countdown.
                round_count -= 1
                self._check_updates_between_rounds(); self.emit('status', 'waiting')
                if _round_result == broker_verify.VERIFY_ROUND_FAILED and not self.stop_event.is_set():
                    time.sleep(1)
                continue
            if self._round_cap_reached(round_count): break
            wait_s = 10 if not fails else min(10 * 2 ** (fails - 1), 300)     # back off on repeated failures: each retry re-downloads the weights
            self._check_updates_between_rounds(); self.emit('status', 'waiting')
            self.emit('log', f"✅ Round complete. Auto-relaunching next round in {wait_s}s..." if not fails
                      else f"⚠️ Round failed ({fails} in a row). Retrying in {wait_s}s...")
            for _ in range(wait_s):
                if self.stop_event.is_set() or pending(): break
                time.sleep(1)
        if getattr(self, "_restart_pending", False):
            self.emit('status', 'waiting')
            self.emit('log', "↻ Restarting training with the new backend…")
            return
        if getattr(self,"_lab",None) and pending() and not fails:
            self._lab.boundary = True
        monitor = getattr(self, "_activity_monitor", None)
        paused = monitor is not None and monitor._fired        # it sets stop_event too, and has logged its reason
        by_user = not paused and (self.stop_event.is_set() or pending())
        self.emit('status', 'idle'); self.emit('log', "👋 Training stopped by user." if by_user else "👋 Training stopped.")
