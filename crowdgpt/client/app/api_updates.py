"""The dashboard API's update actions."""
import logging, os, subprocess, sys, threading, time
from crowdgpt.client.core import launcher
from crowdgpt.client.transfer import upload
from crowdgpt.client.app import update_policy

log = logging.getLogger("client")


class UpdateActions:
    """Dashboard calls about updates: the policy, updating now, opening the project page."""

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

    def check_update_now(self):
        """Manual 'Check for updates' action; returns a result dict for the Update settings dialog."""
        if self.no_update:
            return {"status": "managed", "current": launcher.CLIENT_VERSION}
        with launcher._UPDATE_LOCK:
            version, _files, kind, reason = launcher._newer_release_full()
        if version:
            return {"status": "available", "current": launcher.CLIENT_VERSION, "version": version}
        if kind:
            return {"status": "error", "current": launcher.CLIENT_VERSION, "kind": kind, "reason": reason}
        return {"status": "up_to_date", "current": launcher.CLIENT_VERSION}

    def install_update_now(self):
        """Manual 'Install update' action: installs when idle, or defers to the round end while training.
        A second click while the restart thread is already scheduled does not download or start another one."""
        if self.no_update:
            return {"status": "managed", "current": launcher.CLIENT_VERSION}
        with launcher._UPDATE_LOCK:
            if getattr(self, "_update_restart_scheduled", False):
                return {"status": "installing", "current": launcher.CLIENT_VERSION,
                        "version": getattr(self, "_update_restart_version", None)}
            version, files, kind, reason = launcher._newer_release_full()
            if not version:
                if kind:
                    return {"status": "error", "current": launcher.CLIENT_VERSION, "kind": kind, "reason": reason}
                return {"status": "up_to_date", "current": launcher.CLIENT_VERSION}
            training = getattr(self, "thread", None) is not None and getattr(self, "thread").is_alive()
            if training:
                update_policy._UPDATE_APPROVED.set()
                self.emit('log', f"Update {version} approved: it installs when the current round ends.")
                return {"status": "deferred", "current": launcher.CLIENT_VERSION, "version": version}
            if not launcher._apply_update(files):
                _kind, _reason = launcher._update_last_error()
                if _kind in ("", "none"): _kind = "refused"
                return {"status": "error", "current": launcher.CLIENT_VERSION, "kind": _kind,
                        "reason": _reason or "could not write update files"}
            self._update_restart_scheduled = True
            self._update_restart_version = version
        def _clear_scheduled():
            with launcher._UPDATE_LOCK:
                self._update_restart_scheduled = False
        def _defer_before_restart():
            # Training may have been started while the update was being written: then apply the update at
            # the end of the round (the running loop checks _UPDATE_APPROVED) instead of restarting over it.
            thread = getattr(self, "thread", None)
            if thread is not None and thread.is_alive():
                update_policy._UPDATE_APPROVED.set()
                self.emit('log', f"Update {version} approved: it installs when the current round ends.")
                return True
            # An upload or a repair started meanwhile: the files are written, but restarting now would
            # interrupt it. Leave it for the next manual click (or the next client start).
            if update_policy._training_or_busy(self):
                self.emit('log', "Update installed; it will apply once the current work finishes.")
                return True
            return False
        def _run():
            try:
                for _ in range(600):                      # never restart over an in-flight upload
                    if not upload._upload_active(): break
                    time.sleep(1)
                if _defer_before_restart(): _clear_scheduled(); return
                time.sleep(1.5)
                if _defer_before_restart(): _clear_scheduled(); return
                self.emit('log', "🔄 Updated to a new version, restarting...")
                launcher._restart_self(resume_training=False)
            except Exception as e:
                _clear_scheduled()
                self.emit('log', f"Update failed: {e}")
        threading.Thread(target=_run, daemon=True, name="update-now-restart").start()
        return {"status": "installing", "current": launcher.CLIENT_VERSION, "version": version}

    def repair(self):
        """'Repair' from the dev-mode notice, after the page asked for confirmation: put back every file that
        differs from the signed release (client.py's `_repair`, the same as `--repair`), then restart.

        Never over work in progress: refused while a round is training, and an upload in flight is waited
        for first, as `update_now` does. Refused as well when a launcher manages the files (--no-update).
        The outcome is the `repair_result` event; the lines of the repair go to the log."""
        def refuse(code, text):
            self.emit('repair_result', {"ok": False, "code": code}); self.emit('log', text)
        if self.no_update:
            return refuse('managed', "Repair is not available here: the launcher manages this install's files.")
        if self.thread is not None and self.thread.is_alive():
            return refuse('training', "Repair refused while training: press Stop, wait for the round to end, then try again.")
        if not update_policy._REPAIR_RUNNING.acquire(blocking=False): return
        def _run():
            try:
                waited = 0
                while upload._upload_active():                # never restart over an in-flight upload
                    if waited >= update_policy.REPAIR_UPLOAD_WAIT:
                        return refuse('uploading', "Repair refused: an upload is still in flight. Try again when it has finished.")
                    if not waited: self.emit('log', "Repair: waiting for the upload in flight to finish.")
                    time.sleep(1); waited += 1
                if self.thread is not None and self.thread.is_alive():
                    return refuse('training', "Repair refused while training: press Stop, wait for the round to end, then try again.")
                self.emit('overlay_show', {"title_key": "repair_running", "subtitle_key": "repair_running_sub", "indeterminate": True})
                restored, newer = launcher._repair(lambda text: self.emit('log', f"Repair: {text}"))
                self.emit('repair_result', {"ok": True, "restored": len(restored), "version": newer or launcher.CLIENT_VERSION})
                self.emit('log', f"Repair: version {newer} installed, restarting..." if newer else
                          f"Repair: {len(restored)} file(s) restored from the signed release, restarting...")
                time.sleep(1.5); launcher._restart_self(resume_training=False)
            except Exception as e:
                self.emit('overlay_hide', {}); self.emit('repair_result', {"ok": False, "code": "failed"})
                self.emit('log', f"The repair was not done: {e}.")
            finally: update_policy._REPAIR_RUNNING.release()
        threading.Thread(target=_run, daemon=True, name="repair").start()

    def open_github(self, url=None):
        import webbrowser
        u = str(url or update_policy.GITHUB_URL)
        if u != update_policy.GITHUB_URL and not u.startswith(update_policy.GITHUB_URL + "/"): u = update_policy.GITHUB_URL
        try: webbrowser.open(u)
        except Exception as e: log.warning(f"[ui] could not open browser: {e}")

    def open_install_folder(self):
        folder = str(launcher.CLIENT_FILE.resolve().parent)
        try:
            if os.name == "nt": os.startfile(folder)
            elif sys.platform == "darwin": subprocess.Popen(["open", folder])
            else: subprocess.Popen(["xdg-open", folder])
        except Exception as e: log.warning(f"[ui] could not open install folder: {e}")
