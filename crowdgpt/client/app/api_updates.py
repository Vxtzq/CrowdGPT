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
        if getattr(self, "_lab", None) and self._lab.busy(): return
        if saved != "off" and not (self.thread is not None and self.thread.is_alive()):
            threading.Thread(target=lambda: self._check_updates_between_rounds(), daemon=True, name="update-check").start()

    def update_now(self, version=None):
        """'Update now' from the notice: idle -> install and restart; training -> install at the end of the round.
        `version` is the one the notice showed. Only that version installs at the end of the round."""
        if self.no_update:
            return
        if getattr(self, "_lab", None) and self._lab.busy():
            self.emit("log", "Wait for SENECA to finish before updating.")
            return
        training = self.thread is not None and self.thread.is_alive()
        if training:
            update_policy._approve_update(version)
            self.emit('log', "Update approved: it installs when the current round ends."); return
        if update_policy._REPAIR_RUNNING.locked():
            self.emit('log', "Update refused: a repair is running."); return
        def _run():
            try:
                for _ in range(600):                      # never restart over an in-flight upload
                    if not upload._upload_active(): break
                    time.sleep(1)
                if update_policy._REPAIR_RUNNING.locked():
                    self.emit('log', "Update refused: a repair is running.")
                    return
                if update_policy._lab_busy(self):
                    self.emit("log", "Wait for SENECA to finish before updating.")
                    return
                if self.thread is not None and self.thread.is_alive():
                    update_policy._approve_update(version)
                    self.emit('log', "Update approved: it installs when the current round ends.")
                    return
                if launcher.check_for_update():
                    self.emit('log', "🔄 Updated to a new version, restarting..."); time.sleep(1.5)
                    if (update_policy._repair_blocks_restart()
                            or upload._upload_active()
                            or update_policy._lab_busy(self)
                            or (self.thread is not None and self.thread.is_alive())):
                        return    # began meanwhile: the next start finishes the update
                    launcher._restart_self(resume_training=False)
                else: self.emit('log', update_policy._no_update_text())
            except Exception as e: self.emit('log', f"Update failed: {e}")
        threading.Thread(target=_run, daemon=True, name="update-now").start()

    def repair(self):
        """'Repair' from the dev-mode notice, after the page asked for confirmation: put back every file that
        differs from the signed release (client.py's `_repair`, the same as `--repair`), then restart.

        Never over work in progress: refused while a round is training, and an upload in flight is waited
        for first, as `update_now` does. Refused as well when a launcher manages the files (--no-update).
        The outcome is the `repair_result` event; the lines of the repair go to the log."""
        def refuse(code, text):
            self.emit('repair_result', {"ok": False, "code": code}); self.emit('log', text)
        if getattr(self, "_lab", None) and self._lab.busy():
            return refuse("training", "Cancel the SENECA job before repairing.")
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
                if update_policy._lab_busy(self):
                    return refuse("training", "Cancel the SENECA job before repairing.")
                if self.thread is not None and self.thread.is_alive():
                    return refuse('training', "Repair refused while training: press Stop, wait for the round to end, then try again.")
                self.emit('overlay_show', {"title_key": "repair_running", "subtitle_key": "repair_running_sub", "indeterminate": True})
                restored, newer = launcher._repair(lambda text: self.emit('log', f"Repair: {text}"))
                self.emit('repair_result', {"ok": True, "restored": len(restored), "version": newer or launcher.CLIENT_VERSION})
                self.emit('log', f"Repair: version {newer} installed, restarting..." if newer else
                          f"Repair: {len(restored)} file(s) restored from the signed release, restarting...")
                time.sleep(1.5)
                if (update_policy._lab_busy(self)
                        or upload._upload_active()
                        or (self.thread is not None and self.thread.is_alive())):
                    self.emit('overlay_hide', {})
                    self.emit('log', "Repair complete; restart deferred until active work finishes.")
                    return
                launcher._restart_self(resume_training=False)
            except Exception as e:
                self.emit('overlay_hide', {}); self.emit('repair_result', {"ok": False, "code": "failed"})
                self.emit('log', f"The repair was not done: {e}.")
            finally: update_policy._REPAIR_RUNNING.release()
        try:
            threading.Thread(target=_run, daemon=True, name="repair").start()
        except Exception:
            update_policy._REPAIR_RUNNING.release()
            raise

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
