"""The dashboard API's update actions."""
import logging, threading, time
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

    def open_github(self, url=None):
        import webbrowser
        u = str(url or update_policy.GITHUB_URL)
        if u != update_policy.GITHUB_URL and not u.startswith(update_policy.GITHUB_URL + "/"): u = update_policy.GITHUB_URL
        try: webbrowser.open(u)
        except Exception as e: log.warning(f"[ui] could not open browser: {e}")
