"""The start of the window or the web UI, with the policy 'automatic': a release found by the warm-up is installed
and the client restarts, as a headless start does (`_check_at_start`), unless something runs.

    python -m unittest discover -s tests -p test_startup_update.py -v
"""
import unittest
from types import SimpleNamespace
from unittest import mock

from support.stub_client import client


class Warmup(unittest.TestCase):
    def _warm(self, mode="auto", installed=True, training=False, uploading=False, check_updates=True, upload_during_check=False):
        api = SimpleNamespace(emit=mock.Mock(), thread=SimpleNamespace(is_alive=lambda: True) if training else None)
        state = {"uploading": uploading}

        def check_for_update():
            if upload_during_check: state["uploading"] = True      # Start finished a task and its upload began meanwhile
            return installed
        with mock.patch.object(client.update_policy, "_update_mode", lambda: mode), \
             mock.patch.object(client.hw_warmup.hwprobe, "_probe_backends_now", lambda a: None), \
             mock.patch.object(client.hw_warmup.upload, "_upload_active", lambda: state["uploading"]), \
             mock.patch.object(client.update_policy, "_offer_update") as offer, \
             mock.patch.object(client, "check_for_update", side_effect=check_for_update) as check, \
             mock.patch.object(client, "_restart_self") as restart:
            client.hw_warmup._hw_warmup(api, check_updates)
        return check, restart, offer

    def test_auto_installs_and_restarts(self):
        check, restart, _ = self._warm()
        check.assert_called_once(); restart.assert_called_once_with(resume_training=False)

    def test_nothing_newer_means_no_restart(self):
        self._warm(installed=False)[1].assert_not_called()

    def test_never_restarts_over_a_round_or_an_upload(self):
        for kw in ({"training": True}, {"upload_during_check": True}):
            with self.subTest(**kw):
                self._warm(**kw)[1].assert_not_called()

    def test_a_repair_begun_during_the_check_restarts_nothing(self):
        lock = client.update_policy._REPAIR_RUNNING
        def repair_begins(): lock.acquire(blocking=False); return True
        api = SimpleNamespace(emit=mock.Mock(), thread=None)
        try:
            with mock.patch.object(client.update_policy, "_update_mode", lambda: "auto"), \
                 mock.patch.object(client.hw_warmup.hwprobe, "_probe_backends_now", lambda a: None), \
                 mock.patch.object(client.hw_warmup.upload, "_upload_active", lambda: False), \
                 mock.patch.object(client, "check_for_update", side_effect=repair_begins), \
                 mock.patch.object(client, "_restart_self") as restart:
                client.hw_warmup._hw_warmup(api, True)
        finally:
            if lock.locked(): lock.release()
        restart.assert_not_called()

    def test_dev_mode_offers_and_never_installs(self):
        """Not `_update_mode` mocked away: the real function reads the package state, here 'dev' (edited files)."""
        api = SimpleNamespace(emit=mock.Mock(), thread=None)
        with mock.patch.dict("os.environ", {"CROWDGPT_UPDATE_POLICY": "auto"}), \
             mock.patch.object(client.package_state, "STATE", "dev"), \
             mock.patch.object(client.hw_warmup.hwprobe, "_probe_backends_now", lambda a: None), \
             mock.patch.object(client.hw_warmup.upload, "_upload_active", lambda: False), \
             mock.patch.object(client.update_policy, "_UPDATE_PROMPTED", set()), \
             mock.patch.object(client, "_fetch_remote_version", return_value=("9.9", "h", "h")), \
             mock.patch.object(client, "check_for_update") as check, mock.patch.object(client, "_newer_release") as newer, \
             mock.patch.object(client, "_apply_update") as apply_, mock.patch.object(client, "_restart_self") as restart:
            client.hw_warmup._hw_warmup(api, True)
        self.assertEqual(client.update_policy._update_mode.__name__, "_update_mode")
        api.emit.assert_called_once()
        self.assertEqual(api.emit.call_args[0][0], "update_available")
        for m in (check, newer, apply_, restart): m.assert_not_called()

    def test_an_upload_in_flight_checks_nothing(self):
        check, restart, _ = self._warm(uploading=True)
        check.assert_not_called(); restart.assert_not_called()

    def test_busy_seneca_lab_blocks_auto_update_and_restart(self):
        state = {"lab_busy": True}
        api = SimpleNamespace(
            emit=mock.Mock(),
            thread=None,
            _lab=SimpleNamespace(busy=lambda: state["lab_busy"]),
        )
        with mock.patch.object(client.update_policy, "_update_mode", lambda: "auto"), \
             mock.patch.object(client.hw_warmup.hwprobe, "_probe_backends_now", lambda a: None), \
             mock.patch.object(client.hw_warmup.upload, "_upload_active", lambda: False), \
             mock.patch.object(client, "check_for_update", return_value=True) as check, \
             mock.patch.object(client, "_restart_self") as restart:
            client.hw_warmup._hw_warmup(api, True)
        check.assert_not_called()
        restart.assert_not_called()

        # Also block restart when lab becomes busy during check_for_update().
        state["lab_busy"] = False
        def start_lab_during_check():
            state["lab_busy"] = True
            return True
        with mock.patch.object(client.update_policy, "_update_mode", lambda: "auto"), \
             mock.patch.object(client.hw_warmup.hwprobe, "_probe_backends_now", lambda a: None), \
             mock.patch.object(client.hw_warmup.upload, "_upload_active", lambda: False), \
             mock.patch.object(client, "check_for_update", side_effect=start_lab_during_check) as check, \
             mock.patch.object(client, "_restart_self") as restart:
            client.hw_warmup._hw_warmup(api, True)
        check.assert_called_once()
        restart.assert_not_called()

    def test_ask_only_offers(self):
        check, restart, offer = self._warm(mode="ask")
        offer.assert_called_once(); check.assert_not_called(); restart.assert_not_called()

    def test_off_pending_and_no_update_do_nothing(self):
        for kw in ({"mode": "off"}, {"mode": "pending"}, {"check_updates": False}):
            with self.subTest(**kw):
                check, restart, offer = self._warm(**kw)
                check.assert_not_called(); restart.assert_not_called(); offer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
