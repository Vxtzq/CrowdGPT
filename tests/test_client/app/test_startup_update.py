"""The start of the window or the web UI, with the policy 'automatic': a release found by the warm-up is installed
and the client restarts, as a headless start does (`_check_at_start`), unless something runs.

    python -m unittest discover -s tests -p test_startup_update.py -v
"""
import unittest
from types import SimpleNamespace
from unittest import mock

from support.stub_client import client


class Warmup(unittest.TestCase):
    def _warm(self, mode="auto", installed=True, training=False, uploading=False, check_updates=True):
        api = SimpleNamespace(emit=mock.Mock(), thread=SimpleNamespace(is_alive=lambda: True) if training else None)
        with mock.patch.object(client.update_policy, "_update_mode", lambda: mode), \
             mock.patch.object(client.hw_warmup.hwprobe, "_probe_backends_now", lambda a: None), \
             mock.patch.object(client.hw_warmup.upload, "_upload_active", lambda: uploading), \
             mock.patch.object(client.update_policy, "_offer_update") as offer, \
             mock.patch.object(client, "check_for_update", return_value=installed) as check, \
             mock.patch.object(client, "_restart_self") as restart:
            client.hw_warmup._hw_warmup(api, check_updates)
        return check, restart, offer

    def test_auto_installs_and_restarts(self):
        check, restart, _ = self._warm()
        check.assert_called_once(); restart.assert_called_once_with(resume_training=False)

    def test_nothing_newer_means_no_restart(self):
        self._warm(installed=False)[1].assert_not_called()

    def test_never_restarts_over_a_round_or_an_upload(self):
        for kw in ({"training": True}, ):
            with self.subTest(**kw):
                self._warm(**kw)[1].assert_not_called()

    def test_an_upload_in_flight_checks_nothing(self):
        check, restart, _ = self._warm(uploading=True)
        check.assert_not_called(); restart.assert_not_called()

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
