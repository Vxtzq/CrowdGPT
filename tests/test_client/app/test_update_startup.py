"""Startup updates: in 'ask' mode the hardware warm-up only offers the newer release; in 'auto' mode it installs it
and restarts without resuming training, unless an upload, a training round or a repair is running or starts while
the update is checked. Then the client stays up for the work in progress."""
import unittest
from types import SimpleNamespace
from unittest import mock

from support.stub_client import _Events, client


def thread(alive):
    return SimpleNamespace(is_alive=lambda: alive)


class HwWarmup(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(client.hwprobe._WARMUP)
        p.start(); self.addCleanup(p.stop)

    def _run(self, mode="auto", check_updates=True, install=True, uploading=False, training=None, repair=False,
             on_check=None):
        events = _Events()
        api = SimpleNamespace(thread=training, emit=events)
        state = {"uploading": uploading}

        def upload_active(): return state["uploading"]

        def check():
            if on_check is not None: on_check(api, state)
            return install

        lock = client.update_policy._REPAIR_RUNNING
        acquired = lock.acquire(blocking=False) if repair else False
        try:
            with mock.patch.object(client.hwprobe, "_probe_backends_now") as probe, \
                 mock.patch.object(client.upload, "_upload_active", side_effect=upload_active), \
                 mock.patch.object(client.update_policy, "_update_mode", return_value=mode), \
                 mock.patch.object(client.hw_warmup.launcher, "check_for_update", side_effect=check) as check_mock, \
                 mock.patch.object(client.hw_warmup.launcher, "_restart_self") as restart:
                client.hw_warmup._hw_warmup(api, check_updates)
        finally:
            if acquired: lock.release()
        self.assertFalse(client.hwprobe._WARMUP["active"])
        return SimpleNamespace(api=api, events=events, probe=probe, check=check_mock, restart=restart)

    def test_auto_update_at_startup_installs_and_restarts_without_resuming(self):
        with self.assertLogs("client", level="INFO") as logs:
            r = self._run(mode="auto", install=True)
        r.probe.assert_called_once_with(r.api)
        r.check.assert_called_once_with()
        r.restart.assert_called_once_with(resume_training=False)
        self.assertIn("updated to a new version — restarting...", "\n".join(logs.output))
        self.assertTrue(any("Updated to a new version" in line for line in r.events.logs()), r.events.logs())

    def test_ask_at_startup_only_offers(self):
        with mock.patch.object(client.update_policy, "_offer_update") as offer:
            r = self._run(mode="ask")
        offer.assert_called_once_with(r.api.emit)
        r.restart.assert_not_called()
        r.check.assert_not_called()

    def test_off_and_pending_do_nothing(self):
        for mode in ("off", "pending"):
            with self.subTest(mode=mode):
                r = self._run(mode=mode)
                r.check.assert_not_called(); r.restart.assert_not_called()

    def test_nothing_to_install_does_not_restart(self):
        r = self._run(mode="auto", install=False)
        r.check.assert_called_once_with()
        r.restart.assert_not_called()
        self.assertEqual(r.events.items, [])

    def test_auto_skips_restart_if_upload_or_training_started_during_check(self):
        cases = {
            "training": lambda api, state: setattr(api, "thread", thread(True)),
            "upload": lambda api, state: state.__setitem__("uploading", True),
        }
        for name, on_check in cases.items():
            with self.subTest(name), self.assertLogs("client", level="INFO") as logs:
                r = self._run(mode="auto", install=True, on_check=on_check)
                r.check.assert_called_once_with()
                r.restart.assert_not_called()
                self.assertIn("restarting once the current work finishes", "\n".join(logs.output))

    def test_auto_does_not_restart_while_repair_running(self):
        r = self._run(mode="auto", install=True, repair=True)
        r.check.assert_called_once_with()
        r.restart.assert_not_called()

    def test_auto_does_not_restart_if_training_or_upload_is_already_running(self):
        with self.assertLogs("client", level="INFO"):
            r = self._run(mode="auto", install=True, training=thread(True))
        r.check.assert_called_once_with(); r.restart.assert_not_called()
        r = self._run(mode="auto", install=True, uploading=True)
        r.check.assert_not_called(); r.restart.assert_not_called()


if __name__ == "__main__":
    unittest.main()
