"""An update never installs after the user asked to stop, and a restart never cuts into a repair (or an upload)
that began while the release was being installed.

    python -m unittest discover -s tests -p test_update_stop_and_repair_guards.py -v
"""
import unittest
from types import SimpleNamespace
from unittest import mock

from support.stub_client import client, reset_restart_state

FILES = ("code", "html", (b"manifest", "sig"))


class StopRequested(unittest.TestCase):
    def setUp(self):
        reset_restart_state(self)

    def _call(self, fn, stop, mode="auto"):
        with mock.patch.object(client.update_policy, "_update_mode", lambda: mode), \
             mock.patch.object(client.update_policy, "time", SimpleNamespace(sleep=lambda s: None)), \
             mock.patch.object(client.upload, "_upload_active", lambda: False), \
             mock.patch.object(client, "_newer_release", return_value=("9.9", FILES)) as newer, \
             mock.patch.object(client, "_apply_update", return_value=True) as apply_, \
             mock.patch.object(client, "_restart_self") as restart:
            fn(lambda *a: None, stop)
        return newer, apply_, restart

    def test_between_rounds_a_stop_request_installs_nothing(self):
        newer, apply_, restart = self._call(client.update_policy._check_updates_between_rounds, lambda: True)
        newer.assert_not_called(); apply_.assert_not_called(); restart.assert_not_called()

    def test_a_426_after_a_stop_request_installs_nothing(self):
        newer, apply_, restart = self._call(client.update_policy._on_update_required, lambda: True)
        newer.assert_not_called(); apply_.assert_not_called(); restart.assert_not_called()

    def test_without_a_stop_request_it_still_installs(self):
        _, apply_, restart = self._call(client.update_policy._check_updates_between_rounds, lambda: False)
        apply_.assert_called_once(); restart.assert_called_once()
        client.update_policy._RESTART_PENDING.clear()
        _, apply_, restart = self._call(client.update_policy._on_update_required, lambda: False)
        apply_.assert_called_once(); restart.assert_called_once()


class RepairBeginsBeforeTheRestart(unittest.TestCase):
    """The lock of the update is free again after `_apply_update`; a repair may take `_REPAIR_RUNNING` during the pause."""
    def setUp(self):
        reset_restart_state(self)
        self.lock = client.update_policy._REPAIR_RUNNING
        self.addCleanup(lambda: self.lock.release() if self.lock.locked() else None)

    def _repair_begins(self, *a, **k):
        self.lock.acquire(blocking=False); return True

    def test_idle_install(self):
        api = SimpleNamespace(thread=None, emit=lambda *a: None)
        with mock.patch.object(client.update_policy, "_update_mode", lambda: "auto"), \
             mock.patch.object(client.update_policy, "time", SimpleNamespace(sleep=lambda s: None)), \
             mock.patch.object(client.upload, "_upload_active", lambda: False), \
             mock.patch.object(client, "_newer_release", return_value=("9.9", FILES)), \
             mock.patch.object(client, "_apply_update", side_effect=self._repair_begins), \
             mock.patch.object(client, "_restart_self") as restart, self.assertLogs("client", level="INFO") as logs:
            client.update_policy._idle_install(api)
        restart.assert_not_called()
        self.assertTrue(any("repair" in r.getMessage() for r in logs.records), logs.output)

    def test_between_rounds(self):
        with mock.patch.object(client.update_policy, "_update_mode", lambda: "auto"), \
             mock.patch.object(client.update_policy, "time", SimpleNamespace(sleep=lambda s: None)), \
             mock.patch.object(client.upload, "_upload_active", lambda: False), \
             mock.patch.object(client, "_newer_release", return_value=("9.9", FILES)), \
             mock.patch.object(client, "_apply_update", side_effect=self._repair_begins), \
             mock.patch.object(client, "_restart_self") as restart:
            client.update_policy._check_updates_between_rounds(lambda *a: None, lambda: False)
        restart.assert_not_called()

    def test_update_now(self):
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = lambda ev, data=None: None; api.no_update = False; api.thread = None
        now = lambda target, **kw: SimpleNamespace(start=target)
        with mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=now)), \
             mock.patch.object(client.api_updates, "time", SimpleNamespace(sleep=lambda s: None)), \
             mock.patch.object(client.upload, "_upload_active", lambda: False), \
             mock.patch.object(client, "check_for_update", side_effect=self._repair_begins), \
             mock.patch.object(client, "_restart_self") as restart:
            api.update_now()
        restart.assert_not_called()

    def test_update_now_restarts_when_nothing_began(self):
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = lambda ev, data=None: None; api.no_update = False; api.thread = None
        now = lambda target, **kw: SimpleNamespace(start=target)
        with mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=now)), \
             mock.patch.object(client.api_updates, "time", SimpleNamespace(sleep=lambda s: None)), \
             mock.patch.object(client.upload, "_upload_active", lambda: False), \
             mock.patch.object(client, "check_for_update", return_value=True), \
             mock.patch.object(client, "_restart_self") as restart:
            api.update_now()
        restart.assert_called_once_with(resume_training=False)


if __name__ == "__main__":
    unittest.main()
