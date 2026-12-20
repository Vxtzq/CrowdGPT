"""The dashboard's manual update actions: Api.check_update_now and Api.install_update_now.

Manual actions work whatever the saved update policy is (off/pending/ask/auto, dev mode or
release), refuse nothing on a launcher-managed install except reporting `managed`, and install
immediately when idle or defer to the end of the round while training. Before restarting they wait
for an upload in flight and check again that training did not start meanwhile.

    python -m unittest discover -s tests -p test_update_actions.py -v
"""
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from support.stub_client import _Events, client


class _FakeThread:
    def __init__(self, target=None, daemon=None, name=None):
        self.target = target
        self.daemon = daemon
        self.name = name
        self.started = False

    def start(self):
        self.started = True


class UpdateActionsTest(unittest.TestCase):
    def setUp(self):
        self.api = client.jsapi.Api.__new__(client.jsapi.Api)      # skip __init__: no backend probing, no files
        self.events = _Events()
        self.api.emit = self.events
        self.api.thread = None
        self.api.no_update = False

    def _install_idle(self, files=("CODE", "HTML"), release="9.9", apply=True):
        """Call install_update_now while idle, capturing the restart thread instead of starting it."""
        started = []

        def fake_thread(*args, **kwargs):
            thread = _FakeThread(*args, **kwargs)
            started.append(thread)
            return thread

        patches = [
            mock.patch.object(client, "_newer_release_full", return_value=(release, files, "", "")),
            mock.patch.object(client, "_apply_update", return_value=apply),
            mock.patch.object(client, "_UPDATE_LOCK", threading.RLock()),
            mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=fake_thread)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        result = self.api.install_update_now()
        return result, started

    def _run_restart_thread(self, thread, upload=lambda: False, sleep=None, restart=None):
        """Run the captured restart target with a no-op sleep and a recorded restart."""
        sleep = sleep or (lambda _s: None)
        restart = restart if restart is not None else mock.Mock()
        with mock.patch.object(client.upload, "_upload_active", upload), \
             mock.patch.object(client.api_updates, "time", SimpleNamespace(sleep=sleep)), \
             mock.patch.object(client, "_restart_self", restart):
            thread.target()
        return restart

    # ---- check_update_now ----
    def test_check_returns_available_up_to_date_or_error(self):
        cases = [
            (("9.9", ("CODE", "HTML"), "", ""),
             {"status": "available", "current": client.CLIENT_VERSION, "version": "9.9"}),
            ((None, None, "", ""),
             {"status": "up_to_date", "current": client.CLIENT_VERSION}),
            ((None, None, "refused", "manifest signature did not verify"),
             {"status": "error", "current": client.CLIENT_VERSION, "kind": "refused",
              "reason": "manifest signature did not verify"}),
            ((None, None, "network", "offline"),
             {"status": "error", "current": client.CLIENT_VERSION, "kind": "network", "reason": "offline"}),
        ]
        for release, expected in cases:
            with self.subTest(status=expected["status"], kind=expected.get("kind")), \
                 mock.patch.object(client, "_newer_release_full", return_value=release) as full:
                self.assertEqual(self.api.check_update_now(), expected)
                full.assert_called_once_with()

    def test_check_and_install_return_managed_without_fetching(self):
        self.api.no_update = True
        with mock.patch.object(client, "_newer_release_full") as full, \
             mock.patch.object(client, "_apply_update") as apply:
            self.assertEqual(self.api.check_update_now(),
                             {"status": "managed", "current": client.CLIENT_VERSION})
            self.assertEqual(self.api.install_update_now(),
                             {"status": "managed", "current": client.CLIENT_VERSION})
        full.assert_not_called()
        apply.assert_not_called()

    # ---- install_update_now, idle ----
    def test_install_installs_and_schedules_daemon_restart(self):
        result, started = self._install_idle()
        self.assertEqual(result, {"status": "installing", "current": client.CLIENT_VERSION, "version": "9.9"})
        client._newer_release_full.assert_called_once_with()
        client._apply_update.assert_called_once_with(("CODE", "HTML"))
        self.assertEqual(len(started), 1)
        thread = started[0]
        self.assertEqual(thread.name, "update-now-restart")
        self.assertTrue(thread.daemon)
        self.assertTrue(thread.started)
        self.assertIsNotNone(thread.target)
        restart = self._run_restart_thread(thread)
        restart.assert_called_once_with(resume_training=False)
        self.assertTrue(any("restarting" in line for line in self.events.logs()), self.events.logs())

    def test_double_click_fetches_applies_and_starts_only_one_restart(self):
        result, started = self._install_idle()
        second = self.api.install_update_now()
        self.assertEqual(result, {"status": "installing", "current": client.CLIENT_VERSION, "version": "9.9"})
        self.assertEqual(second, result)
        client._newer_release_full.assert_called_once_with()
        client._apply_update.assert_called_once_with(("CODE", "HTML"))
        self.assertEqual(len(started), 1)
        self.assertEqual(started[0].name, "update-now-restart")

    def test_install_waits_for_an_upload_in_flight_before_restarting(self):
        result, started = self._install_idle()
        self.assertEqual(result["status"], "installing")
        polls = []
        sleeps = []

        def active():
            polls.append(1)
            return len(polls) <= 2

        restart = self._run_restart_thread(started[0], upload=active, sleep=sleeps.append)
        restart.assert_called_once_with(resume_training=False)
        self.assertEqual(len(polls), 5)              # 3 in the wait loop, then 1 guard check before and after the pause
        self.assertEqual(sleeps, [1, 1, 1.5])

    def test_restart_thread_reports_an_exception(self):
        result, started = self._install_idle()
        self.assertEqual(result["status"], "installing")
        restart = mock.Mock(side_effect=RuntimeError("boom"))
        self._run_restart_thread(started[0], restart=restart)
        self.assertIn("Update failed: boom", self.events.logs())

    # ---- install_update_now, training and deferral ----
    def test_install_defers_while_training(self):
        self.api.thread = SimpleNamespace(is_alive=lambda: True)
        approved = threading.Event()
        started = []
        with mock.patch.object(client.update_policy, "_UPDATE_APPROVED", approved), \
             mock.patch.object(client, "_newer_release_full",
                               return_value=("9.9", ("CODE", "HTML"), "", "")) as full, \
             mock.patch.object(client, "_apply_update") as apply, \
             mock.patch.object(client.api_updates, "threading",
                               SimpleNamespace(Thread=lambda *a, **k: started.append(1))):
            result = self.api.install_update_now()
        self.assertEqual(result, {"status": "deferred", "current": client.CLIENT_VERSION, "version": "9.9"})
        full.assert_called_once_with()
        apply.assert_not_called()
        self.assertEqual(started, [])
        self.assertTrue(approved.is_set())
        self.assertIn("Update 9.9 approved: it installs when the current round ends.", self.events.logs())

    def test_restart_defers_when_training_started_during_install(self):
        approved = threading.Event()
        result, started = self._install_idle()
        self.assertEqual(result, {"status": "installing", "current": client.CLIENT_VERSION, "version": "9.9"})
        self.api.thread = SimpleNamespace(is_alive=lambda: True)
        with mock.patch.object(client.update_policy, "_UPDATE_APPROVED", approved):
            restart = self._run_restart_thread(started[0])
        restart.assert_not_called()
        self.assertTrue(approved.is_set())
        logs = self.events.logs()
        self.assertIn("Update 9.9 approved: it installs when the current round ends.", logs)
        self.assertFalse(any("restarting" in line for line in logs), logs)

    def test_restart_defers_when_training_starts_during_the_grace_wait(self):
        approved = threading.Event()
        result, started = self._install_idle()
        self.assertEqual(result["status"], "installing")

        def sleep(seconds):
            if seconds == 1.5:                                 # the round starts while the client pauses
                self.api.thread = SimpleNamespace(is_alive=lambda: True)

        with mock.patch.object(client.update_policy, "_UPDATE_APPROVED", approved):
            restart = self._run_restart_thread(started[0], sleep=sleep)
        restart.assert_not_called()
        self.assertTrue(approved.is_set())
        logs = self.events.logs()
        self.assertIn("Update 9.9 approved: it installs when the current round ends.", logs)
        self.assertFalse(any("restarting" in line for line in logs), logs)

    def test_restart_stops_when_an_upload_starts_during_the_grace_wait(self):
        approved = threading.Event()
        result, started = self._install_idle()
        self.assertEqual(result["status"], "installing")
        state = {"busy": False}

        def sleep(seconds):
            if seconds == 1.5: state["busy"] = True

        with mock.patch.object(client.update_policy, "_UPDATE_APPROVED", approved):
            restart = self._run_restart_thread(started[0], upload=lambda: state["busy"], sleep=sleep)
        restart.assert_not_called()
        logs = self.events.logs()
        self.assertIn("Update installed; it will apply once the current work finishes.", logs)
        self.assertFalse(any("restarting" in line for line in logs), logs)
        self.assertFalse(getattr(self.api, "_update_restart_scheduled", False))

    def test_restart_stops_when_a_repair_starts_during_the_grace_wait(self):
        lock = client.update_policy._REPAIR_RUNNING
        result, started = self._install_idle()
        self.assertEqual(result["status"], "installing")
        acquired = []

        def sleep(seconds):
            if seconds == 1.5: acquired.append(lock.acquire(blocking=False))

        try:
            restart = self._run_restart_thread(started[0], sleep=sleep)
        finally:
            if lock.locked(): lock.release()
        self.assertEqual(acquired, [True])
        restart.assert_not_called()
        logs = self.events.logs()
        self.assertIn("Update installed; it will apply once the current work finishes.", logs)
        self.assertFalse(any("restarting" in line for line in logs), logs)
        self.assertFalse(getattr(self.api, "_update_restart_scheduled", False))

    def test_restart_stops_when_a_repair_is_busy_right_after_the_upload_wait(self):
        lock = client.update_policy._REPAIR_RUNNING
        result, started = self._install_idle()
        self.assertEqual(result["status"], "installing")
        sleeps = []
        self.assertTrue(lock.acquire(blocking=False))
        try:
            restart = self._run_restart_thread(started[0], sleep=sleeps.append)
        finally:
            if lock.locked(): lock.release()
        restart.assert_not_called()
        self.assertEqual(sleeps, [])                      # noticed before the 1.5 s pause
        self.assertIn("Update installed; it will apply once the current work finishes.", self.events.logs())
        self.assertFalse(getattr(self.api, "_update_restart_scheduled", False))

    def test_a_deferred_restart_clears_the_guard_so_a_later_click_can_retry(self):
        approved = threading.Event()
        result, started = self._install_idle()
        self.api.thread = SimpleNamespace(is_alive=lambda: True)
        with mock.patch.object(client.update_policy, "_UPDATE_APPROVED", approved):
            restart = self._run_restart_thread(started[0])
        restart.assert_not_called()
        self.api.thread = None
        again = self.api.install_update_now()
        self.assertEqual(again["status"], "installing")
        self.assertEqual(len(started), 2)
        self.assertEqual(client._newer_release_full.call_count, 2)
        self.assertEqual(client._apply_update.call_count, 2)

    # ---- error and up_to_date outcomes ----
    def test_install_error_and_up_to_date(self):
        with self.subTest("check refused"):
            with mock.patch.object(client, "_newer_release_full",
                                   return_value=(None, None, "network", "offline")), \
                 mock.patch.object(client, "_apply_update") as apply, \
                 mock.patch.object(client.api_updates, "threading") as thread:
                result = self.api.install_update_now()
            self.assertEqual(result, {"status": "error", "current": client.CLIENT_VERSION,
                                      "kind": "network", "reason": "offline"})
            apply.assert_not_called()
            thread.Thread.assert_not_called()
        with self.subTest("up_to_date"):
            with mock.patch.object(client, "_newer_release_full",
                                   return_value=(None, None, "", "")), \
                 mock.patch.object(client, "_apply_update") as apply, \
                 mock.patch.object(client.api_updates, "threading") as thread:
                result = self.api.install_update_now()
            self.assertEqual(result, {"status": "up_to_date", "current": client.CLIENT_VERSION})
            apply.assert_not_called()
            thread.Thread.assert_not_called()
        with self.subTest("apply failure"):
            with mock.patch.object(client, "_newer_release_full",
                                   return_value=("9.9", ("CODE", "HTML"), "", "")), \
                 mock.patch.object(client, "_apply_update", return_value=False), \
                 mock.patch.object(client, "_update_last_error", return_value=("refused", "disk full")), \
                 mock.patch.object(client.api_updates, "threading") as thread:
                result = self.api.install_update_now()
            self.assertEqual(result, {"status": "error", "current": client.CLIENT_VERSION,
                                      "kind": "refused", "reason": "disk full"})
            thread.Thread.assert_not_called()
        with self.subTest("apply failure fallback"):
            with mock.patch.object(client, "_newer_release_full",
                                   return_value=("9.9", ("CODE", "HTML"), "", "")), \
                 mock.patch.object(client, "_apply_update", return_value=False), \
                 mock.patch.object(client, "_update_last_error", return_value=("none", "")), \
                 mock.patch.object(client.api_updates, "threading") as thread:
                result = self.api.install_update_now()
            self.assertEqual(result, {"status": "error", "current": client.CLIENT_VERSION,
                                      "kind": "refused", "reason": "could not write update files"})
            thread.Thread.assert_not_called()

    # ---- policy, locking ----
    def test_manual_actions_ignore_saved_policy(self):
        started = []

        class _CapturingThread(_FakeThread):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                started.append(self)

        with mock.patch.object(client.update_policy, "_update_mode",
                               side_effect=AssertionError("manual actions must not read the policy")) as mode, \
             mock.patch.object(client, "_newer_release_full",
                               return_value=("9.9", ("CODE", "HTML"), "", "")) as full, \
             mock.patch.object(client, "_apply_update", return_value=True), \
             mock.patch.object(client, "_UPDATE_LOCK", threading.RLock()), \
             mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=_CapturingThread)):
            self.assertEqual(self.api.check_update_now(),
                             {"status": "available", "current": client.CLIENT_VERSION, "version": "9.9"})
            self.assertEqual(self.api.install_update_now(),
                             {"status": "installing", "current": client.CLIENT_VERSION, "version": "9.9"})
        mode.assert_not_called()
        self.assertEqual(full.call_count, 2)
        self.assertEqual(len(started), 1)

    def test_actions_hold_the_update_lock(self):
        class _SpyLock:
            def __init__(self): self.depth = 0
            def __enter__(self): self.depth += 1; return self
            def __exit__(self, *exc): self.depth -= 1

        lock = _SpyLock()
        check_depth, apply_depth = [], []

        def release(*_a, **_k):
            check_depth.append(lock.depth)
            return ("9.9", ("CODE", "HTML"), "", "")

        def apply(_files):
            apply_depth.append(lock.depth)
            return True

        with mock.patch.object(client, "_UPDATE_LOCK", lock), \
             mock.patch.object(client, "_newer_release_full", side_effect=release), \
             mock.patch.object(client, "_apply_update", side_effect=apply), \
             mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=_FakeThread)):
            self.assertEqual(self.api.check_update_now()["status"], "available")
            self.assertEqual(self.api.install_update_now()["status"], "installing")
        self.assertEqual(check_depth, [1, 1])
        self.assertEqual(apply_depth, [1])
        self.assertEqual(lock.depth, 0)


if __name__ == "__main__":
    unittest.main()
