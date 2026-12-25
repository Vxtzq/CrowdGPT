"""After an update is installed the client restarts as soon as nothing would be cut, and never downloads the same
release twice: the warm-up that installed while a round ran, an upload that began during the pause before the
restart (between rounds, idle window, "Update now"), and two threads that both want to restart.

    python -m unittest discover -s tests -p test_update_restart_gaps.py -v
"""
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from support.stub_client import client, reset_restart_state

FILES = ("code", "html", (b"manifest", "sig"))


def thread(alive):
    return SimpleNamespace(is_alive=lambda: alive)


class _Case(unittest.TestCase):
    def setUp(self):
        reset_restart_state(self)
        self.uploading = False; self.sleeps = []; self.on_sleep = lambda n: None
        self.logs = []; self.emit = lambda ev, data=None: self.logs.append((ev, data))
        def sleep(s):
            self.sleeps.append(s); self.on_sleep(len(self.sleeps))
        clock = SimpleNamespace(sleep=sleep)
        for p in (mock.patch.object(client.update_policy, "time", clock), mock.patch.object(client.api_updates, "time", clock),
                  mock.patch.object(client.upload, "_upload_active", lambda: self.uploading),
                  mock.patch.object(client.update_policy, "_update_mode", lambda: "auto"),
                  mock.patch.object(client, "_newer_release", return_value=("9.9", FILES)),
                  mock.patch.object(client, "_apply_update", return_value=True),
                  mock.patch.object(client, "_restart_self")):
            p.start(); self.addCleanup(p.stop)
        self.newer, self.apply_, self.restart = client._newer_release, client._apply_update, client._restart_self

    def upload_during(self, first, last):
        """An upload that is running from the `first` mocked sleep to the one before `last`."""
        def on_sleep(n): self.uploading = first <= n < last
        self.on_sleep = on_sleep


class WarmupThenRoundBoundary(_Case):
    def test_the_boundary_restarts_without_downloading_the_release_again(self):
        api = SimpleNamespace(emit=mock.Mock(), thread=thread(True))
        with mock.patch.object(client.hw_warmup.hwprobe, "_probe_backends_now", lambda a: None), \
             mock.patch.object(client, "check_for_update", return_value=True) as check:
            client.hw_warmup._hw_warmup(api, True)
        check.assert_called_once(); self.restart.assert_not_called()
        self.assertTrue(client.update_policy._RESTART_PENDING.is_set())
        client.update_policy._check_updates_between_rounds(self.emit, stop=lambda: False)
        self.restart.assert_called_once_with(resume_training=True)
        self.newer.assert_not_called(); self.apply_.assert_not_called()

    def test_whatever_the_mode_and_a_stop_request_still_wins(self):
        client.update_policy._RESTART_PENDING.set()
        for mode, stop in (("ask", False), ("off", False), ("pending", False)):
            with self.subTest(mode=mode), mock.patch.object(client.update_policy, "_update_mode", lambda: mode):
                self.restart.reset_mock()
                client.update_policy._check_updates_between_rounds(self.emit, stop=lambda: stop)
                self.restart.assert_called_once_with(resume_training=True); self.newer.assert_not_called()
        self.restart.reset_mock()
        client.update_policy._check_updates_between_rounds(self.emit, stop=lambda: True)
        self.restart.assert_not_called()


class BetweenRounds(_Case):
    def check(self, stop, resume=lambda: True):
        client.update_policy._check_updates_between_rounds(self.emit, stop, resume)

    def test_an_upload_begun_during_the_pause_is_waited_for(self):
        self.upload_during(1, 4)                        # starts in the 2 s pause, ends on the 3rd mocked sleep
        self.check(lambda: False, resume=lambda: "resume")
        self.restart.assert_called_once_with(resume_training=True)
        self.assertEqual(self.sleeps, [2, 0.5, 0.5, 0.5][:len(self.sleeps)]); self.assertGreaterEqual(len(self.sleeps), 4)
        self.assertEqual(sum("as soon as the upload finishes" in str(d) for ev, d in self.logs if ev == "log"), 1)
        self.apply_.assert_called_once()

    def test_resume_is_asked_right_before_the_restart(self):
        self.upload_during(1, 3); answers = iter([False])
        self.check(lambda: False, resume=lambda: next(answers))
        self.restart.assert_called_once_with(resume_training=False)

    def test_stop_during_the_wait_restarts_nothing(self):
        self.upload_during(1, 50); state = {"stop": False}
        def on_sleep(n):
            if n == 3: state["stop"] = True
        base = self.on_sleep
        self.on_sleep = lambda n: (base(n), on_sleep(n))
        self.check(lambda: state["stop"])
        self.restart.assert_not_called()


class IdleWindow(_Case):
    def install(self, api):
        client.update_policy._idle_install(api)

    def test_waits_for_an_upload_begun_during_the_pause_then_restarts(self):
        self.upload_during(1, 4); api = SimpleNamespace(thread=None, emit=self.emit)
        self.install(api)
        self.restart.assert_called_once_with(resume_training=False)

    def test_start_pressed_during_the_wait_is_kept(self):
        api = SimpleNamespace(thread=None, emit=self.emit); self.upload_during(1, 4)
        base = self.on_sleep
        def on_sleep(n):
            base(n)
            if n == 3: api.thread = thread(True)
        self.on_sleep = on_sleep
        self.install(api)
        self.restart.assert_called_once_with(resume_training=True)


class UpdateNow(_Case):
    def _api(self):
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = self.emit; api.no_update = False; api.thread = None
        return api

    def _now(self, api):
        with mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=lambda target, **kw: SimpleNamespace(start=target))):
            api.update_now()

    def test_an_upload_begun_during_the_pause_is_waited_for(self):
        self.upload_during(1, 4)
        with mock.patch.object(client, "check_for_update", return_value=True):
            self._now(self._api())
        self.restart.assert_called_once_with(resume_training=False)
        self.assertGreaterEqual(len(self.sleeps), 4)

    def test_an_install_already_done_is_not_downloaded_again(self):
        client.update_policy._RESTART_PENDING.set()
        with mock.patch.object(client, "check_for_update") as check:
            self._now(self._api())
        check.assert_not_called(); self.restart.assert_called_once_with(resume_training=False)

    def test_a_running_repair_still_refuses_at_once(self):
        client.update_policy._RESTART_PENDING.set(); lock = client.update_policy._REPAIR_RUNNING
        self.assertTrue(lock.acquire(blocking=False)); self.addCleanup(lock.release)
        self._now(self._api())
        self.restart.assert_not_called(); self.assertIn("repair", str(self.logs[-1][1]))


class OneRestart(_Case):
    def test_two_threads_reaching_the_restart_start_it_once(self):
        inside, go = threading.Event(), threading.Event(); self.addCleanup(go.set)
        def blocking_restart(resume_training=False):
            inside.set(); go.wait(5)
        self.restart.side_effect = blocking_restart
        first = threading.Thread(target=client.update_policy._restart_when_free, args=(self.emit,), daemon=True); first.start()
        self.assertTrue(inside.wait(5))
        client.update_policy._restart_when_free(self.emit)       # the second caller: the first one holds the restart
        self.assertEqual(self.restart.call_count, 1)
        go.set(); first.join(5); self.assertFalse(first.is_alive())
        self.assertEqual(self.restart.call_count, 1)

    def test_a_restart_that_raises_frees_the_lock(self):
        self.restart.side_effect = OSError("no")
        with self.assertRaises(OSError): client.update_policy._restart_now()
        self.assertFalse(client.update_policy._RESTARTING.locked())


class RepairKeepsThePendingRestart(_Case):
    def test_the_next_boundary_restarts_once_the_repair_lock_is_free(self):
        client.update_policy._RESTART_PENDING.set(); lock = client.update_policy._REPAIR_RUNNING
        self.assertTrue(lock.acquire(blocking=False)); self.addCleanup(lambda: lock.locked() and lock.release())
        client.update_policy._check_updates_between_rounds(self.emit, lambda: False)
        self.restart.assert_not_called()
        lock.release()                                           # the repair was refused or failed
        client.update_policy._check_updates_between_rounds(self.emit, lambda: False)
        self.restart.assert_called_once_with(resume_training=True)
        self.newer.assert_not_called(); self.apply_.assert_not_called()

    def test_the_helper_gives_up_over_a_repair_and_keeps_the_flag(self):
        lock = client.update_policy._REPAIR_RUNNING
        self.assertTrue(lock.acquire(blocking=False)); self.addCleanup(lambda: lock.locked() and lock.release())
        client.update_policy._restart_when_free(self.emit)
        self.restart.assert_not_called(); self.assertTrue(client.update_policy._RESTART_PENDING.is_set())

    def test_a_repair_that_fails_restarts_into_the_installed_release(self):
        client.update_policy._RESTART_PENDING.set()
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = self.emit; api.no_update = False; api.thread = None
        with mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=lambda target, **kw: SimpleNamespace(start=target))), \
             mock.patch.object(client, "_repair", side_effect=OSError("disk full")):
            api.repair()
        self.assertIn(("log", "The repair was not done: disk full."), self.logs)
        self.assertFalse(client.update_policy._REPAIR_RUNNING.locked())
        self.restart.assert_called_once_with(resume_training=False); self.newer.assert_not_called()

    def test_a_repair_refused_over_an_upload_restarts_once_the_upload_ends(self):
        client.update_policy._RESTART_PENDING.set(); self.uploading = True; self.upload_during(0, 5)
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = self.emit; api.no_update = False; api.thread = None
        with mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=lambda target, **kw: SimpleNamespace(start=target))), \
             mock.patch.object(client.update_policy, "REPAIR_UPLOAD_WAIT", 2), mock.patch.object(client, "_repair") as repair:
            api.repair()
        repair.assert_not_called(); self.assertIn(("repair_result", {"ok": False, "code": "uploading"}), self.logs)
        self.restart.assert_called_once_with(resume_training=False); self.assertEqual(len(self.sleeps), 5)
        self.assertFalse(client.update_policy._REPAIR_RUNNING.locked())
        self.restart.assert_called_once_with(resume_training=False); self.newer.assert_not_called()


class StartWithARestartPending(_Case):
    """Start after an install does not train on the old code: it restarts into the new version, which trains."""

    def _api(self):
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = self.emit; api.no_update = False; api.thread = None; api.stop_event = threading.Event()
        return api

    def test_start_restarts_into_the_new_version_and_resumes(self):
        client.update_policy._RESTART_PENDING.set(); api = self._api(); started = []
        fake = lambda target, args=(), **kw: SimpleNamespace(start=lambda: (started.append(kw.get("name")), target(*args)))
        with mock.patch.object(client.api_training, "threading", SimpleNamespace(Thread=fake, Event=threading.Event, current_thread=threading.current_thread)):
            api.start()
        self.assertEqual(started, ["update-restart"]); self.assertIsNone(api.thread)       # no round on the old code
        self.restart.assert_called_once_with(resume_training=True)

    def test_another_waiting_thread_that_restarts_resumes_too(self):
        client.update_policy._RESTART_PENDING.set(); api = self._api()
        with mock.patch.object(client.api_training, "threading", SimpleNamespace(Thread=lambda **kw: SimpleNamespace(start=lambda: None),
                                                                              Event=threading.Event, current_thread=threading.current_thread)):
            api.start()                                          # its own waiter never runs here
        client.update_policy._restart_when_free(self.emit, None, lambda: False)   # e.g. the idle install's wait ends first
        self.restart.assert_called_once_with(resume_training=True)


class UploadThatNeverEnds(_Case):
    def test_without_stop_the_wait_ends_and_the_restart_stays_pending(self):
        self.uploading = True
        with mock.patch.object(client.update_policy, "REPAIR_UPLOAD_WAIT", 2):
            client.update_policy._restart_when_free(self.emit)
        self.assertEqual(len(self.sleeps), 4); self.restart.assert_not_called()
        self.assertTrue(client.update_policy._RESTART_PENDING.is_set())


if __name__ == "__main__":
    unittest.main()
