"""An update never installs after the user asked to stop, and a restart never cuts into a repair (or an upload)
that began while the release was being installed.

    python -m unittest discover -s tests -p test_update_stop_and_repair_guards.py -v
"""
import unittest
from types import SimpleNamespace
from unittest import mock

from support.stub_client import client

FILES = ("code", "html", (b"manifest", "sig"))


class StopRequested(unittest.TestCase):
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
        _, apply_, restart = self._call(client.update_policy._on_update_required, lambda: False)
        apply_.assert_called_once(); restart.assert_called_once()


class RepairBeginsBeforeTheRestart(unittest.TestCase):
    """The lock of the update is free again after `_apply_update`; a repair may take `_REPAIR_RUNNING` during the pause."""
    def setUp(self):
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

    def test_update_now_defers_if_training_starts_during_upload_wait(self):
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = lambda ev, data=None: None; api.no_update = False; api.thread = None
        client.update_policy._UPDATE_APPROVED.clear()
        self.addCleanup(client.update_policy._UPDATE_APPROVED.clear)
        polls = []

        def active():
            polls.append(1)
            if len(polls) == 1:
                api.thread = SimpleNamespace(is_alive=lambda: True)
                return True
            return False

        now = lambda target, **kw: SimpleNamespace(start=target)
        with mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=now)), \
             mock.patch.object(client.api_updates, "time", SimpleNamespace(sleep=lambda s: None)), \
             mock.patch.object(client.upload, "_upload_active", side_effect=active), \
             mock.patch.object(client, "check_for_update") as check, \
             mock.patch.object(client, "_restart_self") as restart:
            api.update_now()
        check.assert_not_called()
        restart.assert_not_called()
        self.assertTrue(client.update_policy._UPDATE_APPROVED.is_set())

    def test_update_now_does_not_restart_if_training_starts_during_install(self):
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = lambda ev, data=None: None; api.no_update = False; api.thread = None

        def training_starts():
            api.thread = SimpleNamespace(is_alive=lambda: True)
            return True

        now = lambda target, **kw: SimpleNamespace(start=target)
        with mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=now)), \
             mock.patch.object(client.api_updates, "time", SimpleNamespace(sleep=lambda s: None)), \
             mock.patch.object(client.upload, "_upload_active", lambda: False), \
             mock.patch.object(client, "check_for_update", side_effect=training_starts), \
             mock.patch.object(client, "_restart_self") as restart:
            api.update_now()
        restart.assert_not_called()

    def test_repair_releases_lock_if_thread_start_fails(self):
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = lambda ev, data=None: None; api.no_update = False; api.thread = None

        class _BrokenThread:
            def __init__(self, *a, **kw): pass
            def start(self): raise RuntimeError("can't start new thread")

        with mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=_BrokenThread)):
            with self.assertRaises(RuntimeError):
                api.repair()
        self.assertFalse(client.update_policy._REPAIR_RUNNING.locked())

    def test_update_now_refuses_if_repair_starts_during_upload_wait(self):
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        logs = []
        api.emit = lambda ev, data=None: logs.append((ev, data)); api.no_update = False; api.thread = None
        polls = []

        def active():
            polls.append(1)
            if len(polls) == 1:
                self.lock.acquire(blocking=False)
                return True
            return False

        now = lambda target, **kw: SimpleNamespace(start=target)
        with mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=now)), \
             mock.patch.object(client.api_updates, "time", SimpleNamespace(sleep=lambda s: None)), \
             mock.patch.object(client.upload, "_upload_active", side_effect=active), \
             mock.patch.object(client, "check_for_update") as check, \
             mock.patch.object(client, "_restart_self") as restart:
            api.update_now()
        check.assert_not_called()
        restart.assert_not_called()
        self.assertTrue(any("repair is running" in str(d) for ev, d in logs if ev == "log"))

    def test_idle_install_skips_restart_if_lab_becomes_busy_during_pause(self):
        lab_busy = [False]
        api = SimpleNamespace(thread=None, emit=lambda *a: None, _lab=SimpleNamespace(busy=lambda: lab_busy[0]))

        def lab_starts(*_a, **_k):
            lab_busy[0] = True
            return True

        with mock.patch.object(client.update_policy, "_update_mode", lambda: "auto"), \
             mock.patch.object(client.update_policy, "time", SimpleNamespace(sleep=lambda s: None)), \
             mock.patch.object(client.upload, "_upload_active", lambda: False), \
             mock.patch.object(client, "_newer_release", return_value=("9.9", FILES)), \
             mock.patch.object(client, "_apply_update", side_effect=lab_starts), \
             mock.patch.object(client, "_restart_self") as restart:
            client.update_policy._idle_install(api)
        restart.assert_not_called()

    def test_update_now_aborts_if_lab_becomes_busy_during_upload_wait_or_install(self):
        for phase in ("wait", "install"):
            with self.subTest(phase=phase):
                lab_busy = [False]
                api = client.jsapi.Api.__new__(client.jsapi.Api)
                api.emit = lambda ev, data=None: None; api.no_update = False; api.thread = None
                api._lab = SimpleNamespace(busy=lambda: lab_busy[0])
                polls = []

                def active():
                    polls.append(1)
                    if phase == "wait" and len(polls) == 1:
                        lab_busy[0] = True
                        return True
                    return False

                def do_update():
                    if phase == "install":
                        lab_busy[0] = True
                    return True

                now = lambda target, **kw: SimpleNamespace(start=target)
                with mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=now)), \
                     mock.patch.object(client.api_updates, "time", SimpleNamespace(sleep=lambda s: None)), \
                     mock.patch.object(client.upload, "_upload_active", side_effect=active), \
                     mock.patch.object(client, "check_for_update", side_effect=do_update) as check, \
                     mock.patch.object(client, "_restart_self") as restart:
                    api.update_now()
                restart.assert_not_called()
                if phase == "wait":
                    check.assert_not_called()

    def test_repair_refuses_if_lab_becomes_busy_during_upload_wait(self):
        lab_busy = [False]
        events = []
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = lambda ev, data=None: events.append((ev, data)); api.no_update = False; api.thread = None
        api._lab = SimpleNamespace(busy=lambda: lab_busy[0])
        polls = []

        def active():
            polls.append(1)
            if len(polls) == 1:
                lab_busy[0] = True
                return True
            return False

        now = lambda target, **kw: SimpleNamespace(start=target)
        with mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=now)), \
             mock.patch.object(client.api_updates, "time", SimpleNamespace(sleep=lambda s: None)), \
             mock.patch.object(client.upload, "_upload_active", side_effect=active), \
             mock.patch.object(client, "_repair") as do_repair, \
             mock.patch.object(client, "_restart_self") as restart:
            api.repair()
        do_repair.assert_not_called()
        restart.assert_not_called()
        self.assertIn(("repair_result", {"ok": False, "code": "training"}), events)

    def test_repair_hides_overlay_if_restart_is_deferred_after_repair(self):
        lab_busy = [False]
        events = []
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = lambda ev, data=None: events.append((ev, data)); api.no_update = False; api.thread = None
        api._lab = SimpleNamespace(busy=lambda: lab_busy[0])

        def do_repair(_log):
            lab_busy[0] = True
            return (["client.py"], None)

        now = lambda target, **kw: SimpleNamespace(start=target)
        with mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=now)), \
             mock.patch.object(client.api_updates, "time", SimpleNamespace(sleep=lambda s: None)), \
             mock.patch.object(client.upload, "_upload_active", lambda: False), \
             mock.patch.object(client, "_repair", side_effect=do_repair), \
             mock.patch.object(client, "_restart_self") as restart:
            api.repair()
        restart.assert_not_called()
        self.assertIn(("overlay_hide", {}), events)

    def test_stop_cancels_pending_training_restart(self):
        import threading
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = lambda ev, data=None: None
        api.stop_event = threading.Event()
        api.stop_after_current_event = threading.Event()
        release = threading.Event()
        worker = threading.Thread(target=lambda: release.wait(5.0), daemon=True)
        worker.start()
        api.thread = worker
        started = []
        api.start = lambda: started.append("start")

        relaunch_threads = []
        real_thread = threading.Thread

        def capture_thread(*args, **kwargs):
            th = real_thread(*args, **kwargs)
            if kwargs.get("name") == "restart-training":
                relaunch_threads.append(th)
            return th

        fake_threading = SimpleNamespace(**{**vars(threading), "Thread": capture_thread})

        try:
            with mock.patch.object(client.api_training, "threading", fake_threading):
                api._restart_training()
                api.stop()
        finally:
            release.set()
            worker.join(5.0)
            for th in relaunch_threads:
                th.join(5.0)

        self.assertEqual(len(relaunch_threads), 1)
        self.assertEqual(started, [])
        self.assertFalse(getattr(api, "_restart_pending", False))


if __name__ == "__main__":
    unittest.main()
