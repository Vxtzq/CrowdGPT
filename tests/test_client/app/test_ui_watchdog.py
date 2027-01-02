"""Tests for the Linux/WebKitGTK UI health watchdog."""
import os
import sys
import threading
import types
import unittest
from unittest import mock

from support.stub_client import client


class UiWatchdogUploadDrain(unittest.TestCase):
    def _bridge_loss(self, thread):
        order = []
        join_calls = []
        done = threading.Event()

        class _FakeWindow:
            def __init__(self):
                self.reloaded = False

            def load_html(self, _html):
                self.reloaded = True
                order.append("load_html")

            def evaluate_js(self, script):
                if "document.readyState" in script:
                    return "complete|1" if self.reloaded else None
                if "view-login" in script:
                    return "L|-"  # login form shown, pywebview bridge lost
                return None

        api = types.SimpleNamespace(
            _ui_ready=threading.Event(),
            auth_token="tok",
            username="alice",
            stop_event=threading.Event(),
            thread=thread,
            emit=lambda *a, **k: None,
            get_backends=lambda: None,
        )
        api._ui_ready.set()
        restore = []

        def fake_sleep(seconds):
            if seconds == 2.0:
                order.append("sleep_2")

        def fake_join(se=None, timeout=None):
            join_calls.append((se, api.stop_event.is_set(), timeout))
            order.append("join_upload")

        def fake_restart(*, resume_training=False):
            order.append(("restart", resume_training))
            restore.append(os.environ.get("CROWDGPT_RESTORE_SESSION"))
            done.set()
            raise SystemExit()

        fake_sys = types.SimpleNamespace(**{**vars(sys), "platform": "linux"})
        fake_time = types.SimpleNamespace(sleep=fake_sleep, time=lambda: 0.0)
        started = []
        real_thread = threading.Thread

        def capture_thread(*args, **kwargs):
            th = real_thread(*args, **kwargs)
            if kwargs.get("name") == "ui-health":
                started.append(th)
            return th

        fake_threading = types.SimpleNamespace(**{**vars(threading), "Thread": capture_thread})

        with mock.patch.dict(os.environ, {"CROWDGPT_UI_WATCHDOG": "1", "CROWDGPT_UI_RESTARTS": "0"}), \
             mock.patch.object(client.ui_watchdog, "sys", fake_sys), \
             mock.patch.object(client.ui_watchdog, "time", fake_time), \
             mock.patch.object(client.ui_watchdog, "threading", fake_threading), \
             mock.patch.object(client.upload, "_upload_active", lambda: True), \
             mock.patch.object(client.upload, "_join_upload", side_effect=fake_join), \
             mock.patch.object(client, "_restart_self", side_effect=fake_restart):
            try:
                client.ui_watchdog._start_ui_health_watchdog(_FakeWindow(), lambda: "<html/>", api)
                self.assertTrue(done.wait(5.0), "watchdog did not trigger restart")
            finally:
                for th in started:
                    th.join(5.0)

        self.assertEqual(len(started), 1)
        self.assertEqual(restore, ["1"])
        return api, join_calls, order

    def test_bridge_loss_restart_waits_for_inflight_upload(self):
        training = types.SimpleNamespace(is_alive=lambda: True)
        api, join_calls, order = self._bridge_loss(training)
        self.assertEqual(join_calls, [(api.stop_event, True, None)])
        self.assertEqual(order, ["load_html", "sleep_2", "join_upload", ("restart", True)])

    def test_bridge_loss_restart_of_an_idle_window_does_not_start_training(self):
        api, join_calls, order = self._bridge_loss(None)
        self.assertEqual(join_calls, [(api.stop_event, False, None)])
        self.assertEqual(order, ["load_html", "sleep_2", "join_upload", ("restart", False)])

    def test_restored_session_signs_in_without_starting(self):
        import json, tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            token_file = Path(tmp) / "auth_token.json"
            token_file.write_text(json.dumps({"token": "tok", "username": "alice", "server": "http://x"}))
            with mock.patch.object(client.storage, "AUTH_TOKEN_FILE", token_file), \
                 mock.patch.dict(os.environ, {"CROWDGPT_RESTORE_SESSION": "1"}):
                api = client.jsapi.Api()
                self.assertNotIn("CROWDGPT_RESTORE_SESSION", os.environ)
            self.assertTrue(token_file.exists())             # not remembered, but kept for this restart
            events = []
            api.emit = lambda ev, data=None: events.append(ev)
            api.get_update_policy = lambda: None
            api.start = mock.Mock()
            api._mark_ui_ready()
        self.assertEqual((api.auth_token, api.username), ("tok", "alice"))
        self.assertIn("login_success", events)
        api.start.assert_not_called()

    def test_bridge_loss_skips_restart_while_seneca_lab_is_busy(self):
        reloads = [0]

        class _FakeWindow:
            def load_html(self, _html):
                reloads[0] += 1

            def evaluate_js(self, script):
                if "document.readyState" in script:
                    return "complete|1" if reloads[0] > 0 else None
                if "view-login" in script:
                    return "L|-"
                return None

        api = types.SimpleNamespace(
            _ui_ready=threading.Event(),
            auth_token="tok",
            username="alice",
            stop_event=threading.Event(),
            thread=None,
            _lab=types.SimpleNamespace(busy=lambda: True),
            emit=lambda *a, **k: None,
            get_backends=lambda: None,
        )
        api._ui_ready.set()

        fake_sys = types.SimpleNamespace(**{**vars(sys), "platform": "linux"})
        fake_time = types.SimpleNamespace(sleep=lambda _s: None, time=lambda: 0.0)
        started = []
        real_thread = threading.Thread

        def capture_thread(*args, **kwargs):
            th = real_thread(*args, **kwargs)
            if kwargs.get("name") == "ui-health":
                started.append(th)
            return th

        fake_threading = types.SimpleNamespace(**{**vars(threading), "Thread": capture_thread})

        with mock.patch.dict(os.environ, {"CROWDGPT_UI_WATCHDOG": "1", "CROWDGPT_UI_RESTARTS": "0"}), \
             mock.patch.object(client.ui_watchdog, "sys", fake_sys), \
             mock.patch.object(client.ui_watchdog, "time", fake_time), \
             mock.patch.object(client.ui_watchdog, "threading", fake_threading), \
             mock.patch.object(client, "_restart_self", side_effect=AssertionError("must not restart during lab")) as restart:
            client.ui_watchdog._start_ui_health_watchdog(_FakeWindow(), lambda: "<html/>", api)
            for th in started:
                th.join(5.0)
        self.assertEqual(len(started), 1)
        self.assertFalse(started[0].is_alive())
        self.assertGreater(reloads[0], 0)
        restart.assert_not_called()

    def test_bridge_loss_skips_restart_while_repair_or_update_lock_is_held(self):
        for lock_name, lock in (
            ("repair", client.update_policy._REPAIR_RUNNING),
            ("update", client._UPDATE_LOCK),
        ):
            with self.subTest(lock=lock_name):
                reloads = [0]

                class _FakeWindow:
                    def load_html(self, _html):
                        reloads[0] += 1

                    def evaluate_js(self, script):
                        if "document.readyState" in script:
                            return "complete|1" if reloads[0] > 0 else None
                        if "view-login" in script:
                            return "L|-"
                        return None

                api = types.SimpleNamespace(
                    _ui_ready=threading.Event(),
                    auth_token="tok",
                    username="alice",
                    stop_event=threading.Event(),
                    thread=None,
                    emit=lambda *a, **k: None,
                    get_backends=lambda: None,
                )
                api._ui_ready.set()
                fake_sys = types.SimpleNamespace(**{**vars(sys), "platform": "linux"})
                fake_time = types.SimpleNamespace(sleep=lambda _s: None, time=lambda: 0.0)
                started = []
                real_thread = threading.Thread

                def capture_thread(*args, **kwargs):
                    th = real_thread(*args, **kwargs)
                    if kwargs.get("name") == "ui-health":
                        started.append(th)
                    return th

                fake_threading = types.SimpleNamespace(**{**vars(threading), "Thread": capture_thread})
                acquired = lock.acquire(blocking=False)
                self.assertTrue(acquired)
                try:
                    with mock.patch.dict(os.environ, {"CROWDGPT_UI_WATCHDOG": "1", "CROWDGPT_UI_RESTARTS": "0"}), \
                         mock.patch.object(client.ui_watchdog, "sys", fake_sys), \
                         mock.patch.object(client.ui_watchdog, "time", fake_time), \
                         mock.patch.object(client.ui_watchdog, "threading", fake_threading), \
                         mock.patch.object(client, "_restart_self", side_effect=AssertionError("must not restart")) as restart:
                        client.ui_watchdog._start_ui_health_watchdog(_FakeWindow(), lambda: "<html/>", api)
                        for th in started:
                            th.join(5.0)
                finally:
                    if acquired:
                        lock.release()
                self.assertGreater(reloads[0], 0)
                restart.assert_not_called()


class EvalJsTests(unittest.TestCase):
    def test_returns_result_swallows_errors_and_honors_timeout(self):
        ok_win = types.SimpleNamespace(evaluate_js=lambda script: f"ok:{script}")
        self.assertEqual(client.ui_watchdog._eval_js(ok_win, "1+1", timeout=1.0), "ok:1+1")

        def boom(_script):
            raise RuntimeError("webview closed")

        err_win = types.SimpleNamespace(evaluate_js=boom)
        self.assertIsNone(client.ui_watchdog._eval_js(err_win, "1+1", timeout=1.0))

        gate = threading.Event()
        slow_win = types.SimpleNamespace(evaluate_js=lambda _script: gate.wait(5.0) and "late")
        try:
            self.assertIsNone(client.ui_watchdog._eval_js(slow_win, "1+1", timeout=0.05))
        finally:
            gate.set()


if __name__ == "__main__":
    unittest.main()
