"""Tests for the Linux/WebKitGTK UI health watchdog."""
import os
import sys
import threading
import types
import unittest
from unittest import mock

from support.stub_client import client


class UiWatchdogUploadDrain(unittest.TestCase):
    def test_bridge_loss_restart_waits_for_inflight_upload(self):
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
            thread=None,
            emit=lambda *a, **k: None,
            get_backends=lambda: None,
        )
        api._ui_ready.set()

        def fake_sleep(seconds):
            if seconds == 2.0:
                order.append("sleep_2")

        def fake_join(se=None, timeout=None):
            join_calls.append((se, api.stop_event.is_set(), timeout))
            order.append("join_upload")

        def fake_restart(*, resume_training=False):
            order.append(("restart", resume_training))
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
        self.assertEqual(join_calls, [(api.stop_event, True, None)])
        self.assertEqual(order, ["load_html", "sleep_2", "join_upload", ("restart", True)])


if __name__ == "__main__":
    unittest.main()
