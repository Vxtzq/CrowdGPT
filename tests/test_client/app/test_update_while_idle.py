"""An open window that trains nothing looks for a newer release now and then. In 'ask' mode it shows the update
notice; in 'auto' mode it installs the release and restarts, without resuming training. It stays put while a
round, an upload or a repair runs, and checks again right before the restart."""
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from support.stub_client import client


class Done(BaseException):
    """Ends the endless loop from its sleep."""


def thread(alive):
    return SimpleNamespace(is_alive=lambda: alive)


class IdleLook(unittest.TestCase):
    def _run(self, looks=1, mode="auto", training=None, uploading=False, remote="9.9", fetch=None, install=False,
             on_check=None, during_pause=None, approved=False):
        """Run the loop for some looks; returns the events, sleeps and mocks."""
        events, sleeps, state = [], [], {"uploading": uploading}
        approved_flag = threading.Event()
        if approved: approved_flag.set()
        api = SimpleNamespace(thread=training,
                              emit=lambda ev, data=None: events.append(
                                  (ev, data.get("version") if isinstance(data, dict) else data)))

        def sleep(s):
            if s in (60.0, 1800.0):
                sleeps.append(s)
                if len(sleeps) > looks: raise Done
            elif s == 2 and during_pause is not None:
                during_pause(api, state)
        fetched = mock.Mock(side_effect=fetch or (lambda: (remote, "h", "h")))

        def check():
            if on_check is not None: on_check(api, state)
            return install
        started = {}
        fake_thread = lambda target, **kw: SimpleNamespace(start=lambda: started.update(kw, target=target))
        with mock.patch.object(client.update_policy, "_update_mode", lambda: mode), \
             mock.patch.object(client.upload, "_upload_active", lambda: state["uploading"]), \
             mock.patch.object(client, "_fetch_remote_version", fetched), \
             mock.patch.object(client.update_policy, "_UPDATE_PROMPTED", set()), \
             mock.patch.object(client.update_policy, "_UPDATE_APPROVED", approved_flag), \
             mock.patch.object(client.update_policy, "time", SimpleNamespace(sleep=sleep)), \
             mock.patch.object(client.update_policy, "threading", SimpleNamespace(Thread=fake_thread)), \
             mock.patch.object(client, "check_for_update", side_effect=check) as install_mock, \
             mock.patch.object(client, "_restart_self") as restart:
            client.update_policy._idle_update_start(api)
            self.assertTrue(started["daemon"])
            with self.assertRaises(Done): started["target"]()
        return SimpleNamespace(events=events, sleeps=sleeps, fetched=fetched, check=install_mock, restart=restart)

    def test_ask_shows_the_notice_once_per_version(self):
        r = self._run(mode="ask", looks=3)
        self.assertEqual(r.events, [("update_available", "9.9")])
        self.assertEqual(r.fetched.call_count, 3)
        r.check.assert_not_called(); r.restart.assert_not_called()

    def test_nothing_newer_shows_nothing(self):
        self.assertEqual(self._run(mode="ask", remote=client.CLIENT_VERSION).events, [])

    def test_auto_installs_and_restarts_without_resuming(self):
        r = self._run(mode="auto", install=True)
        r.check.assert_called_once_with()
        r.restart.assert_called_once_with(resume_training=False)
        logs = [d for ev, d in r.events if ev == "log"]
        self.assertTrue(any("Updated to a new version — restarting..." in line for line in logs), r.events)

    def test_auto_with_nothing_to_install_stays_quiet(self):
        r = self._run(mode="auto", install=False)
        r.check.assert_called_once_with()
        r.restart.assert_not_called()
        self.assertEqual(r.events, [])
        self.assertEqual(r.fetched.call_count, 0)

    def test_training_is_left_to_the_check_between_tasks(self):
        for mode in ("ask", "auto"):
            with self.subTest(mode=mode):
                r = self._run(mode=mode, training=thread(True))
                self.assertEqual((r.events, r.fetched.call_count), ([], 0))
                r.check.assert_not_called(); r.restart.assert_not_called()

    def test_a_finished_run_counts_as_idle(self):
        self.assertEqual(self._run(mode="ask", training=thread(False)).events, [("update_available", "9.9")])

    def test_waits_for_the_next_look_while_an_upload_runs(self):
        for mode in ("ask", "auto"):
            with self.subTest(mode=mode):
                r = self._run(mode=mode, uploading=True)
                self.assertEqual((r.events, r.fetched.call_count), ([], 0))
                r.check.assert_not_called(); r.restart.assert_not_called()

    def test_waits_for_the_next_look_while_a_repair_runs(self):
        # a repair reads the release's file list from the shared manifest: a look in the middle could swap the release
        lock = client.update_policy._REPAIR_RUNNING
        self.assertTrue(lock.acquire(blocking=False))
        try:
            for mode in ("ask", "auto"):
                with self.subTest(mode=mode):
                    r = self._run(mode=mode)
                    self.assertEqual((r.events, r.fetched.call_count), ([], 0))
                    r.check.assert_not_called(); r.restart.assert_not_called()
        finally: lock.release()

    def test_off_and_unanswered_never_look(self):
        for mode in ("off", "pending"):
            with self.subTest(mode=mode):
                r = self._run(mode=mode)
                self.assertEqual(r.fetched.call_count, 0)
                r.check.assert_not_called(); r.restart.assert_not_called()

    def test_approved_update_installs_while_idle_whatever_the_saved_policy(self):
        for mode in ("off", "pending", "ask"):
            with self.subTest(mode=mode):
                r = self._run(mode=mode, install=True, approved=True)
                r.check.assert_called_once_with()
                r.restart.assert_called_once_with(resume_training=False)
                logs = [d for ev, d in r.events if ev == "log"]
                self.assertTrue(any("Updated to a new version — restarting..." in line for line in logs), r.events)
                self.assertFalse(any(ev == "update_available" for ev, _ in r.events), r.events)

    def test_a_failed_look_does_not_end_the_loop(self):
        answers = iter([OSError("no network"), ("9.9", "h", "h")])

        def fetch():
            a = next(answers)
            if isinstance(a, Exception): raise a
            return a
        self.assertEqual(self._run(mode="ask", looks=2, fetch=fetch).events, [("update_available", "9.9")])

    def test_the_first_look_is_soon_and_the_rest_are_rare(self):
        sleeps = self._run(mode="ask", looks=3).sleeps
        self.assertLessEqual(sleeps[0], 120); self.assertTrue(all(s >= 900 for s in sleeps[1:]), sleeps)

    def test_training_starting_during_the_check_keeps_the_client_up(self):
        r = self._run(mode="auto", install=True,
                      on_check=lambda api, state: setattr(api, "thread", thread(True)))
        r.check.assert_called_once_with()
        r.restart.assert_not_called()

    def test_upload_starting_during_the_check_keeps_the_client_up(self):
        r = self._run(mode="auto", install=True,
                      on_check=lambda api, state: state.__setitem__("uploading", True))
        r.check.assert_called_once_with()
        r.restart.assert_not_called()

    def test_training_or_upload_starting_during_the_restart_pause_keeps_the_client_up(self):
        def training(api, state): api.thread = thread(True)
        def uploading(api, state): state["uploading"] = True
        for name, during in (("training", training), ("upload", uploading)):
            with self.subTest(name):
                r = self._run(mode="auto", install=True, during_pause=during)
                r.check.assert_called_once_with()
                r.restart.assert_not_called()

    def test_repair_starting_during_the_restart_pause_keeps_the_client_up(self):
        lock = client.update_policy._REPAIR_RUNNING
        try:
            r = self._run(mode="auto", install=True,
                          during_pause=lambda api, state: lock.acquire(blocking=False))
            r.check.assert_called_once_with()
            r.restart.assert_not_called()
        finally:
            if lock.locked(): lock.release()


class Window(unittest.TestCase):
    def _open(self, no_update):
        api = mock.MagicMock()
        with mock.patch.multiple(client.webviewlib, _WEBVIEW_OK=True, webview=mock.MagicMock(), create=True), \
             mock.patch.multiple(client.jsapi, Api=lambda: api), \
             mock.patch.multiple(client.hw_warmup, _load_hw_cache=mock.DEFAULT), \
             mock.patch.multiple(client.stall_watchdog, _start_stall_watchdog=mock.DEFAULT), \
             mock.patch.multiple(client.webpage, _load_client_html_template=lambda: "<html>", render_client_html=mock.DEFAULT,
                                 render_gui_html=mock.DEFAULT), \
             mock.patch.multiple(client.gui, _create_window_safe=mock.DEFAULT, _start_icon_kwargs=lambda: {}) , \
             mock.patch.multiple(client.event_sink, PywebviewSink=mock.DEFAULT), \
             mock.patch.multiple(client.dash_glue, _dash_start=mock.DEFAULT), \
             mock.patch.multiple(client.ui_watchdog, _start_ui_health_watchdog=mock.DEFAULT), \
             mock.patch.multiple(client.icons, _find_best_icon=lambda: (None, None), ICON_PATH=None, WINDOWS_ICO_PATH=None), \
             mock.patch.multiple(client.device_state, _GUI_MODE=client.device_state._GUI_MODE), \
             mock.patch.object(client.gui, "sys", SimpleNamespace(platform="test", setswitchinterval=lambda _s: None)), \
             mock.patch.multiple(client.update_policy, _idle_update_start=mock.DEFAULT) as m:
            self.assertEqual(client.gui.run_gui(SimpleNamespace(server="http://x", no_update=no_update)), 0)
        return m["_idle_update_start"], api

    def test_the_window_starts_it(self):
        start, api = self._open(no_update=False)
        start.assert_called_once_with(api)

    def test_not_with_updates_off(self):
        self._open(no_update=True)[0].assert_not_called()


class ChoosingAutomatic(unittest.TestCase):
    """Picking "Update automatically" looks for an update at once. With nothing running, the client that comes back
    must not start training: nobody pressed Start."""
    def _choose(self, training=None, start_meanwhile=False):
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.thread, api.emit = training, lambda ev, data=None: None
        ran = []

        def pause(_s):
            if start_meanwhile: api.thread = thread(True)
        now = lambda target, **kw: SimpleNamespace(start=lambda: (ran.append(1), target()))
        with mock.patch.multiple(client.update_policy, _save_update_mode=lambda mode: mode, _update_mode=lambda: "auto",
                                 time=SimpleNamespace(sleep=pause)), \
             mock.patch.object(client.upload, "_upload_active", lambda: False), \
             mock.patch.object(client.api_updates, "threading", SimpleNamespace(Thread=now)), \
             mock.patch.object(client.api_training, "threading", SimpleNamespace(current_thread=threading.current_thread)), \
             mock.patch.object(client, "check_for_update", lambda: True), \
             mock.patch.object(client, "_restart_self") as restart:
            api.set_update_policy("auto")
        return restart, ran

    def test_an_idle_client_comes_back_idle(self):
        for before in (None, thread(False)):
            with self.subTest(thread=before):
                self._choose(before)[0].assert_called_once_with(resume_training=False)

    def test_start_pressed_meanwhile_is_kept(self):
        self._choose(start_meanwhile=True)[0].assert_called_once_with(resume_training=True)

    def test_while_training_it_is_left_to_the_check_between_tasks(self):
        restart, ran = self._choose(thread(True))
        restart.assert_not_called(); self.assertEqual(ran, [])


if __name__ == "__main__":
    unittest.main()
