"""An open window that trains nothing looks for a newer release now and then and shows the update notice. It never
restarts by itself: somebody may have stopped training to use the computer, and the window would pop up over it."""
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
    def _run(self, looks=1, mode="auto", training=None, uploading=False, remote="9.9", fetch=None):
        """Run the loop for some looks; returns (events, sleeps, fetches)."""
        events, sleeps = [], []
        api = SimpleNamespace(thread=training, emit=lambda ev, data: events.append((ev, data.get("version"))))

        def sleep(s):
            sleeps.append(s)
            if len(sleeps) > looks: raise Done
        fetched = mock.Mock(side_effect=fetch or (lambda: (remote, "h", "h")))
        started = {}
        fake_thread = lambda target, **kw: SimpleNamespace(start=lambda: started.update(kw, target=target))
        with mock.patch.object(client.update_policy, "_update_mode", lambda: mode), \
             mock.patch.object(client.upload, "_upload_active", lambda: uploading), \
             mock.patch.object(client, "_fetch_remote_version", fetched), \
             mock.patch.object(client.update_policy, "_UPDATE_PROMPTED", set()), \
             mock.patch.object(client.update_policy, "time", SimpleNamespace(sleep=sleep)), \
             mock.patch.object(client.update_policy, "threading", SimpleNamespace(Thread=fake_thread)), \
             mock.patch.object(client, "check_for_update") as install, \
             mock.patch.object(client, "_restart_self") as restart:
            client.update_policy._idle_update_start(api)
            self.assertTrue(started["daemon"])
            with self.assertRaises(Done): started["target"]()
        install.assert_not_called(); restart.assert_not_called()
        return events, sleeps, fetched.call_count

    def test_a_newer_release_shows_the_notice(self):
        for mode in ("auto", "ask"):
            with self.subTest(mode=mode):
                self.assertEqual(self._run(mode=mode)[0], [("update_available", "9.9")])

    def test_the_notice_shows_once_per_version(self):
        events, _, fetches = self._run(looks=3)
        self.assertEqual(events, [("update_available", "9.9")]); self.assertEqual(fetches, 3)

    def test_nothing_newer_shows_nothing(self):
        self.assertEqual(self._run(remote=client.CLIENT_VERSION)[0], [])

    def test_training_is_left_to_the_check_between_tasks(self):
        events, _, fetches = self._run(training=thread(True))
        self.assertEqual((events, fetches), ([], 0))

    def test_a_finished_run_counts_as_idle(self):
        self.assertEqual(self._run(training=thread(False))[0], [("update_available", "9.9")])

    def test_waits_for_the_next_look_while_an_upload_runs(self):
        self.assertEqual(self._run(uploading=True)[2], 0)

    def test_waits_for_the_next_look_while_a_repair_runs(self):
        # a repair reads the release's file list from the shared manifest: a look in the middle could swap the release
        lock = client.update_policy._REPAIR_RUNNING
        self.assertTrue(lock.acquire(blocking=False))
        try: self.assertEqual(self._run()[2], 0)
        finally: lock.release()

    def test_off_and_unanswered_never_look(self):
        for mode in ("off", "pending"):
            with self.subTest(mode=mode): self.assertEqual(self._run(mode=mode)[2], 0)

    def test_a_failed_look_does_not_end_the_loop(self):
        answers = iter([OSError("no network"), ("9.9", "h", "h")])

        def fetch():
            a = next(answers)
            if isinstance(a, Exception): raise a
            return a
        self.assertEqual(self._run(looks=2, fetch=fetch)[0], [("update_available", "9.9")])

    def test_the_first_look_is_soon_and_the_rest_are_rare(self):
        sleeps = self._run(looks=3)[1]
        self.assertLessEqual(sleeps[0], 120); self.assertTrue(all(s >= 900 for s in sleeps[1:]), sleeps)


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
