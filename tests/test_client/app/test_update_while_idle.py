"""An open window that trains nothing looks for a newer release now and then. With the policy 'ask' it shows the
update notice; with 'auto' it installs the release and restarts (CD-087), unless something runs: a round, an upload
or a repair, checked again right before the install. Dev mode makes 'auto' behave as 'ask'."""
import os
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from support.stub_client import client, reset_restart_state


class Done(BaseException):
    """Ends the endless loop from its sleep."""


def thread(alive):
    return SimpleNamespace(is_alive=lambda: alive)


FILES = ("code", "html", (b"manifest", "sig"))


class IdleLook(unittest.TestCase):
    def setUp(self):
        reset_restart_state(self)

    def _run(self, looks=1, mode="auto", training=None, uploading=False, remote="9.9", fetch=None, newer=None,
             installed=True, busy_after_download=None, dev=False, env_mode=None, start_during_pause=False):
        """Run the loop for some looks; returns a namespace of what happened."""
        events, sleeps = [], []
        api = SimpleNamespace(thread=training, emit=lambda ev, data: events.append((ev, data.get("version") if isinstance(data, dict) else data)))

        def sleep(s):
            if s < 10:                                    # the pause before a restart, not the wait between looks
                if start_during_pause: api.thread = thread(True)
                return
            sleeps.append(s)
            if len(sleeps) > looks: raise Done
        fetched = mock.Mock(side_effect=fetch or (lambda: (remote, "h", "h")))
        state = {"uploading": uploading}

        def newer_release():
            if busy_after_download: busy_after_download(state, api)
            return newer if newer is not None else ((remote, FILES) if remote != client.CLIENT_VERSION else (None, None))
        newer_mock = mock.Mock(side_effect=newer_release)
        started = {}
        fake_thread = lambda target, **kw: SimpleNamespace(start=lambda: started.update(kw, target=target))
        patches = [mock.patch.object(client.upload, "_upload_active", lambda: state["uploading"]),
                   mock.patch.object(client, "_fetch_remote_version", fetched),
                   mock.patch.object(client, "_newer_release", newer_mock),
                   mock.patch.object(client.update_policy, "_UPDATE_PROMPTED", set()),
                   mock.patch.object(client.update_policy, "time", SimpleNamespace(sleep=sleep)),
                   mock.patch.object(client.update_policy, "threading", SimpleNamespace(Thread=fake_thread)),
                   mock.patch.object(client, "_apply_update", return_value=installed),
                   mock.patch.object(client, "_restart_self")]
        if env_mode is None: patches.append(mock.patch.object(client.update_policy, "_update_mode", lambda: mode))
        else: patches += [mock.patch.dict(os.environ, {"CROWDGPT_UPDATE_POLICY": env_mode}),
                          mock.patch.object(client.update_policy, "_dev_mode", lambda: dev)]
        for p in patches: p.start()
        try:
            client.update_policy._idle_update_start(api)
            self.assertTrue(started["daemon"])
            with self.assertRaises(Done): started["target"]()
            apply_, restart = client._apply_update, client._restart_self
        finally:
            for p in reversed(patches): p.stop()
        return SimpleNamespace(events=events, sleeps=sleeps, fetches=fetched.call_count, downloads=newer_mock.call_count,
                               apply=apply_, restart=restart)

    # ---- ask: the notice, nothing else ----
    def test_ask_shows_the_notice_and_installs_nothing(self):
        r = self._run(mode="ask")
        self.assertEqual(r.events, [("update_available", "9.9")])
        r.apply.assert_not_called(); r.restart.assert_not_called()

    def test_the_notice_shows_once_per_version(self):
        r = self._run(looks=3, mode="ask")
        self.assertEqual(r.events, [("update_available", "9.9")]); self.assertEqual(r.fetches, 3)

    def test_dev_mode_turns_auto_into_ask(self):
        r = self._run(env_mode="auto", dev=True)
        self.assertEqual(r.events, [("update_available", "9.9")])
        r.apply.assert_not_called(); r.restart.assert_not_called()

    # ---- auto: install and restart ----
    def test_auto_installs_the_release_it_downloaded_and_restarts_idle(self):
        r = self._run(mode="auto")
        r.apply.assert_called_once_with(FILES); r.restart.assert_called_once_with(resume_training=False)
        self.assertEqual(r.downloads, 1)
        self.assertEqual([e for e, _ in r.events], ["log"])

    def test_auto_in_a_normal_install_is_auto(self):
        r = self._run(env_mode="auto", dev=False)
        r.apply.assert_called_once(); r.restart.assert_called_once()

    def test_start_pressed_before_the_restart_is_kept(self):
        r = self._run(start_during_pause=True)
        r.restart.assert_called_once_with(resume_training=True)

    def test_a_failed_install_restarts_nothing(self):
        r = self._run(installed=False)
        r.apply.assert_called_once(); r.restart.assert_not_called()

    def test_nothing_newer_installs_nothing(self):
        r = self._run(remote=client.CLIENT_VERSION)
        r.apply.assert_not_called(); r.restart.assert_not_called(); self.assertEqual(r.events, [])

    # ---- installed already (the warm-up, an earlier check): restart, no second download ----
    def test_a_pending_restart_is_done_without_downloading_again(self):
        for mode in ("auto", "ask", "off"):
            with self.subTest(mode=mode):
                client.update_policy._RESTART_PENDING.set()
                r = self._run(mode=mode)
                self.assertEqual((r.fetches, r.downloads), (0, 0)); r.apply.assert_not_called()
                r.restart.assert_called_once_with(resume_training=False)

    def test_a_pending_restart_waits_while_a_round_runs_or_a_repair_is_on(self):
        client.update_policy._RESTART_PENDING.set()
        r = self._run(training=thread(True)); r.restart.assert_not_called()
        lock = client.update_policy._REPAIR_RUNNING
        self.assertTrue(lock.acquire(blocking=False))
        try: r = self._run(); r.restart.assert_not_called()
        finally: lock.release()
        r = self._run(); r.restart.assert_called_once_with(resume_training=False)     # the repair ended: the next look restarts
        self.assertEqual(r.downloads, 0)

    # ---- the guards, before the download and again right before the install ----
    def test_training_is_left_to_the_check_between_tasks(self):
        for mode in ("auto", "ask"):
            with self.subTest(mode=mode):
                r = self._run(mode=mode, training=thread(True))
                self.assertEqual((r.events, r.fetches, r.downloads), ([], 0, 0)); r.apply.assert_not_called(); r.restart.assert_not_called()

    def test_a_finished_run_counts_as_idle(self):
        r = self._run(mode="ask", training=thread(False))
        self.assertEqual(r.events, [("update_available", "9.9")])
        r = self._run(mode="auto", training=thread(False)); r.restart.assert_called_once()

    def test_waits_for_the_next_look_while_an_upload_runs(self):
        for mode in ("auto", "ask"):
            with self.subTest(mode=mode):
                r = self._run(mode=mode, uploading=True)
                self.assertEqual((r.fetches, r.downloads), (0, 0)); r.apply.assert_not_called(); r.restart.assert_not_called()

    def test_waits_for_the_next_look_while_a_repair_runs(self):
        # a repair reads the release's file list from the shared manifest: a look in the middle could swap the release
        lock = client.update_policy._REPAIR_RUNNING
        self.assertTrue(lock.acquire(blocking=False))
        try:
            for mode in ("auto", "ask"):
                with self.subTest(mode=mode):
                    r = self._run(mode=mode)
                    self.assertEqual((r.fetches, r.downloads), (0, 0)); r.apply.assert_not_called(); r.restart.assert_not_called()
        finally: lock.release()

    def test_a_round_started_during_the_download_stops_the_install(self):
        def start_pressed(state, api): api.thread = thread(True)
        r = self._run(busy_after_download=start_pressed)
        self.assertEqual(r.downloads, 1); r.apply.assert_not_called(); r.restart.assert_not_called()

    def test_an_upload_begun_during_the_download_stops_the_install(self):
        def upload_begins(state, api): state["uploading"] = True
        r = self._run(busy_after_download=upload_begins)
        r.apply.assert_not_called(); r.restart.assert_not_called()

    def test_a_repair_begun_during_the_download_stops_the_install(self):
        lock = client.update_policy._REPAIR_RUNNING
        def repair_begins(state, api): lock.acquire(blocking=False)
        try: r = self._run(busy_after_download=repair_begins)
        finally:
            if lock.locked(): lock.release()
        r.apply.assert_not_called(); r.restart.assert_not_called()

    def test_a_policy_turned_off_during_the_download_stops_the_install(self):
        modes = iter(["off"])      # the loop saw "auto"; the answer given again right before the install is "off"
        with mock.patch.object(client.update_policy, "_update_mode", lambda: next(modes)):
            api = SimpleNamespace(thread=None, emit=lambda *a: None)
            with mock.patch.object(client, "_newer_release", return_value=("9.9", FILES)), \
                 mock.patch.object(client, "_apply_update") as apply_, mock.patch.object(client, "_restart_self") as restart, \
                 mock.patch.object(client.upload, "_upload_active", lambda: False):
                client.update_policy._idle_install(api)
        apply_.assert_not_called(); restart.assert_not_called()

    def test_off_and_unanswered_never_look(self):
        for mode in ("off", "pending"):
            with self.subTest(mode=mode):
                r = self._run(mode=mode); self.assertEqual((r.fetches, r.downloads), (0, 0)); r.apply.assert_not_called()

    def test_a_failed_look_does_not_end_the_loop(self):
        answers = iter([OSError("no network"), ("9.9", "h", "h")])

        def fetch():
            a = next(answers)
            if isinstance(a, Exception): raise a
            return a
        self.assertEqual(self._run(looks=2, mode="ask", fetch=fetch).events, [("update_available", "9.9")])

    def test_the_first_look_is_soon_and_the_rest_are_rare(self):
        sleeps = self._run(looks=3).sleeps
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
    def setUp(self):
        reset_restart_state(self)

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
             mock.patch.object(client, "_newer_release", lambda: ("9.9", FILES)), \
             mock.patch.object(client, "_apply_update", lambda files: True), \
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
