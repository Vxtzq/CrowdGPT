"""Automatic updates while the client trains without a pause.

A task's delta uploads in the background, so when the task ends its upload is nearly always still running. The
update check used to give up in that case, and the next one found the next upload. Now a newer release is
installed as soon as the upload is done, before the next task starts.

    python -m unittest discover -s tests -p test_update_after_upload.py -v
"""
import argparse
import os
import threading
import time
import types
import unittest
from unittest import mock

from support.release_signing import manifest_bytes
from support.stub_client import _Events, client

NEW = ("9.9", "a" * 64, "b" * 64)          # version, client.py hash, client.html hash


class _SpyLock:
    def __init__(self):
        self._lock = threading.RLock(); self.depth = 0

    def __enter__(self):
        self._lock.acquire(); self.depth += 1; return self

    def __exit__(self, *exc):
        self.depth -= 1; self._lock.release()


class _Case(unittest.TestCase):
    def setUp(self):
        self.emit = _Events(); self.order = []
        self.release = threading.Event(); self.addCleanup(self.release.set)
        self.training = threading.Event()                      # Stop
        for p in (mock.patch.object(client.upload, "_upload_thread", None),
                  mock.patch.multiple(client.update_policy, _UPDATE_APPROVED=threading.Event(), _UPDATE_PROMPTED=set(),
                                      _update_mode=lambda: self.mode),
                  # client.py's own functions, which the package reaches through `launcher`
                  mock.patch.multiple(client, _fetch_remote_version=lambda: self.fetched(),
                                      _download_new_client=lambda *_a: self.files,
                                      _apply_update=lambda _f: self.order.append("install") or True,
                                      _restart_self=lambda resume_training=False: self.order.append(("restart", resume_training))),
                  # a clock of our own: the polls and pauses take a moment instead of seconds
                  mock.patch.object(client.update_policy, "time", types.SimpleNamespace(**{**vars(time), "sleep": lambda _s: time.sleep(0.002)}))):
            p.start(); self.addCleanup(p.stop)
        self.mode, self.remote, self.files = "auto", NEW, ("client", "html")

    def fetched(self):
        """What `_fetch_remote_version` returns: the release with the manifest it was read from."""
        version = self.remote[0]
        return client._Release(self.remote, (manifest_bytes(client, version, {}), "sig")) if version else self.remote

    def upload(self):
        """An upload that is still running, until self.release is set."""
        def run():
            self.release.wait(10); self.order.append("uploaded")
        client.upload._upload_thread = threading.Thread(target=run, daemon=True); client.upload._upload_thread.start()

    def check(self, stop=None):
        """Run the check in a thread, as the training loop does; returns that thread."""
        t = threading.Thread(target=client.update_policy._check_updates_between_rounds, args=(self.emit, stop or self.training.is_set), daemon=True)
        t.start(); return t

    def wait_for(self, cond):
        end = time.monotonic() + 5
        while not cond():
            if time.monotonic() > end: self.fail(f"timed out; logs: {self.emit.logs()}")
            time.sleep(0.002)


class WhileAnUploadRuns(_Case):
    def test_a_new_version_waits_for_the_upload_then_installs_and_resumes(self):
        self.upload(); t = self.check()
        self.wait_for(lambda: any("9.9" in line for line in self.emit.logs()))
        self.assertEqual(self.order, [], "nothing may be installed or restarted over a running upload")
        self.release.set(); t.join(5)
        self.assertEqual(self.order, ["uploaded", "install", ("restart", True)])

    def test_no_new_version_means_no_waiting(self):
        for remote in ((client.CLIENT_VERSION, *NEW[1:]), ("1.0", *NEW[1:]), (None, None, None)):
            with self.subTest(remote=remote[0]):
                self.remote = remote; self.upload(); t = self.check(); t.join(5)
                self.assertFalse(t.is_alive()); self.assertTrue(client.upload._upload_active())
                self.assertEqual((self.order, self.emit.items), ([], []))

    def test_a_release_that_does_not_verify_is_not_waited_for(self):
        self.files = None
        self.upload(); t = self.check(); t.join(5)
        self.assertFalse(t.is_alive()); self.assertTrue(client.upload._upload_active())
        self.assertEqual((self.order, self.emit.items), ([], []))

    def test_stop_ends_the_wait_and_installs_nothing(self):
        self.upload(); t = self.check()
        self.wait_for(lambda: self.emit.logs())
        self.training.set(); t.join(5)
        self.assertFalse(t.is_alive()); self.assertTrue(client.upload._upload_active(), "the upload itself goes on")
        self.assertEqual(self.order, [])

    def test_stop_pressed_as_the_upload_ends_does_not_restart_into_training(self):
        self.upload()
        def stop():                                            # Stop arrives while the last poll sleeps
            return not client.upload._upload_active()
        t = self.check(stop); self.wait_for(lambda: self.emit.logs())
        self.release.set(); t.join(5)
        self.assertEqual(self.order, ["uploaded"])

    def test_off_and_unanswered_never_ask_the_server(self):
        for self.mode in ("off", "pending"):
            with self.subTest(mode=self.mode), mock.patch.object(client, "_fetch_remote_version") as fetch:
                self.upload(); self.check().join(5)
                fetch.assert_not_called()

    def test_ask_shows_the_notice_at_once_and_installs_nothing(self):
        self.mode = "ask"
        self.upload(); t = self.check(); t.join(5)
        self.assertFalse(t.is_alive()); self.assertTrue(client.upload._upload_active())
        self.assertEqual([(e, d["version"]) for e, d in self.emit.items], [("update_available", "9.9")])
        self.assertEqual(self.order, [])

    def test_update_now_installs_after_the_upload(self):
        self.mode = "ask"; client.update_policy._UPDATE_APPROVED.set()
        self.upload(); t = self.check(); self.wait_for(lambda: self.emit.logs())
        self.release.set(); t.join(5)
        self.assertEqual(self.order, ["uploaded", "install", ("restart", True)])

    def test_apply_failure_is_recorded_and_reported_inside_the_update_lock(self):
        self.upload()
        lock = _SpyLock(); seen = []
        def set_error(kind, reason):
            seen.append(("set_error", lock.depth, kind, reason))
        def report(*_a, **_k):
            seen.append(("report", lock.depth))
        with mock.patch.object(client, "_UPDATE_LOCK", lock), \
             mock.patch.object(client, "_apply_update", return_value=False), \
             mock.patch.object(client, "_set_update_error", side_effect=set_error), \
             mock.patch.object(client, "_report_update_problem", side_effect=report):
            t = self.check()
            self.wait_for(lambda: any("9.9" in line for line in self.emit.logs()))
            self.release.set(); t.join(5)
        self.assertFalse(t.is_alive())
        self.assertEqual(seen, [("set_error", 1, "refused", "could not write update files"), ("report", 1)])
        self.assertEqual(self.order, ["uploaded"])
        self.assertEqual(lock.depth, 0)

    def test_the_release_is_downloaded_once_while_waiting_for_the_upload(self):
        self.upload()
        with mock.patch.object(client, "_download_new_client", return_value=("client", "html")) as downloads:
            t = self.check(); self.wait_for(lambda: self.emit.logs())
            self.release.set(); t.join(5)
        self.assertEqual(downloads.call_count, 1)
        self.assertEqual(self.order, ["uploaded", "install", ("restart", True)])

    def test_update_now_approval_installs_even_when_policy_is_off(self):
        self.mode = "off"; client.update_policy._UPDATE_APPROVED.set()
        self.check().join(5)
        self.assertEqual(self.order, ["install", ("restart", True)])

    def test_outside_training_it_is_left_for_later_as_before(self):
        self.upload()
        client.update_policy._check_updates_between_rounds(self.emit)
        self.assertTrue(client.upload._upload_active()); self.assertEqual(self.order, [])


class WithoutAnUpload(_Case):
    def test_installs_at_once(self):
        self.check().join(5)
        self.assertEqual(self.order, ["install", ("restart", True)])


class TheTrainingLoops(_Case):
    """Both loops, window and headless, with the real check and an upload that outlives the task."""

    def setUp(self):
        super().setUp()
        for p in (mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT, _gpu_preflight=mock.MagicMock(return_value=True)),
                  mock.patch.multiple(client.vram_budget, apply_vram_override=mock.DEFAULT),
                  mock.patch.multiple(client.tokenizer, start_tokenizer_loader=mock.DEFAULT)):
            p.start(); self.addCleanup(p.stop)
        api = self.api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = self.emit; api.stop_event = threading.Event(); api.auth_token = "tok"; api.server_url = "http://x"
        api.selected_backend = "cpu"; api.vram_gb = 0.0; api.stop_after_current_event = threading.Event()

    def _window(self, round_fn):
        with mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=round_fn), \
             mock.patch.object(client, "_restart_self", side_effect=self._restarted(self.api.stop_event)):
            self.api.thread = threading.Thread(target=self.api._rs, daemon=True); self.api.thread.start()
            yield
            self.api.thread.join(5); self.assertFalse(self.api.thread.is_alive())

    def _restarted(self, stop):
        def restart(resume_training=False):
            self.order.append(("restart", resume_training)); stop.set()     # the real one never returns
        return restart

    def _run_window(self, round_fn, during):
        for _ in self._window(round_fn): during()

    def test_the_window_updates_after_the_task_it_just_finished(self):
        def one_round(*_a, **_k): self.order.append("task"); self.upload()
        def during():
            self.wait_for(lambda: any("9.9" in line for line in self.emit.logs())); self.release.set()
        self._run_window(one_round, during)
        self.assertEqual(self.order, ["task", "uploaded", "install", ("restart", True)])

    def test_stop_after_this_task_ends_the_wait(self):
        def one_round(*_a, **_k): self.order.append("task"); self.upload()
        def during():
            self.wait_for(lambda: any("9.9" in line for line in self.emit.logs())); self.api.stop_after_current_event.set()
        self._run_window(one_round, during)
        self.assertEqual(self.order, ["task"])

    def test_a_version_the_coordinator_refuses_is_updated_even_with_an_upload_running(self):
        def refused(*_a, **_k): self.upload(); raise client.errors.CoordinatorRejected("client too old", status=426)
        def during():
            self.wait_for(lambda: any("9.9" in line for line in self.emit.logs())); self.release.set()
        self._run_window(refused, during)
        self.assertEqual(self.order, ["uploaded", "install", ("restart", True)])

    def test_the_window_does_not_wait_when_it_is_not_training(self):
        self.api.thread = None; self.upload()
        self.api._check_updates_between_rounds()
        self.assertTrue(client.upload._upload_active()); self.assertEqual(self.order, [])

    def test_headless_updates_after_the_task_and_stops_waiting_on_pause_or_stop_after(self):
        for how in ("update", "pause", "stop after"):
            with self.subTest(how=how):
                self.order.clear(); self.release.clear(); self.emit.items.clear()
                control = client.run_control.HeadlessRunControl(None); rounds = []
                def one_round(*_a, **_k):
                    if rounds: control.request_quit(announce=False); return
                    rounds.append(1); self.upload()
                args = argparse.Namespace(password=None, token="tok", anon=False, user=None, server="http://x", backend="cpu", vram_gb=0.0,
                                          no_tokenizer=True, dry_run=False, rounds=0, no_update=False)
                with mock.patch.multiple(client.rounds, run_single_round_wrapper=one_round), \
                     mock.patch.multiple(client.upload, _join_upload=mock.DEFAULT), \
                     mock.patch.object(client, "_restart_self", self._restarted(control.quit_event)), \
                     mock.patch.object(client.headless.signal, "signal"):
                    t = threading.Thread(target=client.headless._run_headless, args=(args, self.emit), kwargs={"control": control}, daemon=True); t.start()
                    self.wait_for(lambda: any("9.9" in line for line in self.emit.logs()))
                    if how == "update": self.release.set()
                    elif how == "pause": control.toggle(); time.sleep(0.05); control.request_quit(announce=False)
                    else: control.toggle_stop_after_current()
                    t.join(5); self.assertFalse(t.is_alive())
                self.assertEqual(self.order, ["uploaded", "install", ("restart", True)] if how == "update" else [])
                self.release.set(); client.upload._upload_thread.join(5)


class RestartOnWindows(unittest.TestCase):
    """Windows starts a new process and ends this one. sys.exit isn't enough in either place: in the training
    thread it ends only the thread, and on the main thread the old window could stay open next to the new one."""

    def setUp(self):
        self.calls = []
        fake_os = types.SimpleNamespace(**{**vars(os), "name": "nt", "environ": {}, "_exit": lambda code: self.calls.append(("end the process", code))})
        fake_subprocess = types.SimpleNamespace(Popen=lambda args, **_k: self.calls.append("new process"))
        p = mock.patch.multiple(client, os=fake_os, subprocess=fake_subprocess); p.start(); self.addCleanup(p.stop)   # client.py's own, not the package's

    def test_from_a_thread_the_whole_process_ends(self):
        def run():
            try: client._restart_self(resume_training=True)
            except SystemExit: self.calls.append("only the thread ends")
        t = threading.Thread(target=run); t.start(); t.join(5)
        self.assertEqual(self.calls[:2], ["new process", ("end the process", 0)])
        self.assertEqual(client.os.environ, {"CROWDGPT_RESUME_TRAINING": "1"})

    def test_the_update_screen_keeps_its_thread_exit(self):
        """The screen's worker restarts from a thread and ends only that thread: the main thread shows the last line."""
        def run():
            try: client._restart_self(resume_training=True)
            except SystemExit: self.calls.append("only the thread ends")
        with mock.patch.object(client, "_SCREEN_WORKER_RESTARTS", True):
            t = threading.Thread(target=run); t.start(); t.join(5)
        self.assertEqual(self.calls, ["new process", "only the thread ends"])

    def test_from_the_main_thread_the_whole_process_ends(self):
        client._restart_self()
        self.assertEqual(self.calls, ["new process", ("end the process", 0)])
        self.assertEqual(client.os.environ, {})


if __name__ == "__main__":
    unittest.main()
