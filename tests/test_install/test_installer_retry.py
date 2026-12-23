"""GUI retry behaviour: uninstall retries start_uninstall and log flusher restarts."""

from __future__ import annotations

import json
import re
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import installer


class _FakeWindow:
    def __init__(self):
        self.calls: list[str] = []
        self.batches: list[list[list[str]]] = []
        self._lock = threading.Lock()
        self.flushed = threading.Event()

    def evaluate_js(self, code: str):
        with self._lock:
            self.calls.append(code)
            if code.startswith("window.onLogBatch(") and code.endswith(");"):
                payload = code[len("window.onLogBatch(") : -2]
                self.batches.append(json.loads(payload))
                self.flushed.set()


class InstallerRetryTest(unittest.TestCase):
    def _make_api(self, headless: bool = False):
        api = installer.InstallerAPI(
            repo_dir=REPO,
            backend_override="cpu",
            launch=False,
            integrate=False,
            headless=headless,
            standalone=False,
            mode="full",
            lang="en",
        )
        if not headless:
            api._window = _FakeWindow()
        return api

    def test_retry_button_dispatches_uninstall_and_install_modes(self):
        html = installer._render_installer_html("", "", "en")
        match = re.search(r"retry\.onclick\s*=\s*\(\)\s*=>\s*\{(.*?)\n\s*\};", html, re.DOTALL)
        self.assertIsNotNone(match, "retry.onclick handler not found in rendered HTML")
        body = match.group(1)
        self.assertIn("state.mode === 'uninstall'", body)
        self.assertIn("window.pywebview.api.start_uninstall(LANG);", body)
        self.assertIn("window.pywebview.api.start_install(state.mode || 'full', LANG);", body)

    def test_log_flusher_restarts_after_finish_on_retry(self):
        api = self._make_api(headless=False)
        flusher_threads: list[threading.Thread] = []
        real_thread = threading.Thread

        def track_thread(*args, **kwargs):
            t = real_thread(*args, **kwargs)
            if kwargs.get("target") == api._log_flusher_loop:
                flusher_threads.append(t)
            return t

        run_done = threading.Event()
        api._run_install = lambda: run_done.set()
        api._run_uninstall = lambda: run_done.set()

        with (
            mock.patch.object(installer.time, "sleep", lambda _s: None),
            mock.patch.object(installer.threading, "Thread", side_effect=track_thread),
        ):
            # First run fails/finishes; flusher thread exits and resets flag.
            api.start_install("full", "en")
            self.assertTrue(run_done.wait(timeout=2.0))
            api.log("first attempt line")
            self.assertTrue(api._window.flushed.wait(timeout=2.0))
            api.finish(False, "Failed", "boom")
            self.assertEqual(len(flusher_threads), 1)
            flusher_threads[0].join(timeout=2.0)
            self.assertFalse(flusher_threads[0].is_alive())
            self.assertFalse(api._log_flusher_started)

            # Retry after failure: flusher restarts and streams new logs.
            api._window.flushed.clear()
            run_done.clear()
            api.start_install("full", "en")
            self.assertTrue(run_done.wait(timeout=2.0))
            self.assertEqual(len(flusher_threads), 2)
            api.log("second attempt line")
            self.assertTrue(api._window.flushed.wait(timeout=2.0))
            api.finish(False, "Failed again", "still boom")
            flusher_threads[1].join(timeout=2.0)
            self.assertFalse(flusher_threads[1].is_alive())

            # Retry in uninstall mode also restarts the flusher.
            api._window.flushed.clear()
            run_done.clear()
            api.start_uninstall("en")
            self.assertTrue(run_done.wait(timeout=2.0))
            self.assertEqual(len(flusher_threads), 3)
            api.log("uninstall retry line")
            self.assertTrue(api._window.flushed.wait(timeout=2.0))
            api.finish(True, "Uninstalled")
            flusher_threads[2].join(timeout=2.0)
            self.assertFalse(flusher_threads[2].is_alive())

        lines = [line for batch in api._window.batches for line, _kind in batch]
        self.assertIn("first attempt line", lines)
        self.assertIn("second attempt line", lines)
        self.assertIn("uninstall retry line", lines)

    def test_fast_retry_while_flusher_is_sleeping_keeps_single_flusher_alive(self):
        api = self._make_api(headless=False)
        in_sleep = threading.Event()
        release_sleep = threading.Event()
        flusher_threads: list[threading.Thread] = []
        real_thread = threading.Thread

        def track_thread(*args, **kwargs):
            t = real_thread(*args, **kwargs)
            if kwargs.get("target") == api._log_flusher_loop:
                flusher_threads.append(t)
            return t

        def controlled_sleep(_secs):
            if not in_sleep.is_set():
                in_sleep.set()
                release_sleep.wait(timeout=2.0)

        api._run_install = lambda: None

        with (
            mock.patch.object(installer.time, "sleep", side_effect=controlled_sleep),
            mock.patch.object(installer.threading, "Thread", side_effect=track_thread),
        ):
            api.start_install("full", "en")
            self.assertTrue(in_sleep.wait(timeout=2.0))
            # Previous run ends, then retry starts before the sleeping flusher wakes up.
            api.finish(False, "Failed")
            api.start_install("full", "en")
            self.assertEqual(len(flusher_threads), 1)
            api._window.flushed.clear()
            api.log("after fast retry")
            release_sleep.set()
            self.assertTrue(api._window.flushed.wait(timeout=2.0))
            # Prove the flusher re-entered the loop (iteration 2+) rather than exiting after iteration 1.
            self.assertTrue(flusher_threads[0].is_alive())
            api._window.flushed.clear()
            api.log("second line after fast retry")
            self.assertTrue(api._window.flushed.wait(timeout=2.0))
            self.assertTrue(flusher_threads[0].is_alive())
            api.finish(True, "Done")
            flusher_threads[0].join(timeout=2.0)
            self.assertFalse(flusher_threads[0].is_alive())
            self.assertFalse(api._log_flusher_started)

        lines = [line for batch in api._window.batches for line, _kind in batch]
        self.assertIn("after fast retry", lines)
        self.assertIn("second line after fast retry", lines)

    def test_finish_gui_marks_finished_before_onfinish_js_for_reentrant_retry(self):
        api = self._make_api(headless=False)
        retry_started = threading.Event()
        seen_finished_in_js = []

        class _ReentrantWindow(_FakeWindow):
            def evaluate_js(self, code: str):
                super().evaluate_js(code)
                if code.startswith("window.onFinish(false,") and not retry_started.is_set():
                    seen_finished_in_js.append(api.finished)
                    retry_started.set()
                    api.start_install("full", "en")

        api._window = _ReentrantWindow()
        api._run_install = lambda: None

        with mock.patch.object(installer.threading, "Thread"):
            api.finish(False, "Failed", "boom")

        self.assertEqual(seen_finished_in_js, [True])
        self.assertFalse(api.finished)
        self.assertFalse(api.cancelled)

    def test_headless_never_starts_log_flusher_across_retries(self):
        api = self._make_api(headless=True)
        api._run_install = lambda: None
        api._run_uninstall = lambda: None
        api.start_install("full", "en")
        api._worker.join(timeout=2.0)
        self.assertFalse(api._log_flusher_started)
        api.start_uninstall("en")
        api._worker.join(timeout=2.0)
        self.assertFalse(api._log_flusher_started)


if __name__ == "__main__":
    unittest.main()
