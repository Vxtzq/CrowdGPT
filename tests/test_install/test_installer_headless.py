"""Headless installer exit codes for success, failure, cancellation, and GUI fallback."""

from __future__ import annotations

import io
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import installer


class _FakeEvents:
    def __init__(self):
        self.closing = _EventList()


class _EventList(list):
    def __iadd__(self, fn):
        self.append(fn)
        return self

    def fire(self):
        for fn in list(self):
            fn()


class HeadlessExitCodeTest(unittest.TestCase):
    def _make_api(self, headless=True):
        return installer.InstallerAPI(
            repo_dir=REPO,
            backend_override="cpu",
            launch=False,
            integrate=False,
            headless=headless,
            standalone=False,
            mode="full",
            lang="en",
        )

    def _gui_patches(self, webview, fake_api, **extra):
        patches = {
            "webview": webview,
            "_window_toolkit": lambda: "qt",
            "_webview_backend_ok": lambda: True,
            "InstallerAPI": mock.Mock(return_value=fake_api),
            "_prepare_qt_icon_early": mock.DEFAULT,
            "_set_windows_console_visible": lambda _v: False,
            "embedded_ico_bytes": lambda _p: None,
            "_apply_windows_window_icon": mock.DEFAULT,
        }
        patches.update(extra)
        return mock.patch.multiple(installer, **patches)

    def test_run_headless_returns_zero_on_success(self):
        api = self._make_api()
        api._do_install = lambda: api.finish(True, "Done", "Installed")
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = installer.run_headless(api)
        self.assertEqual(rc, 0)
        self.assertTrue(api.ok)
        self.assertTrue(api.finished)
        self.assertFalse(api._log_flusher_started)
        self.assertIn("[DONE] Done", buf.getvalue())
        self.assertIn("Installed", buf.getvalue())

    def test_run_headless_returns_nonzero_on_install_failure(self):
        api = self._make_api()

        def fail():
            raise RuntimeError("torch wheel missing")

        api._do_install = fail
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = installer.run_headless(api)
        self.assertEqual(rc, 1)
        self.assertFalse(api.ok)
        self.assertTrue(api.finished)
        out = buf.getvalue()
        self.assertIn("[FAILED]", out)
        self.assertIn("torch wheel missing", out)

    def test_run_headless_returns_nonzero_on_unexpected_exception(self):
        api = self._make_api()

        def fail():
            raise ValueError("unexpected failure")

        api._do_install = fail
        with mock.patch("sys.stdout", io.StringIO()):
            rc = installer.run_headless(api)
        self.assertEqual(rc, 1)
        self.assertFalse(api.ok)
        self.assertTrue(api.finished)

    def test_run_headless_returns_nonzero_when_cancelled(self):
        api = self._make_api()

        def cancel_immediately():
            api.ok = True
            api.cancelled = True

        api.start_install = cancel_immediately
        with mock.patch("sys.stdout", io.StringIO()):
            rc = installer.run_headless(api)
        self.assertEqual(rc, 1)

    def test_run_headless_keyboard_interrupt_cancels_joins_worker_and_returns_130(self):
        api = self._make_api()
        rolled_back = threading.Event()
        started = threading.Event()

        def slow_install():
            started.set()
            while not api.cancelled:
                threading.Event().wait(0.01)
            raise RuntimeError("Cancelled by user")

        api._do_install = slow_install
        api._rollback_venv = lambda: rolled_back.set()

        def interrupt_once(_secs):
            started.wait(timeout=2.0)
            raise KeyboardInterrupt

        with (
            mock.patch.object(installer.time, "sleep", side_effect=interrupt_once),
            mock.patch("sys.stdout", io.StringIO()),
        ):
            rc = installer.run_headless(api)
        self.assertEqual(rc, 130)
        self.assertTrue(api.cancelled)
        self.assertTrue(rolled_back.is_set())
        self.assertFalse(api._worker.is_alive())

    def test_finish_sets_ok_and_flushes_stdout_before_marking_finished(self):
        api = self._make_api()
        observed = {}

        class _SpyStdout(io.StringIO):
            def write(self, s):
                observed["ok_during_print"] = api.ok
                observed["finished_during_print"] = api.finished
                return super().write(s)

        with mock.patch("sys.stdout", _SpyStdout()):
            api.finish(True, "Done", "Ready")

        self.assertTrue(observed["ok_during_print"])
        self.assertFalse(observed["finished_during_print"])
        self.assertTrue(api.finished)

    def test_object_new_api_compatibility(self):
        api = object.__new__(installer.InstallerAPI)
        api.headless = True
        api._window = None
        api.cancelled = False
        api.finished = False
        api.start_install = lambda: api.finish(True, "Done")
        with mock.patch("sys.stdout", io.StringIO()):
            self.assertEqual(installer.run_headless(api), 0)

    def test_start_install_and_start_uninstall_reset_ok_state(self):
        api = self._make_api()
        with mock.patch("sys.stdout", io.StringIO()):
            api.finish(True, "Done")
        self.assertTrue(api.ok)
        with mock.patch.object(installer.threading, "Thread"):
            api.start_install()
        self.assertFalse(api.ok)
        self.assertFalse(api.finished)

        with mock.patch("sys.stdout", io.StringIO()):
            api.finish(True, "Done")
        self.assertTrue(api.ok)
        with mock.patch.object(installer.threading, "Thread"):
            api.start_uninstall()
        self.assertFalse(api.ok)
        self.assertFalse(api.finished)

    def test_close_window_does_not_cancel_after_finished(self):
        api = self._make_api(headless=False)
        api._window = mock.MagicMock()
        api.finish(True, "Done")
        with mock.patch.object(installer.threading, "Timer"):
            api.close_window()
        self.assertFalse(api.cancelled)
        self.assertTrue(api.ok)

    def test_main_headless_propagates_exit_code(self):
        for expected in (0, 1, 130):
            with (
                self.subTest(expected=expected),
                mock.patch.object(installer, "run_headless", return_value=expected) as run_h,
                mock.patch.object(sys, "argv", ["installer.py", "--headless", "--repo-dir", str(REPO)]),
            ):
                self.assertEqual(installer.main(), expected)
            run_h.assert_called_once()

    def test_main_auto_headless_without_display_propagates_exit_code(self):
        with (
            mock.patch.object(installer.platform, "system", return_value="Linux"),
            mock.patch.object(installer, "run_headless", return_value=1) as run_h,
            mock.patch.object(sys, "argv", ["installer.py", "--repo-dir", str(REPO)]),
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("builtins.print"),
        ):
            self.assertEqual(installer.main(), 1)
        run_h.assert_called_once()

    def test_main_gui_fallback_propagates_headless_exit_code(self):
        for fallback_rc in (0, 1):
            with self.subTest(fallback_rc=fallback_rc):
                webview = mock.MagicMock()
                webview.create_window.return_value = mock.Mock(events=_FakeEvents())
                webview.start.side_effect = RuntimeError("webview failed")
                fake_api = self._make_api(headless=False)
                run_h = mock.Mock(return_value=fallback_rc)
                with (
                    self._gui_patches(webview, fake_api, run_headless=run_h),
                    mock.patch.object(installer.platform, "system", return_value="Linux"),
                    mock.patch.object(
                        sys, "argv", ["installer.py", "--repo-dir", str(REPO), "--logo", str(REPO / "client.py")]
                    ),
                    mock.patch.dict(os.environ, {"DISPLAY": ":0"}),
                    mock.patch("builtins.print"),
                ):
                    self.assertEqual(installer.main(), fallback_rc)
                run_h.assert_called_once_with(fake_api)
                self.assertTrue(fake_api.headless)
                self.assertIsNone(fake_api._window)

    def test_main_gui_teardown_crash_after_successful_finish_and_close_returns_zero(self):
        window = mock.Mock(events=_FakeEvents())
        webview = mock.MagicMock()
        webview.create_window.return_value = window
        fake_api = self._make_api(headless=False)

        def finish_close_and_crash(**_kw):
            fake_api.finish(True, "Done")
            window.events.closing.fire()
            raise RuntimeError("teardown crash")

        webview.start.side_effect = finish_close_and_crash
        with (
            self._gui_patches(webview, fake_api, run_headless=mock.Mock(side_effect=AssertionError("must not re-run"))),
            mock.patch.object(installer.platform, "system", return_value="Linux"),
            mock.patch.object(
                sys, "argv", ["installer.py", "--repo-dir", str(REPO), "--logo", str(REPO / "client.py")]
            ),
            mock.patch.dict(os.environ, {"DISPLAY": ":0"}),
            mock.patch("builtins.print"),
        ):
            self.assertEqual(installer.main(), 0)
        self.assertFalse(fake_api.cancelled)

    def test_main_gui_teardown_crash_after_failed_finish_returns_one(self):
        window = mock.Mock(events=_FakeEvents())
        webview = mock.MagicMock()
        webview.create_window.return_value = window
        fake_api = self._make_api(headless=False)

        def fail_and_crash(**_kw):
            fake_api.finish(False, "Failed", "boom")
            window.events.closing.fire()
            raise RuntimeError("teardown crash")

        webview.start.side_effect = fail_and_crash
        with (
            self._gui_patches(webview, fake_api, run_headless=mock.Mock(side_effect=AssertionError("must not re-run"))),
            mock.patch.object(installer.platform, "system", return_value="Linux"),
            mock.patch.object(
                sys, "argv", ["installer.py", "--repo-dir", str(REPO), "--logo", str(REPO / "client.py")]
            ),
            mock.patch.dict(os.environ, {"DISPLAY": ":0"}),
            mock.patch("builtins.print"),
        ):
            self.assertEqual(installer.main(), 1)

    def test_main_gui_crash_after_user_close_does_not_start_headless_install(self):
        window = mock.Mock(events=_FakeEvents())
        webview = mock.MagicMock()
        webview.create_window.return_value = window
        fake_api = self._make_api(headless=False)

        def close_and_crash(**_kw):
            window.events.closing.fire()
            raise RuntimeError("teardown crash")

        webview.start.side_effect = close_and_crash
        with (
            self._gui_patches(webview, fake_api, run_headless=mock.Mock(side_effect=AssertionError("must not run"))),
            mock.patch.object(installer.platform, "system", return_value="Linux"),
            mock.patch.object(
                sys, "argv", ["installer.py", "--repo-dir", str(REPO), "--logo", str(REPO / "client.py")]
            ),
            mock.patch.dict(os.environ, {"DISPLAY": ":0"}),
            mock.patch("builtins.print"),
        ):
            self.assertEqual(installer.main(), 1)
        self.assertTrue(fake_api.cancelled)

    def test_main_gui_crash_mid_install_waits_for_existing_worker_without_restarting(self):
        window = mock.Mock(events=_FakeEvents())
        webview = mock.MagicMock()
        webview.create_window.return_value = window
        fake_api = self._make_api(headless=False)
        release = threading.Event()

        def running_install():
            release.wait(timeout=5.0)
            fake_api.finish(True, "Done")

        def start_worker_and_crash(**_kw):
            fake_api._worker = threading.Thread(target=running_install, daemon=True)
            fake_api._worker.start()
            raise RuntimeError("gui died mid-install")

        real_wait = installer._wait_headless

        def wait_and_release(api):
            release.set()
            return real_wait(api)

        wait_spy = mock.Mock(side_effect=wait_and_release)
        webview.start.side_effect = start_worker_and_crash
        with (
            self._gui_patches(
                webview,
                fake_api,
                run_headless=mock.Mock(side_effect=AssertionError("must not spawn duplicate install")),
                _wait_headless=wait_spy,
            ),
            mock.patch.object(installer.platform, "system", return_value="Linux"),
            mock.patch.object(
                sys, "argv", ["installer.py", "--repo-dir", str(REPO), "--logo", str(REPO / "client.py")]
            ),
            mock.patch.dict(os.environ, {"DISPLAY": ":0"}),
            mock.patch("builtins.print"),
        ):
            self.assertEqual(installer.main(), 0)
        wait_spy.assert_called_once_with(fake_api)

    def test_install_sh_guards_installer_exit_code_under_errexit(self):
        src = (REPO / "install.sh").read_text(encoding="utf-8")
        self.assertIn('"$INSTALLER_VENV/bin/python" "$INSTALLER_PY" "${ARGS[@]}" || rc=$?', src)


if __name__ == "__main__":
    unittest.main()
