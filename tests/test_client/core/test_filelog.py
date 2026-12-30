"""Crash diagnostics in filelog (faulthandler + exception hooks) and GUI exit logging."""
import logging
import os
import stat
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import client


class CrashDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self._orig_root_handlers = list(logging.getLogger().handlers)
        self._orig_event_handlers = list(client.filelog._FILE_EVENTS.handlers)
        self._orig_sys_hook = sys.excepthook
        self._orig_thread_hook = threading.excepthook

    def tearDown(self):
        client.filelog._disable_crash_diagnostics()
        root = logging.getLogger()
        for h in list(root.handlers):
            if h not in self._orig_root_handlers:
                root.removeHandler(h)
                try:
                    h.close()
                except Exception:
                    pass
        ev = client.filelog._FILE_EVENTS
        for h in list(ev.handlers):
            if h not in self._orig_event_handlers:
                ev.removeHandler(h)
                try:
                    h.close()
                except Exception:
                    pass
        sys.excepthook = self._orig_sys_hook
        threading.excepthook = self._orig_thread_hook

    def test_configure_file_logging_enables_crash_log_and_hooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            try:
                with mock.patch.object(client.storage, "_client_log_dir", return_value=log_dir), \
                     mock.patch.object(client.filelog.faulthandler, "enable") as fh_enable, \
                     mock.patch.object(client.filelog.faulthandler, "disable"):
                    client.filelog._configure_file_logging()

                    crash_path = log_dir / "crash.log"
                    self.assertTrue(crash_path.is_file())
                    if os.name != "nt":
                        self.assertEqual(stat.S_IMODE(crash_path.stat().st_mode), 0o600)
                    fh_enable.assert_called_once()
                    self.assertIs(fh_enable.call_args.kwargs["file"], client.filelog._CRASH_LOG_STREAM)
                    self.assertTrue(fh_enable.call_args.kwargs["all_threads"])
                    self.assertIs(sys.excepthook, client.filelog._log_unhandled_exception)
                    self.assertIs(threading.excepthook, client.filelog._log_unhandled_thread_exception)

                    # Calling again closes the old stream without nesting hooks, even if wrapped externally.
                    first_stream = client.filelog._CRASH_LOG_STREAM
                    external_wrapper = lambda *a: client.filelog._log_unhandled_exception(*a)
                    sys.excepthook = external_wrapper
                    client.filelog._configure_file_logging()
                    self.assertTrue(first_stream.closed)
                    self.assertIsNot(client.filelog._PREV_SYS_EXCEPTHOOK, external_wrapper)
                    self.assertIsNot(client.filelog._PREV_SYS_EXCEPTHOOK, client.filelog._log_unhandled_exception)
                    self.assertIsNot(client.filelog._PREV_THREAD_EXCEPTHOOK, client.filelog._log_unhandled_thread_exception)
            finally:
                client.filelog._disable_crash_diagnostics()
            self.assertIsNone(client.filelog._CRASH_LOG_STREAM)

    def test_unknown_log_level_falls_back_to_info_and_keeps_crash_log(self):
        for raw, level in (("WARN", logging.WARNING), ("warning ", logging.WARNING), ("verbose", logging.INFO), ("", logging.INFO)):
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as tmp:
                log_dir = Path(tmp) / "logs"
                before = list(logging.getLogger().handlers)
                try:
                    with mock.patch.object(client.storage, "_client_log_dir", return_value=log_dir), \
                         mock.patch.dict(os.environ, {"CROWDGPT_LOG_LEVEL": raw}, clear=False), \
                         mock.patch.object(client.filelog.faulthandler, "enable") as fh_enable, \
                         mock.patch.object(client.filelog.faulthandler, "disable"), \
                         mock.patch.object(client.filelog, "_install_exception_hooks") as hooks, \
                         mock.patch.object(client.filelog.log, "warning") as warn:
                        client.filelog._configure_file_logging()
                    added = [h for h in logging.getLogger().handlers if h not in before]
                    self.assertEqual([h.level for h in added], [level])
                    fh_enable.assert_called_once()
                    hooks.assert_called_once()
                    self.assertEqual(warn.called, raw == "verbose")
                finally:
                    client.filelog._disable_crash_diagnostics()
                    for h in list(logging.getLogger().handlers):
                        if h not in before:
                            logging.getLogger().removeHandler(h)
                            client.filelog._FILE_EVENTS.removeHandler(h)
                            h.close()

    def test_disabled_log_file_skips_crash_log_and_hooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            with mock.patch.object(client.storage, "_client_log_dir", return_value=log_dir), \
                 mock.patch.dict(os.environ, {"CROWDGPT_LOG_FILE": "0"}, clear=False), \
                 mock.patch.object(client.filelog.faulthandler, "enable") as fh_enable:
                client.filelog._configure_file_logging()
            fh_enable.assert_not_called()
            self.assertFalse((log_dir / "crash.log").exists())
            self.assertIs(sys.excepthook, self._orig_sys_hook)
            self.assertIs(threading.excepthook, self._orig_thread_hook)

    def test_unhandled_exceptions_log_redacted_and_chain_previous_hooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            prev_sys = mock.Mock()
            prev_thread = mock.Mock()
            sys.excepthook = prev_sys
            threading.excepthook = prev_thread

            try:
                with mock.patch.object(client.storage, "_client_log_dir", return_value=log_dir), \
                     mock.patch.object(client.filelog.faulthandler, "enable"), \
                     mock.patch.object(client.filelog.faulthandler, "disable"):
                    client.filelog._configure_file_logging()

                    try:
                        raise RuntimeError("failed at https://u:pw@example.invalid/x?token=topsecret Bearer mytoken123")
                    except RuntimeError:
                        exc_info = sys.exc_info()
                    sys.excepthook(*exc_info)
                    prev_sys.assert_called_once_with(*exc_info)

                    # KeyboardInterrupt and SystemExit are forwarded without logging [crash].
                    ki = KeyboardInterrupt()
                    sys.excepthook(KeyboardInterrupt, ki, None)
                    se = SystemExit(0)
                    sys.excepthook(SystemExit, se, None)

                    # Thread exception logs thread name and redacts secrets.
                    t_args = types.SimpleNamespace(
                        exc_type=exc_info[0],
                        exc_value=exc_info[1],
                        exc_traceback=exc_info[2],
                        thread=types.SimpleNamespace(name="trainer-worker"),
                    )
                    threading.excepthook(t_args)
                    prev_thread.assert_called_once_with(t_args)

                    # SystemExit in thread is not logged as crash.
                    t_exit = types.SimpleNamespace(
                        exc_type=SystemExit, exc_value=se, exc_traceback=None,
                        thread=types.SimpleNamespace(name="exiting-worker"),
                    )
                    threading.excepthook(t_exit)
            finally:
                client.filelog._disable_crash_diagnostics()

            text = (log_dir / "client.log").read_text(encoding="utf-8")
            self.assertIn("[crash] Unhandled exception", text)
            self.assertIn("[crash] Unhandled exception in thread trainer-worker", text)
            self.assertNotIn("u:pw", text)
            self.assertNotIn("topsecret", text)
            self.assertNotIn("mytoken123", text)
            self.assertIn("<redacted>", text)
            self.assertNotIn("KeyboardInterrupt", text)
            self.assertNotIn("exiting-worker", text)

    def test_oversized_crash_log_rotates_on_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            log_dir.mkdir(parents=True)
            crash_path = log_dir / "crash.log"
            crash_path.write_text("old crash data" * 20, encoding="utf-8")

            try:
                with mock.patch.object(client.storage, "_client_log_dir", return_value=log_dir), \
                     mock.patch.dict(os.environ, {"CROWDGPT_CRASH_LOG_MAX_BYTES": "64"}, clear=False), \
                     mock.patch.object(client.filelog.faulthandler, "enable"), \
                     mock.patch.object(client.filelog.faulthandler, "disable"):
                    client.filelog._configure_file_logging()
            finally:
                client.filelog._disable_crash_diagnostics()

            self.assertTrue((log_dir / "crash.log.1").is_file())
            self.assertIn("old crash data", (log_dir / "crash.log.1").read_text(encoding="utf-8"))
            self.assertEqual(crash_path.read_text(encoding="utf-8"), "")

    def test_crash_log_open_error_warns_without_aborting(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            real_open = client.filelog._open_private

            def fail_crash_open(path, mode, **kwargs):
                if Path(path).name == "crash.log":
                    raise OSError("disk read-only")
                return real_open(path, mode, **kwargs)

            with mock.patch.object(client.storage, "_client_log_dir", return_value=log_dir), \
                 mock.patch.object(client.filelog, "_open_private", side_effect=fail_crash_open), \
                 mock.patch.object(client.filelog.faulthandler, "enable") as fh_enable, \
                 self.assertLogs("client", level="WARNING") as logs:
                client.filelog._configure_file_logging()

            fh_enable.assert_not_called()
            self.assertIsNone(client.filelog._CRASH_LOG_STREAM)
            self.assertTrue(any("Could not open crash log" in m for m in logs.output))

    def test_faulthandler_failure_closes_stream_and_does_not_abort(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            opened = []
            real_open = client.filelog._open_private

            def track_open(path, mode, **kwargs):
                f = real_open(path, mode, **kwargs)
                if Path(path).name == "crash.log":
                    opened.append(f)
                return f

            with mock.patch.object(client.storage, "_client_log_dir", return_value=log_dir), \
                 mock.patch.object(client.filelog, "_open_private", side_effect=track_open), \
                 mock.patch.object(client.filelog.faulthandler, "enable", side_effect=RuntimeError("no fd")):
                client.filelog._configure_file_logging()

            self.assertEqual(len(opened), 1)
            self.assertTrue(opened[0].closed)
            self.assertIsNone(client.filelog._CRASH_LOG_STREAM)


class _FakeEvent(list):
    def __iadd__(self, fn):
        self.append(fn)
        return self


class GuiExitLoggingTests(unittest.TestCase):
    def _run_gui_with_start(self, start_side_effect=None):
        fake_window = types.SimpleNamespace(
            events=types.SimpleNamespace(loaded=_FakeEvent(), closing=_FakeEvent()),
        )
        fake_webview = types.SimpleNamespace(
            create_window=lambda *a, **k: fake_window,
            start=mock.Mock(side_effect=start_side_effect),
        )
        args = types.SimpleNamespace(server="http://127.0.0.1:8000", no_update=True, no_tokenizer=True)
        fake_sys = types.SimpleNamespace(**{**vars(sys), "platform": "darwin"})
        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        with mock.patch.object(client.gui, "sys", fake_sys), \
             mock.patch.object(client.gui.webviewlib, "_WEBVIEW_OK", True), \
             mock.patch.object(client.gui.webviewlib, "webview", fake_webview), \
             mock.patch.object(client.gui.device_state, "_GUI_MODE", False), \
             mock.patch.object(client.gui.icons, "ICON_PATH", None), \
             mock.patch.object(client.gui.icons, "WINDOWS_ICO_PATH", None), \
             mock.patch.object(client.gui.icons, "_find_best_icon", return_value=(None, None)), \
             mock.patch.object(client.gui.event_sink, "PywebviewSink"), \
             mock.patch.object(client.gui.hw_warmup, "_load_hw_cache"), \
             mock.patch.object(client.gui.stall_watchdog, "_start_stall_watchdog"), \
             mock.patch.object(client.gui.webpage, "_load_client_html_template", return_value="<html></html>"), \
             mock.patch.object(client.gui.webpage, "render_client_html", return_value="<html></html>"), \
             mock.patch.object(client.gui.webpage, "render_gui_html", return_value="<html></html>"), \
             mock.patch.object(client.gui.dash_glue, "_dash_start"), \
             mock.patch.object(client.gui.dash_glue, "_dash_stop"), \
             mock.patch.object(client.gui.ui_watchdog, "_start_ui_health_watchdog"):
            return client.gui.run_gui(args)

    def test_logs_clean_window_close(self):
        with self.assertLogs("client", level="INFO") as logs:
            rc = self._run_gui_with_start()
        self.assertEqual(rc, 0)
        self.assertTrue(any("[ui] Desktop window closed normally" in m for m in logs.output))

    def test_logs_error_when_webview_start_raises(self):
        with self.assertLogs("client", level="WARNING") as logs:
            with self.assertRaisesRegex(RuntimeError, "webview crash"):
                self._run_gui_with_start(start_side_effect=RuntimeError("webview crash"))
        self.assertTrue(any("[ui] Desktop window exited with an error" in m for m in logs.output))

    def test_close_after_upload_logs_drain(self):
        done = threading.Event()
        api = types.SimpleNamespace(stop=mock.Mock(), emit=mock.Mock())
        window = types.SimpleNamespace(destroy=mock.Mock(side_effect=lambda: done.set()))
        handler = client.gui._close_after_upload(api, window)
        with mock.patch.object(client.gui.upload, "_upload_active", return_value=True), \
             mock.patch.object(client.gui.upload, "_join_upload"), \
             self.assertLogs("client", level="INFO") as logs:
            self.assertFalse(handler())
            self.assertTrue(done.wait(2.0))
        self.assertTrue(any("draining upload" in m for m in logs.output))


if __name__ == "__main__":
    unittest.main()
