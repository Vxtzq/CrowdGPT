"""In-process lifecycle, logging, auth, TUI, task-fetch, and watchdog golden-path tests.

Runs on every CI job (Linux and Windows, stubbed and CPU-torch) with zero network traffic,
exercising both happy and unhappy branches of the client runtime modules.
"""

from __future__ import annotations

import io
import json
import logging
import os
import shutil
import signal
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from support import fake_coordinator
from support.stub_client import _load_client

try:
    import requests as _requests
except ImportError:  # pragma: no cover - stub CI job has no requests
    _requests = None

try:
    from rich.console import Console as _RichConsole
except ImportError:  # pragma: no cover - stub CI job has no rich
    _RichConsole = None


def _fresh_client(test_case: unittest.TestCase):
    mod, tmp = _load_client()
    test_case.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    return mod


def make_args(client_mod, **overrides):
    with mock.patch.object(sys, "argv", ["client.py"]):
        args = client_mod.arguments.parse_args()
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


class FileLoggingTests(unittest.TestCase):
    """CROWDGPT_LOG_FILE on, off, secret redaction, rotation, and broken configs."""

    def setUp(self):
        self.client = _fresh_client(self)
        self.filelog = self.client.filelog
        self.storage = self.client.storage
        self.root = logging.getLogger()
        self._saved_handlers = list(self.root.handlers)
        self._saved_level = self.root.level
        self._saved_fe = list(self.filelog._FILE_EVENTS.handlers)
        self.addCleanup(self._restore_logging)

    def _restore_logging(self):
        self.root.handlers[:] = self._saved_handlers
        self.root.setLevel(self._saved_level)
        self.filelog._FILE_EVENTS.handlers[:] = self._saved_fe

    def test_file_logging_disabled_creates_no_log_file(self):
        for off in ("0", "false", "no", "off", "FALSE"):
            with self.subTest(off):
                log_dir = self.storage._client_log_dir()
                if (log_dir / "client.log").exists():
                    (log_dir / "client.log").unlink()
                with mock.patch.dict(os.environ, {"CROWDGPT_LOG_FILE": off}, clear=False):
                    self.filelog._configure_file_logging()
                self.assertFalse((log_dir / "client.log").exists())

    def test_file_logging_enabled_redacts_secrets_and_rotates(self):
        log_dir = self.storage._client_log_dir()
        with mock.patch.dict(
            os.environ,
            {
                "CROWDGPT_LOG_FILE": "1",
                "CROWDGPT_LOG_LEVEL": "DEBUG",
                "CROWDGPT_LOG_MAX_BYTES": "256",
                "CROWDGPT_LOG_BACKUPS": "2",
            },
            clear=False,
        ):
            self.filelog._configure_file_logging()

        logger = logging.getLogger("client")
        for i in range(6):
            logger.debug("padding log line %02d " + ("x" * 40), i)
        logger.info("auth header Bearer super_secret_tok_999")
        logger.info("download https://alice:hunter2@example.com/file?token=abc123&x-amz-signature=sig999")

        log_file = log_dir / "client.log"
        self.assertTrue(log_file.is_file())
        rotated = log_dir / "client.log.1"
        self.assertTrue(rotated.is_file(), "expected rotation when exceeding CROWDGPT_LOG_MAX_BYTES")
        combined = log_file.read_text(encoding="utf-8") + rotated.read_text(encoding="utf-8")
        self.assertNotIn("super_secret_tok_999", combined)
        self.assertNotIn("hunter2", combined)
        self.assertNotIn("abc123", combined)
        self.assertNotIn("sig999", combined)
        self.assertIn("Bearer <redacted>", combined)
        self.assertIn("<redacted>@", combined)
        self.assertIn("token=<redacted>", combined)

    def test_invalid_file_logging_settings_warn_without_crashing(self):
        for bad_env in (
            {"CROWDGPT_LOG_FILE": "1", "CROWDGPT_LOG_LEVEL": "BOGUS"},
            {"CROWDGPT_LOG_FILE": "1", "CROWDGPT_LOG_MAX_BYTES": "0"},
            {"CROWDGPT_LOG_FILE": "1", "CROWDGPT_LOG_BACKUPS": "-1"},
            {"CROWDGPT_LOG_FILE": "1", "CROWDGPT_LOG_MAX_BYTES": "not-an-int"},
        ):
            with self.subTest(bad_env):
                before = len(self.root.handlers)
                with mock.patch.dict(os.environ, bad_env, clear=False):
                    self.filelog._configure_file_logging()
                self.assertEqual(len(self.root.handlers), before)

    def test_handler_error_never_dumps_unredacted_record(self):
        log_dir = self.storage._client_log_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        h = self.filelog._ClientFileLog(log_dir / "err.log", delay=True)
        rec = logging.LogRecord("client", logging.INFO, __file__, 1, "Bearer secret_never_print", (), None)
        buf = io.StringIO()
        with (
            mock.patch.object(self.storage, "_local_file_lock", side_effect=OSError("disk full")),
            mock.patch.object(sys, "stderr", buf),
        ):
            h.emit(rec)
            h.emit(rec)  # second error is suppressed after _failed=True
        self.assertIn("CrowdGPT could not write its diagnostic log.", buf.getvalue())
        self.assertNotIn("secret_never_print", buf.getvalue())


class AccountCliAndAuthTests(unittest.TestCase):
    """CLI --register / --login validation, error mapping, and 401 session handling."""

    def setUp(self):
        self.client = _fresh_client(self)
        self.account_cli = self.client.account_cli
        self.accounts = self.client.accounts
        self.storage = self.client.storage

    def test_register_cli_validation_errors(self):
        cases = [
            (make_args(self.client, user=None, email="a@b.c", password="password123"), 2),
            (make_args(self.client, user="alice", email=None, password="password123"), 2),
            (make_args(self.client, user="alice", email="not-an-email", password="password123"), 2),
            (make_args(self.client, user="alice", email="a@b.c", password="123"), 2),
        ]
        for args, want in cases:
            with self.subTest(args=vars(args)), mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("CROWDGPT_EMAIL", None)
                os.environ.pop("CROWDGPT_PASSWORD", None)
                self.assertEqual(self.account_cli.run_register(args), want)

    def test_register_and_login_non_tty_without_password_exit_2(self):
        fake_stdin = mock.MagicMock()
        fake_stdin.isatty.return_value = False
        with mock.patch.object(sys, "stdin", fake_stdin):
            os.environ.pop("CROWDGPT_PASSWORD", None)
            self.assertEqual(
                self.account_cli.run_register(make_args(self.client, user="alice", email="a@b.c", password=None)), 2
            )
            self.assertEqual(self.account_cli.run_login(make_args(self.client, user="alice", password=None)), 2)

    def test_register_interactive_mismatch_and_cancel(self):
        fake_stdin = mock.MagicMock()
        fake_stdin.isatty.return_value = True
        with (
            mock.patch.object(sys, "stdin", fake_stdin),
            mock.patch.object(self.account_cli.getpass, "getpass", side_effect=["secret1", "secret2"]),
        ):
            self.assertEqual(
                self.account_cli.run_register(make_args(self.client, user="alice", email="a@b.c", password=None)), 2
            )
        with (
            mock.patch.object(sys, "stdin", fake_stdin),
            mock.patch.object(self.account_cli.getpass, "getpass", side_effect=EOFError),
        ):
            self.assertEqual(
                self.account_cli.run_register(make_args(self.client, user="alice", email="a@b.c", password=None)), 130
            )
        with (
            mock.patch.object(sys, "stdin", fake_stdin),
            mock.patch.object(self.account_cli.getpass, "getpass", side_effect=KeyboardInterrupt),
        ):
            self.assertEqual(self.account_cli.run_login(make_args(self.client, user="alice", password=None)), 130)

    def test_register_error_code_mapping_covers_every_coordinator_error(self):
        def resp(code, body):
            r = types.SimpleNamespace(status_code=code, json=lambda: body)
            return r

        self.assertEqual(
            self.accounts._register_error_code(resp(409, {"detail": "Username already taken"})), "username_taken"
        )
        self.assertEqual(
            self.accounts._register_error_code(resp(409, {"detail": "Email already registered"})), "email_taken"
        )
        self.assertEqual(
            self.accounts._register_error_code(resp(400, {"detail": "Password too short (min 6)"})), "weak_password"
        )
        self.assertEqual(self.accounts._register_error_code(resp(429, {})), "rate_limited")
        self.assertEqual(self.accounts._register_error_code(resp(409, {"detail": "conflict"})), "account_conflict")
        self.assertEqual(self.accounts._register_error_code(resp(400, {"detail": "bad"})), "invalid_input")
        self.assertEqual(self.accounts._register_error_code(resp(502, {})), "server_error")
        self.assertEqual(self.accounts._register_error_code(resp(418, {})), "register_failed")

    def test_register_and_login_happy_and_save_error_paths(self):
        args = make_args(
            self.client, server="http://127.0.0.1:9999", user="alice", email="a@b.c", password="password123"
        )
        with mock.patch.object(self.accounts, "do_register", return_value=("tok_1", None)):
            self.assertEqual(self.account_cli.run_register(args), 0)
        saved = json.loads(self.storage.AUTH_TOKEN_FILE.read_text(encoding="utf-8"))
        self.assertEqual((saved["username"], saved["token"]), ("alice", "tok_1"))

        # Clear saved token only when Authorization matches it.
        self.accounts._clear_saved_token_if_matches({"Authorization": "Bearer other_tok"})
        self.assertTrue(self.storage.AUTH_TOKEN_FILE.exists())
        self.accounts._clear_saved_token_if_matches({"Authorization": "Bearer tok_1"})
        self.assertFalse(self.storage.AUTH_TOKEN_FILE.exists())

        # Save error during register still returns 0 (account was created), while login save error returns 1.
        with (
            mock.patch.object(self.accounts, "do_register", return_value=("tok_2", None)),
            mock.patch.object(self.accounts, "_save_auth_token", side_effect=OSError("ro fs")),
        ):
            self.assertEqual(self.account_cli.run_register(args), 0)
        with (
            mock.patch.object(self.accounts, "do_login", return_value=("tok_2", None)),
            mock.patch.object(self.accounts, "_save_auth_token", side_effect=OSError("ro fs")),
        ):
            self.assertEqual(self.account_cli.run_login(args), 1)

    def test_auth_really_rejected_distinguishes_proxy_hiccup_from_triple_401(self):
        # Missing Bearer header => rejected immediately.
        self.assertTrue(self.accounts._auth_really_rejected("http://srv", {}))

        # 401 then 200 => proxy hiccup (not rejected).
        replies = [types.SimpleNamespace(status_code=401), types.SimpleNamespace(status_code=200)]
        with (
            mock.patch.object(self.accounts.requests, "get", side_effect=replies),
            mock.patch.object(self.accounts.time, "sleep"),
        ):
            self.assertFalse(self.accounts._auth_really_rejected("http://srv", {"Authorization": "Bearer t"}))

        # Network exception => not rejected.
        with mock.patch.object(self.accounts.requests, "get", side_effect=OSError("timeout")):
            self.assertFalse(self.accounts._auth_really_rejected("http://srv", {"Authorization": "Bearer t"}))

        # Three consecutive 401s => really rejected.
        with (
            mock.patch.object(self.accounts.requests, "get", return_value=types.SimpleNamespace(status_code=401)),
            mock.patch.object(self.accounts.time, "sleep"),
        ):
            self.assertTrue(self.accounts._auth_really_rejected("http://srv", {"Authorization": "Bearer t"}))

    def test_wait_auth_rejected_doubles_backoff_and_resets_after_quiet_spell(self):
        se = threading.Event()
        se.set()  # return immediately from wait()
        events = []
        state = [0.0, 30.0]
        with mock.patch.object(self.accounts.time, "time", return_value=1000.0):
            self.accounts._wait_auth_rejected(se, lambda e, d: events.append((e, d)), state=state)
        self.assertEqual(state[1], 60.0)
        with mock.patch.object(self.accounts.time, "time", return_value=1050.0):
            self.accounts._wait_auth_rejected(se, lambda e, d: events.append((e, d)), state=state)
        self.assertEqual(state[1], 120.0)
        # After >600s quiet spell, backoff resets to 30s (then doubles to 60s).
        with mock.patch.object(self.accounts.time, "time", return_value=2000.0):
            self.accounts._wait_auth_rejected(se, lambda e, d: events.append((e, d)), state=state)
        self.assertEqual(state[1], 60.0)


@unittest.skipIf(_requests is None, "needs requests")
class RealHttpAuthAgainstFakeCoordinatorTests(unittest.TestCase):
    """Exercise accounts.do_register and accounts.do_login over real localhost HTTP."""

    def setUp(self):
        self.client = _fresh_client(self)
        self.accounts = self.client.accounts
        self.accounts.requests = _requests
        self.auth = {"users": {"alice": {"password": "password123", "email": "alice@example.com", "token": "tok_a"}}}
        self.coord = fake_coordinator.FakeCoordinator({"taskId": "t1"}, {}, (4, 1, 2), auth=self.auth)
        self.coord.start()
        self.addCleanup(self.coord.stop)

    def test_login_and_register_happy_and_error_responses(self):
        tok, err = self.accounts.do_login(self.coord.url, "alice", "password123")
        self.assertEqual((tok, err), ("tok_a", None))

        tok, err = self.accounts.do_login(self.coord.url, "alice", "wrong")
        self.assertEqual((tok, err), (None, "invalid_credentials"))

        tok, err = self.accounts.do_register(self.coord.url, "bob", "bob@example.com", "secret123")
        self.assertTrue(tok and err is None)

        # Duplicate username & duplicate email
        self.assertEqual(
            self.accounts.do_register(self.coord.url, "bob", "other@example.com", "secret123"),
            (None, "username_taken"),
        )
        self.assertEqual(
            self.accounts.do_register(self.coord.url, "charlie", "bob@example.com", "secret123"),
            (None, "email_taken"),
        )

        # Rate-limited and server error modes
        self.auth["register_mode"] = "rate_limited"
        self.assertEqual(self.accounts.do_register(self.coord.url, "d", "d@e.com", "secret123"), (None, "rate_limited"))
        self.auth["register_mode"] = "server_error"
        self.assertEqual(self.accounts.do_register(self.coord.url, "d", "d@e.com", "secret123"), (None, "server_error"))


class HeadlessLoopAndSignalControlTests(unittest.TestCase):
    """Cover _run_headless happy/unhappy branches, signal handlers, run_control, and cli._pick_runner."""

    def setUp(self):
        self.client = _fresh_client(self)
        self.headless = self.client.headless
        self.run_control = self.client.run_control
        self.errors = self.client.errors
        self.cli = self.client.cli

    def test_pick_runner_dispatches_web_headless_and_gui(self):
        self.assertIs(
            self.cli._pick_runner(make_args(self.client, web=True, headless=False)), self.client.web_runner.run_web
        )
        self.assertIs(
            self.cli._pick_runner(make_args(self.client, web=True, headless=True)), self.client.web_runner.run_web
        )
        self.assertIs(
            self.cli._pick_runner(make_args(self.client, web=False, headless=True)), self.headless.run_headless
        )
        self.assertIs(self.cli._pick_runner(make_args(self.client, web=False, headless=False)), self.client.gui.run_gui)

    def test_headless_emit_handles_all_event_types(self):
        emit = self.headless._headless_emit(verbose=True)
        for ev, data in (
            ("log", "hello"),
            ("status", "training"),
            ("stats", {"step": 1, "target": 10, "loss": 2.5, "tps": 100, "time_left": 1}),
            ("stats", {"step": 2, "target": 10, "loss": 2.4, "tps": 100, "time_left": 1}),  # throttled
            ("update_available", {"version": "9.9.9"}),
            ("cal_stats", {"step": 1, "total": 4, "loss": 3.0}),
            ("model_preview", {"cards": [{"context": "hi", "pred": "a", "target": "a", "match": True}]}),
            ("overlay_progress", {"done": 1024 * 1024, "total": 4 * 1024 * 1024}),
            ("overlay_progress", {"done": 2 * 1024 * 1024, "total": 4 * 1024 * 1024}),  # throttled
            ("custom_debug", {"k": "v"}),
        ):
            emit(ev, data)

    def test_install_stop_signal_handlers_graceful_then_hard_exit(self):
        saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM) if hasattr(signal, s.name)}
        self.addCleanup(lambda: [signal.signal(s, h) for s, h in saved.items()])

        stop_ev = threading.Event()
        called = []
        handler = self.headless._install_stop_signal_handlers(stop_ev, on_stop=lambda: called.append("stop"))

        # First signal requests graceful stop.
        handler(signal.SIGTERM, None)
        self.assertTrue(stop_ev.is_set())
        self.assertEqual(called, ["stop"])

        # Second signal hard-exits with 130.
        with mock.patch.object(self.headless.os, "_exit") as mock_exit:
            handler(signal.SIGTERM, None)
        mock_exit.assert_called_once_with(130)

    def test_run_control_pause_resume_stop_after_current_and_quit(self):
        dash = mock.MagicMock()
        ctrl = self.run_control.HeadlessRunControl(dash)

        ctrl.toggle()  # pause
        self.assertTrue(ctrl.pause_event.is_set())
        self.assertTrue(ctrl.halt_event.is_set())
        dash.set_paused.assert_called_with(True)

        ctrl.toggle()  # resume
        self.assertFalse(ctrl.pause_event.is_set())
        self.assertFalse(ctrl.halt_event.is_set())
        dash.set_paused.assert_called_with(False)

        ctrl.toggle_stop_after_current()
        self.assertTrue(ctrl.stop_after_current_event.is_set())
        ctrl.toggle_stop_after_current()
        self.assertFalse(ctrl.stop_after_current_event.is_set())

        ctrl.toggle_stop_after_current()
        ctrl.request_quit(announce=True)
        self.assertTrue(ctrl.quit_event.is_set())
        self.assertFalse(ctrl.stop_after_current_event.is_set())
        # Subsequent toggles after quit are no-ops.
        ctrl.toggle()
        ctrl.toggle_stop_after_current()
        self.assertFalse(ctrl.pause_event.is_set())

    def _run_headless_with(self, args, round_side_effect, *, backend_err=None, low_vram_ok=True, dry_run_ret="UNSET"):
        emitted = []
        with (
            mock.patch.object(self.headless.hwprobe, "get_best_default_backend", return_value="cpu"),
            mock.patch.object(self.headless.backend_setup, "_do_backend_setup", side_effect=backend_err),
            mock.patch.object(self.headless.backend_setup, "_gpu_preflight", return_value=True),
            mock.patch.object(self.headless.vram_budget, "apply_vram_override"),
            mock.patch.object(self.headless, "_install_stop_signal_handlers"),
            mock.patch.object(self.headless.upload, "_join_upload"),
            mock.patch.object(self.headless.low_vram, "_low_vram_fallback_ok", return_value=low_vram_ok),
            mock.patch.object(self.headless.rounds, "run_single_round_wrapper", side_effect=round_side_effect),
            mock.patch.object(
                self.headless.task_fetch,
                "fetch_task_metadata",
                side_effect=dry_run_ret if isinstance(dry_run_ret, BaseException) else None,
                return_value=None if isinstance(dry_run_ret, BaseException) else dry_run_ret,
            ),
        ):
            rc = self.headless._run_headless(args, lambda e, d: emitted.append((e, d)))
        return rc, emitted

    def test_run_headless_exit_codes_for_all_failure_modes(self):
        base = {"anon": True, "backend": "cpu", "no_tokenizer": True, "no_update": True, "rounds": 1}

        # Backend setup fails -> 3
        rc, _ = self._run_headless_with(make_args(self.client, **base), None, backend_err=RuntimeError("no gpu"))
        self.assertEqual(rc, 3)

        # AuthRejected -> 2
        rc, _ = self._run_headless_with(make_args(self.client, **base), self.errors.AuthRejected("bad"))
        self.assertEqual(rc, 2)

        # CoordinatorRejected 403 -> 7
        rc, _ = self._run_headless_with(
            make_args(self.client, **base), self.errors.CoordinatorRejected("no", status=403)
        )
        self.assertEqual(rc, 7)

        # ArchIncompatible -> 6
        rc, _ = self._run_headless_with(make_args(self.client, **base), self.errors.ArchIncompatible("sm_30"))
        self.assertEqual(rc, 6)

        # CohortMemoryAbort without low-VRAM fallback -> 6
        rc, _ = self._run_headless_with(
            make_args(self.client, **base), self.errors.CohortMemoryAbort("oom"), low_vram_ok=False
        )
        self.assertEqual(rc, 6)

        # CohortMemoryAbort WITH low-VRAM fallback -> retries with LOW_VRAM_GB and succeeds (0)
        calls = []

        def mem_then_ok(*_a, **_kw):
            calls.append(1)
            if len(calls) == 1:
                raise self.errors.CohortMemoryAbort("oom once")

        rc, _ = self._run_headless_with(make_args(self.client, **base), mem_then_ok, low_vram_ok=True)
        self.assertEqual((rc, len(calls)), (0, 2))

        # CohortKernelAbort -> decrements round_count and retries
        k_calls = []

        def kern_then_ok(srv, at, se, emit, stop_after=None):
            k_calls.append(1)
            if len(k_calls) == 1:
                with mock.patch.object(se, "wait", return_value=False):
                    raise self.errors.CohortKernelAbort("fla fail")

        with mock.patch.object(threading.Event, "wait", return_value=False):
            rc, _ = self._run_headless_with(make_args(self.client, **base), kern_then_ok)
        self.assertEqual((rc, len(k_calls)), (0, 2))

        # Unexpected exception in round 1 is caught and logged; loop completes round 2 cleanly.
        u_calls = []

        def boom_then_ok(*_a, **_kw):
            u_calls.append(1)
            if len(u_calls) == 1:
                raise ValueError("transient crash")

        with mock.patch.object(threading.Event, "wait", return_value=False):
            rc, _ = self._run_headless_with(make_args(self.client, **{**base, "rounds": 2}), boom_then_ok)
        self.assertEqual((rc, len(u_calls)), (0, 2))

        # Dry-run exit codes: 0 (ok), 5 (None), 2 (AuthRejected), 7 (CoordinatorRejected)
        self.assertEqual(
            self._run_headless_with(
                make_args(self.client, **{**base, "dry_run": True}), None, dry_run_ret={"taskId": "t1"}
            )[0],
            0,
        )
        self.assertEqual(
            self._run_headless_with(make_args(self.client, **{**base, "dry_run": True}), None, dry_run_ret=None)[0], 5
        )
        self.assertEqual(
            self._run_headless_with(
                make_args(self.client, **{**base, "dry_run": True}), None, dry_run_ret=self.errors.AuthRejected("no")
            )[0],
            2,
        )
        self.assertEqual(
            self._run_headless_with(
                make_args(self.client, **{**base, "dry_run": True}),
                None,
                dry_run_ret=self.errors.CoordinatorRejected("no", 403),
            )[0],
            7,
        )


@unittest.skipIf(_RichConsole is None, "needs rich")
class TerminalDashboardTests(unittest.TestCase):
    """Exercise TUI rendering, events, panels, and log handler off-screen."""

    def setUp(self):
        self.client = _fresh_client(self)
        self.tui = self.client.tui

    def test_dashboard_events_and_panel_rendering(self):
        buf = io.StringIO()
        console = _RichConsole(file=buf, force_terminal=True, width=100, height=32)
        dash = self.tui.TerminalDashboard(console=console)
        dash.update_context(username="alice", server="http://127.0.0.1:8000", backend="cpu")

        dash.emit("status", "downloading")
        dash.emit("overlay_show", {"title_key": "dl_weights", "indeterminate": False})
        dash.emit("overlay_progress", {"done": 50 * 1024 * 1024, "total": 100 * 1024 * 1024})
        dash.emit("overlay_hide", {})
        dash.emit("task", {"taskId": "t1", "round": 7, "targetSteps": 16})
        dash.emit("status", "training")
        dash.emit("stats", {"step": 4, "target": 16, "loss": 3.21, "tps": 420.0, "time_left": 2.0})
        dash.emit("stats", {"step": 8, "target": 16, "loss": 2.95, "tps": 440.0, "time_left": 1.0})
        dash.emit(
            "model_preview",
            {"step": 8, "cards": [{"context": "hello ", "pred": "world", "target": "world", "match": True}]},
        )
        dash.emit("log", "Round 7 running")

        handler = self.tui._DashboardLogHandler(dash)
        handler.emit(logging.LogRecord("client", logging.WARNING, __file__, 1, "warn msg", (), None))

        snap = dash.snapshot()
        self.assertEqual((snap["username"], snap["status"], snap["step"]), ("alice", "training", 8))
        self.assertAlmostEqual(snap["best_loss"], 2.95)
        self.assertEqual(len(snap["losses"]), 2)

        console.print(dash.render())
        rendered = buf.getvalue()
        self.assertIn("alice", rendered)
        self.assertIn("Round 7 running", rendered)

        dash.set_paused(True)
        console.print(dash.render())
        self.assertTrue(dash.snapshot()["paused"])


class UiWatchdogTests(unittest.TestCase):
    """Exercise ui_watchdog._ui_session_gap and recovery trigger branches."""

    def setUp(self):
        self.client = _fresh_client(self)
        self.watchdog = self.client.ui_watchdog

    def test_ui_session_gap_classification(self):
        fn = self.watchdog._ui_session_gap
        self.assertIsNone(fn("L|B", False))  # not signed in
        self.assertIsNone(fn("-|B", True))  # dashboard active
        self.assertIsNone(fn(None, True))  # probe failed
        self.assertEqual(fn("L|B", True), "restore")  # login form shown, bridge alive
        self.assertEqual(fn("L|-", True), "reload")  # login form shown, bridge gone

    def test_watchdog_respects_disable_env_var(self):
        with (
            mock.patch.dict(os.environ, {"CROWDGPT_UI_WATCHDOG": "0"}, clear=False),
            mock.patch.object(self.watchdog.threading, "Thread") as th,
        ):
            self.watchdog._start_ui_health_watchdog(mock.MagicMock(), lambda: "<html/>", mock.MagicMock())
        th.assert_not_called()


class TaskFetchErrorAndRetryTests(unittest.TestCase):
    """Exercise fetch_task_metadata and fetch_task unhappy/retry branches."""

    def setUp(self):
        self.client = _fresh_client(self)
        self.task_fetch = self.client.task_fetch
        self.errors = self.client.errors

    def _resp(self, code, json_body=None, headers=None, content=b"", chunks=()):
        r = mock.MagicMock()
        r.status_code = code
        r.headers = headers or {"content-type": "application/json"}
        r.content = content
        r.json.return_value = json_body if json_body is not None else {}
        r.iter_content.return_value = iter(chunks)
        return r

    def test_fetch_task_metadata_handles_wait_header_503_400_and_refusals(self):
        se = threading.Event()
        emitted = []
        replies = [
            self._resp(200, headers={"X-Status": "wait", "X-Pool-Fill": "1", "X-Pool-Size": "2"}),
            self._resp(503, {"detail": "busy"}),
            self._resp(200, {"taskId": "ok1"}),
        ]
        with (
            mock.patch.object(self.task_fetch.transport, "_get_with_failover", side_effect=replies),
            mock.patch.object(self.task_fetch.time, "sleep"),
            mock.patch.object(self.task_fetch.heartbeat, "_sleep_unless_stopped"),
        ):
            md = self.task_fetch.fetch_task_metadata("http://srv", {}, se, lambda e, d: emitted.append((e, d)))
        self.assertEqual(md, {"taskId": "ok1"})
        self.assertTrue(any("Pool matchmaking 1/2" in str(d) for _, d in emitted))

        # 3x 400 -> gives up cleanly and returns None
        with (
            mock.patch.object(
                self.task_fetch.transport, "_get_with_failover", return_value=self._resp(400, {"detail": "bad"})
            ),
            mock.patch.object(self.task_fetch.heartbeat, "_sleep_unless_stopped"),
        ):
            self.assertIsNone(self.task_fetch.fetch_task_metadata("http://srv", {}, se, lambda e, d: None))

        # 403 and 426 raise CoordinatorRejected with status
        for code in (403, 426):
            with mock.patch.object(
                self.task_fetch.transport, "_get_with_failover", return_value=self._resp(code, {"detail": "no"})
            ):
                with self.assertRaises(self.errors.CoordinatorRejected) as ctx:
                    self.task_fetch.fetch_task_metadata("http://srv", {}, se, lambda e, d: None)
                self.assertEqual(ctx.exception.status, code)

    def test_fetch_task_inline_stops_cleanly_on_heartbeat_vs_user_stop(self):
        # Heartbeat says round ended mid-download -> returns (None, None) without raising KeyboardInterrupt.
        se = threading.Event()
        hb = mock.MagicMock()
        hb.should_stop.side_effect = [False, True]
        r = self._resp(200, headers={"content-length": "100"}, chunks=[b"abcd"])
        with mock.patch.object(self.task_fetch.transport, "_get_with_failover", return_value=r):
            self.assertEqual(
                self.task_fetch.fetch_task("http://srv", {}, "bf16", se, lambda *_: None, hb=hb), (None, None)
            )

        # User stop_event set mid-download -> raises KeyboardInterrupt.
        se2 = threading.Event()

        def chunks_then_stop(*_args, **_kwargs):
            yield b"abcd"
            se2.set()
            yield b"efgh"

        r2 = self._resp(200, headers={"content-length": "100"})
        r2.iter_content.side_effect = chunks_then_stop
        with (
            mock.patch.object(self.task_fetch.transport, "_get_with_failover", return_value=r2),
            mock.patch.object(self.task_fetch.time, "sleep"),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.task_fetch.fetch_task("http://srv", {}, "bf16", se2, lambda *_: None)


if __name__ == "__main__":
    unittest.main()
