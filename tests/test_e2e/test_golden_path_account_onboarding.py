"""Golden path: account onboarding — registering, logging in, and managing saved sessions.

Covers everything a volunteer does to create or sign into an account before contributing:
  * Real-process `--register` -> session saved -> trains with the new account (CPU torch).
  * Real HTTP `/auth/login` and `/auth/register` against `FakeCoordinator` (happy and error replies).
  * CLI validation, interactive prompt cancellation/mismatch, error-code mapping, token cleanup,
    and proxy-hiccup vs. real-401 rejection handling (runs on every CI job).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from support import fake_coordinator, golden_path

try:
    import requests as _requests
except ImportError:  # pragma: no cover - stub CI job has no requests
    _requests = None


class AccountCliOnboardingTests(unittest.TestCase):
    """CLI `--register` and `--login` validation, prompts, error mapping, and 401 session rules."""

    def setUp(self):
        self.client = golden_path.fresh_stub_client(self)
        self.account_cli = self.client.account_cli
        self.accounts = self.client.accounts
        self.storage = self.client.storage

    def test_register_cli_validation_errors(self):
        cases = [
            (golden_path.make_args(self.client, user=None, email="a@b.c", password="password123"), 2),
            (golden_path.make_args(self.client, user="alice", email=None, password="password123"), 2),
            (golden_path.make_args(self.client, user="alice", email="not-an-email", password="password123"), 2),
            (golden_path.make_args(self.client, user="alice", email="a@b.c", password="123"), 2),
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
                self.account_cli.run_register(
                    golden_path.make_args(self.client, user="alice", email="a@b.c", password=None)
                ),
                2,
            )
            self.assertEqual(
                self.account_cli.run_login(golden_path.make_args(self.client, user="alice", password=None)), 2
            )

    def test_register_and_login_interactive_mismatch_and_cancel(self):
        fake_stdin = mock.MagicMock()
        fake_stdin.isatty.return_value = True
        with (
            mock.patch.object(sys, "stdin", fake_stdin),
            mock.patch.object(self.account_cli.getpass, "getpass", side_effect=["secret1", "secret2"]),
        ):
            self.assertEqual(
                self.account_cli.run_register(
                    golden_path.make_args(self.client, user="alice", email="a@b.c", password=None)
                ),
                2,
            )
        with (
            mock.patch.object(sys, "stdin", fake_stdin),
            mock.patch.object(self.account_cli.getpass, "getpass", side_effect=EOFError),
        ):
            self.assertEqual(
                self.account_cli.run_register(
                    golden_path.make_args(self.client, user="alice", email="a@b.c", password=None)
                ),
                130,
            )
        with (
            mock.patch.object(sys, "stdin", fake_stdin),
            mock.patch.object(self.account_cli.getpass, "getpass", side_effect=KeyboardInterrupt),
        ):
            self.assertEqual(
                self.account_cli.run_login(golden_path.make_args(self.client, user="alice", password=None)), 130
            )

    def test_register_error_code_mapping_covers_every_coordinator_error(self):
        def resp(code, body):
            return types.SimpleNamespace(status_code=code, json=lambda: body)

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
        args = golden_path.make_args(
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

        # Save error during register returns 0 (account exists), while login save error returns 1.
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
        self.assertTrue(self.accounts._auth_really_rejected("http://srv", {}))

        replies = [types.SimpleNamespace(status_code=401), types.SimpleNamespace(status_code=200)]
        with (
            mock.patch.object(self.accounts.requests, "get", side_effect=replies),
            mock.patch.object(self.accounts.time, "sleep"),
        ):
            self.assertFalse(self.accounts._auth_really_rejected("http://srv", {"Authorization": "Bearer t"}))

        with mock.patch.object(self.accounts.requests, "get", side_effect=OSError("timeout")):
            self.assertFalse(self.accounts._auth_really_rejected("http://srv", {"Authorization": "Bearer t"}))

        with (
            mock.patch.object(self.accounts.requests, "get", return_value=types.SimpleNamespace(status_code=401)),
            mock.patch.object(self.accounts.time, "sleep"),
        ):
            self.assertTrue(self.accounts._auth_really_rejected("http://srv", {"Authorization": "Bearer t"}))

    def test_wait_auth_rejected_doubles_backoff_and_resets_after_quiet_spell(self):
        se = threading.Event()
        se.set()
        events = []
        state = [0.0, 30.0]
        with mock.patch.object(self.accounts.time, "time", return_value=1000.0):
            self.accounts._wait_auth_rejected(se, lambda e, d: events.append((e, d)), state=state)
        self.assertEqual(state[1], 60.0)
        with mock.patch.object(self.accounts.time, "time", return_value=1050.0):
            self.accounts._wait_auth_rejected(se, lambda e, d: events.append((e, d)), state=state)
        self.assertEqual(state[1], 120.0)
        with mock.patch.object(self.accounts.time, "time", return_value=2000.0):
            self.accounts._wait_auth_rejected(se, lambda e, d: events.append((e, d)), state=state)
        self.assertEqual(state[1], 60.0)


@unittest.skipIf(_requests is None, "needs requests")
class RealHttpAccountOnboardingTests(unittest.TestCase):
    """Exercise `/auth/login` and `/auth/register` over real localhost HTTP."""

    def setUp(self):
        self.client = golden_path.fresh_stub_client(self)
        self.accounts = self.client.accounts
        self.accounts.requests = _requests
        self.auth = {"users": {"alice": {"password": "password123", "email": "alice@example.com", "token": "tok_a"}}}
        self.coord = fake_coordinator.FakeCoordinator({"taskId": "t1"}, {}, (4, 1, 2), auth=self.auth)
        self.coord.start()
        self.addCleanup(self.coord.stop)

    def test_login_and_register_happy_and_error_responses(self):
        self.assertEqual(self.accounts.do_login(self.coord.url, "alice", "password123"), ("tok_a", None))
        self.assertEqual(self.accounts.do_login(self.coord.url, "alice", "wrong"), (None, "invalid_credentials"))

        tok, err = self.accounts.do_register(self.coord.url, "bob", "bob@example.com", "secret123")
        self.assertTrue(tok and err is None)
        self.assertEqual(
            self.accounts.do_register(self.coord.url, "bob", "other@example.com", "secret123"),
            (None, "username_taken"),
        )
        self.assertEqual(
            self.accounts.do_register(self.coord.url, "charlie", "bob@example.com", "secret123"),
            (None, "email_taken"),
        )

        self.auth["register_mode"] = "rate_limited"
        self.assertEqual(self.accounts.do_register(self.coord.url, "d", "d@e.com", "secret123"), (None, "rate_limited"))
        self.auth["register_mode"] = "server_error"
        self.assertEqual(self.accounts.do_register(self.coord.url, "d", "d@e.com", "secret123"), (None, "server_error"))


@unittest.skipUnless(golden_path.FULL_STACK, "needs torch, numpy, safetensors, and requests")
class InstalledRegisterThenContributeTests(unittest.TestCase):
    """End-to-end: install -> `--register` -> train with newly created account."""

    def test_register_saves_session_and_completes_first_round(self):
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-onboard-") as d:
            root = Path(d)
            cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
            home = root / "home"
            home.mkdir()
            app = golden_path.install_into_temp_home(home)
            auth = {"users": {}, "require_auth": True}
            coord = golden_path.start_coordinator(cfg, weights, shard, geometry, auth=auth)
            self.addCleanup(coord.stop)

            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "1"}
            rc_reg, reg_lines = golden_path.run_installed_client(
                app,
                [
                    "--register",
                    "--server",
                    coord.url,
                    "--user",
                    "newvol",
                    "--email",
                    "newvol@example.com",
                    "--password",
                    "strongpass1",
                ],
                env_extra=env,
            )
            self.assertEqual(rc_reg, 0, "\n".join(reg_lines[-20:]))

            rc_run, run_lines = golden_path.run_installed_client(
                app,
                [
                    "--headless",
                    "--no-update",
                    "--no-tui",
                    "--no-tokenizer",
                    "--rounds",
                    "1",
                    "--backend",
                    "cpu",
                    "--server",
                    coord.url,
                ],
                env_extra=env,
            )
            self.assertEqual(rc_run, 0, "\n".join(run_lines[-30:]))
            self.assertEqual(coord.problems, [])
            self.assertEqual(len(coord.submissions), 1)
            self.assertEqual(coord.submissions[0]["problems"], [])


if __name__ == "__main__":
    unittest.main()
