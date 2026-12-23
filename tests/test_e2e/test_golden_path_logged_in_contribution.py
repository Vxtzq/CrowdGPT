"""Golden path: contributing training while logged in (account session, credits & failure recovery).

Tests the authenticated volunteer journey end to end:
  * Real-process install -> `--login` -> headless round using the saved session + `CROWDGPT_LOG_FILE=1`
    against an auth-enforcing coordinator (verifies `Bearer` token on every `/fl/*` request, valid SPK2
    delta, private `0o600` log file, and secret redaction).
  * Real-process contribution with inline `--token` (no saved session needed).
  * Transient 401 proxy hiccup (`/fl/task` returns 401 once while `/auth/me` returns 200) -> session is
    kept on disk and the round succeeds.
  * Auth failure matrix: missing credentials (exit 2), wrong inline password (exit 2), wrong CLI login
    password (exit 1), saved session for a different server (exit 2, never leaked), corrupt
    `auth_token.json` (exit 2).
  * Headless round-loop failure recovery (in-process, runs on every CI job): backend setup failure,
    `AuthRejected`, `CoordinatorRejected`, `ArchIncompatible`, `CohortMemoryAbort` (with and without
    low-VRAM fallback), `CohortKernelAbort`, unexpected round exception recovery, and `--dry-run`.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from support import golden_path


@unittest.skipUnless(golden_path.FULL_STACK, "needs torch, numpy, safetensors, and requests")
class LoggedInContributionGoldenPathTests(unittest.TestCase):
    """End-to-end authenticated contribution runs from a temp-HOME installation."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="crowdgpt-gp-loggedin-")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.cfg, cls.weights, cls.shard, cls.geometry = golden_path.build_tiny_artifacts(cls.root)

        scenarios = {
            "saved_session_logged": cls._run_saved_session_logged,
            "inline_token": cls._run_inline_token,
            "auth_hiccup": cls._run_auth_hiccup,
            "auth_failures": cls._run_auth_failures,
        }
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = {name: pool.submit(fn) for name, fn in scenarios.items()}
            cls.out = {name: f.result() for name, f in futs.items()}

    @classmethod
    def _fresh_install(cls, name: str) -> tuple[Path, Path]:
        home = cls.root / f"home-{name}"
        home.mkdir(parents=True, exist_ok=True)
        return home, golden_path.install_into_temp_home(home)

    @classmethod
    def _run_saved_session_logged(cls):
        home, app = cls._fresh_install("saved-session")
        auth = {
            "users": {"alice": {"password": "password123", "email": "a@example.com", "token": "tok_secret_alice"}},
            "require_auth": True,
        }
        coord = golden_path.start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, auth=auth)
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "1"}
            rc_login, login_lines = golden_path.run_installed_client(
                app, ["--login", "--server", coord.url, "--user", "alice", "--password", "password123"], env_extra=env
            )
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
            log_file = app / "logs" / "client.log"
            return {
                "rc_login": rc_login,
                "login_lines": login_lines,
                "rc_run": rc_run,
                "run_lines": run_lines,
                "submissions": list(coord.submissions),
                "problems": list(coord.problems),
                "auth_headers": list(coord.auth_headers),
                "log_exists": log_file.is_file(),
                "log_text": log_file.read_text(encoding="utf-8") if log_file.is_file() else "",
                "log_mode": (log_file.stat().st_mode & 0o777) if log_file.is_file() else None,
            }
        finally:
            coord.stop()

    @classmethod
    def _run_inline_token(cls):
        home, app = cls._fresh_install("inline-token")
        auth = {
            "users": {"bot": {"password": "pw", "email": "bot@example.com", "token": "tok_inline_worker"}},
            "require_auth": True,
        }
        coord = golden_path.start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, auth=auth)
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            rc, lines = golden_path.run_installed_client(
                app,
                [
                    "--headless",
                    "--token",
                    "tok_inline_worker",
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
            return {
                "rc": rc,
                "lines": lines,
                "submissions": list(coord.submissions),
                "auth_headers": list(coord.auth_headers),
            }
        finally:
            coord.stop()

    @classmethod
    def _run_auth_hiccup(cls):
        home, app = cls._fresh_install("auth-hiccup")
        auth = {
            "users": {"alice": {"password": "password123", "email": "a@e.com", "token": "tok_hiccup"}},
            "require_auth": True,
        }
        coord = golden_path.start_coordinator(
            cls.cfg, cls.weights, cls.shard, cls.geometry, scenario="auth-hiccup", auth=auth
        )
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            golden_path.run_installed_client(
                app, ["--login", "--server", coord.url, "--user", "alice", "--password", "password123"], env_extra=env
            )
            rc, lines = golden_path.run_installed_client(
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
            return {
                "rc": rc,
                "lines": lines,
                "submissions": list(coord.submissions),
                "token_preserved": (app / "checkpoints" / "auth_token.json").is_file(),
                "paths": coord.paths(),
            }
        finally:
            coord.stop()

    @classmethod
    def _run_auth_failures(cls):
        home, app = cls._fresh_install("auth-fails")
        auth = {
            "users": {"alice": {"password": "password123", "email": "a@e.com", "token": "tok_a"}},
            "require_auth": True,
        }
        coord = golden_path.start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, auth=auth)
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            base = [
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
            ]
            rc_no_auth, _ = golden_path.run_installed_client(app, base, env_extra=env)
            rc_bad_pw, _ = golden_path.run_installed_client(
                app, [*base, "--user", "alice", "--password", "wrong"], env_extra=env
            )
            rc_cli_bad_pw, _ = golden_path.run_installed_client(
                app, ["--login", "--server", coord.url, "--user", "alice", "--password", "wrong"], env_extra=env
            )
            ckpt = app / "checkpoints"
            ckpt.mkdir(parents=True, exist_ok=True)
            (ckpt / "auth_token.json").write_text(
                json.dumps({"token": "tok_other_srv", "username": "alice", "server": "http://127.0.0.1:1"}),
                encoding="utf-8",
            )
            rc_wrong_srv, _ = golden_path.run_installed_client(app, base, env_extra=env)
            (ckpt / "auth_token.json").write_text("{corrupt", encoding="utf-8")
            rc_corrupt, _ = golden_path.run_installed_client(app, base, env_extra=env)
            return {
                "rc_no_auth": rc_no_auth,
                "rc_bad_pw": rc_bad_pw,
                "rc_cli_bad_pw": rc_cli_bad_pw,
                "rc_wrong_srv": rc_wrong_srv,
                "rc_corrupt": rc_corrupt,
                "fl_auth_headers": list(coord.auth_headers),
            }
        finally:
            coord.stop()

    def test_saved_session_with_logging_completes_round_and_redacts_token(self):
        r = self.out["saved_session_logged"]
        self.assertEqual(r["rc_login"], 0, "\n".join(r["login_lines"][-20:]))
        self.assertEqual(r["rc_run"], 0, "\n".join(r["run_lines"][-30:]))
        self.assertEqual(r["problems"], [])
        self.assertEqual(len(r["submissions"]), 1)
        self.assertEqual(r["submissions"][0]["problems"], [])
        self.assertTrue(r["auth_headers"])
        self.assertTrue(all(h == "Bearer tok_secret_alice" for _, _, h in r["auth_headers"]))
        self.assertTrue(r["log_exists"])
        self.assertIn("[client] v", r["log_text"])
        self.assertNotIn("tok_secret_alice", r["log_text"])
        if os.name != "nt":
            self.assertEqual(r["log_mode"], 0o600)

    def test_inline_token_contributes_without_saved_session_file(self):
        r = self.out["inline_token"]
        self.assertEqual(r["rc"], 0, "\n".join(r["lines"][-30:]))
        self.assertEqual(len(r["submissions"]), 1)
        self.assertTrue(all(h == "Bearer tok_inline_worker" for _, _, h in r["auth_headers"]))

    def test_transient_401_proxy_hiccup_preserves_session_and_completes_round(self):
        r = self.out["auth_hiccup"]
        self.assertEqual(r["rc"], 0, "\n".join(r["lines"][-30:]))
        self.assertEqual(len(r["submissions"]), 1)
        self.assertTrue(r["token_preserved"])
        self.assertIn("GET /auth/me", r["paths"])

    def test_auth_failure_combinations_exit_cleanly_without_leaking_tokens(self):
        r = self.out["auth_failures"]
        self.assertEqual(r["rc_no_auth"], 2)
        self.assertEqual(r["rc_bad_pw"], 2)
        self.assertEqual(r["rc_cli_bad_pw"], 1)
        self.assertEqual(r["rc_wrong_srv"], 2)
        self.assertEqual(r["rc_corrupt"], 2)
        self.assertEqual(r["fl_auth_headers"], [])


class HeadlessRoundRecoveryTests(unittest.TestCase):
    """Cross-platform in-process checks of headless round failure & fallback paths."""

    def setUp(self):
        self.client = golden_path.fresh_stub_client(self)
        self.headless = self.client.headless
        self.errors = self.client.errors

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

    def test_exit_codes_and_recovery_for_all_round_failure_modes(self):
        base = {"anon": True, "backend": "cpu", "no_tokenizer": True, "no_update": True, "rounds": 1}

        rc, _ = self._run_headless_with(
            golden_path.make_args(self.client, **base), None, backend_err=RuntimeError("no gpu")
        )
        self.assertEqual(rc, 3)

        rc, _ = self._run_headless_with(golden_path.make_args(self.client, **base), self.errors.AuthRejected("bad"))
        self.assertEqual(rc, 2)

        rc, _ = self._run_headless_with(
            golden_path.make_args(self.client, **base), self.errors.CoordinatorRejected("no", status=403)
        )
        self.assertEqual(rc, 7)

        rc, _ = self._run_headless_with(
            golden_path.make_args(self.client, **base), self.errors.ArchIncompatible("sm_30")
        )
        self.assertEqual(rc, 6)

        rc, _ = self._run_headless_with(
            golden_path.make_args(self.client, **base), self.errors.CohortMemoryAbort("oom"), low_vram_ok=False
        )
        self.assertEqual(rc, 6)

        calls = []

        def mem_then_ok(*_a, **_kw):
            calls.append(1)
            if len(calls) == 1:
                raise self.errors.CohortMemoryAbort("oom once")

        rc, _ = self._run_headless_with(golden_path.make_args(self.client, **base), mem_then_ok, low_vram_ok=True)
        self.assertEqual((rc, len(calls)), (0, 2))

        k_calls = []

        def kern_then_ok(srv, at, se, emit, stop_after=None):
            k_calls.append(1)
            if len(k_calls) == 1:
                raise self.errors.CohortKernelAbort("fla fail")

        with mock.patch.object(threading.Event, "wait", return_value=False):
            rc, _ = self._run_headless_with(golden_path.make_args(self.client, **base), kern_then_ok)
        self.assertEqual((rc, len(k_calls)), (0, 2))

        u_calls = []

        def boom_then_ok(*_a, **_kw):
            u_calls.append(1)
            if len(u_calls) == 1:
                raise ValueError("transient crash")

        with mock.patch.object(threading.Event, "wait", return_value=False):
            rc, _ = self._run_headless_with(golden_path.make_args(self.client, **{**base, "rounds": 2}), boom_then_ok)
        self.assertEqual((rc, len(u_calls)), (0, 2))

        # Dry-run exit codes: 0 (ok), 5 (None), 2 (AuthRejected), 7 (CoordinatorRejected)
        self.assertEqual(
            self._run_headless_with(
                golden_path.make_args(self.client, **{**base, "dry_run": True}), None, dry_run_ret={"taskId": "t1"}
            )[0],
            0,
        )
        self.assertEqual(
            self._run_headless_with(
                golden_path.make_args(self.client, **{**base, "dry_run": True}), None, dry_run_ret=None
            )[0],
            5,
        )
        self.assertEqual(
            self._run_headless_with(
                golden_path.make_args(self.client, **{**base, "dry_run": True}),
                None,
                dry_run_ret=self.errors.AuthRejected("no"),
            )[0],
            2,
        )
        self.assertEqual(
            self._run_headless_with(
                golden_path.make_args(self.client, **{**base, "dry_run": True}),
                None,
                dry_run_ret=self.errors.CoordinatorRejected("no", 403),
            )[0],
            7,
        )


if __name__ == "__main__":
    unittest.main()
