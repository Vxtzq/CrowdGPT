"""Tests for `--login`: log in, save the session, exit.

Loads its own stubbed copy of client.py through test_coordinator_rejected, so no network, GPU or real checkpoints.

    python -m unittest discover -s tests -v
"""
import argparse
import io
import json
import os
import shutil
import unittest
from unittest import mock

from support.stub_client import SERVER, _load_client

client, _TMP = _load_client()


def tearDownModule():
    shutil.rmtree(_TMP, ignore_errors=True)


def _args(**kw):
    return argparse.Namespace(**{"user": "alice", "password": "hunter22", "server": SERVER, **kw})


class RunLogin(unittest.TestCase):
    def setUp(self):
        client.storage.AUTH_TOKEN_FILE.unlink(missing_ok=True)
        self.addCleanup(client.storage.AUTH_TOKEN_FILE.unlink, missing_ok=True)

    def test_success_saves_a_session_that_headless_and_the_app_can_reuse(self):
        with mock.patch.object(client.accounts, "do_login", return_value=("tok-123", None)) as login:
            self.assertEqual(client.account_cli.run_login(_args()), 0)
        login.assert_called_once_with(SERVER, "alice", "hunter22")
        saved = json.loads(client.storage.AUTH_TOKEN_FILE.read_text())
        self.assertEqual(saved, {"token": "tok-123", "username": "alice", "server": SERVER, "remember": True})

    def test_rejected_login_keeps_the_previous_session(self):
        client.accounts._save_auth_token(SERVER, "alice", "old-token", True)
        with mock.patch.object(client.accounts, "do_login", return_value=(None, "invalid_credentials")):
            self.assertEqual(client.account_cli.run_login(_args(password="wrong")), 1)
        self.assertEqual(json.loads(client.storage.AUTH_TOKEN_FILE.read_text())["token"], "old-token")

    def test_without_a_password_or_terminal_it_fails_instead_of_hanging(self):
        env = {k: v for k, v in os.environ.items() if k != "CROWDGPT_PASSWORD"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("sys.stdin", io.StringIO("")), \
                mock.patch.object(client.accounts, "do_login") as login:
            self.assertEqual(client.account_cli.run_login(_args(password=None)), 2)
        login.assert_not_called()
        self.assertFalse(client.storage.AUTH_TOKEN_FILE.exists())


class DiagnosticLogs(unittest.TestCase):
    def test_file_log_rotates_and_redacts_sensitive_url_fields(self):
        import logging
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "client.log"
            handler = client.filelog._ClientFileLog(path, maxBytes=185, backupCount=2, encoding="utf-8", delay=True)
            self.addCleanup(handler.close)
            for _ in range(4):
                handler.handle(logging.LogRecord("crowdgpt", logging.INFO, "", 0,
                    "Open https://fixture:password@example.invalid/path?token=web-token; Bearer fixture-token",
                    (), None))
            self.assertTrue(path.with_suffix(".log.1").exists())
            for log_file in Path(tmp).glob("*.log*"):
                if log_file.suffix == ".lock":
                    continue
                text = log_file.read_text()
                for fixture in ("fixture:password", "web-token", "fixture-token"):
                    self.assertNotIn(fixture, text)
                self.assertIn("<redacted>", text)
                if client.os.name != "nt":
                    self.assertEqual(log_file.stat().st_mode & 0o777, 0o600)

    def test_windows_lock_is_released_before_the_file_closes(self):
        import errno
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace

        calls = []
        attempts = [0]

        def fake_locking(fd, mode, size):
            calls.append(mode)
            if mode == "lock" and attempts[0] == 0:
                attempts[0] += 1
                raise OSError(errno.EACCES, "contended")

        msvcrt = SimpleNamespace(LK_NBLCK="lock", LK_UNLCK="unlock", locking=fake_locking)
        fake_os = SimpleNamespace(**{**vars(os), "name": "nt"})
        with TemporaryDirectory() as tmp, mock.patch.object(client.storage, "msvcrt", msvcrt), \
             mock.patch.object(client.storage, "os", fake_os):
            lock_path = Path(tmp) / "nested" / "client.log.lock"
            with client.storage._cross_process_lock(lock_path, poll_s=0.001):
                calls.append("write")
            self.assertGreaterEqual(lock_path.stat().st_size, 1)

            # Non-contention errors (e.g. EINVAL) must propagate immediately instead of spinning.
            bad_msvcrt = SimpleNamespace(
                LK_NBLCK="lock", LK_UNLCK="unlock",
                locking=lambda fd, mode, size: (_ for _ in ()).throw(OSError(errno.EINVAL, "unsupported")),
            )
            with mock.patch.object(client.storage, "msvcrt", bad_msvcrt), self.assertRaises(OSError) as cm:
                with client.storage._cross_process_lock(lock_path, poll_s=0.001):
                    pass
            self.assertEqual(cm.exception.errno, errno.EINVAL)
        self.assertEqual(calls, ["lock", "lock", "write", "unlock"])
class ReadOnlyDoctor(unittest.TestCase):
    def test_probes_access_to_missing_checkpoint_dir_without_creating_it(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp, \
             mock.patch.multiple(client.doctor_probes, _doctor_package_version=mock.DEFAULT,
                                 _doctor_update_probe=mock.DEFAULT,
                                 _doctor_http_probe=mock.DEFAULT, _doctor_self_test=mock.DEFAULT) as probes, \
             mock.patch.multiple(client.hwprobe, get_available_backends=mock.DEFAULT) as hw_probes:
            probes.update(hw_probes)
            probes["get_available_backends"].return_value = {"cpu": True}
            probes["_doctor_update_probe"].return_value = {"checked": False, "error": ""}
            probes["_doctor_http_probe"].return_value = {"ok": True, "status": 200, "ms": 1}
            probes["_doctor_self_test"].return_value = {"status": "ok", "detail": "fixture"}
            checkpoint = Path(tmp) / "missing" / "checkpoints"
            with mock.patch.object(client.storage, "CHECKPOINT_DIR", checkpoint):
                client.doctor_report._doctor_collect_report(argparse.Namespace(server="https://example.invalid", backend="cpu", vram_gb=0))
            self.assertFalse(checkpoint.parent.exists())
class SafeDiagnostics(unittest.TestCase):
    def test_only_sends_saved_session_to_its_coordinator(self):
        target = "https://saved.invalid"
        session = {"present": True, "username": "fixture", "server": target}
        response = {"ok": True, "status": 200, "ms": 1, "error": None}
        with mock.patch.multiple(client.doctor_probes, _doctor_package_version=mock.DEFAULT,
                                 _doctor_update_probe=mock.DEFAULT,
                                 _doctor_self_test=mock.DEFAULT) as probes, \
             mock.patch.multiple(client.hwprobe, get_available_backends=mock.DEFAULT) as hw_probes, \
             mock.patch.object(client.doctor_probes, "_doctor_session_probe", return_value=(session, "fixture-token")), \
             mock.patch.object(client.doctor_probes, "_doctor_http_probe", return_value=response) as http:
            probes.update(hw_probes)
            probes["get_available_backends"].return_value = {"cpu": True}
            probes["_doctor_update_probe"].return_value = {"checked": False, "error": ""}
            probes["_doctor_self_test"].return_value = {"status": "ok", "detail": "fixture"}
            for server, headers in ((target + "/", {"Authorization": "Bearer fixture-token"}),
                                    ("https://other.invalid", {})):
                client.doctor_report._doctor_collect_report(argparse.Namespace(server=server, backend="cpu", vram_gb=0))
                http.assert_called_with(server.rstrip("/") + "/fl/round_status", headers, timeout=5.0)


    def test_authenticated_probe_does_not_follow_redirects(self):
        from support.stub_client import _response

        target = "https://saved.invalid/fl/round_status"
        headers = {"Authorization": "Bearer fixture-token"}
        with mock.patch.object(client.requests, "get", return_value=_response(302)) as get:
            client.doctor_probes._doctor_http_probe(target, headers)
        get.assert_called_once_with(target, headers=headers, timeout=3.0, stream=True, allow_redirects=False)


if __name__ == "__main__":
    unittest.main()
