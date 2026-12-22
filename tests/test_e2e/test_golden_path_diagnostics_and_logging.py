"""Golden path: diagnostics (`--doctor`), diagnostic logging (`CROWDGPT_LOG_FILE`), and task-fetch resilience.

Covers what a volunteer or contributor runs when troubleshooting or configuring logs:
  * Real-process `--doctor` (human-readable report) and `--doctor --json` (structured report) from
    an installed client.
  * Diagnostic file logging matrix (`CROWDGPT_LOG_FILE=0/false/no/off` vs `1`), secret redaction
    (`Bearer`, query tokens/signatures, URL credentials), rotation (`CROWDGPT_LOG_MAX_BYTES`),
    misconfigured env vars, and error suppression on unwritable paths.
  * Task-fetch retry and abort diagnostics (`X-Status: wait`, `503` retry, `400`x3 give-up,
    `403`/`426` refusals, heartbeat round-end vs. user stop during inline weight stream).
"""

from __future__ import annotations

import io
import json
import logging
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
class InstalledDoctorGoldenPathTests(unittest.TestCase):
    """End-to-end: run `--doctor` and `--doctor --json` on the installed client."""

    def test_doctor_text_and_json_reports_run_cleanly(self):
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-doctor-") as d:
            root = Path(d)
            home = root / "home"
            home.mkdir()
            app = golden_path.install_into_temp_home(home)
            env = {"HOME": str(home), "CROWDGPT_LOG_FILE": "0"}

            rc_txt, txt_lines = golden_path.run_installed_client(
                app, ["--doctor", "--no-update", "--server", "http://127.0.0.1:9"], env_extra=env
            )
            self.assertIn(rc_txt, (0, 1))
            joined = "\n".join(txt_lines)
            self.assertIn("CrowdGPT doctor", joined)
            self.assertIn("Summary:", joined)

            rc_json, json_lines = golden_path.run_installed_client(
                app, ["--doctor", "--json", "--no-update", "--server", "http://127.0.0.1:9"], env_extra=env
            )
            self.assertIn(rc_json, (0, 1))
            raw = "\n".join(json_lines)
            start = raw.find("{")
            self.assertGreaterEqual(start, 0, f"no JSON object in --doctor --json output:\n{raw}")
            report = json.loads(raw[start:])
            self.assertIn("checks", report)
            self.assertIn("summary", report)
            self.assertGreater(len(report["checks"]), 0)


class FileLoggingMatrixTests(unittest.TestCase):
    """CROWDGPT_LOG_FILE on, off, secret redaction, rotation, and broken configurations."""

    def setUp(self):
        self.client = golden_path.fresh_stub_client(self)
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
            h.emit(rec)
        self.assertIn("CrowdGPT could not write its diagnostic log.", buf.getvalue())
        self.assertNotIn("secret_never_print", buf.getvalue())


class TaskFetchDiagnosticsTests(unittest.TestCase):
    """Exercise fetch_task_metadata and fetch_task retry, refusal, and interruption paths."""

    def setUp(self):
        self.client = golden_path.fresh_stub_client(self)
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

        with (
            mock.patch.object(
                self.task_fetch.transport, "_get_with_failover", return_value=self._resp(400, {"detail": "bad"})
            ),
            mock.patch.object(self.task_fetch.heartbeat, "_sleep_unless_stopped"),
        ):
            self.assertIsNone(self.task_fetch.fetch_task_metadata("http://srv", {}, se, lambda e, d: None))

        for code in (403, 426):
            with (
                mock.patch.object(
                    self.task_fetch.transport, "_get_with_failover", return_value=self._resp(code, {"detail": "no"})
                ),
                self.assertRaises(self.errors.CoordinatorRejected) as ctx,
            ):
                self.task_fetch.fetch_task_metadata("http://srv", {}, se, lambda e, d: None)
            self.assertEqual(ctx.exception.status, code)

    def test_fetch_task_inline_stops_cleanly_on_heartbeat_vs_user_stop(self):
        se = threading.Event()
        hb = mock.MagicMock()
        hb.should_stop.side_effect = [False, True]
        r = self._resp(200, headers={"content-length": "100"}, chunks=[b"abcd"])
        with mock.patch.object(self.task_fetch.transport, "_get_with_failover", return_value=r):
            self.assertEqual(
                self.task_fetch.fetch_task("http://srv", {}, "bf16", se, lambda *_: None, hb=hb), (None, None)
            )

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
