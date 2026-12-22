"""Golden path: stopping the client gracefully (`SIGTERM`/`SIGINT`) or recovering from `SIGKILL`.

Tests every shutdown and crash-recovery journey a volunteer encounters:
  * Graceful `SIGTERM` and `SIGINT` mid-training -> exits 0 with no partial/corrupt uploads and
    diagnostic logs flushed intact.
  * Graceful `SIGTERM` while an upload is in flight (`slow-submit`) -> waits for the upload to
    finish before exiting 0 with 1 accepted delta.
  * Double `SIGTERM` while shutdown/upload is stalled -> immediately force-exits with 130 so the
    volunteer's terminal never hangs.
  * Hard `SIGKILL` (`kill -9`) mid-training -> process dies immediately without corrupt uploads,
    and relaunching in the exact same install directory recovers cleanly (saved session intact,
    log file writable, no stuck locks) and completes a full round to exit 0.
  * In-process signal-handler unit check (runs on Windows and stubbed CI too).
"""

from __future__ import annotations

import os
import signal
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from support import golden_path


class StopSignalHandlerTests(unittest.TestCase):
    """Cross-platform check of first-signal graceful stop and second-signal hard exit."""

    def setUp(self):
        self.client = golden_path.fresh_stub_client(self)
        self.headless = self.client.headless

    def test_first_signal_sets_stop_event_and_second_signal_hard_exits_130(self):
        saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM) if hasattr(signal, s.name)}
        self.addCleanup(lambda: [signal.signal(s, h) for s, h in saved.items()])

        stop_ev = threading.Event()
        called = []
        handler = self.headless._install_stop_signal_handlers(stop_ev, on_stop=lambda: called.append("stop"))

        handler(signal.SIGTERM, None)
        self.assertTrue(stop_ev.is_set())
        self.assertEqual(called, ["stop"])

        with mock.patch.object(self.headless.os, "_exit") as mock_exit:
            handler(signal.SIGTERM, None)
        mock_exit.assert_called_once_with(130)


@unittest.skipUnless(golden_path.FULL_STACK and os.name != "nt", "needs torch/numpy/requests and POSIX signals")
class ShutdownAndCrashRecoveryGoldenPathTests(unittest.TestCase):
    """Real-process SIGTERM, SIGINT, upload-drain, double-SIGTERM, and SIGKILL recovery journeys."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="crowdgpt-gp-shutdown-")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.cfg, cls.weights, cls.shard, cls.geometry = golden_path.build_tiny_artifacts(cls.root, steps=600)

    def _fresh_install(self, name: str) -> tuple[Path, Path]:
        home = self.root / f"sig-{name}"
        home.mkdir(parents=True, exist_ok=True)
        return home, golden_path.install_into_temp_home(home)

    def test_sigterm_gracefully_stops_active_training_with_exit_0(self):
        home, app = self._fresh_install("sigterm")
        coord = golden_path.start_coordinator(self.cfg, self.weights, self.shard, self.geometry, steps=2000)
        self.addCleanup(coord.stop)
        proc, lines = golden_path.spawn_installed_client(
            app,
            [
                "--headless",
                "--anon",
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
            env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "1"},
        )
        self.addCleanup(lambda: proc.poll() is None and proc.kill())

        golden_path.wait_for_training(self, proc, lines, coord)
        proc.send_signal(signal.SIGTERM)
        code = proc.wait(timeout=30)

        self.assertEqual(code, 0)
        self.assertEqual(coord.submissions, [])
        self.assertTrue((app / "logs" / "client.log").is_file())

    def test_sigint_gracefully_stops_active_training_with_exit_0(self):
        home, app = self._fresh_install("sigint")
        coord = golden_path.start_coordinator(self.cfg, self.weights, self.shard, self.geometry, steps=2000)
        self.addCleanup(coord.stop)
        proc, lines = golden_path.spawn_installed_client(
            app,
            [
                "--headless",
                "--anon",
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
            env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"},
        )
        self.addCleanup(lambda: proc.poll() is None and proc.kill())

        golden_path.wait_for_training(self, proc, lines, coord)
        proc.send_signal(signal.SIGINT)
        code = proc.wait(timeout=30)

        self.assertEqual(code, 0)
        self.assertEqual(coord.submissions, [])

    def test_sigterm_during_inflight_upload_waits_for_upload_then_exits_0(self):
        home, app = self._fresh_install("sigterm-upload")
        coord = golden_path.start_coordinator(
            self.cfg, self.weights, self.shard, self.geometry, scenario="slow-submit", steps=golden_path.FAST_STEPS
        )
        self.addCleanup(coord.stop)
        proc, _lines = golden_path.spawn_installed_client(
            app,
            [
                "--headless",
                "--anon",
                "--no-update",
                "--no-tui",
                "--no-tokenizer",
                "--rounds",
                "2",
                "--backend",
                "cpu",
                "--server",
                coord.url,
            ],
            env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"},
        )
        self.addCleanup(lambda: proc.poll() is None and proc.kill())

        self.assertTrue(coord.submit_started.wait(timeout=120), "upload never reached coordinator")
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.3)
        self.assertIsNone(proc.poll(), "client exited before in-flight upload drained")
        coord.submit_release.set()

        code = proc.wait(timeout=30)
        self.assertEqual(code, 0)
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_double_sigterm_during_stalled_upload_force_exits_130(self):
        home, app = self._fresh_install("double-sigterm")
        coord = golden_path.start_coordinator(
            self.cfg, self.weights, self.shard, self.geometry, scenario="slow-submit", steps=golden_path.FAST_STEPS
        )
        self.addCleanup(coord.stop)
        self.addCleanup(coord.submit_release.set)
        proc, _lines = golden_path.spawn_installed_client(
            app,
            [
                "--headless",
                "--anon",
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
            env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"},
        )
        self.addCleanup(lambda: proc.poll() is None and proc.kill())

        self.assertTrue(coord.submit_started.wait(timeout=120), "upload never reached coordinator")
        proc.send_signal(signal.SIGTERM)
        # Wait longer than _join_upload's 0.5 s join slice so POSIX does not coalesce both SIGTERMs.
        time.sleep(0.8)
        proc.send_signal(signal.SIGTERM)
        code = proc.wait(timeout=10)
        self.assertEqual(code, 130)

    def test_sigkill_mid_training_and_clean_restart_recovery_in_same_install(self):
        home, app = self._fresh_install("sigkill-recover")
        auth = {
            "users": {"alice": {"password": "password123", "email": "a@e.com", "token": "tok_recover"}},
            "require_auth": True,
        }
        coord = golden_path.start_coordinator(self.cfg, self.weights, self.shard, self.geometry, steps=2000, auth=auth)
        self.addCleanup(coord.stop)
        env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "1"}

        rc_login, _ = golden_path.run_installed_client(
            app, ["--login", "--server", coord.url, "--user", "alice", "--password", "password123"], env_extra=env
        )
        self.assertEqual(rc_login, 0)

        proc, lines = golden_path.spawn_installed_client(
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
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        golden_path.wait_for_training(self, proc, lines, coord)
        proc.send_signal(signal.SIGKILL)
        kill_code = proc.wait(timeout=10)
        self.assertEqual(kill_code, -signal.SIGKILL)
        self.assertEqual(coord.submissions, [])

        # Relaunch in the exact same install directory against a short task on the same coordinator URL.
        coord.task["crossCheck"]["targetLocalSteps"] = golden_path.FAST_STEPS
        coord.task["taskId"] = "round_2_after_sigkill"
        rc_recover, rec_lines = golden_path.run_installed_client(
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
        self.assertEqual(rc_recover, 0, "\n".join(rec_lines[-30:]))
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])
        log_text = (app / "logs" / "client.log").read_text(encoding="utf-8")
        self.assertIn("[client] v", log_text)
        self.assertNotIn("tok_recover", log_text)


if __name__ == "__main__":
    unittest.main()
