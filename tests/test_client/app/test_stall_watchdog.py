"""Tests for the GIL-safe stall watchdog and opt-in faulthandler mode.

Reuses the stubbed client import from tests/support/stub_client.py: no torch, no GUI, no network.
"""

import faulthandler
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parents[2])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from support.stub_client import client

stall_watchdog = client.stall_watchdog


_VALID_LINE_RE = re.compile(
    r"^(?:"
    r"Stall \(\d+\.\d{2}s at \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\)!"
    r"|"
    + re.escape(stall_watchdog._POST_STALL_NOTE)
    + r"|Thread 0x[0-9a-f]{16}(?: \[[^\]]+\])? \(most recent call first\):"
    r'|  File ".*", line \d+ in .+'
    r"|  \.\.\."
    r")$"
)


class WatchdogModeTest(unittest.TestCase):
    def test_mode_resolution(self):
        cases = [
            (None, "python"),
            ("", "python"),
            ("1", "python"),
            ("python", "python"),
            ("safe", "python"),
            ("0", "off"),
            ("off", "off"),
            (" FALSE ", "off"),
            ("none", "off"),
            ("no", "off"),
            ("faulthandler", "faulthandler"),
            ("  FAULTHANDLER ", "faulthandler"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                env = dict(os.environ)
                if raw is None:
                    env.pop("CROWDGPT_STALL_TRACE", None)
                else:
                    env["CROWDGPT_STALL_TRACE"] = raw
                with mock.patch.dict(os.environ, env, clear=True):
                    self.assertEqual(stall_watchdog._watchdog_mode(), expected)


class StallWatchdogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="crowdgpt-stall-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        p = mock.patch.object(stall_watchdog.storage, "_state_dir", return_value=self.tmp)
        p.start()
        self.addCleanup(p.stop)

    def _clean_env(self, value=None):
        env = dict(os.environ)
        if value is None:
            env.pop("CROWDGPT_STALL_TRACE", None)
        else:
            env["CROWDGPT_STALL_TRACE"] = value
        return mock.patch.dict(os.environ, env, clear=True)

    def test_disabled_creates_no_log_or_thread(self):
        with self._clean_env("0"):
            th = stall_watchdog._start_stall_watchdog(limit_s=0.01, interval_s=0.01)
        self.assertIsNone(th)
        self.assertFalse((self.tmp / "stall_trace.log").exists())

    def test_default_mode_never_calls_faulthandler(self):
        stop = threading.Event()
        with self._clean_env(None), mock.patch.object(faulthandler, "dump_traceback_later") as dump_mock:
            th = stall_watchdog._start_stall_watchdog(limit_s=0.005, interval_s=0.01, stop_event=stop)
            self.assertIsNotNone(th)
            try:
                deadline = time.monotonic() + 2.0
                log_file = self.tmp / "stall_trace.log"
                while time.monotonic() < deadline and (not log_file.exists() or log_file.stat().st_size == 0):
                    time.sleep(0.01)
            finally:
                stop.set()
                th.join(timeout=2.0)
        dump_mock.assert_not_called()
        content = (self.tmp / "stall_trace.log").read_text(encoding="utf-8")
        lines = content.splitlines()
        self.assertIn("Stall (", content)
        self.assertEqual(lines[1], stall_watchdog._POST_STALL_NOTE)
        self.assertIn("Thread 0x", content)
        self.assertIn("[stall-watchdog]", content)

    def test_no_dump_when_gap_below_limit(self):
        stop = threading.Event()
        with self._clean_env("1"):
            th = stall_watchdog._start_stall_watchdog(limit_s=60.0, interval_s=0.01, stop_event=stop)
            self.assertIsNotNone(th)
            try:
                time.sleep(0.06)
            finally:
                stop.set()
                th.join(timeout=2.0)
        self.assertEqual((self.tmp / "stall_trace.log").read_text(encoding="utf-8"), "")

    def test_opt_in_faulthandler_mode_arms_and_cancels(self):
        stop = threading.Event()
        armed = threading.Event()

        def fake_dump(limit_s, repeat=False, file=None):
            armed.set()

        with (
            self._clean_env("faulthandler"),
            mock.patch.object(faulthandler, "dump_traceback_later", side_effect=fake_dump) as dump_mock,
            mock.patch.object(faulthandler, "cancel_dump_traceback_later") as cancel_mock,
        ):
            th = stall_watchdog._start_stall_watchdog(limit_s=5.0, interval_s=0.02, stop_event=stop)
            self.assertIsNotNone(th)
            try:
                self.assertTrue(armed.wait(2.0), "faulthandler watchdog never armed")
            finally:
                stop.set()
                th.join(timeout=2.0)
        self.assertGreaterEqual(dump_mock.call_count, 1)
        args, kwargs = dump_mock.call_args
        self.assertEqual(args, (5.0,))
        self.assertIs(kwargs["repeat"], False)
        self.assertIsNotNone(kwargs["file"])
        cancel_mock.assert_called_once()

    def test_frame_depth_is_capped(self):
        def recurse(n):
            if n > 0:
                return recurse(n - 1)
            return stall_watchdog._format_python_stacks(9.5)

        text = recurse(stall_watchdog._MAX_FRAMES + 20)
        self.assertIn("  ...\n", text)
        for line in text.splitlines():
            if line:
                self.assertRegex(line, _VALID_LINE_RE)

    def test_concurrent_thread_churn_never_crashes_or_truncates(self):
        """Regression test for the faulthandler race: rapid frame push/pop and thread
        creation/exit while the watchdog repeatedly dumps stacks must neither crash,
        freeze, nor write truncated lines."""
        old_interval = sys.getswitchinterval()
        stop = threading.Event()
        workers = []

        def work(depth):
            if depth > 0:
                return work(depth - 1) + 1
            return sum(range(10))

        def worker():
            while not stop.is_set():
                work(30)

        def spawner():
            while not stop.is_set():
                batch = [threading.Thread(target=work, args=(15,), daemon=True) for _ in range(3)]
                for t in batch:
                    t.start()
                for t in batch:
                    t.join()

        try:
            sys.setswitchinterval(0.0005)
            for _ in range(6):
                t = threading.Thread(target=worker, daemon=True)
                t.start()
                workers.append(t)
            sp = threading.Thread(target=spawner, daemon=True)
            sp.start()
            workers.append(sp)

            with self._clean_env(None):
                wd = stall_watchdog._start_stall_watchdog(limit_s=0.001, interval_s=0.005, stop_event=stop)
                self.assertIsNotNone(wd)
                time.sleep(0.5)
                stop.set()
                wd.join(timeout=5.0)
                self.assertFalse(wd.is_alive(), "stall-watchdog thread failed to stop cleanly")
        finally:
            stop.set()
            sys.setswitchinterval(old_interval)
            for t in workers:
                t.join(timeout=5.0)

        content = (self.tmp / "stall_trace.log").read_text(encoding="utf-8")
        stalls = [line for line in content.splitlines() if line.startswith("Stall (")]
        self.assertGreaterEqual(len(stalls), 5, "expected multiple stack dumps during stress run")
        for line in content.splitlines():
            if line:
                self.assertRegex(line, _VALID_LINE_RE, f"truncated or malformed line: {line!r}")


if __name__ == "__main__":
    unittest.main()
