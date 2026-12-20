"""A precision that is too slow for a full task is found early and declined afterwards.

The coordinator picks a pool's precision. A device can be many times slower at one of them
(ROCm: 7,000 tok/s at bf16, 300 tok/s at fp32), and a task at the slow one trained for the
whole pool time limit before it was thrown away.

    python -m pytest tests/test_client/core/test_precision_speed.py
"""
import inspect
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import torch  # noqa: F401  (client imports it)
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import client  # noqa: E402
from crowdgpt.client.core import config, throughput  # noqa: E402
from crowdgpt.client.training import round_autocast, rounds  # noqa: E402
from crowdgpt.client.transfer import client_headers  # noqa: E402

HEADER = "X-Client-Tokens-Per-Sec"
# The task from the report: 2,048 steps of 8 x 1,024 tokens. 40 min at 7,000 tok/s, 15 h at 300.
TASK_TOKENS = 2048 * 8 * 1024


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "throughput.json"
        patcher = mock.patch.object(throughput, "THROUGHPUT_FILE", self.path)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ)
        env.start(); self.addCleanup(env.stop)
        os.environ.pop("CROWDGPT_TASK_TIME_LIMIT_MIN", None)
        self.key = throughput._throughput_key()

    def record(self, mode, tok_s, seconds=600.0):
        return throughput._record_throughput(self.key, mode, int(tok_s * seconds), seconds)

    def mark(self, mode, need_s=54000, left_s=4500):
        throughput._mark_slow_precision(self.key, mode, need_s, left_s)


class DeadlineTest(_Base):
    ROUND = {"max_round_hours": 6.0, "round_elapsed_hours": 1.0}

    def test_pool_limit_counts_from_the_task(self):
        self.assertEqual(throughput._task_deadline(1000.0, 900.0, self.ROUND), 1000.0 + 75 * 60)

    def test_end_of_the_round_wins_when_it_is_earlier(self):
        rs = {"max_round_hours": 2.0, "round_elapsed_hours": 1.0}   # one hour left, 25 min of it kept for the upload
        self.assertEqual(throughput._task_deadline(1000.0, 900.0, rs), 900.0 + 3600 - config.UPLOAD_BUFFER_MIN * 60)

    def test_environment_overrides_the_limit(self):
        os.environ["CROWDGPT_TASK_TIME_LIMIT_MIN"] = "30"
        self.assertEqual(throughput._task_deadline(0.0, 0.0, self.ROUND), 1800.0)

    def test_zero_turns_the_check_off(self):
        os.environ["CROWDGPT_TASK_TIME_LIMIT_MIN"] = "0"
        self.assertIsNone(throughput._task_deadline(0.0, 0.0, self.ROUND))
        self.assertIsNone(throughput._too_slow(TASK_TOKENS, 1.0, None))

    def test_unreadable_value_keeps_the_default(self):
        os.environ["CROWDGPT_TASK_TIME_LIMIT_MIN"] = "soon"
        self.assertEqual(throughput._task_time_limit_s(), 75 * 60)

    def test_round_status_without_hours_keeps_the_pool_limit(self):
        for rs in ({}, None, {"max_round_hours": "?"}):
            self.assertEqual(throughput._task_deadline(0.0, 0.0, rs), 75 * 60)


class ProjectionTest(_Base):
    def test_fast_precision_fits(self):
        self.assertIsNone(throughput._too_slow(TASK_TOKENS, 7000.0, 4500.0, now=0.0))

    def test_slow_precision_does_not(self):
        need, left = throughput._too_slow(TASK_TOKENS, 300.0, 4500.0, now=0.0)
        self.assertAlmostEqual(need, TASK_TOKENS / 300.0)
        self.assertEqual(left, 4500.0)

    def test_time_already_spent_counts(self):
        tokens = 3000 * 4000                      # 50 min at 4,000 tok/s
        self.assertIsNone(throughput._too_slow(tokens, 4000.0, 4500.0, now=0.0))
        self.assertIsNotNone(throughput._too_slow(tokens, 4000.0, 4500.0, now=1800.0))

    def test_nothing_to_compare_is_not_slow(self):
        for tokens, rate in ((0, 300.0), (TASK_TOKENS, 0.0), (TASK_TOKENS, None), (TASK_TOKENS, float("nan")), ("x", 300.0)):
            self.assertIsNone(throughput._too_slow(tokens, rate, 4500.0, now=0.0), (tokens, rate))

    def test_task_precision(self):
        self.assertEqual(round_autocast.task_precision("CUDA", "fp32"), "fp32")
        self.assertEqual(round_autocast.task_precision("CPU", "bf16"), "bf16")
        self.assertEqual(round_autocast.task_precision("CPU", "any"), "fp32")
        self.assertEqual(round_autocast.task_precision("DIRECTML", None), "fp32")


class MarkTest(_Base):
    def test_unmarked_by_default(self):
        self.record("fp32", 300.0)
        self.assertIsNone(throughput._slow_precision("fp32", self.key))

    def test_mark_is_saved_next_to_the_rate(self):
        self.record("fp32", 300.0); self.mark("fp32")
        entry = json.loads(self.path.read_text())["devices"][self.key]["fp32"]
        self.assertEqual(entry["tok_s"], 300.0)
        self.assertEqual((entry["slow"]["need_s"], entry["slow"]["limit_s"]), (54000, 4500))
        self.assertIsNotNone(throughput._slow_precision("fp32", self.key))

    def test_other_precision_and_other_device_are_not_marked(self):
        self.record("fp32", 300.0); self.record("bf16", 7000.0); self.mark("fp32")
        self.assertIsNone(throughput._slow_precision("bf16", self.key))
        self.assertIsNone(throughput._slow_precision("fp32", "CPU|CPU"))

    def test_mark_expires(self):
        self.record("fp32", 300.0); self.mark("fp32")
        later = time.time() + throughput.SLOW_PRECISION_RETRY_S + 60
        self.assertIsNone(throughput._slow_precision("fp32", self.key, now=later))

    def test_next_measured_task_removes_the_mark(self):
        self.record("fp32", 300.0); self.mark("fp32")
        self.record("fp32", 3000.0)
        self.assertIsNone(throughput._slow_precision("fp32", self.key))

    def test_damaged_file_is_not_a_mark(self):
        self.path.write_text('{"devices": {"%s": {"fp32": {"slow": "yes"}}}}' % self.key)
        self.assertIsNone(throughput._slow_precision("fp32", self.key))
        self.path.write_text("not json")
        self.assertIsNone(throughput._slow_precision("fp32", self.key))


class DeclineTest(_Base):
    def test_never_measured_precision_is_not_declined(self):
        self.assertIsNone(throughput._declined_as_too_slow("fp32", TASK_TOKENS, 4500.0, self.key, now=0.0))

    def test_slow_rate_without_a_mark_is_not_declined(self):
        # Only a task that was really stopped marks a precision; a stored rate alone does not.
        self.record("fp32", 300.0)
        self.assertIsNone(throughput._declined_as_too_slow("fp32", TASK_TOKENS, 4500.0, self.key, now=0.0))

    def test_marked_precision_is_declined(self):
        self.record("fp32", 300.0); self.mark("fp32")
        need, left, rate = throughput._declined_as_too_slow("fp32", TASK_TOKENS, 4500.0, self.key, now=0.0)
        self.assertEqual((left, rate), (4500.0, 300.0))
        self.assertGreater(need, left)

    def test_marked_precision_still_takes_a_task_that_fits(self):
        self.record("fp32", 300.0); self.mark("fp32")
        self.assertIsNone(throughput._declined_as_too_slow("fp32", 300 * 1800, 4500.0, self.key, now=0.0))

    def test_the_other_precision_is_not_declined(self):
        self.record("fp32", 300.0); self.record("bf16", 7000.0); self.mark("fp32")
        self.assertIsNone(throughput._declined_as_too_slow("bf16", TASK_TOKENS, 4500.0, self.key, now=0.0))


class ReportedRateTest(_Base):
    def setUp(self):
        super().setUp()
        # A device that trains in bf16 by itself: one that trains in fp32 quotes its fp32 rate whatever the marks say.
        patcher = mock.patch.object(client_headers.accel, "_pick_autocast", return_value=(True, None))
        patcher.start(); self.addCleanup(patcher.stop)

    def test_device_that_trains_in_fp32_still_quotes_fp32(self):
        self.record("bf16", 7000.0); self.record("fp32", 300.0); self.mark("fp32")
        with mock.patch.object(client_headers.accel, "_pick_autocast", return_value=(False, None)):
            self.assertEqual(client_headers._hardware_headers().get(HEADER), "300")

    def test_marked_precision_is_not_quoted(self):
        self.record("bf16", 7000.0); self.record("fp32", 300.0)
        self.assertEqual(client_headers._hardware_headers().get(HEADER), "300")
        self.mark("fp32")
        self.assertEqual(client_headers._hardware_headers().get(HEADER), "7000")

    def test_per_precision_headers_keep_every_rate(self):
        self.record("bf16", 7000.0); self.record("fp32", 300.0); self.mark("fp32")
        headers = client_headers._hardware_headers()
        self.assertEqual(headers.get(HEADER + "-Fp32"), "300")
        self.assertEqual(headers.get(HEADER + "-Bf16"), "7000")

    def test_log_line_and_header_agree(self):
        self.record("bf16", 7000.0); self.record("fp32", 300.0); self.mark("fp32")
        self.assertEqual(throughput._reported_tokens_per_sec(), 7000.0)
        self.assertEqual(throughput._reported_rates(self.key), ({"bf16": 7000.0, "fp32": 300.0}, {"bf16": 7000.0}))

    def test_quoted_when_it_is_the_only_one(self):
        self.record("fp32", 300.0); self.mark("fp32")
        self.assertEqual(client_headers._hardware_headers().get(HEADER), "300")


class HandBackTest(unittest.TestCase):
    """A task this device is too slow for goes back to the coordinator before the pause."""

    def _run(self, released):
        hb = mock.Mock(tid="t1"); se = mock.Mock(); logs = []
        with mock.patch.object(rounds.transport, "_release_task_on_coordinator", return_value=released) as release:
            rounds._wait_after_slow_task("https://srv", {"A": "b"}, "t1", hb, se, lambda kind, text: logs.append(text))
        release.assert_called_once()
        self.assertEqual(release.call_args.args[:3], ("https://srv", {"A": "b"}, "t1"))
        self.assertIsNone(hb.tid)
        return se.wait.call_args.args[0], logs

    def test_short_pause_when_the_coordinator_took_it_back(self):
        wait, logs = self._run(True)
        self.assertEqual(wait, throughput.SLOW_RELEASED_WAIT_S)
        self.assertIn("30 s", logs[-1])

    def test_long_pause_when_it_did_not(self):
        wait, logs = self._run(False)
        self.assertEqual(wait, throughput.SLOW_DECLINE_WAIT_S)
        self.assertIn("5 min", logs[-1])


class RoundWiringTest(unittest.TestCase):
    """The round is one long function that needs a coordinator; what can be checked here is its order."""

    def setUp(self):
        self.src = inspect.getsource(rounds.run_single_round_wrapper)

    def test_declined_before_any_weight_is_downloaded(self):
        self.assertLess(self.src.index("_declined_as_too_slow("), self.src.index("fetch_weights_from_hf("))

    def test_stopped_task_is_measured_then_marked_and_never_uploaded(self):
        measured = self.src.index("_record_throughput(")
        marked = self.src.index("_mark_slow_precision(")
        stopped = self.src.index("[SPEED] stopping task")
        self.assertLess(measured, marked)       # the mark sits on the entry the measurement writes
        self.assertLess(marked, stopped)
        self.assertLess(stopped, self.src.index("delta_encode.encode("))

    def test_only_cohort_tasks_are_checked(self):
        self.assertIn("if cohort_mode else None", self.src[self.src.index("_task_deadline_t ="):][:120])


if __name__ == "__main__":
    unittest.main()
