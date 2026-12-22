"""Next-token readouts and coordinator reports stay separate from the training objective."""
import unittest
from unittest import mock

from support.stub_client import client


class NextTokenCEReadout(unittest.TestCase):
    def test_only_complete_windows_get_a_mean(self):
        metric = client.loss_summary.NextTokenCE()
        self.assertEqual(metric.fields(0), {})
        metric.add(6.0)
        metric.add(8.0)
        self.assertEqual(metric.fields(2), {"next_token_ce": 7.0})
        metric.add(None)
        metric.add(float("nan"))
        self.assertEqual(metric.fields(4), {})
        self.assertIsNone(metric.mean(20))  # resumed with missing earlier steps

    def test_submission_uses_ce_for_all_fields_even_after_resume(self):
        metric = client.loss_summary.NextTokenCE()
        self.assertEqual(metric.submission(9.5, 10.0, 0.5, 2),
                         (9.5, {"lastLoss": 10.0, "lossStd": 0.5, "lossSamples": 2}))
        metric.add(6.0)
        restored = client.loss_summary.NextTokenCE(metric.state())
        restored.add(8.0)
        restored.add(float("inf"))
        self.assertEqual(restored.submission(9.5, 10.0, 0.5, 20),
                         (7.0, {"lastLoss": 8.0, "lossStd": 1.0, "lossSamples": 2}))

    def test_headless_log_displays_both_or_just_the_original_loss(self):
        with mock.patch.object(client.headless.log, "info") as info:
            emit = client.headless._headless_emit()
            emit("stats", {"loss": 9.5, "next_token_ce": 7.25})
            self.assertIn("loss=9.5000 next_token_ce=7.2500", info.call_args.args[0])
            emit("cal_stats", {"loss": 9.5})
            self.assertTrue(info.call_args.args[0].endswith("loss=9.5000"))

    def test_terminal_history_keeps_total_loss_and_clears_missing_ce(self):
        with mock.patch.object(client.richlib, "_RICH_OK", True):
            dashboard = client.tui.TerminalDashboard(console=mock.Mock())
        dashboard.handle_event("cal_stats", {"loss": 9.5, "next_token_ce": 7.25})
        self.assertEqual(dashboard.snapshot()["next_token_ce"], 7.25)
        dashboard.handle_event("stats", {"loss": 9.0})
        self.assertIsNone(dashboard.snapshot()["next_token_ce"])
        self.assertEqual(dashboard.snapshot()["losses"], [9.5, 9.0])
