"""The last line of a run says "by user" only when the user stopped it, and the overview keeps the reason of a pause.

The activity monitor pauses training by itself when free RAM is low or another program is busy. The log then read
"Paused: RAM low ..." followed by "Training stopped by user.", and the overview's activity list kept only the second.

    python -m unittest discover -s tests -p test_stop_reason.py -v
"""

import threading
import unittest
from unittest import mock

from support.stub_client import SERVER, _Events, client

crowd_dash = client.dash

BY_USER = "👋 Training stopped by user."
STOPPED = "👋 Training stopped."


class StopReason(unittest.TestCase):
    def setUp(self):
        api = self.api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = self.events = _Events()
        api.stop_event = threading.Event()
        api.stop_after_current_event = threading.Event()
        api.auth_token = "tok"
        api.server_url = SERVER
        api.max_rounds = 0
        api.selected_backend = "cpu"
        api.vram_gb = 0.0
        api._hw_changed = False
        api._activity_monitor = None
        api._check_updates_between_rounds = mock.MagicMock()
        for p in (
            mock.patch.multiple(
                client.backend_setup, _do_backend_setup=mock.DEFAULT, _gpu_preflight=mock.MagicMock(return_value=True)
            ),
            mock.patch.multiple(client.vram_budget, apply_vram_override=mock.DEFAULT),
            mock.patch.multiple(client.tokenizer, start_tokenizer_loader=mock.DEFAULT),
            mock.patch.object(client.time, "sleep"),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _run(self, during_round):
        with mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=lambda *a, **k: during_round()):
            self.api._rs()
        return self.events.logs()

    def _pause_by_monitor(self):
        # _rs retries exceptions and sleep is mocked. Bound the test even if setup fails.
        self.api.max_rounds = 1
        monitor = self.api._activity_monitor = client.autopause.UserActivityMonitor(self.api.stop_event, self.events)
        monitor.interval_s = 0.01
        monitor.ram_floor_gb = 2.0
        # Trigger on the first sample (the VRAM baseline), with CPU pauses disabled.
        monitor.samples_needed = 1
        monitor.cpu_busy_pct = 100.0
        self.addCleanup(monitor.stop)
        with (
            mock.patch.object(client.offload_plan, "_available_training_ram", return_value=int(1.7 * 1024**3)),
            mock.patch.object(client.kernels, "_MX250_ATTN_DEVICE", None),
        ):
            monitor.start()
            self.assertTrue(self.api.stop_event.wait(5))
            for _ in range(500):  # it sets the event first and logs the reason right after
                if "stopped" in self.events.names():
                    break
                monitor._t.join(0.01)

    def test_a_pause_for_low_ram_is_not_blamed_on_the_user(self):
        logs = self._run(self._pause_by_monitor)
        self.assertIn("🛑 Paused: RAM low: 1.7 GiB available. Press Start after freeing resources.", logs)
        self.assertEqual(logs[-1], STOPPED)
        self.assertNotIn(BY_USER, logs)

    def test_the_stop_button_is_the_user(self):
        self.assertEqual(self._run(self.api.stop)[-1], BY_USER)

    def test_stop_after_the_current_task_is_the_user(self):
        self.assertEqual(self._run(self.api.stop_after_current_event.set)[-1], BY_USER)

    def test_the_round_limit_is_not_the_user(self):
        self.api.max_rounds = 1
        logs = self._run(lambda: None)
        self.assertIn("Reached 1 rounds.", logs)
        self.assertEqual(logs[-1], STOPPED)

    def test_the_overview_keeps_the_reason_of_a_pause(self):
        logs = self._run(self._pause_by_monitor)
        items = [
            {"ts": 1000 + i, "kind": "log", "k": crowd_dash.classify_log(l), "text": l}
            for i, l in enumerate(logs)
            if crowd_dash.classify_log(l)
        ]
        shown = [r["a"] for r in crowd_dash.build_activity(items, now=2000)]
        self.assertTrue(any("RAM low: 1.7 GiB" in a for a in shown), shown)


if __name__ == "__main__":
    unittest.main()
