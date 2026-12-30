"""The activity monitor stops when the run does: a monitor that outlives its run pauses an idle client and wedges Start.

The round loop leaves the stop event clear when the run ends by "stop after current task" or the round cap,
and nothing used to stop the monitor on those exits. It kept sampling the idle machine, so opening an image
generator then logged "Paused: VRAM taken by another app ... Press Start after freeing resources." although
nothing was training, and the "stopped" event it emitted left the dashboard in its stopping state with no
run left to send the "status idle" that unlocks the Start button: every click did nothing until the app
was restarted.

    python -m unittest discover -s tests -p test_monitor_lifetime.py -v
"""
import threading
import unittest
from unittest import mock

from support.stub_client import SERVER, _Events, client


class MonitorLifetime(unittest.TestCase):
    def setUp(self):
        api = self.api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = self.events = _Events()
        api.stop_event = threading.Event(); api.stop_after_current_event = threading.Event()
        api.auth_token = "tok"; api.server_url = SERVER; api.max_rounds = 0
        api.selected_backend = "cpu"; api.vram_gb = 0.0; api._hw_changed = False
        api._activity_monitor = None
        api._check_updates_between_rounds = mock.MagicMock()
        for p in (mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT, _gpu_preflight=mock.MagicMock(return_value=True)),
                  mock.patch.multiple(client.vram_budget, apply_vram_override=mock.DEFAULT),
                  mock.patch.multiple(client.tokenizer, start_tokenizer_loader=mock.DEFAULT),
                  mock.patch.object(client.time, "sleep")):
            p.start(); self.addCleanup(p.stop)

    def _monitor(self):
        # not start()ed unless the test needs a live thread: these tests are about the monitor's lifetime
        monitor = client.autopause.UserActivityMonitor(self.api.stop_event, self.events)
        self.api._activity_monitor = monitor
        return monitor

    def _run(self, during_round):
        with mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=lambda *a, **k: during_round()):
            self.api._rs()

    def test_the_round_cap_exit_stops_the_monitor(self):
        monitor = self._monitor()
        self.api.max_rounds = 1
        self._run(lambda: None)                               # ends on the cap: stop_event stays clear
        self.assertTrue(monitor._stop.is_set())
        self.assertIsNone(self.api._activity_monitor)
        self.assertEqual([line for line in self.events.logs() if "Paused" in line], [])

    def test_the_stop_after_current_exit_stops_the_monitor(self):
        monitor = self._monitor()
        self._run(self.api.stop_after_current_event.set)      # the reported path: the task ends with stop_event clear
        self.assertTrue(monitor._stop.is_set())
        self.assertIsNone(self.api._activity_monitor)
        self.assertEqual([line for line in self.events.logs() if "Paused" in line], [])

    def test_the_monitor_thread_exits_with_the_run(self):
        monitor = self._monitor()
        monitor.interval_s = 0.01
        monitor.cpu_busy_pct = 100.0                          # no CPU pauses while this ticks
        monitor.start()
        self.api.max_rounds = 1
        self._run(lambda: None)
        monitor._t.join(2.0)
        self.assertFalse(monitor._t.is_alive(), "the monitor outlived the run")


if __name__ == "__main__":
    unittest.main()
