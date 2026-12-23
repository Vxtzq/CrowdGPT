"""When low RAM pauses training: at once when almost nothing is left, after about two minutes when it is only low.

One reading below 2 GiB used to be enough, so a short dip stopped training until somebody pressed Start. On a Mac,
where the GPU shares the RAM and a round itself takes most of it, the 2 GiB were never free.

    python -m unittest discover -s tests -p test_ram_pause.py -v
"""

import os
import threading
import unittest
from unittest import mock

from support.stub_client import _Events, client

GIB = 1024**3


class RamPause(unittest.TestCase):
    def _readings_until_pause(self, *gib, platform="linux", env=None):
        """Feed the monitor one reading of free RAM after the other, then plenty. Returns how many it took to pause, or None."""
        seen = []
        done = threading.Event()

        def available():
            if len(seen) == len(gib):
                done.set()
                return 64 * GIB
            seen.append(gib[len(seen)])
            return int(seen[-1] * GIB)

        stop = threading.Event()
        environ = {k: v for k, v in os.environ.items() if not k.startswith("CROWDGPT_ACTIVITY_PAUSE")}
        with (
            mock.patch.dict(os.environ, {**environ, **(env or {})}, clear=True),
            mock.patch.object(client.autopause.sys, "platform", platform),
            mock.patch.object(client.offload_plan, "_available_training_ram", side_effect=available),
        ):
            monitor = client.autopause.UserActivityMonitor(stop, _Events())
            monitor.interval_s = 0.001
            monitor.cpu_busy_pct = 1000.0  # only the RAM counts here, not a busy test machine
            monitor.start()
            try:
                for _ in range(5000):
                    if stop.is_set() or done.wait(0.002):
                        break
                else:
                    self.fail("the monitor did not read the RAM")
            finally:
                monitor.stop()
                monitor._t.join(5)
        return len(seen) if stop.is_set() else None

    def test_a_short_dip_does_not_pause(self):
        self.assertIsNone(self._readings_until_pause(*[1.7] * 19))

    def test_a_dip_starts_counting_again_after_it_recovers(self):
        self.assertIsNone(self._readings_until_pause(*[1.7] * 15, 5.0, *[1.7] * 15))

    def test_two_minutes_of_low_ram_pause(self):
        self.assertEqual(self._readings_until_pause(*[1.7] * 40), 20)  # 20 readings, 6 s apart

    def test_almost_no_ram_left_pauses_at_once(self):
        self.assertEqual(self._readings_until_pause(0.4, 0.4), 1)
        self.assertEqual(self._readings_until_pause(1.7, 1.7, 0.4), 3)

    def test_a_mac_keeps_training_with_little_ram_left(self):
        self.assertIsNone(self._readings_until_pause(*[1.0] * 60, platform="darwin"))
        self.assertEqual(self._readings_until_pause(0.4, platform="darwin"), 1)

    def test_the_setting_still_decides(self):
        self.assertEqual(self._readings_until_pause(*[2.5] * 40, env={"CROWDGPT_ACTIVITY_PAUSE_RAM": "3"}), 20)
        self.assertEqual(
            self._readings_until_pause(*[1.0] * 40, env={"CROWDGPT_ACTIVITY_PAUSE_RAM": "1.5"}, platform="darwin"), 20
        )
        self.assertIsNone(self._readings_until_pause(*[0.4] * 40, env={"CROWDGPT_ACTIVITY_PAUSE_RAM": "0.3"}))


if __name__ == "__main__":
    unittest.main()
