"""Apple Silicon memory handling: budget, hard cap, cache release and heap trim.

Run:  python3 -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402

GIB = 1024**3


class MpsBudgetTest(unittest.TestCase):
    def _budget(self, total_gib, recommended_gib, env=None, avail_gib=None):
        avail = float(total_gib) if avail_gib is None else avail_gib
        with mock.patch.object(client.device_state, "train_backend", "MPS"), \
             mock.patch.object(client.subprocess, "check_output", return_value=str(total_gib * GIB).encode()), \
             mock.patch.object(torch.mps, "recommended_max_memory", return_value=int(recommended_gib * GIB)), \
             mock.patch.object(client.vram_budget, "_mps_available_gb", return_value=avail), \
             mock.patch.dict(client.os.environ, env or {}, clear=False), \
             mock.patch.dict(client.device_state.memory_config, {}, clear=False):
            client.vram_budget.auto_detect_vram_budget()
            return client.device_state.memory_config["ram_gb"]

    def test_budget_capped_by_metal_working_set(self):
        # 48 GB Mac: 75% share is 36 GB; Metal's working set (30 GB here) is lower and wins.
        self.assertAlmostEqual(self._budget(48, 30), round(30 - client.config.SAFETY_MARGIN_GB, 2))

    def test_budget_honours_uma_share(self):
        got = self._budget(48, 40, {"CROWDGPT_UMA_VRAM_SHARE": "0.5"})
        self.assertAlmostEqual(got, round(24 - client.config.SAFETY_MARGIN_GB, 2))

    def test_budget_scales_down_under_system_memory_pressure(self):
        # Clean 64 GB Mac (54 GB available): 54 * 0.90 = 48.6 > 48 GB static ceiling -> keeps full 47 GB.
        self.assertAlmostEqual(self._budget(64, 48, avail_gib=54.0), round(48 - client.config.SAFETY_MARGIN_GB, 2))
        # Busy 64 GB Mac (42 GB available): 42 * 0.90 = 37.8 GB -> 36.8 GB so planner increases checkpointing.
        self.assertAlmostEqual(self._budget(64, 48, avail_gib=42.0), round(42.0 * 0.90 - client.config.SAFETY_MARGIN_GB, 2))
        # When live available RAM cannot be queried, gracefully fall back to the static ceiling.
        with mock.patch.object(client.device_state, "train_backend", "MPS"), \
             mock.patch.object(client.subprocess, "check_output", return_value=str(64 * GIB).encode()), \
             mock.patch.object(torch.mps, "recommended_max_memory", return_value=48 * GIB), \
             mock.patch.object(client.vram_budget, "_mps_available_gb", return_value=None), \
             mock.patch.dict(client.device_state.memory_config, {}, clear=False):
            client.vram_budget.auto_detect_vram_budget()
            self.assertAlmostEqual(client.device_state.memory_config["ram_gb"], round(48 - client.config.SAFETY_MARGIN_GB, 2))

    def test_budget_avail_share_env_override_and_disable(self):
        # 0 disables the live-available cap and restores the static ceiling.
        got_off = self._budget(64, 48, {"CROWDGPT_MPS_AVAIL_SHARE": "0"}, avail_gib=30.0)
        self.assertAlmostEqual(got_off, round(48 - client.config.SAFETY_MARGIN_GB, 2))
        # Custom share applies directly.
        got_custom = self._budget(64, 48, {"CROWDGPT_MPS_AVAIL_SHARE": "0.8"}, avail_gib=40.0)
        self.assertAlmostEqual(got_custom, round(40.0 * 0.8 - client.config.SAFETY_MARGIN_GB, 2))

    def test_mps_available_gb_adds_back_own_driver_pool(self):
        fake_vm = mock.Mock(available=30 * GIB)
        with mock.patch("psutil.virtual_memory", return_value=fake_vm), \
             mock.patch.object(torch.mps, "driver_allocated_memory", return_value=2 * GIB, create=True):
            self.assertAlmostEqual(client.vram_budget._mps_available_gb(), 32.0, places=2)

    def test_mps_preflight_refreshes_budget_between_rounds(self):
        logs = []
        avail_values = iter([40.0, 40.1, 54.0])
        with mock.patch.object(client.device_state, "train_backend", "MPS"), \
             mock.patch.object(client.device_state, "train_device", torch.device("mps")), \
             mock.patch.object(client.accel, "_clear_accel_cache") as clear_cache, \
             mock.patch.object(client.subprocess, "check_output", return_value=str(64 * GIB).encode()), \
             mock.patch.object(torch.mps, "recommended_max_memory", return_value=48 * GIB), \
             mock.patch.object(client.vram_budget, "_mps_available_gb", side_effect=lambda: next(avail_values)), \
             mock.patch.dict(client.device_state.memory_config, {"ram_gb": 47.0, "auto_gb": 47.0}, clear=False):
            # Memory tightened -> budget drops 47.0 -> 35.0 and logs update.
            self.assertTrue(client.backend_setup._gpu_preflight(0.0, mock.Mock(is_set=lambda: False), lambda *a: logs.append(a)))
            self.assertAlmostEqual(client.device_state.memory_config["ram_gb"], 35.0, places=2)
            self.assertEqual(len(logs), 1)
            self.assertIn("Placement budget updated", logs[0][1])

            # Tiny jitter (40.0 -> 40.1 = +0.09 GB < 0.25 GB) updates silently without log spam.
            self.assertTrue(client.backend_setup._gpu_preflight(0.0, mock.Mock(is_set=lambda: False), lambda *a: logs.append(a)))
            self.assertEqual(len(logs), 1)

            # Apps closed -> budget recovers back to 47.0 (respecting user cap if set; 0.0 = Auto).
            self.assertTrue(client.backend_setup._gpu_preflight(0.0, mock.Mock(is_set=lambda: False), lambda *a: logs.append(a)))
            self.assertAlmostEqual(client.device_state.memory_config["ram_gb"], 47.0, places=2)
            self.assertEqual(len(logs), 2)
            self.assertEqual(clear_cache.call_count, 3)


class MpsCapTest(unittest.TestCase):
    def test_cap_sets_fraction_to_working_set(self):
        with mock.patch.object(torch.mps, "set_per_process_memory_fraction") as setf, \
             mock.patch.object(torch.mps, "recommended_max_memory", return_value=30 * GIB):
            cap = client.vram_budget.install_hard_vram_cap(torch.device("mps"))
        setf.assert_called_once_with(1.0)
        self.assertEqual(cap, 30.0)

    def test_cpu_has_no_cap(self):
        self.assertIsNone(client.vram_budget.install_hard_vram_cap(torch.device("cpu")))


class CacheReleaseTest(unittest.TestCase):
    def test_clear_cache_empties_mps_pool(self):
        with mock.patch.object(torch.mps, "empty_cache") as empty:
            client.accel._clear_accel_cache(torch.device("mps"))
        empty.assert_called_once_with()

    def test_trim_heap_does_not_raise(self):
        client.heap._trim_heap()


if __name__ == "__main__":
    unittest.main()
