"""UserActivityMonitor queries VRAM on the configured CUDA/ROCm training GPU (device_state.train_device).

python -m unittest discover -s tests -p test_autopause_device.py -v
"""

import os
import threading
import types
import unittest
from unittest import mock

from support.stub_client import _Events, client

GIB = 1024**3


def _fake_torch(**cuda_attrs):
    """Private torch stub so tests never mutate the shared client.torch.cuda MagicMock."""
    defaults = {"is_available": lambda: True, "current_device": lambda: 0}
    defaults.update(cuda_attrs)
    return types.SimpleNamespace(cuda=types.SimpleNamespace(**defaults))


def _clean_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("CROWDGPT_ACTIVITY_PAUSE")}


class AutopauseDeviceIndexTests(unittest.TestCase):
    def test_current_accel_index_uses_device_state_train_device(self):
        fake = _fake_torch(current_device=lambda: 0)
        with (
            mock.patch.object(client.autopause, "torch", fake),
            mock.patch.object(client.device_state, "train_device", types.SimpleNamespace(type="cuda", index=2)),
        ):
            self.assertEqual(client.autopause._current_accel_index(), 2)

    def test_current_accel_index_preserves_zero_index(self):
        fake = _fake_torch(current_device=lambda: 3)
        with (
            mock.patch.object(client.autopause, "torch", fake),
            mock.patch.object(client.device_state, "train_device", types.SimpleNamespace(type="cuda", index=0)),
        ):
            self.assertEqual(client.autopause._current_accel_index(), 0)

    def test_current_accel_index_falls_back_when_device_non_cuda_or_index_unset(self):
        fake = _fake_torch(current_device=lambda: 1)
        for dev in (
            None,
            types.SimpleNamespace(type="cuda", index=None),
            types.SimpleNamespace(type="xpu", index=2),
            types.SimpleNamespace(type="privateuseone", index=2),
            "cuda:2",
        ):
            with (
                self.subTest(dev=dev),
                mock.patch.object(client.autopause, "torch", fake),
                mock.patch.object(client.device_state, "train_device", dev),
            ):
                self.assertEqual(client.autopause._current_accel_index(), 1)

        def broken_current_device():
            raise RuntimeError("no cuda")

        with (
            mock.patch.object(client.autopause, "torch", _fake_torch(current_device=broken_current_device)),
            mock.patch.object(client.device_state, "train_device", None),
        ):
            self.assertEqual(client.autopause._current_accel_index(), 0)

    def test_detect_queries_vram_on_selected_training_gpu(self):
        vram_free = {0: 20 * GIB, 2: 20 * GIB}
        seen_mem_info = []
        seen_reserved = []

        def fake_mem_get_info(idx):
            seen_mem_info.append(idx)
            return vram_free[idx], 24 * GIB

        def fake_memory_reserved(idx):
            seen_reserved.append(idx)
            return 2 * GIB

        fake = _fake_torch(
            is_available=lambda: True,
            current_device=lambda: 0,
            mem_get_info=fake_mem_get_info,
            memory_reserved=fake_memory_reserved,
        )
        with (
            mock.patch.dict(os.environ, _clean_env(), clear=True),
            mock.patch.object(client.autopause, "torch", fake),
            mock.patch.multiple(
                client.device_state, train_backend="CUDA", train_device=types.SimpleNamespace(type="cuda", index=2)
            ),
            mock.patch.object(client.offload_plan, "_available_training_ram", return_value=64 * GIB),
        ):
            monitor = client.autopause.UserActivityMonitor(threading.Event(), _Events())
            monitor.cpu_busy_pct = 1000.0
            self.assertEqual(monitor._detect(), ([], False))

            vram_free[2] = 10 * GIB  # another app takes +10 GiB on GPU 2
            reasons, ram_critical = monitor._detect()

        self.assertFalse(ram_critical)
        self.assertTrue(any("VRAM taken by another app" in r for r in reasons), reasons)
        self.assertEqual(seen_mem_info, [2, 2])
        self.assertEqual(seen_reserved, [2, 2])

    def test_detect_skips_cuda_vram_polling_for_non_cuda_backends_and_devices(self):
        called = []
        fake = _fake_torch(
            is_available=lambda: True,
            current_device=lambda: 0,
            mem_get_info=lambda idx: called.append(("mem", idx)) or (20 * GIB, 24 * GIB),
            memory_reserved=lambda idx: called.append(("res", idx)) or 0,
        )
        cases = [
            ("XPU", types.SimpleNamespace(type="xpu", index=1)),
            ("DIRECTML", types.SimpleNamespace(type="privateuseone", index=1)),
            ("CPU", types.SimpleNamespace(type="cpu", index=None)),
            ("BURN-CUDA", None),
        ]
        for backend, dev in cases:
            with (
                self.subTest(backend=backend, dev=dev),
                mock.patch.dict(os.environ, _clean_env(), clear=True),
                mock.patch.object(client.autopause, "torch", fake),
                mock.patch.multiple(client.device_state, train_backend=backend, train_device=dev),
                mock.patch.object(client.offload_plan, "_available_training_ram", return_value=64 * GIB),
            ):
                monitor = client.autopause.UserActivityMonitor(threading.Event(), _Events())
                monitor.cpu_busy_pct = 1000.0
                self.assertEqual(monitor._detect(), ([], False))
        self.assertEqual(called, [])

    def test_detect_resets_vram_baseline_when_training_gpu_changes(self):
        # GPU 0 has only 1 GiB of non-PyTorch VRAM; GPU 2 already has 12 GiB (desktop/browser).
        # Switching from GPU 0 (or initial None) to GPU 2 must re-seed _vram_base, not false-pause.
        vram_free = {0: 23 * GIB, 2: 12 * GIB}
        seen = []
        fake = _fake_torch(
            is_available=lambda: True,
            current_device=lambda: 0,
            mem_get_info=lambda idx: seen.append(idx) or (vram_free[idx], 24 * GIB),
            memory_reserved=lambda idx: 0,
        )
        with (
            mock.patch.dict(os.environ, _clean_env(), clear=True),
            mock.patch.object(client.autopause, "torch", fake),
            mock.patch.object(client.offload_plan, "_available_training_ram", return_value=64 * GIB),
        ):
            monitor = client.autopause.UserActivityMonitor(threading.Event(), _Events())
            monitor.cpu_busy_pct = 1000.0

            with mock.patch.multiple(client.device_state, train_backend=None, train_device=None):
                self.assertEqual(monitor._detect(), ([], False))

            with mock.patch.multiple(
                client.device_state, train_backend="ROCM", train_device=types.SimpleNamespace(type="cuda", index=2)
            ):
                self.assertEqual(monitor._detect(), ([], False))
                vram_free[2] = 2 * GIB  # +10 GiB real growth on GPU 2 after re-baseline
                reasons, ram_critical = monitor._detect()

        self.assertFalse(ram_critical)
        self.assertTrue(any("VRAM taken by another app" in r for r in reasons), reasons)
        self.assertEqual(seen, [0, 2, 2])


if __name__ == "__main__":
    unittest.main()
