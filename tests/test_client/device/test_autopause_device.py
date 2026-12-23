"""UserActivityMonitor queries VRAM on the configured CUDA/ROCm training GPU (device_state.train_device).

python -m unittest discover -s tests -p test_autopause_device.py -v
"""

import os
import sys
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


class AutopauseCpuPercentTests(unittest.TestCase):
    def _fake_psutil(self, total_samples, own_samples, cpu_count=8):
        total_iter = iter(total_samples)
        own_iter = iter(own_samples)
        calls = {"total": 0, "own": 0}

        class _FakeProc:
            def cpu_percent(self, interval=None):
                calls["own"] += 1
                return next(own_iter)

        def _total(interval=None):
            calls["total"] += 1
            return next(total_iter)

        mod = types.SimpleNamespace(
            Process=lambda: _FakeProc(),
            cpu_percent=_total,
            cpu_count=lambda: cpu_count,
        )
        return mod, calls

    def test_detect_scales_process_cpu_percent_without_100x_inflation(self):
        # 8-core host: 99% total CPU while our process uses 0.8 cores (80% in psutil.Process units = 10% of host).
        # Previously `* 100.0` inflated 10% into 1000%, silently disabling CPU autopause.
        fake_psutil, calls = self._fake_psutil(
            total_samples=[0.0, 99.0],
            own_samples=[0.0, 80.0],
            cpu_count=8,
        )
        with (
            mock.patch.dict(os.environ, _clean_env(), clear=True),
            mock.patch.dict(sys.modules, {"psutil": fake_psutil}),
            mock.patch.object(client.autopause, "torch", _fake_torch(is_available=lambda: False)),
            mock.patch.object(client.offload_plan, "_available_training_ram", return_value=64 * GIB),
        ):
            monitor = client.autopause.UserActivityMonitor(threading.Event(), _Events())
            self.assertEqual(calls, {"total": 1, "own": 1})  # both baselines primed in __init__
            reasons, ram_critical = monitor._detect()

        self.assertFalse(ram_critical)
        self.assertEqual(reasons, ["CPU busy: 99% total vs 10% ours"])

    def test_detect_does_not_pause_when_client_is_main_cpu_consumer(self):
        # 8-core host: 99% total CPU, our process uses 6 cores (600% in psutil.Process units = 75% of host).
        fake_psutil, _ = self._fake_psutil(
            total_samples=[0.0, 99.0],
            own_samples=[0.0, 600.0],
            cpu_count=8,
        )
        with (
            mock.patch.dict(os.environ, _clean_env(), clear=True),
            mock.patch.dict(sys.modules, {"psutil": fake_psutil}),
            mock.patch.object(client.autopause, "torch", _fake_torch(is_available=lambda: False)),
            mock.patch.object(client.offload_plan, "_available_training_ram", return_value=64 * GIB),
        ):
            monitor = client.autopause.UserActivityMonitor(threading.Event(), _Events())
            self.assertEqual(monitor._detect(), ([], False))

    def test_detect_samples_process_on_quiet_ticks_and_handles_none_cpu_count(self):
        fake_psutil, calls = self._fake_psutil(
            total_samples=[0.0, 20.0, 99.0],
            own_samples=[0.0, 15.0, 10.0],
            cpu_count=None,
        )
        with (
            mock.patch.dict(os.environ, _clean_env(), clear=True),
            mock.patch.dict(sys.modules, {"psutil": fake_psutil}),
            mock.patch.object(client.autopause, "torch", _fake_torch(is_available=lambda: False)),
            mock.patch.object(client.offload_plan, "_available_training_ram", return_value=64 * GIB),
        ):
            monitor = client.autopause.UserActivityMonitor(threading.Event(), _Events())
            self.assertEqual(monitor._detect(), ([], False))
            self.assertEqual(calls, {"total": 2, "own": 2})  # quiet tick still sampled process CPU
            reasons, ram_critical = monitor._detect()

        self.assertFalse(ram_critical)
        self.assertEqual(reasons, ["CPU busy: 99% total vs 10% ours"])

    def _fake_psutil_tree(self, total_samples, own_samples, children_snapshots, cpu_count=8):
        """Simulate psutil where children(recursive=True) returns fresh Process objects each call."""
        total_iter = iter(total_samples)
        own_iter = iter(own_samples)
        snap_iter = iter(children_snapshots)
        recursive_flags = []

        class _FakeProc:
            def cpu_percent(self, interval=None):
                return next(own_iter)

            def children(self, recursive=False):
                recursive_flags.append(recursive)
                snap = next(snap_iter)
                if isinstance(snap, Exception):
                    raise snap
                return snap

        mod = types.SimpleNamespace(
            Process=lambda: _FakeProc(),
            cpu_percent=lambda interval=None: next(total_iter),
            cpu_count=lambda: cpu_count,
        )
        return mod, recursive_flags

    @staticmethod
    def _fake_child(pid, create_time, samples, *, fail_create_time=False):
        sample_iter = iter(samples)
        calls = []

        class _Child:
            def __init__(self):
                self.pid = pid
                self.calls = calls

            def create_time(self):
                if fail_create_time:
                    raise ProcessLookupError("exited before create_time")
                return create_time

            def cpu_percent(self, interval=None):
                calls.append(interval)
                val = next(sample_iter)
                if isinstance(val, Exception):
                    raise val
                return val

        return _Child()

    def test_detect_counts_cached_child_process_cpu_across_ticks(self):
        # Like crowdgpt-burn: child starts after __init__, and children(recursive=True) returns
        # a brand-new Process handle each tick. The monitor must reuse the primed handle from tick 1
        # so tick 2 measures the child's real CPU instead of seeing 0% from a fresh handle.
        burn_first = self._fake_child(4242, 1000.0, [0.0, 600.0])
        burn_duplicate_fresh = self._fake_child(4242, 1000.0, [])
        fake_psutil, recursive_flags = self._fake_psutil_tree(
            total_samples=[0.0, 40.0, 99.0],
            own_samples=[0.0, 5.0, 5.0],
            children_snapshots=[
                [],  # __init__: no child yet
                [burn_first],  # tick 1 (quiet): burn spawned -> primed and cached
                [burn_duplicate_fresh],  # tick 2 (99% total): cached handle reports 600% (75% of 8 cores)
            ],
            cpu_count=8,
        )
        with (
            mock.patch.dict(os.environ, _clean_env(), clear=True),
            mock.patch.dict(sys.modules, {"psutil": fake_psutil}),
            mock.patch.object(client.autopause, "torch", _fake_torch(is_available=lambda: False)),
            mock.patch.object(client.offload_plan, "_available_training_ram", return_value=64 * GIB),
        ):
            monitor = client.autopause.UserActivityMonitor(threading.Event(), _Events())
            self.assertEqual(monitor._detect(), ([], False))
            self.assertEqual(burn_first.calls, [None])
            self.assertEqual(monitor._detect(), ([], False))

        self.assertEqual(burn_first.calls, [None, None])
        self.assertEqual(burn_duplicate_fresh.calls, [])
        self.assertEqual(recursive_flags, [True, True, True])

    def test_detect_primes_existing_children_in_init_and_handles_pid_reuse_and_exit(self):
        # Child already running during __init__ is primed immediately, so the very first _detect()
        # counts its CPU. When it exits and another process reuses the PID with a new create_time,
        # the old handle is dropped and the new one is primed before counting.
        old_child = self._fake_child(77, 100.0, [0.0, 560.0])
        old_fresh = self._fake_child(77, 100.0, [])
        reused_pid = self._fake_child(77, 200.0, [999.0, 560.0])  # priming value must not be counted
        reused_fresh = self._fake_child(77, 200.0, [])
        fake_psutil, _ = self._fake_psutil_tree(
            total_samples=[0.0, 99.0, 99.0, 99.0, 99.0],
            own_samples=[0.0, 40.0, 40.0, 40.0, 40.0],
            children_snapshots=[
                [old_child],  # __init__: prime old_child
                [old_fresh, old_fresh],  # tick 1: duplicate entry sampled once -> (40+560)/8 = 75%
                [reused_pid],  # tick 2: PID reused (new create_time) -> primed only, 40/8 = 5%
                [reused_fresh],  # tick 3: cached reused_pid counts 560% -> (40+560)/8 = 75%
                [],  # tick 4: child exited -> cache pruned, 40/8 = 5%
            ],
            cpu_count=8,
        )
        with (
            mock.patch.dict(os.environ, _clean_env(), clear=True),
            mock.patch.dict(sys.modules, {"psutil": fake_psutil}),
            mock.patch.object(client.autopause, "torch", _fake_torch(is_available=lambda: False)),
            mock.patch.object(client.offload_plan, "_available_training_ram", return_value=64 * GIB),
        ):
            monitor = client.autopause.UserActivityMonitor(threading.Event(), _Events())
            self.assertEqual(monitor._detect(), ([], False))
            self.assertEqual(old_child.calls, [None, None])
            self.assertEqual(old_fresh.calls, [])

            reasons, ram_critical = monitor._detect()
            self.assertFalse(ram_critical)
            self.assertEqual(reasons, ["CPU busy: 99% total vs 5% ours"])
            self.assertEqual(reused_pid.calls, [None])
            self.assertEqual(list(monitor._child_procs.keys()), [(77, 200.0)])

            self.assertEqual(monitor._detect(), ([], False))
            self.assertEqual(reused_pid.calls, [None, None])
            self.assertEqual(reused_fresh.calls, [])

            reasons_after_exit, _ = monitor._detect()
            self.assertEqual(reasons_after_exit, ["CPU busy: 99% total vs 5% ours"])
            self.assertEqual(monitor._child_procs, {})

    def test_detect_tolerates_vanishing_children_and_children_lookup_errors(self):
        dying_child = self._fake_child(101, 50.0, [0.0, ProcessLookupError("gone")])
        dying_fresh = self._fake_child(101, 50.0, [])
        healthy_child = self._fake_child(102, 51.0, [0.0, 560.0])
        healthy_fresh = self._fake_child(102, 51.0, [])
        vanished_before_ct = self._fake_child(103, 52.0, [], fail_create_time=True)
        vanished_on_prime = self._fake_child(104, 53.0, [ProcessLookupError("gone during prime")])

        fake_psutil, _ = self._fake_psutil_tree(
            total_samples=[0.0, 99.0, 99.0],
            own_samples=[0.0, 40.0, 80.0],
            children_snapshots=[
                [dying_child, healthy_child],  # __init__: prime both
                [
                    dying_fresh,
                    vanished_before_ct,
                    vanished_on_prime,
                    healthy_fresh,
                ],  # tick 1: dying/vanishing skipped, healthy saves us
                PermissionError("children access denied"),  # tick 2: falls back to parent-only CPU
            ],
            cpu_count=8,
        )
        with (
            mock.patch.dict(os.environ, _clean_env(), clear=True),
            mock.patch.dict(sys.modules, {"psutil": fake_psutil}),
            mock.patch.object(client.autopause, "torch", _fake_torch(is_available=lambda: False)),
            mock.patch.object(client.offload_plan, "_available_training_ram", return_value=64 * GIB),
        ):
            monitor = client.autopause.UserActivityMonitor(threading.Event(), _Events())
            self.assertEqual(monitor._detect(), ([], False))
            self.assertEqual(list(monitor._child_procs.keys()), [(102, 51.0)])

            reasons, ram_critical = monitor._detect()
            self.assertFalse(ram_critical)
            self.assertEqual(reasons, ["CPU busy: 99% total vs 10% ours"])


if __name__ == "__main__":
    unittest.main()
