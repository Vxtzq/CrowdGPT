"""Unit tests for excluding this process's own persistent CUDA/ROCm context from VRAM checks.

    python3 -m unittest discover -s tests/test_client/device -p test_cuda_context_budget.py -v
"""
from __future__ import annotations

import ctypes
import os
import shutil
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import client

GiB = 1024 ** 3
MiB = 1024 ** 2

# Observed RTX 5070 Ti figures from HANDOFF_THROUGHPUT_BUG.md:
# Task 1 sees ~15.24 GiB free -> budget = 13.99 GB (15.24 - 1.0 - 0.25).
# After Task 1, ~160 MiB of persistent CUDA context stays resident in this process
# while torch.cuda.memory_reserved() == 0.
RTX_TOTAL = 16_674_324_480
RTX_FREE_INITIAL = int(15.24 * GiB)
CONTEXT_BYTES = 160 * MiB
NVML_TOTAL = 17_094_934_528
NVML_RESERVED = 420_610_048  # NVML_TOTAL - NVML_RESERVED == RTX_TOTAL


def _fake_cuda(free_bytes, total_bytes=RTX_TOTAL, *, initialized=True, reserved=0,
               uuid="07bef1df-62b5-e8af-47ba-89f2fe791fca", pci_bus_id=1, pci_device_id=0, pci_domain_id=0):
    props = types.SimpleNamespace(
        total_memory=total_bytes,
        is_integrated=False,
        uuid=uuid,
        pci_domain_id=pci_domain_id,
        pci_bus_id=pci_bus_id,
        pci_device_id=pci_device_id,
    )
    return types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: initialized,
        mem_get_info=lambda idx=0: (free_bytes, total_bytes),
        memory_reserved=lambda idx=0: reserved,
        get_device_properties=lambda idx=0: props,
    )


class _FakeNvmlLib:
    """Minimal in-memory fake for libnvidia-ml.so.1 / nvml.dll."""

    def __init__(self, *, total=NVML_TOTAL, reserved=NVML_RESERVED, compute_procs=(), graphics_procs=(),
                 uuid="GPU-07bef1df-62b5-e8af-47ba-89f2fe791fca", pci_bus_id="00000000:01:00.0",
                 handle_by_uuid_ok=True, handle_by_pci_ok=True, handle_by_index_ok=True,
                 has_mem_v2=True, proc_suffix="_v3"):
        self.total = total
        self.reserved = reserved
        self.compute_procs = list(compute_procs)
        self.graphics_procs = list(graphics_procs)
        self.uuid = uuid
        self.pci_bus_id = pci_bus_id
        self.handle_by_uuid_ok = handle_by_uuid_ok
        self.handle_by_pci_ok = handle_by_pci_ok
        self.handle_by_index_ok = handle_by_index_ok
        self.shutdown_calls = 0
        self.index_calls = 0
        self._handle = 0x1234
        if has_mem_v2:
            self.nvmlDeviceGetMemoryInfo_v2 = self._mem_v2
        self.nvmlDeviceGetMemoryInfo = self._mem_v1
        setattr(self, f"nvmlDeviceGetComputeRunningProcesses{proc_suffix}",
                lambda dev, cnt, infos: self._fill_procs(self.compute_procs, cnt, infos))
        setattr(self, f"nvmlDeviceGetGraphicsRunningProcesses{proc_suffix}",
                lambda dev, cnt, infos: self._fill_procs(self.graphics_procs, cnt, infos))

    def nvmlInit_v2(self):
        return 0

    def nvmlShutdown(self):
        self.shutdown_calls += 1
        return 0

    def nvmlDeviceGetHandleByUUID(self, uuid_bytes, dev_ptr):
        if self.handle_by_uuid_ok and uuid_bytes.decode("ascii") == self.uuid:
            dev_ptr._obj.value = self._handle
            return 0
        return 6  # NVML_ERROR_NOT_FOUND

    def nvmlDeviceGetHandleByPciBusId_v2(self, pci_bytes, dev_ptr):
        if self.handle_by_pci_ok and pci_bytes.decode("ascii") == self.pci_bus_id:
            dev_ptr._obj.value = self._handle
            return 0
        return 6

    def nvmlDeviceGetHandleByIndex_v2(self, idx, dev_ptr):
        self.index_calls += 1
        if self.handle_by_index_ok and int(idx.value) == 0:
            dev_ptr._obj.value = self._handle
            return 0
        return 6

    def _mem_v2(self, dev, mem_ptr):
        m = mem_ptr._obj
        m.total = self.total
        m.reserved = self.reserved
        m.free = self.total - self.reserved
        m.used = 0
        return 0

    def _mem_v1(self, dev, mem_ptr):
        m = mem_ptr._obj
        m.total = self.total
        m.free = self.total
        m.used = 0
        return 0

    @staticmethod
    def _fill_procs(entries, cnt_ptr, infos):
        cnt = cnt_ptr._obj
        if infos is None:
            cnt.value = len(entries)
            return 7 if entries else 0  # NVML_ERROR_INSUFFICIENT_SIZE when non-empty
        if cnt.value < len(entries):
            cnt.value = len(entries)
            return 7
        for i, (pid, mem) in enumerate(entries):
            infos[i].pid = pid
            infos[i].usedGpuMemory = mem
            if hasattr(infos[i], "gpuInstanceId"):
                infos[i].gpuInstanceId = 0xFFFFFFFF
                infos[i].computeInstanceId = 0xFFFFFFFF
        cnt.value = len(entries)
        return 0


class CudaContextBudgetTests(unittest.TestCase):
    def setUp(self):
        self.logs = []
        self.stop = threading.Event()
        env = {k: v for k, v in os.environ.items() if k not in ("CROWDGPT_MIN_FREE_VRAM_GB", "CUDA_VISIBLE_DEVICES")}
        for p in (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(client.device_state, "train_backend", "CUDA"),
            mock.patch.object(client.device_state, "train_device", types.SimpleNamespace(type="cuda", index=0)),
            mock.patch.object(client.device_state, "low_vram_device", None),
            mock.patch.dict(client.device_state.memory_config, {"ram_gb": 13.99, "auto_gb": 13.99}, clear=True),
            mock.patch.object(client.accel, "_clear_accel_cache", lambda *a: None),
            mock.patch.object(client.time, "sleep", lambda s: None),
            mock.patch.object(client.vram_budget, "_uma_ram_ceiling_gb", return_value=None),
            mock.patch.object(client.torch, "version", types.SimpleNamespace(hip=None), create=True),
        ):
            p.start()
            self.addCleanup(p.stop)

    def emit(self, kind, msg):
        self.logs.append((kind, msg))

    def test_persistent_160mib_context_preserves_task1_budget(self):
        fake_lib = _FakeNvmlLib(compute_procs=[(os.getpid(), CONTEXT_BYTES)])
        fake_cuda = _fake_cuda(RTX_FREE_INITIAL - CONTEXT_BYTES, RTX_TOTAL, reserved=0)
        with mock.patch.object(client.vram_budget, "torch", types.SimpleNamespace(cuda=fake_cuda, version=types.SimpleNamespace(hip=None))), \
             mock.patch.object(client.backend_setup, "torch", types.SimpleNamespace(cuda=fake_cuda)), \
             mock.patch.object(client.vram_budget, "_load_nvml", return_value=fake_lib):
            usable, unified = client.vram_budget._cuda_budget_gb(0)
            self.assertFalse(unified)
            self.assertEqual(usable, 13.99)
            ok = client.backend_setup._gpu_preflight(0.0, self.stop, self.emit)
        self.assertTrue(ok)
        self.assertEqual(client.device_state.memory_config["ram_gb"], 13.99)
        # 1 direct _cuda_budget_gb + 1 preflight check + 1 auto_detect_vram_budget inside preflight.
        self.assertEqual(fake_lib.shutdown_calls, 3)

    def test_cards_keep_three_quarters_of_a_gb_beyond_the_margin(self):
        # The estimates add ALLOCATOR_RESERVE_GB themselves, so the budget takes off only the rest.
        c = client.config
        self.assertEqual(c.ALLOCATOR_RESERVE_GB + c.CARD_EXTRA_RESERVE_GB, 0.75)
        xpu = types.SimpleNamespace(
            get_device_properties=lambda _i: types.SimpleNamespace(total_memory=16 * GiB),
            mem_get_info=lambda _i: (15 * GiB, 16 * GiB),
        )
        with mock.patch.object(client.vram_budget, "torch", types.SimpleNamespace(xpu=xpu)):
            self.assertEqual(client.vram_budget._xpu_budget_gb(0), 13.75)

    def test_external_5gib_app_shrinks_budget_and_triggers_wait(self):
        external_bytes = 5 * GiB
        fake_lib = _FakeNvmlLib(compute_procs=[(os.getpid(), CONTEXT_BYTES), (os.getpid() + 999, external_bytes)])
        free_after = RTX_FREE_INITIAL - CONTEXT_BYTES - external_bytes
        fake_cuda = _fake_cuda(free_after, RTX_TOTAL, reserved=0)
        with mock.patch.object(client.vram_budget, "torch", types.SimpleNamespace(cuda=fake_cuda, version=types.SimpleNamespace(hip=None))), \
             mock.patch.object(client.backend_setup, "torch", types.SimpleNamespace(cuda=fake_cuda)), \
             mock.patch.object(client.vram_budget, "_load_nvml", return_value=fake_lib):
            usable, _ = client.vram_budget._cuda_budget_gb(0)
            self.assertEqual(usable, 8.99)

            # Preflight waits when external app pushes effective free below the floor.
            floor = client.placement._min_round_vram_gb() + client.config.SAFETY_MARGIN_GB
            low_free = int((floor - 0.5) * GiB) - CONTEXT_BYTES
            calls = []
            def mem_info(_idx):
                calls.append(1)
                if len(calls) == 1:
                    return low_free, RTX_TOTAL
                return RTX_FREE_INITIAL - CONTEXT_BYTES, RTX_TOTAL
            fake_cuda.mem_get_info = mem_info
            ok = client.backend_setup._gpu_preflight(0.0, self.stop, self.emit)
        self.assertTrue(ok)
        # 1 low_free wait + 1 passing preflight check + 1 auto_detect_vram_budget inside preflight.
        self.assertEqual(len(calls), 3)
        self.assertEqual(client.device_state.memory_config["ram_gb"], 13.99)
        waiting = [m for k, m in self.logs if k == "log" and m.startswith("⏸️")]
        self.assertEqual(len(waiting), 1)
        self.assertIn(f"Only {floor - 0.5:.1f} GB", waiting[0])

    def test_free_plus_own_is_clamped_to_total(self):
        fake_lib = _FakeNvmlLib(compute_procs=[(os.getpid(), 2 * GiB)])
        fake_cuda = _fake_cuda(RTX_TOTAL - GiB, RTX_TOTAL, reserved=0)
        with mock.patch.object(client.vram_budget, "torch", types.SimpleNamespace(cuda=fake_cuda, version=types.SimpleNamespace(hip=None))), \
             mock.patch.object(client.vram_budget, "_load_nvml", return_value=fake_lib):
            usable, _ = client.vram_budget._cuda_budget_gb(0)
        expected = round(RTX_TOTAL / GiB - client.config.SAFETY_MARGIN_GB - client.config.CARD_EXTRA_RESERVE_GB, 2)
        self.assertEqual(usable, expected)

    def test_memory_reserved_is_lower_bound_when_nvml_unavailable(self):
        fake_lib = _FakeNvmlLib(compute_procs=[(os.getpid(), 0xFFFFFFFFFFFFFFFF)])
        fake_cuda = _fake_cuda(RTX_FREE_INITIAL - 256 * MiB, RTX_TOTAL, reserved=256 * MiB)
        with mock.patch.object(client.vram_budget, "torch", types.SimpleNamespace(cuda=fake_cuda, version=types.SimpleNamespace(hip=None))), \
             mock.patch.object(client.vram_budget, "_load_nvml", return_value=fake_lib):
            own = client.vram_budget._cuda_own_vram_bytes(0, total_bytes=RTX_TOTAL)
        self.assertEqual(own, 256 * MiB)

    def test_isolation_guard_skips_nvml_when_not_initialized_or_total_mismatches(self):
        fake_lib = _FakeNvmlLib(compute_procs=[(os.getpid(), 5 * GiB)])
        uninit_cuda = _fake_cuda(10 * GiB, RTX_TOTAL, initialized=False, reserved=2 * GiB)
        with mock.patch.object(client.vram_budget, "torch", types.SimpleNamespace(cuda=uninit_cuda, version=types.SimpleNamespace(hip=None))), \
             mock.patch.object(client.vram_budget, "_load_nvml", return_value=fake_lib):
            self.assertEqual(client.vram_budget._cuda_own_vram_bytes(0, total_bytes=RTX_TOTAL), 0)

        # Synthetic 10.9 GiB mock must not pick up a real 15.53 GiB GPU's context.
        mismatch_cuda = _fake_cuda(8 * GiB, int(10.9 * GiB), initialized=True, reserved=0)
        with mock.patch.object(client.vram_budget, "torch", types.SimpleNamespace(cuda=mismatch_cuda, version=types.SimpleNamespace(hip=None))), \
             mock.patch.object(client.vram_budget, "_load_nvml", return_value=fake_lib):
            self.assertEqual(client.vram_budget._cuda_own_vram_bytes(0, total_bytes=int(10.9 * GiB)), 0)

    def test_nvml_v1_struct_and_graphics_dedup_and_cuda_visible_devices(self):
        # Verify struct layouts match CUDA nvml.h ABI sizes on 64-bit platforms.
        self.assertEqual(ctypes.sizeof(client.vram_budget._NvmlProcessInfoV1), 16)
        self.assertEqual(ctypes.sizeof(client.vram_budget._NvmlProcessInfoV2), 24)
        self.assertEqual(ctypes.sizeof(client.vram_budget._NvmlMemory), 24)

        # Same PID in both compute and graphics lists is deduplicated (max, not sum).
        fake_lib = _FakeNvmlLib(
            compute_procs=[(os.getpid(), 160 * MiB)],
            graphics_procs=[(os.getpid(), 160 * MiB)],
            has_mem_v2=False,
            proc_suffix="",
        )
        fake_cuda = _fake_cuda(RTX_FREE_INITIAL - CONTEXT_BYTES, RTX_TOTAL, reserved=0)
        with mock.patch.object(client.vram_budget, "torch", types.SimpleNamespace(cuda=fake_cuda, version=types.SimpleNamespace(hip=None))), \
             mock.patch.object(client.vram_budget, "_load_nvml", return_value=fake_lib):
            self.assertEqual(client.vram_budget._cuda_own_vram_bytes(0, total_bytes=RTX_TOTAL), 160 * MiB)

        # When UUID and PCI bus ID are missing and CUDA_VISIBLE_DEVICES is set, do NOT fall back to index.
        no_id_lib = _FakeNvmlLib(
            compute_procs=[(os.getpid(), 160 * MiB)],
            handle_by_uuid_ok=False,
            handle_by_pci_ok=False,
        )
        no_id_cuda = _fake_cuda(RTX_FREE_INITIAL - CONTEXT_BYTES, RTX_TOTAL, uuid=None, pci_bus_id=None, pci_device_id=None)
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}), \
             mock.patch.object(client.vram_budget, "torch", types.SimpleNamespace(cuda=no_id_cuda, version=types.SimpleNamespace(hip=None))), \
             mock.patch.object(client.vram_budget, "_load_nvml", return_value=no_id_lib):
            self.assertEqual(client.vram_budget._cuda_own_vram_bytes(0, total_bytes=RTX_TOTAL), 0)
            self.assertEqual(no_id_lib.index_calls, 0)

    def test_rocm_fdinfo_parser_deduplicates_client_ids_and_filters_pdev(self):
        tmp = Path(tempfile.mkdtemp(prefix="crowdgpt_fdinfo_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        # Duplicated fd pointing to the same drm-client-id=7 on target pdev 0000:03:00.0
        (tmp / "10").write_text("drm-driver:\tamdgpu\ndrm-client-id:\t7\ndrm-pdev:\t0000:03:00.0\ndrm-memory-vram:\t102400 KiB\n")
        (tmp / "11").write_text("drm-driver:\tamdgpu\ndrm-client-id:\t7\ndrm-pdev:\t0000:03:00.0\ndrm-memory-vram:\t102400 KiB\n")
        # Second distinct client on the same card
        (tmp / "12").write_text("drm-driver:\tamdgpu\ndrm-client-id:\t8\ndrm-pdev:\t0000:03:00.0\ndrm-memory-vram:\t60 MiB\n")
        # Different GPU pdev (ignored)
        (tmp / "13").write_text("drm-driver:\tamdgpu\ndrm-client-id:\t9\ndrm-pdev:\t0000:04:00.0\ndrm-memory-vram:\t2 GiB\n")
        # Non-amdgpu driver (ignored)
        (tmp / "14").write_text("drm-driver:\ti915\ndrm-client-id:\t10\ndrm-pdev:\t0000:03:00.0\ndrm-memory-vram:\t1 GiB\n")
        got = client.vram_budget._parse_rocm_fdinfo_dir(str(tmp), target_pdev="0000:03:00.0")
        self.assertEqual(got, 102400 * 1024 + 60 * MiB)

    def test_rocm_fdinfo_own_vram_normalizes_8digit_pci_domain(self):
        # _nvml_pci_bus_id_from_props emits 16-char "00000000:03:00.0"; Linux DRM uses "0000:03:00.0".
        fake_cuda = _fake_cuda(RTX_FREE_INITIAL - CONTEXT_BYTES, RTX_TOTAL, pci_domain_id=0, pci_bus_id=3, pci_device_id=0)
        with mock.patch.object(client.vram_budget.sys, "platform", "linux"), \
             mock.patch.object(client.vram_budget, "torch", types.SimpleNamespace(cuda=fake_cuda, version=types.SimpleNamespace(hip="7.2.0"))), \
             mock.patch.object(client.vram_budget, "_parse_rocm_fdinfo_dir", return_value=CONTEXT_BYTES) as parser:
            got = client.vram_budget._rocm_fdinfo_own_vram_bytes(0, total_bytes=RTX_TOTAL)
        self.assertEqual(got, CONTEXT_BYTES)
        parser.assert_called_once_with("/proc/self/fdinfo", target_pdev="0000:03:00.0")

        with mock.patch.object(client.vram_budget.sys, "platform", "win32"), \
             mock.patch.object(client.vram_budget, "torch", types.SimpleNamespace(cuda=fake_cuda, version=types.SimpleNamespace(hip="7.2.0"))), \
             mock.patch.object(client.vram_budget, "_parse_rocm_fdinfo_dir", return_value=CONTEXT_BYTES) as win_parser:
            self.assertEqual(client.vram_budget._rocm_fdinfo_own_vram_bytes(0, total_bytes=RTX_TOTAL), 0)
        win_parser.assert_not_called()


if __name__ == "__main__":
    unittest.main()
