"""Regression tests for multi-GPU replica setup: saved-acts parity, attention probe, VRAM offload, and v1.7 RAM guard."""
from __future__ import annotations

import contextlib
import types
import unittest
from unittest import mock

from support.stub_client import client


class _FakeParam:
    def __init__(self, device):
        self.device = device
        self.data = mock.Mock()
        self.grad = None


class MultiGpuReplicaSetupTests(unittest.TestCase):
    def _make_primary(self, *, is_v17=True, allow_bf16_saved_acts=False):
        dev = types.SimpleNamespace(type="cuda", index=0)
        return types.SimpleNamespace(
            _is_crowd_v17=is_v17,
            _allow_bf16_saved_acts=allow_bf16_saved_acts,
            model_cfg={"architecture": "CrowdV17", "dim": 1536, "vocabSize": 65536} if is_v17 else None,
            deltanet_kernel="torch",
            main_device=dev,
            accel_device=dev,
            backend_name="CUDA",
            head_on_gpu=True,
            gpu_layers=20,
            engram_on_gpu=False,
            optim_offload=False,
            parameters=lambda: [_FakeParam(dev)],
        )

    def test_v17_cuda_replica_propagates_saved_acts_probes_attention_and_avoids_phantom_optim_vram(self):
        primary = self._make_primary(is_v17=True, allow_bf16_saved_acts=False)
        primary_ladder = types.SimpleNamespace(allow_cpu_fallback=False)
        created_kwargs = {}
        created_reps = []

        def fake_v17(bn, dev, **kw):
            created_kwargs.update(kw)
            rep = types.SimpleNamespace(
                main_device=dev,
                accel_device=dev,
                backend_name=bn,
                optim_offload=bool(kw.get("optim_offload")),
                engram=None,
                parameters=lambda: [_FakeParam(dev)],
                train=mock.Mock(),
            )
            created_reps.append(rep)
            return rep

        spec_calls = []
        real_spec = client.offload_plan._host_ram_spec

        def spy_spec(cfg):
            spec_calls.append(cfg)
            return real_spec(cfg)

        with mock.patch.object(client.hardware, "_check_arch_and_warn", return_value=True), \
             mock.patch.object(client.offload_plan, "_host_ram_guard_enabled", return_value=True), \
             mock.patch.object(client.offload_plan, "_host_ram_spec", side_effect=spy_spec), \
             mock.patch.object(client.offload_plan, "_host_ram_reserve_bytes", return_value=100_000_000), \
             mock.patch.object(client.offload_plan, "_available_training_ram", return_value=10_000_000_000), \
             mock.patch.object(client.vram_budget, "install_hard_vram_cap"), \
             mock.patch.object(client.vram_budget, "_card_budget", return_value=contextlib.nullcontext()), \
             mock.patch.object(client.kernel_select, "_select_attention") as sel_attn, \
             mock.patch.object(client.crowd_v17, "CrowdV17", side_effect=fake_v17), \
             mock.patch.object(client.multigpu, "_sync_replica_weights"), \
             mock.patch.object(client.multigpu.torch, "device", side_effect=lambda s: types.SimpleNamespace(type=s.split(":")[0], index=int(s.split(":")[1]))):
            runner = client.multigpu._MultiGpuMicrobatchRunner(
                primary, primary_ladder, [0, 1], "CUDA", 2, 4096, True, 4, False, mock.Mock()
            )
            try:
                self.assertTrue(runner.active)
                self.assertEqual(spec_calls, [primary.model_cfg])
                sel_attn.assert_called_once()
                self.assertIs(created_kwargs["allow_bf16_saved_acts"], False)
                self.assertIs(created_kwargs["optim_offload"], True)
                self.assertIs(created_reps[0].optim_offload, False)
            finally:
                runner.close()

    def test_v16_rocm_replica_also_probes_attention_and_avoids_phantom_optim_vram(self):
        primary = self._make_primary(is_v17=False)
        primary_ladder = types.SimpleNamespace(allow_cpu_fallback=False)
        created_kwargs = {}

        def fake_sota(bn, dev, **kw):
            created_kwargs.update(kw)
            return types.SimpleNamespace(
                main_device=dev,
                accel_device=dev,
                backend_name=bn,
                optim_offload=bool(kw.get("optim_offload")),
                engram=None,
                parameters=lambda: [_FakeParam(dev)],
                train=mock.Mock(),
            )

        with mock.patch.object(client.hardware, "_check_arch_and_warn", return_value=True), \
             mock.patch.object(client.offload_plan, "_host_ram_guard_enabled", return_value=False), \
             mock.patch.object(client.vram_budget, "install_hard_vram_cap"), \
             mock.patch.object(client.vram_budget, "_card_budget", return_value=contextlib.nullcontext()), \
             mock.patch.object(client.kernel_select, "_select_attention") as sel_attn, \
             mock.patch.object(client.multigpu.transformer, "SotaGPT", side_effect=fake_sota), \
             mock.patch.object(client.multigpu, "_sync_replica_weights"), \
             mock.patch.object(client.multigpu.torch, "device", side_effect=lambda s: types.SimpleNamespace(type=s.split(":")[0], index=int(s.split(":")[1]))):
            runner = client.multigpu._MultiGpuMicrobatchRunner(
                primary, primary_ladder, [0, 1], "ROCM", 2, 2048, False, 4, False, mock.Mock()
            )
            try:
                self.assertTrue(runner.active)
                sel_attn.assert_called_once()
                self.assertIs(created_kwargs["optim_offload"], True)
                self.assertIs(runner.replicas[0].optim_offload, False)
            finally:
                runner.close()

    def test_low_host_ram_skips_the_replica_and_logs_what_was_available(self):
        primary = self._make_primary()
        primary.optim_offload = True
        emit = mock.Mock()
        with mock.patch.object(client.hardware, "_check_arch_and_warn", return_value=True), \
             mock.patch.object(client.offload_plan, "_host_ram_guard_enabled", return_value=True), \
             mock.patch.object(client.offload_plan, "_available_training_ram", return_value=8 * 1024 ** 3), \
             mock.patch.object(client.crowd_v17, "CrowdV17") as build:
            runner = client.multigpu._MultiGpuMicrobatchRunner(
                primary, None, [0, 1], "CUDA", 2, 4096, True, 4, False, emit
            )
        self.assertFalse(runner.active)
        build.assert_not_called()
        self.assertIn("has 8.0", emit.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
