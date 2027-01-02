"""Regression tests for OOM window replay, ladder rebuild errors, 8-bit cohort guard, and pre-download autocast gate."""
from __future__ import annotations

import contextlib
import os
import sys
import threading
import types
import unittest
from unittest import mock

from support.stub_client import client as stub_client

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class DegradeLadderCallbackErrorTests(unittest.TestCase):
    def test_step_down_propagates_non_cohort_rebuild_error(self):
        model = types.SimpleNamespace(
            backend_name="CUDA",
            main_device=types.SimpleNamespace(type="cuda"),
            accel_device=types.SimpleNamespace(type="cuda"),
            head_on_gpu=True,
            gpu_layers=4,
            blocks=[object()] * 4,
            force_head_cpu=mock.Mock(),
        )
        logs = []

        def broken_rebuild(_ladder):
            raise RuntimeError("optimizer rebuild exploded")

        ladder = stub_client.degrade_ladder.DegradeLadder(model, on_step_down=broken_rebuild)
        with mock.patch.object(stub_client.offload_plan, "_ladder_host_ram_ok", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "optimizer rebuild exploded"):
                ladder.step_down(lambda k, m: logs.append((k, m)))
        self.assertTrue(any("OOM placement recovery failed" in m for _, m in logs))

    def test_step_down_propagates_cohort_memory_abort_without_extra_error_log(self):
        model = types.SimpleNamespace(
            backend_name="CUDA",
            main_device=types.SimpleNamespace(type="cuda"),
            accel_device=types.SimpleNamespace(type="cuda"),
            head_on_gpu=True,
            gpu_layers=4,
            blocks=[object()] * 4,
            force_head_cpu=mock.Mock(),
        )
        logs = []

        def abort_rebuild(_ladder):
            raise stub_client.errors.CohortMemoryAbort("mid-cohort wipe")

        ladder = stub_client.degrade_ladder.DegradeLadder(model, on_step_down=abort_rebuild)
        with mock.patch.object(stub_client.offload_plan, "_ladder_host_ram_ok", return_value=True):
            with self.assertRaises(stub_client.errors.CohortMemoryAbort):
                ladder.step_down(lambda k, m: logs.append((k, m)))
        self.assertFalse(any("OOM placement recovery failed" in m for _, m in logs))

    def test_rocm_respects_planned_loss_chunk_hint_and_falls_back_when_unset(self):
        planned = types.SimpleNamespace(backend_name="ROCM", loss_chunk_hint=512)
        self.assertEqual(stub_client.degrade_ladder.DegradeLadder(planned).loss_chunk, 512)

        unset = types.SimpleNamespace(backend_name="ROCM")
        self.assertEqual(stub_client.degrade_ladder.DegradeLadder(unset).loss_chunk, 128)


class PreDownloadAutocastGateTests(unittest.TestCase):
    def test_incompatible_bf16_cohort_releases_task_before_downloading_weights(self):
        md = {
            "taskId": "task-bf16-1",
            "globalStep": 10,
            "modelConfig": {"maxSeqLen": 2048},
            "weights": {"source": "huggingface", "repo": "r/m", "revision": "rev1"},
            "crossCheck": {
                "enabled": True,
                "targetSeed": 1,
                "targetLocalSteps": 8,
                "targetBatchSize": 2,
                "targetAccumSteps": 4,
                "targetAutocast": "bf16",
                "targetOptimizer": "adamw_fp32",
            },
        }
        fake_hb = mock.Mock()
        fake_hb.should_stop.return_value = False
        fake_hb.close.return_value = None
        events = []

        with mock.patch.object(stub_client.round_wait, "wait_for_round", return_value={"current_round": 1}), \
             mock.patch.object(stub_client.heartbeat, "HeartbeatManager", return_value=fake_hb), \
             mock.patch.object(stub_client.task_fetch, "fetch_task_metadata", return_value=md), \
             mock.patch.object(stub_client.device_state, "train_backend", "CPU"), \
             mock.patch.object(stub_client.round_autocast, "resolve", return_value=(False, None, False)), \
             mock.patch.object(stub_client.weights, "fetch_weights_from_hf", side_effect=AssertionError("must not download")) as dl_hf, \
             mock.patch.object(stub_client.task_fetch, "fetch_task", side_effect=AssertionError("must not download")) as dl_inline, \
             mock.patch.object(stub_client.transport, "_release_task_on_coordinator", return_value=True) as release, \
             mock.patch.object(stub_client.hf_cache, "prune_hf_cache"):
            stub_client.rounds.run_single_round_wrapper(
                "https://coord.example", "tok", threading.Event(), lambda k, d: events.append((k, d))
            )

        dl_hf.assert_not_called()
        dl_inline.assert_not_called()
        release.assert_called_once()
        self.assertEqual(release.call_args.args[2], "task-bf16-1")

    def test_inline_fallback_clears_hb_tid_on_round_mismatch(self):
        md_hf = {
            "taskId": "task-hf-1",
            "globalStep": 10,
            "currentRound": 1,
            "modelConfig": {"maxSeqLen": 2048},
            "weights": {"source": "huggingface", "repo": "r/m", "revision": "rev1"},
            "crossCheck": {"enabled": False},
        }
        md_fallback = {**md_hf, "taskId": "task-inline-2", "currentRound": 2}
        fake_hb = mock.Mock(tid=None)
        fake_hb.should_stop.return_value = False
        fake_hb.close.return_value = None

        with mock.patch.object(stub_client.config, "USE_HF_WEIGHTS", True), \
             mock.patch.object(stub_client.round_wait, "wait_for_round", return_value={"current_round": 1}), \
             mock.patch.object(stub_client.heartbeat, "HeartbeatManager", return_value=fake_hb), \
             mock.patch.object(stub_client.task_fetch, "fetch_task_metadata", return_value=md_hf), \
             mock.patch.object(stub_client.device_state, "train_backend", "CPU"), \
             mock.patch.object(stub_client.round_autocast, "resolve", return_value=(False, None, True)), \
             mock.patch.object(stub_client.weights, "fetch_weights_from_hf", side_effect=RuntimeError("hf down")), \
             mock.patch.object(stub_client.task_fetch, "fetch_task", return_value=(md_fallback, b"")), \
             mock.patch.object(stub_client.transport, "_release_task_on_coordinator", return_value=True) as release, \
             mock.patch.object(stub_client.hf_cache, "prune_hf_cache"):
            stub_client.rounds.run_single_round_wrapper(
                "https://coord.example", "tok", threading.Event(), lambda *a: None
            )

        self.assertIsNone(fake_hb.tid)
        release.assert_called_once()
        self.assertEqual(release.call_args.args[2], "task-inline-2")

    def test_inline_fallback_logs_canary_and_enforces_fla_guard_before_decode(self):
        md_hf = {
            "taskId": "task-hf-1",
            "globalStep": 10,
            "currentRound": 1,
            "modelConfig": {"maxSeqLen": 2048},
            "weights": {"source": "huggingface", "repo": "r/m", "revision": "rev1"},
            "crossCheck": {"enabled": False},
        }
        md_fallback = {
            "taskId": "task-v17-fla",
            "globalStep": 10,
            "currentRound": 1,
            "modelVersion": "v1.7",
            "modelConfig": {"architecture": "CrowdV17", "maxSeqLen": 4096},
            "canary": {"trackId": "trk-1", "routeReason": "opt-in"},
            "crossCheck": {
                "enabled": True,
                "targetSeed": 1,
                "targetLocalSteps": 4,
                "targetBatchSize": 1,
                "targetAccumSteps": 1,
                "targetAutocast": "bf16",
                "targetOptimizer": "adamw_fp32",
                "targetDeltaNetKernel": "fla",
            },
        }
        fake_hb = mock.Mock(tid=None)
        fake_hb.should_stop.return_value = False
        fake_hb.close.return_value = None
        logs = []

        with mock.patch.object(stub_client.config, "USE_HF_WEIGHTS", True), \
             mock.patch.object(stub_client.crowd_v17, "_FLA_DELTANET_FAILED", True), \
             mock.patch.object(stub_client.round_wait, "wait_for_round", return_value={"current_round": 1}), \
             mock.patch.object(stub_client.heartbeat, "HeartbeatManager", return_value=fake_hb), \
             mock.patch.object(stub_client.task_fetch, "fetch_task_metadata", return_value=md_hf), \
             mock.patch.object(stub_client.device_state, "train_backend", "CPU"), \
             mock.patch.object(stub_client.round_autocast, "resolve", return_value=(False, None, True)), \
             mock.patch.object(stub_client.weights, "fetch_weights_from_hf", side_effect=RuntimeError("hf down")), \
             mock.patch.object(stub_client.task_fetch, "fetch_task", return_value=(md_fallback, b"")), \
             mock.patch.object(stub_client.dense_delta, "_bf16_from_bytes", side_effect=AssertionError("must not decode")), \
             mock.patch.object(stub_client.transport, "_release_task_on_coordinator", return_value=True) as release, \
             mock.patch.object(stub_client.hf_cache, "prune_hf_cache"):
            with self.assertRaises(stub_client.errors.CohortKernelAbort):
                stub_client.rounds.run_single_round_wrapper(
                    "https://coord.example", "tok", threading.Event(), lambda k, d: logs.append((k, d))
                )

        self.assertTrue(any(k == "log" and "[CANARY] track=trk-1" in str(d) for k, d in logs))
        release.assert_called_once()
        self.assertEqual(release.call_args.args[2], "task-v17-fla")

    def test_mid_cohort_oom_placement_change_after_opt_step_aborts_cohort(self):
        md = {
            "taskId": "task-cohort-oom",
            "globalStep": 10,
            "engramParams": 0,
            "modelConfig": {"maxSeqLen": 8},
            "weights": {"source": "huggingface", "repo": "r/m", "revision": "rev1"},
            "datasetConfig": {"chunkIdx": 0, "tokensPerSample": 9, "tokenBytes": 2},
            "shardConfig": {"slot": 0},
            "crossCheck": {
                "enabled": True,
                "cohortSize": 2,
                "targetSeed": 1,
                "targetLocalSteps": 2,
                "targetBatchSize": 1,
                "targetAccumSteps": 1,
                "targetAutocast": "fp32",
                "targetOptimizer": "adamw_fp32",
            },
        }
        fake_hb = mock.Mock()
        fake_hb.should_stop.return_value = False
        fake_hb.close.return_value = None
        fake_iw = mock.MagicMock()
        fake_iw.numel.return_value = 4
        fake_model = types.SimpleNamespace(
            main_device=types.SimpleNamespace(type="cuda", index=0),
            accel_device=types.SimpleNamespace(type="cuda", index=0),
            backend_name="CUDA",
            head_on_gpu=True,
            gpu_layers=4,
            blocks=[object()] * 4,
            gpu_layer_set={0, 1, 2, 3},
            engram=None,
            engram_on_gpu=False,
            optim_offload=False,
            paradigm_obj=None,
            parameters=lambda: [],
            force_head_cpu=mock.Mock(),
        )
        fake_ob = types.SimpleNamespace(opts=[], zero_grad=mock.Mock())
        fake_oe = types.SimpleNamespace(lr=1e-4, zero_grad=mock.Mock())
        fake_ds = mock.Mock()
        fake_ds.ci = 0
        fake_ds.off = 0
        fake_ds.sub_size = 16
        fake_ds.chunk_size = 16
        fake_ds.n = 2
        fake_ds.needs_new_subchunk.return_value = False
        fake_x = mock.MagicMock()
        fake_x.numel.return_value = 8
        fake_ds.get_batch.return_value = (fake_x, fake_x)
        fake_uck = mock.Mock()
        fake_uck.load.return_value = None
        step_calls = [0]

        def fake_train_step(model, x, y, sl, ua, ad, ls, preview, ladder, emit, *, window=None):
            step_calls[0] += 1
            if step_calls[0] == 2:
                # Simulate placement rung 1 OOM after step 1 already applied an optimizer step.
                ladder.step_down(emit)
            return 1.0, []

        nfg_inst = mock.Mock(applied=0, skipped=0, warmup_steps=0)

        def _do_step(*a, **k):
            nfg_inst.applied += 1
            return True

        nfg_inst.step.side_effect = _do_step
        patches = [
            mock.patch.object(stub_client.config, "USE_HF_WEIGHTS", True),
            mock.patch.object(stub_client.config, "ENGRAM_ACTIVE", False),
            mock.patch.object(stub_client.round_wait, "wait_for_round", return_value={"current_round": 1}),
            mock.patch.object(stub_client.heartbeat, "HeartbeatManager", return_value=fake_hb),
            mock.patch.object(stub_client.task_fetch, "fetch_task_metadata", return_value=md),
            mock.patch.object(stub_client.device_state, "train_backend", "CUDA"),
            mock.patch.object(stub_client.device_state, "train_device", types.SimpleNamespace(type="cuda", index=0)),
            mock.patch.object(stub_client.hardware, "_check_arch_and_warn", return_value=True),
            mock.patch.object(stub_client.round_autocast, "resolve", return_value=(False, None, True)),
            mock.patch.object(stub_client.weights, "fetch_weights_from_hf", return_value=(fake_iw, None)),
            mock.patch.object(stub_client.task_fetch, "fetch_task", side_effect=AssertionError("must not fetch inline")),
            mock.patch.object(stub_client.hf_cache, "prune_hf_cache"),
            mock.patch.object(stub_client.dataset, "StreamingShardDataset", return_value=fake_ds),
            mock.patch.object(stub_client.batch_sizing, "recommend_batch_size", return_value=1),
            mock.patch.object(stub_client.offload_plan, "decide", return_value=False),
            mock.patch.object(stub_client.offload_plan, "_ladder_host_ram_ok", return_value=True),
            mock.patch.object(stub_client.offload_plan, "_model_host_ram_bytes", return_value=0),
            mock.patch.object(stub_client.offload_plan, "_host_ram_allocated_now_bytes", return_value=0),
            mock.patch.object(stub_client.offload_plan, "_available_training_ram", return_value=10**12),
            mock.patch.object(stub_client.model_build, "build_with_oom_retry", return_value=(fake_model, 1)),
            mock.patch.object(stub_client.adamw, "_build_optimizers", return_value=(fake_ob, fake_oe)),
            mock.patch.object(stub_client.unit_checkpoint.UnitCheckpoint, "from_env", return_value=fake_uck),
            mock.patch.object(stub_client.trainstep, "_train_step", side_effect=fake_train_step),
            mock.patch.object(stub_client.trainstep, "_step_metrics", return_value=(1.0, None)),
            mock.patch.object(stub_client.gradients, "_rescale_partial_grads"),
            mock.patch.object(stub_client.guard, "_NonFiniteGuard", return_value=nfg_inst),
        ]
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            release = stack.enter_context(
                mock.patch.object(stub_client.transport, "_release_task_on_coordinator", return_value=True)
            )
            with self.assertRaises(stub_client.errors.CohortMemoryAbort):
                stub_client.rounds.run_single_round_wrapper(
                    "https://coord.example", "tok", threading.Event(), lambda *a: None
                )
        self.assertEqual(step_calls[0], 2)
        release.assert_called_once()

    def test_stub_torch_create_patch_does_not_poison_is_available(self):
        with mock.patch.object(stub_client.torch.cuda, "is_available", return_value=False, create=True):
            self.assertFalse(stub_client.torch.cuda.is_available())
        self.assertTrue(callable(stub_client.torch.cuda.is_available))


@unittest.skipUnless(_HAS_TORCH, "requires torch")
class TorchOomReplayAnd8BitGuardTests(unittest.TestCase):
    def test_v16_model_replays_accumulated_window_on_mid_window_oom(self):
        import client

        class _TinyV16(nn.Module):
            _is_crowd_v17 = False
            use_ckpt = False
            use_loss_ckpt = False
            main_device = accel_device = torch.device("cpu")

            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(()))

        model = _TinyV16()
        ladder = mock.Mock(loss_chunk=32)
        seen, window = [], []

        def fake_fwl(m, x, y, sl, ua, ad, scale, preview, loss_chunk):
            seen.append((int(x.item()), preview))
            if len(seen) == 2:
                raise torch.cuda.OutOfMemoryError("out of memory")
            return m.weight * x.float().mean() * scale, [int(x.item())] if preview else []

        with mock.patch.object(client.cross_entropy, "_fwl", side_effect=fake_fwl), \
             mock.patch.object(client.mtp_hook, "_add_mtp", side_effect=lambda m, lo, *a, **k: lo):
            client.trainstep._train_step_safe(model, torch.tensor([[2]]), torch.tensor([[2]]), 1, False, None, 0.5, True, ladder, mock.Mock(), window=window)
            client.trainstep._train_step_safe(model, torch.tensor([[6]]), torch.tensor([[6]]), 1, False, None, 0.5, True, ladder, mock.Mock(), window=window)

        self.assertEqual(seen, [(2, True), (6, True), (2, False), (6, True)])
        self.assertEqual(len(window), 2)
        self.assertAlmostEqual(float(model.weight.grad.item()), 4.0)
        self.assertTrue(model.use_ckpt)
        self.assertTrue(model.use_loss_ckpt)
        ladder.step_down.assert_not_called()

    def test_v16_model_without_window_aborts_on_oom_with_prior_grads(self):
        import client

        class _TinyV16(nn.Module):
            _is_crowd_v17 = False
            use_ckpt = True
            use_loss_ckpt = True
            main_device = accel_device = torch.device("cpu")

            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(()))

        model = _TinyV16()
        model.weight.grad = torch.tensor(1.0)
        ladder = mock.Mock(loss_chunk=32)
        with mock.patch.object(client.cross_entropy, "_fwl", side_effect=torch.cuda.OutOfMemoryError("out of memory")):
            with self.assertRaises(client.errors.CohortMemoryAbort):
                client.trainstep._train_step_safe(model, torch.tensor([[6]]), torch.tensor([[6]]), 1, False, None, 0.5, False, ladder, mock.Mock(), window=None)
        self.assertIsNone(model.weight.grad)
        ladder.step_down.assert_not_called()

    def test_forced_adamw8bit_failure_raises_cohort_abort_instead_of_silent_fp32(self):
        import client

        fake_param = mock.MagicMock()
        fake_param.dim.return_value = 2
        fake_param.device = types.SimpleNamespace(type="cuda")

        fake_model = types.SimpleNamespace(
            engram=None,
            optim_offload=False,
            named_parameters=lambda: [("fc.weight", fake_param)],
        )

        broken_bnb = types.ModuleType("bitsandbytes")
        broken_bnb.optim = types.SimpleNamespace(AdamW8bit=mock.Mock(side_effect=RuntimeError("bnb cuda fail")))

        with mock.patch.dict(sys.modules, {"bitsandbytes": broken_bnb}), \
             mock.patch.object(client.device_state, "train_backend", "CUDA"), \
             mock.patch.object(client.optim_capability, "_predict_optim", return_value="adamw8bit"):
            with self.assertRaises(client.errors.CohortAbort):
                client.adamw._build_optimizers(fake_model, lr=1e-4, force_mode="adamw8bit", force_lr=True)

    def test_native_adamw8bit_failure_logs_warning_and_falls_back_to_fp32(self):
        import client

        fake_param = nn.Parameter(torch.ones(2, 2))
        real_dev = types.SimpleNamespace(type="cuda")

        class _FakeParamProxy:
            def __init__(self, p):
                self._p = p
                self.device = real_dev
            def dim(self):
                return self._p.dim()

        # Use a real CPU parameter in the AdamW fallback via a tiny shim on torch.optim.AdamW
        fake_model = types.SimpleNamespace(
            engram=None,
            optim_offload=False,
            named_parameters=lambda: [("fc.weight", _FakeParamProxy(fake_param))],
        )
        broken_bnb = types.ModuleType("bitsandbytes")
        broken_bnb.optim = types.SimpleNamespace(AdamW8bit=mock.Mock(side_effect=RuntimeError("bnb unavailable")))
        dummy_opt = mock.Mock()

        with mock.patch.dict(sys.modules, {"bitsandbytes": broken_bnb}), \
             mock.patch.object(client.device_state, "train_backend", "CUDA"), \
             mock.patch.object(client.optim_capability, "_predict_optim", return_value="adamw8bit"), \
             mock.patch.object(client.adamw.torch.optim, "AdamW", return_value=dummy_opt) as fp32_opt, \
             self.assertLogs("client", level="WARNING") as cm:
            ob, _ = client.adamw._build_optimizers(fake_model, lr=1e-4, force_mode=None, force_lr=False)
        fp32_opt.assert_called_once()
        self.assertEqual(ob.opts, [dummy_opt])
        self.assertTrue(any("falling back to FP32 AdamW" in msg for msg in cm.output))


if __name__ == "__main__":
    unittest.main()
