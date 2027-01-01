"""Offload-aware batch sizing, cohort pre-degrade, and model-build OOM fallback."""
from __future__ import annotations

import contextlib
import shutil
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from support import stub_client

C, _TMP = stub_client._load_client()


def tearDownModule():
    shutil.rmtree(_TMP, ignore_errors=True)

V17_CFG = {
    "architecture": "CrowdV17",
    "modelVersion": "v1.7",
    "dim": 1536,
    "vocabSize": 65536,
    "mlpHidden": 4352,
    "numEntryLayers": 6,
    "numCoreLayers": 8,
    "numExitLayers": 6,
    "numLoops": 2,
    "maxSeqLen": 4096,
    "engramBuckets": 683593,
    "engramDim": 512,
    "mtpWeight": 0.2,
    "weightTying": True,
    "chunkedCeTokens": 1024,
}


class _FakeTensor:
    def __init__(self, n):
        self._n = n

    def numel(self):
        return self._n


class _FakeHB:
    def __init__(self, *a, **kw):
        self.tid = None

    def start(self):
        pass

    def should_stop(self):
        return False

    def close(self):
        return None


class _FakeDataset:
    def __init__(self, *a, **kw):
        self.ci = 0
        self.off = 0
        self.sub_size = 100
        self.chunk_size = 100
        self.n = 10


class EstimateAndBatchSizingOffloadTests(unittest.TestCase):
    def test_v16_offload_drops_fp32_optimizer_state_from_vram_estimate_and_batch_size(self):
        std_bytes = C.memory_estimate.estimate_vram_bytes(2, 2048, u8=False, offload=False)
        off_bytes = C.memory_estimate.estimate_vram_bytes(2, 2048, u8=False, offload=True)
        expected_saved = (
            C.config.VOCAB_SIZE * C.config.DIM
            + C.config.N_LAYERS * C.memory_estimate._bytes_per_block_params()
        ) * 8
        self.assertEqual(std_bytes - off_bytes, expected_saved)

        with mock.patch.object(C.device_state, "train_backend", "CUDA"), \
             mock.patch.dict(C.device_state.memory_config, {"ram_gb": 10.0, "unified": False}):
            self.assertEqual(C.batch_sizing.recommend_batch_size(2048, force_mode="adamw32", offload=False), 1)
            self.assertGreaterEqual(C.batch_sizing.recommend_batch_size(2048, force_mode="adamw32", offload=True), 2)
            # 8-bit AdamW never uses offload, so offload=True must not drop 8-bit state.
            self.assertEqual(
                C.batch_sizing.recommend_batch_size(2048, force_mode="adamw8bit", offload=True),
                C.batch_sizing.recommend_batch_size(2048, force_mode="adamw8bit", offload=False),
            )

        with mock.patch.object(C.device_state, "train_backend", "CUDA"), \
             mock.patch.dict(C.device_state.memory_config, {"ram_gb": 6.0, "unified": False}):
            self.assertEqual(C.batch_sizing.recommend_batch_size(2048, force_mode="adamw32", offload=True), 1)

    def test_v17_offload_drops_fp32_optimizer_state_from_vram_estimate_and_batch_size(self):
        std_bytes = C.batch_sizing.estimate_vram_bytes_v17(2, 4096, u8=False, model_cfg=V17_CFG, offload=False)
        off_bytes = C.batch_sizing.estimate_vram_bytes_v17(2, 4096, u8=False, model_cfg=V17_CFG, offload=True)
        self.assertLess(off_bytes, std_bytes)

        for ram_gb in (12.0, 13.0):
            with self.subTest(ram_gb=ram_gb), \
                 mock.patch.object(C.device_state, "train_backend", "CUDA"), \
                 mock.patch.dict(C.device_state.memory_config, {"ram_gb": ram_gb, "unified": False}):
                self.assertEqual(
                    C.batch_sizing.recommend_batch_size_v17(
                        4096, force_mode="adamw32", model_cfg=V17_CFG, offload=False, act_bytes=4
                    ),
                    1,
                )
                self.assertGreaterEqual(
                    C.batch_sizing.recommend_batch_size_v17(
                        4096, force_mode="adamw32", model_cfg=V17_CFG, offload=True, act_bytes=4
                    ),
                    2,
                )
                self.assertEqual(
                    C.batch_sizing.recommend_batch_size_v17(
                        4096, force_mode="adamw8bit", model_cfg=V17_CFG, offload=True, act_bytes=4
                    ),
                    C.batch_sizing.recommend_batch_size_v17(
                        4096, force_mode="adamw8bit", model_cfg=V17_CFG, offload=False, act_bytes=4
                    ),
                )

        # 8 GB cards still cannot fit bs=2 in FP32 even with optimizer offload, so pre-degrade stays active.
        with mock.patch.object(C.device_state, "train_backend", "CUDA"), \
             mock.patch.dict(C.device_state.memory_config, {"ram_gb": 8.0, "unified": False}):
            self.assertEqual(
                C.batch_sizing.recommend_batch_size_v17(
                    4096, force_mode="adamw32", model_cfg=V17_CFG, offload=True, act_bytes=4
                ),
                1,
            )


class BuildWithOomRetryFallbackTests(unittest.TestCase):
    def test_offload_build_oom_restores_fallback_predegrade(self):
        calls = []
        sentinel = object()

        def fake_build(*args, **kwargs):
            calls.append((kwargs["force_head_cpu"], kwargs["optim_offload"]))
            if len(calls) == 1:
                raise RuntimeError("CUDA out of memory")
            return sentinel

        logs = []
        with mock.patch.object(C.accel, "_clear_accel_cache"), \
             mock.patch.object(C.accel, "_is_oom", return_value=True), \
             mock.patch.object(C.model_build, "_build_model", side_effect=fake_build):
            model, bs = C.model_build.build_with_oom_retry(
                None, None, lambda kind, msg: logs.append((kind, msg)),
                bs=2, sl=4096, u8_override=False, act_bytes_override=4,
                predegrade=False, offload=True, cohort_mode=True, cc_bs=2,
                autocast=(False, None), model_cfg=V17_CFG, fallback_predegrade=True,
            )

        self.assertIs(model, sentinel)
        self.assertEqual(bs, 2)
        self.assertEqual(calls, [(False, True), (True, False)])
        self.assertTrue(any("retrying with the standard placement" in msg for _, msg in logs))

    def test_offload_build_oom_without_fallback_predegrade_preserves_predegrade(self):
        calls = []
        sentinel = object()

        def fake_build(*args, **kwargs):
            calls.append((kwargs["force_head_cpu"], kwargs["optim_offload"]))
            if len(calls) == 1:
                raise RuntimeError("CUDA out of memory")
            return sentinel

        with mock.patch.object(C.accel, "_clear_accel_cache"), \
             mock.patch.object(C.accel, "_is_oom", return_value=True), \
             mock.patch.object(C.model_build, "_build_model", side_effect=fake_build):
            model, _ = C.model_build.build_with_oom_retry(
                None, None, lambda *a: None,
                bs=2, sl=2048, u8_override=False, act_bytes_override=4,
                predegrade=False, offload=True, cohort_mode=True, cc_bs=2,
            )

        self.assertIs(model, sentinel)
        self.assertEqual(calls, [(False, True), (False, False)])


class RoundOffloadPredegradeTests(unittest.TestCase):
    def _run_to_build(self, *, ram_gb, is_v17, offload_decision, cc_bs=2):
        md = {
            "taskId": "task-1",
            "globalStep": 5,
            "currentRound": 1,
            "modelSize": 16,
            "engramParams": 0,
            "weights": {"source": "huggingface"},
            "datasetConfig": {"tokensPerSample": (4096 if is_v17 else 2048) + 1},
            "crossCheck": {
                "enabled": True,
                "targetSeed": 42,
                "targetLocalSteps": 10,
                "targetBatchSize": cc_bs,
                "targetAccumSteps": 8,
                "targetAutocast": "fp32",
                "targetOptimizer": "adamw_fp32",
                "targetDeltaNetKernel": "torch",
            },
        }
        if is_v17:
            md["modelConfig"] = dict(V17_CFG)
        rs = {"current_round": 1, "max_round_hours": 2.0, "round_elapsed_hours": 0.0}
        logs = []
        build_mock = mock.Mock(return_value=(None, cc_bs))

        patches = [
            mock.patch.object(C.device_state, "train_backend", "CUDA"),
            mock.patch.object(C.device_state, "train_device", SimpleNamespace(type="cuda", index=0)),
            mock.patch.dict(C.device_state.memory_config, {"ram_gb": ram_gb, "unified": False}),
            mock.patch.object(C.config, "USE_HF_WEIGHTS", True),
            mock.patch.object(C.config, "ENGRAM_ACTIVE", False),
            mock.patch.object(C.round_wait, "wait_for_round", return_value=rs),
            mock.patch.object(C.heartbeat, "HeartbeatManager", _FakeHB),
            mock.patch.object(C.task_fetch, "fetch_task_metadata", return_value=md),
            mock.patch.object(C.weights, "fetch_weights_from_hf", return_value=(_FakeTensor(16), None)),
            mock.patch.object(C.hf_cache, "prune_hf_cache"),
            mock.patch.object(C.hardware, "_check_arch_and_warn", return_value=True),
            mock.patch.object(C.round_autocast, "resolve", return_value=(False, None, True)),
            mock.patch.object(C.tokenizer, "start_v17_tokenizer_loader"),
            mock.patch.object(C.dataset, "StreamingShardDataset", _FakeDataset),
            mock.patch.dict(C.batch_sizing._BS_STATE, {"declared": 0, "declared_v17": 0, "downscales": 0}),
            mock.patch.object(C.offload_plan, "decide", return_value=offload_decision),
            mock.patch.object(C.model_build, "build_with_oom_retry", build_mock),
            mock.patch.object(C.heap, "_trim_heap"),
            mock.patch.object(C.heap, "_rss_gb", return_value=0.0),
            mock.patch.object(C.accel, "_clear_accel_cache"),
        ]
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            C.rounds.run_single_round_wrapper(
                "https://coord.invalid", None, threading.Event(), lambda k, m: logs.append((k, m))
            )
            declared = dict(C.batch_sizing._BS_STATE)
        return build_mock, logs, declared

    def test_v17_cohort_with_offload_skips_predegrade_on_12gb_card_and_keeps_declared_bs(self):
        build_mock, logs, declared = self._run_to_build(ram_gb=12.0, is_v17=True, offload_decision=True)
        build_mock.assert_called_once()
        args = build_mock.call_args.args
        kwargs = build_mock.call_args.kwargs
        # Positional args: (iw, ie, emit, bs, sl, u8_override, act_bytes_override, predegrade, offload, cohort_mode, cc_bs)
        self.assertEqual(args[3], 2)
        self.assertFalse(args[7])   # predegrade cleared because bs=2 fits with offload
        self.assertTrue(args[8])    # offload
        self.assertTrue(kwargs["fallback_predegrade"])
        self.assertEqual(declared["declared"], 1)
        self.assertEqual(declared["declared_v17"], 1)
        self.assertFalse(any("pre-degrading" in str(m) for k, m in logs if k == "log"))

    def test_v17_cohort_with_offload_still_predegrades_on_8gb_card(self):
        build_mock, logs, _ = self._run_to_build(ram_gb=8.0, is_v17=True, offload_decision=True)
        build_mock.assert_called_once()
        args = build_mock.call_args.args
        kwargs = build_mock.call_args.kwargs
        self.assertTrue(args[7])    # 8 GB still cannot fit bs=2 even with offload
        self.assertTrue(args[8])
        self.assertTrue(kwargs["fallback_predegrade"])
        self.assertTrue(any("with offload); pre-degrading the head placement" in str(m) for k, m in logs if k == "log"))

    def test_v17_cohort_without_offload_still_predegrades_on_12gb_card(self):
        build_mock, logs, _ = self._run_to_build(ram_gb=12.0, is_v17=True, offload_decision=False)
        build_mock.assert_called_once()
        args = build_mock.call_args.args
        kwargs = build_mock.call_args.kwargs
        self.assertTrue(args[7])
        self.assertFalse(args[8])
        self.assertTrue(kwargs["fallback_predegrade"])
        self.assertTrue(any("exceeds local estimate (bs=1); pre-degrading the head placement" in str(m) for k, m in logs if k == "log"))

    def test_v16_cohort_with_offload_skips_predegrade_on_10gb_card(self):
        build_mock, logs, declared = self._run_to_build(ram_gb=10.0, is_v17=False, offload_decision=True)
        build_mock.assert_called_once()
        args = build_mock.call_args.args
        kwargs = build_mock.call_args.kwargs
        self.assertFalse(args[7])
        self.assertTrue(args[8])
        self.assertTrue(kwargs["fallback_predegrade"])
        self.assertEqual(declared["declared"], 1)
        self.assertFalse(any("pre-degrading" in str(m) for k, m in logs if k == "log"))

    def test_multigpu_uses_std_predegrade_when_build_fell_back_off_offload(self):
        for model_offload, expected_force_head_cpu in ((False, True), (True, False)):
            with self.subTest(model_offload=model_offload):
                stop = threading.Event()
                stop.set()  # return cleanly right after multi_runner setup
                fake_model = SimpleNamespace(
                    main_device=SimpleNamespace(type="cuda", index=0),
                    backend_name="CUDA",
                    head_on_gpu=model_offload,
                    gpu_layers=20,
                    gpu_layer_set=set(range(20)),
                    blocks=[None] * 20,
                    loss_chunk_hint=1024,
                    optim_offload=model_offload,
                    engram_on_gpu=False,
                    paradigm_obj=None,
                    _is_crowd_v17=True,
                    model_cfg=dict(V17_CFG),
                )
                runner_cls = mock.Mock(return_value=SimpleNamespace(active=False, close=lambda: None))
                md = {
                    "taskId": "task-mgpu",
                    "globalStep": 5,
                    "currentRound": 1,
                    "modelSize": 16,
                    "engramParams": 0,
                    "weights": {"source": "huggingface"},
                    "datasetConfig": {"tokensPerSample": 4097},
                    "modelConfig": dict(V17_CFG),
                    "crossCheck": {
                        "enabled": True,
                        "targetSeed": 42,
                        "targetLocalSteps": 10,
                        "targetBatchSize": 2,
                        "targetAccumSteps": 8,
                        "targetAutocast": "fp32",
                        "targetOptimizer": "adamw_fp32",
                        "targetDeltaNetKernel": "torch",
                    },
                }
                rs = {"current_round": 1, "max_round_hours": 2.0, "round_elapsed_hours": 0.0}
                fake_opt = SimpleNamespace(opts=[], param_groups=[{"lr": 1e-4}])
                fake_uck = SimpleNamespace(load=lambda *a, **kw: None, clear=lambda: None)
                patches = [
                    mock.patch.object(C.storage, "_MULTI_GPU_INDICES", [0, 1]),
                    mock.patch.object(C.device_state, "train_backend", "CUDA"),
                    mock.patch.object(C.device_state, "train_device", SimpleNamespace(type="cuda", index=0)),
                    mock.patch.dict(C.device_state.memory_config, {"ram_gb": 12.0, "unified": False}),
                    mock.patch.object(C.config, "USE_HF_WEIGHTS", True),
                    mock.patch.object(C.config, "ENGRAM_ACTIVE", False),
                    mock.patch.object(C.round_wait, "wait_for_round", return_value=rs),
                    mock.patch.object(C.heartbeat, "HeartbeatManager", _FakeHB),
                    mock.patch.object(C.task_fetch, "fetch_task_metadata", return_value=md),
                    mock.patch.object(C.weights, "fetch_weights_from_hf", return_value=(_FakeTensor(16), None)),
                    mock.patch.object(C.hf_cache, "prune_hf_cache"),
                    mock.patch.object(C.hardware, "_check_arch_and_warn", return_value=True),
                    mock.patch.object(C.round_autocast, "resolve", return_value=(False, None, True)),
                    mock.patch.object(C.tokenizer, "start_v17_tokenizer_loader"),
                    mock.patch.object(C.dataset, "StreamingShardDataset", _FakeDataset),
                    mock.patch.dict(C.batch_sizing._BS_STATE, {"declared": 0, "declared_v17": 0, "downscales": 0}),
                    mock.patch.object(C.offload_plan, "decide", return_value=True),
                    mock.patch.object(C.offload_plan, "_available_training_ram", return_value=None),
                    mock.patch.object(C.model_build, "build_with_oom_retry", return_value=(fake_model, 2)),
                    mock.patch.object(C.adamw, "_build_optimizers", return_value=(fake_opt, fake_opt)),
                    mock.patch.object(C.unit_checkpoint.UnitCheckpoint, "from_env", return_value=fake_uck),
                    mock.patch.object(C.multigpu, "_MultiGpuMicrobatchRunner", runner_cls),
                    mock.patch.object(C.heap, "_trim_heap"),
                    mock.patch.object(C.heap, "_rss_gb", return_value=0.0),
                    mock.patch.object(C.accel, "_clear_accel_cache"),
                ]
                with contextlib.ExitStack() as stack:
                    for p in patches:
                        stack.enter_context(p)
                    C.rounds.run_single_round_wrapper("https://coord.invalid", None, stop, lambda *a: None)
                runner_cls.assert_called_once()
                # Positional arg 8 is force_head_cpu
                self.assertEqual(runner_cls.call_args.args[8], expected_force_head_cpu)


if __name__ == "__main__":
    unittest.main()
