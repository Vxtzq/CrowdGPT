"""Regression tests for unified ModelSpec, VRAM estimation, placement and offload propagation.

Standard library only (uses stub_client so CI runs it with or without torch).
"""
from __future__ import annotations

import ast
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from support import stub_client as base
from support.client_files import CLIENT_PACKAGE

client = base.client
GiB = 1024 ** 3

DEFAULT_V17_CFG = {
    "architecture": "CrowdV17",
    "modelVersion": "v1.7",
    "dim": 1536,
    "vocabSize": 65536,
    "mlpHidden": 4352,
    "numEntryLayers": 6,
    "numCoreLayers": 8,
    "numExitLayers": 6,
    "numLoops": 2,
    "engramBuckets": 683593,
    "engramDim": 512,
    "mtpWeight": 0.2,
    "weightTying": True,
    "chunkedCeTokens": 1024,
}


class ModelSpecTests(unittest.TestCase):
    def test_v16_spec_matches_config_and_host_ram_spec(self):
        cfg = client.config
        me = client.memory_estimate
        for model_cfg in (None, {}, {"architecture": "SotaGPT"}):
            with self.subTest(model_cfg=model_cfg):
                spec = me.ModelSpec.from_config(model_cfg)
                self.assertFalse(spec.is_v17)
                self.assertEqual(spec.dim, cfg.DIM)
                self.assertEqual(spec.vocab_size, cfg.VOCAB_SIZE)
                self.assertEqual(spec.mlp_hidden, cfg.MLP_HIDDEN)
                self.assertEqual(spec.n_phys_layers, cfg.N_LAYERS)
                self.assertEqual(spec.n_eff_layers, cfg.N_LAYERS)
                self.assertEqual(spec.head_params, cfg.VOCAB_SIZE * cfg.DIM)
                self.assertEqual(spec.per_block_params, me._bytes_per_block_params())
                self.assertEqual(spec.extra_params, 0)
                self.assertEqual(spec.dense_params, spec.head_params + cfg.N_LAYERS * spec.per_block_params)
                self.assertEqual(spec.model_flat_bytes, cfg.EXPECTED_MODEL_BYTES)
                self.assertEqual(spec.engram_size, cfg.EXPECTED_ENGRAM_SIZE)
                self.assertEqual(spec.engram_flat_bytes, cfg.EXPECTED_ENGRAM_BYTES)
                self.assertEqual(spec.default_ce_chunk, cfg.LOSS_CHUNK)

                ram_spec = client.offload_plan._host_ram_spec(model_cfg)
                self.assertEqual(ram_spec, {
                    "n_layers": spec.n_phys_layers,
                    "head_params": spec.head_params,
                    "per_block": spec.per_block_params,
                    "extra_params": spec.extra_params,
                    "dense_params": spec.dense_params,
                    "model_flat_bytes": spec.model_flat_bytes,
                    "engram_size": spec.engram_size,
                    "engram_flat_bytes": spec.engram_flat_bytes,
                })

        with self.assertRaises(AttributeError):
            me.ModelSpec.from_config(None).dim = 1

    def test_v17_spec_defaults_and_minimal_dicts(self):
        me = client.memory_estimate
        full = me.ModelSpec.from_config(DEFAULT_V17_CFG)
        self.assertTrue(full.is_v17)
        self.assertEqual(full.dim, 1536)
        self.assertEqual(full.vocab_size, 65536)
        self.assertEqual(full.mlp_hidden, 4352)
        self.assertEqual(full.n_phys_layers, 20)
        self.assertEqual(full.n_eff_layers, 28)
        self.assertEqual(full.head_params, 65536 * 1536)
        self.assertEqual(full.per_block_params, 27_743_405)
        self.assertEqual(full.extra_params, 5_517_837)
        self.assertEqual(full.dense_params, 661_049_233)
        self.assertEqual(full.dense_params, full.head_params + 20 * full.per_block_params + full.extra_params)
        self.assertEqual(full.model_flat_bytes, full.dense_params * 2)
        self.assertEqual(full.engram_size, 683593 * 512)
        self.assertEqual(full.engram_flat_bytes, full.engram_size * 2)
        self.assertEqual(full.default_ce_chunk, 1024)

        for minimal in (
            {"architecture": "CrowdV17"},
            {"modelVersion": "v1.7"},
            {"modelVersion": "1.7"},
        ):
            with self.subTest(minimal=minimal):
                self.assertEqual(me.ModelSpec.from_config(minimal), full)
                ram_spec = client.offload_plan._host_ram_spec(minimal)
                self.assertEqual(ram_spec["n_layers"], 20)
                self.assertEqual(ram_spec["dense_params"], full.dense_params)
                self.assertEqual(ram_spec["engram_size"], full.engram_size)

    def test_v17_spec_respects_weight_tying_mtp_engram_and_ce_chunk(self):
        me = client.memory_estimate
        base_spec = me.ModelSpec.from_config(DEFAULT_V17_CFG)

        untied = me.ModelSpec.from_config({**DEFAULT_V17_CFG, "weightTying": False})
        self.assertEqual(untied.head_params, base_spec.head_params * 2)
        self.assertEqual(untied.dense_params - base_spec.dense_params, base_spec.head_params)
        self.assertEqual(untied.model_flat_bytes, untied.dense_params * 2)

        no_mtp = me.ModelSpec.from_config({**DEFAULT_V17_CFG, "mtpWeight": 0})
        self.assertEqual(base_spec.extra_params - no_mtp.extra_params, 2 * 1536 * 1536 + 3 * 1536)

        no_eng = me.ModelSpec.from_config({**DEFAULT_V17_CFG, "engramBuckets": 0})
        self.assertEqual(no_eng.engram_size, 0)
        self.assertEqual(no_eng.engram_flat_bytes, 0)
        self.assertEqual(base_spec.extra_params - no_eng.extra_params, 512 + 512 * 1536 + 1)

        custom = me.ModelSpec.from_config({
            **DEFAULT_V17_CFG,
            "engramDim": 256,
            "effectiveLayers": 36,
            "chunkedCeTokens": 512,
        })
        self.assertEqual(custom.engram_size, 683593 * 256)
        self.assertEqual(custom.n_eff_layers, 36)
        self.assertEqual(custom.default_ce_chunk, 512)

        tiny_ce = me.ModelSpec.from_config({**DEFAULT_V17_CFG, "chunkedCeTokens": 16})
        self.assertEqual(tiny_ce.default_ce_chunk, 32)

    def test_vram_estimate_exact_parity_for_v16_and_v17(self):
        cfg = client.config
        me = client.memory_estimate
        bs, sl = 2, 2048
        per_block = me._bytes_per_block_params()
        head_params = cfg.VOCAB_SIZE * cfg.DIM
        for u8 in (True, False):
            for offload in (False, True):
                opt_b = 0 if offload else (2 if u8 else 8)
                expected_v16 = int(
                    (head_params + cfg.N_LAYERS * per_block) * (4 + 4 + opt_b)
                    + cfg.N_LAYERS * bs * sl * cfg.DIM * 4
                    + bs * sl * (cfg.DIM * 12 + cfg.MLP_HIDDEN * 3) * 4
                    + bs * cfg.LOSS_CHUNK * cfg.VOCAB_SIZE * 4
                    + int(cfg.ALLOCATOR_RESERVE_GB * GiB)
                )
                self.assertEqual(me.estimate_vram_bytes(bs, sl, u8, offload=offload), expected_v16)

        spec17 = me.ModelSpec.from_config(DEFAULT_V17_CFG)
        for u8 in (True, False):
            for offload in (False, True):
                for act_bytes in (4, 2):
                    opt_b = 0 if offload else (2 if u8 else 8)
                    expected_v17 = int(
                        spec17.dense_params * (4 + 4 + opt_b)
                        + 28 * 2 * 4096 * 1536 * 4
                        + 2 * 4096 * (1536 * 14 + 4352 * 3) * act_bytes
                        + min(2 * 4096, 1024) * 65536 * 4 * 2
                        + int(cfg.ALLOCATOR_RESERVE_GB * GiB)
                    )
                    self.assertEqual(
                        client.batch_sizing.estimate_vram_bytes_v17(
                            2, 4096, u8=u8, model_cfg=DEFAULT_V17_CFG, offload=offload, act_bytes=act_bytes
                        ),
                        expected_v17,
                    )
                    self.assertEqual(
                        me.estimate_vram_bytes_for_spec(spec17, 2, 4096, u8, offload=offload, act_bytes=act_bytes),
                        expected_v17,
                    )
        self.assertLess(
            me.estimate_vram_bytes_v17(2, 4096, u8=False, model_cfg=DEFAULT_V17_CFG, act_bytes=2),
            me.estimate_vram_bytes_v17(2, 4096, u8=False, model_cfg=DEFAULT_V17_CFG, act_bytes=4),
        )
        self.assertLess(
            me.estimate_vram_bytes(2, 2048, u8=False, act_bytes=2),
            me.estimate_vram_bytes(2, 2048, u8=False, act_bytes=4),
        )

    def test_v17_spec_exact_variants_and_invariant(self):
        me = client.memory_estimate
        variants = [
            {"useDeltanet": False},
            {"useDeltanet": True, "deltanetFullEvery": 2},
            {"weightTying": False},
            {"mtpWeight": 0.0},
            {"engramBuckets": 0},
            {"qkNorm": False},
            {"useLoopFilm": False},
            {"useValueResidual": False},
            {
                "dim": 64, "vocabSize": 128, "mlpHidden": 128,
                "nHeads": 4, "nKvHeads": 2, "headDim": 16,
                "numEntryLayers": 2, "numCoreLayers": 4, "numExitLayers": 2,
                "numLoops": 2, "maxLoops": 3, "engramBuckets": 100, "engramDim": 32,
            },
            {
                "dim": 64, "vocabSize": 128, "mlpHidden": 128,
                "nHeads": 4, "nKvHeads": 2, "headDim": 16,
                "numEntryLayers": 1, "numCoreLayers": 0, "numExitLayers": 1,
                "numLoops": 1, "maxLoops": 1, "engramBuckets": 0, "mtpWeight": 0,
            },
        ]
        for overrides in variants:
            with self.subTest(overrides=overrides):
                cfg = {**DEFAULT_V17_CFG, **overrides}
                spec = me.ModelSpec.from_config(cfg)
                self.assertEqual(
                    spec.dense_params,
                    spec.head_params + spec.n_phys_layers * spec.per_block_params + spec.extra_params,
                )
        base_spec = me.ModelSpec.from_config(DEFAULT_V17_CFG)
        no_dn = me.ModelSpec.from_config({**DEFAULT_V17_CFG, "useDeltanet": False})
        no_qk = me.ModelSpec.from_config({**DEFAULT_V17_CFG, "qkNorm": False})
        no_film = me.ModelSpec.from_config({**DEFAULT_V17_CFG, "useLoopFilm": False})
        no_vres = me.ModelSpec.from_config({**DEFAULT_V17_CFG, "useValueResidual": False})
        # Disabling DeltaNet switches 6 core blocks from DeltaNet to GQA (smaller with nKvHeads < nHeads).
        self.assertLess(no_dn.dense_params, base_spec.dense_params)
        # 14 full-attention blocks (6 entry + 2 core + 6 exit) * 2 * 96
        self.assertEqual(base_spec.dense_params - no_qk.dense_params, 14 * 2 * 96)
        # 8 core blocks * 2 * maxLoops(3) * dim(1536)
        self.assertEqual(base_spec.dense_params - no_film.dense_params, 8 * 2 * 3 * 1536)
        # 5 entry + 2 core attn + 6 exit = 13 v_res_alpha scalars
        self.assertEqual(base_spec.dense_params - no_vres.dense_params, 13)


class PlacementUnificationTests(unittest.TestCase):
    cuda = types.SimpleNamespace(type="cuda")
    cpu = types.SimpleNamespace(type="cpu")

    def test_v17_placement_matches_crowd_v17_wrapper_and_minimal_cfg(self):
        for backend in ("CUDA", "ROCM", "DIRECTML", "CPU"):
            dev = self.cpu if backend == "CPU" else self.cuda
            for budget in (5.0, 9.0, 14.0, 24.0):
                for u8 in (False, True):
                    for offload in (False, True):
                        p1 = client.placement._v17_plan_placement(
                            DEFAULT_V17_CFG, dev, backend, budget, bs=2, sl=4096, u8=u8, offload=offload,
                        )
                        p2 = client.crowd_v17._v17_plan_placement(
                            DEFAULT_V17_CFG, dev, backend, budget, bs=2, sl=4096, u8=u8, offload=offload,
                        )
                        p3 = client.placement._v17_plan_placement(
                            {"architecture": "CrowdV17"}, dev, backend, budget, bs=2, sl=4096, u8=u8, offload=offload,
                        )
                        self.assertEqual(p1, p2)
                        self.assertEqual(p1, p3)

    def test_v17_placement_respects_backend_clamps_and_loss_chunk_arg(self):
        # CPU returns (False, 0, min(lc, 256))
        self.assertEqual(
            client.placement._v17_plan_placement(DEFAULT_V17_CFG, self.cpu, "CPU", 40.0),
            (False, 0, 256),
        )
        # ROCm clamps chunkedCeTokens to 512
        _, _, rocm_lc = client.placement._v17_plan_placement(DEFAULT_V17_CFG, self.cuda, "ROCM", 40.0)
        self.assertEqual(rocm_lc, 512)
        # DirectML caps head_gpu=False, n<=2
        dml_head, dml_n, _ = client.placement._v17_plan_placement(DEFAULT_V17_CFG, self.cuda, "DIRECTML", 40.0)
        self.assertFalse(dml_head)
        self.assertLessEqual(dml_n, 2)
        # Explicit loss_chunk honored when chunkedCeTokens is absent from cfg
        _, _, custom_lc = client.placement._v17_plan_placement(
            {"architecture": "CrowdV17"}, self.cuda, "CUDA", 40.0, loss_chunk=512,
        )
        self.assertEqual(custom_lc, 512)

    def test_v17_placement_respects_weight_tying_mtp_and_engram_flags(self):
        spec_tied = client.memory_estimate.ModelSpec.from_config(DEFAULT_V17_CFG)
        opt_b = 2  # u8=True -> 10 B/param
        cd = 2
        blk_res = spec_tied.per_block_params * (4 + 4 + opt_b)
        head_res = spec_tied.head_params * (4 + 4 + opt_b)
        extra_res = spec_tied.extra_params * (4 + 4 + opt_b)
        fixed = (
            spec_tied.n_eff_layers * 1 * 4096 * spec_tied.dim * cd
            + 1 * 4096 * (spec_tied.dim * 10 + spec_tied.mlp_hidden * 2) * cd
            + spec_tied.per_block_params * cd * 2
            + extra_res
            + 1024 * spec_tied.vocab_size * 4 * 2
            + int(client.config.ALLOCATOR_RESERVE_GB * GiB)
        )
        # Exact budget to fit all 20 blocks + tied head (with small cushion), but NOT untied 2x head.
        budget_gb = (fixed + 20 * blk_res + head_res + 32 * 1024 ** 2) / GiB
        tied_plan = client.placement._v17_plan_placement(
            DEFAULT_V17_CFG, self.cuda, "CUDA", budget_gb, bs=1, sl=4096, u8=True, act_bytes=2,
        )
        untied_plan = client.placement._v17_plan_placement(
            {**DEFAULT_V17_CFG, "weightTying": False}, self.cuda, "CUDA", budget_gb, bs=1, sl=4096, u8=True, act_bytes=2,
        )
        self.assertEqual(tied_plan[:2], (True, 20))
        self.assertLess((untied_plan[0], untied_plan[1]), (tied_plan[0], tied_plan[1]))

        # Just shy of fitting all 20 blocks + tied head when MTP + engram proj are active;
        # disabling MTP and engramBuckets frees ~55 MiB (at 10 B/param) so all 20 blocks + head fit.
        tight_budget_gb = (fixed + 20 * blk_res + head_res - 16 * 1024 ** 2) / GiB
        with_extra = client.placement._v17_plan_placement(
            DEFAULT_V17_CFG, self.cuda, "CUDA", tight_budget_gb, bs=1, sl=4096, u8=True, act_bytes=2,
        )
        without_extra = client.placement._v17_plan_placement(
            {**DEFAULT_V17_CFG, "mtpWeight": 0, "engramBuckets": 0},
            self.cuda, "CUDA", tight_budget_gb, bs=1, sl=4096, u8=True, act_bytes=2,
        )
        self.assertLess(with_extra[1], 20)
        self.assertEqual(without_extra[:2], (True, 20))

    def test_offload_plan_has_no_model_or_crowd_v17_import(self):
        src = (CLIENT_PACKAGE / "device" / "offload_plan.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = [a.name for a in node.names]
                self.assertNotIn("crowd_v17", mod)
                self.assertFalse(mod.startswith("crowdgpt.client.model"), f"reverse import: {mod}")
                self.assertNotIn("crowd_v17", names)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("crowd_v17", alias.name)
                    self.assertFalse(alias.name.startswith("crowdgpt.client.model"), f"reverse import: {alias.name}")


class EngramGpuAndOffloadBugFixTests(unittest.TestCase):
    cuda = types.SimpleNamespace(type="cuda")

    def test_engram_gpu_enabled_uses_v17_estimate_and_respects_offload(self):
        me = client.memory_estimate
        # Pick bs=2, sl=4096, u8=True: v1.7 needs more VRAM than v1.6 (28 eff layers + 14*dim vs 24 + 12*dim),
        # or pick bs=1, sl=2048, u8=False: v1.6 has larger vocab (151k vs 65k) & 24 blocks so v1.6 > v1.7!
        v16_need = me.estimate_vram_bytes(2, 4096, True, offload=False)
        v17_need = me.estimate_vram_bytes_v17(2, 4096, u8=True, model_cfg=DEFAULT_V17_CFG, offload=False)
        self.assertNotEqual(v16_need, v17_need)
        mid_gb = ((v16_need + v17_need) / 2.0) / GiB + 2.0  # spare > 2 GiB only for the smaller model

        with mock.patch.dict(os.environ, {"CROWDGPT_ENGRAM_GPU": "1"}, clear=False), \
             mock.patch.dict(client.device_state.memory_config, {"ram_gb": mid_gb}):
            en_v16 = me._engram_gpu_enabled("ROCM", self.cuda, 2, 4096, True)
            en_v17 = me._engram_gpu_enabled("ROCM", self.cuda, 2, 4096, True, model_cfg=DEFAULT_V17_CFG)
        self.assertNotEqual(en_v16, en_v17)
        self.assertEqual(en_v16, (mid_gb * GiB - v16_need) > 2.0 * GiB)
        self.assertEqual(en_v17, (mid_gb * GiB - v17_need) > 2.0 * GiB)

        # Offload=True drops fp32 optimizer state so a mid-range budget enables GPU engram for both v1.6 and v1.7.
        for model_cfg, sl in ((None, 2048), (DEFAULT_V17_CFG, 4096)):
            with self.subTest(v17=bool(model_cfg)):
                spec = me.ModelSpec.from_config(model_cfg)
                need_std = me.estimate_vram_bytes_for_spec(spec, 1, sl, False, offload=False)
                need_off = me.estimate_vram_bytes_for_spec(spec, 1, sl, False, offload=True)
                budget_gb = ((need_std + need_off) / 2.0) / GiB + 2.0
                with mock.patch.dict(os.environ, {"CROWDGPT_ENGRAM_GPU": "1"}, clear=False), \
                     mock.patch.dict(client.device_state.memory_config, {"ram_gb": budget_gb}):
                    self.assertFalse(me._engram_gpu_enabled("ROCM", self.cuda, 1, sl, False, offload=False, model_cfg=model_cfg))
                    self.assertTrue(me._engram_gpu_enabled("ROCM", self.cuda, 1, sl, False, offload=True, model_cfg=model_cfg))

    def test_checkpoint_helpers_respect_offload(self):
        me = client.memory_estimate
        cfg = client.config
        bs, sl = 2, 2048
        # Block checkpointing: pick a budget between offload=True threshold and offload=False threshold.
        extra_blk = 1.25 * me._checkpoint_extra_bytes(bs, sl)
        th_off = (me.estimate_vram_bytes(bs, sl, False, offload=True) + extra_blk) / GiB
        th_std = (me.estimate_vram_bytes(bs, sl, False, offload=False) + extra_blk) / GiB
        mid_blk = (th_off + th_std) / 2.0
        with mock.patch.dict(client.device_state.memory_config, {"ram_gb": mid_blk}):
            self.assertTrue(me._initial_use_ckpt(False, cfg.N_LAYERS, True, False, bs, sl, False, offload=False))
            self.assertFalse(me._initial_use_ckpt(False, cfg.N_LAYERS, True, False, bs, sl, False, offload=True))

        # Loss-head checkpointing: pick a budget between offload=True and offload=False thresholds.
        extra_loss = 1.25 * me._loss_head_extra_bytes(bs, sl)
        lth_off = (me.estimate_vram_bytes(bs, sl, False, offload=True) + extra_loss) / GiB
        lth_std = (me.estimate_vram_bytes(bs, sl, False, offload=False) + extra_loss) / GiB
        mid_loss = (lth_off + lth_std) / 2.0
        with mock.patch.dict(client.device_state.memory_config, {"ram_gb": mid_loss}):
            self.assertTrue(me._initial_use_loss_ckpt(False, cfg.N_LAYERS, True, False, bs, sl, False, offload=False))
            self.assertFalse(me._initial_use_loss_ckpt(False, cfg.N_LAYERS, True, False, bs, sl, False, offload=True))

    def test_sotagpt_init_propagates_offload_to_all_vram_decisions(self):
        me = client.memory_estimate
        cfg = client.config
        bs, sl = 2, 2048
        # Budget where cache_streamed_params (spare > 2.5 GiB) flips False -> True when offload=True.
        need_std = me.estimate_vram_bytes(bs, sl, False, offload=False)
        need_off = me.estimate_vram_bytes(bs, sl, False, offload=True)
        cache_budget_gb = ((need_std + need_off) / 2.0) / GiB + 2.5

        def build(gpu_layers, ram_gb, optim_offload):
            with mock.patch.object(cfg, "ENGRAM_ACTIVE", True), \
                 mock.patch.dict(client.device_state.memory_config, {"ram_gb": ram_gb}), \
                 mock.patch.object(client.rotary, "precompute_freqs", return_value=(None, None)), \
                 mock.patch.object(client.transformer_block, "Block", return_value=mock.MagicMock()), \
                 mock.patch.object(client.engram, "EngramMemory", return_value=mock.MagicMock()), \
                 mock.patch.object(client.transformer.SotaGPT, "register_buffer", lambda *a, **kw: None, create=True), \
                 mock.patch.object(client.transformer.SotaGPT, "_place_head", lambda self: None), \
                 mock.patch.object(me, "_engram_gpu_enabled", wraps=me._engram_gpu_enabled) as eng_spy, \
                 mock.patch.object(me, "_initial_use_ckpt", wraps=me._initial_use_ckpt) as ckpt_spy, \
                 mock.patch.object(me, "_initial_use_loss_ckpt", wraps=me._initial_use_loss_ckpt) as lckpt_spy:
                model = client.transformer.SotaGPT(
                    "CUDA", self.cuda, gpu_layers=gpu_layers, bs=bs, sl=sl,
                    u8_override=False, optim_offload=optim_offload,
                )
            return model, eng_spy, ckpt_spy, lckpt_spy

        m_std, eng_std, ckpt_std, lckpt_std = build(cfg.N_LAYERS - 1, cache_budget_gb, False)
        m_off, eng_off, ckpt_off, lckpt_off = build(cfg.N_LAYERS - 1, cache_budget_gb, True)
        self.assertFalse(m_std.cache_streamed_params)
        self.assertTrue(m_off.cache_streamed_params)
        self.assertEqual(eng_std.call_args.kwargs["offload"], False)
        self.assertEqual(eng_off.call_args.kwargs["offload"], True)
        self.assertEqual(ckpt_std.call_args.kwargs["offload"], False)
        self.assertEqual(ckpt_off.call_args.kwargs["offload"], True)
        self.assertEqual(lckpt_std.call_args.kwargs["offload"], False)
        self.assertEqual(lckpt_off.call_args.kwargs["offload"], True)

        # Fully resident model: offload=True lets loss-head checkpointing turn off at the intermediate budget.
        extra_loss = 1.25 * me._loss_head_extra_bytes(bs, sl)
        mid_loss = ((need_std + need_off) / 2.0 + extra_loss) / GiB
        m_res_std, _, _, _ = build(cfg.N_LAYERS, mid_loss, False)
        m_res_off, _, _, _ = build(cfg.N_LAYERS, mid_loss, True)
        self.assertTrue(m_res_std.use_loss_ckpt)
        self.assertFalse(m_res_off.use_loss_ckpt)

    def test_crowd_v17_init_passes_offload_and_model_cfg_to_engram_gpu_enabled(self):
        me = client.memory_estimate
        small_cfg = {
            **DEFAULT_V17_CFG,
            "dim": 64, "vocabSize": 128, "mlpHidden": 128,
            "nHeads": 4, "nKvHeads": 2, "headDim": 16,
            "numEntryLayers": 1, "numCoreLayers": 1, "numExitLayers": 1,
            "numLoops": 1, "maxLoops": 1, "engramBuckets": 0,
        }
        with mock.patch.object(client.config, "ENGRAM_ACTIVE", True), \
             mock.patch.object(client.crowd_v17, "_v17_plan_placement", return_value=(True, 3, 1024)), \
             mock.patch.object(client.crowd_v17, "_v17_initial_ckpt_plan", return_value=(3, True)), \
             mock.patch.object(client.crowd_v17, "_v17_build_rope_tables", return_value=(None, None)), \
             mock.patch.object(client.crowd_v17.CrowdV17, "register_buffer", lambda *a, **kw: None, create=True), \
             mock.patch.object(client.crowd_v17.CrowdV17, "_place_modules", lambda self: None), \
             mock.patch.object(client.crowd_v17.CrowdV17, "_ckpt_eff_order", lambda self: [0, 1, 2]), \
             mock.patch.object(me, "_engram_gpu_enabled", return_value=False) as eng_spy:
            model = client.crowd_v17.CrowdV17(
                "ROCM", self.cuda, model_cfg=small_cfg, bs=2, sl=4096,
                u8_override=False, optim_offload=True, deltanet_kernel="torch",
            )
        eng_spy.assert_called_once()
        self.assertTrue(eng_spy.call_args.kwargs["offload"])
        self.assertIs(eng_spy.call_args.kwargs["model_cfg"], model.model_cfg)
        self.assertTrue(me._is_v17_cfg(model.model_cfg))


class DeduplicatedBatchSizingTests(unittest.TestCase):
    def test_rocm_fraction_cap_and_cpu_cap_match_across_v16_and_v17(self):
        for fn in (
            lambda **kw: client.batch_sizing.recommend_batch_size(2048, **kw),
            lambda **kw: client.batch_sizing.recommend_batch_size_v17(4096, model_cfg=DEFAULT_V17_CFG, **kw),
        ):
            with mock.patch.object(client.device_state, "train_backend", "CPU"), \
                 mock.patch.dict(client.device_state.memory_config, {"ram_gb": 512.0, "unified": False}):
                self.assertEqual(fn(force_mode="adamw8bit"), 2)

            with mock.patch.object(client.device_state, "train_backend", "ROCM"), \
                 mock.patch.dict(client.device_state.memory_config, {"ram_gb": 512.0, "unified": False}), \
                 mock.patch.dict(os.environ, {"CROWDGPT_ROCM_BATCH": "4", "CROWDGPT_ROCM_VRAM_FRACTION": "0.85"}):
                self.assertEqual(fn(force_mode="adamw8bit"), 4)

    def test_v17_bf16_act_bytes_and_autodetect(self):
        cfg = {"architecture": "CrowdV17"}
        with mock.patch.object(client.device_state, "train_backend", "CUDA"), \
             mock.patch.dict(client.device_state.memory_config, {"ram_gb": 13.58, "unified": False}):
            # Keeping the 28-layer residual stream in FP32 and scaling block working-set
            # activations with act_bytes gives bs=2 (12.69 GiB BF16, 13.22 GiB FP32) at
            # 13.58 GiB without over-declaring bs=4 (14.53 GiB BF16).
            self.assertEqual(
                client.batch_sizing.recommend_batch_size_v17(4096, force_mode="adamw32", model_cfg=cfg, act_bytes=2),
                2,
            )
            self.assertEqual(
                client.batch_sizing.recommend_batch_size_v17(4096, force_mode="adamw32", model_cfg=cfg, act_bytes=4),
                2,
            )
            # A realistic 12 GB card (~10.5 GiB usable) stays at bs=2 in adamw8bit BF16 (9.00 GiB; bs=4 is 10.84 GiB).
            with mock.patch.dict(client.device_state.memory_config, {"ram_gb": 10.5, "unified": False}):
                self.assertEqual(
                    client.batch_sizing.recommend_batch_size_v17(4096, force_mode="adamw8bit", model_cfg=cfg, act_bytes=2),
                    2,
                )
            # At 12.6 GiB, bs=2 with adamw32 + BF16 (12.69 GiB) does not fit.
            with mock.patch.dict(client.device_state.memory_config, {"ram_gb": 12.6, "unified": False}):
                self.assertEqual(
                    client.batch_sizing.recommend_batch_size_v17(4096, force_mode="adamw32", model_cfg=cfg, act_bytes=2),
                    1,
                )
            # At 13.0 GiB, BF16 fits bs=2 (12.69 GiB) while FP32 drops to bs=1 (13.22 GiB).
            with mock.patch.dict(client.device_state.memory_config, {"ram_gb": 13.0, "unified": False}):
                with mock.patch.object(client.accel, "_pick_autocast", return_value=(True, "bf16")):
                    self.assertEqual(
                        client.batch_sizing.recommend_batch_size_v17(4096, force_mode="adamw32", model_cfg=cfg),
                        2,
                    )
                with mock.patch.object(client.accel, "_pick_autocast", return_value=(False, None)):
                    self.assertEqual(
                        client.batch_sizing.recommend_batch_size_v17(4096, force_mode="adamw32", model_cfg=cfg),
                        1,
                    )
                with mock.patch.object(client.accel, "_pick_autocast", side_effect=RuntimeError("no torch")):
                    self.assertEqual(
                        client.batch_sizing.recommend_batch_size_v17(4096, force_mode="adamw32", model_cfg=cfg),
                        1,
                    )

    def test_client_headers_passes_act_bytes_to_v17_batch_sizing(self):
        cases = (
            ((True, "bf16"), False, 2),
            ((False, None), False, 4),
            ((True, "bf16"), True, 4),  # heterogeneous multi-GPU forces fp32
        )
        for pick_res, hetero, expected_act_bytes in cases:
            with self.subTest(pick_res=pick_res, hetero=hetero), \
                 mock.patch.object(client.device_state, "train_backend", "CUDA"), \
                 mock.patch.dict(client.device_state.memory_config, {"ram_gb": 16.0, "unified": False}), \
                 mock.patch.object(client.accel, "_pick_autocast", return_value=pick_res), \
                 mock.patch.object(client.gpu_pin, "_multi_gpu_heterogeneous", return_value=hetero), \
                 mock.patch.object(client.batch_sizing, "recommend_batch_size", return_value=2), \
                 mock.patch.object(client.batch_sizing, "recommend_batch_size_v17", return_value=2) as rec17:
                hdrs = client.client_headers._hardware_headers(force_mode="adamw32")
            rec17.assert_called_once_with(4096, force_mode="adamw32", act_bytes=expected_act_bytes)
            self.assertEqual(hdrs["X-Client-Autocast"], "bf16" if expected_act_bytes == 2 else "fp32")

    def test_rounds_call_spec_recommend_bs_handles_act_bytes_signature(self):
        fn_with = mock.Mock(return_value=2)
        self.assertEqual(
            client.rounds._call_spec_recommend_bs(
                fn_with, 4096, force_mode="adamw32", model_cfg=DEFAULT_V17_CFG, offload=True, act_bytes=2
            ),
            2,
        )
        fn_with.assert_called_once_with(4096, force_mode="adamw32", model_cfg=DEFAULT_V17_CFG, offload=True, act_bytes=2)

        seen = {}
        def fn_without(sl, force_mode=None, model_cfg=None, offload=False):
            seen.update({"sl": sl, "force_mode": force_mode, "offload": offload})
            return 1

        self.assertEqual(
            client.rounds._call_spec_recommend_bs(
                fn_without, 4096, force_mode="adamw32", model_cfg=DEFAULT_V17_CFG, offload=False, act_bytes=2
            ),
            1,
        )
        self.assertEqual(seen, {"sl": 4096, "force_mode": "adamw32", "offload": False})

    def test_rounds_threads_act_bytes_into_recommend_batch_size_v17(self):
        import contextlib
        import threading

        class _FakeHB:
            def __init__(self, *a, **kw): self.tid = None
            def start(self): pass
            def should_stop(self): return False
            def close(self): return None

        class _FakeDS:
            def __init__(self, *a, **kw):
                self.ci = self.off = 0
                self.sub_size = self.chunk_size = 100
                self.n = 10

        for ua, expected_act_bytes in ((True, 2), (False, 4)):
            with self.subTest(ua=ua):
                md = {
                    "taskId": "task-act",
                    "globalStep": 1,
                    "currentRound": 1,
                    "modelSize": 16,
                    "engramParams": 0,
                    "weights": {"source": "huggingface"},
                    "modelConfig": dict(DEFAULT_V17_CFG),
                    "datasetConfig": {"tokensPerSample": 4097},
                    "crossCheck": {
                        "enabled": True, "targetSeed": 1, "targetLocalSteps": 2,
                        "targetBatchSize": 2, "targetAccumSteps": 1,
                        "targetAutocast": "bf16" if ua else "fp32",
                        "targetOptimizer": "adamw_fp32",
                        "targetDeltaNetKernel": "torch",
                    },
                }
                rs = {"current_round": 1, "max_round_hours": 2.0, "round_elapsed_hours": 0.0}
                rec_spy = mock.Mock(return_value=1)
                with contextlib.ExitStack() as stack:
                    stack.enter_context(mock.patch.object(client.device_state, "train_backend", "CUDA"))
                    stack.enter_context(mock.patch.object(client.device_state, "train_device", types.SimpleNamespace(type="cuda", index=0)))
                    stack.enter_context(mock.patch.dict(client.device_state.memory_config, {"ram_gb": 13.58, "unified": False}))
                    stack.enter_context(mock.patch.object(client.config, "USE_HF_WEIGHTS", True))
                    stack.enter_context(mock.patch.object(client.config, "ENGRAM_ACTIVE", False))
                    stack.enter_context(mock.patch.object(client.round_wait, "wait_for_round", return_value=rs))
                    stack.enter_context(mock.patch.object(client.heartbeat, "HeartbeatManager", _FakeHB))
                    stack.enter_context(mock.patch.object(client.task_fetch, "fetch_task_metadata", return_value=md))
                    stack.enter_context(mock.patch.object(client.weights, "fetch_weights_from_hf", return_value=(types.SimpleNamespace(numel=lambda: 16), None)))
                    stack.enter_context(mock.patch.object(client.hf_cache, "prune_hf_cache"))
                    stack.enter_context(mock.patch.object(client.hardware, "_check_arch_and_warn", return_value=True))
                    stack.enter_context(mock.patch.object(client.round_autocast, "resolve", return_value=(ua, None, True)))
                    stack.enter_context(mock.patch.object(client.crowd_v17, "_v17_fla_compatible_for_device", return_value=False))
                    stack.enter_context(mock.patch.object(client.tokenizer, "start_v17_tokenizer_loader"))
                    stack.enter_context(mock.patch.object(client.dataset, "StreamingShardDataset", _FakeDS))
                    stack.enter_context(mock.patch.object(client.batch_sizing, "recommend_batch_size_v17", rec_spy))
                    stack.enter_context(mock.patch.object(client.offload_plan, "decide", return_value=True))
                    stack.enter_context(mock.patch.object(client.model_build, "build_with_oom_retry", return_value=(None, 2)))
                    stack.enter_context(mock.patch.object(client.heap, "_trim_heap"))
                    stack.enter_context(mock.patch.object(client.heap, "_rss_gb", return_value=0.0))
                    stack.enter_context(mock.patch.object(client.accel, "_clear_accel_cache"))
                    client.rounds.run_single_round_wrapper("https://coord.invalid", None, threading.Event(), lambda *a: None)
                self.assertEqual(rec_spy.call_count, 2)
                self.assertEqual(rec_spy.call_args_list[0].kwargs["act_bytes"], expected_act_bytes)
                self.assertEqual(rec_spy.call_args_list[1].kwargs["act_bytes"], expected_act_bytes)
                self.assertTrue(rec_spy.call_args_list[1].kwargs["offload"])


if __name__ == "__main__":
    unittest.main()
