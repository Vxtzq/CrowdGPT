"""Unit, layout, optimizer, and contract tests for Crowd-v1.8 Candidate #1."""
from __future__ import annotations

import contextlib
import io
import math
import sys
import unittest
from pathlib import Path

try:
    import numpy as _np  # noqa: F401
    import torch
except ImportError as _missing:
    raise unittest.SkipTest(f"needs numpy and torch: {_missing}")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import client as _client  # noqa: E402, F401  # binds launcher.CLIENT_FILE

from crowdgpt.client.device import memory_estimate  # noqa: E402
from crowdgpt.client.model import crowd_v18, engram_canon, param_layout, registry  # noqa: E402
from crowdgpt.client.training import adamw, batch_ctrl, normuon, warmup  # noqa: E402


def _tiny_v18_cfg(**overrides):
    cfg = {
        "modelVersion": "v1.8",
        "architecture": "CrowdV18",
        "vocabSize": 256,
        "dim": 32,
        "numEntryLayers": 2,
        "numCoreLayers": 4,
        "numExitLayers": 2,
        "numLoops": 2,
        "maxLoops": 2,
        "effectiveLayers": 12,
        "nHeads": 4,
        "nKvHeads": 2,
        "headDim": 8,
        "maxSeqLen": 64,
        "mlpAct": "relu2",
        "mlpHidden": 64,
        "mlpEntryWidths": [64, 48],
        "mlpCoreWidths": [80, 80, 80, 80],
        "mlpExitWidths": [48, 64],
        "ropeTheta": 50000.0,
        "rmsNormEps": 1e-6,
        "qkNorm": True,
        "useLoopFilm": True,
        "useValueResidual": True,
        "v0RmsNorm": True,
        "embScale": 1.0,
        "loopCore": True,
        "loopAnchors": True,
        "muddBoundaries": True,
        "attnGateHeadwise": True,
        "attnGateBias": 2.0,
        "useDeltanet": True,
        "deltanetFullEvery": 4,
        "deltanetChunkSize": 16,
        "deltanetBetaScale": 1.90,
        "deltanetS0Rank": 4,
        "deltanetS0MaxFrob": 2.2,
        "deltanetConv": 4,
        "deltanetConvSilu": True,
        "deltanetMomentum": True,
        "loopDistillWeight": 0.25,
        "mtpWeight": 0.0,
        "zLossWeight": 1e-4,
        "chunkedCeTokens": 32,
        "engramBuckets": 128,
        "engramDim": 16,
        "engramLayer": 2,
        "ctxEngram": True,
        "ctxEngramBias": -2.0,
        "engramMode": "2only",
        "engramN1Canon": True,
        "innerOptimizer": "normuon",
        "muonLrScale": 1.25 / 1.40,
        "muonWeightDecay": 0.03,
        "muonNsMode": "polar_express",
        "muonCautiousWd": True,
        "adamBeta2": 0.999,
        "weightTying": True,
    }
    cfg.update(overrides)
    return cfg


class CrowdV18ArchitectureAndLayoutTests(unittest.TestCase):
    def test_registry_resolves_v18_and_normuon_with_capabilities(self):
        self.assertEqual(registry.supported_model_versions(), ("v1.6", "v1.7", "v1.8"))
        spec = registry.resolve_model_spec("v1.8", {"architecture": "CrowdV18"})
        self.assertEqual(spec.version, "v1.8")
        self.assertTrue(spec.is_v17_family)
        self.assertEqual(spec.default_token_bytes, 2)
        self.assertIsNotNone(spec.build_model)
        self.assertIsNotNone(spec.build_replica)

        opt = registry.resolve_optimizer_spec({"modelVersion": "v1.8", "innerOptimizer": "normuon"}, "any")
        self.assertEqual(opt.name, "normuon")
        self.assertIsNotNone(opt.build_optimizers)

        caps = set(registry.client_capabilities())
        self.assertTrue({"v18_cand1", "relu2", "mudd_boundaries", "engram_2only", "gdn_momentum",
                         "normuon", "polar_express", "cwd"}.issubset(caps))

    def test_full_production_101b_param_count_and_meta_layout(self):
        full_cfg = {
            "modelVersion": "v1.8",
            "architecture": "CrowdV18",
            "vocabSize": 65536, "dim": 1536,
            "numEntryLayers": 6, "numCoreLayers": 8, "numExitLayers": 6,
            "numLoops": 2, "maxLoops": 2, "effectiveLayers": 28,
            "nHeads": 16, "nKvHeads": 4, "headDim": 96,
            "maxSeqLen": 4096, "mlpAct": "relu2", "mlpHidden": 6528,
            "mlpEntryWidths": [6528, 6528, 4864, 4864, 4864, 4864],
            "mlpCoreWidths": [8192] * 8,
            "mlpExitWidths": [4864, 4864, 4864, 4864, 6528, 6528],
            "engramBuckets": 683593, "engramDim": 512, "engramLayer": 2,
            "mtpWeight": 0.0,
        }
        with torch.device("meta"):
            m = crowd_v18.CrowdV18("CPU", torch.device("meta"), model_cfg=full_cfg, gpu_layers=0, sl=64)
        server_params = [(n, p) for n, p in m.named_parameters() if param_layout._is_server_param(n, {})]
        self.assertEqual(server_params[0][0], "embed_tokens.weight")
        self.assertEqual(tuple(server_params[0][1].shape), (65536, 1536))
        total_core = sum(p.numel() for _, p in server_params)
        self.assertEqual(total_core, 657_959_004)
        self.assertEqual(m.engram.table.weight.numel(), 349_999_616)
        self.assertIs(m.wte, m.embed_tokens)
        self.assertEqual(
            [n for n, _ in server_params[-6:]],
            ["engram.w_k", "engram.w_h", "engram.gate_bias",
             "engram.e_norm.weight", "engram.k_proj.weight", "engram.v_proj.weight"],
        )
        # Memory estimate must account for 2-matrix ReLU^2 rather than 3-matrix SwiGLU.
        ms = memory_estimate.ModelSpec.from_config(full_cfg)
        self.assertTrue(ms.is_v17)
        self.assertLess(ms.dense_params, 700_000_000)

    def test_step0_identities_and_full_backward_grad_coverage(self):
        torch.manual_seed(7)
        cfg = _tiny_v18_cfg()
        m = crowd_v18.CrowdV18("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, bs=2, sl=32)

        # Verify step-0 exact zero identities on S_0, MUDD w2/a, conv lags 1..3, and chunk momentum lam.
        for blk in m.core_blocks:
            if blk.use_deltanet:
                dn = blk.deltanet
                for lp in range(cfg["maxLoops"]):
                    s0 = dn._select_s0(lp)
                    self.assertLess(float(s0.abs().max().item()), 1e-7)
                self.assertTrue(torch.allclose(dn.conv_w[0], torch.ones_like(dn.conv_w[0])))
                self.assertEqual(float(dn.conv_w[1:].abs().max().item()), 0.0)
                self.assertEqual(float(dn.mom_p.abs().max().item()), 0.0)
                expected_b = crowd_v18.beta_bias_for_scale(1.90, -1.6)
                self.assertAlmostEqual(1.90 * torch.sigmoid(torch.tensor(expected_b)).item(),
                                       torch.sigmoid(torch.tensor(-1.6)).item(), places=6)

        for gen in list(m.mudd_loop_gens) + [m.mudd_post_core]:
            self.assertEqual(float(gen.w2.weight.abs().max().item()), 0.0)
            self.assertEqual(float(gen.a.abs().max().item()), 0.0)

        x = torch.randint(0, cfg["vocabSize"], (2, 32))
        y = torch.randint(0, cfg["vocabSize"], (2, 32))
        m.train()
        loss, xe, _w = m.forward_loss(x, y, sl=32, loss_chunk=16)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(tuple(xe.shape), (2, 32, cfg["dim"]))
        self.assertIsNotNone(m.last_next_token_ce)
        loss.backward()

        # Verify every single server core parameter receives a finite gradient (zero dead slices!).
        for name, p in m.core_named_parameters():
            self.assertIsNotNone(p.grad, f"Missing gradient on {name}")
            self.assertTrue(bool(torch.isfinite(p.grad).all()), f"Non-finite gradient on {name}")

        # Verify s0_a and s0_b both receive non-zero gradients on step 1 despite S_0 == 0!
        for blk in m.core_blocks:
            if blk.use_deltanet:
                self.assertGreater(float(blk.deltanet.s0_a.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(blk.deltanet.s0_b.grad.abs().sum().item()), 0.0)

    def test_flat_load_base_weights_round_trip(self):
        torch.manual_seed(11)
        cfg = _tiny_v18_cfg()
        m1 = crowd_v18.CrowdV18("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, bs=1, sl=32)
        flat = torch.cat([p.detach().reshape(-1) for _, p in m1.core_named_parameters()])
        m2 = crowd_v18.CrowdV18("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, bs=1, sl=32)
        m2.load_base_weights(flat)
        for (n1, p1), (n2, p2) in zip(m1.core_named_parameters(), m2.core_named_parameters()):
            self.assertEqual(n1, n2)
            self.assertTrue(torch.equal(p1.data, p2.data))

    def test_engram_canon_real_65k_lut_is_idempotent_and_preserves_specials(self):
        lut = engram_canon.build_engram_canon_lut(65536)
        self.assertEqual(tuple(lut.shape), (65536,))
        # Idempotent: lut[lut[i]] == lut[i]
        self.assertTrue(torch.equal(lut[lut], lut))
        # Special tokens [65472..65535] never folded
        self.assertTrue(torch.equal(lut[65472:], torch.arange(65472, 65536)))
        # Real v17_preview.txt folds exactly 15,035 alphabetic case/space/accent duplicates
        n_folded = int((lut != torch.arange(65536)).sum().item())
        self.assertEqual(n_folded, 15035)


class NorMuonAndBatchCtrlTests(unittest.TestCase):
    def test_normuon_partition_step_warmup_and_state_roundtrip(self):
        torch.manual_seed(21)
        cfg = _tiny_v18_cfg()
        m = crowd_v18.CrowdV18("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, bs=2, sl=32)
        ob, oe = normuon.build_normuon_optimizers(m, lr=1.4e-3, force_mode="adamw32", force_lr=True, model_cfg=cfg)
        self.assertIsInstance(ob, adamw._MultiOpt)
        # AdamW is placed first (lr_scale=1.0), NorMuon second (lr_scale=1.25/1.40).
        self.assertAlmostEqual(ob.opts[0].param_groups[0]["lr"], 1.4e-3, places=10)
        muon_opt = next((o for o in ob.opts if isinstance(o, normuon.NorMuon)), None)
        self.assertIsNotNone(muon_opt)
        self.assertAlmostEqual(muon_opt.param_groups[0]["lr"], 1.25e-3, places=10)

        # Ensure embeddings, o_gate, mudd generators, and engram projections are NOT in NorMuon!
        muon_ids = {id(p) for g in muon_opt.param_groups for p in g["params"]}
        self.assertNotIn(id(m.embed_tokens.weight), muon_ids)
        self.assertNotIn(id(m.engram.k_proj.weight), muon_ids)
        self.assertNotIn(id(m.engram.v_proj.weight), muon_ids)
        self.assertNotIn(id(m.mudd_post_core.w1.weight), muon_ids)
        self.assertNotIn(id(m.entry_blocks[0].o_gate.weight), muon_ids)
        # Hidden 2-D FFN weights ARE in NorMuon!
        self.assertIn(id(m.core_blocks[0].up_proj.weight), muon_ids)
        self.assertIn(id(m.core_blocks[0].down_proj.weight), muon_ids)

        # Warmup scales AdamW and NorMuon proportionally via lr_scale!
        warmup._set_optimizers_lr(ob, oe, 1.4e-3 * 0.5, 1.4e-3 * 0.5)
        self.assertAlmostEqual(ob.opts[0].param_groups[0]["lr"], 0.7e-3, places=10)
        self.assertAlmostEqual(muon_opt.param_groups[0]["lr"], 0.625e-3, places=10)

        # One real forward + backward + optimizer step + state_dict round-trip
        x = torch.randint(0, cfg["vocabSize"], (2, 32))
        y = torch.randint(0, cfg["vocabSize"], (2, 32))
        lo, _, _ = m.forward_loss(x, y, sl=32, loss_chunk=16)
        lo.backward()
        ob.step(); oe.step()
        ob.zero_grad(); oe.zero_grad()

        sd = ob.state_dict()
        ob2, _ = normuon.build_normuon_optimizers(m, lr=1.4e-3, force_mode="adamw32", force_lr=True, model_cfg=cfg)
        ob2.load_state_dict(sd)
        for _, p in m.core_named_parameters():
            self.assertTrue(bool(torch.isfinite(p).all()))

    def test_monotonic_noise_batch_never_decreases_and_guards_nan(self):
        bc = batch_ctrl.MonotonicNoiseBatch(tok_micro=8192, start=2, lo=2, hi=8, warm=2, rate=2.0, monotonic=True)
        # NaN/inf inputs must never poison S/G or accum
        self.assertEqual(bc.observe(float("nan"), 1.0, 2), 2)
        self.assertEqual(bc.observe(1.0, float("inf"), 2), 2)
        # High noise scale ramps upward
        bc.observe(10.0, 2.0, 4)
        a2 = bc.observe(10.0, 2.0, 4)
        self.assertGreaterEqual(a2, 2)
        # Subsequent tiny noise scale must NEVER ratchet backward
        a3 = bc.observe(1.01, 1.0, 4)
        self.assertGreaterEqual(a3, a2)
        # State round-trip
        sd = bc.state_dict()
        bc2 = batch_ctrl.MonotonicNoiseBatch(tok_micro=8192, start=2, lo=2, hi=8, warm=2, rate=2.0, monotonic=True)
        bc2.load_state_dict(sd)
        self.assertEqual(bc2.accum, bc.accum)
        self.assertEqual(bc2.n, bc.n)

    def test_bf16_autocast_gdn_wy_precision_and_engram_forward_backward(self):
        cfg = _tiny_v18_cfg(deltanetBetaScale=1.90, deltanetChunkSize=16)
        m = crowd_v18.CrowdV18("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, bs=2, sl=32)
        m.train()
        # Activate non-zero S_0 so _select_s0 exercises matmul inside BF16 autocast
        gdn = next(b.deltanet for b in m.core_blocks if b.use_deltanet)
        with torch.no_grad():
            gdn.s0_a.normal_(0.0, 0.2)
            gdn.s0_b.normal_(0.0, 0.2)
        x = torch.randint(0, cfg["vocabSize"], (2, 32))
        y = torch.randint(0, cfg["vocabSize"], (2, 32))
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            s0 = gdn._select_s0(0)
            self.assertEqual(s0.dtype, torch.float32)
            loss = m.forward_loss(x, y)[0]
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertIsNotNone(gdn.s0_a.grad)
        self.assertTrue(bool(torch.isfinite(gdn.s0_a.grad).all()))
        # Also verify fallback RMSNorm matches fused RMSNorm
        t = torch.randn(2, 8, 32)
        w = torch.randn(32)
        ref = torch.nn.functional.rms_norm(t.float(), (32,), w.float(), 1e-6)
        orig_flag = crowd_v18.crowd_v17._V17_HAS_FUSED_RMS_NORM
        try:
            crowd_v18.crowd_v17._V17_HAS_FUSED_RMS_NORM = False
            got = crowd_v18._rms_norm_f32(t, w, 1e-6)
        finally:
            crowd_v18.crowd_v17._V17_HAS_FUSED_RMS_NORM = orig_flag
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))

    def test_isolated_meta_device_construction_does_not_poison_engram_canon_cache(self):
        engram_canon._LUT_CACHE.clear()
        with torch.device("meta"):
            m_meta = crowd_v18.CrowdV18("CPU", torch.device("cpu"), model_cfg=_tiny_v18_cfg(), gpu_layers=0, bs=1, sl=32)
        self.assertEqual(m_meta.engram.canon_lut.device.type, "meta")
        for cached in engram_canon._LUT_CACHE.values():
            self.assertEqual(cached.device.type, "cpu")
        # Subsequent real CPU model construction must work cleanly with populated CPU cache
        m_cpu = crowd_v18.CrowdV18("CPU", torch.device("cpu"), model_cfg=_tiny_v18_cfg(), gpu_layers=0, bs=1, sl=32)
        self.assertEqual(m_cpu.engram.canon_lut.device.type, "cpu")

    def test_loop_distill_stateless_determinism_across_serial_rows_and_replay(self):
        cfg = _tiny_v18_cfg(loopDistillWeight=0.25)
        m = crowd_v18.CrowdV18("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, bs=2, sl=32)
        m.train()
        x = torch.randint(0, cfg["vocabSize"], (2, 32))
        y = torch.randint(0, cfg["vocabSize"], (2, 32))
        # Direct forward_features capture: bit-identical on replay and exact per-row mean parity
        m.forward_features(x, capture_loop_distill=True)
        d1 = float(m._last_loop_distill_loss.item())
        self.assertGreater(d1, 0.0)
        m.forward_features(x, capture_loop_distill=True)
        d2 = float(m._last_loop_distill_loss.item())
        self.assertAlmostEqual(d1, d2, places=6)
        m.forward_features(x[0:1], capture_loop_distill=True)
        da = float(m._last_loop_distill_loss.item())
        m.forward_features(x[1:2], capture_loop_distill=True)
        db = float(m._last_loop_distill_loss.item())
        self.assertAlmostEqual(0.5 * (da + db), d1, places=5)
        # Full forward_loss: bit-identical on replay, matches serial single-row mean, and releases tensor ref
        l1 = float(m.forward_loss(x, y)[0].item())
        self.assertIsNone(m._last_loop_distill_loss)
        l2 = float(m.forward_loss(x, y)[0].item())
        self.assertAlmostEqual(l1, l2, places=6)
        la = float(m.forward_loss(x[0:1], y[0:1])[0].item())
        lb = float(m.forward_loss(x[1:2], y[1:2])[0].item())
        self.assertAlmostEqual(0.5 * (la + lb), l1, places=5)

    def test_micro_noise_probe_cpu_snapshots_and_oom_invalidation(self):
        m = crowd_v18.CrowdV18("CPU", torch.device("cpu"), model_cfg=_tiny_v18_cfg(), gpu_layers=0, bs=1, sl=16)
        probe = batch_ctrl.MicroNoiseProbe(m, max_params=100_000)
        x = torch.randint(0, 128, (1, 16))
        y = torch.randint(0, 128, (1, 16))
        m.zero_grad(set_to_none=True)
        loss1 = m.forward_loss(x, y)[0]
        (loss1 * 0.5).backward()
        probe.after_microbatch(0.5)
        self.assertTrue(all(t is None or t.device.type == "cpu" for t in probe._prev))
        # Simulate OOM step-down / replay mid-window -> parts() returns (nan, nan)
        probe.invalidate()
        loss2 = m.forward_loss(x, y)[0]
        (loss2 * 0.5).backward()
        probe.after_microbatch(0.5)
        sm, bg = probe.parts(2)
        self.assertTrue(math.isnan(sm) and math.isnan(bg))
        bc = batch_ctrl.MonotonicNoiseBatch(tok_micro=1024, start=2, lo=2, hi=8, warm=1)
        self.assertEqual(bc.observe(sm, bg, 2), 2)
        self.assertEqual(bc.n, 0)

    def test_warm_compiled_block_uses_core_anchor_signature(self):
        from crowdgpt.client.model import compiling
        cfg = _tiny_v18_cfg(loopCore=True, loopAnchors=True)
        m = crowd_v18.CrowdV18("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, bs=1, sl=16)
        core_dn_idx = cfg["numEntryLayers"]
        core_gqa_idx = cfg["numEntryLayers"] + cfg["numCoreLayers"] - 1
        # Must run forward+backward cleanly through both core DeltaNet and core GQA blocks with anchors
        compiling._warm_compiled_block(m, core_dn_idx, bs=1, sl=16, autocast=(False, None))
        compiling._warm_compiled_block(m, core_gqa_idx, bs=1, sl=16, autocast=(False, None))
        # Mask caches clear cleanly on to_cpu_only / set_gpu_layers
        m.to_cpu_only()
        for blk in m.core_blocks:
            if blk.use_deltanet:
                self.assertEqual(len(blk.deltanet._mask_cache), 0)

    def test_v18_normuon_vram_budgeting_and_chunked_step_parity(self):
        from crowdgpt.client.device import memory_estimate, placement
        v18_cfg = {
            "modelVersion": "v1.8", "architecture": "CrowdV18",
            "vocabSize": 65536, "dim": 1536,
            "numEntryLayers": 6, "numCoreLayers": 8, "numExitLayers": 6,
            "numLoops": 2, "maxLoops": 2, "effectiveLayers": 28,
            "mlpAct": "relu2", "mlpHidden": 6528,
            "mlpEntryWidths": [6528, 6528, 4864, 4864, 4864, 4864],
            "mlpCoreWidths": [8192] * 8,
            "mlpExitWidths": [4864, 4864, 4864, 4864, 6528, 6528],
            "muddBoundaries": True, "ctxEngram": True, "mtpWeight": 0.0,
            "innerOptimizer": "normuon",
        }
        v17_cfg = {"modelVersion": "v1.7", "architecture": "CrowdV17"}
        spec18 = memory_estimate.ModelSpec.from_config(v18_cfg)
        spec17 = memory_estimate.ModelSpec.from_config(v17_cfg)
        self.assertEqual(spec18.mlp_hidden, 8192)
        self.assertGreater(
            memory_estimate.estimate_vram_bytes_for_spec(spec18, bs=2, sl=4096, u8=True, offload=False),
            memory_estimate.estimate_vram_bytes_for_spec(spec17, bs=2, sl=4096, u8=True, offload=False) + 1_500_000_000,
        )
        # Offload must still budget GPU-resident FP32 NorMuon moments
        self.assertGreaterEqual(memory_estimate._effective_opt_bytes(spec18, u8=False, offload=True), 3.0)
        head_gpu, gpu_layers, _ = placement._v17_plan_placement(
            v18_cfg, torch.device("cpu"), "CPU", 16.0, bs=2, sl=4096, u8=True,
        )
        self.assertFalse(head_gpu)
        self.assertEqual(gpu_layers, 0)

        # Chunked NorMuon step (forced tiny _MAX_BUCKET_ELEMS) matches single-batch step identically
        torch.manual_seed(7)
        ps_a = [torch.nn.Parameter(torch.randn(16, 12)) for _ in range(4)]
        ps_b = [torch.nn.Parameter(p.detach().clone()) for p in ps_a]
        grads = [torch.randn(16, 12) for _ in range(4)]
        for pa, pb, gr in zip(ps_a, ps_b, grads):
            pa.grad = gr.clone()
            pb.grad = gr.clone()
        opt_a = normuon.NorMuon(ps_a, lr=1e-3, weight_decay=0.03)
        opt_b = normuon.NorMuon(ps_b, lr=1e-3, weight_decay=0.03)
        orig_lim = normuon._MAX_BUCKET_ELEMS
        try:
            normuon._MAX_BUCKET_ELEMS = 10_000_000
            opt_a.step()
            normuon._MAX_BUCKET_ELEMS = 200  # forces 1 matrix per sub-chunk
            opt_b.step()
        finally:
            normuon._MAX_BUCKET_ELEMS = orig_lim
        for pa, pb in zip(ps_a, ps_b):
            self.assertTrue(torch.allclose(pa, pb, atol=1e-6))

    def test_solo_adamw_save_and_restore_with_normuon(self):
        import tempfile
        from unittest import mock
        from crowdgpt.client.training import solo_adamw

        cfg = _tiny_v18_cfg()
        m1 = crowd_v18.CrowdV18("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, bs=1, sl=16)
        ob1, _oe1 = normuon.build_normuon_optimizers(m1, lr=4e-4, force_mode="adamw32", force_lr=True, model_cfg=cfg)
        x = torch.randint(0, cfg["vocabSize"], (1, 16))
        y = torch.randint(0, cfg["vocabSize"], (1, 16))
        m1.zero_grad(set_to_none=True)
        loss1 = m1.forward_loss(x, y)[0]
        loss1.backward()
        ob1.step()

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(solo_adamw, "_store_dir", return_value=Path(td) / "solo_adamw"):
                saved = solo_adamw.maybe_save(
                    ob1, model=m1, global_step=10, model_version="v1.8", track_id="v1.8-cand1", opt_steps=1,
                )
                self.assertTrue(saved["saved"], saved)

                m2 = crowd_v18.CrowdV18("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, bs=1, sl=16)
                ob2, _oe2 = normuon.build_normuon_optimizers(m2, lr=2e-4, force_mode="adamw32", force_lr=True, model_cfg=cfg)
                restored = solo_adamw.maybe_restore(
                    ob2, model=m2, is_solo=True, global_step=11, model_version="v1.8", track_id="v1.8-cand1",
                    warmup_steps=10, expected_opt_steps=20,
                )
                self.assertTrue(restored["warm"], restored)
                self.assertEqual(restored["status"], "restored")
                # New task's LR & lr_scale must be preserved while NorMuon momentum buffers restored
                muon_opt2 = next(o for o in ob2.opts if isinstance(o, normuon.NorMuon))
                self.assertGreater(len(muon_opt2.state), 0)
                self.assertAlmostEqual(muon_opt2.param_groups[0]["lr"], 2e-4 * (1.25 / 1.40), places=9)
                # Different track_id must NOT cross-restore
                m3 = crowd_v18.CrowdV18("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, bs=1, sl=16)
                ob3, _oe3 = normuon.build_normuon_optimizers(m3, lr=2e-4, force_mode="adamw32", force_lr=True, model_cfg=cfg)
                other = solo_adamw.maybe_restore(
                    ob3, model=m3, is_solo=True, global_step=11, model_version="v1.8", track_id="other-track",
                )
                self.assertFalse(other["warm"])


if __name__ == "__main__":
    unittest.main()
