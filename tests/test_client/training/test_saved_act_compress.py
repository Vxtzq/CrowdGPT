"""Tests for BF16 saved-activation compression on FP32 training (MPS / CrowdV17)."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError as exc:
    raise unittest.SkipTest(f"needs torch: {exc}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client
from crowdgpt.client.model import crowd_v17
from crowdgpt.client.training import saved_act_compress as sac


def _mini_v17_cfg():
    return {
        "modelVersion": "v1.7",
        "architecture": "CrowdV17",
        "vocabSize": 128,
        "dim": 64,
        "numEntryLayers": 2,
        "numCoreLayers": 4,
        "numExitLayers": 2,
        "numLoops": 2,
        "maxLoops": 2,
        "effectiveLayers": 12,
        "nHeads": 4,
        "nKvHeads": 2,
        "headDim": 16,
        "maxSeqLen": 64,
        "mlpHidden": 128,
        "engramBuckets": 0,
        "engramDim": 32,
        "engramLayer": 1,
        "useDeltanet": True,
        "deltanetFullEvery": 2,
        "deltanetChunkSize": 16,
        "chunkedCeTokens": 32,
    }


class TestSavedActCompressPolicy(unittest.TestCase):
    def test_should_allow_policy_and_cohort_guard(self):
        mps = torch.device("mps")
        cuda = torch.device("cuda")
        cpu = torch.device("cpu")

        with mock.patch.dict(os.environ, {"CROWDGPT_BF16_SAVED_ACTS": "auto"}, clear=False):
            self.assertTrue(sac.should_allow(mps, 4, allow_bf16_saved_acts=True))
            self.assertFalse(sac.should_allow(mps, 2, allow_bf16_saved_acts=True))
            self.assertFalse(sac.should_allow(mps, 4, allow_bf16_saved_acts=False))
            self.assertFalse(sac.should_allow(cuda, 4, allow_bf16_saved_acts=True))
            self.assertFalse(sac.should_allow(cpu, 4, allow_bf16_saved_acts=True))

        with mock.patch.dict(os.environ, {"CROWDGPT_BF16_SAVED_ACTS": "0"}, clear=False):
            self.assertFalse(sac.should_allow(mps, 4, allow_bf16_saved_acts=True))

        # Even explicit env=1 must NOT override a strict fp32 cross-check cohort.
        with mock.patch.dict(os.environ, {"CROWDGPT_BF16_SAVED_ACTS": "1"}, clear=False):
            self.assertTrue(sac.should_allow(mps, 4, allow_bf16_saved_acts=True))
            self.assertTrue(sac.should_allow(cpu, 4, allow_bf16_saved_acts=True))
            self.assertFalse(sac.should_allow(mps, 4, allow_bf16_saved_acts=False))
            self.assertFalse(sac.should_allow(mps, 2, allow_bf16_saved_acts=True))


class TestSavedActCompressHooks(unittest.TestCase):
    def test_pack_skips_params_buffers_small_and_noncontiguous_views(self):
        class _Mod(nn.Module):
            main_device = torch.device("cpu")
            bf16_saved_acts = True

            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.randn(16, 16))
                self.register_buffer("buf", torch.randn(16, 16))

        m = _Mod()
        seen = []
        orig_ctx = sac.context(m, ua=False, min_numel=64)
        orig_pack, orig_unpack = orig_ctx.pack_hook, orig_ctx.unpack_hook

        def spy_pack(t):
            res = orig_pack(t)
            seen.append((tuple(t.shape), t.is_contiguous(), res[0], res[1].dtype))
            return res

        with torch.autograd.graph.saved_tensors_hooks(spy_pack, orig_unpack):
            # Contiguous large activation -> compressed
            x = torch.randn(16, 16, requires_grad=True)
            # Small activation (< 64 elems) -> skipped
            s = torch.randn(4, 4, requires_grad=True)
            # Non-contiguous view -> skipped (preserves stride layout)
            big = torch.randn(16, 32, requires_grad=True)
            nc = big[:, ::2]
            y = (x @ m.w) + (nc * m.buf)
            z = (y * y).sum() + (s * s).sum()
        z.backward()

        # At least one large contiguous activation was compressed to bf16
        self.assertTrue(any(is_bf and dt == torch.bfloat16 for _, _, is_bf, dt in seen))
        # Every non-contiguous tensor was left untouched (not compressed)
        for _, is_c, is_bf, dt in seen:
            if not is_c:
                self.assertFalse(is_bf)
                self.assertEqual(dt, torch.float32)
        # Parameters and buffers were never compressed
        p_res = orig_pack(m.w)
        b_res = orig_pack(m.buf)
        self.assertFalse(p_res[0])
        self.assertFalse(b_res[0])
        # A plain tensor view aliasing a parameter's storage is also skipped
        self.assertFalse(orig_pack(m.w.detach())[0])

    def test_checkpointed_blocks_still_recompute_and_never_run_pack_hook(self):
        cfg = _mini_v17_cfg()
        torch.manual_seed(7)
        m = crowd_v17.CrowdV17(
            "CPU",
            torch.device("cpu"),
            model_cfg=cfg,
            gpu_layers=0,
            bs=2,
            sl=64,
            act_bytes_override=4,
        )
        m.ckpt_blocks = 6  # Half checkpointed, half un-checkpointed
        m.use_ckpt = True
        m.use_loss_ckpt = True
        m.bf16_saved_acts = True
        m.train()

        # Count block forward executions: checkpointed effective calls must run 2x (fwd + bwd recompute),
        # while un-checkpointed effective calls must run 1x.
        total_blk_calls = [0]
        for blk in m.blocks:
            orig_fwd = blk.forward

            def _wrap(orig):
                def _f(*a, **kw):
                    total_blk_calls[0] += 1
                    return orig(*a, **kw)

                return _f

            blk.forward = _wrap(orig_fwd)

        seq = torch.randint(0, 128, (2, 65), dtype=torch.long)
        x, y = seq[:, :-1], seq[:, 1:]
        with (
            mock.patch.dict(os.environ, {"CROWDGPT_BF16_SAVED_ACTS": "1"}, clear=False),
            mock.patch.object(sac, "MIN_NUMEL", 64),
        ):
            lo, _ = client.cross_entropy._fwl(m, x, y, 64, False, None, ls=0.5, loss_chunk=32)
            # Forward runs all 12 effective blocks once
            self.assertEqual(total_blk_calls[0], 12)
            lo.backward()
            # Backward recomputes strictly the 6 checkpointed effective blocks (+6 = 18)
            self.assertEqual(total_blk_calls[0], 18)


class TestPlannerAndOomRung(unittest.TestCase):
    def test_mps_planner_reduces_ckpt_blocks_with_bf16_saved_acts(self):
        cfg = {
            "dim": 1536,
            "mlpHidden": 4352,
            "vocabSize": 65536,
            "useDeltanet": True,
            "mtpWeight": 0.2,
            "zLossWeight": 1e-4,
        }
        # Existing FP32 MPS plan (bf16_saved_acts=False default) is unchanged
        ck_fp32_47, l_47 = crowd_v17._v17_initial_ckpt_plan(
            cfg,
            False,
            20,
            20,
            28,
            True,
            False,
            bs=2,
            sl=4096,
            u8=False,
            act_bytes=4,
            offload=False,
            budget_gb=47.0,
            deltanet_kernel="torch",
            is_mps=True,
        )
        self.assertEqual((ck_fp32_47, l_47), (8, True))

        # With bf16_saved_acts=True, constrained Mac budgets need strictly fewer checkpoints
        for budget in (24.0, 28.0, 32.0, 36.0, 47.0):
            ck_fp32, _ = crowd_v17._v17_initial_ckpt_plan(
                cfg,
                False,
                20,
                20,
                28,
                True,
                False,
                bs=2,
                sl=4096,
                u8=False,
                act_bytes=4,
                offload=False,
                budget_gb=budget,
                deltanet_kernel="torch",
                is_mps=True,
                bf16_saved_acts=False,
            )
            ck_bf16, l_bf16 = crowd_v17._v17_initial_ckpt_plan(
                cfg,
                False,
                20,
                20,
                28,
                True,
                False,
                bs=2,
                sl=4096,
                u8=False,
                act_bytes=4,
                offload=False,
                budget_gb=budget,
                deltanet_kernel="torch",
                is_mps=True,
                bf16_saved_acts=True,
            )
            self.assertTrue(l_bf16)
            self.assertLess(ck_bf16, ck_fp32, f"expected fewer ckpt blocks at budget={budget}G")

        # Non-MPS plans ignore bf16_saved_acts
        self.assertEqual(
            crowd_v17._v17_initial_ckpt_plan(
                cfg,
                False,
                20,
                20,
                28,
                True,
                False,
                bs=2,
                sl=4096,
                u8=True,
                act_bytes=2,
                offload=False,
                budget_gb=30.0,
                deltanet_kernel="torch",
                is_mps=False,
                bf16_saved_acts=True,
            ),
            crowd_v17._v17_initial_ckpt_plan(
                cfg,
                False,
                20,
                20,
                28,
                True,
                False,
                bs=2,
                sl=4096,
                u8=True,
                act_bytes=2,
                offload=False,
                budget_gb=30.0,
                deltanet_kernel="torch",
                is_mps=False,
                bf16_saved_acts=False,
            ),
        )

    def test_v17_step_up_enables_bf16_acts_before_checkpointing_when_allowed(self):
        class _FakeMpsV17(nn.Module):
            _is_crowd_v17 = True
            effective_layers = 28
            ckpt_blocks = 0
            use_ckpt = False
            use_loss_ckpt = True
            _allow_bf16_saved_acts = True
            bf16_saved_acts = False

            def __init__(self):
                super().__init__()
                self.p = nn.Parameter(torch.ones(2))

        m = _FakeMpsV17()
        m.p.grad = torch.ones(2)
        logs = []
        # First OOM enables bf16_saved_acts before jumping to ckpt_blocks=14
        self.assertTrue(client.trainstep._v17_step_up_checkpointing(m, lambda _t, msg: logs.append(msg)))
        self.assertTrue(m.bf16_saved_acts)
        self.assertEqual(m.ckpt_blocks, 0)
        self.assertIsNone(m.p.grad)
        # Second OOM proceeds to half checkpointing as before
        self.assertTrue(client.trainstep._v17_step_up_checkpointing(m, lambda _t, msg: logs.append(msg)))
        self.assertEqual(m.ckpt_blocks, 14)

        # Strict fp32 cohort (_allow_bf16_saved_acts=False) must NOT enable bf16_saved_acts on OOM
        m2 = _FakeMpsV17()
        m2._allow_bf16_saved_acts = False
        self.assertTrue(client.trainstep._v17_step_up_checkpointing(m2, lambda _t, msg: logs.append(msg)))
        self.assertFalse(m2.bf16_saved_acts)
        self.assertEqual(m2.ckpt_blocks, 14)

    def test_crowd_v17_auto_enables_only_when_ckpt_needed_and_allowed(self):
        cfg = _mini_v17_cfg()
        # Simulate MPS planner decisions without needing an MPS device
        dev_mps = torch.device("mps")
        with (
            mock.patch.dict(os.environ, {"CROWDGPT_BF16_SAVED_ACTS": "auto"}, clear=False),
            mock.patch.object(crowd_v17, "_v17_plan_placement", return_value=(True, 8, 32)),
            mock.patch.object(crowd_v17.CrowdV17, "_place_modules", lambda self: None),
            mock.patch.object(
                crowd_v17,
                "_v17_build_rope_tables",
                side_effect=lambda sl, hd, base=50000.0, device=None: (
                    torch.ones(sl, hd // 2),
                    torch.zeros(sl, hd // 2),
                ),
            ),
        ):
            # Case 1: FP32 already fits uncheckpointed -> bf16_saved_acts stays False
            with mock.patch.object(crowd_v17, "_v17_initial_ckpt_plan", return_value=(0, True)):
                m_roomy = crowd_v17.CrowdV17("MPS", dev_mps, model_cfg=cfg, bs=2, sl=64, act_bytes_override=4)
                self.assertFalse(m_roomy.bf16_saved_acts)
                self.assertEqual(m_roomy.ckpt_blocks, 0)

            # Case 2: FP32 needs checkpointing -> bf16_saved_acts enables and re-plans fewer ckpts
            def fake_plan(*a, bf16_saved_acts=False, **kw):
                return (2, True) if bf16_saved_acts else (8, True)

            with mock.patch.object(crowd_v17, "_v17_initial_ckpt_plan", side_effect=fake_plan):
                m_tight = crowd_v17.CrowdV17("MPS", dev_mps, model_cfg=cfg, bs=2, sl=64, act_bytes_override=4)
                self.assertTrue(m_tight.bf16_saved_acts)
                self.assertEqual(m_tight.ckpt_blocks, 2)

                # Case 3: Strict fp32 cohort -> stays False and keeps FP32 ckpt plan
                m_strict = crowd_v17.CrowdV17(
                    "MPS",
                    dev_mps,
                    model_cfg=cfg,
                    bs=2,
                    sl=64,
                    act_bytes_override=4,
                    allow_bf16_saved_acts=False,
                )
                self.assertFalse(m_strict.bf16_saved_acts)
                self.assertEqual(m_strict.ckpt_blocks, 8)

            # Case 4: Both FP32 and BF16 stuck at full ckpt (no ckpt reduction) -> stays False in auto
            with mock.patch.object(crowd_v17, "_v17_initial_ckpt_plan", return_value=(12, True)):
                m_full = crowd_v17.CrowdV17("MPS", dev_mps, model_cfg=cfg, bs=2, sl=64, act_bytes_override=4)
                self.assertFalse(m_full.bf16_saved_acts)
                self.assertEqual(m_full.ckpt_blocks, 12)


class TestSavedActCompressParity(unittest.TestCase):
    def _run_parity(self, dev):
        cfg = _mini_v17_cfg()
        torch.manual_seed(42)
        seq = torch.randint(0, 128, (2, 65), dtype=torch.long)
        x, y = seq[:, :-1], seq[:, 1:]

        with mock.patch.dict(os.environ, {"CROWDGPT_BF16_SAVED_ACTS": "0"}, clear=False):
            torch.manual_seed(123)
            m_ref = crowd_v17.CrowdV17(
                "MPS" if dev.type == "mps" else "CPU",
                dev,
                model_cfg=cfg,
                gpu_layers=8 if dev.type == "mps" else 0,
                bs=2,
                sl=64,
                act_bytes_override=4,
            )
            m_ref.ckpt_blocks = 0
            m_ref.use_ckpt = False
            m_ref.use_loss_ckpt = True
            m_ref.bf16_saved_acts = False
            m_ref.train()
            lo_ref, _ = client.cross_entropy._fwl(m_ref, x, y, 64, False, None, ls=0.5, loss_chunk=32)
            lo_ref.backward()
            grads_ref = {n: p.grad.detach().cpu().clone() for n, p in m_ref.named_parameters() if p.grad is not None}

        for ckpt_n in (0, 6):
            with (
                mock.patch.dict(os.environ, {"CROWDGPT_BF16_SAVED_ACTS": "1"}, clear=False),
                mock.patch.object(sac, "MIN_NUMEL", 64),
            ):
                torch.manual_seed(123)
                m_bf = crowd_v17.CrowdV17(
                    "MPS" if dev.type == "mps" else "CPU",
                    dev,
                    model_cfg=cfg,
                    gpu_layers=8 if dev.type == "mps" else 0,
                    bs=2,
                    sl=64,
                    act_bytes_override=4,
                )
                m_bf.ckpt_blocks = ckpt_n
                m_bf.use_ckpt = ckpt_n > 0
                m_bf.use_loss_ckpt = True
                m_bf.bf16_saved_acts = True
                m_bf.train()
                lo_bf, _ = client.cross_entropy._fwl(m_bf, x, y, 64, False, None, ls=0.5, loss_chunk=32)
                lo_bf.backward()

            # Forward loss is exact FP32
            self.assertAlmostEqual(lo_bf.item(), lo_ref.item(), places=5)
            for n, g0 in grads_ref.items():
                g1 = dict(m_bf.named_parameters())[n].grad.detach().cpu()
                self.assertTrue(torch.isfinite(g1).all(), f"non-finite grad in {n}")
                if g0.norm().item() > 1e-6:
                    cos = F.cosine_similarity(g0.flatten().unsqueeze(0), g1.flatten().unsqueeze(0)).item()
                    self.assertGreater(cos, 0.995, f"low cos_sim={cos:.6f} on {n} (ckpt={ckpt_n})")

    def test_mini_v17_parity_cpu(self):
        self._run_parity(torch.device("cpu"))

    @unittest.skipUnless(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
        "requires Apple Silicon MPS",
    )
    def test_mini_v17_parity_mps(self):
        self._run_parity(torch.device("mps"))


if __name__ == "__main__":
    unittest.main()
