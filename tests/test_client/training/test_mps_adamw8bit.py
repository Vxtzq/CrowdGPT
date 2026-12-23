"""Tests for bitsandbytes-compatible blockwise 8-bit AdamW on Apple Silicon MPS."""

import io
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
from crowdgpt.client.training import mps_adamw8bit as m8

HAS_MPS = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())


class TestDynamicMap(unittest.TestCase):
    def test_signed_and_unsigned_maps_match_bitsandbytes_spec(self):
        q1 = m8.create_dynamic_map(signed=True)
        q2 = m8.create_dynamic_map(signed=False)
        self.assertEqual(q1.shape, (256,))
        self.assertEqual(q2.shape, (256,))
        self.assertEqual(q1.dtype, torch.float32)
        self.assertEqual(q2.dtype, torch.float32)
        # Monotonically non-decreasing
        self.assertTrue((q1[1:] >= q1[:-1]).all())
        self.assertTrue((q2[1:] >= q2[:-1]).all())
        # Exact anchors matching bitsandbytes.functional.create_dynamic_map
        self.assertEqual(q1[127].item(), 0.0)
        self.assertEqual(q1[255].item(), 1.0)
        self.assertLess(q1[0].item(), -0.99)
        self.assertGreater(q1[128].item(), 0.0)
        self.assertEqual(q2[0].item(), 0.0)
        self.assertEqual(q2[255].item(), 1.0)
        self.assertGreater(q2[1].item(), 0.0)


class TestMpsAdamW8bitAlgorithm(unittest.TestCase):
    def test_small_tensors_stay_fp32_and_match_torch_adamw(self):
        torch.manual_seed(11)
        p8 = nn.Parameter(torch.randn(1024) * 0.1)
        p32 = nn.Parameter(p8.detach().clone())
        o8 = m8.MpsAdamW8bit([p8], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
        o32 = torch.optim.AdamW([p32], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
        for _ in range(10):
            g = torch.randn_like(p8) * 0.05
            p8.grad = g.clone()
            p32.grad = g.clone()
            o8.step()
            o32.step()
        self.assertEqual(o8.state[p8]["state1"].dtype, torch.float32)
        self.assertNotIn("absmax1", o8.state[p8])
        torch.testing.assert_close(p8.detach(), p32.detach(), rtol=1e-5, atol=1e-6)

    def test_large_tensor_uses_uint8_blockwise_state_and_handles_edge_cases(self):
        torch.manual_seed(22)
        p = nn.Parameter(torch.randn(4097) * 0.1)
        o = m8.MpsAdamW8bit([p], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)

        # Step 1: zero grad -> clean zero absmax, no NaN
        p.grad = torch.zeros_like(p)
        o.step()
        self.assertEqual(o.state[p]["state1"].dtype, torch.uint8)
        self.assertEqual(o.state[p]["state2"].dtype, torch.uint8)
        self.assertEqual(o.state[p]["absmax1"].shape, (17,))  # ceil(4097 / 256)
        self.assertTrue(torch.isfinite(p.detach()).all())

        # Step 2: NaN and Inf entries leave those params finite and untouched
        before = p.detach().clone()
        g = torch.randn_like(p) * 0.02
        g[0] = float("nan")
        g[257] = float("inf")
        p.grad = g
        o.step()
        self.assertTrue(torch.isfinite(p.detach()).all())
        self.assertEqual(p.detach()[0].item(), before[0].item())
        self.assertEqual(p.detach()[257].item(), before[257].item())

        # State memory is ~2.03 bytes/param (~3.94x smaller than FP32 8 bytes/param)
        st = o.state[p]
        state_bytes = st["state1"].nbytes + st["state2"].nbytes + st["absmax1"].nbytes + st["absmax2"].nbytes
        self.assertLess(state_bytes, p.numel() * 2.1)

    def test_fifty_step_parity_vs_fp32_adamw_cpu(self):
        torch.manual_seed(33)
        p8 = nn.Parameter(torch.randn(64, 64) * 0.05)  # 4096 elements -> 8-bit
        p32 = nn.Parameter(p8.detach().clone())
        p0 = p8.detach().clone()
        o8 = m8.MpsAdamW8bit([p8], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
        o32 = torch.optim.AdamW([p32], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
        for _ in range(50):
            g = torch.randn_like(p8) * 1e-2
            p8.grad = g.clone()
            p32.grad = g.clone()
            o8.step()
            o32.step()
        d8 = (p8.detach() - p0).flatten()
        d32 = (p32.detach() - p0).flatten()
        cos = F.cosine_similarity(d8.unsqueeze(0), d32.unsqueeze(0)).item()
        self.assertGreater(cos, 0.999)

    def test_state_dict_checkpoint_roundtrip(self):
        dev = torch.device("mps") if HAS_MPS else torch.device("cpu")
        torch.manual_seed(44)
        p_full = nn.Parameter(torch.randn(4352, device=dev) * 0.1)
        p_small = nn.Parameter(torch.randn(64, device=dev) * 0.1)
        p_res = nn.Parameter(p_full.detach().clone())
        p_res_s = nn.Parameter(p_small.detach().clone())

        o_full = m8.MpsAdamW8bit([p_full, p_small], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
        o_res = m8.MpsAdamW8bit([p_res, p_res_s], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)

        grads = [(torch.randn(4352) * 0.02, torch.randn(64) * 0.02) for _ in range(8)]
        for g1, g2 in grads[:4]:
            p_full.grad = g1.to(dev)
            p_small.grad = g2.to(dev)
            p_res.grad = g1.to(dev)
            p_res_s.grad = g2.to(dev)
            o_full.step()
            o_res.step()

        # Save to CPU bytes buffer (just like UnitCheckpoint) and load into a fresh optimizer
        buf = io.BytesIO()
        torch.save(o_res.state_dict(), buf)
        buf.seek(0)
        loaded = torch.load(buf, map_location="cpu", weights_only=False)
        o_res2 = m8.MpsAdamW8bit([p_res, p_res_s], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
        o_res2.load_state_dict(loaded)
        self.assertEqual(o_res2.state[p_res]["state1"].dtype, torch.uint8)
        self.assertEqual(o_res2.state[p_res]["state1"].device.type, dev.type)

        for g1, g2 in grads[4:]:
            p_full.grad = g1.to(dev)
            p_small.grad = g2.to(dev)
            p_res.grad = g1.to(dev)
            p_res_s.grad = g2.to(dev)
            o_full.step()
            o_res2.step()

        torch.testing.assert_close(p_res.detach().cpu(), p_full.detach().cpu(), rtol=0, atol=0)
        torch.testing.assert_close(p_res_s.detach().cpu(), p_small.detach().cpu(), rtol=0, atol=0)

    @unittest.skipUnless(HAS_MPS, "requires Apple Silicon MPS")
    def test_metal_kernel_matches_reference_on_mps(self):
        dev = torch.device("mps")
        for n in (4096, 4097, 16385):
            torch.manual_seed(200 + n)
            p_mps = nn.Parameter(torch.randn(n, device=dev) * 0.1)
            p_cpu = nn.Parameter(p_mps.detach().cpu().clone())
            o_mps = m8.MpsAdamW8bit([p_mps], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
            o_cpu = m8.MpsAdamW8bit([p_cpu], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
            for st in range(12):
                g = torch.randn(n) * (0.04 if st % 4 else 0.0)
                if st == 5:
                    g[0] = float("nan")
                    g[257] = float("inf")
                    g[512:768] = 0.0
                p_mps.grad = g.to(dev)
                p_cpu.grad = g.clone()
                o_mps.step()
                o_cpu.step()
            torch.mps.synchronize()
            diff_p = (p_mps.detach().cpu() - p_cpu.detach()).abs().max().item()
            self.assertLess(diff_p, 2e-5, f"MPS vs reference drift {diff_p} at n={n}")
            a1_diff = (o_mps.state[p_mps]["absmax1"].cpu() - o_cpu.state[p_cpu]["absmax1"]).abs().max().item()
            self.assertLess(a1_diff, 1e-6)


class TestOptimCapabilityAndCohortIntegration(unittest.TestCase):
    def test_mps_capability_env_override_and_cohort_downgrade(self):
        with (
            mock.patch.object(client.optim_capability, "_MPS_8BIT_SELFTEST", True),
            mock.patch.object(client.device_state, "train_backend", "MPS"),
        ):
            with mock.patch.dict(os.environ, {"CROWDGPT_MPS_ADAMW8BIT": "1"}, clear=False):
                self.assertTrue(client.optim_capability._optimizer_8bit_available("MPS"))
                self.assertEqual(client.optim_capability._predict_optim("MPS"), "adamw8bit")
                self.assertEqual(client.optim_capability._detect_optim_capability(), ("adamw8bit", True, True))
                # Cohort forcing fp32 downgrades MPS cleanly to adamw32
                logs = []
                self.assertEqual(
                    client.task_meta._cohort_optimizer("adamw32", lambda _t, msg: logs.append(msg)),
                    "adamw32",
                )
                self.assertEqual(
                    client.task_meta._cohort_optimizer("adamw8bit", lambda _t, msg: logs.append(msg)),
                    "adamw8bit",
                )

            with mock.patch.dict(os.environ, {"CROWDGPT_MPS_ADAMW8BIT": "0"}, clear=False):
                self.assertFalse(client.optim_capability._optimizer_8bit_available("MPS"))
                self.assertEqual(client.optim_capability._predict_optim("MPS"), "adamw32")

    @unittest.skipUnless(HAS_MPS, "requires Apple Silicon MPS")
    def test_build_optimizers_selects_mps_adamw8bit_and_honors_adamw32(self):
        class _MiniMpsModel(nn.Module):
            optim_offload = False
            engram = None

            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(64, 64, bias=False).to("mps")
                self.norm = nn.LayerNorm(64).to("mps")

        model = _MiniMpsModel()
        with (
            mock.patch.object(client.device_state, "train_backend", "MPS"),
            mock.patch.dict(os.environ, {"CROWDGPT_MPS_ADAMW8BIT": "1"}, clear=False),
        ):
            ob8, _ = client.adamw._build_optimizers(model, lr=1e-4, force_mode=None)
            self.assertIsInstance(ob8.opts[0], m8.MpsAdamW8bit)
            ob32, _ = client.adamw._build_optimizers(model, lr=1e-4, force_mode="adamw32")
            self.assertIsInstance(ob32.opts[0], torch.optim.AdamW)

    def test_v17_placement_and_ckpt_plan_reclaim_4gb_with_8bit_adamw_on_mps(self):
        cfg = {
            "dim": 1536,
            "mlpHidden": 4352,
            "vocabSize": 65536,
            "useDeltanet": True,
            "mtpWeight": 0.2,
            "zLossWeight": 1e-4,
        }
        mps = torch.device("mps")
        # 16 GB Mac (12 GiB budget): u8=False spills 4 blocks to CPU streaming; u8=True keeps all 20/20 resident!
        _hg32, nl32, _ = crowd_v17._v17_plan_placement(cfg, mps, "MPS", 12.0, bs=1, sl=4096, u8=False, act_bytes=4)
        hg8, nl8, _ = crowd_v17._v17_plan_placement(cfg, mps, "MPS", 12.0, bs=1, sl=4096, u8=True, act_bytes=4)
        self.assertLess(nl32, 20)
        self.assertEqual(nl8, 20)
        self.assertTrue(hg8)

        # 32-64 GB Macs get strictly fewer checkpointed blocks with u8=True
        for budget in (24.0, 32.0, 47.0):
            ck32, _ = crowd_v17._v17_initial_ckpt_plan(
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
            )
            ck8, _ = crowd_v17._v17_initial_ckpt_plan(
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
                act_bytes=4,
                offload=False,
                budget_gb=budget,
                deltanet_kernel="torch",
                is_mps=True,
            )
            self.assertLess(ck8, ck32, f"expected fewer ckpt blocks with 8-bit AdamW at budget={budget}G")


if __name__ == "__main__":
    unittest.main()
