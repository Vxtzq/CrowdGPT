"""Tests for the MPS contiguous-BMM + fused Metal CE/Z/MTP vocabulary head."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client
from crowdgpt.client.model import vocab_head_metal

MPS = torch.device("mps")
_ON_MPS = unittest.skipUnless(
    torch.backends.mps.is_available() and vocab_head_metal._VOCAB_HEAD_METAL_OK,
    "needs MPS with compile_shader",
)


def _rel(a, b):
    return float((a - b).norm().item() / max(b.norm().item(), 1e-12))


class VocabHeadMetalGuardTest(unittest.TestCase):
    def test_cpu_rejected(self):
        h = torch.randn(2, 16, 64)
        w = torch.randn(4096, 64)
        self.assertFalse(vocab_head_metal.can_use(h, w))

    def test_env_disable_turns_kernel_off(self):
        dev = mock.Mock(type="mps")
        h = mock.Mock(device=dev, dtype=torch.float32)
        w = mock.Mock(device=dev, dtype=torch.float32, ndim=2, shape=(65536, 1536))
        with mock.patch.object(vocab_head_metal, "_VOCAB_HEAD_METAL_OK", True):
            with mock.patch.dict(os.environ, {"CROWDGPT_BMM_HEAD_METAL": "0"}):
                self.assertFalse(vocab_head_metal.can_use(h, w))
            with mock.patch.dict(os.environ, {"CROWDGPT_BMM_HEAD_METAL": "1"}):
                self.assertTrue(vocab_head_metal.can_use(h, w))

    def test_unsupported_vocab_or_dtype_rejected(self):
        dev = mock.Mock(type="mps")
        with (
            mock.patch.object(vocab_head_metal, "_VOCAB_HEAD_METAL_OK", True),
            mock.patch.dict(os.environ, {"CROWDGPT_BMM_HEAD_METAL": "1"}),
        ):
            for hd, wd, vocab in (
                (torch.float16, torch.float16, 65536),
                (torch.float32, torch.float16, 65536),
                (torch.float32, torch.float32, 151669),  # not divisible by 4096
                (torch.float32, torch.float32, 2048),  # smaller than 4096
            ):
                h = mock.Mock(device=dev, dtype=hd)
                w = mock.Mock(device=dev, dtype=wd, ndim=2, shape=(vocab, 1536))
                self.assertFalse(vocab_head_metal.can_use(h, w), (hd, wd, vocab))


@_ON_MPS
class VocabHeadMetalMpsTest(unittest.TestCase):
    def _ref_head(self, xe, mtp_h, w, y_main, y_mtp, z_w, mtp_w, chunk):
        xe_r = xe.detach().clone().requires_grad_(xe.requires_grad)
        mtp_r = None if mtp_h is None else mtp_h.detach().clone().requires_grad_(mtp_h.requires_grad)
        w_r = w.detach().clone().requires_grad_(w.requires_grad)
        lo, ce = client.crowd_v17._v17_chunked_cross_entropy(
            xe_r,
            w_r,
            y_main,
            z_weight=z_w,
            chunk_tokens=chunk,
            use_checkpoint=False,
            report_ce=True,
        )
        if mtp_r is not None and mtp_w > 0.0:
            lo = lo + mtp_w * client.crowd_v17._v17_chunked_cross_entropy(
                mtp_r,
                w_r,
                y_mtp,
                z_weight=0.0,
                chunk_tokens=chunk,
                use_checkpoint=False,
            )
        if lo.requires_grad:
            (lo * 0.25).backward()
        torch.mps.synchronize()
        return (
            float(lo.item()),
            float(ce.item()),
            None if xe_r.grad is None else xe_r.grad.detach().cpu(),
            None if (mtp_r is None or mtp_r.grad is None) else mtp_r.grad.detach().cpu(),
            None if w_r.grad is None else w_r.grad.detach().cpu(),
        )

    def test_main_z_and_mtp_parity_with_ignored_tokens(self):
        torch.manual_seed(42)
        V, D, B, T = 8192, 128, 2, 96
        xe = (torch.randn(B, T, D, device=MPS) * 0.5).requires_grad_(True)
        mtp_h = (torch.randn(B, T - 1, D, device=MPS) * 0.5).requires_grad_(True)
        w = (torch.randn(V, D, device=MPS) * 0.1).requires_grad_(True)
        y_main = torch.randint(0, V, (B, T), device=MPS)
        y_main[0, :7] = -100
        y_mtp = torch.randint(0, V, (B, T - 1), device=MPS)
        y_mtp[1, -5:] = -100

        ref_lo, ref_ce, ref_gx, ref_gm, ref_gw = self._ref_head(xe, mtp_h, w, y_main, y_mtp, 1e-4, 0.3, 64)
        xe2 = xe.detach().clone().requires_grad_(True)
        mtp2 = mtp_h.detach().clone().requires_grad_(True)
        w2 = w.detach().clone().requires_grad_(True)
        lo, ce = vocab_head_metal.fused_v17_head_loss(
            xe2,
            mtp2,
            w2,
            y_main,
            y_mtp,
            z_weight=1e-4,
            mtp_weight=0.3,
            chunk_tokens=64,
            ks=4096,
        )
        (lo * 0.25).backward()
        torch.mps.synchronize()

        self.assertLess(abs(float(lo.item()) - ref_lo) / abs(ref_lo), 1e-6)
        self.assertLess(abs(float(ce.item()) - ref_ce) / abs(ref_ce), 1e-6)
        self.assertLess(_rel(xe2.grad.cpu(), ref_gx), 1e-5)
        self.assertLess(_rel(mtp2.grad.cpu(), ref_gm), 1e-5)
        self.assertLess(_rel(w2.grad.cpu(), ref_gw), 1e-5)

    def test_all_ignored_targets_yield_zero_loss_and_grads(self):
        torch.manual_seed(7)
        V, D = 4096, 64
        xe = torch.randn(1, 32, D, device=MPS, requires_grad=True)
        w = torch.randn(V, D, device=MPS, requires_grad=True)
        y = torch.full((1, 32), -100, dtype=torch.long, device=MPS)
        lo, ce = vocab_head_metal.fused_v17_head_loss(
            xe,
            None,
            w,
            y,
            None,
            z_weight=1e-4,
            mtp_weight=0.0,
            chunk_tokens=32,
            ks=4096,
        )
        lo.backward()
        torch.mps.synchronize()
        self.assertEqual(float(lo.item()), 0.0)
        self.assertEqual(float(ce.item()), 0.0)
        self.assertEqual(float(xe.grad.abs().max().item()), 0.0)
        self.assertEqual(float(w.grad.abs().max().item()), 0.0)

    def test_no_grad_eval_and_extreme_logits(self):
        torch.manual_seed(9)
        V, D = 8192, 64
        xe = torch.randn(1, 48, D, device=MPS) * 6.0  # produces large logit magnitudes (~±40)
        w = torch.randn(V, D, device=MPS) * 0.8
        y = torch.randint(0, V, (1, 48), device=MPS)
        with torch.no_grad():
            ref_lo, ref_ce, _, _, _ = self._ref_head(xe, None, w, y, None, 1e-4, 0.0, 32)
            lo, ce = vocab_head_metal.fused_v17_head_loss(
                xe,
                None,
                w,
                y,
                None,
                z_weight=1e-4,
                mtp_weight=0.0,
                chunk_tokens=32,
                ks=4096,
            )
            torch.mps.synchronize()
        self.assertLess(abs(float(lo.item()) - ref_lo) / abs(ref_lo), 1e-6)
        self.assertLess(abs(float(ce.item()) - ref_ce) / abs(ref_ce), 1e-6)

    def test_production_vocab_65536_parity(self):
        torch.manual_seed(11)
        V, D = 65536, 1536
        xe = (torch.randn(1, 64, D, device=MPS) * 0.2).requires_grad_(True)
        w = (torch.randn(V, D, device=MPS) * 0.02).requires_grad_(True)
        y = torch.randint(0, V, (1, 64), device=MPS)
        ref_lo, ref_ce, ref_gx, _, ref_gw = self._ref_head(xe, None, w, y, None, 1e-4, 0.0, 64)
        xe2 = xe.detach().clone().requires_grad_(True)
        w2 = w.detach().clone().requires_grad_(True)
        lo, ce = vocab_head_metal.fused_v17_head_loss(
            xe2,
            None,
            w2,
            y,
            None,
            z_weight=1e-4,
            mtp_weight=0.0,
            chunk_tokens=64,
            ks=4096,
        )
        (lo * 0.25).backward()
        torch.mps.synchronize()
        self.assertLess(abs(float(lo.item()) - ref_lo) / abs(ref_lo), 1e-6)
        self.assertLess(abs(float(ce.item()) - ref_ce) / abs(ref_ce), 1e-6)
        self.assertLess(_rel(xe2.grad.cpu(), ref_gx), 1e-5)
        self.assertLess(_rel(w2.grad.cpu(), ref_gw), 1e-5)

    def test_small_ks_non_unrolled_path_parity(self):
        torch.manual_seed(13)
        V, D = 2048, 64
        xe = (torch.randn(1, 32, D, device=MPS) * 0.4).requires_grad_(True)
        w = (torch.randn(V, D, device=MPS) * 0.1).requires_grad_(True)
        y = torch.randint(0, V, (1, 32), device=MPS)
        ref_lo, ref_ce, ref_gx, _, ref_gw = self._ref_head(xe, None, w, y, None, 1e-4, 0.0, 32)
        xe2 = xe.detach().clone().requires_grad_(True)
        w2 = w.detach().clone().requires_grad_(True)
        lo, ce = vocab_head_metal.fused_v17_head_loss(
            xe2,
            None,
            w2,
            y,
            None,
            z_weight=1e-4,
            mtp_weight=0.0,
            chunk_tokens=32,
            ks=1024,
        )
        (lo * 0.25).backward()
        torch.mps.synchronize()
        self.assertLess(abs(float(lo.item()) - ref_lo) / abs(ref_lo), 1e-6)
        self.assertLess(abs(float(ce.item()) - ref_ce) / abs(ref_ce), 1e-6)
        self.assertLess(_rel(xe2.grad.cpu(), ref_gx), 1e-5)
        self.assertLess(_rel(w2.grad.cpu(), ref_gw), 1e-5)

    def test_crowd_v17_forward_loss_wiring_matches_pytorch_fallback(self):
        torch.manual_seed(17)
        cfg = {
            "modelVersion": "v1.7",
            "architecture": "CrowdV17",
            "vocabSize": 4096,
            "dim": 64,
            "numEntryLayers": 1,
            "numCoreLayers": 1,
            "numExitLayers": 1,
            "numLoops": 1,
            "maxLoops": 1,
            "effectiveLayers": 3,
            "nHeads": 4,
            "nKvHeads": 2,
            "headDim": 16,
            "maxSeqLen": 64,
            "mlpHidden": 128,
            "engramBuckets": 0,
            "useDeltanet": False,
        }
        model = client.crowd_v17.CrowdV17("MPS", MPS, model_cfg=cfg, gpu_layers=3, bs=1, sl=32, act_bytes_override=4)
        model.train()
        seq = torch.randint(0, 4096, (1, 33))
        x, y = seq[:, :-1], seq[:, 1:]

        model.zero_grad(set_to_none=True)
        with mock.patch.dict(os.environ, {"CROWDGPT_BMM_HEAD_METAL": "0"}):
            lo_ref, _, _ = model.forward_loss(x, y, sl=32, loss_chunk=32)
            lo_ref.backward()
        torch.mps.synchronize()
        ref_loss = float(lo_ref.item())
        ref_ce = float(model.last_next_token_ce.item())
        ref_grads = {n: p.grad.detach().cpu().clone() for n, p in model.named_parameters() if p.grad is not None}

        model.zero_grad(set_to_none=True)
        with mock.patch.dict(os.environ, {"CROWDGPT_BMM_HEAD_METAL": "1"}):
            lo_got, _, _ = model.forward_loss(x, y, sl=32, loss_chunk=32)
            lo_got.backward()
        torch.mps.synchronize()

        self.assertLess(abs(float(lo_got.item()) - ref_loss) / abs(ref_loss), 1e-6)
        self.assertLess(abs(float(model.last_next_token_ce.item()) - ref_ce) / abs(ref_ce), 1e-6)
        for n, r in ref_grads.items():
            g = model.get_parameter(n).grad.detach().cpu()
            self.assertLess(_rel(g, r), 1e-4, n)


if __name__ == "__main__":
    unittest.main()
