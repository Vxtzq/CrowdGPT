"""Unit tests for the PyTorch volunteer broker-GPU verifier (broker-verify-v1)."""

from __future__ import annotations

import json
import struct
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as _missing:  # pragma: no cover - stdlib-only CI job
    raise unittest.SkipTest(f"needs torch/numpy: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402,F401 - binds launcher.CLIENT_FILE

from crowdgpt.client.training import broker_verify as bv  # noqa: E402
from crowdgpt.client.transfer import sparse, spk2  # noqa: E402


def _make_bvd1(header: dict, base_raw: bytes, engram_tail: bytes = b"") -> bytes:
    hb = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return bv.BVD1_MAGIC + struct.pack("<I", len(hb)) + hb + base_raw + engram_tail


class _TinyModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, vocab, bias=False)
        self.engram = nn.Module()
        self.engram.table = nn.Embedding(8, 4)
        self.last_next_token_ce = None
        self.main_device = torch.device("cpu")
        self.use_ckpt = False
        self._is_crowd_v17 = True

    def flat_numel(self) -> int:
        return self.emb.weight.numel() + self.proj.weight.numel()

    def forward_loss(self, x, y, sl=None, stream_dtype=None, loss_chunk=None):
        h = self.emb(x)
        logits = self.proj(h)
        lo = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        self.last_next_token_ce = lo.detach()
        return lo, h, self.proj.weight


class TestBrokerVerifyClient(unittest.TestCase):
    def test_decode_bvd1_spk2_and_engram_apply_and_revert(self):
        torch.manual_seed(7)
        m = _TinyModel()
        total = m.flat_numel()
        base_emb = m.emb.weight.detach().clone()
        base_proj = m.proj.weight.detach().clone()
        base_eng = m.engram.table.weight.detach().clone()

        rng = np.random.RandomState(123)
        delta_vec = (rng.randn(total).astype(np.float32)) * 0.05
        writer = spk2.SPK2Writer(total, frac=0.25, chunk=256)
        writer.feed(delta_vec)
        spk2_raw = writer.finish()

        eng_rows = np.array([1, 5], dtype="<u4")
        eng_vals_f32 = torch.tensor([[0.1, -0.2, 0.3, -0.4], [-0.5, 0.25, -0.125, 0.5]], dtype=torch.float32)
        eng_vals_u16 = eng_vals_f32.to(torch.bfloat16).view(torch.int16).numpy().astype("<u2")
        engram_tail = struct.pack("<I", len(eng_rows)) + eng_rows.tobytes() + eng_vals_u16.tobytes()

        blob = _make_bvd1(
            {
                "protocol": bv.PROTOCOL,
                "modelSize": total,
                "baseCodec": "sparse",
                "baseBytes": len(spk2_raw),
                "engramDim": 4,
                "engramBuckets": 8,
            },
            spk2_raw,
            engram_tail,
        )
        decoded = bv.decode_bvd1(blob)
        self.assertEqual(decoded["base_kind"], "sparse")
        self.assertEqual(decoded["engram_indices"].tolist(), [1, 5])

        touched = bv.apply_decoded_delta_inplace(m, decoded, sign=1.0)
        self.assertGreater(touched, 0)
        self.assertGreater((m.emb.weight - base_emb).abs().max().item(), 1e-4)
        self.assertGreater((m.proj.weight - base_proj).abs().max().item(), 1e-4)
        self.assertTrue(
            torch.allclose(
                m.engram.table.weight[1] - base_eng[1],
                eng_vals_f32[0].to(torch.bfloat16).float(),
                atol=1e-3,
            )
        )
        self.assertTrue(torch.allclose(m.engram.table.weight[0], base_eng[0]))

        bv.apply_decoded_delta_inplace(m, decoded, sign=-1.0)
        self.assertTrue(torch.allclose(m.emb.weight, base_emb, atol=1e-5))
        self.assertTrue(torch.allclose(m.proj.weight, base_proj, atol=1e-5))
        self.assertTrue(torch.allclose(m.engram.table.weight, base_eng, atol=1e-5))

    def test_decode_bvd1_spk1_and_dense(self):
        m = _TinyModel()
        total = m.flat_numel()
        idx = torch.tensor([0, 7, total - 1], dtype=torch.int64)
        vals = torch.tensor([0.25, -0.5, 0.125], dtype=torch.float32)
        spk1_raw = sparse.encode_block([(idx, vals)], total)
        blob = _make_bvd1(
            {"protocol": bv.PROTOCOL, "modelSize": total, "baseCodec": "sparse", "baseBytes": len(spk1_raw), "engramDim": 4},
            spk1_raw,
            struct.pack("<I", 0),
        )
        decoded = bv.decode_bvd1(blob)
        self.assertEqual(decoded["base_indices"].tolist(), [0, 7, total - 1])
        self.assertTrue(torch.allclose(decoded["base_values"], vals, atol=1e-2))

        dense_bf16 = torch.full((total,), 0.0625, dtype=torch.bfloat16)
        dense_raw = dense_bf16.view(torch.int16).numpy().astype("<u2").tobytes()
        blob_d = _make_bvd1(
            {"protocol": bv.PROTOCOL, "modelSize": total, "baseCodec": "dense", "baseBytes": len(dense_raw), "engramDim": 4},
            dense_raw,
            struct.pack("<I", 0),
        )
        dec_d = bv.decode_bvd1(blob_d)
        self.assertEqual(dec_d["base_kind"], "dense")
        self.assertEqual(dec_d["base_dense"].numel(), total)

    def test_eval_windows_separates_honest_vs_poisoned_delta(self):
        torch.manual_seed(42)
        m = _TinyModel(vocab=32, dim=16)
        total = m.flat_numel()
        # Synthetic repeating token sequences with clear next-token structure.
        windows = []
        for w in range(8):
            seq = torch.tensor([(w + i) % 32 for i in range(33)], dtype=torch.long)
            windows.append((seq[:-1], seq[1:]))

        base_losses = bv.eval_windows_losses(m, windows, seq_len=32, ua=False, ad=torch.float32)
        self.assertEqual(len(base_losses), 8)

        # Compute an honest 1-step SGD delta on these sequences.
        orig = torch.cat([m.emb.weight.detach().reshape(-1), m.proj.weight.detach().reshape(-1)]).clone()
        m.train()
        opt = torch.optim.SGD(m.parameters(), lr=0.2)
        for inp, tgt in windows:
            opt.zero_grad()
            lo, _, _ = m.forward_loss(inp.unsqueeze(0), tgt.unsqueeze(0))
            lo.backward()
            opt.step()
        trained = torch.cat([m.emb.weight.detach().reshape(-1), m.proj.weight.detach().reshape(-1)])
        honest_delta = (trained - orig).numpy().astype(np.float32)
        poison_delta = (-5.0 * honest_delta).astype(np.float32)

        # Reset back to base weights
        with torch.no_grad():
            n_emb = m.emb.weight.numel()
            m.emb.weight.copy_(orig[:n_emb].view_as(m.emb.weight))
            m.proj.weight.copy_(orig[n_emb:].view_as(m.proj.weight))

        def _eval_spk2(delta_arr):
            w = spk2.SPK2Writer(total, frac=0.5, chunk=256)
            w.feed(delta_arr)
            raw = w.finish()
            dec = bv.decode_bvd1(
                _make_bvd1({"protocol": bv.PROTOCOL, "modelSize": total, "baseCodec": "sparse", "baseBytes": len(raw)}, raw)
            )
            bv.apply_decoded_delta_inplace(m, dec, sign=1.0)
            losses = bv.eval_windows_losses(m, windows, seq_len=32, ua=False, ad=torch.float32)
            bv.apply_decoded_delta_inplace(m, dec, sign=-1.0)
            return losses

        honest_losses = _eval_spk2(honest_delta)
        poison_losses = _eval_spk2(poison_delta)
        self.assertLess(sum(honest_losses) / 8.0, sum(base_losses) / 8.0 - 0.05)
        self.assertGreater(sum(poison_losses) / 8.0, sum(base_losses) / 8.0 + 0.2)

    def test_client_enabled_env_toggle(self):
        self.assertFalse(bv.client_enabled({"CROWDGPT_BROKER_VERIFY_CLIENT": "0"}))
        self.assertFalse(bv.client_enabled({"CROWDGPT_BROKER_VERIFY_CLIENT": "off"}))


if __name__ == "__main__":
    unittest.main()
