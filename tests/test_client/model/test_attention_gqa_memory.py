"""FP32 grouped-head attention on CUDA must not fall back to SDPA's math kernel.

With enable_gqa=True, PyTorch has no memory-efficient or flash kernel for FP32,
so SDPA builds the full T x T attention matrix per head. At 4,096 tokens and 16
heads that is 1 GiB per copy and over 4 GiB for one forward and backward, which
is why 4 to 6 GB cards ran out of memory on Crowd-v1.7 FP32 tasks. Expanding the
K/V heads first lets SDPA pick the memory-efficient kernel (under 200 MiB).

Run:  python3 -m unittest tests.test_client.model.test_attention_gqa_memory -v
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
    import torch.nn.functional as F
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client

kernels = client.kernels


def _qkv(T=24, nh=4, nkv=2, hd=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, nh, T, hd, generator=g)
    k = torch.randn(1, nkv, T, hd, generator=g)
    v = torch.randn(1, nkv, T, hd, generator=g)
    return q, k, v


@unittest.skipUnless(kernels._SDPA_GQA, "this torch has no enable_gqa")
class GqaMemoryTest(unittest.TestCase):
    def test_only_nvidia_fp32_lacks_a_fused_gqa_kernel(self):
        with mock.patch.object(torch.version, "hip", None, create=True):
            self.assertFalse(kernels._sdpa_fuses_gqa("cuda", torch.float32))
        with mock.patch.object(torch.version, "hip", "7.2.4", create=True):
            self.assertTrue(kernels._sdpa_fuses_gqa("cuda", torch.float32))
        self.assertTrue(kernels._sdpa_fuses_gqa("cuda", torch.bfloat16))
        self.assertTrue(kernels._sdpa_fuses_gqa("cuda", torch.float16))
        self.assertTrue(kernels._sdpa_fuses_gqa("cpu", torch.float32))
        self.assertTrue(kernels._sdpa_fuses_gqa("mps", torch.float32))

    def test_unfused_gqa_calls_sdpa_with_expanded_heads(self):
        q, k, v = _qkv()
        real = F.scaled_dot_product_attention
        calls = []

        def spy(q_, k_, v_, **kw):
            calls.append((k_.size(1), v_.size(1), kw))
            return real(q_, k_, v_, **kw)

        with (
            mock.patch.object(kernels, "_sdpa_fuses_gqa", return_value=False),
            mock.patch.object(kernels.F, "scaled_dot_product_attention", side_effect=spy),
        ):
            out = kernels._attn_sdpa(q, k, v)
        self.assertEqual(len(calls), 1)
        k_heads, v_heads, kw = calls[0]
        self.assertEqual((k_heads, v_heads), (q.size(1), q.size(1)))
        self.assertNotIn("enable_gqa", kw)
        ref = real(q, k, v, is_causal=True, enable_gqa=True)
        torch.testing.assert_close(out, ref)

    def test_fused_gqa_keeps_grouped_heads(self):
        q, k, v = _qkv()
        real = F.scaled_dot_product_attention
        calls = []

        def spy(q_, k_, v_, **kw):
            calls.append((k_.size(1), kw))
            return real(q_, k_, v_, **kw)

        with mock.patch.object(kernels.F, "scaled_dot_product_attention", side_effect=spy):
            kernels._attn_sdpa(q, k, v)
        self.assertEqual(calls[0][0], k.size(1))
        self.assertTrue(calls[0][1].get("enable_gqa"))

    def test_expanded_path_gradients_match_grouped(self):
        q, k, v = (t.requires_grad_() for t in _qkv(seed=3))
        with mock.patch.object(kernels, "_sdpa_fuses_gqa", return_value=False):
            kernels._attn_sdpa(q, k, v).square().sum().backward()
        got = [t.grad.clone() for t in (q, k, v)]
        for t in (q, k, v):
            t.grad = None
        F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).square().sum().backward()
        for a, b in zip(got, (q.grad, k.grad, v.grad)):
            torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main()
