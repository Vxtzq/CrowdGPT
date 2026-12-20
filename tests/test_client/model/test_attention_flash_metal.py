"""Fused Metal flash attention for MPS (``flash_metal``).

Forward: tiled online softmax, saving the row log-sum-exp. Backward: FlashAttention-2
split, a query-outer dQ kernel and a key-outer dK/dV kernel, recomputing P from the
log-sum-exp; no T x T matrix and no partial buffers. M1 Max, bs 2, seq 2048, 16/4 heads,
hd 96, fp32: ~41 ms forward+backward vs 58 for sdpa_chunkbwd and 85 for SDPA.

Inside compiled blocks sdpa_chunkbwd's PyTorch backward is fused by inductor (44 ms), so
the end-to-end gain over it is +3.7% (production-shaped run, M1 Max): the MPS default when the
shader compiles and the head dim is 96; CROWDGPT_ATTN=sdpa_chunkbwd restores the previous one.
Anything it does not cover (not MPS, not fp32, head dim != 96, T not a multiple of 32)
falls back to the chunked-backward SDPA kernel, so the forward never fails over a shape.

Run:  python3 -m unittest tests.test_attention_flash_metal -v
"""

import os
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
import client  # noqa: E402

MPS = torch.device("mps")
_ON_MPS = unittest.skipUnless(
    torch.backends.mps.is_available() and client.kernels._FLASH_METAL_OK,
    "needs MPS with compile_shader and torch.library.custom_op",
)


def _qkv(B=2, H=16, KV=4, T=256, D=96, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(B, h, T, D, generator=g) for h in (H, KV, KV))


def _reference(q, k, v):
    h = q.size(1)
    return F.scaled_dot_product_attention(
        q, client.kernels._expand_kv_heads(k, h), client.kernels._expand_kv_heads(v, h), is_causal=True
    )


def _grads(fn, q, k, v, go):
    q, k, v = (t.detach().requires_grad_(True) for t in (q, k, v))
    o = fn(q, k, v)
    o.backward(go.to(o.dtype))
    return [x.detach().cpu().double() for x in (o, q.grad, k.grad, v.grad)]


def _rel(a, b):
    return ((a - b).norm() / b.norm()).item()


@_ON_MPS
class FlashMetalTest(unittest.TestCase):
    def check(self, q, k, v, go, tol=5e-6):
        want = _grads(_reference, *(t.double() for t in (q, k, v)), go.double())
        got = _grads(client.kernels._attn_flash_metal, q.to(MPS), k.to(MPS), v.to(MPS), go.to(MPS))
        for name, g, w in zip(("out", "dq", "dk", "dv"), got, want):
            self.assertLess(_rel(g, w), tol, name)

    def test_matches_float64_over_many_blocks(self):
        q, k, v = _qkv(T=256)
        self.check(q, k, v, torch.randn(q.shape))

    def test_one_query_head_per_kv_head(self):
        q, k, v = _qkv(H=4, KV=4, T=128)
        self.check(q, k, v, torch.randn(q.shape))

    def test_reads_the_projection_layout_without_copies(self):
        # q = wq(x).view(B, T, H, D).transpose(1, 2): a [B, H, T, D] view over [B, T, H, D] memory.
        B, H, KV, T, D = 2, 16, 4, 128, 96
        g = torch.Generator().manual_seed(3)
        qn, kn, vn = (torch.randn(B, T, h, D, generator=g).to(MPS) for h in (H, KV, KV))
        q, k, v = (t.transpose(1, 2) for t in (qn, kn, vn))
        go = torch.randn(B, H, T, D, generator=g)
        want = _grads(_reference, *(t.cpu().double() for t in (q, k, v)), go.double())
        got = _grads(client.kernels._attn_flash_metal, q, k, v, go.to(MPS))
        for g_, w in zip(got, want):
            self.assertLess(_rel(g_, w), 5e-6)

    def test_output_is_laid_out_for_the_output_projection(self):
        q, k, v = (t.to(MPS) for t in _qkv(T=64))
        o = client.kernels._attn_flash_metal(q, k, v)
        self.assertEqual(o.shape, q.shape)
        self.assertTrue(o.transpose(1, 2).is_contiguous())  # wo(o.transpose(1, 2).view(B, T, C)) copies nothing

    def test_no_graph_breaks_inside_a_compiled_function(self):
        q, k, v = (t.to(MPS).requires_grad_(True) for t in _qkv(T=64))
        torch._dynamo.reset()
        explained = torch._dynamo.explain(lambda a, b, c: client.kernels._attn_flash_metal(a, b, c).sum())(q, k, v)
        self.assertEqual(explained.graph_break_count, 0, explained.break_reasons)

    def test_compiled_matches_eager(self):
        q, k, v = _qkv(T=64)
        go = torch.randn(q.shape)
        torch._dynamo.reset()
        fn = torch.compile(client.kernels._attn_flash_metal, backend="inductor", dynamic=False)
        got = _grads(fn, q.to(MPS), k.to(MPS), v.to(MPS), go.to(MPS))
        want = _grads(client.kernels._attn_flash_metal, q.to(MPS), k.to(MPS), v.to(MPS), go.to(MPS))
        for g_, w in zip(got, want):
            self.assertLess(_rel(g_, w), 1e-6)


class FallbackTest(unittest.TestCase):
    """Shapes the kernel does not cover take the chunked-backward SDPA kernel."""

    def _falls_back(self, q, k, v):
        with mock.patch.object(client.kernels, "_attn_sdpa_chunkbwd", wraps=client.kernels._attn_sdpa_chunkbwd) as fb:
            client.kernels._attn_flash_metal(q, k, v)
        self.assertEqual(fb.call_count, 1)

    @unittest.skipUnless(client.kernels._SDPA_GQA, "needs SDPA with enable_gqa")
    def test_cpu(self):
        self._falls_back(*_qkv(T=64))

    @_ON_MPS
    def test_sequence_not_a_multiple_of_32(self):
        self._falls_back(*(t.to(MPS) for t in _qkv(T=300)))

    @_ON_MPS
    def test_other_head_dim(self):
        self._falls_back(*(t.to(MPS) for t in _qkv(T=64, D=64)))

    @_ON_MPS
    def test_half_precision(self):
        self._falls_back(*(t.to(MPS, torch.float16) for t in _qkv(T=64)))


class OrderTest(unittest.TestCase):
    def setUp(self):
        client.kernel_select._reset_attention_choice()
        self.addCleanup(client.kernel_select._reset_attention_choice)

    def test_registered_and_forceable(self):
        self.assertIs(client.kernels._ATTN_KERNELS["flash_metal"], client.kernels._attn_flash_metal)
        self.assertIn("flash_metal", client.kernels._ATTN_FORCEABLE)

    def test_default_on_mps_ahead_of_the_chunked_backward(self):
        # +3.7% end to end over sdpa_chunkbwd on an M1 Max (production shape, 3 rounds).
        with (
            mock.patch.object(client.kernels, "_SDPA_GQA", True),
            mock.patch.object(client.kernels, "_FLASH_METAL_OK", True),
            mock.patch.object(client.kernels, "_MLX_METAL_OK", False),
            mock.patch.object(client.config, "HEAD_DIM", 96),
        ):
            self.assertEqual(
                client.kernel_select._attn_default_order(MPS), ["flash_metal", "sdpa_chunkbwd", "sdpa", "sdpa_expanded"]
            )

    def test_not_the_default_when_the_shader_is_unavailable(self):
        with (
            mock.patch.object(client.kernels, "_SDPA_GQA", True),
            mock.patch.object(client.kernels, "_FLASH_METAL_OK", False),
            mock.patch.object(client.kernels, "_MLX_METAL_OK", False),
            mock.patch.object(client.config, "HEAD_DIM", 96),
        ):
            self.assertEqual(client.kernel_select._attn_default_order(MPS), ["sdpa_chunkbwd", "sdpa", "sdpa_expanded"])

    def test_not_the_default_for_other_head_dims(self):
        with (
            mock.patch.object(client.kernels, "_SDPA_GQA", True),
            mock.patch.object(client.kernels, "_FLASH_METAL_OK", True),
            mock.patch.object(client.kernels, "_MLX_METAL_OK", False),
            mock.patch.object(client.config, "HEAD_DIM", 64),
        ):
            self.assertEqual(client.kernel_select._attn_default_order(MPS), ["sdpa_chunkbwd", "sdpa", "sdpa_expanded"])

    def test_fastest_policy_times_it_on_mps(self):
        with (
            mock.patch.dict(os.environ, {"CROWDGPT_ATTN": "fastest"}),
            mock.patch.object(
                client.kernel_select,
                "_attn_probe",
                side_effect=lambda n, *a, **kw: 0.01 if n == "flash_metal" else 0.02,
            ),
        ):
            self.assertEqual(client.kernel_select._select_attention(MPS, 64), "flash_metal")

    def test_cpu_unchanged(self):
        self.assertEqual(client.kernel_select._attn_default_order(torch.device("cpu")), ["sdpa", "sdpa_expanded"])


if __name__ == "__main__":
    unittest.main()
