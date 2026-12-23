"""MLX's Metal attention kernels on MPS (``mlx_metal``).

Forward: MLX's steel attention kernel (32-query blocks, 32-key tiles, 4 simdgroups), saving the row
log-sum-exp. Backward: MLX's blocked backward (``sdpa_vjp_blocked``): per 512 x 512 block on or below the
diagonal, S = Q K^T and dP = dO V^T as steel GEMMs, one kernel for P and dS, then dQ, dK and dV as steel
GEMMs and reduce kernels that sum dK/dV over the query heads sharing a KV head. Vendored from
ml-explore/mlx (MIT) by scripts/gen_mlx_metal.py. M1 Max, bs 2, seq 2048, 16/4 heads, hd 96, fp32:
~26 ms forward+backward vs ~40 for flash_metal; +10.8% tok/s end to end (production-shaped run).

Anything it does not cover falls back to flash_metal (and from there to the chunked-backward SDPA).

Run:  python3 -m unittest tests.test_client.model.test_attention_mlx_metal -v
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

MPS = torch.device("mps")
_ON_MPS = unittest.skipUnless(
    torch.backends.mps.is_available() and client.kernels._MLX_METAL_OK,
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
class MlxMetalTest(unittest.TestCase):
    def check(self, q, k, v, go, tol=5e-6):
        want = _grads(_reference, *(t.double() for t in (q, k, v)), go.double())
        got = _grads(client.kernels._attn_mlx_metal, q.to(MPS), k.to(MPS), v.to(MPS), go.to(MPS))
        for name, g, w in zip(("out", "dq", "dk", "dv"), got, want):
            self.assertLess(_rel(g, w), tol, name)

    def test_passes_the_setup_check_with_gradients_past_one_block(self):
        client.kernel_select._attn_probe("mlx_metal", MPS, 2048, torch.float32)  # raises if dq/dk/dv are off

    def test_matches_float64_within_one_block(self):
        q, k, v = _qkv(T=256)
        self.check(q, k, v, torch.randn(q.shape))

    def test_matches_float64_across_blocks_and_the_diagonal(self):
        q, k, v = _qkv(B=1, T=1536)  # three 512-row blocks: six block pairs
        self.check(q, k, v, torch.randn(q.shape))

    def test_matches_float64_with_grouped_slc_tiling(self):
        q, k, v = _qkv(B=2, H=16, KV=4, T=1024, D=96)  # exercises n_grp=2 (B*H=32, bl=512) + WN=2 fwd
        self.check(q, k, v, torch.randn(q.shape))

    def test_matches_float64_across_supported_head_dims_and_small_seq(self):
        for D, T in ((64, 64), (72, 64), (80, 64), (96, 32), (128, 64)):
            with self.subTest(D=D, T=T):
                q, k, v = _qkv(B=1, H=8, KV=2, T=T, D=D, seed=D)
                self.check(q, k, v, torch.randn(q.shape))

    def test_one_query_head_per_kv_head(self):
        q, k, v = _qkv(H=4, KV=4, T=128)
        self.check(q, k, v, torch.randn(q.shape))

    def test_reads_the_projection_layout(self):
        # q = wq(x).view(B, T, H, D).transpose(1, 2): a [B, H, T, D] view over [B, T, H, D] memory.
        B, H, KV, T, D = 2, 16, 4, 128, 96
        g = torch.Generator().manual_seed(3)
        qn, kn, vn = (torch.randn(B, T, h, D, generator=g).to(MPS) for h in (H, KV, KV))
        q, k, v = (t.transpose(1, 2) for t in (qn, kn, vn))
        go = torch.randn(B, H, T, D, generator=g)
        want = _grads(_reference, *(t.cpu().double() for t in (q, k, v)), go.double())
        got = _grads(client.kernels._attn_mlx_metal, q, k, v, go.to(MPS))
        for g_, w in zip(got, want):
            self.assertLess(_rel(g_, w), 5e-6)

    def test_output_is_laid_out_for_the_output_projection(self):
        q, k, v = (t.to(MPS) for t in _qkv(T=64))
        o = client.kernels._attn_mlx_metal(q, k, v)
        self.assertEqual(o.shape, q.shape)
        self.assertTrue(o.transpose(1, 2).is_contiguous())  # wo(o.transpose(1, 2).view(B, T, C)) copies nothing

    def test_no_graph_breaks_inside_a_compiled_function(self):
        q, k, v = (t.to(MPS).requires_grad_(True) for t in _qkv(T=64))
        torch._dynamo.reset()
        explained = torch._dynamo.explain(lambda a, b, c: client.kernels._attn_mlx_metal(a, b, c).sum())(q, k, v)
        self.assertEqual(explained.graph_break_count, 0, explained.break_reasons)

    def test_compiled_matches_eager(self):
        q, k, v = _qkv(T=64)
        go = torch.randn(q.shape)
        torch._dynamo.reset()
        fn = torch.compile(client.kernels._attn_mlx_metal, backend="inductor", dynamic=False)
        got = _grads(fn, q.to(MPS), k.to(MPS), v.to(MPS), go.to(MPS))
        want = _grads(client.kernels._attn_mlx_metal, q.to(MPS), k.to(MPS), v.to(MPS), go.to(MPS))
        for g_, w in zip(got, want):
            self.assertLess(_rel(g_, w), 1e-6)


class FallbackTest(unittest.TestCase):
    """Shapes the kernels do not cover take flash_metal (which has its own fallback)."""

    def _falls_back(self, q, k, v):
        with mock.patch.object(client.kernels, "_attn_flash_metal", wraps=client.kernels._attn_flash_metal) as fb:
            client.kernels._attn_mlx_metal(q, k, v)
        self.assertEqual(fb.call_count, 1)

    @unittest.skipUnless(client.kernels._SDPA_GQA, "needs SDPA with enable_gqa")
    def test_cpu(self):
        self._falls_back(*_qkv(T=64))

    @_ON_MPS
    def test_sequence_not_a_multiple_of_32(self):
        self._falls_back(*(t.to(MPS) for t in _qkv(T=300)))

    @_ON_MPS
    def test_sequence_not_a_multiple_of_the_backward_block(self):
        self._falls_back(*(t.to(MPS) for t in _qkv(B=1, T=544)))

    @_ON_MPS
    def test_head_dim_without_an_mlx_tile(self):
        self._falls_back(*(t.to(MPS) for t in _qkv(T=64, D=40)))

    @_ON_MPS
    def test_half_precision(self):
        self._falls_back(*(t.to(MPS, torch.float16) for t in _qkv(T=64)))


class OrderTest(unittest.TestCase):
    def setUp(self):
        client.kernel_select._reset_attention_choice()
        self.addCleanup(client.kernel_select._reset_attention_choice)

    def test_registered_and_forceable(self):
        self.assertIs(client.kernels._ATTN_KERNELS["mlx_metal"], client.kernels._attn_mlx_metal)
        self.assertIn("mlx_metal", client.kernels._ATTN_FORCEABLE)

    def _order_on(self, chip):
        with (
            mock.patch.object(client.kernels, "_SDPA_GQA", True),
            mock.patch.object(client.kernels, "_FLASH_METAL_OK", True),
            mock.patch.object(client.kernels, "_MLX_METAL_OK", True),
            mock.patch.object(client.config, "HEAD_DIM", 96),
            mock.patch.object(client.kernel_select, "_apple_chip_name", return_value=chip),
        ):
            return client.kernel_select._attn_default_order(MPS)

    def test_default_on_max_and_ultra_ahead_of_flash_metal(self):
        # +11.5% end to end over flash_metal on an M1 Max (production shape, 4 rounds); its GEMM tiles are
        # MLX's pick for Max-class GPUs.
        for chip in ("Apple M1 Max", "Apple M2 Ultra"):
            self.assertEqual(
                self._order_on(chip), ["mlx_metal", "flash_metal", "sdpa_chunkbwd", "sdpa", "sdpa_expanded"], chip
            )

    def test_other_chips_keep_flash_metal_until_measured(self):
        for chip in ("Apple M1", "Apple M2 Pro", ""):
            self.assertEqual(self._order_on(chip), ["flash_metal", "sdpa_chunkbwd", "sdpa", "sdpa_expanded"], chip)

    def test_chip_name_is_a_string(self):
        self.assertIsInstance(client.kernel_select._apple_chip_name(), str)

    def test_not_the_default_when_its_shaders_are_unavailable(self):
        with (
            mock.patch.object(client.kernels, "_SDPA_GQA", True),
            mock.patch.object(client.kernels, "_FLASH_METAL_OK", True),
            mock.patch.object(client.kernels, "_MLX_METAL_OK", False),
            mock.patch.object(client.config, "HEAD_DIM", 96),
        ):
            self.assertEqual(
                client.kernel_select._attn_default_order(MPS), ["flash_metal", "sdpa_chunkbwd", "sdpa", "sdpa_expanded"]
            )

    def test_cpu_unchanged(self):
        self.assertEqual(client.kernel_select._attn_default_order(torch.device("cpu")), ["sdpa", "sdpa_expanded"])


class MlxGemmTiles(unittest.TestCase):
    """The backward's dQ/dK/dV GEMMs are head-dim wide; at 96 MLX's 64-wide tile wastes half of its second tile."""

    def test_head_dim_96_outputs_take_tiles_that_divide_it(self):
        _bm, bn, _bk, _wm, _wn = client.kernels._mx_gemm_tiles(96)
        self.assertEqual(96 % bn, 0)
        self.assertEqual(client.kernels._mx_gemm_tiles(96), client.kernels._MX_G_NARROW)

    def test_outputs_that_fill_mlx_tiles_keep_them(self):
        for n in (64, 128, 512, 2048):
            self.assertEqual(client.kernels._mx_gemm_tiles(n), client.kernels._MX_G)

    def test_widths_that_neither_tile_divides_keep_mlx_tiles(self):
        for n in (72, 80):
            self.assertEqual(client.kernels._mx_gemm_tiles(n), client.kernels._MX_G)


if __name__ == "__main__":
    unittest.main()
