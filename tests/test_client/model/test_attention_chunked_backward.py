"""Causal attention with SDPA's forward and a chunked, recomputing backward (MPS default).

On MPS, SDPA's fused forward is fast (7 ms at bs 2, seq 2048, 16/4 heads, hd 96 on an
M1 Max) but its backward takes 77 ms and the forward keeps ~800 MiB per block for it.
``sdpa_chunkbwd`` keeps SDPA's forward and saves only q, k, v and the output. Backward
recomputes the probabilities one block of queries at a time, against only the keys that
block can see, so the masked half is skipped. The forward output is SDPA's own; the
gradients differ only by rounding.

Run:  python3 -m unittest tests.test_attention_chunked_backward -v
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
import client

MPS = torch.device("mps")
_GQA = unittest.skipUnless(client.kernels._SDPA_GQA, "needs SDPA with enable_gqa (torch >= 2.5)")


def _qkv(B=2, H=4, KV=2, T=300, D=16, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(B, h, T, D, generator=g, dtype=dtype) for h in (H, KV, KV))


def _grads(fn, q, k, v, go):
    q, k, v = (t.detach().requires_grad_(True) for t in (q, k, v))
    o = fn(q, k, v)
    o.backward(go.to(o.dtype))
    return [o.detach(), q.grad, k.grad, v.grad]


def _reference(q, k, v):
    h = q.size(1)
    return F.scaled_dot_product_attention(
        q, client.kernels._expand_kv_heads(k, h), client.kernels._expand_kv_heads(v, h), is_causal=True
    )


@_GQA
class ChunkedBackwardTest(unittest.TestCase):
    def kernel(self, cs):
        return lambda q, k, v: client.kernels._attn_sdpa_chunkbwd(q, k, v, cs=cs)

    def test_forward_is_sdpa_bit_for_bit(self):
        q, k, v = _qkv()
        self.assertTrue(
            torch.equal(client.kernels._ATTN_KERNELS["sdpa_chunkbwd"](q, k, v), client.kernels._attn_sdpa(q, k, v))
        )

    def test_gradients_match_float64_over_several_ragged_chunks(self):
        # 300 = 128 + 128 + 44: dK/dV collect from every later chunk; the last one is short.
        q, k, v = _qkv(T=300)
        go = torch.randn(q.shape, generator=torch.Generator().manual_seed(9))
        want = _grads(_reference, *(t.double() for t in (q, k, v)), go.double())
        got = _grads(self.kernel(128), q, k, v, go)
        for g, w in zip(got, want):
            torch.testing.assert_close(g.double(), w, atol=1e-5, rtol=1e-4)

    def test_chunk_larger_than_the_sequence(self):
        q, k, v = _qkv(T=50)
        go = torch.randn(q.shape)
        for g, w in zip(_grads(self.kernel(512), q, k, v, go), _grads(client.kernels._attn_sdpa, q, k, v, go)):
            torch.testing.assert_close(g, w, atol=1e-5, rtol=1e-4)

    def test_without_grouped_heads(self):
        q, k, v = _qkv(H=4, KV=4, T=200)
        go = torch.randn(q.shape)
        for g, w in zip(_grads(self.kernel(64), q, k, v, go), _grads(client.kernels._attn_sdpa, q, k, v, go)):
            torch.testing.assert_close(g, w, atol=1e-5, rtol=1e-4)

    def test_only_saves_inputs_and_output(self):
        q, k, v = (t.requires_grad_(True) for t in _qkv(T=256))
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(t.numel()), t)[1], lambda t: t):
            client.kernels._attn_sdpa_chunkbwd(q, k, v, cs=64)
        self.assertEqual(sorted(saved), sorted(t.numel() for t in (q, k, v, q)))

    def test_forward_expands_grouped_heads_where_sdpa_has_no_fused_kernel(self):
        # NVIDIA FP32: enable_gqa only reaches the flash kernel, which has no FP32 path, so
        # SDPA falls back to the math kernel and stores the 4,096 x 4,096 scores of every head.
        q, k, v = _qkv()
        real, calls = F.scaled_dot_product_attention, []

        def spy(*a, **kw):
            calls.append(bool(kw.get("enable_gqa", False)))
            return real(*a, **kw)

        with (
            mock.patch.object(client.kernels, "_sdpa_fuses_gqa", return_value=False),
            mock.patch.object(client.kernels.F, "scaled_dot_product_attention", side_effect=spy),
        ):
            got = client.kernels._attn_sdpa_chunkbwd(q, k, v, cs=64)
            want = client.kernels._attn_sdpa(q, k, v)
        self.assertEqual(calls, [False, False])
        self.assertTrue(torch.equal(got, want))

    def test_backward_steps_256_query_rows_on_cuda(self):
        q, k, v = _qkv()
        on_cuda = mock.Mock(device=torch.device("cuda", 0))
        with mock.patch.object(client.kernels._SdpaChunkedBackward, "apply", side_effect=lambda *a: a[3]):
            self.assertEqual(client.kernels._attn_sdpa_chunkbwd(on_cuda, k, v), 256)
            self.assertEqual(client.kernels._attn_sdpa_chunkbwd(q, k, v), client.kernels._ATTN_BWD_CHUNK)
            self.assertEqual(client.kernels._attn_sdpa_chunkbwd(on_cuda, k, v, cs=128), 128)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_matches_sdpa_on_mps(self):
        q, k, v = (t.to(MPS) for t in _qkv(B=1, H=16, KV=4, T=1100, D=96))
        go = torch.randn(q.shape).to(MPS)
        for g, w in zip(_grads(self.kernel(512), q, k, v, go), _grads(client.kernels._attn_sdpa, q, k, v, go)):
            torch.testing.assert_close(g.cpu(), w.cpu(), atol=1e-4, rtol=1e-3)


class OrderTest(unittest.TestCase):
    def setUp(self):
        client.kernel_select._reset_attention_choice()
        self.addCleanup(client.kernel_select._reset_attention_choice)

    def test_mps_prefers_the_chunked_backward(self):
        with (
            mock.patch.object(client.kernels, "_SDPA_GQA", True),
            mock.patch.object(client.kernels, "_FLASH_METAL_OK", False),
            mock.patch.object(client.kernels, "_MLX_METAL_OK", False),
        ):
            self.assertEqual(client.kernel_select._attn_default_order(MPS), ["sdpa_chunkbwd", "sdpa", "sdpa_expanded"])

    def test_mps_without_grouped_sdpa_keeps_the_old_order(self):
        with (
            mock.patch.object(client.kernels, "_SDPA_GQA", False),
            mock.patch.object(client.kernels, "_FLASH_METAL_OK", False),
            mock.patch.object(client.kernels, "_MLX_METAL_OK", False),
        ):
            self.assertEqual(client.kernel_select._attn_default_order(MPS), ["sdpa", "sdpa_expanded"])

    def test_other_devices_are_unchanged(self):
        self.assertEqual(client.kernel_select._attn_default_order(torch.device("cpu")), ["sdpa", "sdpa_expanded"])

    def test_can_be_forced_or_skipped(self):
        self.assertIn("sdpa_chunkbwd", client.kernels._ATTN_FORCEABLE)
        with (
            mock.patch.dict(os.environ, {"CROWDGPT_ATTN": "sdpa"}),
            mock.patch.object(client.kernel_select, "_attn_probe", return_value=0.0),
        ):
            self.assertEqual(client.kernel_select._select_attention(MPS, 64), "sdpa")


CUDA0 = torch.device("cuda", 0)


class NvidiaFp32Test(unittest.TestCase):
    """FP32 on NVIDIA runs SDPA's memory-efficient kernel, whose backward is slow on some cards.

    One 4,096-token row, 16/4 heads of 96, on the card this was measured on: SDPA 9.8 ms forward
    and 158 ms backward, sdpa_chunkbwd 9.5 and 48 ms. Auto times both on the card and keeps the faster one.
    """

    def setUp(self):
        client.kernel_select._reset_attention_choice()
        self.addCleanup(client.kernel_select._reset_attention_choice)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("CROWDGPT_ATTN", None)
        hip = mock.patch.object(torch.version, "hip", None)
        hip.start()
        self.addCleanup(hip.stop)

    def select(self, timings, autocast=(False, None)):
        with mock.patch.object(
            client.kernel_select, "_attn_probe", side_effect=lambda n, *a, **kw: timings[n]
        ) as probe:
            name = client.kernel_select._select_attention(CUDA0, 4096, autocast)
        return name, probe.call_args_list

    def test_fp32_keeps_the_chunked_backward_when_it_is_faster(self):
        name, calls = self.select({"sdpa": 0.17, "sdpa_chunkbwd": 0.06, "sdpa_expanded": 0.17})
        self.assertEqual(name, "sdpa_chunkbwd")
        self.assertEqual([c.args[0] for c in calls], ["sdpa", "sdpa_chunkbwd", "sdpa_expanded"])
        self.assertTrue(all(c.kwargs.get("timed") for c in calls))

    def test_fp32_keeps_sdpa_when_it_is_faster(self):
        name, _ = self.select({"sdpa": 0.05, "sdpa_chunkbwd": 0.06, "sdpa_expanded": 0.05})
        self.assertEqual(name, "sdpa")

    def test_fp32_falls_back_to_sdpa_when_nothing_passes(self):
        with mock.patch.object(client.kernel_select, "_attn_probe", side_effect=RuntimeError("broken")):
            self.assertEqual(client.kernel_select._select_attention(CUDA0, 4096), "sdpa")

    def test_bf16_is_unchanged(self):
        name, calls = self.select({"sdpa": 0.0}, autocast=(True, torch.bfloat16))
        self.assertEqual(name, "sdpa")
        self.assertEqual([c.args[0] for c in calls], ["sdpa"])
        self.assertFalse(calls[0].kwargs.get("timed"))

    def test_forced_policy_is_not_timed(self):
        os.environ["CROWDGPT_ATTN"] = "sdpa"
        name, calls = self.select({"sdpa": 0.0, "sdpa_chunkbwd": 0.0, "sdpa_expanded": 0.0})
        self.assertEqual(name, "sdpa")
        self.assertEqual([c.args[0] for c in calls], ["sdpa"])

    def test_rocm_is_unchanged(self):
        with (
            mock.patch.object(torch.version, "hip", "6.2"),
            mock.patch.object(client.kernels, "_rocm_sdpa_default", return_value="1"),
            mock.patch.object(client.kernels, "_rocm_device_gfx", return_value="gfx1100"),
        ):
            name, calls = self.select({"sdpa": 0.0, "chunked": 0.0})
        self.assertEqual(name, "sdpa")
        self.assertFalse(calls[0].kwargs.get("timed"))


if __name__ == "__main__":
    unittest.main()
