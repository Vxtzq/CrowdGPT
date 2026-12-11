"""Attention kernels are picked once per device, and resident blocks can be compiled.

The forward used to re-decide the kernel on every call. Now ``_select_attention``
checks the candidates once at model build and the forward calls the chosen one.
The default ("auto") must pick what the old inline dispatch ran, so the fleet's
numerics do not move; block compilation is always on and covers resident blocks only.

Run:  python3 -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import client  # noqa: E402

CPU = torch.device("cpu")
SMALL = dict(DIM=128, N_HEADS=4, N_KV_HEADS=2, HEAD_DIM=32, MLP_HIDDEN=256)


def _qkv(T=40, B=2, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, client.N_HEADS, T, client.HEAD_DIM, generator=g, dtype=dtype)
    k = torch.randn(B, client.N_KV_HEADS, T, client.HEAD_DIM, generator=g, dtype=dtype)
    v = torch.randn(B, client.N_KV_HEADS, T, client.HEAD_DIM, generator=g, dtype=dtype)
    return q, k, v


class _Clean(unittest.TestCase):
    def setUp(self):
        client._reset_attention_choice()
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for k in ("CROWDGPT_ATTN", "CROWDGPT_COMPILE_BACKEND", "CROWDGPT_ROCM_SDPA"):
            os.environ.pop(k, None)

    def tearDown(self):
        self._env.stop()
        client._reset_attention_choice()


class KernelParityTest(_Clean):
    def test_every_kernel_matches_the_legacy_dispatch(self):
        q, k, v = _qkv()
        want = client._attn_legacy(q, k, v)
        for name in ("sdpa", "sdpa_expanded", "chunked", "sdpa_host"):
            got = client._ATTN_KERNELS[name](q, k, v)
            self.assertTrue(torch.allclose(got, want, atol=1e-5), (name, (got - want).abs().max()))

    def test_gradients_match_across_kernels(self):
        grads = {}
        for name in ("legacy", "sdpa", "sdpa_expanded", "chunked"):
            q, k, v = (t.requires_grad_(True) for t in _qkv(T=33))
            client._ATTN_KERNELS[name](q, k, v).square().sum().backward()
            grads[name] = (q.grad, k.grad, v.grad)
        for name, gs in grads.items():
            for a, b in zip(gs, grads["legacy"]):
                self.assertTrue(torch.allclose(a, b, atol=1e-4), (name, (a - b).abs().max()))

    def test_chunked_method_kept_for_callers(self):
        q, k, v = _qkv(T=70)
        attn = client.GroupedQueryAttention.__new__(client.GroupedQueryAttention)
        got = attn._chunked_attn(q, client._expand_kv_heads(k, q.size(1)),
                                 client._expand_kv_heads(v, q.size(1)), 70)
        self.assertTrue(torch.allclose(got, client._attn_sdpa_expanded(q, k, v), atol=1e-5))


class DefaultOrderTest(_Clean):
    def test_generic_devices_prefer_sdpa(self):
        self.assertEqual(client._attn_default_order(CPU), ["sdpa", "sdpa_expanded"])

    def test_rocm_follows_the_sdpa_switch(self):
        with mock.patch.object(torch.version, "hip", "7.2", create=True), \
                mock.patch.object(client, "_ROCM_SDPA_DEFAULT", "1"):
            dev = torch.device("cuda", 0)
            os.environ["CROWDGPT_ROCM_SDPA"] = "0"
            self.assertEqual(client._attn_default_order(dev), ["chunked"])
            os.environ["CROWDGPT_ROCM_SDPA"] = "1"
            self.assertEqual(client._attn_default_order(dev), ["sdpa", "chunked"])

    def test_mx250_device_uses_its_kernel(self):
        dev = torch.device("cuda", 0)
        with mock.patch.object(client, "_MX250_ATTN_DEVICE", dev):
            self.assertEqual(client._attn_default_order(dev), ["mx250"])
            self.assertEqual(client._select_attention(dev, 64), "mx250")   # no probe on its device

    def test_selection_reaches_tensors_on_the_indexed_device(self):
        # The model selects on torch.device("mps"); its tensors live on mps:0. The forward
        # looked up ("mps", 0), missed, and ran the default order's first kernel instead.
        for bare, indexed in ((torch.device("mps"), torch.device("mps", 0)),
                              (torch.device("cuda"), torch.device("cuda", 0))):
            client._reset_attention_choice()
            with mock.patch.dict(os.environ, {"CROWDGPT_ATTN": "sdpa_expanded"}), \
                    mock.patch.object(client, "_attn_probe", return_value=0.0):
                self.assertEqual(client._select_attention(bare, 64), "sdpa_expanded")
            self.assertEqual(client._attention_kernel(indexed), "sdpa_expanded", bare)

    def test_unselected_device_falls_back_to_the_default_without_probing(self):
        with mock.patch.object(client, "_attn_probe", side_effect=AssertionError("probed")):
            self.assertEqual(client._attention_kernel(CPU), "sdpa")


class SelectTest(_Clean):
    def test_auto_picks_sdpa_on_cpu(self):
        self.assertEqual(client._select_attention(CPU, 96), "sdpa")
        self.assertEqual(client._ATTN_REPORT[("cpu", None)]["tried"], {"sdpa": "ok"})

    def test_selection_is_cached_per_device(self):
        client._select_attention(CPU, 96)
        with mock.patch.object(client, "_attn_probe", side_effect=AssertionError("probed twice")):
            self.assertEqual(client._select_attention(CPU, 96), "sdpa")

    def test_forced_kernel(self):
        os.environ["CROWDGPT_ATTN"] = "chunked"
        self.assertEqual(client._select_attention(CPU, 96), "chunked")
        self.assertEqual(client._attention_kernel(CPU), "chunked")

    def test_unknown_policy_falls_back_to_auto(self):
        os.environ["CROWDGPT_ATTN"] = "warp-speed"
        logs = []
        self.assertEqual(client._select_attention(CPU, 64, emit=lambda kind, msg: logs.append(msg)), "sdpa")
        self.assertTrue(any("not a known policy" in m for m in logs), logs)

    def test_legacy_policy_skips_the_probe(self):
        os.environ["CROWDGPT_ATTN"] = "legacy"
        with mock.patch.object(client, "_attn_probe", side_effect=AssertionError("probed")):
            self.assertEqual(client._select_attention(CPU, 64), "legacy")

    def test_fastest_times_every_candidate(self):
        os.environ["CROWDGPT_ATTN"] = "fastest"
        fake = {"sdpa": 0.03, "sdpa_expanded": 0.02, "chunked": 0.01, "sdpa_chunkbwd": 0.04, "flash_metal": 0.05}
        with mock.patch.object(client, "_attn_probe", side_effect=lambda n, *a, **kw: fake[n]):
            self.assertEqual(client._select_attention(CPU, 64), "chunked")
        self.assertEqual(set(client._ATTN_REPORT[("cpu", None)]["tried"]), set(fake))

    def test_failed_check_moves_down_the_order(self):
        def probe(name, *a, **kw):
            if name == "sdpa": raise RuntimeError("no kernel for this dtype")
            return 0.0
        with mock.patch.object(client, "_attn_probe", side_effect=probe):
            self.assertEqual(client._select_attention(CPU, 64), "sdpa_expanded")

    def test_nothing_passing_keeps_the_old_first_choice(self):
        with mock.patch.object(client, "_attn_probe", side_effect=RuntimeError("broken")):
            self.assertEqual(client._select_attention(CPU, 64), "sdpa")

    def test_probe_leaves_the_global_rng_alone(self):
        torch.manual_seed(7); want = torch.rand(3)
        torch.manual_seed(7); client._select_attention(CPU, 64); got = torch.rand(3)
        self.assertTrue(torch.equal(want, got))

    def test_probe_rejects_a_wrong_kernel(self):
        with mock.patch.dict(client._ATTN_KERNELS, {"sdpa": lambda q, k, v: client._attn_sdpa(q, k, v) * 1.1}):
            with self.assertRaises(ValueError):
                client._attn_probe("sdpa", CPU, 32, torch.float32)


class ForwardTest(_Clean):
    def _attn(self):
        torch.manual_seed(0)
        with mock.patch.multiple(client, **SMALL):
            attn = client.GroupedQueryAttention()
        return attn

    def test_runtime_failure_demotes_once(self):
        with mock.patch.multiple(client, **SMALL):
            attn = self._attn()
            cos, sin = client.precompute_freqs(client.HEAD_DIM, 16, CPU)
            x = torch.randn(2, 16, client.DIM)
            want = attn(x, cos, sin)
            calls = []
            def broken(q, k, v):
                calls.append(1); raise RuntimeError("kernel missing at this shape")
            with mock.patch.dict(client._ATTN_KERNELS, {"sdpa": broken}):
                client._ATTN_CHOICE[("cpu", None)] = "sdpa"
                got = attn(x, cos, sin)
                attn(x, cos, sin)
            self.assertEqual(len(calls), 1)
            self.assertEqual(client._ATTN_CHOICE[("cpu", None)], "sdpa_expanded")
            self.assertTrue(torch.allclose(got, want, atol=1e-5))

    def test_oom_is_not_swallowed(self):
        with mock.patch.multiple(client, **SMALL):
            attn = self._attn()
            cos, sin = client.precompute_freqs(client.HEAD_DIM, 8, CPU)
            def oom(q, k, v): raise RuntimeError("CUDA out of memory. Tried to allocate")
            with mock.patch.dict(client._ATTN_KERNELS, {"sdpa": oom}):
                client._ATTN_CHOICE[("cpu", None)] = "sdpa"
                with self.assertRaises(RuntimeError):
                    attn(torch.randn(1, 8, client.DIM), cos, sin)


class _StubModel:
    """Just enough of SotaGPT for the compile helpers."""
    _refresh_compiled_blocks = client.SotaGPT._refresh_compiled_blocks

    def __init__(self, n=3, device=CPU, resident=None):
        with mock.patch.multiple(client, **SMALL):
            torch.manual_seed(0)
            self.blocks = torch.nn.ModuleList(client.Block() for _ in range(n))
            self.freqs_cos_cpu, self.freqs_sin_cpu = client.precompute_freqs(client.HEAD_DIM, 32, CPU)
        self.freqs_cos_main, self.freqs_sin_main = self.freqs_cos_cpu, self.freqs_sin_cpu
        self.main_device = device
        self.gpu_layer_set = set(range(n) if resident is None else resident)


@unittest.skipUnless(hasattr(torch.nn.Module, "compile"), "needs nn.Module.compile")
class CompileTest(_Clean):
    def test_compile_is_always_on(self):
        # No flag: every device compiles, and a failure at the warm-up falls back to eager.
        for dev in (None, torch.device("cpu"), torch.device("mps")):
            self.assertTrue(client._compile_requested(dev))

    def test_default_path_compiles(self):
        os.environ["CROWDGPT_COMPILE_BACKEND"] = "aot_eager"
        m = _StubModel()
        with mock.patch.multiple(client, **SMALL):
            self.assertTrue(client._apply_block_compile(m, 1, 16))
        self.assertEqual(m._compiled_blocks, {0, 1, 2})

    def test_compiled_blocks_match_eager_and_keep_parameter_names(self):
        os.environ["CROWDGPT_COMPILE_BACKEND"] = "aot_eager"
        with mock.patch.multiple(client, **SMALL):
            m = _StubModel()
            names = [n for n, _ in m.blocks.named_parameters()]
            x = torch.randn(2, 16, client.DIM)
            eager = [b(x, m.freqs_cos_cpu, m.freqs_sin_cpu) for b in m.blocks]
            self.assertTrue(client._apply_block_compile(m, 2, 16))
            self.assertEqual(m._compiled_blocks, {0, 1, 2})
            self.assertEqual([n for n, _ in m.blocks.named_parameters()], names)
            self.assertTrue(all(p.grad is None for p in m.blocks.parameters()))   # warm-up left no grads
            for b, want in zip(m.blocks, eager):
                got = torch.utils.checkpoint.checkpoint(b, x, m.freqs_cos_cpu, m.freqs_sin_cpu, True,
                                                        use_reentrant=False)
                self.assertTrue(torch.allclose(got, want, atol=1e-5))

    def test_failed_compile_reverts_to_eager(self):
        m = _StubModel()
        logs = []
        with mock.patch.object(client, "_warm_compiled_block", side_effect=RuntimeError("no C++ compiler")):
            ok = client._apply_block_compile(m, 1, 16, emit=lambda kind, msg: logs.append(msg))
        self.assertFalse(ok)
        self.assertTrue(all(b._compiled_call_impl is None for b in m.blocks))
        self.assertTrue(m._compile_status.startswith("failed"))
        self.assertTrue(any("running eager" in s for s in logs), logs)

    def test_only_resident_blocks_compile_and_streamed_ones_revert(self):
        os.environ["CROWDGPT_COMPILE_BACKEND"] = "aot_eager"
        m = _StubModel(n=4, device=torch.device("meta"), resident={0, 1, 2})
        with mock.patch.object(client, "_warm_compiled_block"):
            self.assertTrue(client._apply_block_compile(m, 1, 16))
        self.assertEqual(m._compiled_blocks, {0, 1, 2})
        self.assertIsNone(m.blocks[3]._compiled_call_impl)
        m.gpu_layer_set = {0}                      # what set_gpu_layers(1) leaves behind
        m._refresh_compiled_blocks()
        self.assertEqual(m._compiled_blocks, {0})
        self.assertIsNotNone(m.blocks[0]._compiled_call_impl)
        self.assertIsNone(m.blocks[1]._compiled_call_impl)
        m._refresh_compiled_blocks(keep=())         # what to_cpu_only does
        self.assertTrue(all(b._compiled_call_impl is None for b in m.blocks))

    def test_directml_is_skipped(self):
        m = _StubModel()
        with mock.patch.object(client, "_is_directml_device", return_value=True):
            self.assertFalse(client._apply_block_compile(m, 1, 16))
        self.assertIn("DirectML", m._compile_status)


if __name__ == "__main__":
    unittest.main()
