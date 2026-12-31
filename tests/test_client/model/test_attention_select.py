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
from types import SimpleNamespace
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402

CPU = torch.device("cpu")
SMALL = dict(DIM=128, N_HEADS=4, N_KV_HEADS=2, HEAD_DIM=32, MLP_HIDDEN=256)


def _qkv(T=40, B=2, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, client.config.N_HEADS, T, client.config.HEAD_DIM, generator=g, dtype=dtype)
    k = torch.randn(B, client.config.N_KV_HEADS, T, client.config.HEAD_DIM, generator=g, dtype=dtype)
    v = torch.randn(B, client.config.N_KV_HEADS, T, client.config.HEAD_DIM, generator=g, dtype=dtype)
    return q, k, v


class _Clean(unittest.TestCase):
    def setUp(self):
        client.kernel_select._reset_attention_choice()
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for k in ("CROWDGPT_ATTN", "CROWDGPT_COMPILE_BACKEND", "CROWDGPT_ROCM_SDPA",
                  "CROWDGPT_ATTN_CHUNK", "CROWDGPT_V17_ROCM_COMPILE"):
            os.environ.pop(k, None)

    def tearDown(self):
        self._env.stop()
        client.kernel_select._reset_attention_choice()


class KernelParityTest(_Clean):
    def test_every_kernel_matches_the_legacy_dispatch(self):
        q, k, v = _qkv()
        want = client.kernels._attn_legacy(q, k, v)
        for name in ("sdpa", "sdpa_expanded", "chunked", "sdpa_host"):
            got = client.kernels._ATTN_KERNELS[name](q, k, v)
            self.assertTrue(torch.allclose(got, want, atol=1e-5), (name, (got - want).abs().max()))

    def test_gradients_match_across_kernels(self):
        grads = {}
        for name in ("legacy", "sdpa", "sdpa_expanded", "chunked"):
            q, k, v = (t.requires_grad_(True) for t in _qkv(T=33))
            client.kernels._ATTN_KERNELS[name](q, k, v).square().sum().backward()
            grads[name] = (q.grad, k.grad, v.grad)
        for name, gs in grads.items():
            for a, b in zip(gs, grads["legacy"]):
                self.assertTrue(torch.allclose(a, b, atol=1e-4), (name, (a - b).abs().max()))

    def test_chunked_method_kept_for_callers(self):
        q, k, v = _qkv(T=70)
        attn = client.attention.GroupedQueryAttention.__new__(client.attention.GroupedQueryAttention)
        got = attn._chunked_attn(q, client.kernels._expand_kv_heads(k, q.size(1)),
                                 client.kernels._expand_kv_heads(v, q.size(1)), 70)
        self.assertTrue(torch.allclose(got, client.kernels._attn_sdpa_expanded(q, k, v), atol=1e-5))


class DefaultOrderTest(_Clean):
    def test_generic_devices_prefer_sdpa(self):
        self.assertEqual(client.kernel_select._attn_default_order(CPU), ["sdpa", "sdpa_expanded"])

    def test_rocm_follows_the_sdpa_switch(self):
        with mock.patch.object(torch.version, "hip", "7.2", create=True), \
                mock.patch.object(client.kernels, "_ROCM_SDPA_DEFAULT", "1"), \
                mock.patch.object(client.kernels, "_rocm_gfx", return_value="gfx1102"):
            dev = torch.device("cuda", 0)
            os.environ["CROWDGPT_ROCM_SDPA"] = "0"
            self.assertEqual(client.kernel_select._attn_default_order(dev), ["chunked"])
            os.environ["CROWDGPT_ROCM_SDPA"] = "1"
            self.assertEqual(client.kernel_select._attn_default_order(dev), ["sdpa", "chunked"])

    def test_rdna2_prefers_chunked_with_sdpa_fallback(self):
        # gfx1030 - the measured part - gets chunked first but keeps SDPA as a
        # fallback; an explicit CROWDGPT_ROCM_SDPA=1 still forces SDPA.
        with mock.patch.object(torch.version, "hip", "7.2", create=True), \
                mock.patch.object(client.kernels, "_ROCM_SDPA_DEFAULT", None), \
                mock.patch.object(client.kernels, "_rocm_gfx", return_value="gfx1030"):
            dev = torch.device("cuda", 0)
            os.environ.pop("CROWDGPT_ROCM_SDPA", None)
            self.assertEqual(client.kernel_select._attn_default_order(dev), ["chunked", "sdpa"])
            os.environ["CROWDGPT_ROCM_SDPA"] = "1"
            self.assertEqual(client.kernel_select._attn_default_order(dev), ["sdpa", "chunked"])

    def test_other_rdna2_dies_keep_sdpa_until_measured(self):
        # Only gfx1030 defaults to chunked; gfx1031 and the smaller-cache dies opt in
        # through CROWDGPT_ROCM_SDPA=0, which lands on the same chunked-first order.
        with mock.patch.object(torch.version, "hip", "7.2", create=True), \
                mock.patch.object(client.kernels, "_ROCM_SDPA_DEFAULT", None), \
                mock.patch.object(client.kernels, "_rocm_gfx", return_value="gfx1031"):
            dev = torch.device("cuda", 0)
            os.environ.pop("CROWDGPT_ROCM_SDPA", None)
            self.assertEqual(client.kernel_select._attn_default_order(dev), ["sdpa", "chunked"])
            os.environ["CROWDGPT_ROCM_SDPA"] = "0"
            self.assertEqual(client.kernel_select._attn_default_order(dev), ["chunked", "sdpa"])

    def test_long_fp32_on_gfx1201_respects_cohort_changes_and_overrides(self):
        dev = torch.device("cuda", 1)
        select = client.kernel_select._select_attention
        with mock.patch.object(torch.version, "hip", "7.2", create=True), \
                mock.patch.object(client.kernels, "_ROCM_SDPA_DEFAULT", "1"), \
                mock.patch.object(torch.cuda, "get_device_properties") as props, \
                mock.patch.object(client.kernel_select, "_attn_probe", return_value=0):
            props.return_value.gcnArchName = "gfx1201:sramecc-:xnack-"
            self.assertEqual(select(dev, 2048), "sdpa")
            self.assertEqual(select(dev, 4096), "chunked")
            props.assert_called_with(dev)
            self.assertEqual(select(dev, 4096, (True, torch.bfloat16)), "sdpa")
            self.assertEqual(select(dev, 4096), "chunked")
            self.assertEqual(client.kernel_select._attn_demote(dev, "chunked", RuntimeError()), "sdpa")
            self.assertEqual(select(dev, 4096), "sdpa")
            with mock.patch.dict(os.environ, {"CROWDGPT_ROCM_SDPA": "1"}):
                self.assertEqual(select(dev, 4096), "sdpa")
            self.assertEqual(select(dev, 4096), "chunked")
            props.return_value.gcnArchName = "gfx1100"
            self.assertEqual(select(dev, 4096), "sdpa")
            props.side_effect = RuntimeError("no arch")
            self.assertEqual(select(dev, 4096), "sdpa")

    def test_chunk_cs_tracks_rdna2_infinity_cache(self):
        want = {"gfx1030": 256, "gfx1031": 256, "gfx1032": 128, "gfx1033": 128,
                "gfx1034": 128, "gfx1102": 64, "gfx1201": 256, "gfx906": 64, "": 64}
        for gfx, expect in want.items():
            with mock.patch.object(client.kernels, "_rocm_gfx", return_value=gfx), \
                    mock.patch.object(client.kernels, "_ROCM_CHUNK_CS", None):
                self.assertEqual(client.kernels._rocm_chunk_cs(), expect, gfx)

    def test_chunk_cs_env_override_beats_the_arch(self):
        with mock.patch.object(client.kernels, "_rocm_gfx", return_value="gfx1030"), \
                mock.patch.object(client.kernels, "_ROCM_CHUNK_CS", None), \
                mock.patch.dict(os.environ, {"CROWDGPT_ATTN_CHUNK": "512"}):
            self.assertEqual(client.kernels._rocm_chunk_cs(), 512)

    def test_mx250_device_uses_its_kernel(self):
        dev = torch.device("cuda", 0)
        with mock.patch.object(client.device_state, "low_vram_device", dev):
            self.assertEqual(client.kernel_select._attn_default_order(dev), ["mx250"])
            self.assertEqual(client.kernel_select._select_attention(dev, 64), "mx250")   # no probe on its device

    def test_selection_reaches_tensors_on_the_indexed_device(self):
        # The model selects on torch.device("mps"); its tensors live on mps:0. The forward
        # looked up ("mps", 0), missed, and ran the default order's first kernel instead.
        for bare, indexed in ((torch.device("mps"), torch.device("mps", 0)),
                              (torch.device("cuda"), torch.device("cuda", 0))):
            client.kernel_select._reset_attention_choice()
            with mock.patch.dict(os.environ, {"CROWDGPT_ATTN": "sdpa_expanded"}), \
                    mock.patch.object(client.kernel_select, "_attn_probe", return_value=0.0):
                self.assertEqual(client.kernel_select._select_attention(bare, 64), "sdpa_expanded")
            self.assertEqual(client.kernel_select._attention_kernel(indexed), "sdpa_expanded", bare)

    def test_unselected_device_falls_back_to_the_default_without_probing(self):
        with mock.patch.object(client.kernel_select, "_attn_probe", side_effect=AssertionError("probed")):
            self.assertEqual(client.kernel_select._attention_kernel(CPU), "sdpa")


class SelectTest(_Clean):
    def test_auto_picks_sdpa_on_cpu(self):
        self.assertEqual(client.kernel_select._select_attention(CPU, 96), "sdpa")
        self.assertEqual(client.kernel_select._ATTN_REPORT[("cpu", None)]["tried"], {"sdpa": "ok"})

    def test_selection_is_cached_per_device(self):
        client.kernel_select._select_attention(CPU, 96)
        with mock.patch.object(client.kernel_select, "_attn_probe", side_effect=AssertionError("probed twice")):
            self.assertEqual(client.kernel_select._select_attention(CPU, 96), "sdpa")

    def test_forced_kernel(self):
        os.environ["CROWDGPT_ATTN"] = "chunked"
        self.assertEqual(client.kernel_select._select_attention(CPU, 96), "chunked")
        self.assertEqual(client.kernel_select._attention_kernel(CPU), "chunked")

    def test_unknown_policy_falls_back_to_auto(self):
        os.environ["CROWDGPT_ATTN"] = "warp-speed"
        logs = []
        self.assertEqual(client.kernel_select._select_attention(CPU, 64, emit=lambda kind, msg: logs.append(msg)), "sdpa")
        self.assertTrue(any("not a known policy" in m for m in logs), logs)

    def test_legacy_policy_skips_the_probe(self):
        os.environ["CROWDGPT_ATTN"] = "legacy"
        with mock.patch.object(client.kernel_select, "_attn_probe", side_effect=AssertionError("probed")):
            self.assertEqual(client.kernel_select._select_attention(CPU, 64), "legacy")

    def test_fastest_times_every_candidate(self):
        os.environ["CROWDGPT_ATTN"] = "fastest"
        fake = {"sdpa": 0.03, "sdpa_expanded": 0.02, "chunked": 0.01, "sdpa_chunkbwd": 0.04, "flash_metal": 0.05,
                "mlx_metal": 0.06}
        with mock.patch.object(client.kernel_select, "_attn_probe", side_effect=lambda n, *a, **kw: fake[n]):
            self.assertEqual(client.kernel_select._select_attention(CPU, 64), "chunked")
        self.assertEqual(set(client.kernel_select._ATTN_REPORT[("cpu", None)]["tried"]), set(fake))

    def test_failed_check_moves_down_the_order(self):
        def probe(name, *a, **kw):
            if name == "sdpa": raise RuntimeError("no kernel for this dtype")
            return 0.0
        with mock.patch.object(client.kernel_select, "_attn_probe", side_effect=probe):
            self.assertEqual(client.kernel_select._select_attention(CPU, 64), "sdpa_expanded")

    def test_nothing_passing_keeps_the_old_first_choice(self):
        with mock.patch.object(client.kernel_select, "_attn_probe", side_effect=RuntimeError("broken")):
            self.assertEqual(client.kernel_select._select_attention(CPU, 64), "sdpa")

    def test_probe_leaves_the_global_rng_alone(self):
        torch.manual_seed(7); want = torch.rand(3)
        torch.manual_seed(7); client.kernel_select._select_attention(CPU, 64); got = torch.rand(3)
        self.assertTrue(torch.equal(want, got))

    def test_probe_rejects_a_wrong_kernel(self):
        with mock.patch.dict(client.kernels._ATTN_KERNELS, {"sdpa": lambda q, k, v: client.kernels._attn_sdpa(q, k, v) * 1.1}):
            with self.assertRaises(ValueError):
                client.kernel_select._attn_probe("sdpa", CPU, 32, torch.float32)

    def test_probe_rejects_a_wrong_gradient_past_one_backward_block(self):
        class BadGradPastBlock(torch.autograd.Function):
            """Right forward everywhere; gradients 10% off once the sequence is past 512 tokens."""
            @staticmethod
            def forward(ctx, x, long):
                ctx.long = long
                return x.view_as(x)

            @staticmethod
            def backward(ctx, g):
                return (g * 1.1 if ctx.long else g), None

        def kernel(q, k, v):
            long = q.size(2) > 512
            return client.kernels._attn_sdpa(*(BadGradPastBlock.apply(t, long) for t in (q, k, v)))

        with mock.patch.dict(client.kernels._ATTN_KERNELS, {"sdpa": kernel}):
            client.kernel_select._attn_probe("sdpa", CPU, 512, torch.float32)      # a 512-token check can't see it
            with self.assertRaisesRegex(ValueError, "gradient"):
                client.kernel_select._attn_probe("sdpa", CPU, 1024, torch.float32)

    def test_probe_accepts_correct_gradients_at_length(self):
        client.kernel_select._attn_probe("sdpa", CPU, 1024, torch.float32)

    def test_probe_gradient_length_aligns_to_mlx_backward_block(self):
        # _attn_mlx_metal only runs its own backward above _MX_BLOCK when T % _MX_BLOCK == 0;
        # an unaligned length like 640 silently delegated to _attn_flash_metal and skipped the check.
        block = client.kernels._MX_BLOCK
        seen_grad_lengths = []

        class BadAlignedBackward(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.view_as(x)

            @staticmethod
            def backward(ctx, g):
                return g * 1.1

        def mlx_gated_kernel(q, k, v):
            t = q.size(2)
            if t > block and t % block == 0:
                seen_grad_lengths.append(t)
                return client.kernels._attn_sdpa(*(BadAlignedBackward.apply(x) for x in (q, k, v)))
            return client.kernels._attn_sdpa(q, k, v)

        with mock.patch.dict(client.kernels._ATTN_KERNELS, {"sdpa": mlx_gated_kernel}):
            with self.assertRaisesRegex(ValueError, "gradient"):
                client.kernel_select._attn_probe("sdpa", CPU, 2048, torch.float32)
        self.assertEqual(seen_grad_lengths, [2 * block])


class ForwardTest(_Clean):
    def _attn(self):
        torch.manual_seed(0)
        with mock.patch.multiple(client.config, **SMALL):
            attn = client.attention.GroupedQueryAttention()
        return attn

    def test_runtime_failure_demotes_once(self):
        with mock.patch.multiple(client.config, **SMALL):
            attn = self._attn()
            cos, sin = client.rotary.precompute_freqs(client.config.HEAD_DIM, 16, CPU)
            x = torch.randn(2, 16, client.config.DIM)
            want = attn(x, cos, sin)
            calls = []
            def broken(q, k, v):
                calls.append(1); raise RuntimeError("kernel missing at this shape")
            with mock.patch.dict(client.kernels._ATTN_KERNELS, {"sdpa": broken}):
                client.kernel_select._ATTN_CHOICE[("cpu", None)] = "sdpa"
                got = attn(x, cos, sin)
                attn(x, cos, sin)
            self.assertEqual(len(calls), 1)
            self.assertEqual(client.kernel_select._ATTN_CHOICE[("cpu", None)], "sdpa_expanded")
            self.assertTrue(torch.allclose(got, want, atol=1e-5))

    def test_oom_is_not_swallowed(self):
        with mock.patch.multiple(client.config, **SMALL):
            attn = self._attn()
            cos, sin = client.rotary.precompute_freqs(client.config.HEAD_DIM, 8, CPU)
            def oom(q, k, v): raise RuntimeError("CUDA out of memory. Tried to allocate")
            with mock.patch.dict(client.kernels._ATTN_KERNELS, {"sdpa": oom}):
                client.kernel_select._ATTN_CHOICE[("cpu", None)] = "sdpa"
                with self.assertRaises(RuntimeError):
                    attn(torch.randn(1, 8, client.config.DIM), cos, sin)


class _StubModel:
    """Just enough of SotaGPT for the compile helpers."""
    _refresh_compiled_blocks = client.transformer.SotaGPT._refresh_compiled_blocks

    def __init__(self, n=3, device=CPU, resident=None):
        with mock.patch.multiple(client.config, **SMALL):
            torch.manual_seed(0)
            self.blocks = torch.nn.ModuleList(client.transformer_block.Block() for _ in range(n))
            self.freqs_cos_cpu, self.freqs_sin_cpu = client.rotary.precompute_freqs(client.config.HEAD_DIM, 32, CPU)
        self.freqs_cos_main, self.freqs_sin_main = self.freqs_cos_cpu, self.freqs_sin_cpu
        self.main_device = device
        self.gpu_layer_set = set(range(n) if resident is None else resident)


@unittest.skipUnless(hasattr(torch.nn.Module, "compile"), "needs nn.Module.compile")
class CompileTest(_Clean):
    def test_v17_announces_each_kernel_before_warmup(self):
        os.environ["CROWDGPT_COMPILE_BACKEND"] = "aot_eager"
        m = _StubModel()
        m._is_crowd_v17 = True
        m.blocks[1].use_deltanet = True
        events = []
        with mock.patch.object(client.compiling, "_warm_compiled_block",
                               side_effect=lambda model, bi, *args: events.append(bi)):
            self.assertTrue(client.compiling._apply_block_compile(
                m, 2, 16, emit=lambda kind, message: events.append(message)))
        self.assertIn("attention kernels (1/2)", events[0])
        self.assertEqual(events[1], 0)
        self.assertIn("DeltaNet kernels (2/2)", events[2])
        self.assertEqual(events[3], 1)

    def test_compile_is_always_on(self):
        # No flag: every device compiles, and a failure at the warm-up falls back to eager.
        for dev in (None, torch.device("cpu"), torch.device("mps")):
            self.assertTrue(client.compiling._compile_requested(dev))

    def test_default_path_compiles(self):
        os.environ["CROWDGPT_COMPILE_BACKEND"] = "aot_eager"
        m = _StubModel()
        with mock.patch.multiple(client.config, **SMALL):
            self.assertTrue(client.compiling._apply_block_compile(m, 1, 16))
        self.assertEqual(m._compiled_blocks, {0, 1, 2})

    def test_compiled_blocks_match_eager_and_keep_parameter_names(self):
        os.environ["CROWDGPT_COMPILE_BACKEND"] = "aot_eager"
        with mock.patch.multiple(client.config, **SMALL):
            m = _StubModel()
            names = [n for n, _ in m.blocks.named_parameters()]
            x = torch.randn(2, 16, client.config.DIM)
            eager = [b(x, m.freqs_cos_cpu, m.freqs_sin_cpu) for b in m.blocks]
            self.assertTrue(client.compiling._apply_block_compile(m, 2, 16))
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
        with mock.patch.object(client.compiling, "_warm_compiled_block", side_effect=RuntimeError("no C++ compiler")):
            ok = client.compiling._apply_block_compile(m, 1, 16, emit=lambda kind, msg: logs.append(msg))
        self.assertFalse(ok)
        self.assertTrue(all(b._compiled_call_impl is None for b in m.blocks))
        self.assertTrue(m._compile_status.startswith("failed"))
        self.assertTrue(any("running eager" in s for s in logs), logs)

    def test_only_resident_blocks_compile_and_streamed_ones_revert(self):
        os.environ["CROWDGPT_COMPILE_BACKEND"] = "aot_eager"
        m = _StubModel(n=4, device=torch.device("meta"), resident={0, 1, 2})
        with mock.patch.object(client.compiling, "_warm_compiled_block"):
            self.assertTrue(client.compiling._apply_block_compile(m, 1, 16))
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
        with mock.patch.object(client.accel, "_is_directml_device", return_value=True):
            self.assertFalse(client.compiling._apply_block_compile(m, 1, 16))
        self.assertIn("DirectML", m._compile_status)


CUDA0 = torch.device("cuda", 0)


def _gpu(cap, hip=None):
    """Pretend the CUDA device has compute capability ``cap`` (no GPU needed: nothing runs on it)."""
    return (mock.patch.object(torch.cuda, "get_device_capability", return_value=cap),
            mock.patch.object(torch.version, "hip", hip))


@unittest.skipUnless(hasattr(torch.nn.Module, "compile"), "needs nn.Module.compile")
class InductorSupportTest(_Clean):
    """Inductor cannot compile for every CUDA card, and on some it skips without an error.

    Below compute capability 7.0 Triton refuses the card. Below 8.0 inductor skips bf16 graphs
    with a warning, so a warm-up under bf16 autocast used to pass, the client logged the blocks
    as compiled and sent X-Client-Compiled: 1, and they ran eager.
    """

    def setUp(self):
        super().setUp()
        self._ok = client.compiling._COMPILE_RUNTIME_OK

    def tearDown(self):
        client.compiling._COMPILE_RUNTIME_OK = self._ok
        super().tearDown()

    def _apply(self, cap, autocast, hip=None, has_triton=True):
        m = _StubModel(device=CUDA0)
        logs = []
        cap_patch, hip_patch = _gpu(cap, hip)
        triton_mod = mock.MagicMock() if has_triton else None
        with cap_patch, hip_patch, mock.patch.dict(sys.modules, {"triton": triton_mod}), \
             mock.patch.object(client.compiling, "_warm_compiled_block") as warm:
            ok = client.compiling._apply_block_compile(m, 1, 16, autocast, emit=lambda kind, msg: logs.append(msg))
        return ok, m, warm, logs

    def test_gpu_without_triton_stays_eager_and_says_so(self):
        for autocast in ((False, None), (True, torch.bfloat16)):
            ok, m, warm, logs = self._apply((6, 1), autocast)
            self.assertFalse(ok)
            warm.assert_not_called()
            self.assertTrue(all(b._compiled_call_impl is None for b in m.blocks))
            self.assertTrue(m._compile_status.startswith("unsupported"))
            self.assertTrue(any("7.0" in s and "6.1" in s for s in logs), logs)
            self.assertFalse(client.compiling._predict_compiled(device=CUDA0))

    def test_header_is_eager_before_the_first_build(self):
        client.compiling._COMPILE_RUNTIME_OK = None
        for cap, expected in (((6, 1), False), ((7, 5), True), ((8, 6), True)):
            cap_patch, hip_patch = _gpu(cap)
            with cap_patch, hip_patch, mock.patch.dict(sys.modules, {"triton": mock.MagicMock()}):
                self.assertEqual(client.compiling._predict_compiled(device=CUDA0), expected, cap)

    def test_predict_compiled_is_false_without_triton_on_cuda_inductor(self):
        client.compiling._COMPILE_RUNTIME_OK = None
        cap_patch, hip_patch = _gpu((8, 6))
        with cap_patch, hip_patch, mock.patch.dict(sys.modules, {"triton": None}):
            self.assertFalse(client.compiling._predict_compiled(device=CUDA0))
            with mock.patch.dict(os.environ, {"CROWDGPT_COMPILE_BACKEND": "aot_eager"}):
                self.assertTrue(client.compiling._predict_compiled(device=CUDA0))
            self.assertTrue(client.compiling._predict_compiled(device=CPU))

    def test_bf16_below_cc8_stays_eager_but_fp32_compiles(self):
        ok, m, warm, logs = self._apply((7, 5), (True, torch.bfloat16))
        self.assertFalse(ok)
        warm.assert_not_called()
        self.assertTrue(any("bf16" in s and "7.5" in s for s in logs), logs)
        ok, m, warm, _ = self._apply((7, 5), (False, None))
        self.assertTrue(ok)
        warm.assert_called_once()
        self.assertEqual(m._compiled_blocks, {0, 1, 2})

    def test_bf16_compiles_from_cc8_and_rocm_is_not_checked(self):
        for cap, hip in (((8, 6), None), ((6, 0), "6.2")):
            ok, m, warm, _ = self._apply(cap, (True, torch.bfloat16), hip=hip)
            self.assertTrue(ok, (cap, hip))
            warm.assert_called_once()

    def test_other_backends_are_not_checked(self):
        os.environ["CROWDGPT_COMPILE_BACKEND"] = "aot_eager"
        ok, _, warm, _ = self._apply((6, 1), (False, None))
        self.assertTrue(ok)
        warm.assert_called_once()

    def test_missing_triton_skips_inductor_on_cuda(self):
        ok, m, warm, logs = self._apply((8, 6), (True, torch.bfloat16), has_triton=False)
        self.assertFalse(ok)
        warm.assert_not_called()
        self.assertEqual(m._compile_status, "off (no triton)")
        self.assertTrue(any("Triton" in s for s in logs), logs)

    def test_build_model_warms_up_with_the_round_autocast(self):
        with mock.patch.object(client.transformer, "SotaGPT", return_value=mock.MagicMock()), \
             mock.patch.object(client.kernel_select, "_select_attention") as select, \
             mock.patch.object(client.paradigm_hook, "_attach_paradigm"), mock.patch.object(client.mtp_hook, "_attach_mtp"), \
             mock.patch.object(client.accel, "_pick_autocast", return_value=(True, torch.bfloat16)), \
             mock.patch.object(client.compiling, "_apply_block_compile") as compile_:
            client.model_build._build_model("CUDA", CPU, None, None, lambda *a: None, bs=2, sl=16, autocast=(False, None))
            self.assertEqual(select.call_args.args[2], (False, None))
            self.assertEqual(compile_.call_args.args[3], (False, None))
            client.model_build._build_model("CUDA", CPU, None, None, lambda *a: None, bs=2, sl=16)
            self.assertEqual(select.call_args.args[2], (True, torch.bfloat16))
            self.assertEqual(compile_.call_args.args[3], (True, torch.bfloat16))

    def test_v17_rocm_replica_probes_its_own_device_with_cohort_precision(self):
        primary = mock.Mock(main_device=torch.device("cuda", 0), _is_crowd_v17=True)
        emit = mock.Mock()
        with mock.patch.object(client.hardware, "_check_arch_and_warn", return_value=True), \
                mock.patch.object(client.offload_plan, "_host_ram_guard_enabled", return_value=False), \
                mock.patch.object(client.vram_budget, "install_hard_vram_cap"), \
                mock.patch.object(client.vram_budget, "_card_budget"), \
                mock.patch.object(client.accel, "_clear_accel_cache"), \
                mock.patch.object(client.kernel_select, "_select_attention") as select, \
                mock.patch.object(client.crowd_v17, "CrowdV17", side_effect=RuntimeError("stop after probe")):
            for width, cast in ((4, (False, None)), (2, (True, torch.bfloat16))):
                client.multigpu._MultiGpuMicrobatchRunner(
                    primary, None, [0, 1], "ROCM", 2, 4096, True, width, False, emit)
                select.assert_called_once_with(torch.device("cuda", 1), 4096, cast, emit, shape=(16, 4, 96))
                select.reset_mock()

    def test_the_round_builds_with_the_autocast_it_trains_with(self):
        # The build moved to model_build.build_with_oom_retry: the round hands it (ua, ad), and it hands
        # that on to _build_model unchanged.
        import ast
        from support.client_files import module_source

        def calls_in(module, function, callee):
            fn = next(n for n in ast.walk(ast.parse(module_source(module)))
                      if isinstance(n, ast.FunctionDef) and n.name == function)
            return [n for n in ast.walk(fn) if isinstance(n, ast.Call)
                    and getattr(n.func, "attr", getattr(n.func, "id", None)) == callee]

        for module, function, callee, want in (("rounds", "run_single_round_wrapper", "build_with_oom_retry", "(ua, ad)"),
                                               ("model_build", "build_with_oom_retry", "_build_model", "autocast")):
            calls = calls_in(module, function, callee)
            self.assertTrue(calls, (module, callee))
            for call in calls:
                self.assertEqual({k.arg: ast.unparse(k.value) for k in call.keywords}.get("autocast"), want)

    def test_rocm_sdpa_makes_non_contiguous_qkv_contiguous_for_cuda_gqa(self):
        if not client.kernels._SDPA_GQA:
            self.skipTest("SDPA enable_gqa unavailable on this torch build")

        class _FakeCudaTensor:
            def __init__(self, heads, contiguous):
                self._heads = heads
                self._contig = contiguous
                self.device = CUDA0
                self.dtype = torch.bfloat16

            def size(self, dim):
                return self._heads if dim == 1 else 1

            def is_contiguous(self):
                return self._contig

            def contiguous(self):
                return self if self._contig else _FakeCudaTensor(self._heads, True)

        q_nc = _FakeCudaTensor(4, False)
        k_nc = _FakeCudaTensor(2, False)
        v_nc = _FakeCudaTensor(2, False)
        q_c = _FakeCudaTensor(4, True)
        k_c = _FakeCudaTensor(2, True)
        v_c = _FakeCudaTensor(2, True)
        cpu_q = torch.randn(1, 8, 4, 16).transpose(1, 2)
        cpu_k = torch.randn(1, 8, 2, 16).transpose(1, 2)
        cpu_v = torch.randn(1, 8, 2, 16).transpose(1, 2)
        seen = []

        def fake_sdpa(qq, kk, vv, **kwargs):
            seen.append(((qq, kk, vv), (qq.is_contiguous(), kk.is_contiguous(), vv.is_contiguous()), kwargs))
            return qq

        with mock.patch.object(torch.nn.functional, "scaled_dot_product_attention", side_effect=fake_sdpa):
            with mock.patch.object(torch.version, "hip", "7.2.4", create=True):
                client.kernels._attn_sdpa(q_nc, k_nc, v_nc)
                client.kernels._attn_sdpa(q_c, k_c, v_c)
                client.kernels._attn_sdpa(cpu_q, cpu_k, cpu_v)
            with mock.patch.object(torch.version, "hip", None, create=True):
                client.kernels._attn_sdpa(q_nc, k_nc, v_nc)

        # ROCm + CUDA non-contiguous q/k/v -> all made contiguous
        self.assertEqual(seen[0][1], (True, True, True))
        self.assertEqual(seen[0][2], {"is_causal": True, "enable_gqa": True})
        # ROCm + CUDA already contiguous -> identity preserved (no copies)
        self.assertIs(seen[1][0][0], q_c)
        self.assertIs(seen[1][0][1], k_c)
        self.assertIs(seen[1][0][2], v_c)
        # ROCm + CPU tensor -> left untouched
        self.assertEqual(seen[2][1], (False, False, False))
        # Non-ROCm (CUDA) -> left untouched
        self.assertEqual(seen[3][1], (False, False, False))

        # Verify _attn_sdpa traces cleanly under torch.compile(fullgraph=True)
        if hasattr(torch, "compile"):
            fn = torch.compile(client.kernels._attn_sdpa, backend="aot_eager", fullgraph=True)
            out = fn(cpu_q, cpu_k, cpu_v)
            self.assertEqual(tuple(out.shape), (1, 4, 8, 16))

    def test_torch_version_at_least_strips_local_suffix(self):
        self.assertTrue(client.compiling._torch_version_at_least((2, 10), "2.10"))
        self.assertTrue(client.compiling._torch_version_at_least((2, 10), "2.10.0rc1"))
        self.assertTrue(client.compiling._torch_version_at_least((2, 10), "2.10.0+rocm7.2.4.lw.git3d3aa833"))
        self.assertTrue(client.compiling._torch_version_at_least((2, 10), "2.11.0.dev20260101+rocm7.2"))
        self.assertFalse(client.compiling._torch_version_at_least((2, 10), "2.9.1+rocm7.2"))
        self.assertFalse(client.compiling._torch_version_at_least((2, 10), "2.9.10+rocm7.2"))
        self.assertFalse(client.compiling._torch_version_at_least((2, 10), "2.dev.10"))
        self.assertFalse(client.compiling._torch_version_at_least((2, 10), ""))
        with mock.patch.object(torch, "__version__", "2.10.0+rocm7.2"):
            self.assertTrue(client.compiling._torch_version_at_least((2, 10)))

    def test_rocm_v17_compile_policy_by_torch_version_and_deltanet_kernel(self):
        def run_case(torch_ver, dn_kernel, env_val=None, resident=None, dn_blocks=(1,),
                     autocast=(True, torch.bfloat16), fla_compat=True, warm_side_effect=None):
            m = _StubModel(n=3, device=CUDA0, resident=resident)
            m._is_crowd_v17 = True
            m.deltanet_kernel = dn_kernel
            for bi in dn_blocks:
                m.blocks[bi].use_deltanet = True
            logs = []
            warmed = []
            client.compiling._COMPILE_RUNTIME_OK = None
            env_patch = {} if env_val is None else {"CROWDGPT_V17_ROCM_COMPILE": env_val}
            warm_fn = warm_side_effect or (lambda model, bi, *a: warmed.append(bi))
            with mock.patch.dict(os.environ, env_patch, clear=False), \
                 mock.patch.object(torch.version, "hip", "7.2.4", create=True), \
                 mock.patch.object(torch, "__version__", torch_ver), \
                 mock.patch.object(client.crowd_v17, "_v17_fla_compatible_for_device", return_value=fla_compat), \
                 mock.patch.dict(sys.modules, {"triton": mock.MagicMock()}), \
                 mock.patch.object(client.compiling, "_warm_compiled_block", side_effect=warm_fn):
                if env_val is None:
                    os.environ.pop("CROWDGPT_V17_ROCM_COMPILE", None)
                ok = client.compiling._apply_block_compile(
                    m, 2, 16, autocast, emit=lambda kind, msg: logs.append(msg))
            return ok, m, warmed, logs, client.compiling._COMPILE_RUNTIME_OK

        # torch < 2.10 stays safely eager without flipping _COMPILE_RUNTIME_OK
        ok, m, warmed, logs, rt = run_case("2.9.1+rocm7.2", "fla")
        self.assertFalse(ok)
        self.assertEqual(warmed, [])
        self.assertEqual(m._compiled_blocks, set())
        self.assertIn("ROCm eager", m._compile_status)
        self.assertIsNone(rt)

        # torch >= 2.10 + fla + bf16 compiles all resident blocks and warms both GQA and DeltaNet
        ok, m, warmed, logs, rt = run_case("2.10.0+rocm7.2.4", "fla")
        self.assertTrue(ok)
        self.assertEqual(m._compiled_blocks, {0, 1, 2})
        self.assertEqual(warmed, [0, 1])
        self.assertEqual(m._compile_status, "on (inductor)")
        self.assertTrue(rt)

        # torch >= 2.10 + auto (solo round) + bf16 + fla compatible compiles all blocks
        ok, m, warmed, logs, rt = run_case("2.10.0+rocm7.2.4", "auto", fla_compat=True)
        self.assertTrue(ok)
        self.assertEqual(m._compiled_blocks, {0, 1, 2})
        self.assertEqual(warmed, [0, 1])
        self.assertEqual(m._compile_status, "on (inductor)")

        # torch >= 2.10 + auto without fla compatibility OR under fp32 compiles only Full-GQA
        for case_kw in (
            dict(dn_kernel="auto", fla_compat=False),
            dict(dn_kernel="auto", autocast=(False, None), fla_compat=True),
            dict(dn_kernel="fla", autocast=(False, None), fla_compat=True),
            dict(dn_kernel="torch"),
        ):
            with self.subTest(case=case_kw):
                ok, m, warmed, logs, rt = run_case("2.10.0+rocm7.2.4", **case_kw)
                self.assertTrue(ok)
                self.assertEqual(m._compiled_blocks, {0, 2})
                self.assertEqual(warmed, [0])
                self.assertIn("GQA only", m._compile_status)
                self.assertTrue(any("DeltaNet torch blocks kept eager on ROCm" in s for s in logs), logs)
                self.assertTrue(rt)

        # torch >= 2.10 + pure-PyTorch DeltaNet with no resident Full-GQA blocks stays eager cleanly
        ok, m, warmed, logs, rt = run_case("2.10.0+rocm7.2.4", "torch", resident={1}, dn_blocks=(1,))
        self.assertFalse(ok)
        self.assertEqual(warmed, [])
        self.assertEqual(m._compiled_blocks, set())
        self.assertIsNone(rt)

        # Warm-up OOM under GQA-only mode preserves GQA only in status
        ok, m, _, _, rt = run_case(
            "2.10.0+rocm7.2.4", "torch",
            warm_side_effect=RuntimeError("HIP out of memory. Tried to allocate 1.00 GiB"),
        )
        self.assertTrue(ok)
        self.assertEqual(m._compiled_blocks, {0, 2})
        self.assertEqual(m._compile_status, "on (inductor, GQA only, warm-up skipped)")
        self.assertTrue(rt)

        # Explicit opt-out values ("0", "false", "no", "off") keep eager even on torch >= 2.10 + fla
        for off_val in ("0", "false", "no", "off"):
            with self.subTest(off_val=off_val):
                ok, m, warmed, logs, rt = run_case("2.10.0+rocm7.2.4", "fla", env_val=off_val)
                self.assertFalse(ok)
                self.assertEqual(warmed, [])
                self.assertIsNone(rt)
                self.assertTrue(any("disabled by CROWDGPT_V17_ROCM_COMPILE" in s for s in logs), logs)

        # Explicit opt-in values ("1", "true", "yes", "on") force full compile even on torch < 2.10 + torch
        for on_val in ("1", "true", "yes", "on"):
            with self.subTest(on_val=on_val):
                ok, m, warmed, logs, rt = run_case("2.9.1+rocm7.2", "torch", env_val=on_val)
                self.assertTrue(ok)
                self.assertEqual(m._compiled_blocks, {0, 1, 2})
                self.assertEqual(warmed, [0, 1])
                self.assertTrue(rt)

        # Unrecognized value warns and falls back to auto policy
        ok, m, warmed, logs, _ = run_case("2.10.0+rocm7.2.4", "fla", env_val="bogus")
        self.assertTrue(ok)
        self.assertEqual(m._compiled_blocks, {0, 1, 2})
        self.assertTrue(any("Unrecognized CROWDGPT_V17_ROCM_COMPILE" in s for s in logs), logs)

    def test_v17_warmup_matches_value_residual_call_signatures(self):
        cfg = {
            "architecture": "CrowdV17",
            "dim": 32,
            "vocabSize": 64,
            "mlpHidden": 64,
            "nHeads": 4,
            "nKvHeads": 2,
            "headDim": 8,
            "numEntryLayers": 2,
            "numCoreLayers": 2,
            "numExitLayers": 1,
            "numLoops": 2,
            "maxLoops": 2,
            "deltanetFullEvery": 2,
            "useDeltanet": True,
            "useValueResidual": True,
            "engramBuckets": 0,
            "mtpWeight": 0.0,
        }
        model = client.crowd_v17.CrowdV17("CPU", CPU, model_cfg=cfg, gpu_layers=0, bs=1, sl=8)
        calls = {}

        def wrap_block(idx):
            blk = model.blocks[idx]
            orig = blk.forward

            def spy(x, cos, sin, loop_idx=-1, v0=None, return_v=False):
                calls[idx] = (loop_idx, v0 is not None, tuple(v0.shape) if v0 is not None else None, return_v)
                return orig(x, cos, sin, loop_idx, v0, return_v)
            blk.forward = spy

        for idx in (0, 1, 2):
            wrap_block(idx)

        # Block 0 (useValueResidual=True) warms with (v0=None, return_v=True)
        client.compiling._warm_compiled_block(model, 0, 1, 8, (False, None))
        self.assertEqual(calls[0], (-1, False, None, True))
        # Block 1 (GQA with v_res_alpha) warms with a v0 tensor and return_v=False
        client.compiling._warm_compiled_block(model, 1, 1, 8, (False, None))
        self.assertEqual(calls[1], (-1, True, (1, 2, 8, 8), False))
        # Block 2 (core DeltaNet) warms with loop_idx=0, v0 tensor, return_v=False
        client.compiling._warm_compiled_block(model, 2, 1, 8, (False, None))
        self.assertEqual(calls[2], (0, True, (1, 2, 8, 8), False))

        # _apply_block_compile prefers block 1 (accept_value_residual=True) over block 0 for GQA warm-up
        warmed = []
        with mock.patch.dict(os.environ, {"CROWDGPT_COMPILE_BACKEND": "aot_eager"}), \
             mock.patch.object(client.compiling, "_warm_compiled_block", side_effect=lambda m, bi, *a: warmed.append(bi)):
            self.assertTrue(client.compiling._apply_block_compile(model, 1, 8, (False, None)))
        self.assertEqual(warmed, [1, 2])


class CudnnOptInTest(_Clean):
    """CROWDGPT_ATTN=cudnn forces the cuDNN attention kernel, opt-in by name only."""

    def setUp(self):
        super().setUp()
        self.dev = torch.device("cuda", 0)
        patch = mock.patch.object(torch.version, "hip", None, create=True)
        patch.start()
        self.addCleanup(patch.stop)

    def test_cudnn_policy_prefers_the_cudnn_kernel(self):
        os.environ["CROWDGPT_ATTN"] = "cudnn"
        calls = []

        def probe(name, *a, **kw):
            calls.append(name)
            return 0.0

        with mock.patch.object(client.kernel_select, "_attn_probe", side_effect=probe):
            for sl, dtype in ((64, torch.bfloat16), (64, torch.bfloat16),
                              (64, torch.float16), (128, torch.float16)):
                self.assertEqual(client.kernel_select._select_attention(self.dev, sl, (True, dtype)), "cudnn")
        self.assertEqual(calls, ["cudnn"] * 3)

    def test_ineligible_device_or_precision_uses_normal_policy(self):
        os.environ["CROWDGPT_ATTN"] = "cudnn"
        with mock.patch.object(client.kernel_select, "_attn_probe", return_value=0.0) as probe:
            select = client.kernel_select._select_attention
            select(CPU, 64, (True, torch.bfloat16))
            with mock.patch.object(torch.version, "hip", "7.2"), mock.patch.dict(os.environ, CROWDGPT_ROCM_SDPA="1"):
                select(self.dev, 64, (True, torch.bfloat16))
            self.assertFalse(any(c.args[0] == "cudnn" for c in probe.call_args_list))
            self.assertEqual(select(self.dev, 64, (True, torch.bfloat16)), "cudnn")
            self.assertEqual(select(self.dev, 64, (False, None)), "sdpa")
            self.assertEqual(client.kernel_select._ATTN_REPORT[("cuda", 0)]["policy"], "auto")

    def test_silent_fallback_is_rejected_by_the_probe(self):
        with mock.patch.dict(client.kernels._ATTN_KERNELS, cudnn=client.kernels._attn_sdpa):
            with self.assertRaisesRegex(RuntimeError, "did not dispatch to cuDNN"):
                client.kernel_select._attn_probe("cudnn", CPU, 16, torch.float32)

    def test_cudnn_probe_failure_falls_back_to_the_auto_order(self):
        os.environ["CROWDGPT_ATTN"] = "cudnn"
        logs = []

        def probe(name, *a, **kw):
            if name == "cudnn":
                raise RuntimeError("No available kernel")
            return 0.0

        with mock.patch.object(client.kernel_select, "_attn_probe", side_effect=probe):
            got = client.kernel_select._select_attention(
                self.dev, 64, (True, torch.bfloat16), emit=lambda kind, msg: logs.append(msg))
        self.assertEqual(got, "sdpa")
        tried = client.kernel_select._ATTN_REPORT[("cuda", 0)]["tried"]
        self.assertIn("RuntimeError", tried["cudnn"])
        self.assertEqual(tried["sdpa"], "ok")
        self.assertTrue(any("Attention kernel: sdpa" in m for m in logs), logs)

    def test_cudnn_is_explicit_only_and_not_in_fastest(self):
        self.assertIn("cudnn", client.kernels._ATTN_KERNELS)
        self.assertIn("cudnn", client.kernels._ATTN_EXPLICIT)
        self.assertNotIn("cudnn", client.kernels._ATTN_FORCEABLE)
        os.environ["CROWDGPT_ATTN"] = "fastest"
        tried = []

        def probe(name, *a, **kw):
            tried.append(name)
            return 0.01

        with mock.patch.object(client.kernel_select, "_attn_probe", side_effect=probe):
            client.kernel_select._select_attention(CPU, 64)
        self.assertNotIn("cudnn", tried)

    def test_attn_cudnn_wraps_sdpa_in_the_cudnn_backend(self):
        fn = client.kernels._ATTN_KERNELS["cudnn"]
        seen = {}

        class _Ctx:
            def __enter__(self):
                seen["entered"] = True

            def __exit__(self, *exc):
                seen["exited"] = True
                return False

        def fake_kernel(backends):
            seen["backends"] = list(backends)
            return _Ctx()

        def fake_sdpa(q, k, v):
            seen["inside"] = seen.get("entered") and not seen.get("exited")
            return "sdpa-out"

        q, k, v = _qkv(T=8)
        backend = SimpleNamespace(CUDNN_ATTENTION="cudnn-backend")
        with mock.patch.object(client.kernels, "_sdpa_kernel", side_effect=fake_kernel, create=True), \
                mock.patch.object(client.kernels, "_SDPBackend", backend), \
                mock.patch.object(client.kernels, "_attn_sdpa", side_effect=fake_sdpa):
            self.assertEqual(fn(q, k, v), "sdpa-out")
        self.assertEqual(seen["backends"], ["cudnn-backend"])
        self.assertTrue(seen["inside"])
        self.assertTrue(seen["exited"])

    def test_attn_cudnn_requires_torch_sdpa_kernel(self):
        fn = client.kernels._ATTN_KERNELS["cudnn"]
        q, k, v = _qkv(T=8)
        with mock.patch.object(client.kernels, "_sdpa_kernel", None), \
                mock.patch.object(client.kernels, "_attn_sdpa", side_effect=AssertionError("called sdpa")):
            with self.assertRaises(RuntimeError):
                fn(q, k, v)

    def test_saved_ui_option_selects_cudnn_without_env(self):
        dev = torch.device("cuda", 0)
        with mock.patch.object(torch.version, "hip", None, create=True), \
                mock.patch.object(client.training_opts, "load", return_value={"attn": "cudnn", "r9700_fla": False}), \
                mock.patch.object(client.kernel_select, "_attn_probe", return_value=0.0) as probe:
            picked = client.kernel_select._select_attention(dev, 4096, (True, torch.bfloat16))
        self.assertEqual(picked, "cudnn")
        probe.assert_called_once()
        self.assertEqual(probe.call_args[0][0], "cudnn")


@unittest.skipUnless(
    os.getenv("CROWDGPT_TEST_CUDNN") == "1"
    and torch.cuda.is_available() and getattr(torch.version, "hip", None) is None
    and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported(),
    "set CROWDGPT_TEST_CUDNN=1 on a cuDNN attention capable NVIDIA GPU",
)
class CudnnGpuTest(_Clean):
    def test_cudnn_probe_passes_on_cuda_bf16(self):
        dev = torch.device("cuda", 0)
        with mock.patch.dict(os.environ, {"CROWDGPT_ATTN": "cudnn"}):
            name = client.kernel_select._select_attention(dev, 4096, (True, torch.bfloat16))
        self.assertEqual(name, "cudnn")
        self.assertEqual(client.kernel_select._ATTN_REPORT[("cuda", 0)]["tried"].get("cudnn"), "ok")

        # Match the compiled Crowd-v1.7 GQA layout and inspect both directions.
        def qkv(heads):
            return torch.zeros((2, 4096, heads, 96), device=dev, dtype=torch.bfloat16,
                               requires_grad=True).transpose(1, 2)

        inputs = (qkv(16), qkv(4), qkv(4))
        compiled = torch.compile(client.kernels._ATTN_KERNELS[name], dynamic=False)

        def step():
            y = compiled(*inputs)
            torch.autograd.grad(y, inputs, torch.ones_like(y))
            torch.cuda.synchronize(dev)

        step()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
            step()
        ops = {event.key for event in trace.key_averages()}
        self.assertTrue(ops & {"aten::_cudnn_attention_forward", "aten::_scaled_dot_product_cudnn_attention"}, ops)
        self.assertTrue(ops & {"aten::_cudnn_attention_backward", "aten::_scaled_dot_product_cudnn_attention_backward"}, ops)


if __name__ == "__main__":
    unittest.main()
