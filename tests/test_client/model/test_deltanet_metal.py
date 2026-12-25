"""Tests for custom Metal Gated DeltaNet kernels on Apple Silicon MPS."""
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
import client  # noqa: E402
from crowdgpt.client.model import deltanet_metal  # noqa: E402

MPS = torch.device("mps")
_ON_MPS = unittest.skipUnless(
    torch.backends.mps.is_available() and deltanet_metal._GDN_METAL_OK,
    "needs MPS with compile_shader and torch.library.custom_op",
)


def _cfg(nh=4, hd=96, cs=64):
    return {
        "dim": nh * hd,
        "nHeads": nh,
        "headDim": hd,
        "deltanetChunkSize": cs,
        "rmsNormEps": 1e-6,
    }


def _rel(a, b):
    return float((a - b).norm().item() / max(b.norm().item(), 1e-12))


class DeltaNetMetalGuardTest(unittest.TestCase):
    def test_cpu_tensor_is_rejected(self):
        h = torch.randn(1, 64, 384)
        w = torch.ones(96)
        self.assertFalse(deltanet_metal.can_use(h, 64, 96, 1e-6, w))

    def test_env_disable_turns_kernel_off(self):
        h = mock.Mock(device=mock.Mock(type="mps"), dtype=torch.float32, shape=(1, 128, 384))
        w = mock.Mock(dtype=torch.float32)
        with mock.patch.object(deltanet_metal, "_GDN_METAL_OK", True):
            with mock.patch.dict(os.environ, {"CROWDGPT_GDN_METAL": "0"}):
                self.assertFalse(deltanet_metal.can_use(h, 64, 96, 1e-6, w))
            with mock.patch.dict(os.environ, {"CROWDGPT_GDN_METAL": "1"}):
                self.assertTrue(deltanet_metal.can_use(h, 64, 96, 1e-6, w))

    def test_unsupported_shapes_and_dtypes_fall_back(self):
        w = mock.Mock(dtype=torch.float32)
        with mock.patch.object(deltanet_metal, "_GDN_METAL_OK", True), \
             mock.patch.dict(os.environ, {"CROWDGPT_GDN_METAL": "1"}):
            for shape, dtype, cs, hd, eps in (
                ((1, 64, 384), torch.float16, 64, 96, 1e-6),
                ((1, 96, 384), torch.float32, 64, 96, 1e-6),   # T not divisible by 64
                ((1, 32, 384), torch.float32, 64, 96, 1e-6),   # T < 64
                ((1, 64, 256), torch.float32, 64, 64, 1e-6),   # head_dim != 96
                ((1, 64, 384), torch.float32, 32, 96, 1e-6),   # chunk_size != 64
                ((1, 64, 384), torch.float32, 64, 96, 1e-5),   # rms_eps != 1e-6
            ):
                h = mock.Mock(device=mock.Mock(type="mps"), dtype=dtype, shape=shape)
                self.assertFalse(deltanet_metal.can_use(h, cs, hd, eps, w), (shape, dtype, cs, hd, eps))

    def test_can_plan_matches_runtime_guards(self):
        cfg = {"useDeltanet": True, "deltanetChunkSize": 64, "headDim": 96, "rmsNormEps": 1e-6}
        with mock.patch.object(deltanet_metal, "_GDN_METAL_OK", True), \
             mock.patch.dict(os.environ, {"CROWDGPT_GDN_METAL": "1"}):
            self.assertTrue(deltanet_metal.can_plan(cfg, 4096, 4, is_mps=True))
            self.assertFalse(deltanet_metal.can_plan(cfg, 4096, 4, is_mps=False))
            self.assertFalse(deltanet_metal.can_plan(cfg, 4096, 2, is_mps=True))
            self.assertFalse(deltanet_metal.can_plan(cfg, 96, 4, is_mps=True))
            self.assertFalse(deltanet_metal.can_plan(cfg, 32, 4, is_mps=True))
            self.assertFalse(deltanet_metal.can_plan({**cfg, "useDeltanet": False}, 4096, 4, is_mps=True))
            self.assertFalse(deltanet_metal.can_plan({**cfg, "headDim": 64}, 4096, 4, is_mps=True))
            self.assertFalse(deltanet_metal.can_plan({**cfg, "deltanetChunkSize": 32}, 4096, 4, is_mps=True))
            self.assertFalse(deltanet_metal.can_plan({**cfg, "rmsNormEps": 1e-5}, 4096, 4, is_mps=True))
            with mock.patch.dict(os.environ, {"CROWDGPT_GDN_METAL": "0"}):
                self.assertFalse(deltanet_metal.can_plan(cfg, 4096, 4, is_mps=True))
        with mock.patch.object(deltanet_metal, "_GDN_METAL_OK", False):
            self.assertFalse(deltanet_metal.can_plan(cfg, 4096, 4, is_mps=True))


@_ON_MPS
class DeltaNetMetalMpsTest(unittest.TestCase):
    def _run_block(self, mod, h, dy, use_metal):
        h_in = h.detach().clone().to(MPS).requires_grad_(True)
        mod.zero_grad(set_to_none=True)
        with mock.patch.dict(os.environ, {"CROWDGPT_GDN_METAL": "1" if use_metal else "0"}):
            out = mod(h_in)
            out.backward(dy.to(MPS))
        torch.mps.synchronize()
        grads = {n: p.grad.detach().cpu().clone() for n, p in mod.named_parameters()}
        return out.detach().cpu(), h_in.grad.detach().cpu(), grads

    def test_block_matches_pure_pytorch_across_multiple_chunks(self):
        torch.manual_seed(123)
        for nh, seq_len in ((4, 64), (4, 192), (16, 128)):
            with self.subTest(nh=nh, seq_len=seq_len):
                cfg = _cfg(nh=nh, hd=96, cs=64)
                mod = client.crowd_v17._v17_GatedDeltaNetAttention(cfg, deltanet_kernel="torch").to(MPS)
                h = torch.randn(2, seq_len, cfg["dim"]) * 0.2
                dy = torch.randn(2, seq_len, cfg["dim"]) * 0.2

                ref_out, ref_dh, ref_grads = self._run_block(mod, h, dy, use_metal=False)
                got_out, got_dh, got_grads = self._run_block(mod, h, dy, use_metal=True)

                self.assertLess(_rel(got_out, ref_out), 1e-5)
                self.assertLess(_rel(got_dh, ref_dh), 1e-4)
                for name, ref_g in ref_grads.items():
                    self.assertLess(_rel(got_grads[name], ref_g), 1e-4, name)

    def test_no_graph_breaks_and_compiled_matches_eager(self):
        torch.manual_seed(7)
        cfg = _cfg(nh=2, hd=96, cs=64)
        mod = client.crowd_v17._v17_GatedDeltaNetAttention(cfg, deltanet_kernel="torch").to(MPS)
        h = (torch.randn(1, 128, cfg["dim"], device=MPS) * 0.2).requires_grad_(True)
        dy = torch.randn(1, 128, cfg["dim"], device=MPS) * 0.2

        with mock.patch.dict(os.environ, {"CROWDGPT_GDN_METAL": "1"}):
            torch._dynamo.reset()
            explained = torch._dynamo.explain(lambda inp: mod(inp).sum())(h)
            self.assertEqual(explained.graph_break_count, 0, explained.break_reasons)

            eager_out, eager_dh, eager_grads = self._run_block(mod, h.detach().cpu(), dy.detach().cpu(), use_metal=True)
            torch._dynamo.reset()
            compiled = torch.compile(mod, backend="inductor", dynamic=False)
            h_c = h.detach().clone().requires_grad_(True)
            mod.zero_grad(set_to_none=True)
            out_c = compiled(h_c)
            out_c.backward(dy)
            torch.mps.synchronize()

        self.assertLess(_rel(out_c.detach().cpu(), eager_out), 1e-5)
        self.assertLess(_rel(h_c.grad.detach().cpu(), eager_dh), 1e-5)
        for name, eg in eager_grads.items():
            self.assertLess(_rel(mod.get_parameter(name).grad.detach().cpu(), eg), 1e-5, name)

    def test_non_multiple_of_64_falls_back_cleanly(self):
        torch.manual_seed(9)
        cfg = _cfg(nh=2, hd=96, cs=64)
        mod = client.crowd_v17._v17_GatedDeltaNetAttention(cfg, deltanet_kernel="torch").to(MPS)
        h = torch.randn(1, 80, cfg["dim"], device=MPS) * 0.2
        with mock.patch.object(deltanet_metal, "forward", wraps=deltanet_metal.forward) as spy:
            out = mod(h)
        self.assertEqual(tuple(out.shape), (1, 80, cfg["dim"]))
        spy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
