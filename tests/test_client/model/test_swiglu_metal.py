"""Tests for activation-lean fused Metal SwiGLU + Down on Apple Silicon MPS."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402
from crowdgpt.client.model import swiglu_metal  # noqa: E402

MPS = torch.device("mps")
_ON_MPS = unittest.skipUnless(
    torch.backends.mps.is_available() and swiglu_metal._SWIGLU_METAL_OK,
    "needs MPS with compile_shader and torch.library.custom_op",
)


def _rel(a, b):
    return float((a - b).norm().item() / max(b.norm().item(), 1e-12))


class SwiGLUMetalGuardTest(unittest.TestCase):
    def test_cpu_rejected(self):
        h = torch.randn(2, 16, 64)
        down = nn.Linear(128, 64, bias=False)
        self.assertFalse(swiglu_metal.can_use(h, down))

    def test_env_disable_and_wrapper_rejected(self):
        dev = mock.Mock(type="mps")
        h = mock.Mock(device=dev, dtype=torch.float32)

        class _Wrapped(nn.Linear):
            pass

        down_plain = nn.Linear(128, 64, bias=False)
        down_bias = nn.Linear(128, 64, bias=True)
        down_odd = nn.Linear(126, 64, bias=False)
        down_wrap = _Wrapped(128, 64, bias=False)
        for mod in (down_plain, down_bias, down_odd, down_wrap):
            mod._parameters["weight"] = mock.Mock(device=dev, dtype=torch.float32, ndim=2, shape=mod.weight.shape)

        with mock.patch.object(swiglu_metal, "_SWIGLU_METAL_OK", True):
            with mock.patch.dict(os.environ, {"CROWDGPT_LEAN_SWIGLU_METAL": "0"}):
                self.assertFalse(swiglu_metal.can_use(h, down_plain))
            with mock.patch.dict(os.environ, {"CROWDGPT_LEAN_SWIGLU_METAL": "1"}):
                self.assertTrue(swiglu_metal.can_use(h, down_plain))
                self.assertFalse(swiglu_metal.can_use(h, down_bias))
                self.assertFalse(swiglu_metal.can_use(h, down_odd))
                self.assertFalse(swiglu_metal.can_use(h, down_wrap))

    def test_can_plan_matches_runtime_guards(self):
        cfg = {"mlpHidden": 4352}
        with mock.patch.object(swiglu_metal, "_SWIGLU_METAL_OK", True), \
             mock.patch.dict(os.environ, {"CROWDGPT_LEAN_SWIGLU_METAL": "1"}):
            self.assertTrue(swiglu_metal.can_plan(cfg, 4, is_mps=True))
            self.assertFalse(swiglu_metal.can_plan(cfg, 4, is_mps=False))
            self.assertFalse(swiglu_metal.can_plan(cfg, 2, is_mps=True))
            self.assertFalse(swiglu_metal.can_plan({"mlpHidden": 126}, 4, is_mps=True))
            self.assertFalse(swiglu_metal.can_plan({"mlpHidden": 0}, 4, is_mps=True))
            with mock.patch.dict(os.environ, {"CROWDGPT_LEAN_SWIGLU_METAL": "0"}):
                self.assertFalse(swiglu_metal.can_plan(cfg, 4, is_mps=True))
        with mock.patch.object(swiglu_metal, "_SWIGLU_METAL_OK", False):
            self.assertFalse(swiglu_metal.can_plan(cfg, 4, is_mps=True))


@_ON_MPS
class SwiGLUMetalMpsTest(unittest.TestCase):
    def test_fwd_bwd_parity_with_pytorch(self):
        torch.manual_seed(42)
        B, T, D, H = 2, 128, 256, 512
        g = torch.randn(B, T, H, device=MPS) * 0.5
        u = torch.randn(B, T, H, device=MPS) * 0.5
        w = torch.randn(D, H, device=MPS) * 0.1
        dy = torch.randn(B, T, D, device=MPS) * 0.5

        g1 = g.clone().requires_grad_(True)
        u1 = u.clone().requires_grad_(True)
        w1 = w.clone().requires_grad_(True)
        y_ref = F.linear(F.silu(g1) * u1, w1)
        y_ref.backward(dy)

        g2 = g.clone().requires_grad_(True)
        u2 = u.clone().requires_grad_(True)
        w2 = w.clone().requires_grad_(True)
        y_got = swiglu_metal.forward(g2, u2, w2)
        y_got.backward(dy)
        torch.mps.synchronize()

        self.assertLess(_rel(y_got.detach().cpu(), y_ref.detach().cpu()), 1e-6)
        self.assertLess(_rel(g2.grad.cpu(), g1.grad.cpu()), 1e-5)
        self.assertLess(_rel(u2.grad.cpu(), u1.grad.cpu()), 1e-5)
        self.assertLess(_rel(w2.grad.cpu(), w1.grad.cpu()), 1e-5)

    def test_sotagpt_swiglu_no_graph_breaks_and_compiled_parity(self):
        torch.manual_seed(7)
        mod = client.swiglu.SwiGLU().to(MPS)
        x = (torch.randn(1, 32, client.config.DIM, device=MPS) * 0.2).requires_grad_(True)
        dy = torch.randn(1, 32, client.config.DIM, device=MPS) * 0.2

        with mock.patch.dict(os.environ, {"CROWDGPT_LEAN_SWIGLU_METAL": "1"}):
            torch._dynamo.reset()
            explained = torch._dynamo.explain(lambda inp: mod(inp).sum())(x)
            self.assertEqual(explained.graph_break_count, 0, explained.break_reasons)

            x_e = x.detach().clone().requires_grad_(True)
            mod.zero_grad(set_to_none=True)
            y_e = mod(x_e)
            y_e.backward(dy)
            torch.mps.synchronize()
            e_grads = {n: p.grad.detach().cpu().clone() for n, p in mod.named_parameters()}

            torch._dynamo.reset()
            compiled = torch.compile(mod, backend="inductor", dynamic=False)
            x_c = x.detach().clone().requires_grad_(True)
            mod.zero_grad(set_to_none=True)
            y_c = compiled(x_c)
            y_c.backward(dy)
            torch.mps.synchronize()

        self.assertLess(_rel(y_c.detach().cpu(), y_e.detach().cpu()), 1e-6)
        self.assertLess(_rel(x_c.grad.detach().cpu(), x_e.grad.detach().cpu()), 1e-5)
        for n, eg in e_grads.items():
            self.assertLess(_rel(mod.get_parameter(n).grad.detach().cpu(), eg), 1e-5, n)

    def test_v17_block_saves_less_activation_memory_and_matches_pytorch(self):
        torch.manual_seed(13)
        cfg = {
            "dim": 256, "nHeads": 4, "nKvHeads": 2, "headDim": 64, "mlpHidden": 768,
            "rmsNormEps": 1e-6, "qkNorm": True, "useLoopFilm": False, "useValueResidual": False,
        }
        blk = client.crowd_v17._v17_Block(cfg, is_core=False, accept_value_residual=False, use_deltanet=False).to(MPS)
        cos, sin = client.crowd_v17._v17_build_rope_tables(64, 64, device=MPS)
        x = (torch.randn(2, 64, 256, device=MPS) * 0.2).requires_grad_(True)
        dy = torch.randn(2, 64, 256, device=MPS) * 0.2

        def run(use_metal):
            x_in = x.detach().clone().requires_grad_(True)
            blk.zero_grad(set_to_none=True)
            torch.mps.synchronize()
            m0 = torch.mps.current_allocated_memory()
            with mock.patch.dict(os.environ, {"CROWDGPT_LEAN_SWIGLU_METAL": "1" if use_metal else "0"}):
                out, _ = blk(x_in, cos, sin)
                torch.mps.synchronize()
                saved = torch.mps.current_allocated_memory() - m0
                out.backward(dy)
            torch.mps.synchronize()
            grads = {n: p.grad.detach().cpu().clone() for n, p in blk.named_parameters() if p.grad is not None}
            return out.detach().cpu(), x_in.grad.detach().cpu(), grads, saved

        ref_o, ref_dx, ref_g, mem_ref = run(False)
        got_o, got_dx, got_g, mem_got = run(True)

        self.assertLess(_rel(got_o, ref_o), 1e-6)
        self.assertLess(_rel(got_dx, ref_dx), 1e-5)
        for n, r in ref_g.items():
            self.assertLess(_rel(got_g[n], r), 1e-5, n)
        self.assertLess(mem_got, mem_ref)


if __name__ == "__main__":
    unittest.main()
