"""The head projection's input gradient is summed over K slices.

One K=151 669 reduction runs at ~0.8 TFLOPS on MPS while the same FLOPs in
slices of at most 32k run at ~6 TFLOPS (measured on an M1 Max), so the backward
of the vocab projection splits K there. Elsewhere the math must stay plain.

Run:  python3 -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402


class SplitKGradXTest(unittest.TestCase):
    def test_unsplit_matches_matmul(self):
        g = torch.randn(4, 32)
        w = torch.randn(32, 8)
        self.assertTrue(torch.allclose(client.head_projection._splitk_grad_x(g, w, k_step=8), g @ w))

    def test_split_matches_one_gemm(self):
        torch.manual_seed(0)
        g = torch.randn(5, 97)
        w = torch.randn(97, 11)
        want = g @ w
        for k_step in (8, 16, 96, 100):
            got = client.head_projection._splitk_grad_x(g, w, k_step=k_step, force=True)
            self.assertTrue(torch.allclose(got, want, atol=1e-4), (k_step, (got - want).abs().max()))

    def test_three_dimensional_input(self):
        g = torch.randn(2, 6, 40)
        w = torch.randn(40, 7)
        got = client.head_projection._splitk_grad_x(g, w, k_step=16, force=True)
        self.assertEqual(got.shape, (2, 6, 7))
        self.assertTrue(torch.allclose(got, g @ w, atol=1e-4))


class SplitKLinearTest(unittest.TestCase):
    def test_gradients_match_linear(self):
        torch.manual_seed(0)
        x = torch.randn(3, 2, 16, requires_grad=True)
        w = torch.randn(24, 16, requires_grad=True)

        x1 = x.detach().clone().requires_grad_(True)
        w1 = w.detach().clone().requires_grad_(True)
        out = client.head_projection._SplitKLinear.apply(x1, w1)
        out.sum().backward()

        x2 = x.detach().clone().requires_grad_(True)
        w2 = w.detach().clone().requires_grad_(True)
        want = torch.nn.functional.linear(x2, w2)
        want.sum().backward()

        self.assertTrue(torch.allclose(out, want))
        self.assertTrue(torch.allclose(x1.grad, x2.grad, atol=1e-5))
        self.assertTrue(torch.allclose(w1.grad, w2.grad, atol=1e-5))

    def test_head_linear_uses_the_plain_path_off_mps(self):
        x = torch.randn(2, 8)
        w = torch.randn(4, 8)
        self.assertTrue(torch.allclose(client.head_projection._head_linear(x, w), x @ w.t()))


if __name__ == "__main__":
    unittest.main()
