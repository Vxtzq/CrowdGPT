"""The fused vocab head computes its gradients in the forward pass.

Checkpointing the loss head saves memory by projecting every chunk twice. The
fused head projects once: per chunk it turns the logits straight into their
gradient (softmax - onehot), folds that into the input and weight gradients,
and frees the logits. Backward only scales what forward stored. It must match
the eager head (`_chunk_ce` summed over chunks, divided by the chunk count).

Run:  python3 -m unittest tests.test_fused_head -v
"""

import math
import sys
import unittest
from pathlib import Path

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
    import torch.nn.functional as F
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402

V, D = 50, 16


def eager_head(xe, w, y, loss_chunk):
    T = xe.shape[1]
    nc = max(1, math.ceil(T / loss_chunk))
    return (
        sum(
            client.cross_entropy._chunk_ce(xe[:, i : i + loss_chunk], w, y[:, i : i + loss_chunk], pos_step=loss_chunk)
            for i in range(0, T, loss_chunk)
        )
        / nc
    )


def inputs(B=2, T=300, seed=0, device="cpu", w_dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    xe = torch.randn(B, T, D, generator=g).to(device)
    w = (torch.randn(V, D, generator=g) * 0.3).to(device, w_dtype)
    y = torch.randint(0, V, (B, T), generator=g).to(device)
    return xe, w, y


def run(fn, xe, w, y, loss_chunk, scale=1.0, w_grad=True):
    xe = xe.clone().requires_grad_(True)
    w = w.clone().requires_grad_(w_grad)
    lo = fn(xe, w, y, loss_chunk)
    (lo * scale).backward()
    return lo.detach(), xe.grad, w.grad


class FusedHeadTest(unittest.TestCase):
    def setUp(self):
        self._vocab = client.config.VOCAB_SIZE
        client.config.VOCAB_SIZE = V  # _chunk_ce reshapes logits by the module constant

    def tearDown(self):
        client.config.VOCAB_SIZE = self._vocab

    def assertMatches(self, got, want, atol=1e-5, rtol=1e-4):
        for g, w in zip(got, want):
            if w is None:
                self.assertIsNone(g)
                continue
            self.assertEqual(g.dtype, w.dtype)
            torch.testing.assert_close(g, w, atol=atol, rtol=rtol)

    def test_matches_eager_when_chunks_do_not_divide_the_sequence(self):
        # 300 = 128 + 128 + 44: a mean of per-chunk means, not one global mean.
        xe, w, y = inputs(T=300)
        self.assertMatches(run(client.cross_entropy._fused_head_loss, xe, w, y, 128), run(eager_head, xe, w, y, 128))

    def test_upstream_gradient_scales_the_stored_gradients(self):
        xe, w, y = inputs()
        self.assertMatches(
            run(client.cross_entropy._fused_head_loss, xe, w, y, 128, scale=3.5),
            run(eager_head, xe, w, y, 128, scale=3.5),
        )

    def test_tied_weight_collects_embedding_and_head_gradients(self):
        _, w, y = inputs()
        idx = y.clone()

        def with_embedding(fn):
            ww = w.clone().requires_grad_(True)
            xe = F.embedding(idx, ww) * 2.0
            fn(xe, ww, y, 128).backward()
            return ww.grad

        torch.testing.assert_close(
            with_embedding(client.cross_entropy._fused_head_loss), with_embedding(eager_head), atol=1e-5, rtol=1e-4
        )

    def test_frozen_weight_gets_no_gradient(self):
        xe, w, y = inputs()
        got = run(client.cross_entropy._fused_head_loss, xe, w, y, 128, w_grad=False)
        self.assertIsNone(got[2])
        self.assertMatches(got, run(eager_head, xe, w, y, 128, w_grad=False))

    def test_half_precision_weight_returns_input_gradient_in_input_dtype(self):
        xe, w, y = inputs(w_dtype=torch.bfloat16)
        got = run(client.cross_entropy._fused_head_loss, xe, w, y, 128)
        want = run(eager_head, xe, w, y, 128)
        self.assertEqual(got[1].dtype, torch.float32)
        self.assertEqual(got[2].dtype, torch.bfloat16)
        self.assertMatches(got, want, atol=2e-2, rtol=2e-2)

    def test_without_grad_it_only_computes_the_loss(self):
        xe, w, y = inputs()
        with torch.no_grad():
            lo = client.cross_entropy._fused_head_loss(xe, w, y, 128)
        self.assertFalse(lo.requires_grad)
        torch.testing.assert_close(lo, eager_head(xe, w, y, 128))

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS (split-K input gradient)")
    def test_matches_eager_on_mps(self):
        client.config.VOCAB_SIZE = 40_000  # more than one split-K slice
        g = torch.Generator().manual_seed(1)
        xe = torch.randn(2, 256, 64, generator=g).to("mps")
        w = (torch.randn(40_000, 64, generator=g) * 0.05).to("mps")
        y = torch.randint(0, 40_000, (2, 256), generator=g).to("mps")
        got = run(client.cross_entropy._fused_head_loss, xe, w, y, 128)
        want = run(eager_head, xe, w, y, 128)
        self.assertMatches([t.cpu() for t in got], [t.cpu() for t in want], atol=1e-5, rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
