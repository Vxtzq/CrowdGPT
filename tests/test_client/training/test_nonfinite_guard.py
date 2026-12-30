"""A non-finite micro-batch must not reach the weights, and NaN/Inf weights must never be uploaded.

The coordinator bans the sending subnet for 24 h on a NaN/Inf delta, so the client has to catch
it first. Run:  PYTHONPATH=tests python -m unittest test_nonfinite_guard -v
"""
import inspect
import math
import sys
import unittest
from pathlib import Path

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
    import torch.nn as nn
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402


class Tiny(nn.Module):
    """Dense weights plus an `engram.` table, which `_clip_base_grads` leaves out."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.lin = nn.Linear(8, 8)
        self.engram = nn.Module(); self.engram.table = nn.Embedding(16, 8, sparse=True)

    def forward(self, x, idx):
        return (self.lin(x) + self.engram.table(idx)).pow(2).mean()


def optimizers(m):
    ob = torch.optim.AdamW([p for n, p in m.named_parameters() if not n.startswith("engram.")], lr=1e-2)
    oe = torch.optim.SparseAdam(list(m.engram.parameters()), lr=1e-2)
    return ob, oe


def backward(m, poison=False):
    x = torch.randn(4, 8)
    if poison: x[0, 0] = float("nan")
    m(x, torch.randint(0, 16, (4,))).backward()


def all_finite(m):
    return all(bool(torch.isfinite(p).all()) for p in m.parameters())


class GuardTest(unittest.TestCase):
    def test_clip_returns_the_pre_clip_norm(self):
        m = Tiny(); backward(m)
        n = client.gradients._clip_base_grads(m)
        self.assertTrue(torch.is_tensor(n) and math.isfinite(float(n)) and float(n) > 0)

    def test_a_finite_step_is_taken(self):
        m = Tiny(); ob, oe = optimizers(m); before = m.lin.weight.detach().clone()
        backward(m)
        self.assertTrue(client.guard._NonFiniteGuard().step(m, ob, oe))
        self.assertFalse(torch.equal(before, m.lin.weight))

    def test_a_nan_batch_is_skipped_and_the_weights_stay_finite(self):
        m = Tiny(); ob, oe = optimizers(m); before = [p.detach().clone() for p in m.parameters()]
        g = client.guard._NonFiniteGuard(); logs = []
        backward(m, poison=True)
        self.assertTrue(g.step(m, ob, oe, emit=lambda k, v: logs.append(v), micro_step=7))
        self.assertEqual(g.skipped, 1)
        for b, p in zip(before, m.parameters()): self.assertTrue(torch.equal(b, p))
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        self.assertIn("micro-step 7", logs[0])
        backward(m)                                   # the next clean batch trains normally
        self.assertTrue(g.step(m, ob, oe))
        self.assertTrue(all_finite(m))

    def test_repeated_nan_batches_abandon_the_task(self):
        m = Tiny(); ob, oe = optimizers(m); g = client.guard._NonFiniteGuard(limit=3)
        results = []
        for _ in range(3):
            backward(m, poison=True); results.append(g.step(m, ob, oe))
        self.assertEqual(results, [True, True, False])
        self.assertTrue(all_finite(m))

    def test_weights_finite_checks_every_parameter_in_chunks(self):
        m = Tiny()
        self.assertTrue(client.guard._weights_finite(m, chunk=5))
        with torch.no_grad(): m.engram.table.weight[15, 7] = float("inf")
        self.assertFalse(client.guard._weights_finite(m, chunk=5))


class UnguardedStepTest(unittest.TestCase):
    def test_what_one_nan_batch_does_without_the_guard(self):
        """The step `main` takes: clip, then step. Every dense weight becomes NaN."""
        m = Tiny(); ob, oe = optimizers(m)
        backward(m, poison=True)
        client.gradients._clip_base_grads(m); ob.step(); oe.step()
        self.assertTrue(bool(torch.isnan(m.lin.weight).all()))
        self.assertFalse(all_finite(m))


class WiringTest(unittest.TestCase):
    def test_both_training_loops_step_through_the_guard(self):
        src = inspect.getsource(client.rounds.run_single_round_wrapper)
        # Trailing arguments (e.g. emb_shared) may change; the result must be checked either way.
        self.assertEqual(src.count("if not nfg.step(model, ob, oe, emit, micro_step"), 2)
        self.assertNotIn("_clip_base_grads(model)\n", src)   # no unguarded clip-and-step left

    def test_non_finite_weights_are_never_encoded(self):
        src = inspect.getsource(client.rounds.run_single_round_wrapper)
        self.assertLess(src.index("if not guard._weights_finite(model):"), src.index("delta_encode.encode("))
        self.assertLess(src.index("if not guard._weights_finite(model):"), src.index("_submit_delta_background("))

    def test_abandoned_tasks_are_released_on_the_coordinator(self):
        # A pool waits for a seat that is never handed back, so every early exit must release it.
        src = inspect.getsource(client.rounds.run_single_round_wrapper)
        release = "transport._release_task_on_coordinator(srv, h, tid, emit=emit, se=se)"
        weights_check = src.index("if not guard._weights_finite(model):")
        self.assertIn(release, src[weights_check:src.index("emit('status', 'uploading')", weights_check)])
        arch_check = src.index("if not hardware._check_arch_and_warn(emit, _dev_idx):")
        self.assertIn(release, src[arch_check:src.index("raise errors.ArchIncompatible(", arch_check)])

    def test_non_finite_losses_stay_out_of_the_reported_mean(self):
        src = inspect.getsource(client.rounds.run_single_round_wrapper)
        self.assertEqual(src.count("if math.isfinite(lval):"), 1)
        self.assertEqual(src.count("if math.isfinite(_unscaled):"), 1)


if __name__ == "__main__":
    unittest.main()
