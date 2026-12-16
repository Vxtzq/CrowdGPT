"""The engram optimizer must match torch's SparseAdam while storing far less state.

    python -m unittest tests.test_engram_optimizer -v
"""
from __future__ import annotations

import unittest

try:  # pragma: no cover - non-torch CI job skips torch-only tests
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

import client


def _table(rows=512, dim=8, seed=0):
    emb = torch.nn.Embedding(rows, dim, sparse=True)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        emb.weight.copy_(torch.randn(rows, dim, generator=g))
    return emb


def _sparse_grad(param, idx, values):
    return torch.sparse_coo_tensor(idx.unsqueeze(0), values, param.shape)


class EquivalenceTest(unittest.TestCase):
    def test_matches_sparse_adam_step_for_step(self):
        a, b = _table(), _table()
        ref = torch.optim.SparseAdam([a.weight], lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
        mine = client.engram_adam._EngramAdam([b.weight], lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
        gen = torch.Generator().manual_seed(7)
        for _ in range(8):
            idx = torch.randint(0, 512, (40,), generator=gen)
            vals = torch.randn(40, 8, generator=gen) * 0.1
            for opt, param in ((ref, a.weight), (mine, b.weight)):
                param.grad = _sparse_grad(param, idx, values=vals.clone())
                opt.step()
                opt.zero_grad(set_to_none=True)
        self.assertTrue(torch.allclose(a.weight, b.weight, atol=1e-6),
                        (a.weight - b.weight).abs().max().item())

    def test_untouched_rows_never_move(self):
        emb = _table()
        before = emb.weight.clone()
        opt = client.engram_adam._EngramAdam([emb.weight], lr=1e-2)
        idx = torch.tensor([3, 3, 9])
        emb.weight.grad = _sparse_grad(emb.weight, idx, torch.randn(3, 8))
        opt.step()
        moved = (emb.weight - before).abs().sum(1) > 0
        self.assertEqual(moved.nonzero().flatten().tolist(), [3, 9])

    def test_repeated_rows_coalesce_like_sparse_adam(self):
        a, b = _table(), _table()
        ref = torch.optim.SparseAdam([a.weight], lr=1e-2)
        mine = client.engram_adam._EngramAdam([b.weight], lr=1e-2)
        idx = torch.tensor([5, 5, 5, 11])
        vals = torch.randn(4, 8)
        for opt, param in ((ref, a.weight), (mine, b.weight)):
            param.grad = _sparse_grad(param, idx, values=vals.clone())
            opt.step()
        self.assertTrue(torch.allclose(a.weight, b.weight, atol=1e-6))


class FootprintTest(unittest.TestCase):
    def test_state_follows_touched_rows_not_table_size(self):
        rows, dim, touched = 20_000, 16, 128
        emb = _table(rows=rows, dim=dim)
        opt = client.engram_adam._EngramAdam([emb.weight], lr=1e-3)
        idx = torch.arange(touched)
        emb.weight.grad = _sparse_grad(emb.weight, idx, torch.randn(touched, dim))
        opt.step()
        self.assertEqual(opt.n, touched)
        state_bytes = opt.m.numel() * opt.m.element_size() * 2
        dense_bytes = rows * dim * 4 * 2
        self.assertLess(state_bytes, dense_bytes / 10)

    def test_capacity_grows_without_losing_moments(self):
        emb = _table(rows=4096, dim=8)
        opt = client.engram_adam._EngramAdam([emb.weight], lr=1e-3)
        for start in (0, 2000, 4000):
            idx = torch.arange(start, min(start + 100, 4096))
            emb.weight.grad = _sparse_grad(emb.weight, idx, torch.randn(idx.numel(), 8))
            opt.step()
        nonempty = (opt.m[:opt.n].abs().sum(1) > 0).sum().item()
        self.assertEqual(nonempty, opt.n)

    def test_slot_map_survives_a_state_dict(self):
        emb = _table()
        opt = client.engram_adam._EngramAdam([emb.weight], lr=1e-3)
        emb.weight.grad = _sparse_grad(emb.weight, torch.tensor([1, 2, 3]), torch.randn(3, 8))
        opt.step()
        sd = opt.state_dict()
        fresh = client.engram_adam._EngramAdam([_table().weight], lr=1e-3)
        fresh.load_state_dict(sd)
        self.assertEqual(fresh.n, opt.n)
        self.assertEqual(fresh.t, 1)
        # A checkpoint written by the previous SparseAdam build is ignored, not fatal.
        fresh.load_state_dict({"state": {}, "param_groups": []})
        self.assertEqual(fresh.n, opt.n)

    def test_capacity_never_exceeds_table_row_count(self):
        # A 500-step task touches nearly all rows of a non-power-of-two table (227,865).
        # Doubling past p.shape[0] would allocate more memory than dense SparseAdam.
        rows, dim = 1500, 8
        emb = _table(rows=rows, dim=dim)
        opt = client.engram_adam._EngramAdam([emb.weight], lr=1e-3)
        for start in range(0, rows, 300):
            idx = torch.arange(start, min(start + 300, rows))
            emb.weight.grad = _sparse_grad(emb.weight, idx, torch.randn(idx.numel(), dim))
            opt.step()
            self.assertLessEqual(opt.m.shape[0], rows)
            self.assertLessEqual(opt.v.shape[0], rows)
        self.assertEqual(opt.n, rows)
        self.assertEqual(opt.m.shape[0], rows)

    def test_load_state_dict_moves_tensors_to_param_device(self):
        emb = _table(rows=64, dim=8)
        opt = client.engram_adam._EngramAdam([emb.weight], lr=1e-3)
        emb.weight.grad = _sparse_grad(emb.weight, torch.tensor([1, 4]), torch.randn(2, 8))
        opt.step()
        sd = opt.state_dict()
        # Verify load_state_dict calls .to(param.device) on every state tensor
        fresh = client.engram_adam._EngramAdam([_table(rows=64, dim=8).weight], lr=1e-3)
        fresh.load_state_dict(sd)
        self.assertEqual(fresh.slot_of_row.device, fresh.params[0].device)
        self.assertEqual(fresh.m.device, fresh.params[0].device)
        self.assertEqual(fresh.v.device, fresh.params[0].device)


class GuardTest(unittest.TestCase):
    def test_dense_gradient_is_refused(self):
        emb = _table()
        opt = client.engram_adam._EngramAdam([emb.weight], lr=1e-3)
        emb.weight.grad = torch.randn_like(emb.weight)
        with self.assertRaises(RuntimeError):
            opt.step()

    def test_bias_correction_uses_a_global_step(self):
        opt = client.engram_adam._EngramAdam([_table().weight], lr=1e-3)
        self.assertEqual(opt.t, 0)
        emb = opt.params[0]
        emb.grad = _sparse_grad(emb, torch.tensor([0]), torch.ones(1, 8))
        opt.step()
        opt.step()
        self.assertEqual(opt.t, 2)


if __name__ == "__main__":
    unittest.main()
