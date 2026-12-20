"""The weights kept in RAM must come out the same on every processor and on every run.

Two things used to change the last bits. torch.sqrt on the CPU goes through MKL, which is off by
one bit on AMD processors, and the engram's backward added from several threads in any order.

    python -m unittest tests.test_client.training.test_same_result_in_ram -v
"""

import unittest
from unittest import mock

try:  # pragma: no cover - non-torch CI job skips torch-only tests
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

import client

CPU = torch.device("cpu")


class EngramStepTest(unittest.TestCase):
    def test_square_roots_are_rounded_correctly(self):
        gen = torch.Generator().manual_seed(3)
        table = torch.nn.Parameter(torch.randn(256, 64, generator=gen) * 0.02)
        want, m, v = table.detach().clone(), torch.zeros(256, 64), torch.zeros(256, 64)
        opt = client.engram_adam._EngramAdam([table], lr=1e-3)
        for t in range(1, 5):
            g = torch.randn(256, 64, generator=gen) * 1e-3
            table.grad = torch.sparse_coo_tensor(torch.arange(256)[None], g, table.shape)
            opt.step()
            m.mul_(0.9).add_(g, alpha=1.0 - 0.9)
            v.mul_(0.999).addcmul_(g, g, value=1.0 - 0.999)
            # A float32 square root taken in float64 and rounded once is always the right one.
            root = (v / (1.0 - 0.999**t)).double().sqrt().float()
            want -= (m / root.add_(1e-8)) * (1e-3 / (1.0 - 0.9**t))
        self.assertTrue(torch.equal(table.detach(), want))


class EngramBackwardTest(unittest.TestCase):
    def test_repeated_rows_add_up_the_same_every_time(self):
        with mock.patch.multiple(client.config, ENGRAM_ACTIVE=True, ENG_NUM_BUCKETS=4096, DIM=64):
            engram = client.engram.EngramMemory("CPU", CPU, table_device="cpu")
            gen = torch.Generator().manual_seed(4)
            idx = torch.randint(0, 20, (2, 2048), generator=gen)  # about ten positions per row
            push = torch.randn(2, 2048, 64, generator=gen)

            def grad():
                engram.table.weight.grad = None
                engram(idx).backward(push)
                return engram.table.weight.grad.coalesce().values().clone()

            before = torch.are_deterministic_algorithms_enabled()
            self.addCleanup(torch.use_deterministic_algorithms, before)
            torch.use_deterministic_algorithms(True)
            want = grad()
            torch.use_deterministic_algorithms(False)
            self.assertEqual([torch.equal(grad(), want) for _ in range(10)], [True] * 10)


class RamAdamWTest(unittest.TestCase):
    def _steps(self, opt, param, turn=lambda g: g):
        gen = torch.Generator().manual_seed(5)
        for _ in range(4):
            param.grad = turn(torch.randn(64, 48, generator=gen))
            opt.step()
        return param.detach()

    def _param(self):
        return torch.nn.Parameter(torch.randn(64, 48, generator=torch.Generator().manual_seed(6)))

    def test_same_update_as_adamw(self):
        a, b = self._param(), self._param()
        kw = dict(lr=1e-2, betas=(0.9, 0.95), weight_decay=0.01)
        torch.testing.assert_close(
            self._steps(client.offload_adamw._ram_adamw([a], **kw), a),
            self._steps(torch.optim.AdamW([b], **kw), b),
            rtol=1e-5,
            atol=1e-6,
        )

    def test_a_gradient_stored_in_another_order_is_not_misread(self):
        a, b = self._param(), self._param()
        turned = self._steps(client.offload_adamw._ram_adamw([a], lr=1e-2), a, lambda g: g.t().contiguous().t())
        self.assertTrue(torch.equal(turned, self._steps(client.offload_adamw._ram_adamw([b], lr=1e-2), b)))

    def test_falls_back_when_pytorch_has_no_fused_adamw_for_the_cpu(self):
        real = torch.optim.AdamW

        def old(params, fused=None, **kw):
            opt = real(params, fused=fused, **kw)  # fills the caller's groups in, as PyTorch does
            if fused:
                raise RuntimeError("`fused=True` requires all the params to be on a GPU")
            return opt

        p = self._param()
        with mock.patch.object(torch.optim, "AdamW", old):
            opt = client.offload_adamw._ram_adamw([{"params": [p], "weight_decay": 0.0}], lr=1e-2)
        self.assertFalse(opt.param_groups[0]["fused"])
        self._steps(opt, p)

    def test_the_client_uses_it_for_weights_in_ram(self):
        model = torch.nn.Module()
        model.engram, model.layer = torch.nn.Embedding(4, 4, sparse=True), torch.nn.Linear(4, 4)
        dense, _ = client.adamw._build_optimizers(model, 1e-3, force_mode="adamw32")
        self.assertEqual([type(o) for o in dense.opts], [torch.optim.AdamW])  # checkpoints record the type
        self.assertTrue(all(g["fused"] for g in dense.opts[0].param_groups))
        self.assertTrue(
            client.offload_adamw._OffloadAdamW([torch.nn.Parameter(torch.zeros(2, 2))]).opt.param_groups[0]["fused"]
        )


if __name__ == "__main__":
    unittest.main()
