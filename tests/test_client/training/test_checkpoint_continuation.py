"""Unit-checkpoint continuation through the REAL optimizer builder (CPU, FP32 AdamW + SparseAdam).

test_unit_checkpoint builds its CPU optimizers by hand; only its MPS-gated case uses
_build_optimizers. This test builds them with _build_optimizers(force_mode="adamw32") on CPU,
characterizes the result (one AdamW child in registration order with the client's hyperparameters,
SparseAdam over the Engram table), then checks that the step after a UnitCheckpoint reload is
bitwise identical to the uninterrupted step: every model tensor and every optimizer state entry.

    python -m unittest discover -s tests -p test_checkpoint_continuation.py -v
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest(f"needs torch: {exc}")

import client

ACCUM = 2  # micro-batches per optimizer step (gradient accumulation)
CKPT_EVERY = 4  # save after two optimizer steps at accumulation 2
LR = 1e-4  # client default base lr
BATCHES = [torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6], [7, 8]])]


class TinyModel(torch.nn.Module):
    """Two same-shape named parameters with different gradients + a tiny Engram."""

    def __init__(self):
        super().__init__()
        gen = torch.Generator().manual_seed(20261204)
        self.alpha = torch.nn.Parameter(torch.randn(8, generator=gen))
        self.beta = torch.nn.Parameter(torch.randn(8, generator=gen) + 3.0)
        self.engram = client.engram.EngramMemory("CPU", torch.device("cpu"), table_device="cpu")
        with torch.no_grad():
            rows = torch.arange(64, dtype=torch.float32).view(16, 4)
            self.engram.table.weight.copy_((rows - 32.0) / 32.0)

    def backward(self, batch, scale=1):
        coeffs = torch.linspace(-1.0, 1.0, 8)  # distinct per-coordinate gradients
        base = (self.alpha * coeffs).square().sum() + (self.beta * coeffs.flip(0)).square().sum()
        loss = base + self.engram(batch).sum()
        (loss * scale).backward()


def _children(opt):
    return opt.opts if isinstance(opt, client.adamw._MultiOpt) else [opt]


def named_optimizer_state(model, optimizers):
    """Per-parameter-name snapshot of every optimizer state entry (moments, step)."""
    by_id = {id(p): n for n, p in model.named_parameters()}
    out = {}
    for opt in optimizers:
        for child in _children(opt):
            if isinstance(child, client.engram_adam._EngramAdam):
                # Since 4.19 the engram table has its own Adam, with one compact state for all its parameters.
                st = child.state_dict()
                for p in child.params:
                    out[by_id[id(p)]] = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
                continue
            for group in child.param_groups:
                for p in group["params"]:
                    st = child.state.get(p) or {}
                    out[by_id[id(p)]] = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
    return out


def group_hyperparams(optimizers):
    out = []
    for opt in optimizers:
        for child in _children(opt):
            if isinstance(child, client.engram_adam._EngramAdam):
                out.append({"lr": child.lr, "betas": tuple(child.betas), "eps": child.eps})
            else:
                out.extend({k: v for k, v in group.items() if k != "params"} for group in child.param_groups)
    return out


class CheckpointContinuation(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(client.storage, "CHECKPOINT_DIR", directory))
        # a CPU run; Engram knobs are module globals read by EngramMemory.__init__/forward
        self.enterContext(mock.patch.multiple(client.device_state, train_backend="CPU"))
        self.enterContext(mock.patch.multiple(client.config, ENGRAM_ACTIVE=True, ENG_NUM_BUCKETS=16, DIM=4))

    def new_unit(self):
        model = TinyModel()
        return model, client.adamw._build_optimizers(model, lr=LR, force_mode="adamw32")

    @staticmethod
    def optimizer_step(model, optimizers, step_index):
        for j in range(ACCUM):
            model.backward(BATCHES[(step_index + j) % len(BATCHES)], scale=1.0 / ACCUM)
        for opt in optimizers:
            opt.step()
            opt.zero_grad(set_to_none=True)

    def test_builder_makes_one_fp32_adamw_in_registration_order_and_engram_adam(self):
        model, (ob, oe) = self.new_unit()
        names = [n for n, _ in model.named_parameters() if not n.startswith("engram.")]
        params = [p for n, p in model.named_parameters() if not n.startswith("engram.")]
        self.assertEqual(names, ["alpha", "beta"])
        self.assertIsInstance(ob, client.adamw._MultiOpt)
        self.assertEqual(len(ob.opts), 1, "expected one CPU device group")
        child = ob.opts[0]
        self.assertIs(type(child), torch.optim.AdamW)
        got = child.param_groups[0]["params"]
        self.assertEqual(len(got), len(params))
        self.assertTrue(all(p is q for p, q in zip(got, params)), "base parameters not in registration order")
        group = child.param_groups[0]
        self.assertEqual(group["lr"], LR)
        self.assertEqual(tuple(group["betas"]), (0.9, 0.95))
        # alpha and beta are 1-D, so since 4.16 they sit in the no-decay group (#222);
        # test_training_fixes covers the split itself.
        self.assertEqual(group["weight_decay"], 0.0)
        self.assertEqual((params[0].dtype, params[0].device.type), (torch.float32, "cpu"))
        # 4.19 replaced SparseAdam with _EngramAdam (moments only for the rows a task touches)
        self.assertIsInstance(oe, client.engram_adam._EngramAdam)
        engram_params = list(model.engram.parameters())
        self.assertEqual(len(oe.params), len(engram_params))
        self.assertTrue(all(p is q for p, q in zip(oe.params, engram_params)))
        # the two same-shape parameters receive different gradients, so a swap would show
        model.backward(BATCHES[0])
        self.assertEqual(model.alpha.grad.shape, model.beta.grad.shape)
        self.assertFalse(torch.equal(model.alpha.grad, model.beta.grad))

    def test_reloaded_step_is_bitwise_equal_to_uninterrupted_step(self):
        model, (ob, oe) = self.new_unit()
        checkpoint = client.unit_checkpoint.UnitCheckpoint("continuation", CKPT_EVERY)
        self.optimizer_step(model, (ob, oe), 0)
        self.optimizer_step(model, (ob, oe), 1)
        micro_steps = ACCUM * 2
        tokens = BATCHES[0].numel() * micro_steps
        checkpoint.maybe_save(
            model,
            (ob, oe),
            micro_step=micro_steps,
            tt=tokens,
            loss_sum=5.0,
            loss_sq=7.0,
            loss_count=micro_steps,
            opt_steps=2,
        )
        self.assertTrue(checkpoint.path.exists(), "unit checkpoint was not written")
        self.optimizer_step(model, (ob, oe), 2)  # step 3, uninterrupted

        fresh, (ob2, oe2) = self.new_unit()
        counters = client.unit_checkpoint.UnitCheckpoint("continuation", CKPT_EVERY).load(fresh, (ob2, oe2))
        self.assertEqual(
            counters,
            {
                "micro_step": micro_steps,
                "tokens": tokens,
                "loss_sum": 5.0,
                "loss_sq": 7.0,
                "loss_count": micro_steps,
                "opt_steps": 2,
            },
        )
        self.optimizer_step(fresh, (ob2, oe2), 2)  # step 3, reloaded

        a, b = model.state_dict(), fresh.state_dict()
        self.assertEqual(set(a), set(b))
        for k in a:
            self.assertTrue(torch.equal(a[k], b[k]), f"model tensor {k} differs after continuation")
        sa, sb = named_optimizer_state(model, (ob, oe)), named_optimizer_state(fresh, (ob2, oe2))
        self.assertEqual(set(sa), {"alpha", "beta", "engram.table.weight"})
        self.assertEqual(set(sa), set(sb))
        for name in sa:
            self.assertEqual(set(sa[name]), set(sb[name]), name)
            for k, va in sa[name].items():
                vb = sb[name][k]
                if isinstance(va, torch.Tensor):
                    self.assertTrue(torch.equal(va, vb), f"optimizer state {name}.{k} differs")
                else:
                    self.assertEqual(va, vb, f"optimizer state {name}.{k} differs")
        self.assertEqual(group_hyperparams((ob, oe)), group_hyperparams((ob2, oe2)))


if __name__ == "__main__":
    unittest.main()
