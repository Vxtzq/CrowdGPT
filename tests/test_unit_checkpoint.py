"""Unit checkpoint save and resume tests with real optimizer state."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest(f"needs torch: {exc}")

import client


class TinyModel(torch.nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.first = torch.nn.Parameter(torch.tensor(1.0, device=device))
        self.second = torch.nn.Parameter(torch.tensor(2.0))
        with mock.patch.multiple(client, ENGRAM_ACTIVE=True, ENG_NUM_BUCKETS=16, DIM=4):
            self.engram = client.EngramMemory(device.upper(), torch.device(device))
        with torch.no_grad():
            self.engram.table.weight.fill_(0.1)

    def backward(self, batch, scale=1):
        with mock.patch.multiple(client, ENG_NUM_BUCKETS=16, DIM=4):
            memory = self.engram(batch).sum()
        loss = self.first.square() + self.second.to(self.first.device).square() + memory
        (loss * scale).backward()


class UnitCheckpointTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(client, "CHECKPOINT_DIR", directory))
        self.batch = torch.tensor([[1, 2], [3, 4]])

    def unit(self, device="cpu", named=False):
        model = TinyModel(device)
        if device == "mps":
            with mock.patch.object(client, "train_backend", "MPS"):
                return model, client._build_optimizers(model, force_mode="adamw32")
        first = torch.optim.AdamW([model.first], lr=0.01)
        second = torch.optim.AdamW([model.second], lr=0.02)
        options = {"parameter_names": {p: name for name, p in model.named_parameters()}} if named else {}
        base = client._MultiOpt([first, second], **options)
        return model, (base, torch.optim.SparseAdam(model.engram.parameters(), lr=0.03))

    def update(self, model, optimizers, accumulation=1):
        for _ in range(accumulation):
            model.backward(self.batch.to(model.first.device), scale=1 / accumulation)
        for optimizer in optimizers:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    def save(self, checkpoint, model, optimizers, step):
        checkpoint.maybe_save(model, optimizers, micro_step=step, tt=4 * step,
                              loss_sum=5, loss_sq=7, loss_count=step)

    def assert_round_trip(self, device, interval, accumulation):
        model, optimizers = self.unit(device)
        with mock.patch.dict(client.os.environ, {"CROWDGPT_UNIT_CHECKPOINT_EVERY": str(interval)}):
            checkpoint = client.UnitCheckpoint.from_env("task")
        for step in range(accumulation, interval + accumulation, accumulation):
            self.update(model, optimizers, accumulation)
            self.save(checkpoint, model, optimizers, step)
            self.assertEqual(checkpoint.path.exists(), step >= interval)

        fresh, restored = self.unit(device)
        resumed = client.UnitCheckpoint("task", interval)
        self.assertEqual(resumed.load(fresh, restored), {
            "micro_step": step, "tokens": 4 * step, "loss_sum": 5, "loss_sq": 7,
            "loss_count": step,
        })
        self.assertEqual(len(restored[0].opts), 2)
        children = (*optimizers[0].opts, optimizers[1])
        restored_children = (*restored[0].opts, restored[1])
        for expected, actual in zip(children, restored_children):
            torch.testing.assert_close(actual.state_dict(), expected.state_dict())
        self.update(model, optimizers, accumulation)
        self.update(fresh, restored, accumulation)
        torch.testing.assert_close(fresh.state_dict(), model.state_dict())

    def test_cpu_checkpoint_restores_both_base_optimizers_and_engram(self):
        self.assert_round_trip("cpu", interval=2, accumulation=1)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs an MPS device")
    def test_mps_checkpoint_with_engram_and_accumulation(self):
        self.assert_round_trip("mps", interval=25, accumulation=8)

    def test_incompatible_state_is_rejected_before_any_restore(self):
        source, optimizers = self.unit(named=True)
        self.update(source, optimizers)
        checkpoint = client.UnitCheckpoint("invalid", 1)
        for step, defect in enumerate(("count", "order", "type", "shape", "groups", "missing state"), start=1):
            with self.subTest(defect=defect):
                self.save(checkpoint, source, optimizers, step)
                payload = torch.load(checkpoint.path, weights_only=True)
                entries = payload["optim_base"]["optimizers"]
                if defect == "count":
                    entries.pop()
                elif defect == "order":
                    entries.reverse()
                elif defect == "type":
                    entries[1]["layout"] = ("other.optimizer", "SGD", entries[1]["layout"][2])
                elif defect == "shape":
                    kind, name, _ = entries[1]["layout"]
                    entries[1]["layout"] = (kind, name, ((('second', (3,), 'torch.float32', 'cpu'),),))
                elif defect == "groups":
                    entries[1]["state"]["param_groups"].clear()
                else:
                    del entries[1]["state"]["state"]
                torch.save(payload, checkpoint.path)

                model, fresh = self.unit(named=True)
                with self.assertRaises(ValueError):
                    fresh[0].load_state_dict(payload["optim_base"])
                with self.assertLogs(client.log, level="WARNING"):
                    self.assertIsNone(checkpoint.load(model, fresh))
                self.assertFalse(checkpoint.path.exists())
                expected, _ = self.unit(named=True)
                torch.testing.assert_close(model.state_dict(), expected.state_dict())
                self.assertFalse(any(opt.state for opt in (*fresh[0].opts, fresh[1])))

    def test_error_during_application_clears_checkpoint_and_exits(self):
        model, optimizers = self.unit()
        checkpoint = client.UnitCheckpoint("apply-error", 1)
        self.save(checkpoint, model, optimizers, 1)
        fresh, restored = self.unit()
        with mock.patch.object(restored[1], "load_state_dict", side_effect=RuntimeError("device error")):
            with self.assertRaisesRegex(RuntimeError, "device error"):
                checkpoint.load(fresh, restored)
        self.assertFalse(checkpoint.path.exists())

    def test_plain_optimizer_format_and_atomic_replacement(self):
        model, (_, engram) = self.unit()
        base = torch.optim.AdamW([model.first, model.second], lr=0.01)
        optimizers = (base, engram)
        self.update(model, optimizers)
        checkpoint = client.UnitCheckpoint("plain", 1)
        self.save(checkpoint, model, optimizers, 1)
        original = checkpoint.path.read_bytes()
        payload = torch.load(checkpoint.path, weights_only=True)
        self.assertEqual(payload["schema"], "ng-unit-1")
        torch.testing.assert_close(payload["optim_base"], base.state_dict())
        with mock.patch.object(client.os, "replace", side_effect=OSError("replacement failed")):
            with self.assertLogs(client.log, level="WARNING"):
                self.save(checkpoint, model, optimizers, 2)
        self.assertEqual(checkpoint.path.read_bytes(), original)
        self.assertFalse(checkpoint.path.with_suffix(".tmp").exists())

        fresh, (_, new_engram) = self.unit()
        restored = (torch.optim.AdamW([fresh.first, fresh.second]), new_engram)
        self.assertEqual(checkpoint.load(fresh, restored)["micro_step"], 1)
        torch.testing.assert_close(restored[0].state_dict(), base.state_dict())
        torch.testing.assert_close(fresh.state_dict(), model.state_dict())

    def test_unset_interval_disables_checkpointing(self):
        model, optimizers = self.unit()
        with mock.patch.dict(client.os.environ, clear=True):
            checkpoint = client.UnitCheckpoint.from_env("disabled")
        self.save(checkpoint, model, optimizers, 25)
        self.assertFalse(checkpoint.path.exists())
        self.assertIsNone(checkpoint.load(model, optimizers))
