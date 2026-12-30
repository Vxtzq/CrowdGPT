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
        with mock.patch.multiple(client.config, ENGRAM_ACTIVE=True, ENG_NUM_BUCKETS=16, DIM=4):
            self.engram = client.engram.EngramMemory(device.upper(), torch.device(device))
        with torch.no_grad():
            self.engram.table.weight.fill_(0.1)

    def backward(self, batch, scale=1):
        with mock.patch.multiple(client.config, ENG_NUM_BUCKETS=16, DIM=4):
            memory = self.engram(batch).sum()
        loss = self.first.square() + self.second.to(self.first.device).square() + memory
        (loss * scale).backward()


class UnitCheckpointTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(client.storage, "CHECKPOINT_DIR", directory))
        self.batch = torch.tensor([[1, 2], [3, 4]])

    def unit(self, device="cpu", children=None):
        model = TinyModel(device)
        if device == "mps":
            with mock.patch.object(client.device_state, "train_backend", "MPS"):
                return model, client.adamw._build_optimizers(model, force_mode="adamw32")
        if children is None:
            children = [torch.optim.AdamW([model.first], lr=0.01), torch.optim.AdamW([model.second], lr=0.02)]
        base = client.adamw._MultiOpt(children)
        return model, (base, torch.optim.SparseAdam(model.engram.parameters(), lr=0.03))

    def update(self, model, optimizers, accumulation=1):
        for _ in range(accumulation):
            model.backward(self.batch.to(model.first.device), scale=1 / accumulation)
        for optimizer in optimizers:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    def save(self, checkpoint, model, optimizers, step):
        checkpoint.maybe_save(model, optimizers, micro_step=step, tt=4 * step,
                              loss_sum=5, loss_sq=7, loss_count=step, opt_steps=step)

    def assert_round_trip(self, device, interval, accumulation):
        model, optimizers = self.unit(device)
        with mock.patch.dict(client.os.environ, {"CROWDGPT_UNIT_CHECKPOINT_EVERY": str(interval)}):
            checkpoint = client.unit_checkpoint.UnitCheckpoint.from_env("task")
        for step in range(accumulation, interval + accumulation, accumulation):
            self.update(model, optimizers, accumulation)
            self.save(checkpoint, model, optimizers, step)
            self.assertEqual(checkpoint.path.exists(), step >= interval)

        fresh, restored = self.unit(device)
        resumed = client.unit_checkpoint.UnitCheckpoint("task", interval)
        self.assertEqual(resumed.load(fresh, restored), {
            "micro_step": step, "tokens": 4 * step, "loss_sum": 5, "loss_sq": 7,
            "loss_count": step, "opt_steps": step,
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

    def test_changed_optimizer_layout_is_rejected_before_any_restore(self):
        # Each resume builds a real optimizer that differs from the saved one,
        # or reads a file that lost one optimizer state.
        same = lambda m: [torch.optim.AdamW([m.first]), torch.optim.AdamW([m.second])]
        resumes = {
            "count": (lambda m: [torch.optim.AdamW([m.first, m.second])], "now [('AdamW', 2)]", False),
            "type": (lambda m: [torch.optim.AdamW([m.first]), torch.optim.SGD([m.second], lr=0.1)], "('SGD', 1)", False),
            "shape": (lambda m: [torch.optim.AdamW([m.first]), torch.optim.AdamW([torch.nn.Parameter(torch.zeros(3))])],
                      "optimizer layout changed", False),
            "missing state": (same, "optimizer state for 1 of 2 optimizers", True),
        }
        source, optimizers = self.unit()
        self.update(source, optimizers)
        checkpoint = client.unit_checkpoint.UnitCheckpoint("invalid", 1)
        for step, (defect, (children, message, drop_state)) in enumerate(resumes.items(), start=1):
            with self.subTest(defect=defect):
                self.save(checkpoint, source, optimizers, step)
                if drop_state:
                    payload = torch.load(checkpoint.path, weights_only=True)
                    payload["optim_base"]["optimizers"].pop()
                    torch.save(payload, checkpoint.path)
                model = TinyModel()
                fresh = (client.adamw._MultiOpt(children(model)), torch.optim.SparseAdam(model.engram.parameters()))
                with self.assertLogs(client.log, level="WARNING") as logs:
                    self.assertIsNone(checkpoint.load(model, fresh))
                self.assertIn(message, logs.output[0])
                self.assertFalse(checkpoint.path.exists())
                torch.testing.assert_close(model.state_dict(), TinyModel().state_dict())
                self.assertFalse(any(opt.state for opt in (*fresh[0].opts, fresh[1])))

    def test_error_during_application_clears_checkpoint_and_exits(self):
        model, optimizers = self.unit()
        checkpoint = client.unit_checkpoint.UnitCheckpoint("apply-error", 1)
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
        checkpoint = client.unit_checkpoint.UnitCheckpoint("plain", 1)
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

    def test_interval_controls_saves_and_disabled_load_ignores_file(self):
        model, optimizers = self.unit()
        for every, expected in ((0, [None] * 5), (2, [None, 2, 2, 4, 4])):
            with self.subTest(every=every):
                checkpoint = client.unit_checkpoint.UnitCheckpoint(f"every-{every}", every)
                saved = []
                for step in range(1, 6):
                    self.save(checkpoint, model, optimizers, step)
                    exists = checkpoint.path.exists()
                    saved.append(torch.load(checkpoint.path, weights_only=True)["counters"]["micro_step"] if exists else None)
                self.assertEqual(saved, expected)

        self.save(client.unit_checkpoint.UnitCheckpoint("disabled", 1), model, optimizers, 1)
        disabled = client.unit_checkpoint.UnitCheckpoint("disabled", 0)
        self.assertIsNone(disabled.load(model, optimizers))
        self.assertTrue(disabled.path.exists())

    def test_resume_does_not_save_again_until_a_full_interval_passed(self):
        model, optimizers = self.unit()
        self.save(client.unit_checkpoint.UnitCheckpoint("resume", 4), model, optimizers, 8)
        resumed = client.unit_checkpoint.UnitCheckpoint("resume", 4)
        fresh, restored = self.unit()
        self.assertEqual(resumed.load(fresh, restored)["micro_step"], 8)
        with mock.patch.object(client.unit_checkpoint.torch, "save") as save:
            self.save(resumed, fresh, restored, 9)
            save.assert_not_called()
            self.save(resumed, fresh, restored, 12)
            save.assert_called_once()

    def test_clear_reports_a_failed_delete_and_ignores_a_missing_file(self):
        checkpoint = client.unit_checkpoint.UnitCheckpoint("locked", 1)
        with self.assertNoLogs(client.log, level="WARNING"):
            checkpoint.clear()
        with mock.patch.object(Path, "unlink", side_effect=PermissionError("locked")):
            with self.assertLogs(client.log, level="WARNING") as logs:
                checkpoint.clear()
        self.assertIn("Could not delete unit checkpoint", logs.output[0])
