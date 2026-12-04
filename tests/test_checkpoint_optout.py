"""Activation checkpointing follows the VRAM planner again (efa77ee, lost in merge a459833).

Run:  PYTHONPATH=tests python -m unittest test_checkpoint_optout -v
"""
import inspect
import sys
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import torch  # noqa: F401
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import client  # noqa: E402

BS, SL = 2, 2048          # the cohort batch and sequence every pool trains at


def decide(budget_gb, *, is_cpu=False, gpu_layers=None, head_on_gpu=True, engram_on_gpu=False, u8=True):
    layers = client.N_LAYERS if gpu_layers is None else gpu_layers
    with mock.patch.dict(client.memory_config, {"ram_gb": budget_gb}):
        return client._initial_use_ckpt(is_cpu, layers, head_on_gpu, engram_on_gpu, BS, SL, u8)


class InitialCheckpointingTest(unittest.TestCase):
    def test_large_cards_train_without_recompute(self):
        # ~21 GB is what a 24 GB card leaves after the client's 1.5 GB margins; 29.9 a 32 GB card.
        self.assertFalse(decide(21.0))
        self.assertFalse(decide(29.9))

    def test_small_cards_keep_checkpointing(self):
        # 9.07 GB is the budget a real RTX 5070 (12 GB) client logged; 13.5 a 16 GB card.
        self.assertTrue(decide(9.07))
        self.assertTrue(decide(13.5))

    def test_only_a_fully_resident_model_is_a_candidate(self):
        self.assertTrue(decide(80.0, is_cpu=True))
        self.assertTrue(decide(80.0, gpu_layers=client.N_LAYERS - 4))
        self.assertTrue(decide(80.0, head_on_gpu=False))
        # an engram table on the GPU spends the same spare VRAM; never stack the two
        self.assertTrue(decide(80.0, engram_on_gpu=True))

    def test_bad_budget_keeps_checkpointing(self):
        self.assertTrue(decide("unknown"))


class WiringTest(unittest.TestCase):
    def test_model_takes_its_default_from_the_planner(self):
        # The regression: SotaGPT never assigned use_ckpt, so `_fwl` always fell back to True.
        src = inspect.getsource(client.SotaGPT.__init__)
        self.assertIn("self.use_ckpt = _initial_use_ckpt(", src)
        self.assertIn("[VRAM] activation checkpointing off", src)   # visible in the client log

    def test_forward_reads_the_model_flag(self):
        self.assertIn("use_ckpt=bool(getattr(m, 'use_ckpt', True))", inspect.getsource(client._fwl))

    def test_oom_ladder_still_turns_checkpointing_back_on_first(self):
        src = inspect.getsource(client._train_step_safe)
        self.assertLess(src.index("model.use_ckpt = True"), src.index("for p in model.parameters(): p.grad = None"))


if __name__ == "__main__":
    unittest.main()
