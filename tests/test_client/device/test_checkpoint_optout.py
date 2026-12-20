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

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402

BS, SL = 2, 2048          # the cohort batch and sequence every pool trains at


def decide(budget_gb, *, is_cpu=False, gpu_layers=None, head_on_gpu=True, engram_on_gpu=False, u8=True):
    layers = client.config.N_LAYERS if gpu_layers is None else gpu_layers
    with mock.patch.dict(client.device_state.memory_config, {"ram_gb": budget_gb}):
        return client.memory_estimate._initial_use_ckpt(is_cpu, layers, head_on_gpu, engram_on_gpu, BS, SL, u8)


def decide_loss(budget_gb, *, is_cpu=False, gpu_layers=None, head_on_gpu=True, engram_on_gpu=False, u8=False):
    layers = client.config.N_LAYERS if gpu_layers is None else gpu_layers
    with mock.patch.dict(client.device_state.memory_config, {"ram_gb": budget_gb}):
        return client.memory_estimate._initial_use_loss_ckpt(is_cpu, layers, head_on_gpu, engram_on_gpu, BS, SL, u8)


class InitialCheckpointingTest(unittest.TestCase):
    def test_large_cards_train_without_recompute(self):
        # 24.0 (was 21.0): the estimate now counts the tied head's gradient copies, so block opt-out
        # flips at ~21.9 GB off ROCm (~22.8 GB on ROCm, which also counts fragmentation; the old code
        # flipped at ~19.3). 29.9 is a 32 GB card. A 24 GB card's ~21-22 GB budget sits at the flip
        # point: an unmeasured follow-up.
        self.assertFalse(decide(24.0))
        self.assertFalse(decide(29.9))

    def test_small_cards_keep_checkpointing(self):
        # 9.07 GB is the budget a real RTX 5070 (12 GB) client logged; 13.5 a 16 GB card.
        self.assertTrue(decide(9.07))
        self.assertTrue(decide(13.5))

    def test_only_a_fully_resident_model_is_a_candidate(self):
        self.assertTrue(decide(80.0, is_cpu=True))
        self.assertTrue(decide(80.0, gpu_layers=client.config.N_LAYERS - 4))
        self.assertTrue(decide(80.0, head_on_gpu=False))
        # an engram table on the GPU spends the same spare VRAM; never stack the two
        self.assertTrue(decide(80.0, engram_on_gpu=True))

    def test_bad_budget_keeps_checkpointing(self):
        self.assertTrue(decide("unknown"))


class LossCheckpointingTest(unittest.TestCase):
    """The loss head is the most expensive recompute; it follows the same memory signal."""

    class _FakeModel:
        def __init__(self, use_ckpt):
            self.use_ckpt = use_ckpt

        def head_weight(self, dtype=None):
            return torch.zeros(4, 8)

        def forward_features(self, x, use_chunked=True, use_ckpt=True, stream_dtype=None, head_w=None):
            return torch.zeros(x.shape[0], x.shape[1], 8)

    def _run(self, use_ckpt, loss_chunk=4, sl=8):
        ckpt_calls, ce_calls, fused_calls = [], [], []

        def fake_ckpt(fn, *a, **k):
            ckpt_calls.append(fn)
            return fn(*a)   # checkpoint consumes its own kwargs before calling fn

        def fake_ce(xs, w, ys, pos_step=64):
            ce_calls.append(pos_step)
            return torch.zeros((), requires_grad=True)

        def fake_fused(xe, w, y, chunk):
            fused_calls.append(chunk)
            return torch.zeros((), requires_grad=True)

        m = self._FakeModel(use_ckpt)
        x = torch.zeros(1, sl, dtype=torch.long)
        with mock.patch.object(client.cross_entropy, "checkpoint", fake_ckpt, create=True), \
             mock.patch.object(client.cross_entropy, "_chunk_ce", fake_ce), \
             mock.patch.object(client.cross_entropy, "_fused_head_loss", fake_fused):
            client.cross_entropy._fwl(m, x, x, sl, False, None, loss_chunk=loss_chunk)
        return ckpt_calls, ce_calls, fused_calls

    def test_loss_chunks_are_not_checkpointed_when_the_model_is_not(self):
        ckpt_calls, ce_calls, fused_calls = self._run(use_ckpt=False)
        self.assertEqual(ckpt_calls, [])
        self.assertEqual(fused_calls, [])
        # With memory to spare, a chunk is projected in one piece instead of 64 positions at a time.
        self.assertTrue(ce_calls and all(p == 4 for p in ce_calls))

    def test_tight_memory_uses_the_fused_head_instead_of_a_recompute(self):
        # The fused head computes its gradients in forward: one projection per chunk
        # and one chunk of logits live. M1 Max, bs 2, seq 2048: 979 ms / 2.99 GiB
        # against 1160 ms / 3.83 GiB for checkpointed chunks.
        ckpt_calls, ce_calls, fused_calls = self._run(use_ckpt=True)
        self.assertEqual(ckpt_calls, [])
        self.assertEqual(ce_calls, [])
        self.assertEqual(fused_calls, [4])

    def test_decoupled_loss_head_skips_recompute_while_blocks_stay_checkpointed(self):
        # Blocks stay checkpointed (fp32 AdamW, u8=False) while the loss-head recompute is skipped.
        # 19.0 (was 17.0): the estimate now counts the tied head's gradient copies, so off ROCm the loss
        # opt-out flips at ~17.05 GB for fp32 or unknown precision and ~16.2 GB for bf16 (on ROCm ~17.9
        # for both, with fragmentation; the old code flipped at ~14.5). Block opt-out stays off below
        # ~25.6 GB. A 24 GB Mac's 17.0 budget now keeps the loss checkpointed for fp32 tasks and still
        # skips it for bf16: an unmeasured follow-up. 23.0 is still a 32 GB Mac.
        self.assertTrue(decide(19.0, u8=False))
        self.assertFalse(decide_loss(19.0, u8=False))
        self.assertTrue(decide(23.0, u8=False))
        self.assertFalse(decide_loss(23.0, u8=False))
        # 9.07 GB / 12.5 GB budgets (12 GB and 16 GB cards) stay fully checkpointed.
        self.assertTrue(decide_loss(9.07, u8=False))
        self.assertTrue(decide_loss(12.5, u8=False))
        # Non-resident / CPU / engram-on-GPU / bad budget keep loss checkpointing on.
        self.assertTrue(decide_loss(80.0, is_cpu=True))
        self.assertTrue(decide_loss(80.0, gpu_layers=client.config.N_LAYERS - 1))
        self.assertTrue(decide_loss(80.0, head_on_gpu=False))
        self.assertTrue(decide_loss(80.0, engram_on_gpu=True))
        self.assertTrue(decide_loss("unknown"))

        ckpt_calls, ce_calls, block_ckpts = [], [], []
        m = self._FakeModel(use_ckpt=True)
        m.use_loss_ckpt = False
        orig_ff = m.forward_features

        def track_ff(x, use_chunked=True, use_ckpt=True, stream_dtype=None, head_w=None):
            block_ckpts.append(use_ckpt)
            return orig_ff(x, use_chunked=use_chunked, use_ckpt=use_ckpt, stream_dtype=stream_dtype, head_w=head_w)

        m.forward_features = track_ff
        x = torch.zeros(1, 8, dtype=torch.long)
        with mock.patch.object(client.cross_entropy, "checkpoint", lambda fn, *a, **k: (ckpt_calls.append(fn), fn(*a))[1], create=True), \
             mock.patch.object(client.cross_entropy, "_fused_head_loss", lambda *a: self.fail("fused head with memory to spare")), \
             mock.patch.object(client.cross_entropy, "_chunk_ce", lambda xs, w, ys, pos_step=64: (ce_calls.append(pos_step), torch.zeros((), requires_grad=True))[1]):
            client.cross_entropy._fwl(m, x, x, 8, False, None, loss_chunk=4)
        self.assertEqual(block_ckpts, [True])
        self.assertEqual(ckpt_calls, [])
        self.assertEqual(ce_calls, [4, 4])


class WiringTest(unittest.TestCase):
    def test_model_takes_its_default_from_the_planner(self):
        # The regression: SotaGPT never assigned use_ckpt, so `_fwl` always fell back to True.
        src = inspect.getsource(client.transformer.SotaGPT.__init__)
        self.assertIn("self.use_ckpt = memory_estimate._initial_use_ckpt(", src)
        self.assertIn("[VRAM] activation checkpointing off", src)   # visible in the client log

    def test_forward_reads_the_model_flag(self):
        src = inspect.getsource(client.cross_entropy._fwl)
        self.assertIn("ckpt = bool(getattr(m, 'use_ckpt', True))", src)
        self.assertIn("use_ckpt=ckpt", src)

    def test_oom_ladder_still_turns_checkpointing_back_on_first(self):
        src = inspect.getsource(client.trainstep._train_step_safe)
        self.assertLess(src.index("model.use_ckpt = True"), src.index("for p in model.parameters(): p.grad = None"))
        self.assertLess(src.index("model.use_loss_ckpt = True"), src.index("for p in model.parameters(): p.grad = None"))


if __name__ == "__main__":
    unittest.main()
