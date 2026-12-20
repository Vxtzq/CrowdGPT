"""The VRAM estimate counts the head-weight gradient copies a micro-step keeps live.

Standard library only: the client is imported through the torch/numpy/requests stubs (tests/support/stub_client.py).
The estimate is checked against peaks measured on real cards, one row per GPU architecture in
MEASUREMENTS (pool task at bs 2, seq 2048, adamw32; act_bytes -> (peak allocated GB, reserved GB)).
The first row is a 16 GB gfx1201 (RX 9070-class, torch 2.14.1+rocm7.2) with the allocator the client
sets on ROCm (expandable segments off), steady state from the second optimizer step: fp32 12.70 / 13.95
and bf16 12.19 / 14.39, both above a 13.79 GB budget while the estimate before this fix said 11.55 GB.

Adding a row is how a new card's measurement gets recorded: run tests/test_client/device/test_local_gpu_estimate.py on
that card (CROWDGPT_GPU_TESTS=1), which prints a ready-to-paste row, and add it to MEASUREMENTS.

    python -m pytest tests/test_client/device/test_head_grad_estimate.py
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import unittest
from unittest import mock

from support import stub_client as base

client = base.client
GiB = 1024 ** 3
SL = 2048
# arch -> {"card": description, "backend": train_backend,
#          act_bytes: (peak allocated GB, peak reserved GB) at bs 2, seq 2048}
MEASUREMENTS = {
    "gfx1201": {"card": "16 GB RX 9070-class, torch 2.14.1+rocm7.2", "backend": "ROCM", 4: (12.70, 13.95), 2: (12.19, 14.39)},
}


def _rows():
    for arch, row in MEASUREMENTS.items():
        for act_bytes, value in row.items():
            if isinstance(act_bytes, int):
                yield arch, row["backend"], act_bytes, value[0], value[1]


def _estimate_on(backend, *args):
    saved = client.device_state.train_backend
    try:
        client.device_state.train_backend = backend
        return client.memory_estimate.estimate_vram_bytes(*args)
    finally:
        client.device_state.train_backend = saved


class HeadGradEstimateTests(unittest.TestCase):
    def test_estimate_covers_the_measured_peak_for_each_precision(self):
        for arch, backend, act_bytes, alloc, _ in _rows():
            with self.subTest(arch=arch, act_bytes=act_bytes):
                est = _estimate_on(backend, 2, SL, False, act_bytes) / GiB
                self.assertGreaterEqual(est, alloc)

    def test_estimate_covers_the_measured_reserved_for_each_precision(self):
        # Reserved includes allocator fragmentation, which the allocated peak does not.
        for arch, backend, act_bytes, _, reserved in _rows():
            with self.subTest(arch=arch, act_bytes=act_bytes):
                est = _estimate_on(backend, 2, SL, False, act_bytes) / GiB
                self.assertGreaterEqual(est, reserved)

    def test_each_precision_is_sized_on_its_own(self):
        self.assertNotEqual(client.memory_estimate.estimate_vram_bytes(2, SL, False, 4),
                            client.memory_estimate.estimate_vram_bytes(2, SL, False, 2))

    def test_unknown_precision_is_sized_for_the_most_demanding_one(self):
        for backend in ("ROCM", "CUDA"):
            with self.subTest(backend=backend):
                worst = max(_estimate_on(backend, 2, SL, False, a) for a in (4, 2))
                self.assertEqual(_estimate_on(backend, 2, SL, False), worst)

    def test_fragmentation_is_counted_on_rocm_only(self):
        # Measured with the allocator the client sets on ROCm (expandable segments off); other
        # backends were not measured, so they count the head-gradient copies only.
        for a in (4, 2):
            with self.subTest(act_bytes=a):
                self.assertGreater(_estimate_on("ROCM", 2, SL, False, a), _estimate_on("CUDA", 2, SL, False, a))
                self.assertEqual(_estimate_on("CUDA", 2, SL, False, a) - _estimate_on("MPS", 2, SL, False, a), 0)

    def test_rocm_batch_sizing_uses_the_whole_budget_by_default(self):
        # CROWDGPT_ROCM_VRAM_FRACTION unset = 1.0: the estimate counts what the old 0.85 margin covered.
        saved_backend, saved_mem = client.device_state.train_backend, dict(client.device_state.memory_config)
        try:
            client.device_state.train_backend = "ROCM"
            v16 = _estimate_on("ROCM", 2, SL, False, 2) / GiB + 0.01   # bs 2 just fits the whole budget
            v17 = client.batch_sizing.estimate_vram_bytes_v17(2, 4096, False, act_bytes=2) / GiB + 0.01
            with mock.patch.dict(os.environ, {"CROWDGPT_ROCM_BATCH": ""}, clear=False):
                os.environ.pop("CROWDGPT_ROCM_VRAM_FRACTION", None)
                for budget, recommend, sl in ((v16, client.batch_sizing.recommend_batch_size, SL),
                                              (v17, client.batch_sizing.recommend_batch_size_v17, 4096)):
                    with self.subTest(recommend=recommend.__name__):
                        client.device_state.memory_config.clear()
                        client.device_state.memory_config.update({"ram_gb": budget, "unified": False})
                        self.assertEqual(recommend(sl, force_mode="adamw32", act_bytes=2), 2)
        finally:
            client.device_state.train_backend = saved_backend
            client.device_state.memory_config.clear()
            client.device_state.memory_config.update(saved_mem)

    def test_checkpoint_decisions_pass_the_precision_to_the_estimate(self):
        seen = []
        real = client.memory_estimate.estimate_vram_bytes
        def spy(bs, sl, u8, act_bytes=None):
            seen.append(act_bytes); return real(bs, sl, u8, act_bytes)
        with mock.patch.object(client.memory_estimate, "estimate_vram_bytes", spy), \
             mock.patch.dict(client.device_state.memory_config, {"ram_gb": 30.0}):
            client.memory_estimate._initial_use_ckpt(False, client.config.N_LAYERS, True, False, 2, SL, False, 2)
            client.memory_estimate._initial_use_loss_ckpt(False, client.config.N_LAYERS, True, False, 2, SL, False, 4)
        self.assertEqual(seen[:1] + seen[-1:], [2, 4])


class RocmPoolSizingTests(unittest.TestCase):
    """The reported case: a pool task at bs 2 on a 13.79 GB ROCm budget, in fp32 and in bf16."""

    def _bs(self, act_bytes):
        saved_backend, saved_mem = client.device_state.train_backend, dict(client.device_state.memory_config)
        try:
            client.device_state.train_backend = "ROCM"
            client.device_state.memory_config.clear()
            client.device_state.memory_config.update({"ram_gb": 13.79, "unified": False})
            # The default applies: no ROCm margin (CROWDGPT_ROCM_VRAM_FRACTION unset = 1.0).
            env = {"CROWDGPT_ROCM_BATCH": ""}
            with mock.patch.dict(os.environ, env, clear=False):
                os.environ.pop("CROWDGPT_ROCM_VRAM_FRACTION", None)
                return client.batch_sizing.recommend_batch_size(SL, force_mode="adamw32", act_bytes=act_bytes)
        finally:
            client.device_state.train_backend = saved_backend
            client.device_state.memory_config.clear()
            client.device_state.memory_config.update(saved_mem)

    def test_fp32_pool_batch_two_is_predegraded(self):
        # Before the fix the estimate said bs 2 fits, the head stayed on the GPU and the
        # run reserved 13.95 GB. Now the round keeps the head in system RAM instead.
        bs_est = self._bs(4)
        self.assertLess(bs_est, 2)
        self.assertTrue(client.placement._cohort_predegrade(2, bs_est))

    def test_bf16_pool_batch_two_is_predegraded(self):
        # bf16 reserved 14.39 GB at bs 2 on the same card (2.2 GB of it fragmentation), so it
        # keeps the head in system RAM too.
        bs_est = self._bs(2)
        self.assertLess(bs_est, 2)
        self.assertTrue(client.placement._cohort_predegrade(2, bs_est))

    def test_advertised_batch_size_covers_every_precision(self):
        self.assertEqual(self._bs(None), min(self._bs(4), self._bs(2)))


class V17HeadGradEstimateTests(unittest.TestCase):
    """Crowd-v1.7 ties lm_head to the embedding too, so the same copies count, scaled to its vocab x dim.

    Extrapolated from the v1.6 measurement; v1.7 itself has not been measured on a card.
    """
    V, D = 65536, 1536   # the defaults of estimate_vram_bytes_v17 when model_cfg has no vocabSize / dim

    def _est(self, act_bytes, bs=2, u8=False, cfg=None):
        return client.batch_sizing.estimate_vram_bytes_v17(bs, 4096, u8, model_cfg=cfg, act_bytes=act_bytes)

    def test_each_precision_is_sized_on_its_own(self):
        self.assertNotEqual(self._est(4), self._est(2))

    def test_unknown_precision_is_sized_for_the_most_demanding_one(self):
        self.assertEqual(self._est(None), max(self._est(4), self._est(2)))

    def test_head_term_is_copies_times_vocab_dim_width(self):
        # The head term is what the estimate loses when the copy count is zeroed.
        for act_bytes, copies, width in ((4, 3, 4), (2, 4, 2)):
            with self.subTest(act_bytes=act_bytes):
                with mock.patch.object(client.memory_estimate, "_head_grad_copies", return_value=0):
                    without = self._est(act_bytes)
                self.assertEqual(self._est(act_bytes) - without, copies * self.V * self.D * width)

    def test_head_term_follows_the_model_cfg(self):
        small = {"vocabSize": 32768, "dim": 1024}
        self.assertLess(self._est(4, cfg=small), self._est(4))

    def test_batch_size_recommendation_sees_the_precision(self):
        saved_backend, saved_mem = client.device_state.train_backend, dict(client.device_state.memory_config)
        try:
            client.device_state.train_backend = "ROCM"
            client.device_state.memory_config.clear()
            # a budget between the bf16 and fp32 estimates at bs 2
            budget = (self._est(4) + self._est(2)) / 2 / GiB
            client.device_state.memory_config.update({"ram_gb": budget, "unified": False})
            with mock.patch.dict(os.environ, {"CROWDGPT_ROCM_BATCH": ""}, clear=False):
                os.environ.pop("CROWDGPT_ROCM_VRAM_FRACTION", None)
                fp32 = client.batch_sizing.recommend_batch_size_v17(4096, force_mode="adamw32", act_bytes=4)
                bf16 = client.batch_sizing.recommend_batch_size_v17(4096, force_mode="adamw32", act_bytes=2)
        finally:
            client.device_state.train_backend = saved_backend
            client.device_state.memory_config.clear()
            client.device_state.memory_config.update(saved_mem)
        self.assertNotEqual(fp32, bf16)


if __name__ == "__main__":
    unittest.main()
