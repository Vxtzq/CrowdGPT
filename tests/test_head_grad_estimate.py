"""The VRAM estimate counts the head-weight gradient copies a micro-step keeps live.

Standard library only: the client is imported through the stubs from test_coordinator_rejected.
Measured on a 16 GB Radeon RX 9070-class card (gfx1201, torch 2.14.1+rocm7.2) with the real model,
a pool task at bs 2, seq 2048, accum 4, budget 13.79 GB:

    fp32: 13.08 GB allocated, 14.25 GB reserved   (estimate before this fix: 11.55 GB)
    bf16: 12.21 GB allocated, 12.60 GB reserved

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import unittest
from unittest import mock

try:
    import test_coordinator_rejected as base
except ImportError:
    from tests import test_coordinator_rejected as base

client = base.client
GiB = 1024 ** 3
SL = 2048
MEASURED_ALLOC_GB = {4: 13.08, 2: 12.21}    # act_bytes -> peak allocated at bs 2
MEASURED_RESERVED_GB = {4: 14.25, 2: 12.60}  # act_bytes -> allocator reserved at bs 2


class HeadGradEstimateTests(unittest.TestCase):
    def test_estimate_covers_the_measured_peak_for_each_precision(self):
        for act_bytes, measured in MEASURED_ALLOC_GB.items():
            with self.subTest(act_bytes=act_bytes):
                est = client.estimate_vram_bytes(2, SL, False, act_bytes) / GiB
                self.assertGreaterEqual(est, measured)

    def test_estimate_covers_the_measured_reserved_for_each_precision(self):
        # Reserved includes allocator fragmentation, which the allocated peak does not.
        for act_bytes, reserved in MEASURED_RESERVED_GB.items():
            with self.subTest(act_bytes=act_bytes):
                est = client.estimate_vram_bytes(2, SL, False, act_bytes) / GiB
                self.assertGreaterEqual(est, reserved)

    def test_fp32_counts_more_than_bf16(self):
        self.assertGreater(client.estimate_vram_bytes(2, SL, False, 4),
                           client.estimate_vram_bytes(2, SL, False, 2))

    def test_unknown_precision_is_sized_for_the_most_demanding_one(self):
        worst = max(client.estimate_vram_bytes(2, SL, False, a) for a in (4, 2))
        self.assertEqual(client.estimate_vram_bytes(2, SL, False), worst)


class RocmFp32SizingTests(unittest.TestCase):
    """The reported case: an fp32 pool task at bs 2 on a 13.79 GB ROCm budget."""

    def _bs(self, act_bytes):
        saved_backend, saved_mem = client.train_backend, dict(client.memory_config)
        try:
            client.train_backend = "ROCM"
            client.memory_config.clear()
            client.memory_config.update({"ram_gb": 13.79, "unified": False})
            # The default applies: no ROCm margin (CROWDGPT_ROCM_VRAM_FRACTION unset = 1.0).
            env = {"CROWDGPT_ROCM_BATCH": ""}
            with mock.patch.dict(os.environ, env, clear=False):
                os.environ.pop("CROWDGPT_ROCM_VRAM_FRACTION", None)
                return client.recommend_batch_size(SL, force_mode="adamw32", act_bytes=act_bytes)
        finally:
            client.train_backend = saved_backend
            client.memory_config.clear()
            client.memory_config.update(saved_mem)

    def test_fp32_pool_batch_two_is_predegraded(self):
        # Before the fix the estimate said bs 2 fits, the head stayed on the GPU and the
        # run reserved 14.25 GB. Now the round keeps the head in system RAM instead.
        bs_est = self._bs(4)
        self.assertLess(bs_est, 2)
        self.assertTrue(client._cohort_predegrade(2, bs_est))

    def test_bf16_pool_batch_two_stays_on_the_gpu(self):
        # bf16 reserved 12.60 GB at bs 2 on the same card, so the head stays on the GPU.
        bs_est = self._bs(2)
        self.assertGreaterEqual(bs_est, 2)
        self.assertFalse(client._cohort_predegrade(2, bs_est))

    def test_advertised_batch_size_covers_fp32(self):
        self.assertEqual(self._bs(None), self._bs(4))


if __name__ == "__main__":
    unittest.main()
