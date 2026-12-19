"""ROCm gfx10xx (RDNA1/RDNA2) prefers fp32: bf16 there is software-emulated, not native.

gfx1010..gfx1036 has no bf16 arithmetic in the ISA, so rocBLAS emulates the GEMMs and every bf16
elementwise op pays convert overhead. Measured on a PRO V620 (gfx1030, ROCm 6.4): emulated-bf16
autocast trains ~5x slower than fp32 (332 vs 1,596 tok/s full-model replica; see
docs/ROCM-GFX10XX-PRECISION.md). `_pick_autocast` therefore skips bf16 on ROCm gfx10xx unless
CROWDGPT_AUTOCAST=bf16 forces it. These are the 12 hardware cases from the PR #338 description,
now in the suite.

Standard library only: the client is imported through the torch/numpy/requests stubs from
test_coordinator_rejected, and client.torch.cuda is swapped for a fake per case.

    python -m unittest discover -s tests -p test_rocm_fp32_autocast.py -v
"""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import test_coordinator_rejected as base
except ImportError:
    from tests import test_coordinator_rejected as base

client = base.client


def _fake_cuda(arch=None, bf16=True, available=True, props_raise=False):
    """torch.cuda as a ROCm/CUDA build reports it, reduced to what _pick_autocast reads."""
    def _props(idx=0):
        if props_raise:
            raise RuntimeError("this device has no gcnArchName")
        return SimpleNamespace(gcnArchName=arch)
    return SimpleNamespace(
        is_available=lambda: available,
        is_bf16_supported=lambda: bf16,
        get_device_properties=_props,
    )


class PickAutocastTest(unittest.TestCase):
    def setUp(self):
        self._saved_cuda = getattr(client.torch, "cuda", None)
        self.addCleanup(setattr, client.torch, "cuda", self._saved_cuda)
        env = mock.patch.dict(os.environ)  # snapshot, then start from a clean slate
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("CROWDGPT_AUTOCAST", None)

    def picks_bf16(self, backend, **cuda):
        client.torch.cuda = _fake_cuda(**cuda)
        use, _dtype = client._pick_autocast(backend)
        return bool(use)

    # -- gfx10xx: emulated bf16, prefer fp32 -------------------------------------------------
    def test_gfx1010_prefers_fp32(self):
        self.assertFalse(self.picks_bf16("ROCM", arch="gfx1010"))

    def test_gfx1030_prefers_fp32(self):
        self.assertFalse(self.picks_bf16("ROCM", arch="gfx1030"))

    def test_gfx1031_prefers_fp32(self):
        self.assertFalse(self.picks_bf16("ROCM", arch="gfx1031"))

    # -- native-bf16 hardware is untouched ----------------------------------------------------
    def test_gfx1100_rdna3_keeps_bf16(self):
        self.assertTrue(self.picks_bf16("ROCM", arch="gfx1100"))

    def test_gfx90a_cdna2_keeps_bf16(self):
        self.assertTrue(self.picks_bf16("ROCM", arch="gfx90a"))

    def test_gfx942_cdna3_keeps_bf16(self):
        self.assertTrue(self.picks_bf16("ROCM", arch="gfx942"))

    def test_cuda_keeps_bf16(self):
        # The emulated-bf16 rule is ROCm-only; NVIDIA never reaches the gfx check.
        self.assertTrue(self.picks_bf16("CUDA", arch=None))

    # -- environment overrides -----------------------------------------------------------------
    def test_force_fp32_applies_everywhere(self):
        with mock.patch.dict(os.environ, {"CROWDGPT_AUTOCAST": "fp32"}):
            self.assertFalse(self.picks_bf16("ROCM", arch="gfx1100"))  # even native-bf16 RDNA3
            self.assertFalse(self.picks_bf16("CUDA", arch=None))

    def test_force_bf16_overrides_the_gfx10xx_rule(self):
        with mock.patch.dict(os.environ, {"CROWDGPT_AUTOCAST": "bf16"}):
            self.assertTrue(self.picks_bf16("ROCM", arch="gfx1030"))

    # -- edge cases ----------------------------------------------------------------------------
    def test_gcn_arch_suffix_is_stripped(self):
        # gcnArchName can carry a suffix ("gfx1030:special", "gfx90c:xnack-"); the family test
        # is on the part number only.
        self.assertFalse(self.picks_bf16("ROCM", arch="gfx1030:special"))

    def test_unknown_arch_keeps_the_old_behavior(self):
        # No gcnArchName to judge by (or the probe raises): stay conservative, bf16 if reported.
        self.assertTrue(self.picks_bf16("ROCM", arch=None))
        self.assertTrue(self.picks_bf16("ROCM", props_raise=True))

    def test_bf16_unsupported_is_fp32_anyway(self):
        # is_bf16_supported() False short-circuits before the gfx10xx rule matters.
        self.assertFalse(self.picks_bf16("ROCM", arch="gfx1030", bf16=False))
        self.assertFalse(self.picks_bf16("ROCM", arch="gfx1100", bf16=False))


if __name__ == "__main__":
    unittest.main()
