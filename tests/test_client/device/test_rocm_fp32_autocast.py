"""ROCm gfx10xx (RDNA1/RDNA2) prefers fp32: bf16 there is software-emulated, not native.

gfx1010..gfx1036 has no bf16 arithmetic in the ISA, so rocBLAS emulates the GEMMs and every bf16
elementwise op pays convert overhead. Measured on a PRO V620 (gfx1030, ROCm 6.4): emulated-bf16
autocast trains ~5x slower than fp32 (332 vs 1,596 tok/s full-model replica; see
docs/ROCM-GFX10XX-PRECISION.md). `_pick_autocast` therefore skips bf16 on ROCm gfx10xx unless
CROWDGPT_AUTOCAST=bf16 forces it. These are the 12 hardware cases from the PR #338 description,
now in the suite.

Standard library only: the client is imported through the torch/numpy/requests stubs from
tests/support/stub_client.py, and client.torch.cuda is swapped for a fake per case.

    python -m unittest discover -s tests -p test_rocm_fp32_autocast.py -v   # from the repository root
"""
from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from support.stub_client import client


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
        use, _dtype = client.accel._pick_autocast(backend)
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

    def test_multi_gpu_inspects_selected_train_device_not_device_zero(self):
        # Ryzen iGPU (gfx1036) at cuda:0 + discrete RDNA3 (gfx1100) at cuda:1:
        # training on cuda:1 must keep bf16 rather than reading cuda:0's ISA.
        arches = {0: "gfx1036:xnack-", 1: "gfx1100"}
        seen = []
        client.torch.cuda = SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
            current_device=lambda: 0,
            get_device_properties=lambda idx=0: (seen.append(idx), SimpleNamespace(gcnArchName=arches[idx]))[1],
        )
        with mock.patch.object(client.device_state, "train_device", SimpleNamespace(type="cuda", index=1)):
            use, _dtype = client.accel._pick_autocast("ROCM")
        self.assertTrue(use)
        self.assertEqual(seen, [1])

        seen.clear()
        with mock.patch.object(client.device_state, "train_device", SimpleNamespace(type="cuda", index=0)):
            use, _dtype = client.accel._pick_autocast("ROCM")
        self.assertFalse(use)
        self.assertEqual(seen, [0])

    def test_cuda_device_index_handles_device_types_and_mock_cuda(self):
        with mock.patch.object(client.device_state, "train_device", None):
            client.torch.cuda = SimpleNamespace(current_device=lambda: 3)
            self.assertEqual(client.accel._cuda_device_index(0), 0)
            self.assertEqual(client.accel._cuda_device_index(1), 1)
            self.assertEqual(client.accel._cuda_device_index(SimpleNamespace(type="cuda", index=0)), 0)
            self.assertEqual(client.accel._cuda_device_index(SimpleNamespace(type="cuda", index=2)), 2)
            self.assertEqual(client.accel._cuda_device_index(SimpleNamespace(index=4)), 4)
            for non_cuda_or_unset in (
                None,
                True,
                SimpleNamespace(type="cuda", index=None),
                SimpleNamespace(type="cpu", index=None),
                SimpleNamespace(type="xpu", index=2),
                SimpleNamespace(type="privateuseone", index=2),
                "cuda:2",
            ):
                with self.subTest(dev=non_cuda_or_unset):
                    self.assertEqual(client.accel._cuda_device_index(non_cuda_or_unset), 3)

            # MagicMock (from stub_client), raising, or missing current_device falls back to 0.
            client.torch.cuda = mock.MagicMock()
            self.assertEqual(client.accel._cuda_device_index(None), 0)
            client.torch.cuda = SimpleNamespace()
            self.assertEqual(client.accel._cuda_device_index(None), 0)
            client.torch.cuda = SimpleNamespace(current_device=lambda: (_ for _ in ()).throw(RuntimeError("no cuda")))
            self.assertEqual(client.accel._cuda_device_index(None), 0)

        with mock.patch.object(client.device_state, "train_device", SimpleNamespace(type="cuda", index=2)):
            client.torch.cuda = SimpleNamespace(current_device=lambda: 0)
            self.assertEqual(client.accel._cuda_device_index(), 2)

    def test_parse_rocm_gfx_and_rocm_gfx_name(self):
        for raw, want in (
            ("gfx1030:sramecc+:xnack-", "gfx1030"),
            ("  GFX1100  ", "gfx1100"),
            (None, ""),
            ("", ""),
        ):
            self.assertEqual(client.accel._parse_rocm_gfx(raw), want)

        arches = {0: "GFX1036:xnack-", 1: "gfx1150"}
        client.torch.cuda = SimpleNamespace(
            current_device=lambda: 0,
            get_device_properties=lambda idx=0: SimpleNamespace(gcnArchName=arches[idx]),
        )
        self.assertEqual(client.accel._rocm_gfx_name(0), "gfx1036")
        with mock.patch.object(client.device_state, "train_device", SimpleNamespace(type="cuda", index=1)):
            self.assertEqual(client.accel._rocm_gfx_name(), "gfx1150")
        self.assertEqual(client.accel._rocm_gfx_name(SimpleNamespace(type="cpu", index=None)), "")
        client.torch.cuda = _fake_cuda(props_raise=True)
        self.assertEqual(client.accel._rocm_gfx_name(0), "")


if __name__ == "__main__":
    unittest.main()
