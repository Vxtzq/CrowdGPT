"""CUDA SM/PTX compatibility checks in accel._check_arch_compat and hwprobe._HW_PROBE_SRC."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

from support.stub_client import client


def _fake_cuda(capability, archs):
    props = SimpleNamespace(name="Fake NVIDIA GPU", total_memory=16 * (1024 ** 3))
    return SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_capability=lambda i=0: capability,
        get_device_properties=lambda i=0: props,
        get_arch_list=lambda: list(archs),
        is_bf16_supported=lambda: True,
        device=lambda i: contextlib.nullcontext(),
        empty_cache=lambda: None,
    )


class CudaArchCompatTests(unittest.TestCase):
    CASES = [
        # (gpu_cap, wheel_archs, expected_ok, description)
        ((8, 0), ["sm_80"], True, "exact sm_80 match"),
        ((9, 0), ["sm_90a"], True, "exact sm_90a match"),
        ((8, 9), ["sm_80", "sm_86"], True, "forward-compat same major (sm_89 runs sm_80/sm_86)"),
        ((8, 0), ["sm_89"], False, "backward-incompat same major (sm_80 cannot run sm_89)"),
        ((8, 0), ["sm_86", "compute_86"], False, "sm_80 cannot run sm_86 SASS or compute_86 PTX"),
        ((8, 6), ["compute_80"], True, "same-major older PTX JIT runs on sm_86"),
        ((9, 1), ["sm_90a"], False, "sm_90a is architecture-specific, not forward-compatible"),
        ((1, 2), ["sm_120"], False, "major 1 must not prefix-collide with sm_120"),
        ((1, 0), ["compute_120"], False, "major 1 must not prefix-collide with compute_120"),
        ((12, 0), ["sm_75", "sm_80", "sm_86", "sm_90", "compute_90"], False, "Blackwell sm_120 needs 12X"),
        ((12, 0), ["sm_90", "compute_120"], True, "Blackwell sm_120 runs compute_120 PTX"),
        ((8, 0), [], True, "empty arch list fails open"),
    ]

    def _run_child_probe(self, capability, archs):
        fake = types.ModuleType("torch")
        fake.__version__ = "2.10.0+cu128"
        fake.version = SimpleNamespace(hip=None, cuda="12.8")
        fake.cuda = _fake_cuda(capability, archs)
        fake.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
        fake.xpu = SimpleNamespace(is_available=lambda: False)
        out = io.StringIO()
        cfg = json.dumps({"bnb": False, "warm": False, "gpu": 0})
        with mock.patch.dict(sys.modules, {"torch": fake, "torch_directml": None}), \
             mock.patch.object(sys, "argv", ["-c", cfg]), contextlib.redirect_stdout(out):
            exec(compile(client.hwprobe._HW_PROBE_SRC, "<hw-probe>", "exec"), {"__name__": "__main__"})
        line = next(l for l in out.getvalue().splitlines() if l.startswith("@@HW@@"))
        return json.loads(line[len("@@HW@@"):])

    def test_accel_and_hwprobe_agree_on_cuda_arch_rules(self):
        for cap, archs, expected, label in self.CASES:
            with self.subTest(label=label, cap=cap, archs=archs):
                cuda = _fake_cuda(cap, archs)
                with mock.patch.object(client.torch, "cuda", cuda), \
                     mock.patch.object(client.torch, "version", SimpleNamespace(hip=None, cuda="12.8")):
                    ok, needed, _ = client.accel._check_arch_compat(0)
                self.assertEqual(ok, expected, f"accel mismatch for {label}")
                self.assertEqual(needed, f"sm_{cap[0]}{cap[1]}")

                child = self._run_child_probe(cap, archs)
                self.assertEqual(len(child["gpus"]), 1)
                self.assertEqual(child["gpus"][0]["arch_ok"], expected, f"hwprobe mismatch for {label}")
                self.assertEqual(child["gpus"][0]["arch_needed"], f"sm_{cap[0]}{cap[1]}")


if __name__ == "__main__":
    unittest.main()
