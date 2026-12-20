"""AMD GPUs the installed PyTorch has no code for.

ROCm does not raise on such a chip the way CUDA does: the first tensor placed on it can kill the
process with a segfault. Reported with a Ryzen 7 5700G, whose Vega 8 (gfx90c) is not in the ROCm
wheels PyTorch builds today: `crowdgpt --doctor` died in the 8-bit optimizer self-test, on
`torch.ones(8, device="cuda")`. The client now leaves such a GPU out, says why, and the doctor runs
its GPU test in a child process.

Standard library only: the client is imported through the stubs of tests/support/stub_client.py.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import signal
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

from support.stub_client import client

GiB = 1024**3

# PYTORCH_ROCM_ARCH of PyTorch's ROCm wheels today, and of the builds from before gfx900 was dropped.
CURRENT = [
    "gfx908",
    "gfx90a",
    "gfx942",
    "gfx950",
    "gfx1030",
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1103",
    "gfx1200",
    "gfx1201",
    "gfx1150",
    "gfx1151",
]
OLDER = ["gfx900", "gfx906", "gfx908", "gfx90a", "gfx942", "gfx1030", "gfx1100", "gfx1101"]

APU = ("AMD Radeon Graphics", "gfx90c:xnack-", 2)
CARD = ("Radeon RX 7900 XTX", "gfx1100", 24)


def _rocm(gpus, archs=CURRENT):
    """torch.cuda as a ROCm build reports it. gpus: (name, gcnArchName, GiB) per device."""
    props = [SimpleNamespace(name=n, gcnArchName=g, total_memory=int(gb * GiB)) for n, g, gb in gpus]
    picked = []
    cuda = SimpleNamespace(
        is_available=lambda: bool(gpus),
        device_count=lambda: len(gpus),
        get_device_properties=lambda i=0: props[i],
        get_arch_list=lambda: list(archs),
        set_device=picked.append,
        current_device=lambda: (picked or [0])[-1],
        is_bf16_supported=lambda: False,
        device=lambda i: contextlib.nullcontext(),
        empty_cache=lambda: None,
    )
    return cuda, picked


class _RocmMachine(unittest.TestCase):
    """The stubbed torch of the imported client, turned into a ROCm build with the given GPUs."""

    def rocm(self, gpus, archs=CURRENT):
        cuda, picked = _rocm(gpus, archs)
        for name, value in (
            ("cuda", cuda),
            ("version", SimpleNamespace(hip="7.2.0", cuda=None)),
            ("backends", SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))),
            ("xpu", SimpleNamespace(is_available=lambda: False)),
        ):
            patcher = mock.patch.object(client.torch, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for module, name, value in (
            (client.device_state, "_GUI_MODE", False),
            (client.optim_capability, "_BNB_SELFTEST", None),
            (client.gpu_pin, "_load_saved_gpu_idx", lambda: None),
        ):
            patcher = mock.patch.object(module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.dict(client.hwprobe._HW_PROBE, {"data": None})
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.dict(sys.modules, {"torch_directml": None})
        patcher.start()
        self.addCleanup(patcher.stop)
        return picked


class ArchVerdictTests(unittest.TestCase):
    def test_vega_apu_is_not_in_current_builds(self):
        self.assertFalse(client.accel._rocm_arch_supported("gfx90c:xnack-", CURRENT))

    def test_feature_suffixes_are_ignored(self):
        self.assertTrue(client.accel._rocm_arch_supported("gfx90a:sramecc+:xnack-", CURRENT))
        self.assertTrue(client.accel._rocm_arch_supported("gfx1100", ["gfx1100:xnack-"]))

    def test_an_override_to_a_listed_chip_passes(self):
        # HSA_OVERRIDE_GFX_VERSION=9.0.0 makes the APU report gfx900, which older builds have.
        self.assertTrue(client.accel._rocm_arch_supported("gfx900", OLDER))
        self.assertFalse(client.accel._rocm_arch_supported("gfx900", CURRENT))

    def test_unknown_answers_do_not_block(self):
        self.assertTrue(client.accel._rocm_arch_supported("", CURRENT))
        self.assertTrue(client.accel._rocm_arch_supported("gfx90c", []))
        self.assertTrue(client.accel._rocm_arch_supported("gfx90c", ["gfx9-generic", "gfx1100"]))


class CheckArchCompatTests(_RocmMachine):
    def test_apu_is_reported_incompatible(self):
        self.rocm([APU])
        self.assertEqual(client.accel._check_arch_compat(0), (False, "gfx90c", CURRENT))

    def test_listed_card_is_compatible(self):
        self.rocm([CARD])
        ok, needed, _ = client.accel._check_arch_compat(0)
        self.assertTrue(ok)
        self.assertEqual(needed, "gfx1100")

    def test_gpu_list_marks_the_apu(self):
        self.rocm([APU, CARD])
        self.assertEqual(
            [(g["idx"], g["arch_ok"], g["arch_needed"]) for g in client.hwprobe.get_gpu_list()],
            [(0, False, "gfx90c"), (1, True, "gfx1100")],
        )


class BackendChoiceTests(_RocmMachine):
    def test_auto_trains_on_the_cpu_when_the_build_lacks_the_only_gpu(self):
        picked = self.rocm([APU])
        self.assertEqual(client.hardware.detect_training_backend(None)[1], "CPU")
        self.assertEqual(picked, [])

    def test_auto_takes_the_card_the_build_has(self):
        picked = self.rocm([APU, CARD])
        with mock.patch.object(client.gpu_pin, "_load_saved_gpu_idx", lambda: 0):
            self.assertEqual(client.hardware.detect_training_backend(None)[1], "ROCM")
        self.assertEqual(picked, [1])

    def test_forced_rocm_on_an_unsupported_apu_says_why(self):
        picked = self.rocm([APU])
        with self.assertRaises(RuntimeError) as caught:
            client.hardware.detect_training_backend("rocm")
        self.assertIn("gfx90c", str(caught.exception))
        self.assertIn("HSA_OVERRIDE_GFX_VERSION", str(caught.exception))
        self.assertEqual(picked, [])

    def test_default_backend_skips_rocm_without_a_usable_gpu(self):
        self.rocm([APU])
        self.assertEqual(client.hwprobe.get_best_default_backend(), "cpu")
        self.rocm([APU, CARD])
        self.assertEqual(client.hwprobe.get_best_default_backend(), "rocm")

    def test_the_inline_fallback_probe_does_not_prefer_it(self):
        # Used when no child process can be started (a frozen build).
        self.rocm([APU])
        self.assertEqual(client.hwprobe._hw_probe_inline_fallback()["preferred"], "cpu")
        self.rocm([APU, CARD])
        self.assertEqual(client.hwprobe._hw_probe_inline_fallback()["preferred"], "rocm")

    def test_the_log_says_why_rocm_was_left_out(self):
        self.rocm([APU])
        note = client.hwprobe._rocm_skip_note()
        self.assertIn("AMD Radeon Graphics (gfx90c)", note)
        self.assertIn("gfx1100", note)
        self.rocm([CARD])
        self.assertIsNone(client.hwprobe._rocm_skip_note())

    def test_an_override_changes_the_cache_key(self):
        self.rocm([APU])
        with mock.patch.dict("os.environ", {"HSA_OVERRIDE_GFX_VERSION": ""}):
            plain = client.hwprobe._hw_cache_key()
        with mock.patch.dict("os.environ", {"HSA_OVERRIDE_GFX_VERSION": "9.0.0"}):
            self.assertNotEqual(client.hwprobe._hw_cache_key(), plain)


class InlineSelfTestTests(_RocmMachine):
    def test_no_tensor_goes_on_a_gpu_the_build_lacks(self):
        self.rocm([APU])
        crash = mock.Mock(side_effect=AssertionError("a tensor was placed on the GPU"))
        bnb = SimpleNamespace(optim=SimpleNamespace(AdamW8bit=object))
        with (
            mock.patch.dict(sys.modules, {"bitsandbytes": bnb}),
            mock.patch.object(client.torch, "ones", crash),
            mock.patch.object(client.torch.nn, "Parameter", crash),
        ):
            self.assertFalse(client.optim_capability._bnb_optimizer_works())
        crash.assert_not_called()


class ChildProbeTests(unittest.TestCase):
    """_HW_PROBE_SRC is the script the child process runs; here it runs in-process against a fake torch."""

    def _probe(self, gpus, archs=CURRENT):
        cuda, _ = _rocm(gpus, archs)
        touched = []

        def crash(*a, **k):
            touched.append(a)
            raise RuntimeError("would segfault on a real chip the build lacks")

        fake = types.ModuleType("torch")
        fake.__version__ = "2.15.0+rocm7.2"
        fake.version = SimpleNamespace(hip="7.2.0", cuda=None)
        fake.cuda = cuda
        fake.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
        fake.xpu = SimpleNamespace(is_available=lambda: False)
        fake.ones = fake.zeros = crash
        fake.nn = SimpleNamespace(Parameter=lambda t: t)
        bnb = SimpleNamespace(optim=SimpleNamespace(AdamW8bit=object))
        out = io.StringIO()
        cfg = json.dumps({"bnb": True, "warm": True, "gpu": 0})
        with (
            mock.patch.dict(sys.modules, {"torch": fake, "bitsandbytes": bnb, "torch_directml": None}),
            mock.patch.object(sys, "argv", ["-c", cfg]),
            contextlib.redirect_stdout(out),
        ):
            exec(compile(client.hwprobe._HW_PROBE_SRC, "<hw-probe>", "exec"), {"__name__": "__main__"})
        line = next(l for l in out.getvalue().splitlines() if l.startswith("@@HW@@"))
        return json.loads(line[len("@@HW@@") :]), touched

    def test_the_apu_is_marked_and_never_touched(self):
        data, touched = self._probe([APU])
        self.assertEqual([(g["arch_ok"], g["arch_needed"]) for g in data["gpus"]], [(False, "gfx90c")])
        self.assertEqual(data["preferred"], "cpu")
        self.assertEqual(touched, [])

    def test_a_listed_card_keeps_rocm(self):
        data, touched = self._probe([CARD])
        self.assertEqual(data["preferred"], "rocm")
        self.assertTrue(data["gpus"][0]["arch_ok"])
        self.assertTrue(touched)  # the self-tests did run on it


class DoctorTests(_RocmMachine):
    CUDA0 = SimpleNamespace(type="cuda", index=0)

    def test_a_gpu_test_that_crashes_is_a_failed_check(self):
        self.rocm([CARD])

        def crashed(**kw):
            client.hwprobe._HW_PROBE["exit"] = -int(signal.SIGSEGV)
            return None

        with mock.patch.object(client.hwprobe, "_hw_probe_subprocess", side_effect=crashed):
            result = client.doctor_probes._doctor_self_test(self.CUDA0, "ROCM")
        self.assertEqual(result["status"], "fail")
        self.assertIn("SIGSEGV", result["detail"])
        self.assertIs(result["bnb8"], False)

    def test_the_child_results_reach_the_report(self):
        self.rocm([CARD])
        probe = {"available": {"cpu": True, "rocm": True}, "warmed": True, "bnb8": True}
        with mock.patch.object(client.hwprobe, "_hw_probe_subprocess", return_value=probe) as child:
            result = client.doctor_probes._doctor_self_test(self.CUDA0, "ROCM")
        self.assertEqual(result["status"], "ok")
        self.assertIs(result["bnb8"], True)
        self.assertEqual(child.call_args.kwargs.get("gpu"), 0)

    @unittest.skipIf(sys.platform == "win32", "POSIX signals")
    def test_the_probe_records_how_the_child_died(self):
        script = "import os, signal; os.kill(os.getpid(), signal.SIGSEGV)"
        with (
            mock.patch.object(client.hwprobe, "_HW_PROBE_SRC", script),
            mock.patch.dict(client.hwprobe._HW_PROBE, {"exit": None}),
        ):
            self.assertIsNone(client.hwprobe._hw_probe_subprocess(timeout_s=60))
            self.assertEqual(client.hwprobe._HW_PROBE["exit"], -int(signal.SIGSEGV))

    def test_doctor_reports_the_apu_and_tests_the_cpu(self):
        self.rocm([APU])
        with mock.patch.multiple(
            client.doctor_probes,
            _doctor_package_version=mock.DEFAULT,
            _doctor_update_probe=mock.DEFAULT,
            _doctor_http_probe=mock.DEFAULT,
            _doctor_self_test=mock.DEFAULT,
        ) as probes:
            probes["_doctor_update_probe"].return_value = {"checked": False, "error": ""}
            probes["_doctor_http_probe"].return_value = {"ok": True, "status": 200, "ms": 1}
            probes["_doctor_self_test"].return_value = {"status": "ok", "detail": "fixture"}
            report = client.doctor_report._doctor_collect_report(
                argparse.Namespace(server="https://example.invalid", backend=None, vram_gb=0)
            )
        checks = {c["name"]: c for c in report["checks"] if c["category"] == "Backend"}
        self.assertEqual(checks["gpu-arch"]["status"], "fail")
        self.assertIn("gfx90c", checks["gpu-arch"]["detail"])
        self.assertTrue(checks["selected"]["detail"].startswith("cpu"))
        self.assertEqual(probes["_doctor_self_test"].call_args.args[1], "CPU")


if __name__ == "__main__":
    unittest.main()
