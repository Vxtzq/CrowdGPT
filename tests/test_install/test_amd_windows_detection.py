"""Windows AMD ROCm target detection: standalone WMI fallback, Radeon PRO cards, and HIP filter."""

from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import installer

REPO = Path(__file__).resolve().parents[2]
PS1 = REPO / "detect_amd_gpu.ps1"

GPU_MATRIX = [
    (["AMD Radeon RX 9070 XT"], "gfx1201"),
    (["AMD Radeon AI PRO R9700"], "gfx1201"),
    (["AMD Radeon(TM) AI PRO R9700"], "gfx1201"),
    (["AMD Radeon RX 9060 XT"], "gfx1200"),
    (["AMD Radeon PRO W7800"], "gfx1100"),
    (["AMD Radeon PRO W7900 Dual Slot"], "gfx1100"),
    (["AMD Radeon(TM) Graphics", "AMD Radeon PRO W7800"], "gfx1100"),
    (["AMD Radeon RX 7900 XTX"], "gfx1100"),
    (["AMD Radeon PRO W7700"], "gfx1101"),
    (["AMD Radeon PRO W7600"], "gfx1102"),
    (["AMD Radeon PRO W6800"], "gfx1030"),
    (["AMD Radeon PRO W6600"], "gfx1032"),
    (["AMD Radeon RX 5700 XT"], "gfx1010"),
    (["AMD Radeon(TM) Graphics"], None),
    (["AMD Radeon HD 7800"], None),
    (["NVIDIA GeForce RTX 4080"], None),
]


class WindowsAmdDetectionTest(unittest.TestCase):
    def _api(self):
        api = object.__new__(installer.InstallerAPI)
        api.os_name = "Windows"
        api.arch = "amd64"
        api.repo_dir = Path("/nonexistent/repo")
        api.log = lambda *a, **k: None
        return api

    def test_python_wmi_matcher_covers_rx_and_radeon_pro(self):
        for names, expected in GPU_MATRIX:
            with self.subTest(names=names):
                self.assertEqual(
                    installer.InstallerAPI._match_windows_amd_rocm_target(names),
                    expected,
                )

    def test_standalone_without_ps1_falls_back_to_wmi_matcher(self):
        api = self._api()
        with (
            mock.patch.object(api, "_find_detect_amd_ps1", return_value=None),
            mock.patch.object(api, "_wmi_gpu_names", return_value=["AMD Radeon(TM) Graphics", "AMD Radeon PRO W7800"]),
        ):
            self.assertEqual(api._detect_amd_rocm_target(), "gfx1100")
            self.assertTrue(api._amd_rocm_supported())

    def test_standalone_without_ps1_returns_none_for_unsupported_gpu(self):
        api = self._api()
        with (
            mock.patch.object(api, "_find_detect_amd_ps1", return_value=None),
            mock.patch.object(api, "_wmi_gpu_names", return_value=["AMD Radeon HD 7800"]),
        ):
            self.assertIsNone(api._detect_amd_rocm_target())
            self.assertFalse(api._amd_rocm_supported())

    def test_ps1_nonzero_exit_falls_back_to_wmi_matcher(self):
        api = self._api()
        with (
            mock.patch.object(api, "_find_detect_amd_ps1", return_value=PS1),
            mock.patch.object(installer, "run_capture", return_value=(1, "")),
            mock.patch.object(api, "_wmi_gpu_names", return_value=["AMD Radeon PRO W7800"]),
        ):
            self.assertEqual(api._detect_amd_rocm_target(), "gfx1100")

    @unittest.skipUnless(os.name == "nt", "runs detect_amd_gpu.ps1 via Windows PowerShell")
    def test_detect_amd_gpu_ps1_matches_python_rules(self):
        ps1_quoted = str(PS1).replace("'", "''")
        for names, expected in GPU_MATRIX:
            with self.subTest(names=names):
                quoted = ",".join("'" + n.replace("'", "''") + "'" for n in names)
                cmd = [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-Command",
                    f"& '{ps1_quoted}' -TestNames @({quoted})",
                ]
                proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=30)
                if expected is None:
                    self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                else:
                    self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                    self.assertEqual(proc.stdout.strip().lower(), expected)

    def test_rocm_hip_smoke_check_executes_for_radeon_pro_and_rejects_igpu(self):
        captured = []

        def capture_run(cmd):
            if len(cmd) >= 3 and cmd[1] == "-c" and "torch.version.hip" in cmd[2]:
                captured.append(cmd[2])
            return 0, "OK"

        # Capture from install_torch (Windows ROCm path)
        api_torch = self._api()
        api_torch.backend = "rocm"
        api_torch.rocm_gfx = "gfx1100"
        api_torch.installed_venv_py = Path("/venv/Scripts/python.exe")
        api_torch._uv_pip = lambda *a, **k: 0
        with mock.patch.object(installer, "run_capture", side_effect=capture_run):
            api_torch.install_torch()

        # Capture from finalize (ROCm path)
        api_fin = self._api()
        api_fin.mode = "full"
        api_fin.backend = "rocm"
        api_fin.installed_venv_py = Path("/venv/Scripts/python.exe")
        with mock.patch.object(installer, "run_capture", side_effect=capture_run):
            api_fin.finalize()

        self.assertEqual(len(captured), 2)

        class _FakeTensor:
            def __init__(self, val):
                self._val = val

            def __matmul__(self, _other):
                return _FakeTensor(256.0)

            def __getitem__(self, _idx):
                return self

            def cpu(self):
                return self._val

        def _exec_check(snippet, gpu_names):
            import types as _types

            fake_cuda = _types.SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: len(gpu_names),
                get_device_name=lambda i: gpu_names[i],
                get_device_properties=lambda i: _types.SimpleNamespace(total_memory=48 << 30),
                set_device=lambda i: None,
                synchronize=lambda i: None,
            )
            fake_torch = _types.ModuleType("torch")
            fake_torch.version = _types.SimpleNamespace(hip="7.2")
            fake_torch.cuda = fake_cuda
            fake_torch.ones = lambda shape, device=None: _FakeTensor(1.0)
            with mock.patch.dict(installer.sys.modules, {"torch": fake_torch}), mock.patch("builtins.print"):
                exec(compile(snippet, "<rocm-check>", "exec"), {})  # noqa: S102 - run generated ROCm smoke snippet in isolated dict

        for idx, snippet in enumerate(captured):
            for discrete in (
                ["AMD Radeon(TM) Graphics", "AMD Radeon PRO W7800"],
                ["AMD Radeon(TM) PRO W7900"],
                ["AMD Radeon AI PRO R9700"],
                ["AMD Radeon(TM) RX 9070 XT"],
                ["AMD Radeon RX 7900 XTX"],
            ):
                with self.subTest(snippet=idx, discrete=discrete):
                    _exec_check(snippet, discrete)
            for igpu in (
                ["AMD Radeon(TM) Graphics"],
                ["AMD Radeon 780M Graphics"],
                ["AMD Radeon HD 7800"],
            ):
                with self.subTest(snippet=idx, igpu=igpu), self.assertRaises(AssertionError):
                    _exec_check(snippet, igpu)


if __name__ == "__main__":
    unittest.main()
