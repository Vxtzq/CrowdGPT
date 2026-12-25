"""Installer torch step: the wheel check on PyTorch index pages and the Python 3.11 fallback.

    python -m unittest discover -s tests -p test_installer_wheel_index.py -v
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import installer

# Names as they appear today on download.pytorch.org (nightly/cu128 and cu130 only have manylinux names).
PAGE = (
    '<a href="/whl/cu130/torch-2.14.1%2Bcu130-cp311-cp311-manylinux_2_28_aarch64.whl#sha256=00">'
    'torch-2.14.1+cu130-cp311-cp311-manylinux_2_28_aarch64.whl</a>\n'
    '<a href="/whl/cu130/torch-2.14.1%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=00">'
    'torch-2.14.1+cu130-cp312-cp312-manylinux_2_28_x86_64.whl</a>\n'
    '<a href="/whl/cu130/torch-2.14.1%2Bcu130-cp311-cp311-win_amd64.whl#sha256=00">'
    'torch-2.14.1+cu130-cp311-cp311-win_amd64.whl</a>\n'
)


class PageHasWheelTest(unittest.TestCase):
    def test_manylinux_names_match(self):
        self.assertTrue(installer._page_has_wheel(PAGE, "cp311", "aarch64"))
        self.assertTrue(installer._page_has_wheel(PAGE, "cp312", "x86_64"))

    def test_other_python_or_platform_does_not(self):
        self.assertFalse(installer._page_has_wheel(PAGE, "cp312", "aarch64"))
        self.assertFalse(installer._page_has_wheel(PAGE, "cp311", "x86_64"))
        self.assertFalse(installer._page_has_wheel(PAGE, "cp313", "win_amd64"))

    def test_old_linux_and_windows_names_match(self):
        old = "torch-2.4.1+cu124-cp311-cp311-linux_x86_64.whl"
        self.assertTrue(installer._page_has_wheel(old, "cp311", "x86_64"))
        self.assertTrue(installer._page_has_wheel(PAGE, "cp311", "win_amd64"))


class FallbackUsesStagedVenvTest(unittest.TestCase):
    def test_python311_fallback_rebuilds_the_staged_venv(self):
        with tempfile.TemporaryDirectory() as d:
            app = Path(d)
            live, staged = app / ".venv", app / ".venv.new"
            (live / "bin").mkdir(parents=True)
            (staged / "bin").mkdir(parents=True)
            api = object.__new__(installer.InstallerAPI)
            api.os_name, api.arch, api.backend = "Linux", "aarch64", "nvidia"
            api.torch_index = "https://download.pytorch.org/whl/cu130"
            api.installed_app_dir, api._venv_staging = app, staged
            api.installed_venv_py = staged / "bin" / "python"
            api.log = lambda *a, **k: None
            cmds = []
            api.run = lambda cmd, **k: cmds.append([str(c) for c in cmd]) or 0
            removed = []
            with mock.patch.object(installer.subprocess, "run"), \
                 mock.patch.object(api, "_index_has_wheel_for", return_value=False, create=True), \
                 mock.patch.object(installer, "ensure_uv", return_value="/cached/uv") as ensure_uv, \
                 mock.patch.object(installer, "run_capture", return_value=(0, "2.14.1+cu130")), \
                 mock.patch.object(installer.shutil, "rmtree", side_effect=lambda p, **k: removed.append(Path(p))):
                api.install_torch()
            ensure_uv.assert_called_once_with(api.log)
            self.assertEqual(removed, [staged])
            self.assertTrue(live.exists())
            self.assertEqual(api.installed_venv_py, staged / "bin" / "python")
            uv_cmds = [c for c in cmds if c and c[0] == "/cached/uv"]
            self.assertEqual(uv_cmds, [
                ["/cached/uv", "pip", "uninstall", "--python", str(staged / "bin" / "python"),
                 "torch", "torchvision", "torchaudio"],
                ["/cached/uv", "python", "install", "3.11"],
                ["/cached/uv", "venv", "--clear", "--seed", "--python", "3.11", str(staged)],
                ["/cached/uv", "pip", "install", "--python", str(staged / "bin" / "python"),
                 "torch", "torchvision", "torchaudio", "--index-url", api.torch_index],
            ])
            self.assertEqual(cmds, uv_cmds)


class NvidiaSm80Cu130SelectionTest(unittest.TestCase):
    def _make_api(self, os_name: str, arch: str = "x86_64"):
        api = object.__new__(installer.InstallerAPI)
        api.os_name = os_name
        api.arch = arch
        api.backend = None
        api.torch_index = None
        api.wheel_note = ""
        api.log = lambda *a, **k: None
        return api

    def test_parse_compute_cap_majors(self):
        self.assertEqual(installer._parse_compute_cap_majors("8.9\n"), [8])
        self.assertEqual(installer._parse_compute_cap_majors("8.6\n8.9\n"), [8, 8])
        self.assertEqual(installer._parse_compute_cap_majors("8.9\n6.1\n"), [8, 6])
        self.assertEqual(installer._parse_compute_cap_majors("7.5\n"), [7])
        self.assertEqual(installer._parse_compute_cap_majors("8.9\n[N/A]\n"), [])
        self.assertEqual(installer._parse_compute_cap_majors(""), [])

    def test_windows_sm80_plus_with_driver_580_selects_cu130(self):
        cases = [
            ("580.42", "NVIDIA GeForce RTX 4080", (0, "8.9\n"), "https://download.pytorch.org/whl/cu130"),
            ("585.10", "NVIDIA GeForce RTX 3090\nNVIDIA GeForce RTX 4090", (0, "8.6\n8.9\n"), "https://download.pytorch.org/whl/cu130"),
            ("575.64", "NVIDIA GeForce RTX 4080", (0, "8.9\n"), "https://download.pytorch.org/whl/cu124"),
            ("580.42", "NVIDIA GeForce RTX 2080", (0, "7.5\n"), "https://download.pytorch.org/whl/cu124"),
            ("580.42", "NVIDIA GeForce GTX 1080", (0, "6.1\n"), "https://download.pytorch.org/whl/cu124"),
            ("580.42", "NVIDIA GeForce RTX 4080\nNVIDIA GeForce GTX 1080", (0, "8.9\n6.1\n"), "https://download.pytorch.org/whl/cu124"),
            ("580.42", "NVIDIA GeForce RTX 4080", (1, ""), "https://download.pytorch.org/whl/cu124"),
            ("580.42", "NVIDIA GeForce RTX 4080", (0, "8.9\n[N/A]\n"), "https://download.pytorch.org/whl/cu124"),
        ]
        for driver, gpu_name, cap_res, expected_index in cases:
            with self.subTest(driver=driver, gpu=gpu_name, cap=cap_res):
                api = self._make_api("Windows", "amd64")

                def fake_capture(cmd):
                    if "--query-gpu=driver_version" in cmd:
                        return (0, driver + "\n")
                    if "--query-gpu=name" in cmd:
                        return (0, gpu_name + "\n")
                    if "--query-gpu=compute_cap" in cmd:
                        return cap_res
                    raise AssertionError(f"unexpected cmd: {cmd}")

                with mock.patch.object(api, "_find_nvidia_smi", return_value="nvidia-smi"), \
                     mock.patch.object(installer, "run_capture", side_effect=fake_capture):
                    self.assertTrue(api._detect_nvidia_windows())
                self.assertEqual(api.backend, "nvidia")
                self.assertEqual(api.torch_index, expected_index)

    def test_linux_sm80_plus_with_driver_580_selects_cu130(self):
        cases = [
            ("580.42", (0, "8.9\n"), "https://download.pytorch.org/whl/cu130"),
            ("580.42", (0, "8.0\n9.0\n"), "https://download.pytorch.org/whl/cu130"),
            ("575.64", (0, "8.9\n"), "https://download.pytorch.org/whl/cu124"),
            ("580.42", (0, "7.5\n"), "https://download.pytorch.org/whl/cu124"),
            ("580.42", (0, "8.9\n7.5\n"), "https://download.pytorch.org/whl/cu124"),
            ("580.42", (1, ""), "https://download.pytorch.org/whl/cu124"),
        ]
        for driver, cap_res, expected_index in cases:
            with self.subTest(driver=driver, cap=cap_res):
                api = self._make_api("Linux", "x86_64")

                def fake_capture(cmd):
                    if "--query-gpu=driver_version" in cmd:
                        return (0, driver + "\n")
                    if "--query-gpu=compute_cap" in cmd:
                        return cap_res
                    raise AssertionError(f"unexpected cmd: {cmd}")

                with mock.patch.object(api, "_is_blackwell", return_value=False), \
                     mock.patch.object(installer, "run_capture", side_effect=fake_capture):
                    api._detect_nvidia(forced=False)
                self.assertEqual(api.backend, "nvidia")
                self.assertEqual(api.torch_index, expected_index)


if __name__ == "__main__":
    unittest.main()
