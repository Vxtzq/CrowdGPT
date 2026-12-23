"""Installer requirements step: pip-cache bypass and transformers pin.

python -m unittest discover -s tests -p test_installer_requirements.py -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import installer


class NoCacheDirTest(unittest.TestCase):
    def test_pip_install_gets_no_cache_dir(self):
        cmd = installer._with_no_cache_dir(["python", "-m", "pip", "install", "-r", "requirements.txt"])
        self.assertEqual(cmd[4], "--no-cache-dir")

    def test_uv_pip_install_gets_no_cache_dir(self):
        cmd = installer._with_no_cache_dir(["uv", "pip", "install", "pywebview"])
        self.assertEqual(cmd[3], "--no-cache-dir")

    def test_not_duplicated_or_added_to_uninstall(self):
        self.assertEqual(
            installer._with_no_cache_dir(["python", "-m", "pip", "uninstall", "-y", "torch"])[3],
            "uninstall",
        )
        cmd = installer._with_no_cache_dir(["pip", "install", "--no-cache-dir", "x"])
        self.assertEqual(cmd.count("--no-cache-dir"), 1)


class TorchBelow26Test(unittest.TestCase):
    def test_old_torch_needs_pin(self):
        for ver in ("2.4.1+cpu", "2.5.1", "1.13.0"):
            self.assertTrue(installer._torch_below_2_6(ver), ver)

    def test_new_or_unknown_torch_does_not(self):
        for ver in ("2.6.0", "2.9.1+cu128", "", "unknown"):
            self.assertFalse(installer._torch_below_2_6(ver), ver)


class InstallRequirementsPinTest(unittest.TestCase):
    def _rendered(self, torch_ver):
        api = object.__new__(installer.InstallerAPI)
        api.headless = True
        api.torch_ver = torch_ver
        api.installed_venv_py = Path("python")
        seen = {}

        def fake_run(cmd, **_kw):
            seen["cmd"] = cmd
            seen["text"] = (Path(api.repo_dir) / ".requirements.stripped").read_text(encoding="utf-8")
            return 0

        api.run = fake_run
        with tempfile.TemporaryDirectory() as d, mock.patch.object(installer, "ensure_uv", return_value="/cached/uv"):
            api.repo_dir = Path(d)
            (api.repo_dir / "requirements.txt").write_text(
                "torch>=2.6.0\ntransformers\nnumpy>=1.24.0\n", encoding="utf-8"
            )
            api.install_requirements()
            self.assertEqual(
                seen["cmd"],
                [
                    "/cached/uv",
                    "pip",
                    "install",
                    "--python",
                    "python",
                    "-r",
                    str(Path(d) / ".requirements.stripped"),
                ],
            )
        return seen["text"]

    def test_directml_torch_pins_transformers_in_requirements(self):
        text = self._rendered("2.4.1+cpu")
        self.assertIn("transformers>=4.45,<5.0", text)
        self.assertNotIn("\ntransformers\n", "\n" + text)
        self.assertNotIn("torch>=2.6.0", text)

    def test_modern_torch_leaves_transformers_unpinned(self):
        text = self._rendered("2.9.1+cu128")
        self.assertIn("\ntransformers\n", "\n" + text)
        self.assertNotIn("<5.0", text)


if __name__ == "__main__":
    unittest.main()
