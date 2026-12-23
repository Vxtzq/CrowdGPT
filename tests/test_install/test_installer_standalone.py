"""Standalone installer: fetch the GitHub archive without git and stamp installs without git."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import installer


class DownloadGithubSourceTest(unittest.TestCase):
    def test_downloads_extracts_and_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            archive = root / "src.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("CrowdGPT-main/client.py", "print('ok')\n")
                zf.writestr("CrowdGPT-main/docs/version.txt", "9.9\n")
                zf.writestr("CrowdGPT-main/../evil.txt", "no\n")
            dest = root / "dest"
            logs = []
            installer.download_github_source(dest, log=lambda line, kind="": logs.append(line), url=archive.as_uri())
            self.assertTrue((dest / "client.py").is_file())
            self.assertEqual((dest / "docs" / "version.txt").read_text(), "9.9\n")
            self.assertFalse((root / "evil.txt").exists())
            self.assertTrue(logs)

    def test_missing_client_py_in_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            archive = root / "src.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("CrowdGPT-main/README.md", "no client\n")
            with self.assertRaisesRegex(RuntimeError, "client.py"):
                installer.download_github_source(root / "dest", url=archive.as_uri())

    def test_source_comes_from_the_release_branch(self):
        # `release` holds the signed releases; `main` is development, so an install from it would be
        # a development build that never updates.
        self.assertTrue(installer.GITHUB_SOURCE_URL.endswith("/archive/refs/heads/release.zip"))

    def test_standalone_sync_repo_fetches_source(self):
        api = object.__new__(installer.InstallerAPI)
        api.repo_dir = Path(tempfile.mkdtemp())
        api.standalone = True
        api.log = lambda *a, **k: None
        with mock.patch.object(installer, "download_github_source") as dl:
            api.sync_repo()
        dl.assert_called_once()
        self.assertEqual(dl.call_args.args[0], api.repo_dir)


class LaunchEnvironmentTest(unittest.TestCase):
    def test_scrubs_pyinstaller_library_paths(self):
        with (
            mock.patch.object(installer.sys, "frozen", True, create=True),
            mock.patch.dict(
                installer.os.environ,
                {
                    "LD_LIBRARY_PATH": "/tmp/_MEI123",
                    "LD_LIBRARY_PATH_ORIG": "/opt/original-libs",
                    "PYTHONHOME": "/tmp/_MEI123",
                },
                clear=False,
            ),
        ):
            env = installer._child_launch_env()
        self.assertEqual(env.get("LD_LIBRARY_PATH"), "/opt/original-libs")
        self.assertNotIn("PYTHONHOME", env)

    def test_removes_library_path_when_no_original_exists(self):
        with (
            mock.patch.object(installer.sys, "frozen", True, create=True),
            mock.patch.dict(installer.os.environ, {"LD_LIBRARY_PATH": "/tmp/_MEI123"}, clear=False),
        ):
            installer.os.environ.pop("LD_LIBRARY_PATH_ORIG", None)
            env = installer._child_launch_env()
        self.assertNotIn("LD_LIBRARY_PATH", env)


class InstalledStampWithoutGitTest(unittest.TestCase):
    def test_copy_tree_stamps_version_without_git(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src, dst = root / "src", root / "dst"
            (src / "docs").mkdir(parents=True)
            (src / "client.py").write_text("print('ok')\n")
            (src / "docs" / "version.txt").write_text("4.35\nsha256_clientpy: x\n")
            dst.mkdir()
            api = object.__new__(installer.InstallerAPI)
            with mock.patch.object(installer, "run_capture", return_value=(127, "git not found")):
                api._copy_tree(src, dst)
            stamp = (dst / ".installed-version").read_text()
            self.assertIn("version: 4.35", stamp)
            self.assertIn("source:", stamp)


class FrozenUninstallPythonTest(unittest.TestCase):
    def test_frozen_venv_base_python_reads_pyvenv_cfg_home(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            uv_py_dir = root / "uv-python"
            uv_py_dir.mkdir()
            uv_py = uv_py_dir / "python.exe"
            uv_py.write_text("", encoding="utf-8")
            venv = root / "app" / ".venv"
            venv.mkdir(parents=True)
            (venv / "pyvenv.cfg").write_text(f"home = {uv_py_dir}\n", encoding="utf-8")
            fake_exe = root / "CrowdGPT-Installer.exe"
            fake_exe.write_text("", encoding="utf-8")
            with (
                mock.patch.object(installer.sys, "frozen", True, create=True),
                mock.patch.object(installer.sys, "executable", str(fake_exe)),
                mock.patch.object(installer.sys, "_base_executable", str(fake_exe), create=True),
            ):
                self.assertEqual(installer._venv_base_python(venv), str(uv_py))
                self.assertEqual(installer._windows_base_python(venv), str(uv_py))

    def test_frozen_venv_base_python_prefers_base_executable_over_home(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            uv_py_dir = root / "uv-python"
            uv_py_dir.mkdir()
            base_exe = uv_py_dir / "python3.11"
            base_exe.write_text("", encoding="utf-8")
            venv = root / "app" / ".venv"
            venv.mkdir(parents=True)
            (venv / "pyvenv.cfg").write_text(
                f"home = {uv_py_dir}\nbase-executable = {base_exe}\n",
                encoding="utf-8",
            )
            fake_exe = root / "CrowdGPT-Installer"
            fake_exe.write_text("", encoding="utf-8")
            with (
                mock.patch.object(installer.sys, "frozen", True, create=True),
                mock.patch.object(installer.sys, "executable", str(fake_exe)),
                mock.patch.object(installer.sys, "_base_executable", str(fake_exe), create=True),
            ):
                self.assertEqual(installer._venv_base_python(venv), str(base_exe))

    def test_frozen_venv_base_python_falls_back_to_uv_python_find_when_venv_gone(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            uv_bin = root / "uv"
            uv_bin.write_text("", encoding="utf-8")
            uv_py = root / "python3.11"
            uv_py.write_text("", encoding="utf-8")
            fake_exe = root / "CrowdGPT-Installer"
            fake_exe.write_text("", encoding="utf-8")
            captured = []

            def fake_run(cmd, **kw):
                captured.append((cmd, kw))
                return 0, f"{uv_py}\n"

            with (
                mock.patch.object(installer.sys, "frozen", True, create=True),
                mock.patch.object(installer.sys, "executable", str(fake_exe)),
                mock.patch.dict(installer.os.environ, {"PYTHONHOME": "/tmp/_MEI"}, clear=False),
                mock.patch.object(installer, "which", side_effect=lambda b: str(uv_bin) if b == "uv" else None),
                mock.patch.object(installer, "run_capture", side_effect=fake_run),
            ):
                self.assertEqual(installer._venv_base_python(root / "missing-venv"), str(uv_py))
                self.assertEqual(installer._windows_base_python(root / "missing-venv"), str(uv_py))

            self.assertIn("--no-project", captured[0][0])
            self.assertNotIn("PYTHONHOME", captured[0][1]["env"])

    def test_frozen_find_external_python_excludes_venv_dir_and_tries_cached_uv(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            venv = root / "app" / ".venv"
            inside_py = venv / "Scripts" / "python.exe"
            inside_py.parent.mkdir(parents=True)
            inside_py.write_text("", encoding="utf-8")
            broken_uv = root / "broken-uv"
            broken_uv.write_text("", encoding="utf-8")
            uv_name = "uv.exe" if installer.os.name == "nt" else "uv"
            cached_uv = root / "cache" / "uv" / uv_name
            cached_uv.parent.mkdir(parents=True)
            cached_uv.write_text("", encoding="utf-8")
            ext_py = root / "uv-python" / "python.exe"
            ext_py.parent.mkdir(parents=True)
            ext_py.write_text("", encoding="utf-8")
            fake_exe = root / "CrowdGPT-Installer.exe"
            fake_exe.write_text("", encoding="utf-8")

            def fake_run(cmd, **_kw):
                if cmd[0] == str(broken_uv):
                    return 1, "old uv"
                return 0, f"{inside_py}\n{ext_py}\n"

            with (
                mock.patch.object(installer.sys, "frozen", True, create=True),
                mock.patch.object(installer.sys, "executable", str(fake_exe)),
                mock.patch.object(installer, "_installer_cache_dir", return_value=root / "cache"),
                mock.patch.object(
                    installer, "which", side_effect=lambda b: str(broken_uv) if b == "uv" else str(inside_py)
                ),
                mock.patch.object(installer, "run_capture", side_effect=fake_run),
            ):
                self.assertEqual(installer._venv_base_python(venv), str(ext_py))

    def test_frozen_venv_base_python_reads_stdlib_executable_key(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ext_py = root / "py311" / "python3.11"
            ext_py.parent.mkdir(parents=True)
            ext_py.write_text("", encoding="utf-8")
            venv = root / "app" / ".venv"
            venv.mkdir(parents=True)
            (venv / "pyvenv.cfg").write_text(f"executable = {ext_py}\n", encoding="utf-8")
            fake_exe = root / "CrowdGPT-Installer"
            fake_exe.write_text("", encoding="utf-8")
            with (
                mock.patch.object(installer.sys, "frozen", True, create=True),
                mock.patch.object(installer.sys, "executable", str(fake_exe)),
            ):
                self.assertEqual(installer._venv_base_python(venv), str(ext_py))

    def test_frozen_venv_base_python_skips_windowsapps_alias_and_raises_if_none(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_exe = root / "CrowdGPT-Installer.exe"
            fake_exe.write_text("", encoding="utf-8")
            store_alias = root / "Microsoft" / "WindowsApps" / "python.exe"
            store_alias.parent.mkdir(parents=True)
            store_alias.write_text("", encoding="utf-8")
            with (
                mock.patch.object(installer.sys, "frozen", True, create=True),
                mock.patch.object(installer.sys, "executable", str(fake_exe)),
                mock.patch.object(installer, "_installer_cache_dir", return_value=root / "cache"),
                mock.patch.object(
                    installer, "which", side_effect=lambda b: str(store_alias) if b == "python" else None
                ),
                mock.patch.object(Path, "home", return_value=root / "empty-home"),
                self.assertRaisesRegex(RuntimeError, "Python interpreter"),
            ):
                installer._venv_base_python(root / "missing-venv")

    def test_frozen_windows_integration_passes_app_venv_to_windows_base_python(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            app = root / "CrowdGPT"
            (app / ".venv" / "Scripts").mkdir(parents=True)
            (app / "client.py").write_text("CLIENT_VERSION = '0'\n", encoding="utf-8")
            (app / "icon.ico").write_bytes(b"ico")
            uv_dir = root / "uv-py"
            uv_dir.mkdir()
            uv_py = uv_dir / "python.exe"
            uv_py.write_text("", encoding="utf-8")
            uv_pyw = uv_dir / "pythonw.exe"
            uv_pyw.write_text("", encoding="utf-8")
            (app / ".venv" / "pyvenv.cfg").write_text(f"home = {uv_dir}\n", encoding="utf-8")
            fake_exe = root / "CrowdGPT-Installer.exe"
            fake_exe.write_text("", encoding="utf-8")

            api = installer.InstallerAPI(
                repo_dir=app,
                backend_override=None,
                launch=False,
                integrate=True,
                headless=True,
            )
            api.installed_app_dir = app
            api.installed_venv_py = app / ".venv" / "Scripts" / "python.exe"
            api.log = lambda *a, **k: None

            reg_vals = {}

            class _FakeKey:
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

            fake_winreg = mock.MagicMock()
            fake_winreg.CreateKey.return_value = _FakeKey()
            fake_winreg.SetValueEx.side_effect = lambda _k, name, _r, _t, val: reg_vals.__setitem__(name, val)

            with (
                mock.patch.object(installer.sys, "frozen", True, create=True),
                mock.patch.object(installer.sys, "executable", str(fake_exe)),
                mock.patch.object(installer.sys, "_base_executable", str(fake_exe), create=True),
                mock.patch.dict(installer.sys.modules, {"winreg": fake_winreg}),
                mock.patch.dict(installer.os.environ, {"APPDATA": str(root), "USERPROFILE": str(root)}),
                mock.patch.object(installer, "run_capture", return_value=(0, "")),
                mock.patch.object(installer, "_add_windows_user_path", return_value=True),
                mock.patch.object(installer, "_windows_cmd_path", side_effect=lambda p: p),
            ):
                api._install_windows_integration()

            cmd_text = (app / "bin" / "crowdgpt-uninstall.cmd").read_text(encoding="ascii")
            quiet_text = (app / "uninstall-quiet.bat").read_text(encoding="ascii")
            self.assertIn(str(uv_py), cmd_text)
            self.assertNotIn("CrowdGPT-Installer.exe", cmd_text)
            self.assertIn(str(uv_pyw), quiet_text)
            self.assertNotIn("CrowdGPT-Installer.exe", quiet_text)
            self.assertEqual(reg_vals["UninstallString"], f'"{uv_pyw}" "{app / "uninstall.py"}"')


if __name__ == "__main__":
    unittest.main()
