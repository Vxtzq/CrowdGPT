"""Standalone installer: fetch the GitHub archive without git and stamp installs without git."""

from __future__ import annotations

import io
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


if __name__ == "__main__":
    unittest.main()
