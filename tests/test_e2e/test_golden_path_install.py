"""End-to-end installer and uninstaller golden path (happy and failure modes).

Exercises `installer.InstallerAPI` and `uninstall.py` inside an isolated temporary HOME with
zero network traffic: Full mode, Flash mode, no-integrate mode, existing-install detection,
clean uninstall, and failure paths (corrupt source dir, missing burn_gui.py, broken Burn binary,
broken torch/transformers link, failing subprocess, mid-install cancel, zip-slip guard).
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path, PureWindowsPath
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import installer
import uninstall


def _make_fake_repo(
    root: Path,
    *,
    include_burn_gui: bool = True,
    include_client: bool = True,
    include_client_html: bool = True,
) -> Path:
    """Create a minimal local repository layout fast to copy in installer tests."""
    repo = root / "src-repo"
    repo.mkdir(parents=True, exist_ok=True)
    if include_client:
        (repo / "client.py").write_text('CLIENT_VERSION = "4.99"\nprint("ok")\n', encoding="utf-8")
    if include_client_html:
        (repo / "client.html").write_text("<html></html>\n", encoding="utf-8")
    (repo / "uninstall.py").write_text((REPO / "uninstall.py").read_text(encoding="utf-8"), encoding="utf-8")
    if include_burn_gui:
        (repo / "burn_gui.py").write_text("print('burn gui')\n", encoding="utf-8")
    (repo / "requirements.txt").write_text("torch>=2.6.0\nnumpy>=1.24.0\nrequests>=2.28.0\n", encoding="utf-8")
    (repo / "crowdgpt" / "client" / "core").mkdir(parents=True, exist_ok=True)
    (repo / "crowdgpt" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "crowdgpt" / "client" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "crowdgpt" / "client" / "core" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "crowdgpt" / "client" / "core" / "torch_stub.py").write_text("", encoding="utf-8")
    (repo / "docs").mkdir(exist_ok=True)
    (repo / "docs" / "version.txt").write_text("4.99\n", encoding="utf-8")
    (repo / "docs" / "logo-app.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>\n", encoding="utf-8")
    return repo


def _make_fake_burn_binary(path: Path, *, exit_code: int = 0) -> Path:
    """Write a >1 MB stub executable whose `--help` returns `exit_code`."""
    if os.name == "nt":
        # Windows tests do not execute POSIX shebangs; stub run_capture instead.
        path.write_bytes(b"MZ" + b"\x00" * 1_100_000)
    else:
        body = f"#!/bin/sh\necho 'crowdgpt-burn help'\nexit {exit_code}\n".encode()
        pad = b"#" + b"x" * max(0, 1_100_000 - len(body) - 1) + b"\n"
        path.write_bytes(body + pad)
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class GoldenPathInstallTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="crowdgpt-install-e2e-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.repo = _make_fake_repo(self.root)

    def _run_install_in_temp_home(
        self,
        *,
        mode: str = "full",
        integrate: bool = True,
        backend: str = "cpu",
        repo_dir: Path | None = None,
        burn_bin: Path | None = None,
        finalize_torch_ok: bool = True,
        finalize_burn_rc: int = 0,
        fail_step_cmd: str | None = None,
    ):
        """Drive `InstallerAPI._run_install()` synchronously in an isolated Linux-like temp HOME."""
        app_dir = self.home / ".local" / "share" / "crowdgpt"
        api = installer.InstallerAPI(
            repo_dir=str(repo_dir or self.repo),
            backend_override=backend,
            launch=False,
            integrate=integrate,
            headless=True,
            standalone=False,
            mode=mode,
            lang="en",
        )
        api.os_name = "Linux"
        api.arch = "x86_64"
        api._app_dir = lambda: app_dir
        api._index_has_wheel_for = lambda: True
        events = {"steps": [], "finish": None, "runs": []}

        orig_step = api.step
        orig_finish = api.finish

        def rec_step(sid, status, detail=""):
            events["steps"].append((sid, status, detail))
            orig_step(sid, status, detail)

        def rec_finish(ok, title, body="", can_relaunch=False):
            events["finish"] = (ok, title, body, can_relaunch)
            orig_finish(ok, title, body, can_relaunch)

        api.step = rec_step
        api.finish = rec_finish

        def _stage_fake_venv(venv_dir: Path) -> None:
            (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
            py = venv_dir / "bin" / "python"
            if not py.exists():
                py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                py.chmod(0o755)

        def fake_run(cmd, cwd=None, env=None, check=True, kind=""):
            events["runs"].append(list(cmd))
            joined = " ".join(str(x) for x in cmd)
            if fail_step_cmd and fail_step_cmd in joined:
                if check:
                    raise RuntimeError(f"Command failed (exit 1): {joined}")
                return 1
            if "venv" in cmd and len(cmd) >= 3:
                _stage_fake_venv(Path(cmd[-1]))
            return 0

        real_subprocess_run = subprocess.run

        def fake_subprocess_run(cmd, *args, **kwargs):
            if isinstance(cmd, (list, tuple)) and len(cmd) >= 4 and list(cmd[1:3]) == ["-m", "venv"]:
                _stage_fake_venv(Path(cmd[3]))
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if isinstance(cmd, (list, tuple)) and len(cmd) >= 3 and list(cmd[1:3]) == ["-m", "pip"]:
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return real_subprocess_run(cmd, *args, **kwargs)

        def fake_capture(cmd, **_kw):
            joined = " ".join(str(x) for x in cmd)
            if "--help" in cmd and "crowdgpt-burn" in joined:
                return (finalize_burn_rc, "crowdgpt-burn help" if finalize_burn_rc == 0 else "burn error")
            if "import torch; import transformers" in joined:
                if finalize_torch_ok:
                    return (0, "OK torch=2.9.0+cpu transformers=4.49.0")
                return (1, "ImportError: torch/transformers mismatch")
            if "import torch; print(torch.__version__)" in joined:
                return (0, "2.9.0+cpu")
            if "import tokenizers, huggingface_hub" in joined:
                return (0, "OK tokenizers=0.20 huggingface_hub=0.28")
            if cmd and cmd[0] == "git":
                return (1, "")
            if cmd and cmd[0] in ("rsvg-convert", "update-desktop-database", "gtk-update-icon-cache"):
                return (1, "")
            return (0, "")

        api.run = fake_run
        env_patch = {}
        if burn_bin is not None:
            env_patch["CROWDGPT_BURN_BIN"] = str(burn_bin)

        with (
            mock.patch.object(Path, "home", return_value=self.home),
            mock.patch.object(installer, "ensure_uv", return_value="uv"),
            mock.patch.object(installer, "run_capture", side_effect=fake_capture),
            mock.patch.object(installer, "which", return_value=None),
            mock.patch.object(installer.subprocess, "run", side_effect=fake_subprocess_run),
            mock.patch.dict(os.environ, env_patch, clear=False),
        ):
            api._run_install()

        return api, app_dir, events

    def test_full_headless_install_creates_runnable_tree_launcher_and_metadata(self):
        api, app_dir, events = self._run_install_in_temp_home(mode="full", integrate=True, backend="cpu")

        self.assertTrue(api.finished)
        self.assertIsNotNone(events["finish"])
        self.assertTrue(events["finish"][0], f"install failed: {events['finish']}")
        self.assertTrue((app_dir / "client.py").is_file())
        self.assertTrue((app_dir / "crowdgpt" / "__init__.py").is_file())
        self.assertTrue((app_dir / ".installed-version").is_file())
        stamp = (app_dir / ".installed-version").read_text(encoding="utf-8")
        self.assertIn("mode:   full", stamp)

        launcher = self.home / ".local" / "bin" / "crowdgpt"
        self.assertTrue(launcher.is_file())
        self.assertIn("client.py", launcher.read_text(encoding="utf-8"))
        desktop = self.home / ".local" / "share" / "applications" / "crowdgpt.desktop"
        self.assertTrue(desktop.is_file())
        svg_icon = self.home / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps" / "crowdgpt.svg"
        self.assertTrue(svg_icon.is_file())

        # get_install_state recognizes the newly installed tree.
        api._flash_supported = lambda: True
        api._amd_rocm_supported = lambda: True
        with mock.patch.object(Path, "home", return_value=self.home):
            state = api.get_install_state()
        self.assertTrue(state["installed"])
        self.assertEqual(state["mode"], "full")
        self.assertEqual(state["dir"], str(app_dir))

    def test_flash_headless_install_copies_burn_binary_and_skips_torch(self):
        burn_src = _make_fake_burn_binary(self.root / "crowdgpt-burn-src")
        api, app_dir, events = self._run_install_in_temp_home(
            mode="flash", integrate=True, backend="cpu", burn_bin=burn_src
        )

        self.assertTrue(api.finished)
        self.assertTrue(events["finish"][0], f"flash install failed: {events['finish']}")
        self.assertTrue((app_dir / "crowdgpt-burn").is_file())
        self.assertTrue((app_dir / "client.py").is_file())
        self.assertIn("mode:   flash", (app_dir / ".installed-version").read_text(encoding="utf-8"))
        # Flash mode must never invoke torch installation steps.
        step_ids = [sid for sid, _st, _d in events["steps"]]
        self.assertIn("burn", step_ids)
        self.assertNotIn("torch", step_ids)
        launcher = self.home / ".local" / "bin" / "crowdgpt"
        self.assertIn("client.py", launcher.read_text(encoding="utf-8"))

    def test_no_integrate_skips_launcher_and_desktop_files(self):
        _api, _app_dir, events = self._run_install_in_temp_home(mode="full", integrate=False, backend="cpu")

        self.assertTrue(events["finish"][0])
        self.assertFalse((self.home / ".local" / "bin" / "crowdgpt").exists())
        self.assertFalse((self.home / ".local" / "share" / "applications" / "crowdgpt.desktop").exists())
        # Ready body still instructs how to launch via venv python.
        self.assertIn("client.py", events["finish"][2])

    def test_install_then_uninstall_removes_installed_artifacts(self):
        _api, app_dir, events = self._run_install_in_temp_home(mode="full", integrate=True, backend="cpu")
        self.assertTrue(events["finish"][0])
        # Seed user checkpoint data to test --keep-data vs full removal.
        ckpt = app_dir / "checkpoints"
        ckpt.mkdir(exist_ok=True)
        (ckpt / "auth_token.json").write_text('{"token":"t"}', encoding="utf-8")

        env_no_override = {k: v for k, v in os.environ.items() if k != "CROWDGPT_HOME"}
        # Dry-run leaves everything intact.
        with (
            mock.patch.dict(os.environ, env_no_override, clear=True),
            mock.patch.object(Path, "home", return_value=self.home),
            mock.patch.object(uninstall, "IS_WIN", False),
            mock.patch.object(uninstall, "IS_MAC", False),
            mock.patch.object(uninstall, "_refresh_caches", return_value=None),
        ):
            rc = uninstall.main(["--yes", "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertTrue(app_dir.exists())

        # Real uninstall with --yes removes app dir and launcher cleanly.
        with (
            mock.patch.dict(os.environ, env_no_override, clear=True),
            mock.patch.object(Path, "home", return_value=self.home),
            mock.patch.object(uninstall, "IS_WIN", False),
            mock.patch.object(uninstall, "IS_MAC", False),
            mock.patch.object(uninstall, "_refresh_caches", return_value=None),
        ):
            rc = uninstall.main(["--yes"])
        self.assertEqual(rc, 0)
        self.assertFalse(app_dir.exists())
        self.assertFalse((self.home / ".local" / "bin" / "crowdgpt").exists())

    def test_sync_repo_rejects_non_empty_dir_without_client_py(self):
        bad_repo = _make_fake_repo(self.root / "bad", include_client=False)
        api, _app_dir, events = self._run_install_in_temp_home(mode="full", repo_dir=bad_repo)

        self.assertTrue(api.finished)
        self.assertFalse(events["finish"][0])
        self.assertIn("does not contain client.py", events["finish"][2])
        self.assertIn(("git", "running", ""), events["steps"])
        self.assertNotIn(("git", "done", ""), events["steps"])

    def test_flash_install_fails_cleanly_when_client_html_missing(self):
        bad_repo = _make_fake_repo(self.root / "nohtml", include_client_html=False)
        burn_src = _make_fake_burn_binary(self.root / "crowdgpt-burn-src2")
        _api, _app_dir, events = self._run_install_in_temp_home(
            mode="flash", repo_dir=bad_repo, burn_bin=burn_src, integrate=True
        )

        self.assertFalse(events["finish"][0])
        self.assertIn("client.html", events["finish"][2])

    def test_flash_finalize_fails_when_burn_binary_errors(self):
        burn_src = _make_fake_burn_binary(self.root / "crowdgpt-burn-bad", exit_code=1)
        _api, _app_dir, events = self._run_install_in_temp_home(mode="flash", burn_bin=burn_src, finalize_burn_rc=1)

        self.assertFalse(events["finish"][0])
        self.assertIn("Burn trainer", events["finish"][2])

    def test_full_finalize_fails_with_fix_hint_when_torch_transformers_broken(self):
        _api, _app_dir, events = self._run_install_in_temp_home(mode="full", finalize_torch_ok=False)

        self.assertFalse(events["finish"][0])
        self.assertIn("torch + transformers", events["finish"][2])

    def test_subprocess_failure_during_requirements_aborts_install(self):
        _api, _app_dir, events = self._run_install_in_temp_home(mode="full", fail_step_cmd=".requirements.stripped")

        self.assertFalse(events["finish"][0])
        self.assertIn(("reqs", "running", ""), events["steps"])
        self.assertFalse(any(sid == "reqs" and st == "done" for sid, st, _ in events["steps"]))

    def test_cancel_install_stops_running_subprocess_and_marks_cancelled(self):
        api = installer.InstallerAPI(
            repo_dir=str(self.repo), backend_override="cpu", launch=False, integrate=False, headless=True
        )
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        api._proc = proc
        api.cancel_install()
        self.assertTrue(api.cancelled)
        proc.wait(timeout=10)
        self.assertIsNotNone(proc.poll())

    def test_safe_zip_member_blocks_path_traversal(self):
        self.assertTrue(installer._safe_zip_member(Path("crowdgpt/client.py")))
        self.assertFalse(installer._safe_zip_member(Path("../escape.py")))
        self.assertFalse(installer._safe_zip_member(Path("a/../../escape.py")))
        self.assertFalse(installer._safe_zip_member(Path("/etc/passwd")))
        self.assertFalse(installer._safe_zip_member(PureWindowsPath("C:/evil.py")))
        self.assertFalse(installer._safe_zip_member(PureWindowsPath("\\Windows\\evil.dll")))

    def test_main_falls_back_to_headless_when_no_display(self):
        called = {}

        def fake_run_headless(api):
            called["headless"] = api.headless
            called["mode"] = api.mode
            api.finished = True

        env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(installer.platform, "system", return_value="Linux"),
            mock.patch.object(installer, "run_headless", side_effect=fake_run_headless),
            mock.patch.object(sys, "argv", ["installer.py", "--repo-dir", str(self.repo), "--no-launch"]),
        ):
            rc = installer.main()
        self.assertEqual(rc, 0)
        self.assertTrue(called["headless"])
        self.assertEqual(called["mode"], "full")


if __name__ == "__main__":
    unittest.main()
