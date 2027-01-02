"""Uninstaller checks, run against a throwaway tree so the real install is never touched.

    python -m unittest tests.test_uninstaller -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import uninstall


def _fake_install(root: Path) -> Path:
    """The layout installer.py leaves behind, without the 2 GB of wheels."""
    app = root / "share" / "crowdgpt"
    (app / "checkpoints").mkdir(parents=True)
    (app / "checkpoints" / "models--CrowdGPT--Crowd-v1.5").mkdir()
    (app / "logs").mkdir()
    (app / ".venv" / "bin").mkdir(parents=True)
    for rel in ("client.py", "crowd_diloco.py", ".installed-version",
                "checkpoints/auth_token.json", "checkpoints/device_id.json",
                "logs/client.log", "logs/client.log.1", "CrowdGPT.pyw",
                "uninstall.py", "uninstall-quiet.bat", "icon.ico",
                ".venv/bin/python"):
        (app / rel).write_text("x")
    (app / ".venv" / "bin" / "python").chmod(0o755)

    bin_dir = root / "bin"
    bin_dir.mkdir()
    (bin_dir / "crowdgpt").write_text("#!/bin/sh\n")
    (bin_dir / "crowdgpt-uninstall").write_text("#!/bin/sh\n")
    apps = root / "applications"
    apps.mkdir()
    (apps / "crowdgpt.desktop").write_text("[Desktop Entry]\n")
    return app


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.app = _fake_install(self.root)
        self.addCleanup(self.tmp.cleanup)
        self._patches = [
            mock.patch.object(uninstall, "home", return_value=self.root),
            mock.patch.object(uninstall, "app_dir", return_value=self.app),
            mock.patch.object(uninstall, "integration_paths", return_value=[
                self.root / "bin" / "crowdgpt",
                self.root / "bin" / "crowdgpt-uninstall",
                self.root / "applications" / "crowdgpt.desktop",
            ]),
            mock.patch.object(uninstall, "IS_WIN", False),
            mock.patch.object(uninstall, "IS_MAC", False),
            mock.patch.object(uninstall, "_refresh_caches", lambda log: None),
        ]
        for p in self._patches:
            p.start()
            self.addCleanup(p.stop)

    def lines(self, **kw):
        out: list[str] = []
        rc = uninstall.remove(log=out.append, **kw)
        return rc, out


class GuardTest(_Base):
    def test_refuses_a_home_directory(self):
        with mock.patch.object(uninstall, "app_dir", return_value=self.root):
            self.assertFalse(uninstall.looks_like_install(self.root))

    def test_refuses_root(self):
        self.assertFalse(uninstall.looks_like_install(Path("/")))

    def test_accepts_a_real_tree(self):
        self.assertTrue(uninstall.looks_like_install(self.app))

    def test_accepts_a_marker_only_tree(self):
        (self.app / "client.py").unlink()
        self.assertTrue(uninstall.looks_like_install(self.app))

    def test_missing_dir_is_not_an_install(self):
        self.assertFalse(uninstall.looks_like_install(self.root / "nope"))

    def test_directory_that_exists_but_is_not_an_install_returns_2(self):
        stranger = self.root / "Documents"
        stranger.mkdir()
        with mock.patch.object(uninstall, "app_dir", return_value=stranger):
            rc, out = self.lines()
        self.assertEqual(rc, 2)
        self.assertTrue(stranger.exists())
        self.assertIn("not a CrowdGPT install", out[0])

    def test_nothing_installed_at_all_is_success(self):
        with mock.patch.object(uninstall, "app_dir", return_value=self.root / "nope"):
            rc, _ = self.lines()
        self.assertEqual(rc, 0)


class RemoveTest(_Base):
    def test_full_removal_takes_app_and_launchers(self):
        rc, out = self.lines()
        self.assertEqual(rc, 0)
        self.assertFalse(self.app.exists())
        self.assertFalse((self.root / "bin" / "crowdgpt").exists())
        self.assertFalse((self.root / "bin" / "crowdgpt-uninstall").exists())
        self.assertFalse((self.root / "applications" / "crowdgpt.desktop").exists())
        self.assertTrue(any("Left alone" in ln for ln in out))

    def test_keep_data_keeps_checkpoints_and_client_state(self):
        rc, _ = self.lines(keep_data=True)
        self.assertEqual(rc, 0)
        self.assertTrue((self.app / "checkpoints" / "models--CrowdGPT--Crowd-v1.5").is_dir())
        for name in ("checkpoints/auth_token.json", "checkpoints/device_id.json",
                     "logs/client.log", "logs/client.log.1"):
            self.assertTrue((self.app / name).is_file(), name)
        self.assertFalse((self.app / ".venv").exists())
        self.assertFalse((self.app / "client.py").exists())
        self.assertTrue(self.app.is_dir())

    def test_keep_data_leaves_nothing_else(self):
        self.lines(keep_data=True)
        left = {p.name for p in self.app.iterdir()}
        self.assertEqual(left, set(uninstall.KEEP_ON_DATA) | set(uninstall.KEEP_TO_FINISH))

    def test_keep_data_leaves_a_second_pass_possible(self):
        # The kept app directory must still be recognisable as an install, and the
        # uninstall command must still exist, or the checkpoints can only go by hand.
        self.lines(keep_data=True)
        self.assertTrue((self.app / "uninstall.py").is_file())
        self.assertTrue((self.app / ".installed-version").is_file())
        self.assertTrue((self.root / "bin" / "crowdgpt-uninstall").is_file())
        self.assertFalse((self.root / "bin" / "crowdgpt").exists())
        self.assertTrue(uninstall.looks_like_install(self.app))
        rc = uninstall.main(["--yes"])
        self.assertEqual(rc, 0)
        self.assertFalse(self.app.exists())
        self.assertFalse((self.root / "bin" / "crowdgpt-uninstall").exists())

    def test_dry_run_touches_nothing(self):
        before = sorted(str(p) for p in self.root.rglob("*"))
        rc, out = self.lines(dry_run=True)
        self.assertEqual(rc, 0)
        self.assertEqual(before, sorted(str(p) for p in self.root.rglob("*")))
        self.assertTrue(any("would remove" in ln for ln in out))
        self.assertTrue(any("would keep" in ln for ln in out))

    def test_dry_run_reports_kept_entries_when_keep_data(self):
        _, out = self.lines(dry_run=True, keep_data=True)
        self.assertTrue(any("would keep" in ln and "checkpoints" in ln for ln in out))
        self.assertTrue(any("would keep" in ln and "logs" in ln for ln in out))

    def test_symlinked_app_dir_unlinks_the_link_only(self):
        target = self.root / "real"
        target.mkdir()
        (target / "client.py").write_text("x")
        link = self.root / "link"
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("creating a symlink is not permitted here (on Windows it needs Developer Mode or admin)")
        with mock.patch.object(uninstall, "app_dir", return_value=link):
            rc, _ = self.lines()
        self.assertEqual(rc, 0)
        self.assertFalse(link.is_symlink())
        self.assertTrue((target / "client.py").is_file())

    def test_partial_install_with_only_a_venv_is_removed(self):
        # The installer builds venv/ before copying the sources, so a run killed early
        # leaves exactly this: a directory, a venv, no client.py.
        for p in self.app.iterdir():
            if not p.is_dir() or p.name != ".venv":
                if p.is_dir():
                    import shutil
                    shutil.rmtree(p)
                else:
                    p.unlink()
        (self.app / "client.py").unlink(missing_ok=True)
        (self.app / ".installed-version").unlink(missing_ok=True)
        rc, _ = self.lines()
        self.assertEqual(rc, 0)
        self.assertFalse(self.app.exists())

    def test_empty_directory_is_refused_not_deleted(self):
        import shutil
        for p in self.app.iterdir():
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        rc, _ = self.lines()
        self.assertEqual(rc, 2)
        self.assertTrue(self.app.is_dir())


class LayoutTest(unittest.TestCase):
    """The removal list must name what installer.py writes, including itself."""

    def test_linux_paths_cover_launcher_and_uninstaller(self):
        with mock.patch.object(uninstall, "IS_WIN", False), \
             mock.patch.object(uninstall, "IS_MAC", False):
            names = [p.name for p in uninstall.integration_paths()]
        self.assertIn("crowdgpt", names)
        self.assertIn("crowdgpt-uninstall", names)
        self.assertIn("crowdgpt.desktop", names)

    def test_macos_paths_cover_bundle_and_uninstaller(self):
        with mock.patch.object(uninstall, "IS_WIN", False), \
             mock.patch.object(uninstall, "IS_MAC", True):
            paths = [str(p) for p in uninstall.integration_paths()]
        self.assertTrue(any(p.endswith("CrowdGPT.app") for p in paths))
        self.assertTrue(any(p.endswith("crowdgpt-uninstall") for p in paths))

    def test_windows_paths_cover_shortcuts_and_commands(self):
        with mock.patch.object(uninstall, "IS_WIN", True):
            paths = uninstall.integration_paths()
        self.assertEqual([p.name for p in paths].count("CrowdGPT.lnk"), 2)
        self.assertIn("crowdgpt.cmd", [p.name for p in paths])
        self.assertIn("crowdgpt-uninstall.cmd", [p.name for p in paths])
        self.assertEqual(len(paths), 4)
        self.assertTrue(all(p.suffix in (".lnk", ".cmd") for p in paths))

    def test_server_state_dir_variable_is_ignored(self):
        # CROWDGPT_HOME is the coordinator's state directory, never the client install.
        with mock.patch.object(uninstall, "IS_WIN", False), \
             mock.patch.object(uninstall, "IS_MAC", False), \
             mock.patch.dict("os.environ", {"CROWDGPT_HOME": "/srv/crowdgpt-server"}):
            os.environ.pop("CROWDGPT_CLIENT_HOME", None)
            self.assertEqual(uninstall.app_dir(),
                             uninstall.home() / ".local" / "share" / "crowdgpt")

    def test_client_home_variable_overrides(self):
        with mock.patch.dict("os.environ", {"CROWDGPT_CLIENT_HOME": "/tmp/cg-client"}):
            self.assertEqual(uninstall.app_dir(), Path("/tmp/cg-client").resolve())

    def test_hf_cache_follows_hf_home(self):
        with mock.patch.dict("os.environ", {"HF_HOME": "/tmp/hf"}):
            self.assertEqual(uninstall._hf_cache(), Path("/tmp/hf"))


class CliTest(_Base):
    def test_yes_skips_the_prompt(self):
        with mock.patch("builtins.input", side_effect=AssertionError("prompted")):
            rc = uninstall.main(["--yes"])
        self.assertEqual(rc, 0)
        self.assertFalse(self.app.exists())

    def test_no_gui_without_yes_prompts_and_cancels(self):
        with mock.patch("builtins.input", return_value="no"):
            rc = uninstall.main(["--no-gui"])
        self.assertEqual(rc, 1)
        self.assertTrue((self.app / "client.py").is_file())

    def test_list_alias_removes_nothing(self):
        rc = uninstall.main(["--list"])
        self.assertEqual(rc, 0)
        self.assertTrue((self.app / "client.py").is_file())

    def test_no_tty_opens_the_gui_and_a_missing_tk_falls_back(self):
        with mock.patch.object(uninstall.sys.stdin, "isatty", return_value=False), \
             mock.patch.object(uninstall, "gui", return_value=0) as g, \
             mock.patch("builtins.input", side_effect=EOFError):
            rc = uninstall.main([])
        self.assertEqual(rc, 0)
        g.assert_called_once()
        self.assertTrue((self.app / "client.py").is_file())


class GuiExitCodeTest(_Base):
    def _run_gui(self, *, click_uninstall: bool, confirm: bool = True,
                 remove_return: int = 0, remove_exc: Exception | None = None):
        buttons = {}
        log_lines = []
        errors = []
        scheduled = []

        class _Widget:
            def __init__(self, *args, **kwargs):
                self.kwargs = dict(kwargs)
                self.state = kwargs.get("state", "normal")

            def pack(self, *args, **kwargs):
                return None

            def configure(self, **kwargs):
                self.kwargs.update(kwargs)
                if "state" in kwargs:
                    self.state = kwargs["state"]

            def cget(self, key):
                return "#fff"

            def insert(self, _pos, text):
                log_lines.append(text)

            def see(self, _pos):
                return None

        class _Button(_Widget):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                buttons[kwargs.get("text", "")] = self

        class _Root(_Widget):
            def title(self, *_): pass
            def resizable(self, *_): pass
            def eval(self, *_): pass
            def update_idletasks(self): pass
            def destroy(self): pass

            def after(self, ms, cb):
                scheduled.append((ms, cb))

            def mainloop(self):
                if click_uninstall:
                    buttons["Uninstall"].kwargs["command"]()

        class _BoolVar:
            def __init__(self, value=False):
                self._val = value

            def get(self):
                return self._val

        fake_mb = types.ModuleType("tkinter.messagebox")
        fake_mb.askyesno = lambda *_a, **_k: confirm
        fake_mb.showerror = lambda title, msg: errors.append((title, msg))

        fake_tk = types.ModuleType("tkinter")
        fake_tk.Tk = _Root
        fake_tk.Label = _Widget
        fake_tk.Checkbutton = _Widget
        fake_tk.Text = _Widget
        fake_tk.Frame = _Widget
        fake_tk.Button = _Button
        fake_tk.BooleanVar = _BoolVar
        fake_tk.messagebox = fake_mb

        def _fake_remove(**kwargs):
            if remove_exc is not None:
                raise remove_exc
            return remove_return

        with mock.patch.dict(sys.modules, {"tkinter": fake_tk, "tkinter.messagebox": fake_mb}), \
             mock.patch.object(uninstall, "remove", side_effect=_fake_remove):
            rc = uninstall.gui()
        return rc, log_lines, errors, scheduled, buttons

    def test_gui_cancel_returns_1(self):
        rc, logs, errors, scheduled, _ = self._run_gui(click_uninstall=False)
        self.assertEqual(rc, 1)
        self.assertEqual(errors, [])
        self.assertEqual(scheduled, [])
        self.assertEqual(logs, [])

    def test_gui_confirm_no_returns_1_without_calling_remove(self):
        rc, logs, errors, scheduled, _ = self._run_gui(
            click_uninstall=True, confirm=False, remove_exc=AssertionError("should not run"))
        self.assertEqual(rc, 1)
        self.assertEqual(errors, [])
        self.assertEqual(scheduled, [])
        self.assertEqual(logs, [])

    def test_gui_success_returns_0_and_closes(self):
        rc, logs, errors, scheduled, _ = self._run_gui(click_uninstall=True, remove_return=0)
        self.assertEqual(rc, 0)
        self.assertEqual(errors, [])
        self.assertTrue(any("Done." in ln for ln in logs))
        self.assertEqual(len(scheduled), 1)

    def test_gui_refused_returns_2_and_stays_open(self):
        rc, logs, errors, scheduled, buttons = self._run_gui(click_uninstall=True, remove_return=2)
        self.assertEqual(rc, 2)
        self.assertEqual(len(errors), 1)
        self.assertEqual(scheduled, [])
        self.assertFalse(any("Done." in ln for ln in logs))
        self.assertEqual(buttons["Uninstall"].state, "normal")
        self.assertEqual(buttons["Cancel"].state, "normal")

    def test_gui_exception_returns_1_and_re_enables_buttons(self):
        rc, _logs, errors, scheduled, buttons = self._run_gui(
            click_uninstall=True, remove_exc=OSError("disk locked"))
        self.assertEqual(rc, 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("disk locked", errors[0][1])
        self.assertEqual(scheduled, [])
        self.assertEqual(buttons["Uninstall"].state, "normal")
        self.assertEqual(buttons["Cancel"].state, "normal")


if __name__ == "__main__":
    unittest.main()
