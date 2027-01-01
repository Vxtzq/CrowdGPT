"""Windows `crowdgpt` command: installer wrappers, user-PATH entry, uninstaller cleanup.

Runs on any OS: winreg is replaced by a fake module, so no real registry is touched.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import installer  # noqa: E402
import uninstall  # noqa: E402

CROWDGPT_CMD = (b'@echo off\r\n'
                b'"%~dp0..\\.venv\\Scripts\\python.exe" "%~dp0..\\client.py" %*\r\n')
BASE_PYTHON = r"C:\Users\demo\AppData\Roaming\uv\python\cpython-3.11-windows-x86_64-none\python.exe"
UNINSTALL_CMD = (
    b'@echo off\r\n'
    b'if not exist "%~dp0..\\.venv\\Scripts\\python.exe" goto no_venv\r\n'
    b'"%~dp0..\\.venv\\Scripts\\python.exe" "%~dp0..\\uninstall.py" %*\r\n'
    b'exit /b %ERRORLEVEL%\r\n'
    b':no_venv\r\n' +
    f'"{BASE_PYTHON}" "%~dp0..\\uninstall.py" %*\r\n'.encode("ascii") +
    b'exit /b %ERRORLEVEL%\r\n')


class _FakeKey:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeWinreg(types.ModuleType):
    HKEY_CURRENT_USER = "HKCU"
    REG_SZ = 1
    REG_EXPAND_SZ = 2
    REG_DWORD = 4
    KEY_READ = 0x20019
    KEY_SET_VALUE = 0x0002

    def __init__(self, value="", regtype=2):
        super().__init__("winreg")
        self.value = value
        self.regtype = regtype
        self.path_writes = []
        self.uninstall = {}

    def OpenKey(self, *args):
        return _FakeKey()

    def CreateKeyEx(self, *args):
        return _FakeKey()

    def CreateKey(self, *args):
        return _FakeKey()

    def QueryValueEx(self, key, name):
        if name == "Path" and self.regtype is not None:
            return self.value, self.regtype
        raise FileNotFoundError(name)

    def SetValueEx(self, key, name, reserved, regtype, value):
        if name == "Path":
            self.value, self.regtype = value, regtype
            self.path_writes.append((value, regtype))
        else:
            self.uninstall[name] = value


class InstallerPathTests(unittest.TestCase):
    ENTRY = r"C:\Users\demo\AppData\Local\CrowdGPT\bin"

    def test_adds_missing_entry_at_the_end(self):
        new, changed = installer._windows_path_with_entry(r"C:\Windows;C:\Tools", self.ENTRY)
        self.assertTrue(changed)
        self.assertEqual(new, r"C:\Windows;C:\Tools;" + self.ENTRY)

    def test_adds_to_empty_path(self):
        self.assertEqual(installer._windows_path_with_entry("", self.ENTRY), (self.ENTRY, True))
        self.assertEqual(installer._windows_path_with_entry(";", self.ENTRY), (self.ENTRY, True))

    def test_present_entry_is_not_duplicated(self):
        for existing in (self.ENTRY, self.ENTRY.lower() + "\\", '"' + self.ENTRY + '"'):
            with self.subTest(existing=existing):
                value = r"C:\Windows;" + existing
                self.assertEqual(installer._windows_path_with_entry(value, self.ENTRY), (value, False))

    def test_env_var_entry_counts_as_present(self):
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": r"C:\Users\demo\AppData\Local"}):
            value = r"C:\Windows;%LOCALAPPDATA%\CrowdGPT\bin"
            self.assertEqual(installer._windows_path_with_entry(value, self.ENTRY), (value, False))


class InstallerUserPathTests(unittest.TestCase):
    def test_add_writes_path_and_broadcasts(self):
        fake = _FakeWinreg(r"C:\Windows;C:\Tools", 2)
        with mock.patch.dict(sys.modules, {"winreg": fake}), \
             mock.patch.object(installer, "_broadcast_environment_change") as broadcast:
            added = installer._add_windows_user_path(r"C:\CrowdGPT\bin")
        self.assertTrue(added)
        self.assertEqual(fake.path_writes, [(r"C:\Windows;C:\Tools;C:\CrowdGPT\bin", 2)])
        broadcast.assert_called_once()

    def test_already_present_does_not_write(self):
        fake = _FakeWinreg(r"C:\Windows;c:\crowdgpt\BIN", 2)
        with mock.patch.dict(sys.modules, {"winreg": fake}), \
             mock.patch.object(installer, "_broadcast_environment_change") as broadcast:
            added = installer._add_windows_user_path(r"C:\CrowdGPT\bin")
        self.assertFalse(added)
        self.assertEqual(fake.path_writes, [])
        broadcast.assert_not_called()

    def test_missing_path_value_creates_it_as_expand_sz(self):
        fake = _FakeWinreg("", None)
        with mock.patch.dict(sys.modules, {"winreg": fake}), \
             mock.patch.object(installer, "_broadcast_environment_change"):
            added = installer._add_windows_user_path(r"C:\CrowdGPT\bin")
        self.assertTrue(added)
        self.assertEqual(fake.path_writes, [(r"C:\CrowdGPT\bin", 2)])

    def test_preserves_existing_value_type(self):
        fake = _FakeWinreg(r"C:\Windows", 1)
        with mock.patch.dict(sys.modules, {"winreg": fake}), \
             mock.patch.object(installer, "_broadcast_environment_change"):
            installer._add_windows_user_path(r"C:\CrowdGPT\bin")
        self.assertEqual(fake.path_writes, [(r"C:\Windows;C:\CrowdGPT\bin", 1)])


class WindowsInstallIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.app = self.root / "CrowdGPT"
        (self.app / ".venv" / "Scripts").mkdir(parents=True)
        (self.app / "client.py").write_text("CLIENT_VERSION = '0'\n", encoding="utf-8")
        (self.app / "icon.ico").write_bytes(b"ico")
        self.roaming = self.root / "roaming"
        self.user = self.root / "user"
        self.roaming.mkdir()
        self.user.mkdir()
        env = {"APPDATA": str(self.roaming), "USERPROFILE": str(self.user)}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.api = installer.InstallerAPI(
            repo_dir=self.app, backend_override=None, launch=False, integrate=True, headless=True,
        )
        self.api.installed_app_dir = self.app
        self.api.installed_venv_py = self.app / ".venv" / "Scripts" / "python.exe"
        self.logs = []
        self.api.log = lambda line, kind="": self.logs.append((line, kind))

    def _run(self, fake=None, add_path=None, base_python=BASE_PYTHON):
        fake = fake or _FakeWinreg(r"C:\Windows", 2)
        self.fake = fake
        patches = [
            mock.patch.dict(sys.modules, {"winreg": fake}),
            mock.patch.object(installer, "run_capture", return_value=(0, "")),
            mock.patch.object(installer, "_broadcast_environment_change"),
            mock.patch.object(installer, "_windows_base_python", return_value=base_python),
        ]
        if add_path is not None:
            patches.append(mock.patch.object(installer, "_add_windows_user_path", add_path))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.api._install_windows_integration()
        return fake

    def test_writes_both_command_wrappers_as_ascii_crlf(self):
        self._run()
        for name, expected in (("crowdgpt.cmd", CROWDGPT_CMD), ("crowdgpt-uninstall.cmd", UNINSTALL_CMD)):
            with self.subTest(name=name):
                data = (self.app / "bin" / name).read_bytes()
                self.assertEqual(data, expected)
                expected.decode("ascii")
                self.assertNotIn(b"\n", data.replace(b"\r\n", b""))

    def test_flash_install_launches_burn_from_both_entry_points(self):
        self.api.mode = "flash"
        (self.app / "burn_gui.py").touch()
        self._run()
        self.assertEqual((self.app / "bin" / "crowdgpt.cmd").read_bytes(),
                         CROWDGPT_CMD.replace(b"client.py", b"burn_gui.py"))
        self.assertIn(repr(str(self.app / "burn_gui.py")),
                      (self.app / "CrowdGPT.pyw").read_text(encoding="utf-8"))

    def test_launcher_and_shortcut_quote_apostrophes_and_dollar_signs(self):
        tricky_app = self.root / "O'Connor" / "a$b" / "CrowdGPT"
        (tricky_app / ".venv" / "Scripts").mkdir(parents=True)
        (tricky_app / "client.py").write_text("CLIENT_VERSION = '0'\n", encoding="utf-8")
        (tricky_app / "icon.ico").write_bytes(b"ico")
        tricky_roaming = self.root / "O'Connor" / "Roaming"
        tricky_user = self.root / "O'Connor" / "User"
        tricky_roaming.mkdir(parents=True)
        (tricky_user / "Desktop").mkdir(parents=True)

        self.api.installed_app_dir = tricky_app
        self.api.installed_venv_py = tricky_app / ".venv" / "Scripts" / "python.exe"
        ps_scripts = []

        def capture_ps(cmd, **_kw):
            if cmd and cmd[0] == "powershell" and "-Command" in cmd:
                ps_scripts.append(cmd[cmd.index("-Command") + 1])
            return 0, ""

        fake = _FakeWinreg(r"C:\Windows", 2)
        with mock.patch.dict(os.environ, {"APPDATA": str(tricky_roaming), "USERPROFILE": str(tricky_user)}), \
             mock.patch.dict(sys.modules, {"winreg": fake}), \
             mock.patch.object(installer, "run_capture", side_effect=capture_ps), \
             mock.patch.object(installer, "_broadcast_environment_change"), \
             mock.patch.object(installer, "_windows_base_python", return_value=BASE_PYTHON):
            self.api._install_windows_integration()

        pyw_src = (tricky_app / "CrowdGPT.pyw").read_text(encoding="utf-8")
        code = compile(pyw_src, str(tricky_app / "CrowdGPT.pyw"), "exec")
        called = {}
        fake_os = types.SimpleNamespace(chdir=lambda p: called.__setitem__("chdir", p))
        fake_runpy = types.SimpleNamespace(
            run_path=lambda p, run_name=None: called.__setitem__("run_path", (p, run_name)),
        )
        fake_sys = types.SimpleNamespace(argv=["CrowdGPT.pyw", "--headless"])
        builtins_map = __builtins__ if isinstance(__builtins__, dict) else vars(__builtins__)
        ns = {
            "__builtins__": {
                **builtins_map,
                "__import__": lambda name, *a, **k: {"os": fake_os, "sys": fake_sys, "runpy": fake_runpy}[name],
            }
        }
        exec(code, ns)
        self.assertEqual(called["chdir"], str(tricky_app))
        self.assertEqual(called["run_path"], (str(tricky_app / "client.py"), "__main__"))
        self.assertEqual(fake_sys.argv, [str(tricky_app / "client.py"), "--headless"])

        self.assertTrue(ps_scripts)
        for ps in ps_scripts:
            self.assertIn("O''Connor", ps)
            self.assertIn("a$b", ps)
            self.assertNotIn(f'"{tricky_app}"', ps)
            if os.name == "nt":
                script_path = self.root / "shortcut-to-parse.ps1"
                script_path.write_text(ps, encoding="utf-8-sig")
                parse_cmd = (
                    "$ErrorActionPreference = 'Stop'; $tokens = $null; $errs = $null; "
                    "[void][System.Management.Automation.Language.Parser]::ParseFile("
                    "$env:CROWDGPT_TEST_PS_SCRIPT, [ref]$tokens, [ref]$errs); "
                    "if ($errs.Count -gt 0) { $errs | ForEach-Object { $_.Message }; exit 1 }"
                )
                # PowerShell has taken over 30 s on a CI runner.
                proc = subprocess.run(
                    ["powershell", "-NoProfile", "-NonInteractive", "-Command", parse_cmd],
                    env={**os.environ, "CROWDGPT_TEST_PS_SCRIPT": str(script_path)},
                    stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    @unittest.skipUnless(os.name == "nt", "runs the generated .cmd through cmd.exe")
    def test_uninstall_command_works_after_venv_is_removed(self):
        self._run(base_python=sys.executable)
        (self.app / "uninstall.py").write_text(
            "import sys\nprint('ARGS=' + '|'.join(sys.argv[1:]))\nsys.exit(3)\n",
            encoding="utf-8")
        wrapper = self.app / "bin" / "crowdgpt-uninstall.cmd"
        result = subprocess.run(
            ["cmd.exe", "/d", "/c", "call", str(wrapper), "hello world", "--keep-data"],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertIn("ARGS=hello world|--keep-data", result.stdout)

    def test_settings_entry_and_quiet_script_use_base_pythonw(self):
        uv = self.root / "uv"
        uv.mkdir()
        base = uv / "python.exe"
        base.write_text("", encoding="utf-8")
        pyw = uv / "pythonw.exe"
        pyw.write_text("", encoding="utf-8")
        with mock.patch.object(installer, "_windows_cmd_path", side_effect=lambda p: p):
            fake = self._run(base_python=str(base))
        quiet = (self.app / "uninstall-quiet.bat").read_bytes()
        expected_quiet = (b'@echo off\r\n' +
                          f'start "" "{pyw}" "%~dp0uninstall.py" --yes\r\n'.encode("ascii") +
                          b'exit /b\r\n')
        self.assertEqual(quiet, expected_quiet)
        self.assertEqual(fake.uninstall["UninstallString"],
                         f'"{pyw}" "{self.app / "uninstall.py"}"')

    def test_adds_bin_dir_to_user_path_and_logs_the_command(self):
        fake = self._run()
        bin_dir = str(self.app / "bin")
        self.assertEqual(fake.path_writes, [(r"C:\Windows;" + bin_dir, 2)])
        self.assertTrue(any("Command: crowdgpt" in line and kind == "ok" for line, kind in self.logs))

    def test_already_on_path_is_not_duplicated(self):
        bin_dir = str(self.app / "bin")
        fake = self._run(_FakeWinreg(r"C:\Windows;" + bin_dir.upper(), 2))
        self.assertEqual(fake.path_writes, [])

    def test_path_error_warns_but_wrappers_and_registry_continue(self):
        fake = self._run(add_path=mock.Mock(side_effect=PermissionError("denied")))
        self.assertTrue((self.app / "bin" / "crowdgpt.cmd").is_file())
        self.assertTrue(any(kind == "warn" and "PATH" in line and "denied" in line
                            for line, kind in self.logs))
        self.assertIn("UninstallString", fake.uninstall)


class UninstallerPathTests(unittest.TestCase):
    def test_removes_only_our_entry(self):
        new, changed = uninstall._windows_path_without_entry(
            r"C:\A;C:\CrowdGPT\bin;C:\B", r"C:\CrowdGPT\bin")
        self.assertEqual((new, changed), (r"C:\A;C:\B", True))

    def test_case_quotes_and_trailing_slash_variants(self):
        value = r'C:\A;"c:\crowdgpt\BIN\";C:\B'
        self.assertEqual(uninstall._windows_path_without_entry(value, r"C:\CrowdGPT\bin"),
                         (r"C:\A;C:\B", True))

    def test_absent_entry_is_unchanged(self):
        value = r"C:\A;C:\B"
        self.assertEqual(uninstall._windows_path_without_entry(value, r"C:\CrowdGPT\bin"),
                         (value, False))

    def test_only_entry_gives_empty_path(self):
        self.assertEqual(uninstall._windows_path_without_entry(
            r"C:\CrowdGPT\bin", r"C:\CrowdGPT\bin"), ("", True))

    def test_env_var_entry_is_matched(self):
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": r"C:\Users\demo\AppData\Local"}):
            self.assertEqual(uninstall._windows_path_without_entry(
                r"C:\A;%LOCALAPPDATA%\CrowdGPT\bin;C:\B", r"C:\Users\demo\AppData\Local\CrowdGPT\bin"),
                (r"C:\A;C:\B", True))


class WindowsRemoveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.app = self.root / "Local" / "CrowdGPT"
        (self.app / "bin").mkdir(parents=True)
        (self.app / "client.py").write_text("x", encoding="utf-8")
        (self.app / "checkpoints").mkdir()
        (self.app / "bin" / "crowdgpt.cmd").write_bytes(CROWDGPT_CMD)
        (self.app / "bin" / "crowdgpt-uninstall.cmd").write_bytes(UNINSTALL_CMD)
        self.roaming = self.root / "roaming"
        self.user = self.root / "user"
        self.start_menu = self.roaming / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        self.start_menu.mkdir(parents=True)
        (self.user / "Desktop").mkdir(parents=True)
        self.shortcuts = [self.start_menu / "CrowdGPT.lnk", self.user / "Desktop" / "CrowdGPT.lnk"]
        for lnk in self.shortcuts:
            lnk.write_bytes(b"lnk")
        patches = [
            mock.patch.object(uninstall, "IS_WIN", True),
            mock.patch.object(uninstall, "IS_MAC", False),
            mock.patch.object(uninstall, "app_dir", return_value=self.app),
            mock.patch.dict(os.environ, {"APPDATA": str(self.roaming), "USERPROFILE": str(self.user)}),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _remove(self, fake, **kwargs):
        out = []
        with mock.patch.dict(sys.modules, {"winreg": fake}), \
             mock.patch.object(uninstall, "_broadcast_environment_change") as broadcast, \
             mock.patch.object(uninstall, "_windows_self_delete") as self_delete, \
             mock.patch.object(uninstall, "_windows_base_python", return_value=BASE_PYTHON):
            rc = uninstall.remove(log=out.append, **kwargs)
        return rc, out, broadcast, self_delete

    def test_full_removal_deletes_wrappers_and_path_entry(self):
        fake = _FakeWinreg(f"{self.app / 'bin'};C:\\Keep", 2)
        rc, out, broadcast, self_delete = self._remove(fake)
        self.assertEqual(rc, 0)
        self.assertFalse((self.app / "bin" / "crowdgpt.cmd").exists())
        # The uninstall wrapper may be running this batch file; the deferred job removes it.
        self.assertTrue((self.app / "bin" / "crowdgpt-uninstall.cmd").exists())
        self.assertEqual(fake.value, r"C:\Keep")
        self.assertEqual(fake.path_writes, [(r"C:\Keep", 2)])
        broadcast.assert_called_once()
        self_delete.assert_called_once()
        self.assertTrue(any("removed" in ln and "user PATH" in ln for ln in out))

    def test_dry_run_reports_but_does_not_write(self):
        fake = _FakeWinreg(f"{self.app / 'bin'};C:\\Keep", 2)
        before = fake.value
        rc, out, broadcast, self_delete = self._remove(fake, dry_run=True)
        self.assertEqual(rc, 0)
        self.assertEqual(fake.path_writes, [])
        self.assertEqual(fake.value, before)
        self.assertTrue((self.app / "bin" / "crowdgpt.cmd").exists())
        self.assertTrue(any("would remove" in ln and "user PATH" in ln for ln in out))
        broadcast.assert_not_called()
        self_delete.assert_not_called()

    def test_absent_entry_is_not_rewritten(self):
        fake = _FakeWinreg(r"C:\Keep", 2)
        rc, _, broadcast, _ = self._remove(fake)
        self.assertEqual(rc, 0)
        self.assertEqual(fake.path_writes, [])
        broadcast.assert_not_called()

    def test_hand_deleted_tree_still_cleans_wrappers_and_path(self):
        (self.app / "client.py").unlink()
        fake = _FakeWinreg(f"{self.app / 'bin'};C:\\Keep", 2)
        rc, _, _, self_delete = self._remove(fake)
        self.assertEqual(rc, 2)
        self.assertFalse((self.app / "bin" / "crowdgpt.cmd").exists())
        self.assertEqual(fake.value, r"C:\Keep")
        self_delete.assert_not_called()

    def test_keep_data_keeps_uninstall_command_and_path_entry(self):
        fake = _FakeWinreg(f"{self.app / 'bin'};C:\\Keep", 2)
        rc, out, broadcast, _ = self._remove(fake, keep_data=True)
        self.assertEqual(rc, 0)
        self.assertFalse((self.app / "bin" / "crowdgpt.cmd").exists())
        self.assertTrue((self.app / "bin" / "crowdgpt-uninstall.cmd").exists())
        self.assertEqual(fake.value, f"{self.app / 'bin'};C:\\Keep")
        self.assertEqual(fake.path_writes, [])
        broadcast.assert_not_called()
        self.assertTrue(any("kept" in ln and "crowdgpt-uninstall.cmd" in ln for ln in out))
        self.assertEqual(fake.uninstall["UninstallString"],
                         f'"{BASE_PYTHON}" "{self.app / "uninstall.py"}"')

    def _run_deferred_script(self, script: Path) -> None:
        # A batch shim for `ping` would take over the batch file (no `call`), so use a
        # real tiny executable; `reg` is at the end of the script and a batch shim is fine.
        shim = self.root / "shim"
        shim.mkdir(exist_ok=True)
        hostname = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "hostname.exe"
        (shim / "ping.exe").write_bytes(hostname.read_bytes())
        marker = self.root / "reg-called.txt"
        (shim / "reg.cmd").write_text(
            f'@echo called> "{marker}"\r\n@exit /b 0\r\n', encoding="ascii")
        env = os.environ.copy()
        env["PATH"] = str(shim) + os.pathsep + env.get("PATH", "")
        try:
            subprocess.run(["cmd.exe", "/d", "/c", str(script)], cwd=str(shim), env=env,
                           timeout=30, check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            script.unlink(missing_ok=True)

    @unittest.skipUnless(os.name == "nt", "executes the generated cmd script with cmd.exe")
    def test_keep_data_remove_keeps_data_and_finishing_files(self):
        (self.app / "checkpoints" / "keep.bin").write_bytes(b"data")
        (self.app / "logs").mkdir()
        (self.app / "logs" / "client.log").write_text("log", encoding="utf-8")
        (self.app / ".venv" / "Lib").mkdir(parents=True)
        (self.app / ".venv" / "Lib" / "pkg.py").write_text("x", encoding="utf-8")
        for name in ("uninstall.py", ".installed-version", "uninstall-quiet.bat",
                     "icon.ico"):
            (self.app / name).write_text("x", encoding="utf-8")
        uv = self.root / "uv"
        uv.mkdir()
        base = uv / "python.exe"
        base.write_text("", encoding="utf-8")
        base_pyw = uv / "pythonw.exe"
        base_pyw.write_text("", encoding="utf-8")
        fake = _FakeWinreg(f"{self.app / 'bin'};C:\\Keep", 2)
        out = []
        with mock.patch.dict(sys.modules, {"winreg": fake}), \
             mock.patch.object(uninstall, "_broadcast_environment_change") as broadcast, \
             mock.patch.object(uninstall, "_windows_base_python", return_value=str(base)), \
             mock.patch.object(uninstall, "_windows_cmd_path", side_effect=lambda p: p), \
             mock.patch.object(subprocess, "Popen") as popen:
            rc = uninstall.remove(keep_data=True, log=out.append)
        self.assertEqual(rc, 0)
        broadcast.assert_not_called()
        self.assertEqual(fake.value, f"{self.app / 'bin'};C:\\Keep")
        self.assertEqual(fake.path_writes, [])
        kept_wrapper = (b'@echo off\r\n' +
                        f'"{base}" "%~dp0..\\uninstall.py" %*\r\n'.encode("ascii") +
                        b'exit /b %ERRORLEVEL%\r\n')
        self.assertEqual((self.app / "bin" / "crowdgpt-uninstall.cmd").read_bytes(),
                         kept_wrapper)
        kept_quiet = (b'@echo off\r\n' +
                      f'start "" "{base_pyw}" "%~dp0uninstall.py" --yes\r\n'.encode("ascii") +
                      b'exit /b\r\n')
        self.assertEqual((self.app / "uninstall-quiet.bat").read_bytes(), kept_quiet)
        self.assertEqual(fake.uninstall["UninstallString"],
                         f'"{base_pyw}" "{self.app / "uninstall.py"}"')
        popen.assert_called_once()
        script = Path(popen.call_args[0][0][2])
        self.assertTrue(script.is_file())
        self._run_deferred_script(script)
        self.assertTrue(self.app.is_dir())
        self.assertEqual({p.name for p in self.app.iterdir()}, {
            "checkpoints", "logs", "bin", "uninstall.py", ".installed-version",
            "uninstall-quiet.bat", "icon.ico",
        })
        self.assertEqual((self.app / "checkpoints" / "keep.bin").read_bytes(), b"data")
        self.assertEqual((self.app / "logs" / "client.log").read_text(encoding="utf-8"), "log")
        self.assertTrue((self.app / "bin" / "crowdgpt-uninstall.cmd").is_file())
        self.assertFalse((self.app / "bin" / "crowdgpt.cmd").exists())
        for lnk in self.shortcuts:
            self.assertFalse(lnk.exists())
        self.assertFalse((self.root / "reg-called.txt").exists())

    @unittest.skipUnless(os.name == "nt", "executes the generated cmd script with cmd.exe")
    def test_full_remove_script_deletes_app_and_unregisters(self):
        (self.app / ".venv" / "Lib").mkdir(parents=True)
        (self.app / ".venv" / "Lib" / "pkg.py").write_text("x", encoding="utf-8")
        (self.app / "uninstall.py").write_text("x", encoding="utf-8")
        fake = _FakeWinreg(f"{self.app / 'bin'};C:\\Keep", 2)
        with mock.patch.dict(sys.modules, {"winreg": fake}), \
             mock.patch.object(uninstall, "_broadcast_environment_change"), \
             mock.patch.object(subprocess, "Popen") as popen:
            rc = uninstall.remove(log=lambda *_: None)
        self.assertEqual(rc, 0)
        self.assertEqual(fake.value, r"C:\Keep")
        self.assertTrue((self.app / "bin" / "crowdgpt-uninstall.cmd").exists())
        popen.assert_called_once()
        script = Path(popen.call_args[0][0][2])
        self._run_deferred_script(script)
        self.assertFalse(self.app.exists())
        for lnk in self.shortcuts:
            self.assertFalse(lnk.exists())
        self.assertTrue((self.root / "reg-called.txt").exists())

    def test_windows_self_delete_supports_non_ascii_and_percent_paths(self):
        unicode_app = self.root / "Müller_日本語" / "100%!" / "CrowdGPT"
        (unicode_app / ".venv" / "Lib").mkdir(parents=True)
        (unicode_app / ".venv" / "Lib" / "pkg.py").write_text("x", encoding="utf-8")
        (unicode_app / "checkpoints").mkdir()
        (unicode_app / "checkpoints" / "keep.bin").write_bytes(b"ok")
        (unicode_app / "client.py").write_text("x", encoding="utf-8")
        unicode_lnk = self.root / "Müller_日本語" / "CrowdGPT.lnk"
        unicode_lnk.write_bytes(b"lnk")

        # Keep-data pass first: deletes .venv and client.py while preserving checkpoints/.
        with mock.patch.object(subprocess, "Popen") as popen:
            uninstall._windows_self_delete(
                unicode_app, [unicode_lnk], lambda *_: None, keep={"checkpoints"})
        popen.assert_called_once()
        self.assertEqual(popen.call_args.kwargs["creationflags"], 0x08000000 | 0x00000200)
        keep_script = Path(popen.call_args[0][0][2])
        try:
            raw = keep_script.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            self.assertNotIn(b"\r\r\n", raw)
            text = raw.decode("utf-8")
            self.assertIn("setlocal disabledelayedexpansion", text)
            self.assertIn("chcp 65001 >nul", text)
            self.assertIn("Müller_日本語", text)
            self.assertIn("100%%!", text)
            if os.name == "nt":
                self._run_deferred_script(keep_script)
                self.assertTrue((unicode_app / "checkpoints" / "keep.bin").is_file())
                self.assertFalse((unicode_app / ".venv").exists())
                self.assertFalse((unicode_app / "client.py").exists())
                self.assertFalse(unicode_lnk.exists())
        finally:
            keep_script.unlink(missing_ok=True)

        # Full pass removes the remaining non-ASCII app directory completely.
        unicode_lnk.write_bytes(b"lnk")
        with mock.patch.object(subprocess, "Popen") as popen:
            uninstall._windows_self_delete(unicode_app, [unicode_lnk], lambda *_: None)
        full_script = Path(popen.call_args[0][0][2])
        try:
            raw = full_script.read_bytes()
            self.assertNotIn(b"\r\r\n", raw)
            if os.name == "nt":
                self._run_deferred_script(full_script)
                self.assertFalse(unicode_app.exists())
                self.assertFalse(unicode_lnk.exists())
        finally:
            full_script.unlink(missing_ok=True)


class WindowsCmdPathTests(unittest.TestCase):
    ENV = {"APPDATA": r"C:\Users\demo\AppData\Roaming",
           "LOCALAPPDATA": r"C:\Users\demo\AppData\Local",
           "USERPROFILE": r"C:\Users\demo"}

    def test_known_profile_folder_uses_env_variable(self):
        path = r"C:\Users\demo\AppData\Roaming\uv\python\cpython-3.11\python.exe"
        with mock.patch.dict(os.environ, self.ENV):
            for mod in (installer, uninstall):
                with self.subTest(module=mod.__name__):
                    self.assertEqual(mod._windows_cmd_path(path),
                                     r"%APPDATA%\uv\python\cpython-3.11\python.exe")

    def test_path_outside_known_folders_is_absolute(self):
        path = r"C:\Tools\uv\python.exe"
        with mock.patch.dict(os.environ, self.ENV):
            for mod in (installer, uninstall):
                with self.subTest(module=mod.__name__):
                    self.assertEqual(mod._windows_cmd_path(path), path)


if __name__ == "__main__":
    unittest.main()
