"""Golden path: cross-platform installers, Rust Burn GUI/crate, icons, and native Desktop GUI.

These user-facing platform and hardware surfaces are first-class golden paths even when a
particular developer machine (e.g., headless Linux AMD) cannot execute Windows, macOS, PowerShell,
compiled Burn, or native OS WebView windows directly. Every path that can run on the current host
executes live with zero mocked runtimes; OS/hardware/toolchain-specific tests are gated cleanly
with `@unittest.skipUnless(...)` so maintainers on Windows, macOS, Rust, or desktop rigs run them
directly.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO), str(REPO / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from support import golden_path

_BASH_BIN = shutil.which("bash")
_PWSH_BIN = shutil.which("pwsh") or shutil.which("powershell") or shutil.which("powershell.exe")
_BURN_BIN = shutil.which("crowdgpt-burn")
_CARGO_BIN = shutil.which("cargo")
_HAS_PYWEBVIEW = importlib.util.find_spec("webview") is not None
_HAS_NATIVE_DISPLAY = (
    sys.platform in ("win32", "darwin") or bool(os.environ.get("DISPLAY")) or bool(os.environ.get("WAYLAND_DISPLAY"))
)


def _has_rust_at_least(major: int, minor: int) -> bool:
    rustc = shutil.which("rustc")
    if not rustc or not _CARGO_BIN:
        return False
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        r = subprocess.run([rustc, "--version"], capture_output=True, text=True, timeout=5, check=False)
        m = re.search(r"rustc\s+(\d+)\.(\d+)", r.stdout)
        if m:
            return (int(m.group(1)), int(m.group(2))) >= (major, minor)
    return False


_HAS_RUST_195 = _has_rust_at_least(1, 95)


def _load_burn_gui():
    spec = importlib.util.spec_from_file_location("_gp_burn_gui", REPO / "burn_gui.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _drain_events(q: queue.Queue) -> list[tuple[str, object]]:
    out = []
    while True:
        try:
            out.append(q.get_nowait())
        except queue.Empty:
            return out


class BurnGuiGoldenPathTests(unittest.TestCase):
    """Golden-path tests for `burn_gui.py` and the Rust `crowdgpt_burn` crate."""

    def test_burn_gui_render_html_and_real_host_backend_probe(self):
        burn_gui = _load_burn_gui()
        html = burn_gui.render_html("http://127.0.0.1:9999")
        self.assertIn("http://127.0.0.1:9999", html)
        self.assertNotIn("__LOGO__", html)
        self.assertNotIn("__VERSION__", html)
        self.assertIn("crowdgpt-dz-loss-mode", html)

        # Missing binary cleanly returns exit code 2 from CLI entrypoint
        self.assertEqual(burn_gui.main(["--burn-bin", "/nonexistent/crowdgpt-burn"]), 2)

        api = burn_gui.BurnApi("/nonexistent/crowdgpt-burn", "http://127.0.0.1:9999", device="auto")
        # Drain any background events, then test real host GPU/OS detection & settings controls
        _drain_events(api._events)
        api.get_backends()
        api.set_backend("burn-vulkan")
        api.set_vram(4)
        self.assertTrue(api.set_ui_pref("theme", "dark"))

        # Give pump thread nothing to swallow (window is None, events stay in queue or get drained)
        avail = api._available_backends()
        self.assertIn("burn-vulkan", avail)
        self.assertIn("burn-rocm", avail)
        self.assertIn("burn-cuda", avail)
        if sys.platform == "darwin":
            self.assertTrue(avail["burn-metal"])
        else:
            self.assertTrue(avail["burn-vulkan"])

    def test_burn_gui_auth_gate_anonymous_session_and_log_protocol(self):
        burn_gui = _load_burn_gui()
        api = burn_gui.BurnApi("/nonexistent/crowdgpt-burn", "http://127.0.0.1:9999", device="vulkan")
        captured: list[tuple[str, object]] = []
        api._emit = lambda ev, data=None: captured.append((ev, data))

        # Unauthenticated start is refused cleanly
        with (
            tempfile.TemporaryDirectory(prefix="crowdgpt-burn-tok-") as d,
            mock.patch.object(burn_gui, "TOKEN_FILE", Path(d) / "missing_token.json"),
        ):
            api.start()
        self.assertIn(("start_refused", {}), captured)

        # Anonymous login -> log line parsing -> logout
        captured.clear()
        api.login_anon()
        self.assertIn(("login_success", {"username": "anonymous"}), captured)

        captured.clear()
        api._handle_line("12:00:01 [INFO] Round 2/10 starting")
        api._handle_line("12:00:02 [INFO] [status] training")
        api._handle_line("12:00:03 [INFO] [progress] 50.0% (12.5/25.0 MB)")
        api._handle_line("12:00:04 [INFO] [train] step 4/8 loss=3.1415 tps=512 left=0.5m")
        api._handle_line(
            '12:00:05 [INFO] [preview] {"step":4,"cards":[{"context_ids":[1,2],"target_id":3,"pred_id":3,"prob":0.9}]}'
        )
        ev_map = {ev: data for ev, data in captured}
        self.assertEqual(ev_map.get("status"), "training")
        self.assertEqual(ev_map["stats"]["step"], 4)
        self.assertEqual(ev_map["stats"]["round"], 2)
        self.assertAlmostEqual(ev_map["stats"]["loss"], 3.1415, places=4)
        self.assertIn("overlay_progress", ev_map)
        self.assertEqual(ev_map["model_preview"]["step"], 4)
        self.assertTrue(ev_map["model_preview"]["cards"][0]["match"])

        api.logout()
        self.assertIn(("logged_out", {}), captured)

    @unittest.skipUnless(_BURN_BIN, "needs compiled crowdgpt-burn binary on PATH")
    def test_burn_gui_drives_real_compiled_burn_binary(self):
        burn_gui = _load_burn_gui()
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-burn-live-") as d:
            root = Path(d)
            cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
            coord = golden_path.start_coordinator(cfg, weights, shard, geometry, scenario="ok")
            self.addCleanup(coord.stop)

            api = burn_gui.BurnApi(_BURN_BIN, coord.url, device="auto")  # type: ignore[arg-type]
            events: list[tuple[str, object]] = []
            api._emit = lambda ev, data=None: events.append((ev, data))
            with mock.patch.object(burn_gui, "BURN_LOG", root / "burn.log"):
                api.login_anon()
                api.start()
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and api._proc is None:
                    time.sleep(0.1)
                self.assertIsNotNone(api._proc, "crowdgpt-burn subprocess did not launch")
                time.sleep(1.0)
                api.stop()
                if api._reader:
                    api._reader.join(timeout=10.0)
            self.assertIn(("started", {}), events)

    @unittest.skipUnless(
        _HAS_RUST_195 and os.environ.get("CROWDGPT_RUN_RUST_TESTS") == "1",
        "needs rustc >= 1.95, cargo, and CROWDGPT_RUN_RUST_TESTS=1",
    )
    def test_rust_burn_crate_test_suite_passes(self):
        r = subprocess.run(
            [_CARGO_BIN, "test", "--manifest-path", str(REPO / "crowdgpt_burn" / "Cargo.toml")],  # type: ignore[list-item]
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        self.assertEqual(r.returncode, 0, f"cargo test failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")


class OsInstallerBootstrapGoldenPathTests(unittest.TestCase):
    """Golden-path verification of OS shell bootstrappers (`install.sh`, `install.bat`, `detect_amd_gpu.ps1`)."""

    @unittest.skipUnless(os.name != "nt" and _BASH_BIN, "needs bash on POSIX")
    def test_install_sh_syntax_help_and_argument_validation(self):
        script = REPO / "install.sh"
        self.assertTrue(script.is_file())
        r_syn = subprocess.run(
            [_BASH_BIN, "-n", str(script)],  # type: ignore[list-item]
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(r_syn.returncode, 0, r_syn.stderr)

        r_help = subprocess.run(
            [_BASH_BIN, str(script), "--help"],  # type: ignore[list-item]
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(r_help.returncode, 0, r_help.stderr)
        for flag in ("--backend", "--dir", "--no-launch", "--no-integrate", "--headless"):
            self.assertIn(flag, r_help.stdout)

        r_bad = subprocess.run(
            [_BASH_BIN, str(script), "--definitely-unknown-flag"],  # type: ignore[list-item]
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertNotEqual(r_bad.returncode, 0)

    def test_install_bat_ascii_and_cli_contract(self):
        raw = (REPO / "install.bat").read_bytes()
        # install.bat header requires strict ASCII-only for Windows cmd.exe safety
        text = raw.decode("ascii")
        self.assertIn("@echo off", text.lower())
        for flag in ("--help", "--backend", "--dir", "--no-launch", "--no-integrate", "--headless"):
            self.assertIn(flag, text)

    @unittest.skipUnless(sys.platform == "win32", "needs Windows cmd.exe")
    def test_install_bat_help_and_unknown_flag_on_windows(self):
        r_help = subprocess.run(
            ["cmd", "/c", str(REPO / "install.bat"), "--help"], capture_output=True, text=True, check=False
        )
        self.assertEqual(r_help.returncode, 0, r_help.stderr)
        self.assertIn("--backend", r_help.stdout)
        r_bad = subprocess.run(
            ["cmd", "/c", str(REPO / "install.bat"), "--definitely-unknown-flag"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(r_bad.returncode, 0)

    @unittest.skipUnless(_PWSH_BIN, "needs PowerShell (pwsh or powershell.exe)")
    def test_detect_amd_gpu_ps1_maps_radeon_models_and_prefers_discrete(self):
        ps1 = str(REPO / "detect_amd_gpu.ps1").replace("'", "''")

        def _run_ps1(names: list[str]) -> subprocess.CompletedProcess[str]:
            items = ", ".join("'" + n.replace("'", "''") + "'" for n in names)
            cmd = f"$LASTEXITCODE = 0; & '{ps1}' -TestNames @({items}); exit $LASTEXITCODE"
            return subprocess.run(
                [_PWSH_BIN, "-NoProfile", "-Command", cmd],  # type: ignore[list-item]
                capture_output=True,
                text=True,
                check=False,
            )

        r_9070 = _run_ps1(["AMD Radeon RX 9070 XT"])
        self.assertEqual(r_9070.returncode, 0, r_9070.stderr)
        self.assertEqual(r_9070.stdout.strip(), "gfx1201")

        r_hybrid = _run_ps1(["AMD Radeon(TM) Graphics", "AMD Radeon RX 7900 XTX"])
        self.assertEqual(r_hybrid.returncode, 0, r_hybrid.stderr)
        self.assertEqual(r_hybrid.stdout.strip(), "gfx1100")

        r_none = _run_ps1(["Intel UHD Graphics 770"])
        self.assertEqual(r_none.returncode, 1)

    @unittest.skipUnless(sys.platform == "win32" and _PWSH_BIN, "needs Windows + PowerShell")
    def test_detect_amd_gpu_ps1_live_win32_video_controller_probe(self):
        r = subprocess.run(
            [_PWSH_BIN, "-NoProfile", "-File", str(REPO / "detect_amd_gpu.ps1")],  # type: ignore[list-item]
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertIn(r.returncode, (0, 1), f"Win32_VideoController probe errored: {r.stderr}")


class CrossPlatformInstallerAndIconsGoldenPathTests(unittest.TestCase):
    """Golden-path tests for embedded icons, Windows icon/shortcuts, and macOS installer integration."""

    def test_embedded_icons_decode_valid_png_sizes_and_locate_icon(self):
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-icons-") as d:
            home = Path(d) / "home"
            home.mkdir()
            app = golden_path.install_into_temp_home(home)
            probe = f"""
import base64, sys
from pathlib import Path
app = Path({str(app)!r})
sys.path.insert(0, str(app))
from crowdgpt.client.core import launcher
launcher.bind({{"CLIENT_FILE": app / "client.py"}})
from crowdgpt.client.app import icons

raw_ico = base64.b64decode(icons._EMBEDDED_ICO_B64)
pngs = icons._ico_pngs(raw_ico)
assert pngs, "embedded ICO must contain decoded PNG frames"
for size, blob in pngs.items():
    assert size >= 16
    assert blob.startswith(b"\\x89PNG\\r\\n\\x1a\\n"), f"size {{size}} is not valid PNG"
png_path = icons._embedded_png(256)
assert png_path and Path(png_path).is_file()
best_icon, best_win_ico = icons._find_best_icon()
assert best_icon and Path(best_icon).is_file()
assert best_win_ico and Path(best_win_ico).is_file()
print("ICONS_OK", len(pngs))
"""
            r = subprocess.run(
                [sys.executable, "-c", probe],
                env={**os.environ, "HOME": str(home), "CROWDGPT_LOG_FILE": "0"},
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(r.returncode, 0, f"icons probe failed:\n{r.stdout}\n{r.stderr}")
            self.assertIn("ICONS_OK", r.stdout)

    @unittest.skipUnless(sys.platform == "darwin", "needs macOS")
    def test_macos_installer_integration_in_temp_home(self):
        import installer

        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-mac-") as d:
            home = Path(d) / "home"
            home.mkdir()
            app_dir = home / "Library" / "Application Support" / "CrowdGPT"
            app_dir.mkdir(parents=True)
            api = installer.InstallerAPI(
                repo_dir=str(REPO), backend_override="apple", launch=False, integrate=True, headless=True, mode="full"
            )
            api._app_dir = lambda: app_dir
            api.installed_app_dir = app_dir
            api.installed_venv_py = Path(sys.executable)
            with mock.patch.object(Path, "home", return_value=home):
                api._install_macos_integration()
            self.assertTrue(any(home.rglob("*CrowdGPT*")))

    @unittest.skipUnless(sys.platform == "win32", "needs Windows")
    def test_windows_installer_integration_and_win_icon(self):
        import installer
        from crowdgpt.client.app import win_icon

        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-win-") as d:
            home = Path(d) / "home"
            home.mkdir()
            app_dir = home / "AppData" / "Local" / "CrowdGPT"
            app_dir.mkdir(parents=True)
            api = installer.InstallerAPI(
                repo_dir=str(REPO), backend_override="cpu", launch=False, integrate=True, headless=True, mode="full"
            )
            api._app_dir = lambda: app_dir
            api.installed_app_dir = app_dir
            api.installed_venv_py = Path(sys.executable)
            with mock.patch.object(Path, "home", return_value=home):
                api._install_windows_integration()
            # Calling apply_windows_icon(None) should degrade cleanly without crashing
            win_icon.apply_windows_icon(None)


class NativeDesktopWindowGoldenPathTests(unittest.TestCase):
    """Golden-path tests for `crowdgpt/client/app/gui.py` (graceful fallback, upload drain, and native pywebview)."""

    @unittest.skipUnless(golden_path.FULL_STACK, "needs torch, numpy, safetensors, and requests")
    def test_gui_close_after_upload_drains_in_flight_upload_then_destroys_window(self):
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-guidrain-") as d:
            home = Path(d) / "home"
            home.mkdir()
            app = golden_path.install_into_temp_home(home)
            probe = f"""
import sys, threading
from unittest import mock
sys.path.insert(0, {str(app)!r})
import client  # binds launcher.CLIENT_FILE
from crowdgpt.client.app import gui
from crowdgpt.client.transfer import upload

stopped = threading.Event()
destroyed = threading.Event()
release_upload = threading.Event()
logs = []

class _Api:
    def stop(self):
        stopped.set()
    def emit(self, ev, data):
        if ev == "log":
            logs.append(str(data))

class _Win:
    def destroy(self):
        destroyed.set()

on_closing = gui._close_after_upload(_Api(), _Win())
with mock.patch.object(upload, "_upload_active", return_value=False):
    assert on_closing() is True

on_closing_busy = gui._close_after_upload(_Api(), _Win())
with (
    mock.patch.object(upload, "_upload_active", return_value=True),
    mock.patch.object(upload, "_join_upload", side_effect=lambda: release_upload.wait(timeout=5.0)),
):
    assert on_closing_busy() is False
    assert on_closing_busy() is True
    assert stopped.wait(timeout=2.0)
    release_upload.set()
    assert destroyed.wait(timeout=2.0)
assert any("Finishing the upload" in m for m in logs)
print("DRAIN_OK")
"""
            r = subprocess.run(
                [sys.executable, "-c", probe],
                env={**os.environ, "HOME": str(home), "CROWDGPT_LOG_FILE": "0"},
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(r.returncode, 0, f"gui close drain probe failed:\n{r.stdout}\n{r.stderr}")
            self.assertIn("DRAIN_OK", r.stdout)

    @unittest.skipUnless(golden_path.FULL_STACK, "needs torch, numpy, safetensors, and requests")
    def test_gui_missing_pywebview_exits_with_code_4_and_actionable_hint(self):
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-nowebview-") as d:
            root = Path(d)
            home = root / "home"
            home.mkdir()
            app = golden_path.install_into_temp_home(home)
            blocker = root / "block_webview"
            blocker.mkdir()
            (blocker / "webview.py").write_text("raise ImportError('simulated missing pywebview')\n", encoding="utf-8")
            env = {
                **os.environ,
                "HOME": str(home),
                "PYTHONPATH": f"{blocker}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
                "CROWDGPT_LOG_FILE": "0",
            }
            r = subprocess.run(
                [sys.executable, str(app / "client.py"), "--no-update"],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            combined = r.stdout + r.stderr
            self.assertEqual(r.returncode, 4, combined)
            self.assertIn("--headless", combined)

    @unittest.skipUnless(
        _HAS_NATIVE_DISPLAY and _HAS_PYWEBVIEW and os.environ.get("CROWDGPT_RUN_NATIVE_GUI_TESTS") == "1",
        "needs native desktop display, pywebview, and CROWDGPT_RUN_NATIVE_GUI_TESTS=1",
    )
    def test_gui_native_pywebview_window_opens_and_closes_cleanly(self):
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-nativegui-") as d:
            home = Path(d) / "home"
            home.mkdir()
            app = golden_path.install_into_temp_home(home)
            driver = f"""
import sys, threading, time
sys.path.insert(0, {str(app)!r})
from crowdgpt.client.app import gui, webviewlib
orig_start = webviewlib.webview.start
def auto_close_start(*a, **kw):
    def _closer():
        time.sleep(2.5)
        for w in list(webviewlib.webview.windows):
            w.destroy()
    threading.Thread(target=_closer, daemon=True).start()
    return orig_start(*a, **kw)
webviewlib.webview.start = auto_close_start
import client
args = client.arguments.parse_args(["--no-update", "--server", "http://127.0.0.1:9"])
raise SystemExit(gui.run_gui(args))
"""
            r = subprocess.run(
                [sys.executable, "-c", driver],
                env={**os.environ, "HOME": str(home), "CROWDGPT_LOG_FILE": "0"},
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(r.returncode, 0, f"Native pywebview GUI failed:\n{r.stdout}\n{r.stderr}")


if __name__ == "__main__":
    unittest.main()
