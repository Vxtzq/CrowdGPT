"""Golden path: running and monitoring via the Web UI (`--web`), Terminal Dashboard (`--tui`), or GUI watchdog.

Covers every interactive monitoring/control path a volunteer uses:
  * Real-process `--web` server from an installed client: serves the rendered HTML page (`/`),
    responds to `/healthz`, accepts browser API calls (`/api/get_backends`), and shuts down cleanly
    on `SIGTERM` (exit 0).
  * CLI runner dispatch (`--web`, `--headless`, GUI default).
  * `TerminalDashboard` rendering across downloading, training, preview cards, pause, and logs.
  * `HeadlessRunControl` pause / resume / stop-after-current / quit controls.
  * Desktop `ui_watchdog` session-gap classification (`restore` vs `reload` vs disabled).
"""

from __future__ import annotations

import importlib.util
import io
import json
import logging
import os
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

try:
    import pty as _pty
except ImportError:  # pragma: no cover - Windows
    _pty = None

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from support import golden_path

try:
    from rich.console import Console as _RichConsole
except ImportError:  # pragma: no cover - stub CI job has no rich
    _RichConsole = None

_WEB_STACK = all(importlib.util.find_spec(pkg) is not None for pkg in ("fastapi", "uvicorn"))


def _http_get(url: str, timeout: float = 3.0):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, dict(r.headers), r.read()


def _http_post_json(url: str, payload, timeout: float = 3.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


@unittest.skipUnless(golden_path.FULL_STACK and _WEB_STACK and os.name != "nt", "needs torch, web stack, and POSIX")
class InstalledWebUiGoldenPathTests(unittest.TestCase):
    """End-to-end: launch the installed client with `--web`, serve UI + API, stop cleanly via SIGTERM."""

    def test_web_ui_serves_dashboard_healthz_and_exits_0_on_sigterm(self):
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-web-") as d:
            root = Path(d)
            home = root / "home"
            home.mkdir()
            app = golden_path.install_into_temp_home(home)
            port = golden_path.free_port()
            base_url = f"http://127.0.0.1:{port}"

            proc, lines = golden_path.spawn_installed_client(
                app,
                [
                    "--web",
                    "--headless",
                    "--no-browser",
                    "--no-web-autostart",
                    "--anon",
                    "--no-update",
                    "--no-tokenizer",
                    "--web-host",
                    "127.0.0.1",
                    "--web-port",
                    str(port),
                    "--web-auth",
                    "none",
                    "--server",
                    "http://127.0.0.1:9",
                ],
                env_extra={"HOME": str(home), "CROWDGPT_LOG_FILE": "0"},
            )
            self.addCleanup(lambda: proc.poll() is None and proc.kill())

            # Wait until /healthz responds 200.
            deadline = time.monotonic() + 30
            health = None
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    seen = []
                    while not lines.empty():
                        seen.append(lines.get_nowait())
                    self.fail(f"--web exited early ({proc.returncode}):\n" + "\n".join(seen[-30:]))
                try:
                    st, _hdrs, body = _http_get(f"{base_url}/healthz", timeout=1.0)
                    if st == 200:
                        health = json.loads(body)
                        break
                except (urllib.error.URLError, OSError):
                    time.sleep(0.2)
            self.assertIsNotNone(health, "--web server never became ready on /healthz")
            self.assertEqual(health.get("status"), "idle")
            self.assertTrue(health.get("boot"))

            # Main page renders client.html with the web shim injected.
            st, _hdrs, html_bytes = _http_get(f"{base_url}/", timeout=5.0)
            self.assertEqual(st, 200)
            html = html_bytes.decode("utf-8", errors="replace")
            self.assertIn("window.__CROWD_WEB__", html)
            self.assertIn("CrowdGPT", html)

            # API endpoint responds over HTTP (void Api methods return 204; events stream via SSE).
            st, _body = _http_post_json(f"{base_url}/api/get_backends", [])
            self.assertEqual(st, 204)

            # Graceful shutdown on SIGTERM.
            proc.send_signal(signal.SIGTERM)
            rc = proc.wait(timeout=30)
            self.assertEqual(rc, 0)


class RunnerDispatchAndControlsTests(unittest.TestCase):
    """Runner selection (`--web`, `--headless`, GUI), event emitter, and pause/stop controls."""

    def setUp(self):
        self.client = golden_path.fresh_stub_client(self)
        self.cli = self.client.cli
        self.headless = self.client.headless
        self.run_control = self.client.run_control

    def test_pick_runner_dispatches_web_headless_and_gui(self):
        self.assertIs(
            self.cli._pick_runner(golden_path.make_args(self.client, web=True, headless=False)),
            self.client.web_runner.run_web,
        )
        self.assertIs(
            self.cli._pick_runner(golden_path.make_args(self.client, web=True, headless=True)),
            self.client.web_runner.run_web,
        )
        self.assertIs(
            self.cli._pick_runner(golden_path.make_args(self.client, web=False, headless=True)),
            self.headless.run_headless,
        )
        self.assertIs(
            self.cli._pick_runner(golden_path.make_args(self.client, web=False, headless=False)),
            self.client.gui.run_gui,
        )

    def test_headless_emit_handles_all_event_types(self):
        emit = self.headless._headless_emit(verbose=True)
        for ev, data in (
            ("log", "hello"),
            ("status", "training"),
            ("stats", {"step": 1, "target": 10, "loss": 2.5, "tps": 100, "time_left": 1}),
            ("stats", {"step": 2, "target": 10, "loss": 2.4, "tps": 100, "time_left": 1}),
            ("update_available", {"version": "9.9.9"}),
            ("cal_stats", {"step": 1, "total": 4, "loss": 3.0}),
            ("model_preview", {"cards": [{"context": "hi", "pred": "a", "target": "a", "match": True}]}),
            ("overlay_progress", {"done": 1024 * 1024, "total": 4 * 1024 * 1024}),
            ("overlay_progress", {"done": 2 * 1024 * 1024, "total": 4 * 1024 * 1024}),
            ("custom_debug", {"k": "v"}),
        ):
            emit(ev, data)

    def test_run_control_pause_resume_stop_after_current_and_quit(self):
        dash = mock.MagicMock()
        ctrl = self.run_control.HeadlessRunControl(dash)

        ctrl.toggle()
        self.assertTrue(ctrl.pause_event.is_set())
        self.assertTrue(ctrl.halt_event.is_set())
        dash.set_paused.assert_called_with(True)

        ctrl.toggle()
        self.assertFalse(ctrl.pause_event.is_set())
        self.assertFalse(ctrl.halt_event.is_set())
        dash.set_paused.assert_called_with(False)

        ctrl.toggle_stop_after_current()
        self.assertTrue(ctrl.stop_after_current_event.is_set())
        ctrl.toggle_stop_after_current()
        self.assertFalse(ctrl.stop_after_current_event.is_set())

        ctrl.toggle_stop_after_current()
        ctrl.request_quit(announce=True)
        self.assertTrue(ctrl.quit_event.is_set())
        self.assertFalse(ctrl.stop_after_current_event.is_set())
        ctrl.toggle()
        ctrl.toggle_stop_after_current()
        self.assertFalse(ctrl.pause_event.is_set())


@unittest.skipIf(_RichConsole is None, "needs rich")
class TerminalDashboardTests(unittest.TestCase):
    """Exercise TUI rendering, events, panels, and log handler off-screen."""

    def setUp(self):
        self.client = golden_path.fresh_stub_client(self)
        self.tui = self.client.tui

    def test_dashboard_events_and_panel_rendering(self):
        buf = io.StringIO()
        console = _RichConsole(file=buf, force_terminal=True, width=100, height=32)
        dash = self.tui.TerminalDashboard(console=console)
        dash.update_context(username="alice", server="http://127.0.0.1:8000", backend="cpu")

        dash.emit("status", "downloading")
        dash.emit("overlay_show", {"title_key": "dl_weights", "indeterminate": False})
        dash.emit("overlay_progress", {"done": 50 * 1024 * 1024, "total": 100 * 1024 * 1024})
        dash.emit("overlay_hide", {})
        dash.emit("task", {"taskId": "t1", "round": 7, "targetSteps": 16})
        dash.emit("status", "training")
        dash.emit("stats", {"step": 4, "target": 16, "loss": 3.21, "tps": 420.0, "time_left": 2.0})
        dash.emit("stats", {"step": 8, "target": 16, "loss": 2.95, "tps": 440.0, "time_left": 1.0})
        dash.emit(
            "model_preview",
            {"step": 8, "cards": [{"context": "hello ", "pred": "world", "target": "world", "match": True}]},
        )
        dash.emit("log", "Round 7 running")

        handler = self.tui._DashboardLogHandler(dash)
        handler.emit(logging.LogRecord("client", logging.WARNING, __file__, 1, "warn msg", (), None))

        snap = dash.snapshot()
        self.assertEqual((snap["username"], snap["status"], snap["step"]), ("alice", "training", 8))
        self.assertAlmostEqual(snap["best_loss"], 2.95)
        self.assertEqual(len(snap["losses"]), 2)

        console.print(dash.render())
        rendered = buf.getvalue()
        self.assertIn("alice", rendered)
        self.assertIn("Round 7 running", rendered)

        dash.set_paused(True)
        console.print(dash.render())
        self.assertTrue(dash.snapshot()["paused"])

    def test_tui_keys_handle_key_maps_s_space_x_q_and_ctrl_c(self):
        dash = self.tui.TerminalDashboard(console=_RichConsole(file=io.StringIO(), force_terminal=True))
        toggles, quits, sacs = [], [], []
        dash._on_toggle = lambda: toggles.append(1)
        dash._on_quit = lambda: quits.append(1)
        dash._on_stop_after_current = lambda: sacs.append(1)
        for k in ("s", "S", " ", "x", "X", "q", "\x03"):
            dash._handle_key(k)
        self.assertEqual(len(toggles), 3)
        self.assertEqual(len(sacs), 2)
        self.assertEqual(len(quits), 2)


def _spawn_in_pty(app_dir: Path, cli_args: list[str], *, env_extra: dict[str, str] | None = None):
    """Spawn an installed client attached to a real POSIX PTY so Rich TUI & tui_keys run natively."""
    from scripts import offline_round

    master_fd, slave_fd = _pty.openpty()
    env = offline_round._child_env(
        os.environ, {"TERM": "xterm-256color", "COLUMNS": "116", "LINES": "34", **(env_extra or {})}
    )
    cmd = [
        sys.executable,
        "-u",
        str(REPO / "scripts" / "offline_round.py"),
        "_client",
        str(app_dir),
        json.dumps(dict(golden_path.TINY_OVERRIDES)),
        *cli_args,
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        env=env,
        close_fds=True,
    )
    os.close(slave_fd)

    chunks: list[bytes] = []
    stop_read = threading.Event()

    def _drain():
        while not stop_read.is_set():
            try:
                r, _, _ = select.select([master_fd], [], [], 0.1)
                if r:
                    data = os.read(master_fd, 4096)
                    if not data:
                        break
                    chunks.append(data)
            except OSError:
                break

    reader = threading.Thread(target=_drain, daemon=True)
    reader.start()

    def _finish():
        stop_read.set()
        reader.join(timeout=2.0)
        try:
            os.close(master_fd)
        except OSError:
            pass
        return b"".join(chunks).decode("utf-8", errors="replace")

    return proc, master_fd, chunks, _finish


@unittest.skipUnless(
    golden_path.FULL_STACK and _RichConsole is not None and _pty is not None and os.name != "nt",
    "needs torch, rich, and POSIX pty",
)
class InstalledTuiPtyGoldenPathTests(unittest.TestCase):
    """End-to-end: run the real full-screen Rich TUI (`--headless --tui`) in a live POSIX PTY with real keystrokes."""

    def test_tui_in_real_pty_renders_dashboard_and_handles_x_stop_after_current_key(self):
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-tui-pty-") as d:
            root = Path(d)
            cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
            home = root / "home"
            home.mkdir()
            app = golden_path.install_into_temp_home(home)
            coord = golden_path.start_coordinator(cfg, weights, shard, geometry, scenario="ok")
            self.addCleanup(coord.stop)

            proc, master_fd, _chunks, finish = _spawn_in_pty(
                app,
                [
                    "--headless",
                    "--tui",
                    "--anon",
                    "--backend",
                    "cpu",
                    "--rounds",
                    "2",
                    "--no-update",
                    "--no-tokenizer",
                    "--server",
                    coord.url,
                ],
                env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"},
            )
            self.addCleanup(lambda: proc.poll() is None and proc.kill())

            # Wait until the real TUI has rendered and the client is actively in round 1.
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                if coord.heartbeat_event.is_set() or any(p == "/fl/task" for _, p, _ in coord.requests):
                    break
                time.sleep(0.1)
            time.sleep(0.4)
            # Send real 'x' keystroke (stop after current task) over the PTY.
            os.write(master_fd, b"x")

            rc = proc.wait(timeout=90.0)
            output = finish()
            self.assertEqual(rc, 0, f"TUI exited {rc}:\n{output[-1200:]}")
            # Because 'x' was pressed during round 1, it must stop after round 1 instead of running round 2.
            self.assertEqual(
                len(coord.submissions), 1, f"expected 1 submission after 'x', got {len(coord.submissions)}"
            )
            self.assertEqual(coord.submissions[0]["problems"], [])
            self.assertIn("CrowdGPT", output)
            self.assertIn("session summary", output.lower())

    def test_tui_in_real_pty_handles_s_pause_resume_and_q_quit_keys(self):
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-tui-keys-") as d:
            root = Path(d)
            cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
            home = root / "home"
            home.mkdir()
            app = golden_path.install_into_temp_home(home)
            coord = golden_path.start_coordinator(cfg, weights, shard, geometry, scenario="wait")
            self.addCleanup(coord.stop)

            proc, master_fd, _chunks, finish = _spawn_in_pty(
                app,
                [
                    "--headless",
                    "--tui",
                    "--anon",
                    "--backend",
                    "cpu",
                    "--rounds",
                    "1",
                    "--no-update",
                    "--no-tokenizer",
                    "--server",
                    coord.url,
                ],
                env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"},
            )
            self.addCleanup(lambda: proc.poll() is None and proc.kill())

            # Wait for the live TUI to start waiting for peers, then send real 's' (pause), 's' (resume), 'q' (quit).
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                if any(p == "/fl/task" for _, p, _ in coord.requests):
                    break
                time.sleep(0.1)
            time.sleep(0.4)
            os.write(master_fd, b"s")
            time.sleep(0.4)
            os.write(master_fd, b"s")
            time.sleep(0.4)
            os.write(master_fd, b"q")

            rc = proc.wait(timeout=30.0)
            output = finish()
            self.assertEqual(rc, 0, f"TUI quit via 'q' exited {rc}:\n{output[-1200:]}")
            self.assertIn("CrowdGPT", output)


@unittest.skipUnless(golden_path.FULL_STACK and os.name != "nt", "needs torch and POSIX")
class HeadlessCliUiGoldenPathTests(unittest.TestCase):
    """End-to-end plain-log Headless UI (`--headless --no-tui`): auth errors, `--dry-run`, and inline `--user/--password`."""

    def test_headless_no_tui_auth_errors_dry_run_and_inline_login_round(self):
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-headless-ui-") as d:
            root = Path(d)
            cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
            home = root / "home"
            home.mkdir()
            app = golden_path.install_into_temp_home(home)
            auth = {
                "users": {"alice": {"password": "password123", "email": "a@example.com", "token": "tok_hl_alice"}},
                "require_auth": True,
            }
            coord = golden_path.start_coordinator(cfg, weights, shard, geometry, auth=auth)
            self.addCleanup(coord.stop)
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"}
            base_flags = [
                "--headless",
                "--no-tui",
                "--backend",
                "cpu",
                "--no-update",
                "--no-tokenizer",
                "--server",
                coord.url,
            ]

            # 1) Missing auth & no --anon -> exit 2 with clear diagnostic
            rc_noauth, out_noauth = golden_path.run_installed_client(app, [*base_flags, "--rounds", "1"], env_extra=env)
            self.assertEqual(rc_noauth, 2)
            self.assertIn("no saved session", "\n".join(out_noauth).lower())

            # 2) --user without --password -> exit 2
            rc_nopw, out_nopw = golden_path.run_installed_client(
                app, [*base_flags, "--user", "alice", "--rounds", "1"], env_extra=env
            )
            self.assertEqual(rc_nopw, 2)
            self.assertIn("--password", "\n".join(out_nopw))

            # 3) Wrong password -> exit 2
            rc_badpw, out_badpw = golden_path.run_installed_client(
                app, [*base_flags, "--user", "alice", "--password", "wrongpass", "--rounds", "1"], env_extra=env
            )
            self.assertEqual(rc_badpw, 2)
            self.assertIn("login failed", "\n".join(out_badpw).lower())

            # 4) --dry-run with valid inline credentials -> exit 0, fetches task metadata without training/submitting
            rc_dry, _ = golden_path.run_installed_client(
                app, [*base_flags, "--user", "alice", "--password", "password123", "--dry-run"], env_extra=env
            )
            self.assertEqual(rc_dry, 0)
            self.assertEqual(len(coord.submissions), 0)

            # 5) Full plain-log headless round with inline --user/--password -> exit 0 + structured output + accepted delta
            rc_ok, out_ok = golden_path.run_installed_client(
                app, [*base_flags, "--user", "alice", "--password", "password123", "--rounds", "1"], env_extra=env
            )
            joined = "\n".join(out_ok)
            self.assertEqual(rc_ok, 0, joined[-1000:])
            self.assertIn("Round 1/1", joined)
            self.assertIn("[status]", joined)
            self.assertEqual(len(coord.submissions), 1)
            self.assertEqual(coord.submissions[0]["problems"], [])
            self.assertTrue(all(h == "Bearer tok_hl_alice" for _, _, h in coord.auth_headers))


class DesktopWatchdogTests(unittest.TestCase):
    """Desktop WebKitGTK/Qt session-loss detection and env-var disable guard."""

    def setUp(self):
        self.client = golden_path.fresh_stub_client(self)
        self.watchdog = self.client.ui_watchdog

    def test_ui_session_gap_classification(self):
        fn = self.watchdog._ui_session_gap
        self.assertIsNone(fn("L|B", False))
        self.assertIsNone(fn("-|B", True))
        self.assertIsNone(fn(None, True))
        self.assertEqual(fn("L|B", True), "restore")
        self.assertEqual(fn("L|-", True), "reload")

    def test_watchdog_respects_disable_env_var(self):
        with (
            mock.patch.dict(os.environ, {"CROWDGPT_UI_WATCHDOG": "0"}, clear=False),
            mock.patch.object(self.watchdog.threading, "Thread") as th,
        ):
            self.watchdog._start_ui_health_watchdog(mock.MagicMock(), lambda: "<html/>", mock.MagicMock())
        th.assert_not_called()


if __name__ == "__main__":
    unittest.main()
