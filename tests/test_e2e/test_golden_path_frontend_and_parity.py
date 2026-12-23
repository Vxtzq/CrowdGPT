"""Golden path: visual frontend for Web users, Docker users, Local Desktop GUI users, and 1-to-1 CLI/GUI parity.

Tests the actual `client.html` frontend end to end across every visual surface:
  * **1-to-1 CLI <-> Desktop GUI <-> Web/Docker UI control parity**: verifies every core CLI action
    has a real, wired control in `client.html`, a matching method on `jsapi.Api`, and a route in
    `web_app.WEB_API_METHODS` (while Desktop-only OS/update controls are gated off in Web/Docker).
  * **Local Desktop GUI users**: runs the rendered `client.html` (via `webpage.render_gui_html`),
    navigates auth screens and all 5 dashboard pages + sub-tabs, verifies live visual feedback
    (download overlay, training pipeline/progress bar, loss/TPS, prediction cards, live SVG loss
    chart, stop confirmation dialog, stop-after-current toggle, Desktop update/repair/UI-pref
    actions, logout), plus `PywebviewSink` event delivery and `_close_after_upload` drain protection.
  * **Web UI users (`--web`)**: launches a live installed `--web` server with token auth against
    `FakeCoordinator`, drives the real `client.html` in Node over live HTTP `/api/*` + SSE `/events`,
    signs in via the form, navigates Settings to configure backend/VRAM, starts a real CPU training
    round, verifies live visual feedback and accepted delta, logs out, and stops cleanly on `SIGTERM`.
  * **Docker Web UI users (`docker/docker-entrypoint.sh` + `CROWDGPT_WEB=1`)**: executes the real
    container entrypoint script to verify env-to-CLI translation, `prepare_client_dir` persistence,
    `0.0.0.0` automatic token gating, and managed-update UI behavior (`updates_managed=True`).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from support import golden_path

_NODE = shutil.which("node")
_BASH = shutil.which("bash")
_HARNESS = REPO / "tests" / "support" / "frontend_driver.mjs"
_WEB_STACK = all(importlib.util.find_spec(pkg) is not None for pkg in ("fastapi", "uvicorn"))


def _run_frontend(payload: dict, timeout: float = 150.0) -> dict:
    proc = subprocess.run(
        [_NODE, str(_HARNESS)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"frontend_driver failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout)


def _wait_healthz(base_url: str, proc: subprocess.Popen, lines, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            seen = []
            while not lines.empty():
                seen.append(lines.get_nowait())
            raise AssertionError(f"--web exited early ({proc.returncode}):\n" + "\n".join(seen[-30:]))
        try:
            with urllib.request.urlopen(f"{base_url}/healthz", timeout=1.0) as r:
                if r.status == 200:
                    return json.loads(r.read())
        except (urllib.error.URLError, OSError):
            time.sleep(0.2)
    raise AssertionError(f"--web server never became ready at {base_url}/healthz")


class CliGuiWebControlParityTests(unittest.TestCase):
    """Ensure 1-to-1 mapping between CLI controls, Desktop pywebview Api, Web/Docker API, and client.html."""

    def setUp(self):
        self.client = golden_path.fresh_stub_client(self)
        self.html = (REPO / "client.html").read_text(encoding="utf-8")

    def test_every_core_cli_control_maps_to_desktop_gui_web_api_and_html_control(self):
        from crowdgpt.client.app import web_app

        api = self.client.jsapi.Api()
        web_methods = web_app.WEB_API_METHODS

        # (CLI flag/action, Api method name, HTML control id in client.html)
        parity_matrix = [
            ("--register", "register", "btn-register"),
            ("--login", "login", "btn-login"),
            ("--anon", "login_anon", "btn-anon"),
            ("logout / switch account", "logout", "btn-logout"),
            ("--headless / TUI start", "start", "btn-start"),
            ("SIGTERM / TUI stop", "stop", "btn-stop"),
            ("TUI stop-after-current (x)", "stop_after_current", "btn-stop-after-current"),
            ("--backend", "set_backend", "backend-select"),
            ("--gpu / --gpus", "set_gpu", "gpu-select"),
            ("--vram-gb", "set_vram", "vram-select"),
            ("hardware probe", "get_backends", "backend-select"),
            ("--repair", "repair", "dev-repair"),
        ]

        for cli_name, method, html_id in parity_matrix:
            with self.subTest(cli=cli_name, method=method):
                self.assertTrue(
                    callable(getattr(api, method, None)), f"Desktop Api missing method {method!r} for CLI {cli_name}"
                )
                self.assertIn(method, web_methods, f"WEB_API_METHODS missing {method!r} for CLI {cli_name}")
                self.assertIn(f'id="{html_id}"', self.html, f"client.html missing control #{html_id} for {cli_name}")
                self.assertRegex(
                    self.html,
                    rf"(?:callApi|invokeApi|submitAuth)\(\s*'{re.escape(method)}'",
                    f"client.html does not wire {method!r} via callApi/invokeApi/submitAuth",
                )

        # CLI credential/server inputs also have direct HTML form inputs
        for cli_input, html_id in (
            ("--server (login)", "login-server"),
            ("--server (register)", "reg-server"),
            ("--user (login)", "login-user"),
            ("--user (register)", "reg-user"),
            ("--email", "reg-email"),
            ("--password (login)", "login-pass"),
            ("--password (register)", "reg-pass"),
            ("saved session / remember", "login-remember"),
        ):
            with self.subTest(cli_input=cli_input, html_id=html_id):
                self.assertIn(f'id="{html_id}"', self.html)

    def test_every_cli_flag_in_arguments_is_mapped_to_gui_or_explicitly_classified(self):
        """Audits every CLI flag defined in arguments.py so new CLI controls cannot silently drift from GUI."""
        arg_src = (REPO / "crowdgpt" / "client" / "app" / "arguments.py").read_text(encoding="utf-8")
        cli_flags = set(re.findall(r'p\.add_argument\(\s*"(--[a-z0-9-]+)"', arg_src))
        self.assertTrue(cli_flags)

        gui_mapped_flags = {
            "--register",
            "--login",
            "--server",
            "--user",
            "--email",
            "--password",
            "--token",  # session token (remember-me / saved session in GUI)
            "--anon",
            "--backend",
            "--vram-gb",
            "--gpu",
            "--gpus",
            "--no-update",  # Desktop update policy (off/ask/auto); managed in Docker/Web
            "--repair",
        }
        # Launch/mode/transport flags select how the process starts, not in-app controls.
        launch_transport_flags = {
            "--headless",
            "--tui",
            "--no-tui",
            "--web",
            "--no-browser",
            "--web-autostart",
            "--web-host",
            "--web-port",
            "--web-auth",
            "--web-token",
            "--version",
            "--json",
        }
        # Operational / experimental / diagnostic CLI flags that do not yet have GUI controls.
        documented_cli_only_flags = {
            "--rounds",
            "--no-tokenizer",
            "--no-engram",
            "--paradigm",
            "--diloco-inner",
            "--dry-run",
            "--debug",
            "--profile-log",
            "--doctor",
        }

        accounted = gui_mapped_flags | launch_transport_flags | documented_cli_only_flags
        self.assertEqual(
            cli_flags - accounted,
            set(),
            f"Unclassified CLI flags found in arguments.py (add GUI control or classify): {sorted(cli_flags - accounted)}",
        )
        self.assertEqual(accounted - cli_flags, set(), f"Stale flags in audit matrix: {sorted(accounted - cli_flags)}")

    def test_every_html_api_call_targets_a_real_jsapi_method(self):
        api = self.client.jsapi.Api()
        called = set(re.findall(r"(?:callApi|invokeApi|submitAuth)\(\s*'([a-zA-Z0-9_]+)'", self.html))
        self.assertTrue(called, "expected API calls in client.html")
        for method in sorted(called):
            self.assertTrue(callable(getattr(api, method, None)), f"client.html calls unknown Api method {method!r}")

    def test_web_api_methods_is_strict_subset_of_jsapi_and_desktop_only_are_excluded(self):
        from crowdgpt.client.app import web_app

        api = self.client.jsapi.Api()
        web_methods = web_app.WEB_API_METHODS
        for m in web_methods:
            self.assertTrue(callable(getattr(api, m, None)), f"WEB_API_METHODS lists non-existent method {m!r}")
        # Desktop OS / self-update policy actions must stay outside the HTTP API surface.
        for desktop_only in ("open_install_folder", "open_github", "set_update_policy", "update_now", "set_ui_pref"):
            self.assertTrue(callable(getattr(api, desktop_only, None)))
            self.assertNotIn(desktop_only, web_methods)


@unittest.skipUnless(_NODE, "needs node")
class DesktopGuiFrontendGoldenPathTests(unittest.TestCase):
    """End-to-end visual frontend & Desktop pywebview sink/close-drain checks for local GUI users."""

    def setUp(self):
        self.client = golden_path.fresh_stub_client(self)

    def test_desktop_frontend_navigation_controls_visual_feedback_and_actions(self):
        raw_html = (REPO / "client.html").read_text(encoding="utf-8")
        with (
            mock.patch.object(self.client.package_state, "STATE", "dev"),
            mock.patch.object(self.client.package_state, "DIFFERS", ["client.py"]),
            mock.patch.object(self.client.update_policy, "_update_mode", return_value="auto"),
        ):
            rendered = self.client.webpage.render_gui_html(
                self.client.webpage.render_client_html(raw_html, server="http://127.0.0.1:9000", updates_managed=False)
            )

        res = _run_frontend({"mode": "desktop", "scenario": "desktop_full", "html": rendered})

        # System/version notice popup dismissal & auth screens
        self.assertTrue(res["motdShown"])
        self.assertTrue(res["motdDismissed"])
        self.assertTrue(res["startOnLogin"])
        self.assertTrue(res["emptyLoginErr"])
        self.assertIn("Invalid username or password", res["badCredsMsg"])
        self.assertTrue(res["onRegister"])
        self.assertTrue(res["emptyRegErr"])
        self.assertIn("Username taken", res["dupUserMsg"])
        self.assertTrue(res["backOnLogin"])
        self.assertTrue(res["onDashboard"])

        # Screen navigation across all 5 dashboard pages + user chip shortcut + sub-tabs
        self.assertEqual(
            res["pagesVisited"],
            {
                "contrib": ["contrib"],
                "network": ["network"],
                "board": ["board"],
                "settings": ["settings"],
                "overview": ["overview"],
            },
        )
        self.assertEqual(res["userJumpPage"], ["settings"])
        self.assertTrue(res["liveTabActive"])
        self.assertTrue(res["weekTabActive"])

        # Hardware settings reflected in DOM and sent to pywebview.api
        self.assertTrue(res["gpuRowVisible"])
        self.assertIn(["set_backend", ["cuda"]], res["calls"])
        self.assertIn(["set_vram", [4]], res["calls"])
        self.assertIn(["set_gpu", [[0, 1]]], res["calls"])

        # Ongoing training visual feedback
        self.assertTrue(res["startDisabled"])
        self.assertTrue(res["stopEnabled"])
        self.assertTrue(res["overlayShown"])
        self.assertEqual(res["overlayPct"], "50.0%")
        self.assertTrue(res["overlayHiddenOnTrain"])
        self.assertEqual((res["stepCur"], res["stepTot"]), ("8", "16"))
        self.assertEqual(res["progressWidth"], "50.00%")
        self.assertEqual(res["pipePct"], "50%")
        self.assertEqual((res["statLoss"], res["statTps"]), ("2.8500", "440"))
        self.assertTrue(res["previewHasFox"])
        self.assertTrue(res["liveChartSvg"])

        # Stop-after-current toggle + Stop confirmation dialog (Keep vs Stop)
        self.assertTrue(res["sacPending"])
        self.assertTrue(res["confirmShown"])
        self.assertEqual(res["stopsBefore"], res["stopsAfterKeep"])
        self.assertEqual(res["stopsAfterYes"], res["stopsBefore"] + 1)
        self.assertTrue(res["uploadFailedBadge"])
        self.assertTrue(res["startReenabled"])

        # Desktop-only actions (update policy, repair, install folder, UI prefs) + logout
        self.assertTrue(res["canConfigUpd"])
        self.assertTrue(res["devNoticeVisible"])
        self.assertIn(["set_update_policy", ["ask"]], res["calls"])
        self.assertIn(["repair", []], res["calls"])
        self.assertIn(["open_install_folder", []], res["calls"])
        self.assertIn(["set_ui_pref", ["crowdgpt-theme", "dark"]], res["calls"])
        self.assertTrue(res["backToLoginAfterLogout"])

    def test_pywebview_sink_and_close_after_upload_drain_for_desktop_window(self):
        # PywebviewSink delivers JSON-encoded window.handleEvent calls once ui_ready is set.
        delivered = []
        done = threading.Event()
        win = mock.MagicMock()

        def fake_eval(script):
            delivered.append(script)
            if len(delivered) >= 2:
                done.set()

        win.evaluate_js.side_effect = fake_eval
        ready = threading.Event()
        sink = self.client.event_sink.PywebviewSink(win, ready)
        sink.send("status", "training")
        sink.send("stats", {"step": 3, "target": 8, "loss": 2.5})
        ready.set()
        self.assertTrue(done.wait(timeout=5.0), "PywebviewSink did not drain queued events")
        self.assertIn('window.handleEvent("status", "training")', delivered[0])
        self.assertIn('"step": 3', delivered[1])

        # _close_after_upload keeps the window open while an upload is active, drains, then destroys;
        # a second close quits immediately.
        api = mock.MagicMock()
        win2 = mock.MagicMock()
        destroyed = threading.Event()
        win2.destroy.side_effect = destroyed.set
        join_release = threading.Event()
        with (
            mock.patch.object(self.client.gui.upload, "_upload_active", return_value=True),
            mock.patch.object(self.client.gui.upload, "_join_upload", side_effect=lambda: join_release.wait(5.0)),
        ):
            on_closing = self.client.gui._close_after_upload(api, win2)
            # First close during active upload returns False (deferred while draining).
            self.assertFalse(on_closing())
            # Second close returns True (immediate quit override).
            self.assertTrue(on_closing())
            join_release.set()
            self.assertTrue(destroyed.wait(timeout=5.0))
            api.stop.assert_called_once()


@unittest.skipUnless(
    golden_path.FULL_STACK and _WEB_STACK and _NODE and os.name != "nt", "needs torch, web stack, node, and POSIX"
)
class WebUserFrontendGoldenPathTests(unittest.TestCase):
    """End-to-end Web user journey: live `--web` server + real `client.html` over HTTP + SSE + training."""

    def test_web_user_logs_in_configures_trains_sees_live_feedback_and_logs_out(self):
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-web-e2e-") as d:
            root = Path(d)
            cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
            home = root / "home"
            home.mkdir()
            app = golden_path.install_into_temp_home(home)

            auth = {
                "users": {"alice": {"password": "password123", "email": "a@example.com", "token": "tok_web_alice"}},
                "require_auth": True,
            }
            coord = golden_path.start_coordinator(cfg, weights, shard, geometry, auth=auth)
            self.addCleanup(coord.stop)

            port = golden_path.free_port()
            web_token = "web_secret_token_0123456789"
            base_url = f"http://127.0.0.1:{port}"
            proc, lines = golden_path.spawn_installed_client(
                app,
                [
                    "--web",
                    "--headless",
                    "--no-browser",
                    "--no-web-autostart",
                    "--no-update",
                    "--no-tokenizer",
                    "--rounds",
                    "1",
                    "--backend",
                    "cpu",
                    "--web-host",
                    "127.0.0.1",
                    "--web-port",
                    str(port),
                    "--web-auth",
                    "token",
                    "--web-token",
                    web_token,
                    "--server",
                    coord.url,
                ],
                env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"},
            )
            self.addCleanup(lambda: proc.poll() is None and proc.kill())
            _wait_healthz(base_url, proc, lines)

            res = _run_frontend(
                {
                    "mode": "web",
                    "scenario": "web_live_round",
                    "baseUrl": base_url,
                    "token": web_token,
                    "coordUrl": coord.url,
                    "username": "alice",
                    "password": "password123",
                }
            )

            # Token gate protected both / and /api/* when unauthenticated, then 303+cookie on ?token=
            self.assertIn(res["unauthIndex"], (401, 403))
            self.assertIn(res["unauthApi"], (401, 403))
            self.assertEqual(res["authRedirectStatus"], 303)
            self.assertEqual(res["indexStatus"], 200)
            self.assertTrue(res["hasWebShim"])
            self.assertTrue(res["sseOpened"])

            # Interactive login, settings navigation, real training round + live visual feedback, logout
            self.assertTrue(res["loggedIn"])
            self.assertEqual(res["displayedUser"], "alice")
            self.assertTrue(res["onSettings"])
            self.assertTrue(res["started"])
            self.assertTrue(res["finished"], f"web round did not finish; seen={res['seenEventTypes']}")
            self.assertTrue(res["sawTrainingOrProgress"])
            self.assertGreater(res["maxStepSeen"], 0)
            self.assertTrue(res["canConfigUpdatesInWeb"])
            self.assertTrue(res["loggedOut"])

            # Coordinator verified the authenticated delta trained via the browser Start button
            self.assertEqual(coord.problems, [])
            self.assertEqual(len(coord.submissions), 1)
            self.assertEqual(coord.submissions[0]["problems"], [])
            self.assertTrue(all(h == "Bearer tok_web_alice" for _, _, h in coord.auth_headers))

            # Clean SIGTERM shutdown of the --web server
            proc.send_signal(signal.SIGTERM)
            self.assertEqual(proc.wait(timeout=30), 0)


class DockerWebUserGoldenPathTests(unittest.TestCase):
    """End-to-end Docker contributor path: entrypoint translation, persistence, token gate, and managed UI."""

    @unittest.skipUnless(_BASH and os.name != "nt", "needs bash on POSIX")
    def test_docker_entrypoint_translates_web_env_and_prepares_persistent_client_dir(self):
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-docker-") as d:
            root = Path(d)
            app_dir = root / "app"
            data_dir = root / "data"
            bin_dir = root / "bin"
            for p in (app_dir, data_dir / "checkpoints", bin_dir):
                p.mkdir(parents=True, exist_ok=True)
            (app_dir / "client.py").write_text('CLIENT_VERSION = "4.99"\n', encoding="utf-8")
            (app_dir / "client.html").write_text("<html>__LOGO____LOGO_DARK____VERSION__</html>\n", encoding="utf-8")
            (app_dir / "crowdgpt").mkdir()
            (app_dir / "crowdgpt" / "__init__.py").write_text("", encoding="utf-8")

            # Stub `python` on PATH to record the exact CLI arguments the Docker entrypoint invokes.
            capture = root / "captured_args.json"
            stub_py = bin_dir / "python"
            stub_py.write_text(
                f"#!{sys.executable}\nimport json, os, sys\n"
                f"open({str(capture)!r}, 'w').write(json.dumps({{'argv': sys.argv[1:], 'cwd': os.getcwd()}}))\n",
                encoding="utf-8",
            )
            stub_py.chmod(0o755)

            # 1) Managed container (CROWDGPT_NO_UPDATE=1 + CROWDGPT_WEB=1) runs from APP_DIR with --web --no-tui.
            env = {
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                "CROWDGPT_APP_DIR": str(app_dir),
                "CROWDGPT_DATA_DIR": str(data_dir),
                "CROWDGPT_WEB": "1",
                "CROWDGPT_NO_UPDATE": "1",
                "CROWDGPT_BACKEND": "cpu",
                "CROWDGPT_VRAM_GB": "4",
                "CROWDGPT_ROUNDS": "2",
                "CROWDGPT_SERVER": "http://127.0.0.1:9000",
                "CROWDGPT_ANON": "1",
            }
            r1 = subprocess.run(
                [_BASH, str(REPO / "docker" / "docker-entrypoint.sh")],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            got1 = json.loads(capture.read_text(encoding="utf-8"))
            self.assertEqual(Path(got1["cwd"]).resolve(), app_dir.resolve())
            for flag in (
                "client.py",
                "--headless",
                "--web",
                "--no-tui",
                "--no-update",
                "--no-tokenizer",
                "--anon",
                "--backend",
                "cpu",
                "--vram-gb",
                "4",
                "--rounds",
                "2",
                "--server",
                "http://127.0.0.1:9000",
            ):
                self.assertIn(flag, got1["argv"])

            # 2) Updatable container (CROWDGPT_NO_UPDATE=0) populates $DATA_DIR/client and symlinks checkpoints.
            env2 = {**env, "CROWDGPT_NO_UPDATE": "0"}
            r2 = subprocess.run(
                [_BASH, str(REPO / "docker" / "docker-entrypoint.sh")],
                env=env2,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            got2 = json.loads(capture.read_text(encoding="utf-8"))
            self.assertEqual(Path(got2["cwd"]).resolve(), (data_dir / "client").resolve())
            self.assertTrue((data_dir / "client" / "client.py").is_file())
            self.assertTrue((data_dir / "client" / "client.html").is_file())
            self.assertTrue((data_dir / "client" / "checkpoints").is_symlink())

    def test_docker_0000_bind_enforces_token_auth_in_auto_mode(self):
        client = golden_path.fresh_stub_client(self)
        from crowdgpt.client.app import web

        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-webcfg-") as d:
            tok_file = Path(d) / "web_token"
            args = golden_path.make_args(client, web=True, headless=True, web_host="0.0.0.0", web_auth="auto")
            cfg, token = web.prepare_web(args, {}, tok_file)
            self.assertEqual(cfg.host, "0.0.0.0")
            self.assertTrue(token and len(token) >= 16, "Docker 0.0.0.0 bind in auto mode must generate a web token")
            self.assertTrue(tok_file.is_file())

    @unittest.skipUnless(
        golden_path.FULL_STACK and _WEB_STACK and _NODE and os.name != "nt", "needs torch, web stack, node, and POSIX"
    )
    def test_docker_managed_web_ui_hides_update_controls_and_refuses_repair(self):
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-docker-ui-") as d:
            root = Path(d)
            home = root / "home"
            home.mkdir()
            app = golden_path.install_into_temp_home(home)
            port = golden_path.free_port()
            web_token = "docker_managed_token_123456"
            base_url = f"http://127.0.0.1:{port}"
            proc, lines = golden_path.spawn_installed_client(
                app,
                [
                    "--web",
                    "--headless",
                    "--no-browser",
                    "--no-web-autostart",
                    "--no-update",
                    "--no-tokenizer",
                    "--web-host",
                    "127.0.0.1",
                    "--web-port",
                    str(port),
                    "--web-auth",
                    "token",
                    "--web-token",
                    web_token,
                    "--server",
                    "http://127.0.0.1:9",
                ],
                env_extra={"HOME": str(home), "CROWDGPT_LOG_FILE": "0"},
            )
            self.addCleanup(lambda: proc.poll() is None and proc.kill())
            _wait_healthz(base_url, proc, lines)

            res = _run_frontend({"mode": "web", "scenario": "docker_managed", "baseUrl": base_url, "token": web_token})
            self.assertEqual(res["authRedirectStatus"], 303)
            self.assertEqual(res["indexStatus"], 200)
            self.assertTrue(res["sseOpened"])
            self.assertTrue(res["loggedInAnon"])
            self.assertEqual(
                res["pagesVisited"],
                {
                    "contrib": ["contrib"],
                    "network": ["network"],
                    "board": ["board"],
                    "settings": ["settings"],
                    "overview": ["overview"],
                },
            )
            self.assertIn("Updates managed by the launcher", res["footText"])
            self.assertFalse(res["hasUpdBtn"])
            self.assertFalse(res["canRepairVal"])
            self.assertEqual(res["repStatus"], 204)
            self.assertTrue(
                any(ev.get("ok") is False and ev.get("code") == "managed" for ev in res["repairEvents"]),
                f"expected managed refusal on /api/repair, got {res['repairEvents']}",
            )

            proc.send_signal(signal.SIGTERM)
            self.assertEqual(proc.wait(timeout=30), 0)


if __name__ == "__main__":
    unittest.main()
