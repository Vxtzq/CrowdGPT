"""The --web entry point: routing from main and run_web's startup and ordered shutdown (WEB-13).

Reuses the stubbed client import from test_coordinator_rejected: no torch, no GUI, no network.
The server, Api and process-wide helpers are faked; FastAPI isn't needed.

    python -m unittest discover -s tests -v
"""
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from crowdgpt.client.app import web as cw
from crowdgpt.client.app import web_app, web_sink
from support.stub_client import REPO, _TEMPLATE, _parse, client


class PickRunner(unittest.TestCase):
    def test_routes(self):
        cases = [(("--web",), client.web_runner.run_web), (("--web", "--headless"), client.web_runner.run_web),
                 (("--headless",), client.headless.run_headless), ((), client.gui.run_gui)]
        for argv, runner in cases:
            with self.subTest(argv=argv):
                self.assertIs(client.cli._pick_runner(_parse(*argv)), runner)


class CloseDuringUpload(unittest.TestCase):
    """Closing the desktop window must not kill the daemon uploader in the middle of a finished round."""

    def _closing_handler(self):
        class _Event(list):
            def __iadd__(self, handler): self.append(handler); return self

        window = mock.MagicMock()
        window.events.closing = _Event()
        self.destroyed = threading.Event()
        window.destroy.side_effect = self.destroyed.set
        template = (REPO / "client.html").read_text(encoding="utf-8")
        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        create = mock.MagicMock(return_value=window)
        with mock.patch.multiple(client.webviewlib, _WEBVIEW_OK=True, webview=mock.DEFAULT), \
             mock.patch.multiple(client.device_state, _GUI_MODE=False), \
             mock.patch.multiple(client.hw_warmup, _load_hw_cache=mock.DEFAULT), \
             mock.patch.multiple(client.stall_watchdog, _start_stall_watchdog=mock.DEFAULT), \
             mock.patch.multiple(client.dash_glue, _gpu_live_start=mock.DEFAULT), \
             mock.patch.multiple(client.update_policy, _idle_update_start=mock.DEFAULT), \
             mock.patch.multiple(client.ui_watchdog, _start_ui_health_watchdog=mock.DEFAULT), \
             mock.patch.multiple(client.event_sink, PywebviewSink=mock.DEFAULT), \
             mock.patch.multiple(client.webpage, _load_client_html_template=mock.MagicMock(return_value=template)), \
             mock.patch.multiple(client.gui, _start_icon_kwargs=mock.MagicMock(return_value={}), _create_window_safe=create):
            self.assertEqual(client.gui.run_gui(_parse()), 0)
        self.assertEqual(len(window.events.closing), 1, "run_gui registered no closing handler")
        return window.events.closing[0], window, create.call_args[0][2]["js_api"]

    def test_close_waits_for_the_upload_then_closes(self):
        handler, window, api = self._closing_handler()
        with mock.patch.object(client.upload, "_upload_active", return_value=True), \
             mock.patch.object(client.upload, "_join_upload") as join:
            self.assertFalse(handler())               # keep the window while the upload runs
            self.assertTrue(self.destroyed.wait(5))
        join.assert_called_once_with()
        self.assertTrue(api.stop_event.is_set())      # no new round starts while it drains

    def test_second_close_and_close_without_upload_quit_at_once(self):
        handler, _, _ = self._closing_handler()
        with mock.patch.object(client.upload, "_upload_active", return_value=False):
            self.assertTrue(handler())
        uploading = threading.Event()
        with mock.patch.object(client.upload, "_upload_active", return_value=True), \
             mock.patch.object(client.upload, "_join_upload", side_effect=lambda: uploading.wait(5)):
            self.assertFalse(handler())
            self.assertTrue(handler())
            uploading.set()
            self.assertTrue(self.destroyed.wait(5))


class _Thread:
    def __init__(self, calls): self.calls = calls
    def is_alive(self): return True
    def join(self, timeout=None): self.calls.append(("thread.join", timeout))


class _FakeApi:
    def __init__(self, calls):
        self.calls = calls; self.sinks = []; self.events = []
        self.server_url = None; self.max_rounds = 0; self._saved = None
        self.auth_token = None; self.username = None; self.selected_backend = "cpu"; self.vram_gb = 4.0
        self.thread = _Thread(calls)
        self.start = mock.MagicMock()
    def _add_sink(self, sink): self.sinks.append(sink)
    def emit(self, ev, data): self.events.append((ev, data))
    def stop(self): self.calls.append(("api.stop",))


class _FakeServer:
    def __init__(self, calls, app, host, port):
        self.calls, self.app, self.host, self.port = calls, app, host, port
    def start(self, timeout=10.0):
        self.calls.append(("server.start", self.host, self.port)); return (self.host, self.port)
    def stop(self, timeout=10.0): self.calls.append(("server.stop",))


class RunWeb(unittest.TestCase):
    def setUp(self):
        self.calls = []; self.apis = []; self.servers = []; self.app_opts = []
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.token_file = Path(tmp.name) / "web_token"

        def make_api():
            api = _FakeApi(self.calls); self.apis.append(api); return api

        def make_server(app, host, port):
            srv = _FakeServer(self.calls, app, host, port); self.servers.append(srv); return srv

        def make_app(api, opts):
            self.app_opts.append(opts); return "app"

        patches = [
            mock.patch.object(client.jsapi, "Api", side_effect=make_api),
            mock.patch.object(client.tokenizer, "start_tokenizer_loader"),
            mock.patch.object(client.hw_warmup, "_prewarm_gpu"),
            mock.patch.object(client.hw_warmup, "_load_hw_cache"),
            mock.patch.object(client.hw_warmup, "_start_hw_warmup"),
            mock.patch.object(client.stall_watchdog, "_start_stall_watchdog"),
            mock.patch.object(client.dash_glue, "_dash_start", side_effect=lambda api: self.calls.append(("dash.start",))),
            mock.patch.object(client.dash_glue, "_gpu_live_stop", side_effect=lambda api: self.calls.append(("gpu.stop",))),
            mock.patch.object(client.headless, "_install_stop_signal_handlers"),
            mock.patch.object(client.web_runner.webbrowser, "open"),  # never a real browser from the tests
            mock.patch.object(client.webpage, "_load_client_html_template", return_value=_TEMPLATE),
            mock.patch.object(client.upload, "_join_upload", side_effect=lambda *a, **k: self.calls.append(("join_upload", k.get("timeout")))),
            mock.patch.object(client.accounts, "do_login", return_value=(None, "network")),
            mock.patch.object(client.storage, "WEB_TOKEN_FILE", self.token_file),
            mock.patch.object(cw, "WebServer", side_effect=make_server),
            mock.patch.object(web_app, "create_web_app", side_effect=make_app),
            mock.patch.dict(client.os.environ, {}, clear=False),
        ]
        for p in patches: p.start(); self.addCleanup(p.stop)
        for name in ("CROWDGPT_WEB_HOST", "CROWDGPT_WEB_PORT", "CROWDGPT_WEB_AUTH", "CROWDGPT_WEB_TOKEN",
                     "CROWDGPT_WEB_ALLOWED_HOSTS", "CROWDGPT_WEB_AUTOSTART", "CROWDGPT_TOKEN", "CROWDGPT_PASSWORD"):
            client.os.environ.pop(name, None)

    def _run(self, *argv):
        stop = threading.Event(); stop.set()  # SIGTERM already arrived: run_web starts, then shuts down
        return client.web_runner.run_web(_parse("--web", *argv), stop_event=stop)

    def test_shutdown_runs_in_order(self):
        self.assertEqual(self._run(), 0)
        names = [c[0] for c in self.calls]
        self.assertEqual(names, ["server.start", "dash.start", "api.stop", "thread.join", "join_upload", "gpu.stop", "server.stop"])
        join_timeout = self.calls[3][1]; upload_timeout = self.calls[4][1]
        self.assertLess(join_timeout + upload_timeout, 120)  # inside compose's stop_grace_period: 2m

    def test_lab_follows_actual_web_token_and_closes_on_shutdown(self):
        for auth, host, enabled in (("auto", "127.0.0.1", False), ("token", "127.0.0.1", True),
                                    ("auto", "192.0.2.1", True), ("none", "192.0.2.1", False)):
            with self.subTest(auth=auth, host=host):
                self.assertEqual(self._run("--web-auth", auth, "--web-host", host, "--no-browser"), 0)
                lab = getattr(self.apis[-1], "_lab", None)
                self.assertEqual(lab is not None, enabled)
                self.assertEqual('"lab_queue"' in self.app_opts[-1]["html"], enabled)
                self.assertEqual(client.jsapi.lab.Lab.RESULTS_URL in self.app_opts[-1]["html"], enabled)
                if enabled:
                    self.assertTrue(lab.closing)

    def test_shutdown_stops_overview_dash(self):
        d = mock.create_autospec(client.dash.Dash, instance=True)
        d.stop.side_effect = lambda: self.calls.append(("dash.stop",))
        with mock.patch.object(client.dash_glue, "_dash_start", side_effect=lambda api: setattr(api, "_dash", d)):
            self.assertEqual(self._run(), 0)
        d.stop.assert_called_once_with()
        names = [c[0] for c in self.calls]
        self.assertLess(names.index("join_upload"), names.index("dash.stop"))
        self.assertLess(names.index("dash.stop"), names.index("server.stop"))

    def test_page_and_healthz_share_a_boot_id_that_differs_per_start(self):
        # the page reloads when /healthz names another boot id than the one in it (client restarted)
        self._run(); self._run()
        first, second = self.app_opts
        self.assertTrue(first["boot"])
        self.assertIn(f'"boot": "{first["boot"]}"', first["html"])
        self.assertNotEqual(first["boot"], second["boot"])

    def _run_desktop(self, *argv):
        with mock.patch.object(client.web_runner.webbrowser, "open") as opened, \
             mock.patch.object(client.gui, "_create_window_safe") as window:
            self.assertEqual(self._run(*argv), 0)
        window.assert_not_called()
        return opened

    def test_desktop_opens_browser_once(self):
        self._run_desktop().assert_called_once_with("http://127.0.0.1:8765/")

    def test_desktop_browser_url_carries_token(self):
        opened = self._run_desktop("--web-auth", "token", "--web-token", "x" * 20)
        opened.assert_called_once_with(f"http://127.0.0.1:8765/?token={'x' * 20}")

    def test_no_browser_flag_skips_it(self):
        self._run_desktop("--no-browser").assert_not_called()

    def test_headless_never_opens_browser(self):
        self._run_desktop("--headless").assert_not_called()


    def test_cli_backend_and_vram_override_saved(self):
        self._run("--backend", "rocm", "--vram-gb", "6")
        api = self.apis[0]
        self.assertEqual((api.selected_backend, api.vram_gb), ("rocm", 6.0))

    def test_no_update_flag_reaches_api(self):
        self._run("--no-update")
        self.assertTrue(self.apis[0].no_update)
        self._run()
        self.assertFalse(self.apis[1].no_update)

    def test_saved_backend_and_vram_kept_without_flags(self):
        self._run()
        api = self.apis[0]
        self.assertEqual((api.selected_backend, api.vram_gb), ("cpu", 4.0))

    def test_hw_warmup_replaces_prewarm(self):
        for argv, check_updates in (((), True), (("--headless",), False), (("--no-update",), False)):
            with self.subTest(argv=argv):
                client.hw_warmup._load_hw_cache.reset_mock(); client.hw_warmup._start_hw_warmup.reset_mock()
                self._run(*argv)
                client.hw_warmup._load_hw_cache.assert_called_once_with()
                client.hw_warmup._start_hw_warmup.assert_called_once_with(self.apis[-1], check_updates)
        client.hw_warmup._prewarm_gpu.assert_not_called()

    def test_server_gets_page_sink_and_checks(self):
        self._run("--server", "https://coord.example", "--rounds", "3")
        api, opts, srv = self.apis[0], self.app_opts[0], self.servers[0]
        self.assertEqual((api.server_url, api.max_rounds), ("https://coord.example", 3))
        self.assertEqual(len(api.sinks), 1)
        self.assertIs(opts["sink"], api.sinks[0])
        self.assertIsInstance(opts["sink"], web_sink.WebSink)
        self.assertIn("window.__CROWD_WEB__", opts["html"])
        self.assertIn("v" + client.CLIENT_VERSION, opts["html"])
        self.assertNotIn("__LOGO__", opts["html"])
        self.assertIn("127.0.0.1", opts["allowed_hosts"])
        self.assertIsNone(opts["token"])  # auto on loopback: no token
        self.assertEqual((srv.host, srv.port), ("127.0.0.1", 8765))

    def test_token_required_off_loopback(self):
        self._run("--web-host", "10.0.0.5")
        token = self.app_opts[0]["token"]
        self.assertTrue(token)
        self.assertEqual(self.token_file.read_text().strip(), token)
        self.assertIn("10.0.0.5", self.app_opts[0]["allowed_hosts"])

    def test_star_turns_host_check_off(self):
        client.os.environ["CROWDGPT_WEB_ALLOWED_HOSTS"] = "*"
        self._run()
        self.assertIsNone(self.app_opts[0]["allowed_hosts"])

    def test_cli_credentials_log_in_without_starting(self):
        self._run("--token", "tok-cli")
        api = self.apis[0]
        self.assertEqual(api.auth_token, "tok-cli")
        self.assertIn("login_success", [ev for ev, _ in api.events])
        api.start.assert_not_called()

    def test_headless_starts_training_after_login(self):
        self._run("--headless", "--token", "tok-cli")
        api = self.apis[0]
        self.assertEqual(api.auth_token, "tok-cli")
        api.start.assert_called_once_with()

    def test_no_web_autostart_flag_keeps_it_idle(self):
        self._run("--headless", "--no-web-autostart", "--token", "tok-cli")
        self.apis[0].start.assert_not_called()

    def test_autostart_never_starts_without_login(self):
        self._run("--headless")  # no credentials, no saved session: the page shows its login
        self.apis[0].start.assert_not_called()

    def test_bad_config_returns_2_before_starting(self):
        self.assertEqual(self._run("--web-port", "0"), 2)
        self.assertEqual((self.apis, self.servers), ([], []))

    def test_missing_page_returns_4(self):
        client.webpage._load_client_html_template.return_value = None
        self.assertEqual(self._run(), 4)
        self.assertEqual(self.servers, [])


class OpenWebBrowser(unittest.TestCase):
    URL = "http://localhost:8765/?token=" + "t" * 32

    def _open(self, **behaviour):
        with mock.patch.object(client.web_runner.webbrowser, "open", **behaviour) as opened:
            client.web_runner._open_web_browser(_parse("--web"), self.URL)
        opened.assert_called_once_with(self.URL)

    def test_failure_warns_with_url(self):
        for behaviour in ({"return_value": False}, {"side_effect": client.web_runner.webbrowser.Error("none")}):
            with self.subTest(**{k: repr(v) for k, v in behaviour.items()}):
                with self.assertLogs(client.log, "WARNING") as cm:
                    self._open(**behaviour)
                self.assertEqual(len(cm.records), 1)
                self.assertIn(self.URL, cm.records[0].getMessage())

    def test_success_is_quiet(self):
        with self.assertNoLogs(client.log, "WARNING"):
            self._open(return_value=True)


class HwWarmup(unittest.TestCase):
    """The startup hardware steps run_gui and run_web share."""
    def setUp(self):
        for p in (mock.patch.dict(client.hwprobe._BACKEND_CACHE), mock.patch.dict(client.hwprobe._HW_PROBE),
                  mock.patch.dict(client.hwprobe._WARMUP)):
            p.start(); self.addCleanup(p.stop)

    def test_load_hw_cache_fills_backend_cache(self):
        data = {"available": {"cpu": True, "cuda": True}, "gpus": [{"idx": 0}], "preferred": "cuda"}
        with mock.patch.object(client.hwprobe, "_hw_cache_load", return_value=data):
            client.hw_warmup._load_hw_cache()
        self.assertIs(client.hwprobe._HW_PROBE["data"], data)
        self.assertEqual(client.hwprobe._BACKEND_CACHE["available"], {"cpu": True, "cuda": True})
        self.assertEqual(client.hwprobe._BACKEND_CACHE["gpus"], [{"idx": 0}])
        self.assertEqual(client.hwprobe._BACKEND_CACHE["preferred"], "cuda")

    def test_load_hw_cache_without_cache_changes_nothing(self):
        before = dict(client.hwprobe._BACKEND_CACHE)
        with mock.patch.object(client.hwprobe, "_hw_cache_load", return_value=None):
            client.hw_warmup._load_hw_cache()
        self.assertEqual(client.hwprobe._BACKEND_CACHE, before)

    def _warmup(self, check_updates, uploading=False):
        api = object()
        with mock.patch.object(client.hwprobe, "_probe_backends_now") as probe, \
             mock.patch.object(client, "check_for_update", return_value=False) as update, \
             mock.patch.object(client.package_state, "STATE", "release"), \
             mock.patch.object(client.upload, "_upload_active", return_value=uploading), \
             mock.patch.object(client.hf_cache, "prune_hf_cache") as prune:
            client.hw_warmup._hw_warmup(api, check_updates)
        probe.assert_called_once_with(api)
        prune.assert_not_called()
        self.assertFalse(client.hwprobe._WARMUP["active"])
        return update

    def test_warmup_probes_and_checks_updates(self):
        self._warmup(True).assert_called_once_with()

    def test_warmup_skips_update_check(self):
        self._warmup(False).assert_not_called()
        self._warmup(True, uploading=True).assert_not_called()

    def test_importing_the_client_does_not_prune(self):
        # #197: any second process in the install (--help, --login, --doctor, a --gpu worker) ran the
        # prune at import, before _upload_active exists, and could delete a delta another process was
        # still uploading. The merge of #196 brought the call back; keep it out of module level.
        import ast
        tree = ast.parse((REPO / "client.py").read_text(encoding="utf-8"))
        calls = [n for stmt in tree.body if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                 for n in ast.walk(stmt)
                 if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "prune_hf_cache"]
        self.assertEqual([n.lineno for n in calls], [])


class DashboardCoordinator(unittest.TestCase):
    def test_configured_url_is_rendered_with_html_escaping(self):
        template = f'<input value="{client.config.DEFAULT_SERVER}"> <input value="{client.config.DEFAULT_SERVER}">'
        url = 'https://coordinator.invalid/a?x="1"&y=2'
        rendered = client.webpage.render_client_html(template, url)
        self.assertEqual(rendered.count('value="https://coordinator.invalid/a?x=&quot;1&quot;&amp;y=2"'), 2)

    def test_desktop_window_uses_the_selected_coordinator(self):
        url = "https://coordinator.invalid"
        window = {}

        def create(title, html, kwargs):
            window.update(html=html, api=kwargs["js_api"])
            return mock.MagicMock()

        template = (REPO / "client.html").read_text(encoding="utf-8")
        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        with mock.patch.multiple(client.webviewlib, _WEBVIEW_OK=True, webview=mock.DEFAULT), \
             mock.patch.multiple(client.device_state, _GUI_MODE=False), \
             mock.patch.multiple(client.hw_warmup, _load_hw_cache=mock.DEFAULT), \
             mock.patch.multiple(client.stall_watchdog, _start_stall_watchdog=mock.DEFAULT), \
             mock.patch.multiple(client.dash_glue, _gpu_live_start=mock.DEFAULT), \
             mock.patch.multiple(client.update_policy, _idle_update_start=mock.DEFAULT), \
             mock.patch.multiple(client.ui_watchdog, _start_ui_health_watchdog=mock.DEFAULT), \
             mock.patch.multiple(client.event_sink, PywebviewSink=mock.DEFAULT), \
             mock.patch.multiple(client.webpage, _load_client_html_template=mock.MagicMock(return_value=template)), \
             mock.patch.multiple(client.gui, _start_icon_kwargs=mock.MagicMock(return_value={}), _create_window_safe=create):
            self.assertEqual(client.gui.run_gui(_parse("--server", url)), 0)
        self.assertEqual(window["api"].server_url, url)

    def test_closing_the_desktop_window_stops_the_gpu_box_reader(self):
        url = "https://coordinator.invalid"
        window = {}

        def create(title, html, kwargs):
            window.update(html=html, api=kwargs["js_api"])
            return mock.MagicMock()

        template = (REPO / "client.html").read_text(encoding="utf-8")
        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        tmp_ckpt = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_ckpt.cleanup)
        with mock.patch.dict(client.os.environ, {"CROWDGPT_DASH": "1"}, clear=False), \
             mock.patch.object(client.storage, "CHECKPOINT_DIR", Path(tmp_ckpt.name)), \
             mock.patch.object(client.dash, "requests", None), \
             mock.patch.multiple(client.webviewlib, _WEBVIEW_OK=True, webview=mock.DEFAULT), \
             mock.patch.multiple(client.device_state, _GUI_MODE=False), \
             mock.patch.multiple(client.hw_warmup, _load_hw_cache=mock.DEFAULT), \
             mock.patch.multiple(client.stall_watchdog, _start_stall_watchdog=mock.DEFAULT), \
             mock.patch.multiple(client.dash_glue, _gpu_live_start=mock.DEFAULT, _gpu_live_stop=mock.DEFAULT) as gpu, \
             mock.patch.multiple(client.update_policy, _idle_update_start=mock.DEFAULT), \
             mock.patch.multiple(client.ui_watchdog, _start_ui_health_watchdog=mock.DEFAULT), \
             mock.patch.multiple(client.event_sink, PywebviewSink=mock.DEFAULT), \
             mock.patch.multiple(client.webpage, _load_client_html_template=mock.MagicMock(return_value=template)), \
             mock.patch.multiple(client.gui, _start_icon_kwargs=mock.MagicMock(return_value={}), _create_window_safe=create):
            self.assertEqual(client.gui.run_gui(_parse("--server", url)), 0)
            dash_obj = getattr(window["api"], "_dash", None)
            self.assertIsNotNone(dash_obj)
            self.assertIsNotNone(dash_obj._thread)
            self.assertTrue(dash_obj._stop.is_set())
            dash_obj._thread.join(5.0)
            self.assertFalse(dash_obj._thread.is_alive())
            if dash_obj._past_thread is not None:
                dash_obj._past_thread.join(5.0)
                self.assertFalse(dash_obj._past_thread.is_alive())
        gpu["_gpu_live_start"].assert_called_once_with(window["api"])
        gpu["_gpu_live_stop"].assert_called_once_with(window["api"])        # webview.start() returned: the window is closed
        self.assertIn(f'id="login-server" value="{url}"', window["html"])
        self.assertIn(f'id="reg-server" value="{url}"', window["html"])


if __name__ == "__main__":
    unittest.main()
