"""--no-tokenizer is honoured on every start path: headless, --web and the desktop window.

The preview tokenizer is fetched from the Hugging Face Hub by start_tokenizer_loader() (a thread) or
_load_tokenizer_worker() (inline, headless). Api._rs(), the body of the training thread that Start runs
from the web UI or the window, used to call start_tokenizer_loader() unconditionally, so --no-tokenizer
only held in headless mode and for run_web's own startup.

Invariant: with --no-tokenizer, no call to the loader escapes the flag on the start paths covered here
(headless, run_web's startup, Start from the web UI, Start from the window). Paths added later are not
covered by construction.

The tests drive the real entry points (parse_args, run_web, run_gui, _run_headless, Api.start) and only
observe whether the loader is called. Start is simulated while run_web is serving and while the window is
open (webview.start), not after they returned. This is a simulation with mocks, not a UI click.
They are coupled to the internals of run_web / run_gui (the helpers patched below) and to Start
running through Api.start() and Api._rs: a refactor of those will need this file updated. That is intended.
Reuses the stubbed client from support.stub_client: no torch, no GUI, no network,
no download (the loaders, the overview dashboard and the window's idle update check are mocks).

    python -m unittest discover -s tests -p test_no_tokenizer.py -v
"""

import argparse
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import _TEMPLATE, SERVER, _parse, client

from crowdgpt.client.app import web as cw
from crowdgpt.client.app import web_app


class _BackendSetupReached(Exception):
    """Stops Api._rs right after the point where the tokenizer would be started."""


def _drive_training_thread(api):
    """Press Start: call Api.start() (what the web UI's "start" call and the window's js_api run), wait for the
    training thread it spawns, and stop that thread at the backend setup. The loaders are mocks.

    Returns the start_tokenizer_loader mock."""
    api.emit = mock.MagicMock()
    with (
        mock.patch.multiple(
            client.tokenizer, start_tokenizer_loader=mock.DEFAULT, _load_tokenizer_worker=mock.DEFAULT
        ) as m,
        mock.patch.multiple(client.device_state, _GUI_MODE=False),
        mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT) as b,
        mock.patch.multiple(client.autopause, _activity_pause_enabled=mock.MagicMock(return_value=False)),
    ):
        m["_do_backend_setup"] = b["_do_backend_setup"]
        m["_do_backend_setup"].side_effect = _BackendSetupReached("stop here")
        api.start()  # spawns the training thread (Api._rs)
        api.thread.join(10)  # _rs catches the setup error, logs it and returns
        assert not api.thread.is_alive(), "the training thread did not reach the backend setup"
        m["_load_tokenizer_worker"].assert_not_called()
    m["_do_backend_setup"].assert_called_once()  # the thread really ran up to (and past) the tokenizer point
    return m["start_tokenizer_loader"]


class TrainingThread(unittest.TestCase):
    """Start on an Api built without __init__, as several existing tests do (covers the class default)."""

    def _api(self):
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.stop_event = threading.Event()
        api._hw_changed = False
        api.thread = None
        api._activity_monitor = None
        api.selected_backend = "cpu"
        api.vram_gb = 0.0
        return api

    def test_default_still_loads_the_tokenizer(self):
        _drive_training_thread(self._api()).assert_called_once_with()

    def test_flag_skips_the_tokenizer(self):
        api = self._api()
        api.no_tokenizer = True
        _drive_training_thread(api).assert_not_called()


class WebEntryPoint(unittest.TestCase):
    """client.py --web [--no-tokenizer]: run_web's own startup, then a training Start from the web UI."""

    def setUp(self):
        self.apis = []
        real_api = client.jsapi.Api
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)

        def make_api():
            api = real_api()
            self.apis.append(api)
            return api

        server = mock.MagicMock()
        server.start.return_value = ("127.0.0.1", 8765)
        self.loader = mock.MagicMock()
        patches = [
            mock.patch.object(client.jsapi, "Api", side_effect=make_api),
            mock.patch.object(client.tokenizer, "start_tokenizer_loader", self.loader),
            mock.patch.object(client.hw_warmup, "_load_hw_cache"),
            mock.patch.object(client.hw_warmup, "_start_hw_warmup"),
            mock.patch.object(client.dash_glue, "_dash_start"),  # its thread fetches public coordinator data
            mock.patch.object(client.stall_watchdog, "_start_stall_watchdog"),
            mock.patch.object(client.headless, "_install_stop_signal_handlers"),
            mock.patch.object(client.web_runner.webbrowser, "open"),
            mock.patch.object(client.webpage, "_load_client_html_template", return_value=_TEMPLATE),
            mock.patch.object(client.upload, "_join_upload"),
            mock.patch.object(client.accounts, "do_login", return_value=(None, "network")),
            mock.patch.object(client.storage, "WEB_TOKEN_FILE", Path(tmp.name) / "web_token"),
            mock.patch.object(cw, "WebServer", return_value=server),
            mock.patch.object(web_app, "create_web_app", return_value="app"),
            mock.patch.dict(client.os.environ, {}, clear=False),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        for name in (
            "CROWDGPT_WEB_HOST",
            "CROWDGPT_WEB_PORT",
            "CROWDGPT_WEB_AUTH",
            "CROWDGPT_WEB_TOKEN",
            "CROWDGPT_WEB_ALLOWED_HOSTS",
            "CROWDGPT_WEB_AUTOSTART",
            "CROWDGPT_TOKEN",
            "CROWDGPT_PASSWORD",
        ):
            client.os.environ.pop(name, None)

    def _run(self, *argv):
        apis, during = self.apis, []

        class StartOnceThenStop(threading.Event):
            def wait(self, timeout=None):  # run_web serves until this returns True
                # Start is pressed from the web UI while the server is up, then SIGTERM arrives.
                during.append(_drive_training_thread(apis[0]).call_count)
                return True

        self.assertEqual(
            client.web_runner.run_web(_parse("--web", "--no-browser", *argv), stop_event=StartOnceThenStop()), 0
        )
        self.assertEqual(len(self.apis), 1)
        self.assertEqual(len(during), 1)
        return self.loader.call_count, during[0]

    def test_default_still_loads_the_tokenizer(self):
        startup, training = self._run()
        self.assertEqual(startup, 1)
        self.assertEqual(training, 1)

    def test_flag_skips_the_tokenizer_at_startup_and_on_start(self):
        self.assertEqual(self._run("--no-tokenizer"), (0, 0))


class DesktopWindow(unittest.TestCase):
    """client.py [--no-tokenizer] (the window): a training Start from the window's js_api."""

    def _run(self, *argv):
        created, during = {}, []

        def create(title, html, kwargs):
            created["api"] = kwargs["js_api"]
            return mock.MagicMock()

        def window_open(*args, **kwargs):  # webview.start() blocks while the window is open
            during.append(_drive_training_thread(created["api"]))  # Start is pressed in the window

        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        with (
            mock.patch.multiple(client.webviewlib, _WEBVIEW_OK=True, webview=mock.DEFAULT) as m,
            mock.patch.multiple(client.device_state, _GUI_MODE=False),
            mock.patch.multiple(client.hw_warmup, _load_hw_cache=mock.DEFAULT),
            mock.patch.multiple(client.stall_watchdog, _start_stall_watchdog=mock.DEFAULT),
            mock.patch.multiple(client.ui_watchdog, _start_ui_health_watchdog=mock.DEFAULT),
            mock.patch.multiple(client.event_sink, PywebviewSink=mock.DEFAULT),
            mock.patch.multiple(client.dash_glue, _dash_start=mock.DEFAULT),
            mock.patch.multiple(client.update_policy, _idle_update_start=mock.DEFAULT),
            mock.patch.multiple(client.webpage, _load_client_html_template=mock.MagicMock(return_value=_TEMPLATE)),
            mock.patch.multiple(
                client.gui, _start_icon_kwargs=mock.MagicMock(return_value={}), _create_window_safe=create
            ),
            mock.patch.multiple(client.tokenizer, start_tokenizer_loader=mock.DEFAULT) as t,
        ):
            m["webview"].start.side_effect = window_open
            self.assertEqual(client.gui.run_gui(_parse(*argv)), 0)
        t["start_tokenizer_loader"].assert_not_called()  # the window itself never loads it before Start
        self.assertEqual(len(during), 1)
        return during[0]

    def test_default_still_loads_the_tokenizer(self):
        self._run().assert_called_once_with()

    def test_flag_skips_the_tokenizer(self):
        self._run("--no-tokenizer").assert_not_called()


class _Halt(Exception):
    """Raised by the first step after the headless tokenizer point."""


class Headless(unittest.TestCase):
    """client.py --headless [--no-tokenizer]: the inline loader (already honoured the flag; kept covered)."""

    def _run(self, no_tokenizer):
        args = argparse.Namespace(
            password=None,
            token="tok",
            anon=False,
            user=None,
            server=SERVER,
            backend="cpu",
            vram_gb=0.0,
            no_tokenizer=no_tokenizer,
            dry_run=False,
            rounds=1,
            no_update=True,
        )
        with (
            mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT),
            mock.patch.multiple(
                client.tokenizer, _load_tokenizer_worker=mock.DEFAULT, start_tokenizer_loader=mock.DEFAULT
            ) as m,
            mock.patch.multiple(client.headless, _install_stop_signal_handlers=mock.DEFAULT) as h,
        ):
            h["_install_stop_signal_handlers"].side_effect = _Halt()
            with self.assertRaises(_Halt):
                client.headless._run_headless(
                    args, mock.MagicMock(), control=client.run_control.HeadlessRunControl(None)
                )
        m["start_tokenizer_loader"].assert_not_called()
        return m["_load_tokenizer_worker"]

    def test_default_still_loads_the_tokenizer(self):
        self._run(False).assert_called_once_with()

    def test_flag_skips_the_tokenizer(self):
        self._run(True).assert_not_called()

    def test_cli_flag_is_parsed(self):
        for mode in (("--headless",), ("--web",), ()):  # () is the window
            with self.subTest(mode=mode):
                self.assertTrue(_parse(*mode, "--no-tokenizer").no_tokenizer)
                self.assertFalse(_parse(*mode).no_tokenizer)


if __name__ == "__main__":
    unittest.main()
