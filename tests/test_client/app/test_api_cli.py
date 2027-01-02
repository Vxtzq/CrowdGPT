"""The web entry point logs in from CLI credentials (crowd_web) and caps Api rounds (WEB-12).

Reuses the stubbed client import from test_coordinator_rejected: no torch, no GUI, no network.

    python -m unittest discover -s tests -v
"""
import argparse
import sys
import threading
import unittest
from unittest import mock

from crowdgpt.client.app import web as cw
from crowdgpt.client.app import web_login
from support.stub_client import REPO, SERVER, _Events, _fast_sleep, client


def _args(**kw):
    base = {"anon": False, "token": None, "user": None, "password": None}
    return argparse.Namespace(**{**base, **kw})


class _FakeApi:
    def __init__(self):
        self.server_url = SERVER; self.auth_token = None; self.username = None
        self.emit = _Events(); self.start = mock.MagicMock()


class CliLogin(unittest.TestCase):
    def setUp(self):
        self.api = _FakeApi()
        self.do_login = mock.MagicMock(return_value=("tok-pw", None))

    def _login(self, env=None, saved=None, autostart=False, **kw):
        creds = web_login.cli_credentials(_args(**kw), env or {})
        return web_login.web_autologin(self.api, creds, saved, self.do_login, autostart=autostart)

    def _success(self):
        return [d for ev, d in self.api.emit.items if ev == "login_success"]

    def test_update_resume_restores_and_starts_without_autostart(self):
        self.api._resume = True
        saved = {"token": "tok-saved", "username": "alice", "server": SERVER}
        self.assertTrue(self._login(saved=saved))
        self.assertEqual((self.api.auth_token, self.api.username), ("tok-saved", "alice"))
        self.api.start.assert_called_once()

    def test_update_resume_of_an_anonymous_session_starts_it_again(self):
        self.api._resume = True
        self.assertTrue(self._login())
        self.assertEqual((self.api.auth_token, self.api.username), (None, "anonymous"))
        self.assertEqual(self._success()[0]["username"], "anonymous")
        self.api.start.assert_called_once()

    def test_no_resume_and_nothing_given_shows_the_login_screen(self):
        self.assertFalse(self._login())
        self.api.start.assert_not_called()

    def test_anon(self):
        self.assertTrue(self._login(anon=True, token="t", user="u", password="p"))
        self.assertIsNone(self.api.auth_token)
        self.assertEqual(self._success()[0]["username"], "anonymous")
        self.do_login.assert_not_called()

    def test_token_from_flag_or_env(self):
        self.assertTrue(self._login(token="tok-flag", user="u", password="p"))
        self.assertEqual(self.api.auth_token, "tok-flag")
        self.do_login.assert_not_called()
        self.api = _FakeApi()
        self.assertTrue(self._login(env={"CROWDGPT_TOKEN": "tok-env"}))
        self.assertEqual(self.api.auth_token, "tok-env")

    def test_user_and_password_from_flag_or_env(self):
        self.assertTrue(self._login(user="u", password="pw"))
        self.do_login.assert_called_once_with(SERVER, "u", "pw")
        self.assertEqual((self.api.auth_token, self.api.username), ("tok-pw", "u"))
        self.assertEqual(self._success()[0]["username"], "u")
        self.api = _FakeApi()
        self.assertTrue(self._login(env={"CROWDGPT_PASSWORD": "envpw"}, user="u"))
        self.assertEqual(self.do_login.call_args.args, (SERVER, "u", "envpw"))

    def test_failed_login_emits_error_and_does_not_start(self):
        self.do_login.return_value = (None, "invalid_credentials")
        self.assertFalse(self._login(autostart=True, user="u", password="bad"))
        self.assertIn(("login_error", {"code": "invalid_credentials"}), self.api.emit.items)
        self.assertEqual(self._success(), [])
        self.assertIsNone(self.api.auth_token)
        self.api.start.assert_not_called()

    def test_user_without_password_is_an_error(self):
        self.assertFalse(self._login(autostart=True, user="u"))
        self.assertIn(("login_error", {"code": "missing_password"}), self.api.emit.items)
        self.do_login.assert_not_called()
        self.api.start.assert_not_called()

    def test_saved_session_for_the_same_server(self):
        saved = {"token": "tok-saved", "username": "sam", "server": SERVER + "/"}
        self.assertTrue(self._login(saved=saved))
        self.assertEqual((self.api.auth_token, self.api.username), ("tok-saved", "sam"))

    def test_saved_session_for_another_server_is_ignored(self):
        saved = {"token": "tok-saved", "username": "sam", "server": "https://elsewhere"}
        self.assertFalse(self._login(saved=saved, autostart=True))
        self.assertIsNone(self.api.auth_token)
        self.assertEqual(self.api.emit.items, [])
        self.api.start.assert_not_called()

    def test_no_credentials_is_quiet(self):
        self.assertFalse(self._login(autostart=True))
        self.assertEqual(self.api.emit.items, [])
        self.api.start.assert_not_called()

    def test_autostart_starts_once_after_login(self):
        self.assertTrue(self._login(autostart=True, token="t"))
        self.api.start.assert_called_once_with()
        self.api = _FakeApi()
        self.assertTrue(self._login(token="t"))
        self.api.start.assert_not_called()

    def test_cli_credentials_are_not_saved(self):
        with mock.patch.object(client.accounts, "_save_auth_token") as save:
            for kw in ({"token": "t"}, {"user": "u", "password": "p"}, {"anon": True}):
                with self.subTest(kw=kw):
                    self.api = _FakeApi()
                    self._login(**kw)
        save.assert_not_called()


class RoundCap(unittest.TestCase):
    SAFETY = 6  # a regression fails instead of looping forever

    def setUp(self):
        self.api = client.jsapi.Api.__new__(client.jsapi.Api)
        self.api.emit = self.events = _Events()
        self.api.stop_event = threading.Event()
        self.api.auth_token = "tok"; self.api.server_url = SERVER
        self.api.selected_backend = "cpu"; self.api.vram_gb = 0.0
        self.api.no_tokenizer = True  # Keep the preview loader out of mocked training rounds.
        self.api._check_updates_between_rounds = mock.MagicMock()
        self.patched = {}
        for p in (mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT, _gpu_preflight=mock.DEFAULT),
                  mock.patch.multiple(client.vram_budget, apply_vram_override=mock.DEFAULT)):
            self.patched.update(p.start()); self.addCleanup(p.stop)
        self.patched["_gpu_preflight"].return_value = True
        p = mock.patch.object(client.time, "sleep", side_effect=_fast_sleep(self.api.stop_event))
        p.start(); self.addCleanup(p.stop)
        self.rounds = 0

    def _run(self, fail=False):
        def round_fn(*_a, **_k):
            self.rounds += 1
            if self.rounds >= self.SAFETY: self.api.stop_event.set()
            if fail: raise RuntimeError("boom")
        with mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=round_fn):
            self.api._rs()

    def test_stops_after_max_rounds(self):
        self.api.max_rounds = 2
        self._run()
        self.assertEqual(self.rounds, 2)
        self.assertTrue(any("Reached 2 rounds" in line for line in self.events.logs()), self.events.logs())
        self.assertEqual(self.events.items[-2], ("status", "idle"))

    def test_failed_rounds_count_too(self):
        self.api.max_rounds = 2
        self._run(fail=True)
        self.assertEqual(self.rounds, 2)

    def test_zero_means_no_cap(self):
        self._run()  # no max_rounds set: the class default applies
        self.assertEqual(self.rounds, self.SAFETY)


class NoUpdate(unittest.TestCase):
    def _check(self, **attrs):
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = _Events()
        for k, v in attrs.items(): setattr(api, k, v)
        # A released install: in dev mode (the suite's own copy on an unsigned branch) updates are only offered.
        with mock.patch.object(client, "_newer_release", return_value=(None, None)) as check, \
             mock.patch.object(client.package_state, "STATE", "release"), \
             mock.patch.object(client.upload, "_upload_active", return_value=False):
            api._check_updates_between_rounds()
        return check

    def test_checks_between_rounds_by_default(self):
        self._check().assert_called_once_with()

    def test_no_update_skips_the_check(self):
        self._check(no_update=True).assert_not_called()


class HeadlessStart(unittest.TestCase):
    """A headless start: 'auto' installs, 'ask' says in the log that a release is available."""

    def _start(self, mode, remote="99.0", state="release"):
        client.update_policy._UPDATE_PROMPTED.clear()
        self.addCleanup(client.update_policy._UPDATE_PROMPTED.clear)
        with mock.patch.object(client.update_policy, "_update_mode", return_value=mode), \
             mock.patch.object(client.package_state, "STATE", state), \
             mock.patch.object(client, "_fetch_remote_version", return_value=(remote, "a" * 64, "b" * 64)), \
             mock.patch.object(client, "check_for_update", return_value=False) as install, \
             self.assertNoLogs("client", "WARNING") if remote is None else self.assertLogs("client", "WARNING") as logs:
            client.update_policy._check_at_start()
        return install, ("\n".join(logs.output) if remote is not None else "")

    def test_ask_names_the_release_and_how_to_install_it(self):
        install, said = self._start("ask")
        install.assert_not_called()
        self.assertIn("version 99.0 is available", said)
        self.assertIn("CROWDGPT_UPDATE_POLICY=auto", said)

    def test_ask_in_dev_mode_points_to_repair(self):
        _install, said = self._start("ask", state="dev")
        self.assertIn("--repair", said)
        self.assertIn(".bak", said)

    def test_ask_says_nothing_when_no_release_is_newer(self):
        self._start("ask", remote=None)

    def test_auto_installs(self):
        with mock.patch.object(client.update_policy, "_update_mode", return_value="auto"), \
             mock.patch.object(client, "check_for_update", return_value=False) as install:
            client.update_policy._check_at_start()
        install.assert_called_once_with()


class ManagedUpdates(unittest.TestCase):
    def test_managed_mode_refuses_update_actions(self):
        api = client.jsapi.Api()
        api.no_update = True
        with mock.patch.object(api, "emit") as emit, \
             mock.patch.object(client.update_policy, "_save_update_mode") as save, \
             mock.patch.object(client, "check_for_update") as update, \
             mock.patch.object(client.api_updates.threading, "Thread") as thread:
            api.get_update_policy()
            api.set_update_policy("auto")
            api.update_now()
        emit.assert_called_once_with("update_policy", {"mode": "off", "current": client.CLIENT_VERSION, "managed": True})
        save.assert_not_called()
        update.assert_not_called()
        thread.assert_not_called()
        self.assertEqual(client.webpage.render_client_html("__UPDATE_MODE__", updates_managed=True), "managed")

    def test_desktop_window_honours_no_update(self):
        window = {}

        def create(title, html, kwargs):
            window.update(html=html, api=kwargs["js_api"])
            return mock.MagicMock()

        template = (REPO / "client.html").read_text(encoding="utf-8")
        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        with mock.patch("sys.argv", ["client.py", "--no-update"]):
            args = client.arguments.parse_args()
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
            self.assertEqual(client.gui.run_gui(args), 0)
        self.assertTrue(window["api"].no_update)
        self.assertIn("var m='managed'", window["html"])
        with mock.patch.object(client.update_policy, "_check_updates_between_rounds") as between:
            window["api"]._check_updates_between_rounds()
        between.assert_not_called()

    def test_desktop_window_honours_backend_vram_and_rounds(self):
        window = {}

        def create(title, html, kwargs):
            window.update(api=kwargs["js_api"])
            return mock.MagicMock()

        template = (REPO / "client.html").read_text(encoding="utf-8")
        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        with mock.patch("sys.argv", ["client.py", "--no-update", "--backend", "cuda",
                                     "--vram-gb", "6", "--rounds", "3"]):
            args = client.arguments.parse_args()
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
            self.assertEqual(client.gui.run_gui(args), 0)
        api = window["api"]
        self.assertEqual((api.selected_backend, api.vram_gb, api.max_rounds), ("cuda", 6.0, 3))


if __name__ == "__main__":
    unittest.main()
