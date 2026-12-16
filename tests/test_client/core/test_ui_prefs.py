"""Desktop window: theme, custom CSS and tab icon survive a restart (#187).

pywebview drops the page's localStorage on exit, so client.py keeps these settings on disk.
Reuses the stubbed client import from test_coordinator_rejected: no torch, no GUI, no network.

    python -m unittest discover -s tests -v
"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from crowdgpt.client.app import web as cw
from crowdgpt.client.app import web_app
from support.stub_client import client

THEME, CSS, ICON = "crowdgpt-theme", "crowdgpt-user-theme", "crowdgpt-favicon"
_PAGE = "<html><head></head><body><script>page()</script></body></html>"


class _PrefsCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "ui_prefs.json"
        p = mock.patch.object(client.ui_prefs, "UI_PREFS_FILE", self.path, create=True)
        p.start(); self.addCleanup(p.stop)
        self.api = client.jsapi.Api.__new__(client.jsapi.Api)  # skip __init__: no backend probing, no files


class UiPrefsStorage(_PrefsCase):
    def test_settings_round_trip(self):
        want = {THEME: "dark", CSS: ":root{--bg:#123456}", ICON: '{"type":"emoji","value":"x"}'}
        for k, v in want.items(): self.api.set_ui_pref(k, v)
        self.assertEqual(client.ui_prefs._load_ui_prefs(), want)

    def test_none_removes_only_that_setting(self):
        self.api.set_ui_pref(THEME, "dark"); self.api.set_ui_pref(CSS, "x")
        self.api.set_ui_pref(CSS, None)
        self.assertEqual(client.ui_prefs._load_ui_prefs(), {THEME: "dark"})

    def test_unknown_key_bad_type_and_oversize_are_ignored(self):
        self.api.set_ui_pref(THEME, "dark")
        for k, v in (("other", "x"), (THEME, 5), ([], "x"), (CSS, "x" * (client.ui_prefs.UI_PREF_MAX_CHARS + 1))):
            with self.subTest(key=k): self.api.set_ui_pref(k, v)
        self.assertEqual(client.ui_prefs._load_ui_prefs(), {THEME: "dark"})

    def test_missing_or_corrupt_file_means_no_settings(self):
        self.assertEqual(client.ui_prefs._load_ui_prefs(), {})
        for raw in (b"{", b"[]", b"null", b"\xff\xfe", json.dumps({THEME: 5, "other": "x"}).encode()):
            with self.subTest(raw=raw):
                self.path.write_bytes(raw)
                self.assertEqual(client.ui_prefs._load_ui_prefs(), {})

    def test_failed_write_does_not_raise(self):
        with mock.patch.object(client.storage, "_write_private", side_effect=OSError("disk full")) as w:
            self.api.set_ui_pref(THEME, "dark")
        w.assert_called_once()

    def test_not_callable_over_http(self):
        self.assertTrue(callable(client.jsapi.Api.set_ui_pref))
        self.assertNotIn("set_ui_pref", web_app.WEB_API_METHODS)


class RenderGuiHtml(_PrefsCase):
    def test_settings_come_before_the_page_script(self):
        self.api.set_ui_pref(THEME, "dark")
        out = client.webpage.render_gui_html(_PAGE)
        self.assertLess(out.index(THEME), out.index("page()"))
        self.assertTrue(out.endswith("<script>page()</script></body></html>"))

    def test_saved_text_cannot_close_the_script(self):
        self.api.set_ui_pref(CSS, "</script><b>")
        self.assertNotIn("</script><b>", client.webpage.render_gui_html(_PAGE))

    @unittest.skipUnless(shutil.which("node"), "needs node")
    def test_page_reads_saved_values_and_sends_changes(self):
        self.api.set_ui_pref(THEME, "dark")
        out = client.webpage.render_gui_html(_PAGE)
        shim = out[out.index("<script>") + len("<script>"):out.index("</script>")]
        js = """
const calls=[],ready=[];globalThis.window=globalThis;
window.addEventListener=(n,f)=>{if(n==='pywebviewready')ready.push(f)};
%s
const L=window.localStorage,first=L.getItem('crowdgpt-theme'),none=L.getItem('crowdgpt-favicon');
L.setItem('crowdgpt-theme','light');
window.pywebview={api:{set_ui_pref:(k,v)=>{calls.push([k,v]);return Promise.resolve()}}};
ready.forEach(f=>f());
L.setItem('crowdgpt-user-theme','x');L.removeItem('crowdgpt-user-theme');L.setItem('motd','today');
setTimeout(()=>console.log(JSON.stringify({first,none,now:L.getItem('crowdgpt-theme'),motd:L.getItem('motd'),calls})),20);
""" % shim
        got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(got, {"first": "dark", "none": None, "now": "light", "motd": "today",
                               "calls": [[THEME, "light"], [CSS, "x"], [CSS, None]]})


class RunGuiUsesSavedSettings(_PrefsCase):
    def test_window_and_watchdog_reload_use_current_settings(self):
        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        self.api.set_ui_pref(CSS, "first-look")
        with mock.patch.multiple(client.webviewlib, _WEBVIEW_OK=True, webview=mock.MagicMock()), \
             mock.patch.multiple(client.device_state, _GUI_MODE=False), \
             mock.patch.multiple(client.jsapi, Api=mock.MagicMock()), \
             mock.patch.multiple(client.hw_warmup, _load_hw_cache=mock.DEFAULT), \
             mock.patch.multiple(client.stall_watchdog, _start_stall_watchdog=mock.DEFAULT), \
             mock.patch.multiple(client.webpage, _load_client_html_template=lambda: _PAGE), \
             mock.patch.multiple(client.gui, _start_icon_kwargs=lambda: {}, _create_window_safe=mock.DEFAULT) as m, \
             mock.patch.multiple(client.dash_glue, _gpu_live_start=mock.DEFAULT), \
             mock.patch.multiple(client.ui_watchdog, _start_ui_health_watchdog=mock.DEFAULT) as m_watchdog:
            m.update(m_watchdog)
            self.assertEqual(client.gui.run_gui(mock.Mock(no_update=True)), 0)
        self.assertIn("first-look", m["_create_window_safe"].call_args.args[1])
        self.api.set_ui_pref(CSS, "second-look")
        reloaded = m["_start_ui_health_watchdog"].call_args.args[1]()
        self.assertIn("second-look", reloaded)
        self.assertNotIn("first-look", reloaded)


if __name__ == "__main__":
    unittest.main()
