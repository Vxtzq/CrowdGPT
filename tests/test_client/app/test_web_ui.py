"""Web UI: config, server, auth and event streaming.

Reuses the stubbed client import from test_coordinator_rejected: no torch, no GUI, no network.

    python -m unittest discover -s tests -v
"""
import argparse
import asyncio
import importlib.util
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from crowdgpt.client.app import web as cw
from crowdgpt.client.app import web_app, web_auth, web_config, web_hosts, web_sink
from support.stub_client import _load_client, client
from support.web import _drain, _LoopThread, _subscribe


def _args(**kw):
    base = {"web": False, "web_host": None, "web_port": None, "web_auth": None, "web_token": None}
    base.update(kw)
    return argparse.Namespace(**base)


class ResolveWebConfig(unittest.TestCase):
    def test_defaults(self):
        cfg = web_config.resolve_web_config(_args(), {})
        self.assertEqual(cfg.host, "127.0.0.1")
        self.assertEqual(cfg.port, 8765)
        self.assertEqual(cfg.auth, "auto")
        self.assertIsNone(cfg.token)
        self.assertEqual(cfg.allowed_hosts, ())
        self.assertFalse(cfg.any_host)

    def test_env_used_when_no_flag(self):
        env = {"CROWDGPT_WEB_HOST": "0.0.0.0", "CROWDGPT_WEB_PORT": "9000",
               "CROWDGPT_WEB_AUTH": "token", "CROWDGPT_WEB_TOKEN": "e" * 16}
        cfg = web_config.resolve_web_config(_args(), env)
        self.assertEqual((cfg.host, cfg.port, cfg.auth, cfg.token), ("0.0.0.0", 9000, "token", "e" * 16))

    def test_flag_beats_env(self):
        env = {"CROWDGPT_WEB_HOST": "0.0.0.0", "CROWDGPT_WEB_PORT": "9000",
               "CROWDGPT_WEB_AUTH": "token", "CROWDGPT_WEB_TOKEN": "e" * 16}
        args = _args(web_host="::1", web_port=8000, web_auth="none", web_token="f" * 20)
        cfg = web_config.resolve_web_config(args, env)
        self.assertEqual((cfg.host, cfg.port, cfg.auth, cfg.token), ("::1", 8000, "none", "f" * 20))

    def test_empty_env_counts_as_unset(self):
        env = {"CROWDGPT_WEB_HOST": "", "CROWDGPT_WEB_PORT": "", "CROWDGPT_WEB_AUTH": "",
               "CROWDGPT_WEB_TOKEN": "", "CROWDGPT_WEB_ALLOWED_HOSTS": ""}
        cfg = web_config.resolve_web_config(_args(), env)
        self.assertEqual((cfg.host, cfg.port, cfg.auth, cfg.token), ("127.0.0.1", 8765, "auto", None))

    def test_auth_mode_is_case_insensitive(self):
        cfg = web_config.resolve_web_config(_args(), {"CROWDGPT_WEB_AUTH": " Token "})
        self.assertEqual(cfg.auth, "token")

    def test_autostart_defaults_on_only_when_headless(self):
        self.assertFalse(web_config.resolve_web_config(_args(), {}).autostart)
        self.assertTrue(web_config.resolve_web_config(_args(headless=True), {}).autostart)

    def test_autostart_env_and_flag(self):
        for raw, want in (("1", True), ("Yes", True), ("on", True), ("0", False), ("false", False), ("OFF", False)):
            with self.subTest(raw=raw):
                self.assertIs(web_config.resolve_web_config(_args(headless=not want), {"CROWDGPT_WEB_AUTOSTART": raw}).autostart, want)
        env = {"CROWDGPT_WEB_AUTOSTART": "1"}
        self.assertFalse(web_config.resolve_web_config(_args(web_autostart=False), env).autostart)
        self.assertTrue(web_config.resolve_web_config(_args(web_autostart=True), {"CROWDGPT_WEB_AUTOSTART": "0"}).autostart)

    def test_autostart_empty_env_uses_default(self):
        self.assertTrue(web_config.resolve_web_config(_args(headless=True), {"CROWDGPT_WEB_AUTOSTART": " "}).autostart)

    def test_invalid_autostart(self):
        with self.assertRaisesRegex(ValueError, "autostart"):
            web_config.resolve_web_config(_args(), {"CROWDGPT_WEB_AUTOSTART": "maybe"})

    def test_invalid_auth_mode(self):
        for src in (_args(web_auth="off"), ):
            with self.assertRaisesRegex(ValueError, "auth"):
                web_config.resolve_web_config(src, {})
        with self.assertRaisesRegex(ValueError, "auth"):
            web_config.resolve_web_config(_args(), {"CROWDGPT_WEB_AUTH": "nope"})

    def test_port_out_of_range(self):
        for bad in (0, -1, 65536):
            with self.subTest(port=bad), self.assertRaisesRegex(ValueError, "port"):
                web_config.resolve_web_config(_args(web_port=bad), {})
        for bad in ("0", "70000", "abc"):
            with self.subTest(env_port=bad), self.assertRaisesRegex(ValueError, "port"):
                web_config.resolve_web_config(_args(), {"CROWDGPT_WEB_PORT": bad})

    def test_port_bounds_accepted(self):
        self.assertEqual(web_config.resolve_web_config(_args(web_port=1), {}).port, 1)
        self.assertEqual(web_config.resolve_web_config(_args(web_port=65535), {}).port, 65535)

    def test_short_token_rejected(self):
        with self.assertRaisesRegex(ValueError, "16"):
            web_config.resolve_web_config(_args(web_token="x" * 15), {})
        with self.assertRaisesRegex(ValueError, "16"):
            web_config.resolve_web_config(_args(), {"CROWDGPT_WEB_TOKEN": "1234"})

    def test_token_of_16_accepted(self):
        self.assertEqual(web_config.resolve_web_config(_args(web_token="x" * 16), {}).token, "x" * 16)

    def test_token_with_header_or_cookie_unsafe_chars_rejected(self):
        bad_tokens = (
            "a" * 8 + "\r\n" + "b" * 8,
            "a" * 8 + "\n" + "b" * 8,
            "a" * 16 + ";Domain=evil",
            "a" * 16 + ' "quoted"',
            "a" * 16 + "\\slash",
            "a" * 8 + " " + "b" * 8,
            "a" * 16 + "ä",
        )
        for bad in bad_tokens:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    web_config.resolve_web_config(_args(web_token=bad), {})
                with self.assertRaises(ValueError):
                    web_config.resolve_web_config(_args(), {"CROWDGPT_WEB_TOKEN": bad})
        with self.assertRaises(ValueError):
            web_config.resolve_web_config(_args(web_token="a" * 16 + "\n"), {})

    def test_allowed_hosts_parsed(self):
        env = {"CROWDGPT_WEB_ALLOWED_HOSTS": " Crowd.Example.com , ,box.lan,crowd.example.com "}
        cfg = web_config.resolve_web_config(_args(), env)
        self.assertEqual(cfg.allowed_hosts, ("crowd.example.com", "box.lan"))
        self.assertFalse(cfg.any_host)

    def test_allowed_hosts_star(self):
        cfg = web_config.resolve_web_config(_args(), {"CROWDGPT_WEB_ALLOWED_HOSTS": "box.lan, *"})
        self.assertTrue(cfg.any_host)


class WebFlags(unittest.TestCase):
    def _parse(self, argv):
        from unittest import mock
        with mock.patch("sys.argv", ["client.py", *argv]), mock.patch.dict("os.environ", {}, clear=False):
            return client.arguments.parse_args()

    def test_flags_parse(self):
        a = self._parse(["--web", "--web-host", "::", "--web-port", "9001",
                         "--web-auth", "none", "--web-token", "t" * 16])
        self.assertTrue(a.web)
        self.assertEqual((a.web_host, a.web_port, a.web_auth, a.web_token), ("::", 9001, "none", "t" * 16))

    def test_flags_default_to_none(self):
        a = self._parse([])
        self.assertFalse(a.web)
        self.assertEqual((a.web_host, a.web_port, a.web_auth, a.web_token), (None, None, None, None))


class ResolveWebToken(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "web_token"

    def tearDown(self):
        self._tmp.cleanup()

    def test_override_wins_over_saved_file(self):
        self.path.write_text("saved-token-from-file-123")
        self.assertEqual(web_auth.resolve_web_token("override-token-abcdef", self.path), "override-token-abcdef")
        self.assertEqual(self.path.read_text(), "saved-token-from-file-123")

    def test_override_does_not_create_file(self):
        web_auth.resolve_web_token("override-token-abcdef", self.path)
        self.assertFalse(self.path.exists())

    def test_saved_file_used_and_stripped(self):
        self.path.write_text("saved-token-from-file-123\n")
        self.assertEqual(web_auth.resolve_web_token(None, self.path), "saved-token-from-file-123")

    def test_generated_when_no_file(self):
        token = web_auth.resolve_web_token(None, self.path)
        self.assertGreaterEqual(len(token), 40)
        self.assertEqual(self.path.read_text().strip(), token)

    @unittest.skipIf(os.name == "nt", "file modes are POSIX-only")
    def test_generated_file_mode_0600(self):
        web_auth.resolve_web_token(None, self.path)
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)

    def test_generated_token_reused(self):
        first = web_auth.resolve_web_token(None, self.path)
        self.assertEqual(web_auth.resolve_web_token(None, self.path), first)

    def test_empty_file_regenerated(self):
        self.path.write_text("  \n")
        token = web_auth.resolve_web_token(None, self.path)
        self.assertTrue(token)
        self.assertEqual(self.path.read_text().strip(), token)

    def test_unsafe_saved_file_or_override_rejected(self):
        with self.assertRaises(ValueError):
            web_auth.resolve_web_token("override;Path=/", self.path)
        self.path.write_text("line1\nline2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            web_auth.resolve_web_token(None, self.path)
        self.path.write_text("saved;Domain=evil\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            web_auth.resolve_web_token(None, self.path)

    def test_default_path_is_checkpoint_web_token(self):
        self.assertEqual(client.storage.WEB_TOKEN_FILE, client.storage.CHECKPOINT_DIR / "web_token")


class TokenGateValidation(unittest.TestCase):
    def test_query_token_redirect_normalizes_unsafe_paths_to_root(self):
        tok = "t" * 20

        async def _call(path):
            sent = []
            async def dummy_app(scope, receive, send): pass
            async def receive(): return {"type": "http.request", "body": b""}
            async def send(msg): sent.append(msg)
            gate = web_auth._TokenGate(dummy_app, tok)
            scope = {"type": "http", "method": "GET", "path": path,
                     "query_string": f"token={tok}".encode("ascii"), "headers": []}
            await gate(scope, receive, send)
            return sent[0]

        for bad_path in ("//evil.example", "///evil.example/path", "/\\evil.example",
                         "/foo\r\nX-Test: 1", "/path with space", "evil.example", "/über"):
            with self.subTest(path=bad_path):
                start = asyncio.run(_call(bad_path))
                headers = dict(start["headers"])
                self.assertEqual(start["status"], 303)
                self.assertEqual(headers[b"location"], b"/")
        ok_start = asyncio.run(_call("/events"))
        self.assertEqual(dict(ok_start["headers"])[b"location"], b"/events")

    def test_token_gate_rejects_unsafe_token(self):
        async def dummy_app(scope, receive, send): pass
        for bad in ("", "tok\r\nSet-Cookie: a=b", "tok;Path=/", "tok with space"):
            with self.subTest(token=bad):
                with self.assertRaises(ValueError):
                    web_auth._TokenGate(dummy_app, bad)


HOSTS = {  # host -> loopback?
    "127.0.0.1": True, "::1": True, "localhost": True,
    "0.0.0.0": False, "::": False, "192.168.1.20": False,
}


class IsLoopback(unittest.TestCase):
    def test_table(self):
        for host, want in HOSTS.items():
            with self.subTest(host=host):
                self.assertIs(web_config.is_loopback(host), want)

    def test_variants(self):
        cases = {"127.8.9.10": True, "LocalHost": True, "[::1]": True, " ::1 ": True,
                 "::ffff:127.0.0.1": True, "example.com": False, "": False}
        for host, want in cases.items():
            with self.subTest(host=host):
                self.assertIs(web_config.is_loopback(host), want)


class AuthRequired(unittest.TestCase):
    def test_matrix(self):
        for mode in web_config.WEB_AUTH_MODES:
            for host, loop in HOSTS.items():
                want = {"token": True, "none": False, "auto": not loop}[mode]
                with self.subTest(mode=mode, host=host):
                    self.assertIs(web_config.auth_required(mode, host), want)

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            web_config.auth_required("open", "127.0.0.1")


class WebUrl(unittest.TestCase):
    def test_formats_bound_address(self):
        cases = [
            (("127.0.0.1", 8765), "http://127.0.0.1:8765"),
            (("0.0.0.0", 80), "http://0.0.0.0:80"),
            (("::1", 8765, 0, 0), "http://[::1]:8765"),
            (("::", 9000, 0, 0), "http://[::]:9000"),
        ]
        for sockname, want in cases:
            with self.subTest(sockname=sockname):
                self.assertEqual(web_hosts.web_url(sockname), want)


class WebOpenUrl(unittest.TestCase):
    def test_open_url(self):
        tok = "t" * 32
        cases = [
            (("127.0.0.1", 8765), None, "http://127.0.0.1:8765/"),
            (("::1", 8765, 0, 0), tok, f"http://[::1]:8765/?token={tok}"),
            (("0.0.0.0", 9000), tok, f"http://localhost:9000/?token={tok}"),
            (("::", 9000, 0, 0), None, "http://localhost:9000/"),
            (("192.168.1.20", 8765), None, "http://192.168.1.20:8765/"),
        ]
        for sockname, token, want in cases:
            with self.subTest(sockname=sockname, token=bool(token)):
                self.assertEqual(web_hosts.web_open_url(sockname, token), want)


class WebStartupMessages(unittest.TestCase):
    TOKEN = "t" * 32

    def _logs(self, sockname, token, addresses=()):
        from unittest import mock
        with mock.patch.object(web_hosts, "_machine_addresses", return_value=(set(), set(addresses))), \
                self.assertLogs(web_hosts.log, "INFO") as cm:
            web_hosts.log_web_startup(sockname, token)
        return [(r.levelname, r.getMessage()) for r in cm.records]

    def test_unspecified_logs_network_urls(self):
        addrs = {"192.168.1.20", "10.0.0.5", "127.0.1.1", "::1", "fe80::1", "fd00::20"}
        for bind in ("0.0.0.0", "::"):
            with self.subTest(bind=bind):
                msgs = [m for _, m in self._logs((bind, 8765), self.TOKEN, addrs)]
                self.assertIn("[web] on your network: http://10.0.0.5:8765, http://192.168.1.20:8765, "
                              "http://[fd00::20]:8765", msgs)

    def test_no_network_line_without_addresses_or_off_wildcard(self):
        for sockname, addrs in ((("0.0.0.0", 8765), ()), (("0.0.0.0", 8765), {"127.0.1.1"}),
                                (("192.168.1.20", 8765), {"192.168.1.20"})):
            with self.subTest(sockname=sockname, addrs=addrs):
                msgs = [m for _, m in self._logs(sockname, self.TOKEN, addrs)]
                self.assertFalse(any("on your network" in m for m in msgs), msgs)

    def test_loopback_logs_url_only(self):
        self.assertEqual(self._logs(("127.0.0.1", 8765), None),
                         [("INFO", "[web] listening on http://127.0.0.1:8765")])

    def test_token_url_logged_once(self):
        msgs = [m for _, m in self._logs(("::1", 8765, 0, 0), self.TOKEN)]
        self.assertEqual(sum(self.TOKEN in m for m in msgs), 1)
        self.assertIn(f"http://[::1]:8765/?token={self.TOKEN}", msgs[1])

    def test_unspecified_token_url_uses_localhost(self):
        msgs = [m for _, m in self._logs(("0.0.0.0", 8765), self.TOKEN)]
        self.assertTrue(any(f"http://localhost:8765/?token={self.TOKEN}" in m for m in msgs))

    def test_non_loopback_warns(self):
        warnings = [m for lvl, m in self._logs(("192.168.1.20", 8765), self.TOKEN) if lvl == "WARNING"]
        self.assertEqual(len(warnings), 1)
        self.assertIn("192.168.1.20", warnings[0])

    def test_no_auth_off_loopback_warns_louder(self):
        warnings = [m for lvl, m in self._logs(("0.0.0.0", 8765), None) if lvl == "WARNING"]
        self.assertEqual(len(warnings), 2)
        self.assertIn("NO authentication", warnings[1])


_TEMPLATE = (Path(__file__).resolve().parents[3] / "client.html").read_text(encoding="utf-8")
_SHIM_MARK = "window.__CROWD_WEB__="
_HTML = client.webpage.render_client_html(_TEMPLATE)


def _node_eval(src):
    """Run a node script from stdin as UTF-8.

    `node -e` passes the script on the command line, which Windows caps at 32K characters, and
    `text=True` alone decodes the output with the locale code page instead of UTF-8."""
    return subprocess.run(["node", "-"], input=src, capture_output=True, text=True,
                          encoding="utf-8", timeout=30)


class RenderClientHtml(unittest.TestCase):
    def test_placeholders_replaced(self):
        out = client.webpage.render_client_html(_TEMPLATE)
        for ph in ("__LOGO__", "__LOGO_DARK__", "__VERSION__", "__UPDATE_MODE__", "__PACKAGE_STATE__"):
            self.assertNotIn(ph, out)

    def test_matches_previous_gui_output(self):
        want = (_TEMPLATE.replace("__LOGO__", client.logos.LOGO_URI_LIGHT)
                .replace("__LOGO_DARK__", client.logos.LOGO_URI_DARK)
                .replace("__VERSION__", client.CLIENT_VERSION)
                .replace("__UPDATE_MODE__", client.update_policy._update_mode())
                .replace("__PACKAGE_STATE__", client.webpage._package_state_js()))
        self.assertEqual(client.webpage.render_client_html(_TEMPLATE), want)

    def test_no_shim_in_gui_output(self):
        self.assertNotIn(_SHIM_MARK, client.webpage.render_client_html(_TEMPLATE))


@unittest.skipUnless(shutil.which("node"), "node not installed")
class ClientHtmlScriptParses(unittest.TestCase):
    """v4.10 shipped a duplicated, unterminated block: the script failed to parse, so every
    data-i18n label stayed empty and window.handleEvent never existed."""

    def test_inline_scripts_parse(self):
        blocks = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script\b[^>]*>", _TEMPLATE, re.S | re.I)
        self.assertTrue(blocks)
        # One node for all the blocks, with room to start: on a busy Windows runner a cold start
        # has taken more than 30 seconds. vm.Script parses each block as a classic browser script.
        src = ("const vm = require('vm'); const bad = {};"
               "JSON.parse(require('fs').readFileSync(0, 'utf8')).forEach((b, i) => {"
               " try { new vm.Script(b, {filename: `block${i}.js`}); }"
               " catch (e) { bad[i] = String(e.stack).split('\\n').slice(0, 5).join('\\n'); } });"
               "process.stdout.write(JSON.stringify(bad));")
        result = subprocess.run(["node", "-e", src], input=json.dumps(blocks), capture_output=True, text=True,
                                encoding="utf-8", timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        bad = json.loads(result.stdout)
        for index in range(len(blocks)):
            with self.subTest(block=index):
                self.assertNotIn(str(index), bad, bad.get(str(index)))


class ClientHtmlWebIndicators(unittest.TestCase):
    INDICATORS = {"web-conn": "web_retrying", "web-closed": "web_closed", "web-noauth": "web_noauth",
                  "web-http": "web_http"}
    LANGS = ("en", "fr", "es", "de", "tr")

    def test_template_keeps_placeholders(self):
        for ph in ("__LOGO__", "__LOGO_DARK__", "__VERSION__", "__UPDATE_MODE__", "__PACKAGE_STATE__"):
            self.assertIn(ph, _TEMPLATE)

    def test_indicators_hidden_by_default(self):
        for el_id, key in self.INDICATORS.items():
            with self.subTest(el_id=el_id):
                tag = re.search(rf'<[^>]*\bid="{el_id}"[^>]*>', _TEMPLATE)
                self.assertIsNotNone(tag)
                self.assertIn(f'data-i18n="{key}"', tag.group(0))
                self.assertIn(" hidden", tag.group(0))

    def test_indicator_text_in_every_language(self):
        for lang in self.LANGS:
            table = re.search(rf"^{lang}:\{{.*\}},?$", _TEMPLATE, re.M).group(0)
            for key in self.INDICATORS.values():
                with self.subTest(lang=lang, key=key):
                    self.assertIn(f"{key}:", table)

    def test_conn_pill_follows_shim_state(self):
        self.assertIn('[data-web-conn="retrying"] #web-conn', _TEMPLATE)
        self.assertIn('[data-web-conn="closed"] #web-closed', _TEMPLATE)
        self.assertNotIn('[data-web-conn="closed"] #web-conn', _TEMPLATE)

    def test_page_logic_only_in_web_mode(self):
        self.assertIn("if(window.__CROWD_WEB__)", _TEMPLATE)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class ClientHtmlAsyncLabTests(unittest.TestCase):
    def test_async_workload_consent_and_progress(self):
        source = _TEMPLATE[_TEMPLATE.index("function labMode()"):_TEMPLATE.index("$('lab-panel').addEventListener")]
        setup = """
const assert = require('node:assert/strict');
const window = {}, document = {querySelectorAll: () => []}, controls = {};
const $ = id => controls[id] ??= {checked:false, value:'now', selectedOptions:[{text:''}],
    querySelector(){return {}},removeAttribute(k){delete this[k]}};
"""
        script = """
$('lab-async').checked = true;
labOptions();
assert(!$('lab-consent-label').hidden && $('lab-run').disabled);
const terms = $('lab-sharing').textContent + $('lab-data').textContent;
for (const limit of ['Diagnostics stay local', '3 × 40', '14 GiB', '340 MB', '11.3 GB', '12 GiB free system RAM']) assert(terms.includes(limit));
assert.match($('lab-details').textContent,/second GPU/);
assert.match($('lab-startup-note').textContent,/16-microstep/);
$('lab-startup').value='pilot_optimize';
labOptions();
for (const limit of ['32 microsteps', '30 min']) assert($('lab-startup-note').textContent.includes(limit));
$('lab-consent').checked = true;
labOptions();
assert(!$('lab-run').disabled);
for(const [phase,total,label] of [['baseline',32,'Original memory plan'],['candidate',32,'Alternative memory plan'],
                                  ['host_adam',40,'Async (retry with FP32 Adam in system RAM)'],
                                  ['host_saved',40,'Async (saved FP32 Adam in system RAM)'],
                                  ['tuned',40,'Async (tuned)'],['fallback',40,'Async (retry on original plan)']]){
    labEvent({event:'stage', total, busy:true, case:'fla-tuned', phase});
    assert($('lab-stage').textContent.startsWith(label));
}
labEvent({event:'stage', total:40, busy:true, case:'fla-tuned'});
assert.match($('lab-stage').textContent, /Async/);
labEvent({event:'session', busy:true, session:2,steps:1,total:3,eta:240});
assert($('lab-session').textContent.startsWith('Session 2 / Block 2 of 3, ~4 min'));
assert(!$('lab-finish').hidden);
labEvent({event:'progress',steps:32,total:32,speed:7989,busy:true});
labEvent({event:'download',busy:true});
assert($('lab-live').hidden && !$('lab-transfer').hidden);
assert.equal($('lab-bytes').value,undefined);
assert.doesNotMatch($('lab-session').textContent,/min/);
const part={event:'transfer',busy:true,phase:'updates',index:9,count:12,received:1e9,size:1.2e9,bps:0};
labEvent(part);
assert.match($('lab-transfer-name').textContent,/File 9 of 12/);
assert.equal($('lab-remaining').textContent,'Estimating…');
labEvent({...part,bps:2e6});
assert.equal($('lab-percent').textContent,'83%');
assert.equal($('lab-received').textContent,'1.00 / 1.20 GB');
assert.equal($('lab-bandwidth').textContent,'2.00 MB/s');
assert.equal($('lab-remaining').textContent,'1 min 40 s');
labEvent({event:'verification',busy:true,total:1,accepted:1,phase:'A'});
assert(!$('lab-transfer').hidden);
labEvent({...part,index:12,received:part.size,bps:2e6});
assert.match($('lab-transfer-name').textContent,/Verifying/);
labEvent({event:'stage', total:40, busy:true, case:'fla-tuned'});
assert($('lab-transfer').hidden && !$('lab-live').hidden);
assert.equal($('lab-eta').textContent,'—');
labEvent({event:'progress', steps:20, total:40, busy:true});
assert.match($('lab-session').textContent,/3 min/);
labEvent({event:'verification', busy:true, total:3,accepted:1,phase:'ARP'});
assert.equal($('lab-verified').textContent,'1 of 3 verified. 1 passed, 2 mismatched, 3 pending');
labEvent({event:'peer_role',busy:true,phase:'reviewer'});
assert.match($('lab-session').textContent,/Checking a peer block/);
labEvent({event:'verification',busy:true,total:3,accepted:1,matched:1,disputed:1,phase:'AVD'});
assert.equal($('lab-verified').textContent,'1 update applied. 1 passed, 2 peer matched, 3 sent to Lab for review');
assert.equal($('lab-progress').value, 0.5);
labEvent({event:'finishing',busy:true});
assert($('lab-finish').disabled);
labEvent({event:'done', busy:false});
assert($('lab-finish').hidden && !$('lab-repeat').checked);
assert(!$('lab-consent').checked && $('lab-run').disabled);
assert(!$('lab-config').hidden);
labEvent({event:'peer_unavailable',busy:false});
assert.match($('lab-status').textContent,/regular Async/);
labEvent({event:'block_failed',phase:'oom',busy:false});
assert.match($('lab-status').textContent,/ran out of memory/);
labEvent({event:'block_failed',phase:'grad_error',busy:false});
assert.match($('lab-status').textContent,/gradient check/);
labEvent({event:'block_failed',phase:'kernel_fallback',case:'triton_driver',busy:false});
assert.match($('lab-status').textContent,/Triton.*temp folder.*FP32.*No model/);
labEvent({event:'block_failed',phase:'kernel_fallback',busy:false});
assert.match($('lab-status').textContent,/DeltaNet/);
labEvent({event:'block_failed',phase:'retry_memory',busy:false});
assert.match($('lab-status').textContent,/system RAM/);
labEvent({event:'block_failed',phase:'unknown',busy:false});
assert.match($('lab-status').textContent,/run[.]log/);
labEvent({event:'enrollment_limit',phase:'async',busy:false,retryAt:Math.floor(Date.now()/1000)+61});
assert.match($('lab-wait').textContent,/20 sessions.*2 min/);
labEvent({event:'enrollment_limit',phase:'benchmark',busy:false,retryAt:1});
assert.match($('lab-wait').textContent,/try again now/);
labEvent({event:'enrollment_limit',phase:'closed',busy:false});
assert.match($('lab-wait').textContent,/ended/);
assert.doesNotMatch($('lab-wait').textContent,/min/);
"""
        result = _node_eval(setup + source + script)
        self.assertEqual(result.returncode, 0, result.stderr)


class RenderWebHtml(unittest.TestCase):
    def test_placeholders_replaced(self):
        out = web_app.render_web_html(_HTML, {})
        for ph in ("__LOGO__", "__LOGO_DARK__", "__VERSION__", "__UPDATE_MODE__", "__PACKAGE_STATE__"):
            self.assertNotIn(ph, out)

    def test_shim_once_before_first_page_script(self):
        out = web_app.render_web_html(_HTML, {})
        self.assertEqual(out.count(_SHIM_MARK), 1)
        page_script = out.lower().index("<script", out.index(_SHIM_MARK))
        self.assertLess(out.index(_SHIM_MARK), page_script)
        self.assertEqual(out.lower().count("<script"), _TEMPLATE.lower().count("<script") + 1)

    def test_shim_wires_bridge(self):
        out = web_app.render_web_html(_HTML, {})
        for needle in (".methods.forEach", "'/api/'", "response.ok", "EventSource('/events')", "handleEvent", "pywebviewready",
                       'id="btn-stop-after-current"', "'stop_after_current',", "cancel_stop_after_current"):
            self.assertIn(needle, out)
        self.assertGreaterEqual(out.count("stop_after_current:"), 5)   # one entry per locale dict
        self.assertGreaterEqual(out.count("cancel_stop_after_current:"), 5)

    def test_rest_of_page_unchanged(self):
        out = web_app.render_web_html(_HTML, {})
        start = out.index("<script")
        end = out.index("</script>", start) + len("</script>")
        self.assertEqual(out[:start] + out[end:], _HTML)

    def test_shim_tracks_connection_state(self):
        out = web_app.render_web_html(_HTML, {})
        shim = out[out.index(_SHIM_MARK):out.index("</script>", out.index(_SHIM_MARK))]
        for needle in ("dataset.web", "dataset.webConn", "onopen", "onerror", "'open'", "'retrying'",
                       "'closed'", "EventSource.CLOSED"):
            self.assertIn(needle, shim)

    def _run_shim(self, script, boot="A"):
        """Runs the shim's JS in node against a fake browser (EventSource, fetch, location); script drives it
        and checks with assert. `streams` are the EventSource objects, `reloads` counts location.reload()."""
        out = web_app.render_web_html(_HTML, {"boot": boot})
        start = out.index(_SHIM_MARK)
        shim = out[start:out.index("</script>", start)]
        harness = r"""
const assert = require('node:assert/strict');
const streams = [], listeners = {}, health = {answer: null}; let reloads = 0;
class EventSource { constructor(url) { this.url = url; this.readyState = 0; streams.push(this); } }
EventSource.CLOSED = 2;
const documentElement = {dataset: {}};
const document = {documentElement, addEventListener(name, fn) { listeners[name] = fn; }};
const window = {dispatchEvent() {}};
class Event { constructor(name) { this.name = name; } }
const location = {reload() { reloads++; }};
function fetch(url, options) {
    assert.equal(url, '/healthz'); assert.equal(options.cache, 'no-store');
    return health.answer();
}
const answers = body => () => Promise.resolve({json: () => Promise.resolve(body)});
const settle = () => new Promise(resolve => setTimeout(resolve, 20));
"""
        src = harness + shim + "\nlisteners.DOMContentLoaded();\n(async () => {\n" + script + "\n})().catch(e => { console.error(e); process.exitCode = 1; });"
        result = subprocess.run(["node", "-e", src], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_shim_reloads_when_the_stream_returns_to_a_restarted_client(self):
        # after a repair the client restarts: the same address, another process. The page's state (the
        # Repairing overlay, "CrowdGPT is restarting") is the old one's, so the page reloads itself.
        self._run_shim(r"""
    const es = streams[0];
    health.answer = answers({ok: true, status: 'idle', boot: 'B'});
    es.onopen(); await settle();
    assert.equal(reloads, 0);                       // the first connection: nothing was lost
    es.onerror(); assert.equal(documentElement.dataset.webConn, 'retrying');
    await settle(); assert.equal(reloads, 0);        // still down: nothing to ask yet
    es.onopen(); await settle();
    assert.equal(documentElement.dataset.webConn, 'open');
    assert.equal(reloads, 1);
""")

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_shim_keeps_the_page_when_the_same_client_answers_again(self):
        self._run_shim(r"""
    const es = streams[0];
    health.answer = answers({ok: true, status: 'training', boot: 'A'});
    es.onopen(); es.onerror(); es.onopen(); await settle();
    es.onerror(); es.onopen(); await settle();
    assert.equal(reloads, 0);                       // a dropped connection to the same client: the backlog catches up
""")

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_shim_does_not_reload_without_a_boot_or_an_answer(self):
        self._run_shim(r"""
    const es = streams[0];
    health.answer = answers({ok: true, status: 'idle'});   // an older client: no boot id to compare
    es.onopen(); es.onerror(); es.onopen(); await settle();
    health.answer = () => Promise.reject(new Error('down'));
    es.onerror(); es.onopen(); await settle();
    health.answer = answers('not an object');
    es.onerror(); es.onopen(); await settle();
    assert.equal(reloads, 0);
""")

    def test_shim_carries_the_boot_id(self):
        self.assertIn('"boot": "A"', web_app.render_web_html(_HTML, {"boot": "A"}))

    def test_shim_sets_title_from_status(self):
        out = web_app.render_web_html(_HTML, {})
        shim = out[out.index(_SHIM_MARK):out.index("</script>", out.index(_SHIM_MARK))]
        for needle in ("document.title='CrowdGPT'", "p.ev==='status'", r"' \u00b7 CrowdGPT'"):
            self.assertIn(needle, shim)

    def test_opts_cannot_close_script(self):
        out = web_app.render_web_html(_HTML, {"x": "</script><b>"})
        self.assertNotIn("</script><b>", out)
        self.assertIn(_SHIM_MARK, out)


_COLOUR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(")


class ClientHtmlThemeTokens(unittest.TestCase):
    """Every colour comes from a CSS token, so a user theme can restyle the whole page."""

    def _style(self):
        return _TEMPLATE[_TEMPLATE.index("<style>"):_TEMPLATE.index("</style>")]

    def test_colour_literals_only_in_token_definitions(self):
        for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", self._style()):
            for decl in body.split(";"):
                decl = decl.strip()
                if decl.startswith("--"):
                    continue
                with self.subTest(selector=selector.strip(), decl=decl):
                    self.assertIsNone(_COLOUR.search(decl))

    def test_graph_reads_colours_from_tokens(self):
        start = _TEMPLATE.index("function drawGraph(")
        src = _TEMPLATE[start:_TEMPLATE.index("\n", start)]
        self.assertIsNone(_COLOUR.search(src))
        for token in ("--accent", "--grid"):
            self.assertIn(f"'{token}'", src)
        self.assertIn("getComputedStyle", src)


_THEME_FUNCS = ("const THEME_TOKENS=", "function readTokens(", "function sanitizeTheme(",
                "function buildThemePrompt(", "function themePlaceholder(", "function themeApplyMessage(")


def _page_line(prefix):
    start = _TEMPLATE.index(prefix)
    return _TEMPLATE[start:_TEMPLATE.index("\n", start)]


@unittest.skipUnless(shutil.which("node"), "node not installed")
class ClientHtmlLabTests(unittest.TestCase):
    def test_lab_attention_is_observed_and_fallback_is_visible(self):
        source = _TEMPLATE[_TEMPLATE.index("function labKernel("):_TEMPLATE.index("function clearLabReadings(")]
        script = """
const assert = require('node:assert/strict');
assert.equal(labKernel({}), '');
assert.equal(labKernel({attention:'checking'}), 'Checking cuDNN…');
assert.equal(labKernel({attention:'cudnn'}), 'cuDNN');
assert.equal(labKernel({attention:'efficient',attentionFallback:true}), 'Memory-efficient SDPA (cuDNN fallback)');
assert.equal(labKernel({attention:'private'}), '');
assert.equal(labKernel({attention:'constructor'}), '');
"""
        subprocess.run(["node", "-"], input=source+script, text=True, encoding="utf-8", check=True)

    def test_reference_is_optional_and_sharing_consent_never_carries_over(self):
        source = _TEMPLATE[_TEMPLATE.index("function labMode()"):_TEMPLATE.index("for(const answer of ['yes','no'])")]
        setup = """
const assert = require('node:assert/strict');
const window = {}, calls = [], controls = {};
const $ = id => controls[id] ??= {checked:false, value:'now', selectedOptions:[{text:''}],
    querySelector(){return {}}, replaceChildren(){}, addEventListener(name,fn){this[name]=fn}};
function callApi(...args){calls.push(args)}
$('lab-budget').value = '120';
function change(id,checked){
    $(id).checked = checked;
    $('lab-panel').change({target:{id,name:id==='lab-async'?'lab-mode':''}});
}
"""
        script = """
labOptions();
const run = $('lab-run');
run.onclick();
assert.deepEqual(calls.pop(), ['lab_queue','speed','now',120,false,true]);
change('lab-reference', true);
assert(run.disabled && $('lab-refresh').hidden && !$('lab-consent-label').hidden);
assert.match($('lab-sharing').textContent, /170 MB/);
run.onclick();
assert.equal(calls.length, 0);
change('lab-consent', true);
run.onclick();
assert.deepEqual(calls.pop(), ['lab_queue','reference','now',120,false,true]);
change('lab-async', true);
assert(run.disabled && !$('lab-consent').checked && $('lab-reference-label').hidden);
assert.match($('lab-data').textContent, /340 MB/);
assert.doesNotMatch($('lab-sharing').textContent, /170 MB/);
assert.equal($('lab-startup').value,'pilot');
assert(!$('lab-startup-wrap').hidden);
for(const device of ['cpu','mps','fp32']){
    change('lab-consent',true);
    $('lab-device').value=device;
    change('lab-device',false);
    assert(!$('lab-device-row').hidden && !$('lab-consent').checked && run.disabled);
    assert.match($('lab-requirements').textContent,/FP32/);
    if(device!=='fp32')assert.match($('lab-requirements').textContent,/20 GiB/);
    assert.equal($('lab-startup').value,'pilot_direct');
    change('lab-consent',true);
    run.onclick();
    assert.deepEqual(calls.pop(),['lab_queue','pilot_direct_'+device,'now',120,false,true]);
    $('lab-startup').value='pilot_peer';
    change('lab-startup',false);
    assert(run.disabled && !$('lab-consent').checked);
    assert.match($('lab-sharing').textContent,/rounded tok.s and block progress/);
    change('lab-repeat',true);
    change('lab-consent',true);
    run.onclick();
    assert.deepEqual(calls.pop(),['lab_queue','pilot_peer_'+device,'now',120,false,true,true]);
    change('lab-async',false);
    assert($('lab-device-row').hidden && !$('lab-repeat').checked);
    change('lab-async',true);
    assert.equal($('lab-device').value,'bf16');
    assert.equal($('lab-startup').value,'pilot');
}
for(const mode of ['pilot_direct','pilot_optimize','pilot']){
    change('lab-consent',true);
    $('lab-startup').value=mode;
    change('lab-startup',false);
    assert(run.disabled && !$('lab-consent').checked);
    if(mode==='pilot_direct') assert.match($('lab-startup-note').textContent,/Skip all benchmarks/);
    change('lab-consent',true);
    run.onclick();
    assert.deepEqual(calls.pop(),['lab_queue',mode,'now',120,false,true]);
}
change('lab-repeat',true);
assert(run.disabled && !$('lab-consent').checked);
assert.match($('lab-sharing').textContent,/Repeat these uploads/);
assert.match($('lab-data').textContent,/per session/i);
change('lab-consent',true);
run.onclick();
assert.deepEqual(calls.pop(),['lab_queue','pilot','now',120,false,true,true]);
change('lab-consent', true);
change('lab-async', false);
assert($('lab-repeat-label').hidden && !$('lab-repeat').checked);
assert($('lab-startup-wrap').hidden);
assert(!$('lab-reference').checked && !$('lab-consent').checked);
change('lab-reference', true);
assert(run.disabled);
"""
        result = _node_eval(setup + source + script)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class ClientHtmlAuthRequests(unittest.TestCase):
    def test_auth_requests_wait_for_result_and_recover_from_transport_failure(self):
        functions = ("async function invokeApi", "function setPendingAuth", "async function submitAuth")
        src = "\n".join(re.search(rf"^{prefix}\(.*?^}}", _TEMPLATE, re.M | re.S).group()
                        for prefix in functions)
        script = r"""
let pendingAuthRequest = null;
const assert = require('node:assert/strict');
const ids = ['btn-login', 'btn-register', 'btn-anon', 'go-to-login', 'go-to-register'];
const controls = Object.fromEntries(ids.map(id => [id, {
    tagName: id.startsWith('btn-') ? 'BUTTON' : 'A',
    disabled: false,
    setAttribute(_, value) { this.disabled = value === 'true'; },
}]));
const document = {getElementById: id => controls[id]};
const sent = [];
const errors = [];
function showAuthError(key) { errors.push(key); }
function actionErrorKey(error) { return error.status; }
const window = {pywebview: {api: {
    login() { sent.push('login'); },
    register() { sent.push('register'); return {ok: false, status: 503}; },
    login_anon() { sent.push('login_anon'); },
}}};
(async () => {
    await submitAuth('login');
    assert(ids.every(id => controls[id].disabled));
    await submitAuth('register');
    await submitAuth('login_anon');
    assert.deepEqual(sent, ['login']);
    setPendingAuth(null);
    assert(ids.every(id => !controls[id].disabled));
    await submitAuth('register');
    assert.equal(errors.length, 1);
    assert(ids.every(id => !controls[id].disabled));
    await submitAuth('login_anon');
    assert.deepEqual(sent, ['login', 'register', 'login_anon']);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = _node_eval(src + "\n" + script)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class ClientHtmlAuthEvents(unittest.TestCase):
    """The coordinator's answer to a sign-in arrives as an event; both answers must release the form
    that submitAuth locked. 4.10/4.11 kept a login_error handler that never did, so one wrong
    password left Sign in, Create account and Continue anonymously disabled until a restart."""

    def _run(self, script):
        i18n = _TEMPLATE[_TEMPLATE.index("const I18N={"):_TEMPLATE.index("\nlet lang=")]
        parts = [i18n] + [re.search(rf"^{prefix}\(.*?^}}", _TEMPLATE, re.M | re.S).group()
                          for prefix in ("function setPendingAuth", "function actionErrorKey")]
        parts.append(re.search(r"^window\.handleEvent=function\(ev,data\)\{.*?^\};", _TEMPLATE, re.M | re.S).group())
        stubs = r"""
const assert = require('node:assert/strict');
let pendingAuthRequest = null, _trainState = 'idle';
const errors = [];
function element(id) {
    const classes = new Set();
    return {id, tagName: id.startsWith('btn-') ? 'BUTTON' : 'A', disabled: false, textContent: '', style: {},
            classList: {add: c => classes.add(c), remove: c => classes.delete(c), contains: c => classes.has(c)},
            setAttribute(name, value) { if (name === 'aria-disabled') this.disabled = value === 'true'; }};
}
const elements = {};
const document = {getElementById: id => (elements[id] ||= element(id)), body: element('body')};
const window = {};
function showAuthError(key) { errors.push(key); }
const showLoginError = showAuthError, showRegError = showAuthError;
function renderFoot() {}
function drawGraph() {}
function requestAnimationFrame() {}
const controls = ['btn-login', 'btn-register', 'btn-anon', 'go-to-login', 'go-to-register'];
"""
        result = _node_eval(stubs + "\n".join(parts) + "\n" + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_a_rejected_sign_in_releases_the_form(self):
        self._run(r"""
setPendingAuth({});
window.handleEvent('login_error', {code: 'invalid_credentials'});
assert.equal(pendingAuthRequest, null);
assert(controls.every(id => !document.getElementById(id).disabled));
assert.deepEqual(errors, ['err_invalid_credentials']);
""")

    def test_a_successful_sign_in_releases_the_form(self):
        self._run(r"""
setPendingAuth({});
window.handleEvent('login_success', {username: 'u'});
assert.equal(pendingAuthRequest, null);
assert(controls.every(id => !document.getElementById(id).disabled));
""")

    def test_every_action_error_has_english_text(self):
        self._run(r"""
for (const status of [401, 403, 500, 503, 400, undefined]) {
    const key = actionErrorKey({status});
    assert.equal(typeof I18N.en[key], 'string', key);
}
""")


@unittest.skipUnless(shutil.which("node"), "node not installed")
class ClientHtmlLossReset(unittest.TestCase):
    """Stopping or finishing a run clears both live loss datasets so the next run starts blank."""

    def _clear_src(self):
        return re.search(r"^window\.clearLiveLoss=function\(redraw\)\{.*?^\};", _TEMPLATE, re.M | re.S).group()

    def test_clear_live_loss_empties_both_charts(self):
        script = r"""
const assert = require('node:assert/strict');
let lossHistory = [1, 2, 3], rendered = 0, drawn = 0, raf = 0;
const S = {loss: [[1, 1.5]], stats: {loss: 1.5}, status: 'training'};
const elements = {'graph-last': {textContent: '1.5'}, 'stat-loss': {textContent: '1.5'}};
const document = {getElementById: id => elements[id]};
const window = {};
function renderLossChart() { rendered++; }
function drawGraph() { drawn++; }
function requestAnimationFrame(fn) { raf++; fn(); }
"""
        tail = r"""
window.clearLiveLoss(true);
assert.equal(lossHistory.length, 0);
assert.deepEqual(S.loss, []);
assert.equal(S.stats, null);
assert.equal(elements['graph-last'].textContent, '');
assert.equal(elements['stat-loss'].textContent, '\u2014');
assert.equal(rendered, 1);
assert.equal(raf, 1);
assert.equal(drawn, 1);
"""
        result = _node_eval(script + self._clear_src() + tail)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_start_stop_and_idle_clear_the_loss_chart(self):
        self.assertRegex(_TEMPLATE, r"ev==='started'\)\{[^\n]*clearLiveLoss\?\.\(true\)")
        self.assertRegex(_TEMPLATE, r"ev==='stopped'\)\{[^\n]*clearLiveLoss\?\.\(true\)")
        self.assertIn("if(ev==='started'||ev==='stopped'){S.loss=[];S.stats=null;", _TEMPLATE)
        # Idle, and the steps before a new attempt trains, start the chart again.
        self.assertIn("const fresh=data==='idle'||data==='waiting'||data==='downloading'||data==='preparing';"
                      "if(fresh){S.loss=[];S.stats=null}", _TEMPLATE)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class ClientHtmlOverlayStop(unittest.TestCase):
    """The waiting/download overlay covers the dashboard, Stop button included: its own Stop
    button must be enabled exactly while a run is up, so the user can always leave the wait."""

    def test_overlay_stop_enabled_only_while_running(self):
        src = re.search(r"^function overlayShow\(d\) \{.*?^\}", _TEMPLATE, re.M | re.S).group()
        script = r"""
const assert = require('node:assert/strict');
let _trainState = 'running';
function t(k) { return k; }
function placeRoundNote() {}
function element(id) {
    const classes = new Set();
    return {id, disabled: false, textContent: '', style: {},
            classList: {add: c => classes.add(c), remove: c => classes.delete(c),
                        contains: c => classes.has(c), toggle: (c, f) => { f ? classes.add(c) : classes.delete(c); }}};
}
const elements = {};
const document = {getElementById: id => (elements[id] ||= element(id))};
overlayShow({title_key: 'wait_coord', subtitle_key: 'wait_coord_sub', indeterminate: true});
assert(elements['overlay'].classList.contains('show'));
assert.equal(elements['btn-overlay-stop'].disabled, false);   // running: the way out is live
_trainState = 'idle';
overlayShow({title_key: 'dl_weights', indeterminate: false});
assert.equal(elements['btn-overlay-stop'].disabled, true);    // nothing running: no dead button
"""
        result = _node_eval(src + "\n" + script)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class ClientHtmlUserTheme(unittest.TestCase):
    """The pasted theme is reduced to known CSS tokens; the AI prompt describes them."""

    def _js(self, expr):
        src = "\n".join(_page_line(p) for p in _THEME_FUNCS)
        out = _node_eval(f"{src}\nprocess.stdout.write(JSON.stringify({expr}))")
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def _sanitize(self, css):
        return self._js(f"sanitizeTheme({json.dumps(css)})")

    def test_known_tokens_kept_in_both_blocks(self):
        got = self._sanitize(":root{ --bg: #000 ; --accent:hotpink }\nbody.dark{--bg:#111}")
        self.assertEqual(got, {"css": ":root{--bg:#000;--accent:hotpink}\nbody.dark{--bg:#111}", "dropped": 0})

    def test_fonts_with_quotes_allowed(self):
        got = self._sanitize(":root{--sans:'Comic Neue',sans-serif}")
        self.assertEqual(got["css"], ":root{--sans:'Comic Neue',sans-serif}")

    def test_hostile_values_dropped(self):
        for value in ("url(https://x.example/a.png)", "image-set('x.png' 1x)", "expression(alert(1))",
                      "\\75rl(x)", "</style><script>", "javascript:x", "@import 'x'"):
            with self.subTest(value=value):
                got = self._sanitize(":root{--bg:%s}" % value)
                self.assertNotIn("--bg", got["css"])
                self.assertGreaterEqual(got["dropped"], 1)

    def test_unknown_tokens_properties_and_selectors_dropped(self):
        got = self._sanitize(":root{--evil:red;color:red;--bg:#000}\n#btn-stop{display:none}\n"
                             "@import url(x);\nbody{--text:red}")
        self.assertEqual(got["css"], ":root{--bg:#000}")
        self.assertEqual(got["dropped"], 5)

    def test_comments_and_empty_input(self):
        self.assertEqual(self._sanitize("/* mine */ :root{--bg:/* x */#000}")["css"], ":root{--bg:#000}")
        self.assertEqual(self._sanitize(""), {"css": "", "dropped": 0})

    def test_read_tokens_from_page_style(self):
        style = _TEMPLATE[_TEMPLATE.index("<style>") + 7:_TEMPLATE.index("</style>")]
        got = self._js(f"readTokens({json.dumps(style)})")
        self.assertEqual(got["--bg"], ["#fff", "#1a1a1e"])
        self.assertEqual(got["--r"], ["6px", "6px"])
        self.assertEqual(set(got), set(self._js("Object.keys(THEME_TOKENS)")))

    def test_every_page_token_is_themeable(self):
        root = re.search(r":root\{([^}]*)\}", _TEMPLATE).group(1)
        names = {d.split(":")[0].strip() for d in root.split(";") if d.strip()}
        self.assertEqual(names, set(self._js("Object.keys(THEME_TOKENS)")))

    def test_prompt_lists_tokens_rules_and_wish(self):
        prompt = self._js("buildThemePrompt('ocean blues',{'--bg':['#fff','#000'],'--accent':['#0a0','#0f0']})")
        for needle in ("--bg", "#fff", "#000", "--accent", "page background",
                       ":root", "body.dark", "url(", "ocean blues"):
            with self.subTest(needle=needle):
                self.assertIn(needle, prompt)

    def test_prompt_leaves_blank_without_wish(self):
        self.assertIn("___", self._js("buildThemePrompt('',{'--bg':['#fff','#000']})"))

    def _i18n_js(self, expr):
        i18n = _TEMPLATE[_TEMPLATE.index("const I18N={"):_TEMPLATE.index("const THEME_TOKENS=")]
        src = i18n + "\n".join(_page_line(p) for p in _THEME_FUNCS)
        out = _node_eval(f"{src}\nprocess.stdout.write(JSON.stringify({expr}))")
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def _apply_msg(self, css, is_dark, lang="en"):
        return self._i18n_js(
            f"((lang={json.dumps(lang)}),themeApplyMessage(sanitizeTheme({json.dumps(css)}),{json.dumps(is_dark)}))"
        )

    def test_placeholder_matches_active_mode(self):
        for is_dark, prefix in ((False, ":root{"), (True, "body.dark{")):
            with self.subTest(is_dark=is_dark):
                ph = self._js(f"themePlaceholder({json.dumps(is_dark)})")
                self.assertTrue(ph.startswith(prefix))
                self.assertEqual(self._sanitize(ph), {"css": ph, "dropped": 0})

    def test_apply_feedback_for_other_mode_and_matching_mode(self):
        i18n = self._i18n_js("I18N")
        for lang in ("en", "fr", "es", "de", "tr"):
            with self.subTest(lang=lang):
                got = self._i18n_js(
                    f"((lang={json.dumps(lang)}),["
                    "themeApplyMessage(sanitizeTheme(':root{--accent:#ff0000}'),true),"
                    "themeApplyMessage(sanitizeTheme('body.dark{--accent:#ff0000}'),false),"
                    "themeApplyMessage(sanitizeTheme(':root{--accent:#ff0000}'),false),"
                    "themeApplyMessage(sanitizeTheme('body.dark{--accent:#ff0000}'),true)])"
                )
                self.assertEqual(got, [i18n[lang]["look_saved_light"], i18n[lang]["look_saved_dark"], "", ""])
        both = ":root{--accent:#ff0000}\nbody.dark{--accent:#00ff00}"
        self.assertEqual(self._apply_msg(both, False), "")
        self.assertEqual(self._apply_msg(both, True), "")
        drop1 = i18n["en"]["look_dropped"].replace("{n}", "1")
        self.assertEqual(
            self._apply_msg(":root{--accent:#ff0000;color:red}", True),
            f"{i18n['en']['look_saved_light']} {drop1}",
        )
        self.assertEqual(
            self._apply_msg("body.dark{--accent:#ff0000;color:red}", False),
            f"{i18n['en']['look_saved_dark']} {drop1}",
        )
        self.assertEqual(self._apply_msg("", True), "")
        self.assertEqual(self._apply_msg("", False), "")
        self.assertEqual(self._apply_msg("body{color:red}", True), drop1)
        self.assertEqual(self._apply_msg("body{color:red}", False), drop1)


_FAKE_CTX = (
    "function fakeCtx(){const ops=[];let path=[];const c={ops,"
    "beginPath(){path=[]},moveTo(...a){path.push(a)},lineTo(...a){path.push(a)},closePath(){},clearRect(){ops.push({op:'clear'})},"
    "fill(){ops.push({op:'fill',style:c.fillStyle,path})},stroke(){ops.push({op:'stroke',style:c.strokeStyle,path})},"
    "fillText(t){ops.push({op:'text',text:t,style:c.fillStyle})},save(){},restore(){},clip(){ops.push({op:'clip'})},"
    "drawImage(i){ops.push({op:'image',src:i.src})}};return c}"
)
_FAV_COLOURS = "{accent:'A',muted:'M',text:'X'}"


@unittest.skipUnless(shutil.which("node"), "node not installed")
class ClientHtmlFavicon(unittest.TestCase):
    """The tab icon shows training progress as a hexagon drawn from the theme colours."""

    def _js(self, expr):
        src = "\n".join(_page_line(p) for p in ("function faviconState(", "function drawFavicon("))
        out = _node_eval(f"{src}\n{_FAKE_CTX}\nprocess.stdout.write(JSON.stringify({expr}))")
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_state_per_status(self):
        cases = {
            "faviconState('idle',5,10)": {"ring": "none", "frac": 0},
            "faviconState(null,0,0)": {"ring": "none", "frac": 0},
            "faviconState('training',25,100)": {"ring": "accent", "frac": 0.25},
            "faviconState('uploading',50,100)": {"ring": "muted", "frac": 0.5},
            "faviconState('calibrating',1,4)": {"ring": "muted", "frac": 0.25},
            "faviconState('training',5,0)": {"ring": "accent", "frac": 0},
            "faviconState('training',150,100)": {"ring": "accent", "frac": 1},
            "faviconState('training',-3,100)": {"ring": "accent", "frac": 0},
            "faviconState('training',NaN,100)": {"ring": "accent", "frac": 0},
        }
        for expr, want in cases.items():
            with self.subTest(expr=expr):
                self.assertEqual(self._js(expr), want)

    def _draw(self, state, glyph=""):
        return self._js(f"(()=>{{const c=fakeCtx();drawFavicon(c,64,{state},{_FAV_COLOURS},{json.dumps(glyph)});"
                        "return c.ops})()")

    def _progress_path(self, frac):
        ops = self._draw(f"{{ring:'accent',frac:{frac}}}")
        strokes = [o for o in ops if o["op"] == "stroke" and o["style"] == "A"]
        self.assertEqual(len(strokes), 1)
        return strokes[0]["path"]

    def test_progress_runs_clockwise_from_top_centre(self):
        path = self._progress_path(0.25)
        self.assertAlmostEqual(path[0][0], 32)
        self.assertLess(path[0][1], 32)
        # A quarter of the way round a flat-topped hexagon is its right-hand corner.
        self.assertGreater(path[-1][0], 32)
        self.assertAlmostEqual(path[-1][1], 32)

    def test_progress_length_follows_fraction(self):
        def length(path):
            return sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        full = length(self._progress_path(1))
        for frac in (0.05, 0.25, 0.5, 0.7, 0.97):
            with self.subTest(frac=frac):
                self.assertAlmostEqual(length(self._progress_path(frac)) / full, frac)

    def test_outline_is_a_flat_topped_hexagon(self):
        outline = next(o for o in self._draw("{ring:'none',frac:0}") if o["op"] == "stroke")
        corners = outline["path"][1:-1]
        self.assertEqual(len(corners), 6)
        self.assertAlmostEqual(corners[0][1], corners[-1][1])
        self.assertAlmostEqual(corners[1][1], 32)
        self.assertAlmostEqual(corners[4][1], 32)

    def test_busy_ring_uses_muted_colour_over_outline(self):
        styles = [o["style"] for o in self._draw("{ring:'muted',frac:0.5}") if o["op"] == "stroke"]
        self.assertEqual(styles, ["X", "M"])

    def test_idle_default_is_the_bare_logo_outline(self):
        ops = self._draw("{ring:'none',frac:0}")
        self.assertEqual([(o["op"], o.get("style")) for o in ops], [("clear", None), ("stroke", "X")])

    def test_custom_glyph_is_drawn_inside_the_outline(self):
        ops = self._draw("{ring:'none',frac:0}", glyph="🧠")
        self.assertIn({"op": "text", "text": "🧠", "style": "X"}, ops)

    def test_empty_ring_skips_progress(self):
        styles = [o["style"] for o in self._draw("{ring:'accent',frac:0}") if o["op"] == "stroke"]
        self.assertEqual(styles, ["X"])


@unittest.skipUnless(shutil.which("node"), "node not installed")
class ClientHtmlFaviconChoice(unittest.TestCase):
    """The user's tab icon is one emoji, up to two letters, or a small PNG the page drew itself."""

    def _js(self, expr):
        src = "\n".join(_page_line(p) for p in ("function faviconState(", "function drawFavicon(",
                                                 "function sanitizeGlyph(", "function parseFaviconPref("))
        out = _node_eval(f"{src}\n{_FAKE_CTX}\nprocess.stdout.write(JSON.stringify({expr}))")
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_glyph(self):
        cases = {"C": "C", " 🧠 ": "🧠", "AB": "AB", "ABC": "AB", "👍🏽x": "👍🏽", "👨‍👩‍👧": "👨‍👩‍👧",
                 "\u0007A": "A", "": "", "   ": ""}
        for raw, want in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(self._js(f"sanitizeGlyph({json.dumps(raw)})"), want)

    def _pref(self, raw):
        return self._js(f"parseFaviconPref({json.dumps(raw)})")

    def test_valid_prefs(self):
        png = "data:image/png;base64,iVBORw0KGgo="
        self.assertEqual(self._pref('{"type":"emoji","value":"🔥"}'), {"type": "emoji", "value": "🔥"})
        self.assertEqual(self._pref('{"type":"emoji","value":"ABC"}'), {"type": "emoji", "value": "AB"})
        self.assertEqual(self._pref(json.dumps({"type": "image", "value": png})), {"type": "image", "value": png})

    def test_bad_prefs_rejected(self):
        for raw in (None, "", "not json", "[]", '{"type":"emoji","value":""}', '{"type":"other","value":"x"}',
                    '{"type":"image","value":"data:image/svg+xml;base64,PHN2Zz4="}',
                    '{"type":"image","value":"javascript:alert(1)"}',
                    '{"type":"image","value":"data:image/png;base64,<b>"}',
                    json.dumps({"type": "image", "value": "data:image/png;base64," + "A" * 20000})):
            with self.subTest(raw=raw):
                self.assertIsNone(self._pref(raw))

    def test_image_glyph_drawn_clipped_without_text(self):
        ops = self._js("(()=>{const c=fakeCtx();drawFavicon(c,64,{ring:'accent',frac:0.5},"
                       f"{_FAV_COLOURS},{{src:'pic'}});return c.ops}})()")
        kinds = [o["op"] for o in ops]
        self.assertNotIn("text", kinds)
        self.assertIn({"op": "image", "src": "pic"}, ops)
        self.assertLess(kinds.index("clip"), kinds.index("image"))


class ClientHtmlFaviconWiring(unittest.TestCase):
    def test_icon_link_in_head(self):
        head = _TEMPLATE[:_TEMPLATE.index("</head>")]
        self.assertRegex(head, r'<link rel="icon" id="favicon"[^>]*>')

    def test_events_reach_the_icon(self):
        self.assertIn("const _pageHandleEvent=window.handleEvent;", _TEMPLATE)

    def test_choice_controls_in_panel(self):
        panel = _TEMPLATE[_TEMPLATE.index('id="look-overlay"'):_TEMPLATE.index('id="motd-overlay"')]
        for el_id in ("fav-emoji", "fav-file", "fav-clear", "fav-preview"):
            with self.subTest(el_id=el_id):
                self.assertIn(f'id="{el_id}"', panel)
        self.assertRegex(panel, r'id="fav-file"[^>]*accept="image/png,image/jpeg,image/webp"')

    def test_saved_choice_reparsed_on_load(self):
        self.assertIn("parseFaviconPref(localStorage.getItem('crowdgpt-favicon'))", _TEMPLATE)

    def test_strings_in_every_language(self):
        for lang in ("en", "fr", "es", "de", "tr"):
            table = re.search(rf"^{lang}:\{{.*\}},?$", _TEMPLATE, re.M).group(0)
            for key in ("fav_label", "fav_choose", "fav_clear", "fav_bad_file"):
                with self.subTest(lang=lang, key=key):
                    self.assertIn(f"{key}:", table)

    def test_theme_changes_redraw_the_icon(self):
        self.assertIn("new MutationObserver(", _TEMPLATE)
        self.assertIn("getElementById('user-theme'),{childList:true", _TEMPLATE)


class ClientHtmlLookPanel(unittest.TestCase):
    KEYS = ("look_title", "look_sub", "look_apply", "look_reset", "look_copy", "look_copied", "look_dropped",
            "look_saved_light", "look_saved_dark", "look_btn")
    LANGS = ("en", "fr", "es", "de", "tr")

    def test_header_button_next_to_theme_toggle(self):
        header = _TEMPLATE[_TEMPLATE.index("<header"):_TEMPLATE.index("</header>")]
        self.assertLess(header.index('id="btn-look"'), header.index('id="theme-toggle"'))

    def test_panel_markup(self):
        for el_id in ("look-overlay", "look-css", "look-apply", "look-reset", "look-copy", "look-close"):
            with self.subTest(el_id=el_id):
                self.assertIn(f'id="{el_id}"', _TEMPLATE)

    def test_user_theme_style_after_page_style(self):
        self.assertLess(_TEMPLATE.index("</style>"), _TEMPLATE.index('<style id="user-theme">'))

    def test_saved_theme_resanitized_on_load(self):
        self.assertIn("sanitizeTheme(localStorage.getItem('crowdgpt-user-theme')", _TEMPLATE)

    def test_strings_in_every_language(self):
        for lang in self.LANGS:
            table = re.search(rf"^{lang}:\{{.*\}},?$", _TEMPLATE, re.M).group(0)
            for key in self.KEYS:
                with self.subTest(lang=lang, key=key):
                    self.assertIn(f"{key}:", table)

    def test_help_names_both_selectors_in_every_language(self):
        for lang in self.LANGS:
            table = re.search(rf"^{lang}:\{{.*\}},?$", _TEMPLATE, re.M).group(0)
            help_text = re.search(r'look_sub:"([^"]*)"', table)
            with self.subTest(lang=lang):
                self.assertIsNotNone(help_text)
                self.assertIn(":root", help_text.group(1))
                self.assertIn("body.dark", help_text.group(1))

    def test_panel_wires_placeholder_and_live_feedback(self):
        self.assertIn('id="look-msg" aria-live="polite"', _TEMPLATE)
        self.assertIn("ta.placeholder=themePlaceholder(", _TEMPLATE)
        self.assertIn("msg.textContent=themeApplyMessage(", _TEMPLATE)


class ImportWebStack(unittest.TestCase):
    _BLOCKED = ("fastapi", "uvicorn")

    def setUp(self):
        missing = object()
        saved = {name: sys.modules.get(name, missing) for name in self._BLOCKED}
        for name in self._BLOCKED:
            sys.modules[name] = None  # an import of it raises ImportError

        def restore():
            for name, orig in saved.items():
                if orig is missing: sys.modules.pop(name, None)
                else: sys.modules[name] = orig
        self.addCleanup(restore)

    def test_raises_clear_error_without_web_stack(self):
        with self.assertRaisesRegex(RuntimeError, "pip install fastapi uvicorn"):
            web_app._import_web_stack()

    def test_client_imports_without_web_stack(self):
        mod, tmp = _load_client()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.assertTrue(callable(mod.arguments.parse_args))


WEB_MODULE = "crowdgpt.client.app.web"


class ImportCrowdWeb(unittest.TestCase):
    """A broken or missing web UI module must not stop the client from starting."""
    def setUp(self):
        missing = object()
        saved = sys.modules.get(WEB_MODULE, missing)
        sys.modules[WEB_MODULE] = None  # an import of it raises ImportError

        # `from crowdgpt.client.app import web` is satisfied by the attribute on the package once anything imported it.
        package = sys.modules.get(WEB_MODULE.rpartition(".")[0])
        had = getattr(package, "web", missing)
        if had is not missing: del package.web

        def restore():
            if saved is missing: sys.modules.pop(WEB_MODULE, None)
            else: sys.modules[WEB_MODULE] = saved
            if had is not missing: package.web = had
        self.addCleanup(restore)

    def test_client_runs_without_crowd_web(self):
        from unittest import mock
        mod, tmp = _load_client()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        with mock.patch("sys.argv", ["client.py", "--headless"]):
            self.assertTrue(mod.arguments.parse_args().headless)
        self.assertIn("<", mod.webpage.render_client_html("<html>__VERSION__</html>"))
        with self.assertRaisesRegex(RuntimeError, "app/web.py"):
            mod.web_runner._import_crowd_web()

    def test_client_has_no_web_code_left(self):
        for name in ("WebSink", "WebServer", "create_web_app", "render_web_html", "resolve_web_config",
                     "resolve_web_token", "is_loopback", "auth_required", "web_url", "_import_web_stack"):
            self.assertFalse(hasattr(client, name), name)
        # ... nor in any module client.py imports: the web code is only loaded for --web.
        loaded = [m for m in vars(client).values() if getattr(m, "__name__", "").startswith("crowdgpt.client.")]
        self.assertGreater(len(loaded), 100)
        for module in loaded:
            for name in ("WebSink", "WebServer", "create_web_app", "render_web_html", "resolve_web_config",
                         "resolve_web_token", "is_loopback", "auth_required", "web_url", "_import_web_stack"):
                self.assertFalse(hasattr(module, name), f"{module.__name__}.{name}")


_HAVE_WEB = all(importlib.util.find_spec(m) for m in ("fastapi", "httpx", "uvicorn"))


class _FakeApi:
    thread = None


class _Alive:
    def is_alive(self): return True


@unittest.skipUnless(_HAVE_WEB, "needs fastapi, uvicorn and httpx")
class WebApp(unittest.TestCase):
    def _client(self, api=None):
        from fastapi.testclient import TestClient
        app = web_app.create_web_app(api or _FakeApi(), {"html": "<html>page</html>"})
        return TestClient(app)

    def test_root_serves_page(self):
        r = self._client().get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/html", r.headers["content-type"])
        self.assertEqual(r.text, "<html>page</html>")

    def test_healthz_idle(self):
        r = self._client().get("/healthz")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"ok": True, "status": "idle"})

    def test_healthz_running(self):
        api = _FakeApi(); api.thread = _Alive()
        self.assertEqual(self._client(api).get("/healthz").json(), {"ok": True, "status": "running"})

    def test_healthz_names_the_process_when_it_has_a_boot_id(self):
        from fastapi.testclient import TestClient
        app = web_app.create_web_app(_FakeApi(), {"html": "<html>page</html>", "boot": "abc123"})
        self.assertEqual(TestClient(app).get("/healthz").json(), {"ok": True, "status": "idle", "boot": "abc123"})

    def _healthz_after_status(self, api, status):
        from fastapi.testclient import TestClient
        sink = web_sink.WebSink()
        with TestClient(web_app.create_web_app(api, {"html": "<html>page</html>", "sink": sink})) as c:
            sink.send("status", status)
            return c.get("/healthz").json()

    def test_healthz_reports_last_status_event(self):
        api = _FakeApi(); api.thread = _Alive()
        self.assertEqual(self._healthz_after_status(api, "training"), {"ok": True, "status": "training"})

    def test_healthz_idle_when_thread_died_after_status(self):
        self.assertEqual(self._healthz_after_status(_FakeApi(), "training"), {"ok": True, "status": "idle"})

    def test_unknown_and_docs_are_404(self):
        c = self._client()
        for path in ("/nope", "/docs", "/redoc", "/openapi.json"):
            with self.subTest(path=path):
                self.assertEqual(c.get(path).status_code, 404)


class _RecordingApi(_FakeApi):
    """Every page-facing Api method, recording its calls; plus private ones that must stay unreachable."""
    def __init__(self): self.calls = []
    def _rec(self, name, *a): self.calls.append((name, a))
    def get_backends(self): self._rec("get_backends")
    def set_gpu(self, idx): self._rec("set_gpu", idx)
    def set_vram(self, gb): self._rec("set_vram", gb)
    def set_backend(self, backend_name): self._rec("set_backend", backend_name)
    def set_attn(self, mode): self._rec("set_attn", mode)
    def set_r9700_fla(self, enabled): self._rec("set_r9700_fla", enabled)
    def set_async_peer(self, enabled): self._rec("set_async_peer", enabled)
    def set_auto_fla(self, enabled): self._rec("set_auto_fla", enabled)
    def set_cuda_kernels(self, enabled): self._rec("set_cuda_kernels", enabled)
    def login(self, s, u, p, remember=False): self._rec("login", s, u, p, remember)
    def register(self, s, u, email, p, remember=False): self._rec("register", s, u, email, p, remember)
    def login_anon(self): self._rec("login_anon")
    def start(self): self._rec("start")
    def stop(self): self._rec("stop")
    def stop_after_current(self): self._rec("stop_after_current")
    def logout(self): self._rec("logout")
    def emit(self, ev, data): self._rec("emit", ev, data)
    def _rs(self): self._rec("_rs")
    def _do_login(self, *a): self._rec("_do_login", *a)


@unittest.skipUnless(_HAVE_WEB, "needs fastapi, uvicorn and httpx")
class WebApiDispatch(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        self.api = _RecordingApi()
        self.c = TestClient(web_app.create_web_app(self.api, {"html": "x"}))

    def test_allowed_calls_arrive_with_args(self):
        cases = [
            ("get_backends", []), ("set_gpu", [1]), ("set_vram", [6.5]), ("set_backend", ["cpu"]),
            ("set_async_peer", [True]), ("set_auto_fla", [True]), ("set_attn", ["cudnn"]), ("set_r9700_fla", [True]), ("set_cuda_kernels", [True]),
            ("login", ["https://s", "u", "pw", True]), ("register", ["https://s", "u", "e@x", "pw"]),
            ("login_anon", []), ("start", []), ("stop", []), ("stop_after_current", []), ("logout", []),
        ]
        for name, args in cases:
            with self.subTest(name=name):
                self.api.calls.clear()
                r = self.c.post(f"/api/{name}", json=args)
                self.assertEqual(r.status_code, 204)
                self.assertEqual(self.api.calls[0][0], name)
                self.assertEqual(list(self.api.calls[0][1][:len(args)]), args)

    def test_unlisted_names_are_404(self):
        for name in ("_rs", "_do_login", "emit", "nope", "__init__"):
            with self.subTest(name=name):
                self.assertEqual(self.c.post(f"/api/{name}", json=[]).status_code, 404)
        self.assertEqual(self.api.calls, [])

    def test_non_array_body_is_400(self):
        for body in (b'{"a": 1}', b'"x"', b"1", b"not json", b""):
            with self.subTest(body=body):
                r = self.c.post("/api/stop", content=body, headers={"content-type": "application/json"})
                self.assertEqual(r.status_code, 400)
        self.assertEqual(self.api.calls, [])

    def test_wrong_arg_count_is_400(self):
        self.assertEqual(self.c.post("/api/set_gpu", json=[]).status_code, 400)
        self.assertEqual(self.c.post("/api/stop", json=[1]).status_code, 400)
        self.assertEqual(self.api.calls, [])

    def test_get_is_not_allowed(self):
        self.assertEqual(self.c.get("/api/stop").status_code, 405)
        self.assertEqual(self.api.calls, [])


_TOKEN = "t" * 20 + "-good"


@unittest.skipUnless(_HAVE_WEB, "needs fastapi, uvicorn and httpx")
class WebTokenAuth(unittest.TestCase):
    def _client(self, token=_TOKEN):
        from fastapi.testclient import TestClient
        self.api = _RecordingApi()
        opts = {"html": "<html>page</html>", "sink": web_sink.WebSink(), "token": token}
        return TestClient(web_app.create_web_app(self.api, opts))

    def test_no_auth_needed_leaves_routes_open(self):
        c = self._client(token=None)
        self.assertEqual(c.get("/").text, "<html>page</html>")
        self.assertEqual(c.post("/api/stop", json=[]).status_code, 204)

    def test_good_query_token_sets_cookie_and_redirects(self):
        c = self._client()
        r = c.get("/", params={"token": _TOKEN}, follow_redirects=False)
        self.assertEqual(r.status_code, 303)
        self.assertEqual(r.headers["location"], "/")
        cookie = r.headers["set-cookie"]
        self.assertIn(f"crowdgpt_web_token={_TOKEN}", cookie)
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Strict", cookie)
        self.assertIn("Path=/", cookie)
        self.assertEqual(c.get("/").text, "<html>page</html>")  # the cookie now carries the auth

    def test_bad_query_token_gets_token_page_and_no_cookie(self):
        r = self._client().get("/", params={"token": "wrong"}, follow_redirects=False)
        self.assertEqual(r.status_code, 401)
        self.assertNotIn("set-cookie", r.headers)
        self.assertIn('name="token"', r.text)

    def test_good_query_token_redirects_even_with_cookie(self):
        c = self._client()
        c.cookies.set("crowdgpt_web_token", _TOKEN)
        r = c.get("/", params={"token": _TOKEN}, follow_redirects=False)
        self.assertEqual(r.status_code, 303)
        self.assertEqual(r.headers["location"], "/")

    def test_cookie_is_accepted(self):
        c = self._client()
        c.cookies.set("crowdgpt_web_token", _TOKEN)
        self.assertEqual(c.get("/").text, "<html>page</html>")
        self.assertEqual(c.post("/api/stop", json=[]).status_code, 204)

    def test_bad_cookie_is_rejected(self):
        c = self._client()
        c.cookies.set("crowdgpt_web_token", "wrong")
        self.assertEqual(c.post("/api/stop", json=[]).status_code, 401)
        self.assertEqual(self.api.calls, [])

    def test_bearer_is_accepted(self):
        c = self._client()
        r = c.post("/api/stop", json=[], headers={"Authorization": f"Bearer {_TOKEN}"})
        self.assertEqual(r.status_code, 204)
        self.assertEqual(self.api.calls, [("stop", ())])

    def test_bad_or_empty_bearer_is_rejected(self):
        c = self._client()
        for value in ("Bearer wrong", "Bearer ", "Basic " + _TOKEN, _TOKEN):
            with self.subTest(value=value):
                r = c.post("/api/stop", json=[], headers={"Authorization": value})
                self.assertEqual(r.status_code, 401)
        self.assertEqual(self.api.calls, [])

    def test_missing_token_on_each_route(self):
        c = self._client()
        page = c.get("/")
        self.assertEqual(page.status_code, 401)
        self.assertIn("text/html", page.headers["content-type"])
        self.assertIn('name="token"', page.text)
        self.assertNotIn("page</html>", page.text)
        for method, path in (("POST", "/api/stop"), ("GET", "/events"), ("GET", "/nope")):
            with self.subTest(path=path):
                r = c.request(method, path, json=[] if method == "POST" else None)
                self.assertEqual(r.status_code, 401)
                self.assertNotIn('name="token"', r.text)
        self.assertEqual(self.api.calls, [])

    def test_healthz_stays_open_and_minimal(self):
        r = self._client().get("/healthz")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"ok": True, "status": "idle"})


class WebAllowedHosts(unittest.TestCase):
    def _hosts(self, bind, extra=(), route=None):
        from unittest import mock
        infos = [(None, None, None, "", ("192.168.1.20", 0)), (None, None, None, "", ("fe80::1", 0, 0, 0))]
        with mock.patch.object(web_hosts.socket, "gethostname", return_value="Box"), \
                mock.patch.object(web_hosts.socket, "getfqdn", return_value="box.lan"), \
                mock.patch.object(web_hosts.socket, "getaddrinfo", return_value=infos), \
                mock.patch.object(web_hosts, "_route_address", return_value=route):
            return web_hosts.web_allowed_hosts(bind, extra)

    def test_wildcard_bind_adds_default_route_address(self):
        self.assertIn("10.0.0.7", self._hosts("0.0.0.0", route="10.0.0.7"))
        self.assertNotIn("10.0.0.7", self._hosts("127.0.0.1", route="10.0.0.7"))

    def test_loopback_bind(self):
        self.assertEqual(self._hosts("127.0.0.1"), {"localhost", "127.0.0.1", "::1"})

    def test_lan_ip_bind_adds_it(self):
        self.assertEqual(self._hosts("10.0.0.5"), {"localhost", "127.0.0.1", "::1", "10.0.0.5"})

    def test_wildcard_binds_add_hostname_and_interfaces(self):
        for bind in ("0.0.0.0", "::", "[::]"):
            with self.subTest(bind=bind):
                self.assertEqual(self._hosts(bind), {"localhost", "127.0.0.1", "::1", "box", "box.lan",
                                                     "192.168.1.20", "fe80::1"})

    def test_extra_hosts_and_star(self):
        self.assertIn("stats.example.com", self._hosts("127.0.0.1", ("stats.example.com",)))
        self.assertIsNone(self._hosts("127.0.0.1", ("stats.example.com", "*")))

    def test_lookup_failure_keeps_names(self):
        import socket
        from unittest import mock
        with mock.patch.object(web_hosts.socket, "gethostname", return_value="box"), \
                mock.patch.object(web_hosts.socket, "getfqdn", return_value="box"), \
                mock.patch.object(web_hosts.socket, "getaddrinfo", side_effect=socket.gaierror), \
                mock.patch.object(web_hosts, "_route_address", return_value=None):
            self.assertEqual(web_hosts.web_allowed_hosts("0.0.0.0", ()), {"localhost", "127.0.0.1", "::1", "box"})

    def test_route_address_failure_is_none(self):
        import socket
        from unittest import mock
        with mock.patch.object(web_hosts.socket, "socket", side_effect=socket.error):
            self.assertIsNone(web_hosts._route_address())


@unittest.skipUnless(_HAVE_WEB, "needs fastapi, uvicorn and httpx")
class WebHostOriginChecks(unittest.TestCase):
    def _client(self, allowed=frozenset({"localhost", "127.0.0.1", "::1"}), base="http://127.0.0.1:8765", **extra):
        from fastapi.testclient import TestClient
        self.api = _RecordingApi()
        opts = {"html": "x", "allowed_hosts": allowed, **extra}
        return TestClient(web_app.create_web_app(self.api, opts), base_url=base)

    def test_same_origin_post_accepted(self):
        r = self._client().post("/api/stop", json=[], headers={"Origin": "http://127.0.0.1:8765"})
        self.assertEqual(r.status_code, 204)

    def test_post_without_origin_accepted(self):
        self.assertEqual(self._client().post("/api/stop", json=[]).status_code, 204)

    def test_cross_site_post_rejected(self):
        c = self._client()
        for origin in ("http://evil.example", "null", "http://127.0.0.1.evil.example:8765"):
            with self.subTest(origin=origin):
                self.assertEqual(c.post("/api/stop", json=[], headers={"Origin": origin}).status_code, 403)
        self.assertEqual(self.api.calls, [])

    def test_rebinding_host_rejected_on_every_route(self):
        c = self._client(base="http://evil.example:8765")
        for method, path in (("GET", "/"), ("GET", "/healthz"), ("POST", "/api/stop")):
            with self.subTest(path=path):
                self.assertEqual(c.request(method, path, json=[] if method == "POST" else None).status_code, 400)
        self.assertEqual(self.api.calls, [])

    def test_ipv6_host_accepted(self):
        self.assertEqual(self._client(base="http://[::1]:8765").get("/healthz").status_code, 200)

    def test_extra_allowed_host_accepted_behind_rewriting_proxy(self):
        allowed = frozenset({"localhost", "127.0.0.1", "::1", "stats.example.com"})
        c = self._client(allowed=allowed)  # the proxy rewrote Host to 127.0.0.1:8765
        r = c.post("/api/stop", json=[], headers={"Origin": "https://stats.example.com"})
        self.assertEqual(r.status_code, 204)
        self.assertEqual(self._client(allowed=allowed, base="https://stats.example.com").get("/").status_code, 200)

    def test_star_turns_both_checks_off(self):
        c = self._client(allowed=None, base="http://evil.example")
        self.assertEqual(c.get("/").status_code, 200)
        self.assertEqual(c.post("/api/stop", json=[], headers={"Origin": "http://other.example"}).status_code, 204)

    def test_host_check_runs_before_token(self):
        c = self._client(base="http://evil.example", token="t" * 20)
        self.assertEqual(c.get("/").status_code, 400)


@unittest.skipUnless(_HAVE_WEB, "needs fastapi, uvicorn and httpx")
class WebServerThread(unittest.TestCase):
    def test_start_fetch_stop(self):
        import json
        import time
        import urllib.request
        app = web_app.create_web_app(_FakeApi(), {"html": "x"})
        srv = cw.WebServer(app, "127.0.0.1", 0)
        host, port = srv.start(timeout=5)[:2]
        self.addCleanup(srv.stop)
        self.assertEqual(host, "127.0.0.1")
        self.assertGreater(port, 0)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5) as r:
            self.assertEqual(json.loads(r.read()), {"ok": True, "status": "idle"})
        t0 = time.monotonic()
        srv.stop(timeout=5)
        self.assertLess(time.monotonic() - t0, 5)
        self.assertFalse(srv.thread.is_alive())

    def test_stop_closes_open_event_stream(self):
        import time
        import urllib.request
        sink = web_sink.WebSink()
        srv = cw.WebServer(web_app.create_web_app(_FakeApi(), {"html": "x", "sink": sink}), "127.0.0.1", 0)
        port = srv.start(timeout=5)[1]
        self.addCleanup(srv.stop, 1)
        stream = urllib.request.urlopen(f"http://127.0.0.1:{port}/events", timeout=10)
        self.addCleanup(stream.close)
        t0 = time.monotonic()
        with self.assertNoLogs("uvicorn.error", "ERROR"):
            srv.stop(timeout=8)
        self.assertLess(time.monotonic() - t0, 1)
        self.assertFalse(srv.thread.is_alive())
        while stream.read1(4096): pass  # a clean end returns b""; a cut stream raises IncompleteRead
        self.assertEqual(sink.subscriber_count(), 0)

    def test_sink_close_ends_streams(self):
        loop = _LoopThread(); self.addCleanup(loop.close)
        sink = web_sink.WebSink(); sink.bind(loop.loop)
        q = loop.run(_subscribe(sink))
        sink.close()
        self.assertIsNone(loop.run(asyncio.wait_for(q.get(), 1)))


def _frames(raw):
    """(id, payload) per SSE frame string."""
    import json
    out = []
    for frame in raw:
        lines = dict(line.split(": ", 1) for line in frame.strip().split("\n"))
        out.append((int(lines["id"]), json.loads(lines["data"])))
    return out


class WebSinkFanOut(unittest.TestCase):
    def setUp(self):
        self.lt = _LoopThread()
        self.addCleanup(self.lt.close)

    def test_send_before_bind_is_noop(self):
        sink = web_sink.WebSink()
        sink.send("log", "early")  # no loop yet: must not raise
        sink.bind(self.lt.loop)
        q = self.lt.run(_subscribe(sink))
        self.assertEqual(self.lt.run(_drain(q)), [])

    def test_two_subscribers_same_events_in_order(self):
        sink = web_sink.WebSink()
        sink.bind(self.lt.loop)
        a, b = self.lt.run(_subscribe(sink)), self.lt.run(_subscribe(sink))
        for i in range(5): sink.send("log", f"line {i}")  # from this thread, not the loop's
        sink.send("stats", {"loss": 1.5})
        want = [(i + 1, {"ev": "log", "data": f"line {i}"}) for i in range(5)] + [(6, {"ev": "stats", "data": {"loss": 1.5}})]
        self.assertEqual(_frames(self.lt.run(_drain(a))), want)
        self.assertEqual(_frames(self.lt.run(_drain(b))), want)

    def test_stalled_subscriber_drops_oldest_and_blocks_nobody(self):
        import time
        sink = web_sink.WebSink(queue_size=4)
        sink.bind(self.lt.loop)
        stalled, live = self.lt.run(_subscribe(sink)), self.lt.run(_subscribe(sink))
        t0 = time.monotonic()
        for i in range(100): sink.send("log", i)
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual([p["data"] for _, p in _frames(self.lt.run(_drain(live)))], [96, 97, 98, 99])
        for i in range(100, 103): sink.send("log", i)
        self.assertEqual([p["data"] for _, p in _frames(self.lt.run(_drain(live)))], [100, 101, 102])
        self.assertEqual([p["data"] for _, p in _frames(self.lt.run(_drain(stalled)))], [99, 100, 101, 102])

    def test_unsubscribe_stops_delivery(self):
        sink = web_sink.WebSink()
        sink.bind(self.lt.loop)
        q = self.lt.run(_subscribe(sink))
        self.assertEqual(sink.subscriber_count(), 1)
        sink.unsubscribe(q)
        self.assertEqual(sink.subscriber_count(), 0)
        sink.send("log", "x")
        self.assertEqual(self.lt.run(_drain(q)), [])


async def _backlog(sink, last_id): return sink.backlog(last_id)


class WebSinkReplay(unittest.TestCase):
    """Late joiners get the state snapshot and log tail; reconnects get only what they missed."""
    def setUp(self):
        self.lt = _LoopThread()
        self.addCleanup(self.lt.close)

    def _sink(self, **kw):
        sink = web_sink.WebSink(**kw)
        sink.bind(self.lt.loop)
        return sink

    def _replay(self, sink, last_id=None):
        return _frames(self.lt.run(_backlog(sink, last_id)))

    def test_late_join_gets_state_and_log_tail_in_order(self):
        sink = self._sink()
        sink.send("login_success", {"username": "alice"})   # 1
        sink.send("log", "a")                                # 2
        sink.send("status", "training")                      # 3
        sink.send("login_error", {"code": "network"})        # 4: transient, not replayed
        sink.send("stats", {"loss": 2.0})                    # 5
        sink.send("log", "b")                                # 6
        self.assertEqual(self._replay(sink), [
            (1, {"ev": "login_success", "data": {"username": "alice"}}),
            (2, {"ev": "log", "data": "a"}),
            (3, {"ev": "status", "data": "training"}),
            (5, {"ev": "stats", "data": {"loss": 2.0}}),
            (6, {"ev": "log", "data": "b"}),
        ])

    def test_latest_event_per_state_group(self):
        sink = self._sink()
        for ev, data in [("status", "idle"), ("login_success", {"username": "a"}), ("stats", {"loss": 3}),
                         ("overlay_show", {"title": "x"}), ("started", {}), ("status", "training"),
                         ("cal_stats", {"loss": 2}), ("logged_out", {}), ("overlay_hide", {}), ("stopped", {})]:
            sink.send(ev, data)
        self.assertEqual([p["ev"] for _, p in self._replay(sink)],
                         ["status", "cal_stats", "logged_out", "overlay_hide", "stopped"])

    def test_overview_snapshot_replays_until_logged_out(self):
        sink = self._sink()
        sink.send("dash", {"v": 1, "n": 1})
        sink.send("gpu_live", {"temp_c": 60})
        sink.send("dash", {"v": 1, "n": 2})
        self.assertEqual([(p["ev"], p["data"]) for _, p in self._replay(sink)],
                         [("gpu_live", {"temp_c": 60}), ("dash", {"v": 1, "n": 2})])
        sink.send("logged_out", {})
        self.assertEqual([p["ev"] for _, p in self._replay(sink)], ["gpu_live", "logged_out"])

    def test_round_notice_replays_until_cleared_or_logged_out(self):
        sink = self._sink()
        sink.send("round_note", "The coordinator moved on from round 1.")
        self.assertEqual(self._replay(sink)[-1][1]["data"], "The coordinator moved on from round 1.")
        sink.send("round_note", "")
        self.assertEqual(self._replay(sink), [(2, {"ev": "round_note", "data": ""})])
        sink.send("round_note", "Round 2 reached the 3-minute upload cutoff.")
        sink.send("logged_out", {})
        self.assertEqual(self._replay(sink), [(4, {"ev": "logged_out", "data": {}})])

    def test_resume_gets_only_what_was_missed(self):
        sink = self._sink()
        sink.send("status", "training")      # 1
        sink.send("log", "seen")              # 2
        sink.send("stats", {"loss": 3})       # 3: the browser saw up to here
        sink.send("log", "missed")            # 4
        sink.send("stats", {"loss": 2})       # 5
        self.assertEqual(self._replay(sink, 3), [
            (4, {"ev": "log", "data": "missed"}),
            (5, {"ev": "stats", "data": {"loss": 2}}),
        ])
        self.assertEqual(self._replay(sink, 5), [])

    def test_resume_past_ring_buffer_gets_snapshot(self):
        sink = self._sink(log_size=3)
        sink.send("status", "training")                  # 1
        for i in range(6): sink.send("log", i)            # 2..7; 2..4 leave the ring
        snap = [(1, {"ev": "status", "data": "training"})] + [(n, {"ev": "log", "data": n - 2}) for n in (5, 6, 7)]
        self.assertEqual(self._replay(sink, 2), snap)    # 3 and 4 are gone
        self.assertEqual(self._replay(sink, 4), snap[1:])  # nothing after 4 was lost

    def test_unknown_last_id_gets_snapshot(self):
        sink = self._sink()
        sink.send("status", "training")
        sink.send("log", "x")
        snap = self._replay(sink)
        self.assertEqual(self._replay(sink, 99), snap)   # ahead of the sink: a server restart
        self.assertEqual(len(snap), 2)

    def test_log_ring_holds_500_lines(self):
        sink = self._sink()
        for i in range(600): sink.send("log", i)
        tail = self._replay(sink)
        self.assertEqual([p["data"] for _, p in tail], list(range(100, 600)))


@unittest.skipUnless(_HAVE_WEB, "needs fastapi, uvicorn and httpx")
class WebEventsStream(unittest.TestCase):
    def _wait(self, cond, timeout=5):
        import time
        deadline = time.monotonic() + timeout
        while not cond():
            if time.monotonic() > deadline: self.fail("condition not met in time")
            time.sleep(0.02)

    def test_stream_frames_heartbeat_and_disconnect(self):
        import json
        import urllib.request
        sink = web_sink.WebSink()
        app = web_app.create_web_app(_FakeApi(), {"html": "x", "sink": sink, "heartbeat": 0.1})
        srv = cw.WebServer(app, "127.0.0.1", 0)
        port = srv.start(timeout=5)[1]
        self.addCleanup(srv.stop)
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/events", timeout=5)
        self.assertTrue(r.headers["content-type"].startswith("text/event-stream"))
        self._wait(lambda: sink.subscriber_count() == 1)
        self.assertEqual(r.readline(), b": ping\n")  # heartbeat before any event
        self.assertEqual(r.readline(), b"\n")
        sink.send("status", "training")
        lines = []
        while len(lines) < 2:
            line = r.readline().decode()
            if line.startswith(":") or line == "\n": continue
            lines.append(line.rstrip("\n"))
        self.assertEqual(lines[0], "id: 1")
        self.assertEqual(json.loads(lines[1].removeprefix("data: ")), {"ev": "status", "data": "training"})
        r.close()
        self._wait(lambda: sink.subscriber_count() == 0)

    def _read_frames(self, r, n, timeout=5):
        """The next n event frames; heartbeats keep the socket alive, so the deadline is ours."""
        import json
        import time
        deadline = time.monotonic() + timeout
        out, cur = [], {}
        while len(out) < n:
            if time.monotonic() > deadline: self.fail(f"got {out} before the deadline, wanted {n} frames")
            line = r.readline().decode().rstrip("\n")
            if line.startswith(":"): continue
            if line == "":
                if cur: out.append((int(cur["id"]), json.loads(cur["data"]))); cur = {}
                continue
            k, v = line.split(": ", 1); cur[k] = v
        return out

    def test_stream_replays_from_last_event_id(self):
        import urllib.request
        sink = web_sink.WebSink()
        app = web_app.create_web_app(_FakeApi(), {"html": "x", "sink": sink, "heartbeat": 0.1})
        srv = cw.WebServer(app, "127.0.0.1", 0)
        port = srv.start(timeout=5)[1]
        self.addCleanup(srv.stop)
        sink.send("status", "training")   # 1
        sink.send("log", "seen")           # 2
        sink.send("log", "missed")         # 3
        url = f"http://127.0.0.1:{port}/events"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Last-Event-ID": "2"}), timeout=5) as r:
            self.assertEqual(self._read_frames(r, 1), [(3, {"ev": "log", "data": "missed"})])
            sink.send("log", "live")       # 4
            self.assertEqual(self._read_frames(r, 1), [(4, {"ev": "log", "data": "live"})])
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Last-Event-ID": "junk"}), timeout=5) as r:
            self.assertEqual([i for i, _ in self._read_frames(r, 4)], [1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
