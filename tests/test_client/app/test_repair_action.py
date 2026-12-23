"""The dashboard's Repair: the dev-mode notice of client.html, and the Api call behind its button.

In dev mode (files that differ from the signed release) the page shows a discreet notice with the
count, the list on demand, and a Repair button. The button replaces files and restarts the client,
so it asks for confirmation first, and the client refuses it over work in progress. Checked here:

  - the page (its own JavaScript, cut out of client.html and run in node against element stubs, as
    test_update_policy_display does): the notice appears only in "dev" state; nothing is called
    before the confirmation; one confirmed click is one call; the refusals and the result are shown;
    a launcher-managed install and a bridge without the method get no button; every new text exists
    in the five languages;
  - `Api.repair`: refused while a round is training, while an upload is in flight and when a
    launcher manages the files; otherwise it runs client.py's `_repair` once, reports, and restarts
    with `_restart_self`; a failure restarts nothing; training cannot start during a repair;
  - the web UI: `repair` is on the allow-list, and without the access token it is refused like
    every other state-changing call.

    python -m unittest discover -s tests -p test_repair_action.py -v
"""

import importlib.util
import json
import re
import shutil
import subprocess
import threading
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import _Events, _real_sleep, client

from crowdgpt.client.app import web_app, web_sink

_TEMPLATE = (Path(__file__).resolve().parents[3] / "client.html").read_text(encoding="utf-8")
LANGS = ("en", "fr", "es", "de", "tr")
FILES = ["client.html", "crowdgpt/client/core/config.py", "crowdgpt/client/training/trainstep.py"]


def _line(prefix):
    lines = [l for l in _TEMPLATE.splitlines() if l.startswith(prefix)]
    assert len(lines) == 1, (prefix, len(lines))
    return lines[0]


def _block(prefix, end):
    """From the line starting with `prefix` to the first following line that is exactly `end`."""
    m = re.search(rf"^{re.escape(prefix)}.*?^{re.escape(end)}$", _TEMPLATE, re.MULTILINE | re.DOTALL)
    assert m, prefix
    return m.group()


def _page_code(state_js):
    notice = _block("var _pkg=(function(){", "renderDevNotice();")
    assert notice.count("'__PACKAGE_STATE__'") == 1
    return "\n".join(
        [
            _TEMPLATE[_TEMPLATE.index("const I18N={") : _TEMPLATE.index("\nlet lang=")],
            "let lang='en';",
            _line("function t(k)"),
            _block("function canCall(name)", "}"),
            _block("async function invokeApi(name", "}"),
            _block("function actionErrorKey(error)", "}"),
            _block("window.handleEvent=function(ev,data){", "};"),
            notice.replace("__PACKAGE_STATE__", state_js),
        ]
    )


_STUBS = r"""
const assert = require('node:assert/strict');
function element(id) {
    const classes = new Set(), listeners = {};
    return {id, textContent: '', innerHTML: '', hidden: ['dev-notice', 'dev-msg', 'dev-list'].includes(id), disabled: false,
            style: {}, dataset: {}, listeners,
            classList: {add: c => classes.add(c), remove: c => classes.delete(c), contains: c => classes.has(c)},
            addEventListener(ev, fn) { (listeners[ev] ||= []).push(fn); }, setAttribute() {}};
}
const elements = {};
const winListeners = {};
const document = {getElementById: id => (elements[id] ||= element(id)), body: element('body')};
function requestAnimationFrame() {} function drawGraph() {} function renderFoot() {} function setPendingAuth() {}
const window = {addEventListener(ev, fn) { (winListeners[ev] ||= []).push(fn); }};
const el = id => document.getElementById(id);
const ready = () => (winListeners.pywebviewready || []).forEach(fn => fn());
async function click(id) { for (const fn of el(id).listeners.click || []) await fn(); }
const confirmShown = () => el('repair-confirm').classList.contains('show');
const calls = [];
let repairAnswer = () => Promise.resolve(null);
function desktopApi() { return {repair() { calls.push('repair'); return repairAnswer(); }, set_update_policy() {}}; }
function roundNote() {}
function overlayShow() {} function overlayHide() {}
let _trainState = 'idle', _updAvail = null;
"""


def _state_js(state, differs=()):
    with (
        mock.patch.object(client.package_state, "STATE", state),
        mock.patch.object(client.package_state, "DIFFERS", tuple(differs)),
    ):
        return client.webpage._package_state_js()


@unittest.skipUnless(shutil.which("node"), "node not installed")
class DevNoticeDisplay(unittest.TestCase):
    def _run(self, scenario, state="dev", differs=FILES, mode="ask", state_js=None):
        src = (
            _STUBS
            + f"var _updMode = {json.dumps(mode)};\n"
            + _page_code(_state_js(state, differs) if state_js is None else state_js)
            + "\n(async () => {\n"
            + scenario
            + "\n})().catch(error => { console.error(error); process.exitCode = 1; });\n"
        )
        # The script goes through stdin: a command line is capped at 32K characters on Windows.
        result = subprocess.run(
            ["node", "-"], input=src, capture_output=True, text=True, encoding="utf-8", timeout=30, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_release_and_unknown_show_nothing(self):
        nothing = r"""
window.pywebview = {api: desktopApi()}; ready();
assert.equal(_pkg, null);
assert(el('dev-notice').hidden, 'notice shown although the files are not in dev state');
window.handleEvent('repair_result', {ok: false, code: 'failed'});       // a stray event opens nothing either
assert(el('dev-notice').hidden);
await click('dev-repair'); await click('repair-yes');
assert.deepEqual(calls, []);
"""
        for state, differs in (("release", ()), ("unknown", ()), ("release", FILES), ("something else", FILES)):
            with self.subTest(state=state):
                self._run(nothing, state=state, differs=differs)
        for raw in ("__PACKAGE_STATE__", "", "null", "[]", '{"state":"dev"}', '{"state":"dev","differs":"all"}'):
            with self.subTest(placeholder=raw):  # a page rendered by something else: no notice, no error
                self._run(nothing, state_js=raw)

    def test_dev_shows_the_count_and_the_list_on_demand(self):
        self._run(r"""
assert(!el('dev-notice').hidden, 'no notice in dev state');
assert.equal(el('dev-text').textContent, 'Dev mode: 3 file(s) differ from the signed release. Updates are offered, not installed automatically.');
assert(el('dev-repair').hidden, 'a Repair button before the client can be called');
window.pywebview = {api: desktopApi()}; ready();
assert(!el('dev-repair').hidden && !el('dev-repair').disabled);
assert(el('dev-list').hidden, 'the list is on demand');
await click('dev-show');
assert(!el('dev-list').hidden);
assert.equal(el('dev-list').textContent, 'client.html\ncrowdgpt/client/core/config.py\ncrowdgpt/client/training/trainstep.py');
await click('dev-show');
assert(el('dev-list').hidden);
assert(el('dev-msg').hidden);
await click('dev-close');                                       // dismissible
assert(el('dev-notice').hidden);
assert.deepEqual(calls, []);
""")

    def test_the_button_asks_before_anything_is_called(self):
        self._run(r"""
window.pywebview = {api: desktopApi()}; ready();
await click('dev-repair');
assert(confirmShown(), 'no confirmation');
assert.deepEqual(calls, [], 'the repair was called before the confirmation');
assert(el('repair-body').textContent.includes('3 file(s)'), el('repair-body').textContent);
assert(el('repair-body').textContent.includes('.bak'), 'the confirmation does not say that copies are kept');
assert(el('repair-body').textContent.includes('restarts'), el('repair-body').textContent);
await click('repair-no');
assert(!confirmShown());
assert.deepEqual(calls, [], 'Cancel called the repair');

await click('dev-repair'); await click('repair-yes');
assert(!confirmShown());
assert.deepEqual(calls, ['repair']);
assert(el('dev-repair').disabled, 'the button stays usable while the repair runs');
assert.equal(el('dev-msg').textContent, 'Repair started…');
await click('dev-repair');                                      // a second click while it runs
assert(!confirmShown());
await click('repair-yes');
assert.deepEqual(calls, ['repair'], 'a repair was asked for twice');
""")

    def test_refusals_and_the_result_are_shown(self):
        self._run(r"""
window.pywebview = {api: desktopApi()}; ready();
const outcomes = {training: 'Stop training first: a repair is not done during a round.',
                  uploading: 'An upload is still in progress. Try again when it has finished.',
                  managed: 'Not available here: the launcher manages this install.',
                  failed: 'The repair could not be completed. Nothing unverified was written; see the log and try again.',
                  'a code of a later client': 'The repair could not be completed. Nothing unverified was written; see the log and try again.'};
for (const [code, text] of Object.entries(outcomes)) {
    await click('dev-repair'); await click('repair-yes');
    await click('dev-close');
    window.handleEvent('repair_result', {ok: false, code});
    assert(!el('dev-notice').hidden, 'a refusal on a dismissed notice is not seen');
    assert.equal(el('dev-msg').textContent, text);
    assert(!el('dev-msg').hidden && !el('dev-repair').disabled && !el('dev-repair').hidden, 'no way to try again after: ' + code);
}
assert.equal(calls.length, Object.keys(outcomes).length);
await click('dev-repair'); await click('repair-yes');
window.handleEvent('repair_result', {ok: true, restored: 3, version: '4.23'});
assert.equal(el('dev-msg').textContent, 'Repaired. CrowdGPT is restarting.');
assert(el('dev-repair').hidden, 'Repair offered again while the client restarts');
""")

    def test_the_button_is_off_while_the_page_shows_training(self):
        self._run(r"""
window.pywebview = {api: desktopApi()}; ready();
assert(!el('dev-repair').disabled && el('dev-msg').hidden);
window.handleEvent('started', {});                              // Start was pressed
assert(el('dev-repair').disabled, 'Repair offered while training starts');
assert.equal(el('dev-msg').textContent, 'Stop training first: a repair is not done during a round.');
assert(!el('dev-msg').hidden && !el('dev-repair').hidden);
window.handleEvent('status', 'training');
assert.equal(_trainState, 'running');
await click('dev-repair');
assert(!confirmShown(), 'the confirmation opened during training');
el('repair-confirm').classList.add('show');                     // a dialog left open from before the round
await click('repair-yes');
assert.deepEqual(calls, [], 'the repair was called during training');
window.handleEvent('stopped', {});                              // Stop pressed: the round is still ending
assert(el('dev-repair').disabled, 'Repair offered while the round is still ending');
window.handleEvent('status', 'waiting');
assert(el('dev-repair').disabled);
window.handleEvent('status', 'idle');                           // the client says it is idle again
assert(!el('dev-repair').disabled, 'Repair still off although training has stopped');
assert(el('dev-msg').hidden && el('dev-msg').textContent === '');
await click('dev-repair'); await click('repair-yes');
assert.deepEqual(calls, ['repair']);
""")

    def test_a_refusal_for_training_clears_when_training_stops(self):
        self._run(r"""
window.pywebview = {api: desktopApi()}; ready();
await click('dev-repair'); await click('repair-yes');
window.handleEvent('started', {}); window.handleEvent('status', 'training');   // e.g. started from another browser
window.handleEvent('repair_result', {ok: false, code: 'training'});
assert.equal(el('dev-msg').textContent, 'Stop training first: a repair is not done during a round.');
assert(el('dev-repair').disabled);
window.handleEvent('status', 'idle');
assert(el('dev-msg').hidden && !el('dev-repair').disabled);
window.handleEvent('repair_result', {ok: false, code: 'failed'});               // other outcomes stay until the next try
window.handleEvent('status', 'idle');
assert(!el('dev-msg').hidden);
""")

    def test_a_call_that_fails_is_reported_and_can_be_tried_again(self):
        self._run(r"""
window.pywebview = {api: desktopApi()}; ready();
repairAnswer = () => Promise.reject(Object.assign(new Error('HTTP 401'), {status: 401}));
await click('dev-repair'); await click('repair-yes');
assert.equal(el('dev-msg').textContent, 'Dashboard access expired. Reopen using your web access token.');
assert(!el('dev-repair').disabled);
repairAnswer = () => Promise.reject(new Error('bridge gone'));
await click('dev-repair'); await click('repair-yes');
assert.equal(el('dev-msg').textContent, 'The action failed. Try again.');
assert.deepEqual(calls, ['repair', 'repair']);
""")

    def test_no_button_when_a_launcher_manages_the_files_or_the_client_has_no_repair(self):
        self._run(
            r"""
window.pywebview = {api: desktopApi()}; ready();
assert(!el('dev-notice').hidden, 'the notice itself is information: it stays');
assert(el('dev-repair').hidden, 'Repair offered on a launcher-managed install');
await click('dev-repair'); await click('repair-yes');
assert(!confirmShown());
assert.deepEqual(calls, []);
""",
            mode="managed",
        )
        self._run(r"""
window.pywebview = {api: {get_backends() {}}}; ready();       // an older client behind a newer page
assert(!el('dev-notice').hidden && el('dev-repair').hidden);
await click('dev-repair'); await click('repair-yes');
assert(!confirmShown());
""")

    def test_the_web_bridge_offers_repair_only_through_its_allow_list(self):
        scenario = r"""
window.__CROWD_WEB__ = {auth: 'token', loopback: true, methods};
window.pywebview = {api: Object.fromEntries(['repair', 'start', 'set_update_policy'].map(n => [n, () => { calls.push(n); return Promise.resolve(); }]))};
ready();
assert.equal(!el('dev-repair').hidden, expected, 'Repair button in the web UI');
await click('dev-repair');
assert.equal(confirmShown(), expected);
await click('repair-yes');
assert.deepEqual(calls, expected ? ['repair'] : []);
"""
        listed = sorted(web_app.WEB_API_METHODS)
        self.assertIn("repair", listed)
        self._run(f"const methods = {json.dumps(listed)}, expected = true;" + scenario)
        self._run(f"const methods = {json.dumps([m for m in listed if m != 'repair'])}, expected = false;" + scenario)

    def test_the_state_cannot_break_out_of_the_page(self):
        hostile = [
            "a'b.py",
            'c"d.py',
            "e\\f.py",
            "</script><script>calls.push('injected')</script>",
            "line\nbreak.py",
            "é.py",
        ]
        raw = _state_js("dev", hostile)
        self.assertNotIn("<", raw)
        self.assertNotIn("\n", raw)
        self.assertNotRegex(raw, r"(?<!\\)(?:\\\\)*'")  # no quote that is not escaped
        self._run(
            f"assert.deepEqual(_pkg, {json.dumps({'state': 'dev', 'differs': hostile})});\n"
            "assert.deepEqual(calls, []);\n"
            f"assert.equal(el('dev-list').textContent, {json.dumps(chr(10).join(hostile))});",
            state_js=raw,
        )

    def test_every_new_text_exists_in_the_five_languages(self):
        keys = re.findall(r"\b((?:dev|repair)_[a-z_]+):\"", _line("en:{"))
        self.assertEqual(len(keys), 14, keys)
        asked = (
            set(re.findall(r"t\('((?:dev|repair)_[a-z_]+)'\)", _TEMPLATE))
            | set(re.findall(r"'(repair_[a-z_]+)'", _TEMPLATE))
            | set(re.findall(r'data-i18n="((?:dev|repair)_[a-z_]+)"', _TEMPLATE))
        )
        api = (Path(__file__).resolve().parents[3] / "crowdgpt/client/app/api_updates.py").read_text(encoding="utf-8")
        asked |= set(re.findall(r'_key": "(repair_[a-z_]+)"', api))  # the titles of the overlay the client opens
        self.assertEqual(
            asked - {"repair_result"}, set(keys)
        )  # the event aside: every text is asked for, none is missing
        for lang in LANGS:
            table = _line(lang + ":{")
            for key in keys:
                with self.subTest(lang=lang, key=key):
                    self.assertEqual(len(re.findall(rf"\b{key}:\"[^\"]+\"", table)), 1)
            for key in ("dev_notice", "repair_body"):  # the count is filled in
                self.assertIn("{n}", re.search(rf"\b{key}:\"([^\"]+)\"", table).group(1))
            self.assertIn(".bak", re.search(r"\brepair_body:\"([^\"]+)\"", table).group(1))

    def test_the_page_stays_self_contained(self):
        before = (
            "https://fonts.googleapis.com/css2",
            "https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/docs/motd.txt",
            "https://github.com/Vxtzq/CrowdGPT/commits/release",
            "https://server.crowdgpt.net",
            "https://cdn.jsdelivr.net/npm/country-flag-emoji-polyfill",
        )
        urls = set(re.findall(r"https?://[^\s\"'<>)]+", _TEMPLATE))
        self.assertEqual(
            {u for u in urls if not u.startswith(before)}, set()
        )  # the repair brought no address of its own


class _Thread:
    def __init__(self, alive):
        self._alive = alive

    def is_alive(self):
        return self._alive


class ApiRepair(unittest.TestCase):
    """`Api.repair`, with client.py's `_repair` and `_restart_self` replaced by recorders."""

    def setUp(self):
        self.api = client.jsapi.Api.__new__(client.jsapi.Api)  # skip __init__: no backend probing, no files
        self.events = _Events()
        self.api.emit = self.events
        self.api.thread = None
        self.api.stop_event = threading.Event()
        self.order = []
        self.result = (["client.html", "crowdgpt/client/core/config.py"], None)

        def repair(say=None):
            self.order.append("repair")
            if say:
                say("Reading the signed release.")
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

        for target, attr, new in (
            (client, "_repair", mock.Mock(side_effect=repair)),
            (client, "_restart_self", mock.Mock(side_effect=lambda **kw: self.order.append("restart"))),
            (client.upload, "_upload_active", lambda: False),
            (client.update_policy, "REPAIR_UPLOAD_WAIT", 0),
            (client.api_updates.time, "sleep", lambda s: _real_sleep(0.001)),
        ):  # `time` is one module for all threads: still yield
            p = mock.patch.object(target, attr, new)
            p.start()
            self.addCleanup(p.stop)

    def repair(self):
        self.api.repair()
        for thread in threading.enumerate():
            if thread.name == "repair":
                thread.join(10)
        self.assertFalse(client.update_policy._REPAIR_RUNNING.locked())
        return [data for ev, data in self.events.items if ev == "repair_result"]

    def test_a_repair_runs_once_then_restarts(self):
        self.assertEqual(self.repair(), [{"ok": True, "restored": 2, "version": client.CLIENT_VERSION}])
        self.assertEqual(self.order, ["repair", "restart"])
        client._restart_self.assert_called_once_with(resume_training=False)
        self.assertIn(
            (
                "overlay_show",
                {"title_key": "repair_running", "subtitle_key": "repair_running_sub", "indeterminate": True},
            ),
            self.events.items,
        )
        self.assertIn(
            "Repair: Reading the signed release.", self.events.logs()
        )  # the lines of the repair reach the log
        self.assertTrue(any("2 file(s) restored" in line for line in self.events.logs()))

    def test_a_newer_release_is_reported_as_such(self):
        self.result = (["client.py", "client.html"], "999.0")
        self.assertEqual(self.repair(), [{"ok": True, "restored": 2, "version": "999.0"}])
        self.assertTrue(any("version 999.0 installed" in line for line in self.events.logs()))
        self.assertEqual(self.order, ["repair", "restart"])

    def test_refused_while_a_round_is_training(self):
        self.api.thread = _Thread(alive=True)
        self.assertEqual(self.repair(), [{"ok": False, "code": "training"}])
        self.assertEqual(self.order, [])
        self.assertTrue(any("Repair refused while training" in line for line in self.events.logs()))
        self.api.thread = _Thread(alive=False)  # the round is over
        self.assertEqual(self.repair()[-1]["ok"], True)

    def test_refused_while_an_upload_is_in_flight(self):
        with mock.patch.object(client.upload, "_upload_active", lambda: True):
            self.assertEqual(self.repair(), [{"ok": False, "code": "uploading"}])
        self.assertEqual(self.order, [])
        self.assertNotIn("overlay_show", self.events.names())

    def test_an_upload_that_ends_in_time_is_waited_for(self):
        polls = []

        def active():
            polls.append(1)
            return len(polls) <= 3

        with (
            mock.patch.object(client.upload, "_upload_active", active),
            mock.patch.object(client.update_policy, "REPAIR_UPLOAD_WAIT", 600),
        ):
            self.assertEqual(self.repair()[-1]["ok"], True)
        self.assertEqual(self.order, ["repair", "restart"])
        self.assertEqual(self.events.logs().count("Repair: waiting for the upload in flight to finish."), 1)

    def test_training_that_started_during_the_wait_is_not_restarted_over(self):
        polls = []

        def active():
            polls.append(1)
            if len(polls) == 2:
                self.api.thread = _Thread(alive=True)
            return len(polls) < 3

        with (
            mock.patch.object(client.upload, "_upload_active", active),
            mock.patch.object(client.update_policy, "REPAIR_UPLOAD_WAIT", 600),
        ):
            self.assertEqual(self.repair(), [{"ok": False, "code": "training"}])
        self.assertEqual(self.order, [])

    def test_refused_when_a_launcher_manages_the_files(self):
        self.api.no_update = True
        self.assertEqual(self.repair(), [{"ok": False, "code": "managed"}])
        self.assertEqual(self.order, [])

    def test_a_failure_is_reported_and_nothing_restarts(self):
        self.result = RuntimeError(
            "the signed release could not be read (no network, or it is not published yet); nothing was changed"
        )
        self.assertEqual(self.repair(), [{"ok": False, "code": "failed"}])
        self.assertEqual(self.order, ["repair"])
        self.assertEqual(self.events.names()[-3:], ["overlay_hide", "repair_result", "log"])
        self.assertIn("The repair was not done: the signed release could not be read", self.events.logs()[-1])
        self.assertEqual(self.repair()[-1], {"ok": False, "code": "failed"})  # and it can be asked again

    def test_one_repair_at_a_time_and_no_training_during_it(self):
        gate, entered = threading.Event(), threading.Event()

        def slow(say=None):
            self.order.append("repair")
            entered.set()
            gate.wait(10)
            return [], None

        with mock.patch.object(client, "_repair", slow):
            self.api.repair()
            self.assertTrue(entered.wait(10))
            self.api.repair()  # a second click, or a second browser
            self.api.start()
            self.assertEqual(self.events.names().count("start_refused"), 1)
            self.assertIsNone(self.api.thread, "training started while the files were being replaced")
            gate.set()
            for thread in threading.enumerate():
                if thread.name == "repair":
                    thread.join(10)
        self.assertEqual(self.order, ["repair", "restart"])

    def test_nothing_repairs_without_the_call(self):
        # The page state, the policy and the between-rounds check never lead to a repair.
        self.api.no_update = False
        with (
            mock.patch.object(client.package_state, "STATE", "dev"),
            mock.patch.object(client.package_state, "DIFFERS", ("client.html",)),
            mock.patch.object(client, "_fetch_remote_version", return_value=(None, None, None)),
            mock.patch.object(client.update_policy.device_state, "_GUI_MODE", False),
        ):
            client.webpage._package_state_js()
            self.api.get_update_policy()
            self.api._check_updates_between_rounds()
        client._repair.assert_not_called()


_HAVE_WEB = all(importlib.util.find_spec(m) for m in ("fastapi", "httpx", "uvicorn"))
_TOKEN = "t" * 20 + "-good"


class _WebApi:
    thread = None

    def __init__(self):
        self.calls = []

    def repair(self):
        self.calls.append("repair")

    def stop(self):
        self.calls.append("stop")

    def _repair(self):
        self.calls.append("_repair")


@unittest.skipUnless(_HAVE_WEB, "needs fastapi, uvicorn and httpx")
class WebRepair(unittest.TestCase):
    def _client(self, token=_TOKEN):
        from fastapi.testclient import TestClient

        self.api = _WebApi()
        return TestClient(
            web_app.create_web_app(self.api, {"html": "<html>page</html>", "sink": web_sink.WebSink(), "token": token})
        )

    def test_repair_is_on_the_allow_list_and_takes_no_argument(self):
        self.assertIn("repair", web_app.WEB_API_METHODS)
        c = self._client(token=None)
        self.assertEqual(c.post("/api/repair", json=[]).status_code, 204)
        self.assertEqual(self.api.calls, ["repair"])
        self.assertEqual(c.post("/api/repair", json=["now"]).status_code, 400)
        self.assertEqual(c.post("/api/_repair", json=[]).status_code, 404)  # nothing private next to it
        self.assertEqual(c.get("/api/repair").status_code, 405)
        self.assertEqual(self.api.calls, ["repair"])

    def test_without_the_access_token_repair_is_refused_like_stop(self):
        c = self._client()
        for name in ("repair", "stop"):
            self.assertEqual(c.post(f"/api/{name}", json=[]).status_code, 401, name)
        self.assertEqual(c.post("/api/repair", json=[], headers={"Authorization": "Bearer wrong"}).status_code, 401)
        c.cookies.set("crowdgpt_web_token", "wrong")
        self.assertEqual(c.post("/api/repair", json=[]).status_code, 401)
        self.assertEqual(self.api.calls, [])

    def test_with_the_access_token_repair_is_called(self):
        c = self._client()
        self.assertEqual(c.post("/api/repair", json=[], headers={"Authorization": f"Bearer {_TOKEN}"}).status_code, 204)
        c.cookies.set("crowdgpt_web_token", _TOKEN)
        self.assertEqual(c.post("/api/repair", json=[]).status_code, 204)
        self.assertEqual(self.api.calls, ["repair", "repair"])

    def test_the_page_served_to_browsers_carries_the_state(self):
        with (
            mock.patch.object(client.package_state, "STATE", "dev"),
            mock.patch.object(client.package_state, "DIFFERS", ("client.html",)),
        ):
            page = client.webpage.render_client_html(_TEMPLATE)
        self.assertNotIn("__PACKAGE_STATE__", page)
        self.assertIn("""JSON.parse('{"state": "dev", "differs": ["client.html"]}')""", page)


if __name__ == "__main__":
    unittest.main()
