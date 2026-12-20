"""Update-policy display in client.html: launcher-managed, pending choice, and the web bridge.

Runs where CI runs (node, no browser): the page's own update functions, its pywebviewready / DOMContentLoaded
hooks, its choice-click handler and window.handleEvent are cut out of client.html and run in node
against small element stubs, the way test_web_ui.ClientHtmlAuthEvents does. The fake
window.pywebview.api only records calls and returns scripted results.

pywebview injects window.pywebview.api after the document has loaded and then fires
pywebviewready, so the desktop scenarios fire DOMContentLoaded without the api and pywebviewready
with it. The web bridge (crowd_web) has the api from the start and exposes no update method.

    python -m unittest discover -s tests -p test_update_policy_display.py -v
"""

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

from crowdgpt.client.app import web as cw
from crowdgpt.client.app import web_app

_TEMPLATE = (Path(__file__).resolve().parents[3] / "client.html").read_text(encoding="utf-8")


def _line(prefix):
    lines = [l for l in _TEMPLATE.splitlines() if l.startswith(prefix)]
    assert len(lines) == 1, (prefix, len(lines))
    return lines[0]


def _block(prefix, end):
    """From the line starting with `prefix` to the first following line that is exactly `end`."""
    m = re.search(rf"^{re.escape(prefix)}.*?^{re.escape(end)}$", _TEMPLATE, re.MULTILINE | re.DOTALL)
    assert m, prefix
    return m.group()


def _page_code():
    return "\n".join(
        [
            _TEMPLATE[_TEMPLATE.index("const I18N={") : _TEMPLATE.index("\nlet lang=")],
            "let lang='en';",
            _line("function t(k)"),
            _block("function canCall(name)", "}"),
            _block("async function invokeApi(name", "}"),
            _block("function actionErrorKey(error)", "}"),
            _block("function showActionError(name, error)", "}"),
            _block("function callApi(name", "}"),
            _block("window.addEventListener('pywebviewready'", "});"),
            _block("window.handleEvent=function(ev,data){", "};"),
            _line("document.addEventListener('DOMContentLoaded',function(){if(_updMode==='pending'"),
            _line("function _updText()"),
            _line("function updShowPolicy()"),
            _line("function updHidePolicy()"),
            _line("function updShowAvail()"),
            _block("document.querySelectorAll('#upd-choices .upd-opt').forEach(", "}));"),
            _block("function canConfigureUpdates()", "}"),
            _line("function renderFoot()"),
            _line("function escapeHtml(s)"),
        ]
    )


_STUBS = r"""
const assert = require('node:assert/strict');
function element(id, extra) {
    const classes = new Set(), listeners = {};
    return Object.assign({
        id, textContent: '', innerHTML: '', value: '', disabled: false, style: {}, dataset: {}, listeners,
        classList: {add: c => classes.add(c), remove: c => classes.delete(c), contains: c => classes.has(c),
                    toggle: (c, on) => { if (on === undefined ? !classes.has(c) : on) classes.add(c); else classes.delete(c); }},
        addEventListener(ev, fn) { (listeners[ev] ||= []).push(fn); },
        setAttribute() {},
    }, extra || {});
}
const elements = {};
const choices = ['auto', 'ask', 'off'].map(mode => element('choice-' + mode, {dataset: {mode}}));
const docListeners = {}, winListeners = {};
const document = {
    getElementById: id => (elements[id] ||= element(id)),
    querySelectorAll: sel => sel === '#upd-choices .upd-opt' ? choices : [],
    addEventListener(ev, fn) { (docListeners[ev] ||= []).push(fn); },
    body: element('body'),
};
const window = {addEventListener(ev, fn) { (winListeners[ev] ||= []).push(fn); }};
const fire = (listeners, ev) => (listeners[ev] || []).forEach(fn => fn());
const shown = id => document.getElementById(id).classList.contains('show');
const footer = () => document.getElementById('app-foot').innerHTML;
const choice = mode => choices.find(b => b.dataset.mode === mode);
async function click(el) { for (const fn of el.listeners.click || []) await fn(); }
const calls = [], policyQueue = [];
function nativeApi() {
    return {
        get_backends() { calls.push(['get_backends']); return Promise.resolve(null); },
        set_update_policy(mode) {
            calls.push(['set_update_policy', mode]);
            const next = policyQueue.shift();
            return next && next.reject ? Promise.reject(new Error(next.reject)) : Promise.resolve({ok: true, mode});
        },
        update_now() { calls.push(['update_now']); return Promise.resolve({ok: true}); },
        open_github(url) { calls.push(['open_github', url]); },
    };
}
function roundNote() {}
let _trainState = 'idle', _updAvail = null;
"""

_UPDATE_AVAILABLE = (
    "window.handleEvent('update_available', {version: '9.9.9', current: 'v0.0.0-test', "
    "url: 'https://example.invalid/release'});"
)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class UpdatePolicyDisplay(unittest.TestCase):
    def _run(self, mode, scenario):
        src = (
            _STUBS
            + f"var _updMode = {json.dumps(mode)};\n"
            + _page_code()
            + "\n(async () => {\n"
            + scenario
            + "\n})().catch(error => { console.error(error); process.exitCode = 1; });\n"
        )
        # stdin, not `node -e`: Windows caps a command line at 32K characters and src exceeds it.
        result = subprocess.run(["node", "-"], input=src, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_managed_desktop_hides_every_update_control(self):
        self._run(
            "managed",
            r"""
fire(docListeners, 'DOMContentLoaded');
window.pywebview = {api: nativeApi()};
fire(winListeners, 'pywebviewready');
window._user = 'tester'; renderFoot();
assert(!shown('upd-overlay'), 'policy modal shown in managed mode');
assert(footer().includes('Updates managed by the launcher'), footer());
assert(!footer().includes('btn-upd') && !footer().includes('Update settings'), footer());
"""
            + _UPDATE_AVAILABLE
            + r"""
assert(!shown('upd-avail'), 'update notice shown in managed mode');
assert.deepEqual(calls, [['get_backends']]);
""",
        )

    def test_pending_desktop_choice_survives_a_rejection_then_settles(self):
        self._run(
            "pending",
            r"""
fire(docListeners, 'DOMContentLoaded');           // the api is not there yet
assert(!shown('upd-overlay'));
window.pywebview = {api: nativeApi()};
fire(winListeners, 'pywebviewready');
assert(shown('upd-overlay'), 'pending policy modal not shown once the api is ready');
assert.equal(document.getElementById('upd-close').style.display, 'none');
window._user = 'tester'; renderFoot();
assert(footer().includes('id="btn-upd"'), footer());

policyQueue.push({reject: 'ordinary rejection'});
await click(choice('ask'));
assert(shown('upd-error'), 'rejection not reported');
assert.equal(document.getElementById('upd-error').textContent, 'The action failed. Try again.');
assert(shown('upd-overlay'), 'the modal closed although the choice was rejected');
assert.equal(_updMode, 'pending');
assert.deepEqual(calls, [['get_backends'], ['set_update_policy', 'ask']]);

policyQueue.push({});
await click(choice('ask'));
assert(!shown('upd-overlay') && !shown('upd-error'));
assert.equal(_updMode, 'ask');
assert(footer().includes('Update settings'), footer());
assert.deepEqual(calls, [['get_backends'], ['set_update_policy', 'ask'], ['set_update_policy', 'ask']]);
""",
        )

    def test_web_bridge_never_opens_a_dead_policy_modal(self):
        methods = json.dumps(sorted(web_app.WEB_API_METHODS))
        self._run(
            "pending",
            r"""
const methods = """
            + methods
            + r""";
window.__CROWD_WEB__ = {auth: 'none', loopback: true, methods};
window.pywebview = {api: Object.fromEntries(methods.map(n => [n, (...a) => { calls.push([n, ...a]); return Promise.resolve(); }]))};
assert.equal(typeof window.pywebview.api.set_update_policy, 'undefined');
fire(docListeners, 'DOMContentLoaded');
fire(winListeners, 'pywebviewready');
window._user = 'tester'; renderFoot();
assert(!shown('upd-overlay'), 'pending modal opened over the web bridge');
assert(!footer().includes('btn-upd') && !footer().includes('Updates managed by the launcher'), footer());
"""
            + _UPDATE_AVAILABLE
            + r"""
assert(!shown('upd-avail'));
assert(!calls.some(c => ['set_update_policy', 'update_now', 'get_update_policy'].includes(c[0])), JSON.stringify(calls));
""",
        )


if __name__ == "__main__":
    unittest.main()
