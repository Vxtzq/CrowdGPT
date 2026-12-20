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
    m = re.search(rf"^{re.escape(prefix)}.*?^{re.escape(end)}$", _TEMPLATE, re.M | re.S)
    assert m, prefix
    return m.group()


def _page_code():
    return "\n".join([
        _TEMPLATE[_TEMPLATE.index("const I18N={"):_TEMPLATE.index("\nlet lang=")],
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
        _line("function updSetStatus(key,vals)"),
        _line("function updSetBusy(on)"),
        _line("function updResultStatus(r)"),
        _line("document.getElementById('upd-check').addEventListener"),
        _line("document.getElementById('upd-install').addEventListener"),
        _block("document.querySelectorAll('#upd-choices .upd-opt').forEach(", "}));"),
        _block("function canConfigureUpdates()", "}"),
        _line("function renderFoot()"),
        _line("function escapeHtml(s)"),
    ])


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
const checkQueue = [], installQueue = [];
function nativeApi() {
    return {
        get_backends() { calls.push(['get_backends']); return Promise.resolve(null); },
        set_update_policy(mode) {
            calls.push(['set_update_policy', mode]);
            const next = policyQueue.shift();
            return next && next.reject ? Promise.reject(new Error(next.reject)) : Promise.resolve({ok: true, mode});
        },
        update_now() { calls.push(['update_now']); return Promise.resolve({ok: true}); },
        check_update_now() {
            calls.push(['check_update_now']);
            const next = checkQueue.shift();
            return next && next.reject ? Promise.reject(new Error(next.reject)) : Promise.resolve(next || {status:'up_to_date', current:'4.37'});
        },
        install_update_now() {
            calls.push(['install_update_now']);
            const next = installQueue.shift();
            return next && next.reject ? Promise.reject(new Error(next.reject)) : Promise.resolve(next || {status:'up_to_date', current:'4.37'});
        },
        open_github(url) { calls.push(['open_github', url]); },
    };
}
function roundNote() {}
let _trainState = 'idle', _updAvail = null;
"""

_UPDATE_AVAILABLE = ("window.handleEvent('update_available', {version: '9.9.9', current: 'v0.0.0-test', "
                     "url: 'https://example.invalid/release'});")


@unittest.skipUnless(shutil.which("node"), "node not installed")
class UpdatePolicyDisplay(unittest.TestCase):
    def _run(self, mode, scenario):
        src = _STUBS + f"var _updMode = {json.dumps(mode)};\n" + _page_code() + "\n(async () => {\n" \
            + scenario + "\n})().catch(error => { console.error(error); process.exitCode = 1; });\n"
        # stdin, not `node -e`: Windows caps a command line at 32K characters and src exceeds it.
        result = subprocess.run(["node", "-"], input=src, capture_output=True, text=True,
                                encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_managed_desktop_hides_every_update_control(self):
        self._run("managed", r"""
fire(docListeners, 'DOMContentLoaded');
window.pywebview = {api: nativeApi()};
fire(winListeners, 'pywebviewready');
window._user = 'tester'; renderFoot();
assert(!shown('upd-overlay'), 'policy modal shown in managed mode');
assert(footer().includes('Updates managed by the launcher'), footer());
assert(!footer().includes('btn-upd') && !footer().includes('Update settings'), footer());
""" + _UPDATE_AVAILABLE + r"""
assert(!shown('upd-avail'), 'update notice shown in managed mode');
assert.deepEqual(calls, [['get_backends']]);
""")

    def test_pending_desktop_choice_survives_a_rejection_then_settles(self):
        self._run("pending", r"""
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
""")

    def test_web_bridge_never_opens_a_dead_policy_modal(self):
        methods = json.dumps(sorted(web_app.WEB_API_METHODS))
        self._run("pending", r"""
const methods = """ + methods + r""";
window.__CROWD_WEB__ = {auth: 'none', loopback: true, methods};
window.pywebview = {api: Object.fromEntries(methods.map(n => [n, (...a) => { calls.push([n, ...a]); return Promise.resolve(); }]))};
assert.equal(typeof window.pywebview.api.set_update_policy, 'undefined');
fire(docListeners, 'DOMContentLoaded');
fire(winListeners, 'pywebviewready');
window._user = 'tester'; renderFoot();
assert(!shown('upd-overlay'), 'pending modal opened over the web bridge');
assert(!footer().includes('btn-upd') && !footer().includes('Updates managed by the launcher'), footer());
""" + _UPDATE_AVAILABLE + r"""
assert(!shown('upd-avail'));
assert(!calls.some(c => ['set_update_policy', 'update_now', 'get_update_policy'].includes(c[0])), JSON.stringify(calls));
""")

    def test_check_button_reports_all_results(self):
        self._run("auto", r"""
fire(docListeners, 'DOMContentLoaded');
window.pywebview = {api: nativeApi()};
fire(winListeners, 'pywebviewready');
const status = () => document.getElementById('upd-status').textContent;
const btn = document.getElementById('upd-check');

checkQueue.push({status: 'available', current: '4.37', version: '9.9'});
await click(btn);
assert.equal(status(), 'Version 9.9 is available.');
assert.equal(btn.disabled, false, 'check button not re-enabled');

checkQueue.push({status: 'up_to_date', current: '4.37'});
await click(btn);
assert.equal(status(), 'You are up to date (v4.37).');
assert.equal(btn.disabled, false, 'check button not re-enabled');

checkQueue.push({status: 'error', kind: 'refused', reason: 'manifest signature did not verify'});
await click(btn);
assert.equal(status(), 'Update refused: manifest signature did not verify');
assert.equal(btn.disabled, false, 'check button not re-enabled');

checkQueue.push({status: 'error', kind: 'network', reason: 'offline'});
await click(btn);
assert.equal(status(), 'Update check failed: offline');
assert.equal(btn.disabled, false, 'check button not re-enabled');

assert.equal(calls.filter(c => c[0] === 'check_update_now').length, 4);
""")

    def test_install_button_reports_all_results(self):
        self._run("auto", r"""
fire(docListeners, 'DOMContentLoaded');
window.pywebview = {api: nativeApi()};
fire(winListeners, 'pywebviewready');
const status = () => document.getElementById('upd-status').textContent;
const btn = document.getElementById('upd-install');

installQueue.push({status: 'installing', version: '9.9'});
await click(btn);
assert.equal(status(), 'Update 9.9 installed. Restarting...');
assert.equal(btn.disabled, false, 'install button not re-enabled');

installQueue.push({status: 'deferred', version: '9.9'});
await click(btn);
assert.equal(status(), 'Update 9.9 will install when the current round finishes.');
assert.equal(btn.disabled, false, 'install button not re-enabled');

installQueue.push({status: 'up_to_date', current: '4.37'});
await click(btn);
assert.equal(status(), 'You are up to date (v4.37).');
assert.equal(btn.disabled, false, 'install button not re-enabled');

installQueue.push({status: 'error', kind: 'refused', reason: 'client.py does not match the hash in the signed manifest'});
await click(btn);
assert.equal(status(), 'Update refused: client.py does not match the hash in the signed manifest');
assert.equal(btn.disabled, false, 'install button not re-enabled');

assert.equal(calls.filter(c => c[0] === 'install_update_now').length, 4);
""")

    def test_manual_buttons_work_when_policy_is_off_or_pending(self):
        scenario = r"""
fire(docListeners, 'DOMContentLoaded');
window.pywebview = {api: nativeApi()};
fire(winListeners, 'pywebviewready');
const status = () => document.getElementById('upd-status').textContent;

checkQueue.push({status: 'available', current: '4.37', version: '9.9'});
await click(document.getElementById('upd-check'));
assert.equal(status(), 'Version 9.9 is available.');
assert.equal(document.getElementById('upd-check').disabled, false);

installQueue.push({status: 'installing', version: '9.9'});
await click(document.getElementById('upd-install'));
assert.equal(status(), 'Update 9.9 installed. Restarting...');
assert.equal(document.getElementById('upd-install').disabled, false);

installQueue.push({status: 'deferred', version: '9.9'});
await click(document.getElementById('upd-install'));
assert.equal(status(), 'Update 9.9 will install when the current round finishes.');

assert.equal(calls.filter(c => c[0] === 'check_update_now').length, 1);
assert.equal(calls.filter(c => c[0] === 'install_update_now').length, 2);
"""
        for mode in ("off", "pending"):
            with self.subTest(mode):
                self._run(mode, scenario)

    def test_update_button_translations_in_every_language(self):
        keys = ("upd_check", "upd_install", "upd_checking", "upd_installing", "upd_up_to_date",
                "upd_update_available", "upd_update_installing", "upd_update_deferred",
                "upd_refused", "upd_check_failed")
        expected = {
            "en": {
                "upd_check": "Check for updates",
                "upd_install": "Install update",
                "upd_checking": "Checking for updates...",
                "upd_installing": "Installing update...",
                "upd_up_to_date": "You are up to date (v{v}).",
                "upd_update_available": "Version {v} is available.",
                "upd_update_installing": "Update {v} installed. Restarting...",
                "upd_update_deferred": "Update {v} will install when the current round finishes.",
                "upd_refused": "Update refused: {r}",
                "upd_check_failed": "Update check failed: {r}",
            },
            "fr": {
                "upd_check": "Rechercher des mises à jour",
                "upd_install": "Installer la mise à jour",
                "upd_checking": "Recherche de mises à jour...",
                "upd_installing": "Installation de la mise à jour...",
                "upd_up_to_date": "Vous êtes à jour (v{v}).",
                "upd_update_available": "La version {v} est disponible.",
                "upd_update_installing": "Mise à jour {v} installée. Redémarrage...",
                "upd_update_deferred": "La mise à jour {v} s'installera à la fin de la manche en cours.",
                "upd_refused": "Mise à jour refusée : {r}",
                "upd_check_failed": "Échec de la recherche de mise à jour : {r}",
            },
            "es": {
                "upd_check": "Buscar actualizaciones",
                "upd_install": "Instalar actualización",
                "upd_checking": "Buscando actualizaciones...",
                "upd_installing": "Instalando actualización...",
                "upd_up_to_date": "Estás al día (v{v}).",
                "upd_update_available": "La versión {v} está disponible.",
                "upd_update_installing": "Actualización {v} instalada. Reiniciando...",
                "upd_update_deferred": "La actualización {v} se instalará al terminar la ronda actual.",
                "upd_refused": "Actualización rechazada: {r}",
                "upd_check_failed": "Fallo al buscar actualización: {r}",
            },
            "de": {
                "upd_check": "Nach Updates suchen",
                "upd_install": "Update installieren",
                "upd_checking": "Suche nach Updates...",
                "upd_installing": "Update wird installiert...",
                "upd_up_to_date": "Du bist auf dem neuesten Stand (v{v}).",
                "upd_update_available": "Version {v} ist verfügbar.",
                "upd_update_installing": "Update {v} installiert. Neustart...",
                "upd_update_deferred": "Update {v} wird nach der aktuellen Runde installiert.",
                "upd_refused": "Update abgelehnt: {r}",
                "upd_check_failed": "Update-Suche fehlgeschlagen: {r}",
            },
            "tr": {
                "upd_check": "Güncellemeleri kontrol et",
                "upd_install": "Güncellemeyi yükle",
                "upd_checking": "Güncellemeler kontrol ediliyor...",
                "upd_installing": "Güncelleme yükleniyor...",
                "upd_up_to_date": "Güncelsiniz (v{v}).",
                "upd_update_available": "{v} sürümü mevcut.",
                "upd_update_installing": "{v} güncellemesi yüklendi. Yeniden başlatılıyor...",
                "upd_update_deferred": "{v} güncellemesi mevcut tur bitince yüklenecek.",
                "upd_refused": "Güncelleme reddedildi: {r}",
                "upd_check_failed": "Güncelleme kontrolü başarısız: {r}",
            },
        }
        for lang in ("en", "fr", "es", "de", "tr"):
            lines = [l for l in _TEMPLATE.splitlines() if l.startswith(lang + ":{")]
            self.assertEqual(len(lines), 1, lang)
            for key in keys:
                m = re.search(rf'{key}:"([^"]+)"', lines[0])
                self.assertIsNotNone(m, f"{lang}: missing {key}")
                self.assertTrue(m.group(1).strip(), f"{lang}: empty {key}")
                self.assertEqual(m.group(1), expected[lang][key], f"{lang}: wrong {key}")


if __name__ == "__main__":
    unittest.main()
