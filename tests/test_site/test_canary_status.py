"""Status-page Canary candidate progress widget tests (HTML wiring, cache hashes, i18n, DOM behaviour)."""
import hashlib
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
CSS_PATH = DOCS / "static" / "canary_status.css"
JS_PATH = DOCS / "static" / "canary_status.js"
STATUS_PAGES = [
    DOCS / "status" / "index.html",
    DOCS / "pt" / "status" / "index.html",
    DOCS / "es" / "status" / "index.html",
    DOCS / "fr" / "status" / "index.html",
    DOCS / "de" / "status" / "index.html",
    DOCS / "zh" / "status" / "index.html",
    DOCS / "ja" / "status" / "index.html",
]
NODE = shutil.which("node")


def _lf_sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


class CanaryStatusPageWiringTests(unittest.TestCase):
    def test_all_seven_status_pages_wire_mount_and_matching_asset_hashes(self):
        css_v = _lf_sha12(CSS_PATH)
        js_v = _lf_sha12(JS_PATH)
        for page in STATUS_PAGES:
            with self.subTest(page=page.relative_to(ROOT).as_posix()):
                html = page.read_text(encoding="utf-8")
                self.assertIn('<section class="sec" id="canary" hidden></section>', html)
                self.assertIn(f"static/canary_status.css?v={css_v}", html)
                self.assertIn(f"static/canary_status.js?v={js_v}", html)
                site_js_pos = html.index("static/site.js")
                canary_js_pos = html.index("static/canary_status.js")
                self.assertLess(site_js_pos, canary_js_pos, "canary_status.js must load after site.js")

    def test_no_innerhtml_sinks_in_canary_status_js(self):
        src = JS_PATH.read_text(encoding="utf-8")
        self.assertNotIn("innerHTML", src)
        self.assertNotIn("outerHTML", src)
        self.assertNotIn("insertAdjacentHTML", src)

    def test_promoting_pill_uses_accessible_dark_text_token(self):
        css = CSS_PATH.read_text(encoding="utf-8")
        self.assertIn(".can-pill.promoting,.can-pill.promoted{background:var(--blue);color:var(--dark);", css)


@unittest.skipUnless(NODE, "needs node")
class CanaryStatusRuntimeTests(unittest.TestCase):
    def _run_node(self, script_body: str) -> dict:
        proc = subprocess.run(
            [NODE, "-e", script_body],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"node failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        return json.loads(proc.stdout.strip())

    def test_translations_and_dom_lifecycle_in_headless_vm(self):
        js_path = json.dumps(str(JS_PATH))
        driver = rf"""
const fs = require('fs');
const vm = require('vm');
const src = fs.readFileSync({js_path}, 'utf8');
new vm.Script(src, {{ filename: 'canary_status.js' }});

function makeNode(tag, ns) {{
  const node = {{
    tagName: String(tag).toUpperCase(),
    ns: ns || null,
    attrs: {{}},
    style: {{}},
    children: [],
    listeners: {{}},
    hidden: false,
    className: '',
    focused: false,
    focus() {{ this.focused = true; }},
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }},
    addEventListener(ev, fn) {{ (this.listeners[ev] = this.listeners[ev] || []).push(fn); }},
    removeEventListener(ev, fn) {{
      const list = this.listeners[ev] || [];
      this.listeners[ev] = list.filter(x => x !== fn);
    }},
    dispatch(ev, payload) {{
      const list = (this.listeners[ev] || []).slice();
      for (const fn of list) fn(Object.assign({{ preventDefault() {{}} }}, payload));
    }},
    getBoundingClientRect() {{ return {{ width: 720, height: 270, left: 0, top: 0 }}; }},
    append(...items) {{
      for (const it of items) {{
        if (it == null || it === '') continue;
        if (it && it._isFrag) {{
          this.children.push(...it.children);
        }} else if (typeof it === 'string' || typeof it === 'number') {{
          this.children.push({{ _textNode: true, text: String(it) }});
        }} else {{
          this.children.push(it);
        }}
      }}
    }},
    replaceChildren(...items) {{
      this.children = [];
      this.append(...items);
    }},
  }};
  Object.defineProperty(node, 'textContent', {{
    get() {{
      return this.children.map(c => c._textNode ? c.text : c.textContent).join('');
    }},
    set(v) {{
      this.children = [{{ _textNode: true, text: String(v) }}];
    }},
  }});
  return node;
}}

function walk(node, pred, out = []) {{
  if (!node || node._textNode) return out;
  if (pred(node)) out.push(node);
  for (const c of node.children || []) walk(c, pred, out);
  return out;
}}

async function flush() {{
  for (let i = 0; i < 6; i++) await new Promise(r => setImmediate(r));
}}

async function createHarness(routeHandler, lang = 'en') {{
  const host = makeNode('section');
  host.hidden = true;
  const timers = [];
  const intervalFns = [];
  const tipCalls = [];
  let hideTipCalls = 0;
  let roCreated = 0;
  let roDisconnected = 0;
  const compactCalls = [];
  const doc = {{
    hidden: false,
    documentElement: {{ lang }},
    getElementById(id) {{ return id === 'canary' ? host : null; }},
    createDocumentFragment() {{
      return {{
        _isFrag: true,
        children: [],
        append(...a) {{ for (const it of a) if (it != null) this.children.push(it); }},
      }};
    }},
  }};
  // Faithfully mirror site.js:4 (`Object.assign(document.createElement(tag), props)`)
  // and site.js:17 (`showTip(x, y, head, ...rows)`).
  const kit = {{
    API: 'https://server.crowdgpt.net',
    LANG: lang,
    el(tag, props, ...kids) {{
      const n = Object.assign(makeNode(tag), props || {{}});
      n.append(...kids);
      return n;
    }},
    svg(tag, attrs, text) {{
      const n = makeNode(tag, 'svg');
      for (const [k, v] of Object.entries(attrs || {{}})) n.setAttribute(k, v);
      if (text != null) n.append(String(text));
      return n;
    }},
    num(v) {{ return String(v); }},
    short(v) {{ return String(v); }},
    showTip(x, y, head, ...rows) {{
      tipCalls.push({{
        x, y,
        headType: typeof head,
        head: String(head),
        rowTypes: rows.map(r => typeof r),
        rows: rows.map(r => String(r)),
      }});
    }},
    hideTip() {{ hideTipCalls++; }},
  }};
  const fetchFn = typeof routeHandler === 'function'
    ? routeHandler
    : async path => routeHandler[path] || {{ status: 404, body: {{}} }};
  const ctx = vm.createContext({{
    console,
    document: doc,
    window: {{
      kit,
      CrowdRates: {{
        compactTokens(n, fmt) {{
          compactCalls.push({{ n, hasFmt: typeof fmt === 'function' }});
          return (n / 1e6).toFixed(0) + 'M';
        }},
      }},
    }},
    AbortSignal: {{ timeout: () => ({{}}) }},
    setInterval(fn, ms) {{ timers.push(ms); intervalFns.push(fn); return 1; }},
    ResizeObserver: class {{
      constructor() {{ roCreated++; }}
      observe() {{}}
      disconnect() {{ roDisconnected++; }}
    }},
    fetch: async url => {{
      const path = url.replace('https://server.crowdgpt.net', '');
      const hit = await fetchFn(path);
      if (hit && hit.throwErr) throw new Error('network error');
      if (!hit || hit.status !== 200) return {{ ok: false, status: hit ? hit.status : 404, json: async () => ({{}}) }};
      return {{ ok: true, status: 200, json: async () => hit.body }};
    }},
  }});
  vm.runInContext(src, ctx);
  await flush();
  return {{
    host, timers, intervalFns, tipCalls, compactCalls,
    stats: () => ({{
      hidden: host.hidden,
      text: host.textContent,
      svgs: walk(host, n => n.tagName === 'SVG').length,
      paths: walk(host, n => n.tagName === 'PATH').length,
      links: walk(host, n => n.tagName === 'A').map(a => a.href || a.getAttribute('href')),
      tabs: walk(host, n => n.getAttribute('role') === 'tab').map(b => ({{
        text: b.textContent,
        ariaSelected: b.getAttribute('aria-selected'),
        tabIndex: b.tabIndex,
        ariaControls: b.getAttribute('aria-controls'),
        focused: b.focused,
      }})),
      tablists: walk(host, n => n.getAttribute('role') === 'tablist').map(t => ({{
        ariaLabel: t.getAttribute('aria-label'),
      }})),
      tabpanels: walk(host, n => n.getAttribute('role') === 'tabpanel').map(p => ({{
        id: p.id,
        ariaLabelledby: p.getAttribute('aria-labelledby'),
      }})),
      splitBars: walk(host, n => n.className === 'can-split-bar').length,
      splitSegWidths: walk(host, n => (n.className || '').startsWith('can-split-seg')).map(s => s.style.width),
      refLines: walk(host, n => n.tagName === 'LINE' && (n.attrs.class === 'ref-canon' || n.attrs.class === 'ref-eval')).length,
      timers,
      roCreated,
      roDisconnected,
      hideTipCalls,
      tipCalls: tipCalls.slice(),
      compactHasFmt: compactCalls.every(c => c.hasFmt),
    }}),
  }};
}}

(async () => {{
  const s404 = (await createHarness({{}})).stats();
  const sOff = (await createHarness({{
    '/api/canary/status': {{ status: 200, body: {{ enabled: false, canonical: {{}}, tracks: [], traffic: {{}} }} }},
  }})).stats();
  const sOffRetired = (await createHarness({{
    '/api/canary/status': {{
      status: 200,
      body: {{
        enabled: false,
        canonical: {{ modelVersion: 'v1.7' }},
        tracks: [{{ trackId: 'old', status: 'retired', trafficShare: 0 }}],
        traffic: {{}},
      }},
    }},
  }})).stats();

  // Active multi-track + tooltip + tab switch + refresh failure + 404 cleanup lifecycle
  let pollMode = 'ok';
  const fetchedPaths = [];
  const hActive = await createHarness(async path => {{
    fetchedPaths.push(path);
    if (path === '/api/canary/status') {{
      if (pollMode === '503') return {{ status: 503, body: {{}} }};
      if (pollMode === '404') return {{ status: 404, body: {{}} }};
      return {{
        status: 200,
        body: {{
          enabled: true,
          canonical: {{ modelVersion: 'v1.7', lastLoss: 3.1 }},
          tracks: [
            {{
              trackId: 'v1.8-cand1',
              label: 'Crowd-v1.8 NorMuon <script>alert(1)</script>',
              status: 'active',
              modelVersion: 'v1.8',
              architecture: 'CrowdV18',
              hfRepoId: 'CrowdGPT/Crowd-v1.8-cand1',
              trafficShare: 0.1,
              globalStep: 12,
              totalTokens: 250000000,
              acceptedSubmissions: 24,
              avgLoss: 3.05,
              lastLoss: 3.02,
              lossHistory: [3.4, 3.2, 3.02],
              heldoutEval: {{ loss: 3.01, ciLow: 2.98, ciHigh: 3.04 }},
              activeLeases: 3,
              activeTasks: 2,
            }},
            {{
              trackId: 'v1.8-null-ci',
              label: 'Null CI track',
              status: 'paused',
              modelVersion: 'v1.8',
              hfRepoId: '../settings',
              trafficShare: 0.0,
              globalStep: 3,
              totalTokens: 1000000,
              acceptedSubmissions: 2,
              avgLoss: -1.0,
              lastLoss: 3.85,
              lossHistory: [0, -2, 'NaN', 4.1, 3.85],
              heldoutEval: {{ loss: 3.5, ciLow: null, ciHigh: null }},
            }},
          ],
          traffic: {{ windowSize: 100, shares: {{ canonical: 0.9, 'v1.8-cand1': 0.1 }} }},
          promotionHistory: [{{ trackId: 'v1.8-prev', modelVersion: 'v1.8', totalTokens: 500000000 }}],
        }},
      }};
    }}
    if (path === '/api/canary/tracks/v1.8-cand1/loss_history?rounds=2000&pools=2000') {{
      return {{
        status: 200,
        body: {{
          trackId: 'v1.8-cand1',
          rounds: [],
          pools: [
            {{ ts: 1, step: 1, loss: 3.45, n: 1 }},
            {{ ts: 2, step: 4, loss: 3.21, n: 1 }},
            {{ ts: 3, step: 12, loss: 3.02, n: 1 }},
          ],
        }},
      }};
    }}
    if (path === '/api/canary/tracks/v1.8-null-ci/loss_history?rounds=2000&pools=2000') {{
      return {{
        status: 200,
        body: {{
          trackId: 'v1.8-null-ci',
          rounds: [{{ round: 1, step: 1, loss: 4.1 }}, {{ round: 2, step: 3, loss: 3.85 }}],
          pools: [],
        }},
      }};
    }}
    return {{ status: 404, body: {{}} }};
  }});

  // Hover & keyboard navigate on chart to verify showTip receives plain strings (never HTMLElements).
  const chartDiv = walk(hActive.host, n => n.className === 'can-chart')[0];
  chartDiv.dispatch('pointermove', {{ clientX: 360, clientY: 120 }});
  chartDiv.dispatch('keydown', {{ key: 'ArrowRight' }});
  const sActive = hActive.stats();

  // Switch to second tab via keyboard ArrowRight on active tab button.
  const tabBtns = walk(hActive.host, n => n.getAttribute('role') === 'tab');
  tabBtns[0].dispatch('keydown', {{ key: 'ArrowRight' }});
  await flush();
  const sSwitched = hActive.stats();

  // Transient 503 poll keeps section rendered without tearing down.
  pollMode = '503';
  await hActive.intervalFns[0]();
  await flush();
  const sAfter503 = hActive.stats();

  // Explicit 404 hides section and disconnects ResizeObserver cleanly.
  pollMode = '404';
  await hActive.intervalFns[0]();
  await flush();
  const sAfter404 = hActive.stats();

  // Paused canary with windowSize 0 must NOT render target traffic bar; missing shares.canonical must not become 100%.
  const sPausedNoWin = (await createHarness({{
    '/api/canary/status': {{
      status: 200,
      body: {{
        enabled: false,
        canonical: {{ modelVersion: 'v1.7' }},
        tracks: [{{ trackId: 't1', status: 'active', trafficShare: 0.25 }}],
        traffic: {{ windowSize: 0, shares: {{}} }},
      }},
    }},
  }})).stats();

  const sObservedEdge = (await createHarness({{
    '/api/canary/status': {{
      status: 200,
      body: {{
        enabled: true,
        canonical: {{ modelVersion: 'v1.7' }},
        tracks: [
          {{ trackId: 'constructor', label: 'Proto Key', status: 'paused', trafficShare: 0.0, hfRepoId: 'user/..' }},
          {{ trackId: 'cand-only', label: 'Cand Only', status: 'paused', trafficShare: 0.1, hfRepoId: 'javascript:alert(1)' }},
        ],
        traffic: {{ windowSize: 50, shares: {{ 'cand-only': 1.0 }} }},
      }},
    }},
  }}, 'fr')).stats();

  // Verify all 7 locale blocks define identical keys and identical {{placeholder}} sets.
  const copyBlock = src.match(/const COPY = (\{{[\s\S]*?\n  \}});/)[1];
  const copyObj = vm.runInNewContext('(' + copyBlock + ')');
  const enKeys = Object.keys(copyObj.en).sort();
  const placeholders = s => Array.from(String(s).matchAll(/\{{(\w+)\}}/g)).map(m => m[1]).sort().join(',');
  const missingByLang = {{}};
  const placeholderMismatch = {{}};
  for (const lc of ['en', 'pt', 'es', 'fr', 'de', 'zh', 'ja']) {{
    missingByLang[lc] = enKeys.filter(k => !copyObj[lc] || !String(copyObj[lc][k] || '').trim());
    placeholderMismatch[lc] = enKeys.filter(k =>
      copyObj[lc] && placeholders(copyObj[lc][k]) !== placeholders(copyObj.en[k])
    );
  }}

  console.log(JSON.stringify({{
    s404, sOff, sOffRetired, sActive, sSwitched, sAfter503, sAfter404,
    sPausedNoWin, sObservedEdge, fetchedPaths, missingByLang, placeholderMismatch,
  }}));
}})();
"""
        res = self._run_node(driver)
        self.assertTrue(res["s404"]["hidden"])
        self.assertTrue(res["sOff"]["hidden"])
        self.assertTrue(res["sOffRetired"]["hidden"])

        act = res["sActive"]
        self.assertFalse(act["hidden"])
        self.assertEqual(act["svgs"], 1)
        self.assertEqual(act["paths"], 1)
        self.assertEqual(act["refLines"], 2)
        self.assertEqual(act["links"], ["https://huggingface.co/CrowdGPT/Crowd-v1.8-cand1"])
        self.assertEqual(len(act["tabs"]), 2)
        self.assertEqual(act["tabs"][0]["ariaSelected"], "true")
        self.assertEqual(act["tabs"][0]["tabIndex"], 0)
        self.assertEqual(act["tabs"][1]["ariaSelected"], "false")
        self.assertEqual(act["tabs"][1]["tabIndex"], -1)
        self.assertEqual(act["tablists"][0]["ariaLabel"], "Experimental candidates")
        self.assertEqual(act["tabpanels"][0]["ariaLabelledby"], "can-tab-0")
        self.assertTrue(act["compactHasFmt"])
        self.assertIn("250M", act["text"])
        self.assertIn("3.010", act["text"])
        self.assertIn("CI 2.980–3.040", act["text"])
        self.assertIn("v1.8-prev", act["text"])
        self.assertEqual(act["timers"], [300000])

        # Tooltips must pass plain strings matching site.js showTip(x, y, head, ...rows).
        self.assertEqual(len(act["tipCalls"]), 2)
        for tc in act["tipCalls"]:
            self.assertEqual(tc["headType"], "string")
            self.assertNotIn("[object", tc["head"])
            self.assertTrue(all(t == "string" for t in tc["rowTypes"]))
            self.assertTrue(all("[object" not in r for r in tc["rows"]))

        # Tab switch via ArrowRight updates aria-selected, preserves focus, renders null-CI safely, and blocks ../settings.
        sw = res["sSwitched"]
        self.assertEqual(sw["tabs"][0]["ariaSelected"], "false")
        self.assertEqual(sw["tabs"][1]["ariaSelected"], "true")
        self.assertTrue(sw["tabs"][1]["focused"])
        self.assertEqual(sw["links"], [])
        self.assertIn("3.850", sw["text"])
        self.assertIn("3.500", sw["text"])
        self.assertNotIn("CI 0.000", sw["text"])
        self.assertIn("/api/canary/tracks/v1.8-null-ci/loss_history?rounds=2000&pools=2000", res["fetchedPaths"])

        # Transient 503 preserves snapshot; explicit 404 hides and disconnects every ResizeObserver.
        self.assertFalse(res["sAfter503"]["hidden"])
        self.assertTrue(res["sAfter404"]["hidden"])
        self.assertEqual(res["sAfter404"]["roDisconnected"], res["sAfter404"]["roCreated"])
        self.assertGreater(res["sAfter404"]["roCreated"], 0)

        # Paused with no observed window must not render a live target traffic bar.
        self.assertFalse(res["sPausedNoWin"]["hidden"])
        self.assertEqual(res["sPausedNoWin"]["splitBars"], 0)

        # Observed window missing shares.canonical renders 0% Main (not 100%), blocks unsafe repo paths & prototype keys.
        edge = res["sObservedEdge"]
        self.assertEqual(edge["links"], [])
        self.assertIn("Candidats expérimentaux", edge["text"])
        self.assertEqual(edge["splitSegWidths"][0], "0.00%")
        self.assertEqual(edge["splitSegWidths"][1], "100.00%")
        self.assertNotIn("NaN", edge["text"])

        # All 7 locales have complete non-empty strings and matching {placeholders}.
        for lc, missing in res["missingByLang"].items():
            self.assertEqual(missing, [], f"locale {lc} missing keys: {missing}")
        for lc, bad_ph in res["placeholderMismatch"].items():
            self.assertEqual(bad_ph, [], f"locale {lc} placeholder mismatches: {bad_ph}")


if __name__ == "__main__":
    unittest.main()
