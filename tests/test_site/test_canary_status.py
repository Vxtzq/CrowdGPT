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
    _text: '',
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    getAttribute(k) {{ return this.attrs[k]; }},
    addEventListener(ev, fn) {{ (this.listeners[ev] = this.listeners[ev] || []).push(fn); }},
    removeEventListener(ev, fn) {{
      const list = this.listeners[ev] || [];
      this.listeners[ev] = list.filter(x => x !== fn);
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

async function runScenario(routes, lang = 'en') {{
  const host = makeNode('section');
  host.hidden = true;
  const timers = [];
  const doc = {{
    hidden: false,
    documentElement: {{ lang }},
    getElementById(id) {{ return id === 'canary' ? host : null; }},
    createDocumentFragment() {{ return {{ _isFrag: true, children: [], append(...a) {{ makeNode.prototype; for (const it of a) if (it != null) this.children.push(it); }} }}; }},
  }};
  const kit = {{
    API: 'https://server.crowdgpt.net',
    LANG: lang,
    el(tag, attrs, ...kids) {{
      const n = makeNode(tag);
      for (const [k, v] of Object.entries(attrs || {{}})) {{
        if (k === 'className') n.className = v;
        else if (k === 'onclick') n.onclick = v;
        else n.setAttribute(k, v);
      }}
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
    showTip() {{}},
    hideTip() {{}},
  }};
  const ctx = vm.createContext({{
    console,
    document: doc,
    window: {{ kit, CrowdRates: {{ compactTokens: n => (n / 1e6).toFixed(0) + 'M' }} }},
    AbortSignal: {{ timeout: () => ({{}}) }},
    setInterval(fn, ms) {{ timers.push(ms); return 1; }},
    ResizeObserver: class {{ observe() {{}} disconnect() {{}} }},
    fetch: async url => {{
      const path = url.replace('https://server.crowdgpt.net', '');
      const hit = routes[path];
      if (!hit || hit.status !== 200) return {{ ok: false, status: hit ? hit.status : 404, json: async () => ({{}}) }};
      return {{ ok: true, status: 200, json: async () => hit.body }};
    }},
  }});
  vm.runInContext(src, ctx);
  await new Promise(r => setImmediate(r));
  await new Promise(r => setImmediate(r));
  return {{
    hidden: host.hidden,
    text: host.textContent,
    svgs: walk(host, n => n.tagName === 'SVG').length,
    paths: walk(host, n => n.tagName === 'PATH').length,
    links: walk(host, n => n.tagName === 'A').map(a => a.attrs.href),
    tabs: walk(host, n => n.attrs.role === 'tab').map(b => b.textContent),
    refLines: walk(host, n => n.tagName === 'LINE' && (n.attrs.class === 'ref-canon' || n.attrs.class === 'ref-eval')).length,
    timers,
  }};
}}

(async () => {{
  const s404 = await runScenario({{}});
  const sOff = await runScenario({{ '/api/canary/status': {{ status: 200, body: {{ enabled: false, canonical: {{}}, tracks: [], traffic: {{}} }} }} }});
  const sActive = await runScenario({{
    '/api/canary/status': {{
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
            trackId: 'v1.8-bad-url',
            label: 'Unsafe HF link',
            status: 'paused',
            modelVersion: 'v1.8',
            hfRepoId: 'javascript:alert(1)',
            trafficShare: 0.0,
            globalStep: 1,
            totalTokens: 1000000,
            acceptedSubmissions: 1,
            avgLoss: 3.9,
          }},
        ],
        traffic: {{ windowSize: 100, shares: {{ canonical: 0.9, 'v1.8-cand1': 0.1 }} }},
        promotionHistory: [{{ trackId: 'v1.8-prev', modelVersion: 'v1.8', totalTokens: 500000000 }}],
      }},
    }},
    '/api/canary/tracks/v1.8-cand1/loss_history?rounds=2000&pools=2000': {{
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
    }},
  }});
  const sBadLink = await runScenario({{
    '/api/canary/status': {{
      status: 200,
      body: {{
        enabled: true,
        canonical: {{ modelVersion: 'v1.7', lastLoss: 3.1 }},
        tracks: [{{ trackId: 't-evil', label: 'Evil', status: 'active', hfRepoId: 'javascript:alert(1)', trafficShare: 0.1 }}],
        traffic: {{}},
      }},
    }},
  }}, 'fr');

  // Verify all 7 locale blocks are defined inside COPY.
  const copyBlock = src.match(/const COPY = (\{{[\s\S]*?\n  \}});/)[1];
  const copyObj = vm.runInNewContext('(' + copyBlock + ')');
  const enKeys = Object.keys(copyObj.en).sort();
  const missingByLang = {{}};
  for (const lc of ['en', 'pt', 'es', 'fr', 'de', 'zh', 'ja']) {{
    missingByLang[lc] = enKeys.filter(k => !copyObj[lc] || !String(copyObj[lc][k] || '').trim());
  }}

  console.log(JSON.stringify({{ s404, sOff, sActive, sBadLink, missingByLang }}));
}})();
"""
        res = self._run_node(driver)
        self.assertTrue(res["s404"]["hidden"])
        self.assertTrue(res["sOff"]["hidden"])

        act = res["sActive"]
        self.assertFalse(act["hidden"])
        self.assertEqual(act["svgs"], 1)
        self.assertEqual(act["paths"], 1)
        self.assertEqual(act["refLines"], 2)
        self.assertEqual(act["links"], ["https://huggingface.co/CrowdGPT/Crowd-v1.8-cand1"])
        self.assertEqual(len(act["tabs"]), 2)
        self.assertIn("250M", act["text"])
        self.assertIn("3.010", act["text"])
        self.assertIn("CI 2.980–3.040", act["text"])
        self.assertIn("v1.8-prev", act["text"])
        self.assertEqual(act["timers"], [300000])

        # Unsafe hfRepoId must never generate an anchor, and French localization renders cleanly.
        self.assertEqual(res["sBadLink"]["links"], [])
        self.assertIn("Candidats expérimentaux", res["sBadLink"]["text"])

        # All 7 locales have complete non-empty strings.
        for lc, missing in res["missingByLang"].items():
            self.assertEqual(missing, [], f"locale {lc} missing keys: {missing}")


if __name__ == "__main__":
    unittest.main()
