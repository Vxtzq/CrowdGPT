"""Tests for the status page's log-scale held-out perplexity chart."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
LANGS = ("de", "es", "fr", "ja", "pt", "zh")

REQUIRED_L10N = (
    "Held-out perplexity (log)",
    "Held-out loss",
    "Training perplexity (log)",
    "Training loss",
    "Training perplexity",
    "Measured on fixed held-out text the model never trains on. Dashed line: training text.",
    "Measured on fixed held-out text the model never trains on.",
    "Measured on training text — the server is not publishing held-out evaluations yet. Held-out perplexity will become the main line automatically once enabled.",
    "Perplexity {n}",
    "Held-out perplexity per round on a logarithmic scale, from {a} on {t} to {b} on {u}. Lower is better. Use the arrow keys to read each round.",
    "Held-out loss per round, from {a} on {t} to {b} on {u}. Lower is better. Use the arrow keys to read each round.",
    "Average perplexity per round on a logarithmic scale, from {a} on {t} to {b} on {u}. Lower is better. Use the arrow keys to read each round.",
    "Held-out perplexity {n}",
    "Held-out loss {n}",
    "Training perplexity {n}",
    "Training loss {n}",
    "Training perplexity {p} (loss {l})",
    "Training loss {l} (perplexity {p})",
)


def _sha12(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


class StatusPerplexityTests(unittest.TestCase):
    def test_status_pages_wire_perplexity_helper_and_hashes(self):
        ppl_hash = _sha12("docs/static/perplexity.js")
        site_js_hash = _sha12("docs/static/site.js")
        site_css_hash = _sha12("docs/static/site.css")

        for lang in ("", *LANGS):
            p = (ROOT / "docs" / lang / "status" / "index.html") if lang else (ROOT / "docs" / "status" / "index.html")
            html = p.read_text(encoding="utf-8")
            with self.subTest(lang=lang or "en"):
                self.assertIn(f"static/perplexity.js?v={ppl_hash}", html)
                self.assertIn(f"static/site.js?v={site_js_hash}", html)
                self.assertIn(f"static/site.css?v={site_css_hash}", html)
                self.assertLess(html.index("static/rates.js"), html.index("static/perplexity.js"))
                self.assertLess(html.index("static/perplexity.js"), html.index("static/site.js"))
                self.assertIn('id="loss-metric"', html)
                self.assertIn('name="loss-metric" value="ppl" checked', html)
                self.assertIn('name="loss-metric" value="loss"', html)
                self.assertIn('<div class="chart" id="loss" data-mode="perplexity"></div>', html)
                self.assertIn("data-loss-note", html)
                if lang:
                    lang_hash = _sha12(f"docs/static/lang/{lang}.js")
                    self.assertIn(f"static/lang/{lang}.js?v={lang_hash}", html)

    def test_home_pages_keep_default_loss_mode(self):
        for lang in ("", *LANGS):
            p = (ROOT / "docs" / lang / "index.html") if lang else (ROOT / "docs" / "index.html")
            html = p.read_text(encoding="utf-8")
            with self.subTest(lang=lang or "en"):
                self.assertNotIn('data-mode="perplexity"', html)

    def test_translations_present_and_preserve_placeholders(self):
        placeholder_re = re.compile(r"\{(\w+)\}")
        for lang in LANGS:
            raw = (ROOT / "docs" / "static" / "lang" / f"{lang}.js").read_text(encoding="utf-8").strip()
            self.assertTrue(raw.startswith("window.L10N=") and raw.endswith(";"))
            data = json.loads(raw[len("window.L10N="):-1])
            for key in REQUIRED_L10N:
                with self.subTest(lang=lang, key=key):
                    self.assertIn(key, data)
                    val = data[key]
                    self.assertTrue(val.strip())
                    self.assertEqual(
                        sorted(placeholder_re.findall(key)),
                        sorted(placeholder_re.findall(val)),
                    )

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_crowd_perplexity_series_and_scales_in_node(self):
        script = r"""
const assert = require('node:assert/strict')
require('./docs/static/perplexity.js')
const CP = globalThis.CrowdPerplexity

// 1. safeLoss & safeTs validation (reject blanks, arrays, booleans, <=0 ts, extreme losses)
for (const bad of [null, undefined, '', '   ', [], [3], {}, true, false, NaN, Infinity, -0.1, 25.1, 'abc']) {
  assert.equal(CP.safeLoss(bad), null, `expected null safeLoss for ${JSON.stringify(bad)}`)
}
for (const badTs of [null, undefined, '', '   ', [], [10], 0, -5, true, NaN, Infinity]) {
  assert.equal(CP.safeTs(badTs), null, `expected null safeTs for ${JSON.stringify(badTs)}`)
}
assert.equal(CP.safeLoss(0), 0)
assert.equal(CP.safeLoss('2.75'), 2.75)
assert.equal(CP.safeTs(1700000000), 1700000000)
assert.ok(Math.abs(CP.toPerplexity(2.66587) - Math.exp(2.66587)) < 1e-9)

// 2. Live-server fallback (0 heldoutLoss rounds)
const trainOnly = [
  { ts: 1000, round: 2, step: 11, loss: 7.09799, lossMax: 10.06985, deltas: 6 },
  { ts: 2000, round: 3, step: 44, loss: 5.72404, deltas: 55 },
  { ts: 3000, round: 67, step: 8137, loss: 2.66587, deltas: 349 },
]
const s0 = CP.buildSeries(trainOnly, [])
assert.equal(s0.hasHeldout, false)
assert.equal(s0.source, 'training')
assert.equal(s0.useHist, false)
assert.equal(s0.primary.length, 3)
assert.equal(s0.secondary.length, 0)
assert.equal(s0.first.loss, 10.06985)
assert.equal(s0.last.loss, 2.66587)
assert.ok(Math.abs(s0.last.ppl - Math.exp(2.66587)) < 1e-9)

// 3. Partial held-out rounds (2+ heldout points scope secondary & x-axis to heldout window!)
const partial = [
  { ts: 4000, round: 68, step: 8300, loss: 2.65, heldoutLoss: 2.82, deltas: 310 },
  { ts: 1000, round: 2, step: 11, loss: 7.10, lossMax: 10.07, deltas: 6 },
  { ts: 5000, round: 69, step: 8500, loss: 2.63, heldoutLoss: 2.78, deltas: 320 },
  { ts: 3000, round: 67, step: 8137, loss: 2.67, heldoutLoss: null, deltas: 349 },
]
const s1 = CP.buildSeries(partial, [])
assert.equal(s1.hasHeldout, true)
assert.equal(s1.source, 'heldout')
assert.equal(s1.primary.length, 2)
assert.equal(s1.secondary.length, 2)
assert.equal(s1.hover.length, 2)
assert.equal(s1.t0, 4000)
assert.equal(s1.t1, 5000)
assert.equal(s1.first.loss, 2.82)
assert.equal(s1.last.loss, 2.78)
assert.equal(s1.hover[0].isHeldout, true)
assert.equal(s1.hover[0].heldoutLoss, 2.82)
assert.equal(s1.hover[0].trainLoss, 2.65)

// 4. Single held-out round retains full training context behind the single dot
const singleHo = [
  { ts: 1000, round: 2, loss: 7.1, lossMax: 10.07, deltas: 10 },
  { ts: 2000, round: 3, loss: 2.7, heldoutLoss: 2.85, deltas: 200 },
]
const sSingle = CP.buildSeries(singleHo, [])
assert.equal(sSingle.hasHeldout, true)
assert.equal(sSingle.primary.length, 1)
assert.equal(sSingle.secondary.length, 2)
assert.equal(sSingle.t0, 1000)
assert.equal(sSingle.t1, 2000)
assert.equal(sSingle.first.loss, 2.85)
assert.equal(sSingle.last.loss, 2.85)

// 5. Held-out-only round (never uses lossMax on heldoutLoss or fabricates training point)
const hoOnly = [{ ts: 9000, round: 1, heldoutLoss: 3.0, lossMax: 9.5 }]
const sHoOnly = CP.buildSeries(hoOnly, [])
assert.equal(sHoOnly.hasHeldout, true)
assert.equal(sHoOnly.primary.length, 1)
assert.equal(sHoOnly.secondary.length, 0)
assert.equal(sHoOnly.first.loss, 3.0)
assert.equal(sHoOnly.t0, 9000)
assert.equal(sHoOnly.t1, 9000)

// 6. Single training round with lossMax must NOT overwrite useHist tail or single-round last
const sOneHist = CP.buildSeries(
  [{ ts: 1700000000, round: 1, loss: 7.1, lossMax: 10.07 }],
  [8.5, null, '', 7.8]
)
assert.equal(sOneHist.useHist, true)
assert.equal(sOneHist.primary.length, 3)
assert.equal(sOneHist.last.loss, 7.1)
const sOneSolo = CP.buildSeries([{ ts: 1700000000, round: 1, loss: 7.1, lossMax: 10.07 }], [])
assert.equal(sOneSolo.last.loss, 7.1)

// 7. logScale invariants across wide, medium, narrow, tiny-height, and single-point regimes
const regimes = [
  [14.38, 23620],     // live v1.7 wide (3.2 decades)
  [15.5, 22.0],       // late held-out narrow (0.15 decades)
  [12.0, 1200.0],     // full run medium (2.0 decades)
  [16.2],             // single point
  [1.0, 1.05],        // near theoretical floor
]
for (const vals of regimes) {
  const H = 284, minGap = 34
  const sc = CP.logScale(vals, H, minGap)
  assert.ok(sc.lo >= 1, `lo>=1 for ${vals}`)
  assert.ok(sc.lo <= Math.min(...vals) + 1e-9, `lo<=min for ${vals}`)
  assert.ok(sc.hi >= Math.max(...vals) - 1e-9, `hi>=max for ${vals}`)
  assert.ok(sc.hi > sc.lo, `hi>lo for ${vals}`)
  assert.equal(sc.ticks[0], sc.lo)
  assert.equal(sc.ticks.at(-1), sc.hi)
  const yOf = v => (Math.log(sc.hi) - Math.log(v)) / (Math.log(sc.hi) - Math.log(sc.lo)) * H
  for (let i = 1; i < sc.ticks.length; i++) {
    assert.ok(sc.ticks[i] > sc.ticks[i - 1], `strictly increasing ticks for ${vals}`)
    const dy = yOf(sc.ticks[i - 1]) - yOf(sc.ticks[i])
    assert.ok(dy >= minGap * 0.84, `tick spacing ${dy.toFixed(1)}px too tight for ${vals}: ${sc.ticks}`)
  }
}

// 8. linearScale + formatLossTick exactness (including 0.25 and 2.5 steps and exact multiples)
const scQ = CP.linearScale([2.6, 4.2], 284, 34)
assert.ok(scQ.ticks.length <= 9)
assert.equal(CP.formatLossTick(2.75, 0.25), '2.75')
assert.equal(CP.formatLossTick(7.5, 2.5), '7.5')
assert.equal(CP.formatLossTick(3, 1), '3')
const scExact = CP.linearScale([2.5, 4.25], 284, 34)
assert.ok(scExact.lo <= 2.5 + 1e-9 && scExact.hi >= 4.25 - 1e-9)
assert.ok((scExact.hi - scExact.lo) / scExact.step <= 8)

// 9. formatPpl formatting & boundary hygiene
assert.equal(CP.formatPpl(14.38), '14.4')
assert.equal(CP.formatPpl(99.94), '99.9')
assert.equal(CP.formatPpl(99.96), '100')
assert.equal(CP.formatPpl(100), '100')
assert.equal(CP.formatPpl(1210.4), '1,210')
assert.equal(CP.formatPpl(10, undefined, true), '10')
assert.equal(CP.formatPpl(9.96, undefined, true), '10')
assert.equal(CP.formatPpl(999.9, undefined, true), '1K')
assert.equal(CP.formatPpl(1000, undefined, true), '1K')
assert.equal(CP.formatPpl(1500, undefined, true), '1.5K')
assert.equal(CP.formatPpl(30000, undefined, true), '30K')
assert.equal(CP.formatPpl(999950, undefined, true), '1M')
assert.equal(CP.formatPpl(0), '–')
assert.equal(CP.formatPpl(NaN), '–')
"""
        proc = subprocess.run(
            ["node", "-e", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_site_js_renders_log_perplexity_and_toggle_in_node(self):
        script = r"""
const assert = require('node:assert/strict')
const fs = require('node:fs')
const vm = require('node:vm')

class FakeNode {
  constructor(tag, ns) {
    this.tagName = tag.toUpperCase()
    this.ns = ns || 'html'
    this.attrs = {}
    this.children = []
    this.dataset = {}
    this.style = {}
    this.className = ''
    this.textContent = ''
    this.hidden = false
    this.clientWidth = 760
    this.parentNode = null
    this.classList = {
      add: () => {}, remove: () => {}, toggle: () => {}, contains: () => false
    }
  }
  setAttribute(k, v) {
    this.attrs[k] = String(v)
    if (k === 'class') this.className = String(v)
    if (k === 'id') this.id = String(v)
  }
  removeAttribute(k) { delete this.attrs[k] }
  getAttribute(k) { return this.attrs[k] ?? null }
  addEventListener() {}
  matches() { return false }
  closest() { return null }
  appendChild(c) { c.parentNode = this; this.children.push(c); return c }
  append(...xs) {
    for (const x of xs) {
      if (typeof x === 'string') this.children.push({ textContent: x, attrs: {}, children: [] })
      else if (x) { x.parentNode = this; this.children.push(x) }
    }
  }
  replaceChildren(...xs) { this.children = []; this.append(...xs) }
  remove() {
    if (!this.parentNode) return
    this.parentNode.children = this.parentNode.children.filter(c => c !== this)
    this.parentNode = null
  }
  getBoundingClientRect() { return { left: 0, top: 0, width: this.clientWidth || 760, height: 330, bottom: 330 } }
  querySelectorAll(sel) {
    const out = []
    const walk = n => {
      for (const c of n.children || []) {
        if (sel === '.cross,.here' && /\b(cross|here)\b/.test(c.className || '')) out.push(c)
        walk(c)
      }
    }
    walk(this)
    return out
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null }
}

const findAll = (root, pred, out = []) => {
  for (const c of root.children || []) {
    if (pred(c)) out.push(c)
    findAll(c, pred, out)
  }
  return out
}

function mount(payloads, { metric = 'ppl' } = {}) {
  const chart = new FakeNode('div'); chart.id = 'loss'; chart.className = 'chart'; chart.dataset.mode = 'perplexity'
  const note = new FakeNode('p')
  const choices = new FakeNode('span')
  const choicesFirst = new FakeNode('span')
  const radioPpl = new FakeNode('input'); radioPpl.value = 'ppl'; radioPpl.checked = metric === 'ppl'
  const radioLoss = new FakeNode('input'); radioLoss.value = 'loss'; radioLoss.checked = metric === 'loss'
  const tipHost = new FakeNode('body')
  const docEl = new FakeNode('html'); docEl.lang = 'en'; docEl.dataset.root = '../'
  const searchOpen = new FakeNode('button')
  const dlg = new FakeNode('dialog')
  const qInput = new FakeNode('input')
  const hitsBox = new FakeNode('div')
  const hintBox = new FakeNode('p')
  const menuEl = new FakeNode('nav')

  const sb = {
    console, Math, Number, String, Array, Object, Date, Map, Set, RegExp, Error, Promise,
    setTimeout, clearTimeout, setInterval: () => 0, encodeURIComponent, decodeURIComponent,
    parseFloat, parseInt, isFinite, isNaN,
    AbortSignal: { timeout: () => undefined },
    navigator: { userAgent: 'Mozilla/5.0 (Macintosh)', languages: ['en'] },
    location: { hostname: 'www.crowdgpt.net', pathname: '/status/', search: '', hash: '' },
    localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
    matchMedia: () => ({ matches: false, addEventListener: () => {} }),
    innerWidth: 1200, innerHeight: 800, scrollY: 0,
    addEventListener: () => {}, dispatchEvent: () => {},
    ResizeObserver: class { observe() {} },
    fetch: async url => {
      for (const [k, v] of Object.entries(payloads)) {
        if (url.includes(k)) return { ok: true, json: async () => v }
      }
      throw new Error('unmocked url ' + url)
    },
    document: {
      documentElement: docEl,
      body: tipHost,
      createElement: tag => new FakeNode(tag, 'html'),
      createElementNS: (ns, tag) => new FakeNode(tag, ns),
      querySelector: sel => {
        if (sel === '.chart#loss' || sel === '.chart#loss[data-mode="perplexity"]' || sel.includes('.chart#loss')) return chart
        if (sel === '[data-loss-note]') return note
        if (sel === '#loss-metric input:checked') return radioPpl.checked ? radioPpl : radioLoss
        if (sel === '.search-open') return searchOpen
        if (sel === 'dialog.search') return dlg
        if (sel === '#q') return qInput
        if (sel === '#hits') return hitsBox
        if (sel === '.search .hint') return hintBox
        if (sel === '#menu') return menuEl
        return null
      },
      querySelectorAll: sel => {
        if (sel === '#loss-metric input') return [radioPpl, radioLoss]
        if (sel === '[data-n="choices"]') return [choices]
        if (sel === '[data-n="choices-first"]') return [choicesFirst]
        return []
      }
    }
  }
  sb.window = sb; sb.globalThis = sb
  vm.runInNewContext(fs.readFileSync('./docs/static/perplexity.js', 'utf8'), sb)
  vm.runInNewContext(fs.readFileSync('./docs/static/site.js', 'utf8'), sb)
  return { chart, note, choices, choicesFirst, radioPpl, radioLoss, tipHost }
}

const baseStats = { activeGpus: 10, totalTokens: 5e10, globalStep: 8000, matchmaking: { trainingPools: 5, formingPools: 1 }, lossHistory: [] }

;(async () => {
  // Scenario A: live server today (no heldoutLoss) + 60-day run date-stride check
  const mA = mount({
    '/api/stats': baseStats,
    '/api/loss_history': {
      rounds: [
        { ts: 1700000000, round: 2, step: 11, loss: 7.1, lossMax: 10.07, deltas: 6 },
        { ts: 1700000000 + 30 * 86400, round: 30, step: 3000, loss: 3.1, deltas: 180 },
        { ts: 1700000000 + 60 * 86400, round: 67, step: 8137, loss: 2.66587, deltas: 349 },
      ],
      pools: []
    },
    '/api/geo': { by_alpha2: { US: 5 } },
    '/api/public_log': { events: [] },
  })
  await new Promise(r => setTimeout(r, 50))
  const svgA = mA.chart.children.find(c => c.tagName === 'SVG')
  const pathsA = findAll(svgA, c => c.tagName === 'PATH')
  assert.equal(pathsA.length, 1)
  assert.ok(!pathsA[0].attrs.d.includes('NaN'))
  const xLabels60d = findAll(svgA, c => c.tagName === 'TEXT' && Number(c.attrs.y) === 322)
  assert.ok(xLabels60d.length >= 2 && xLabels60d.length <= 12, `expected bounded date labels on 60d run, got ${xLabels60d.length}`)
  assert.equal(findAll(svgA, c => c.className === 'last')[0].textContent, '14.4')
  assert.equal(mA.choices.textContent, '14.4')
  assert.ok(mA.note.textContent.includes('not publishing held-out evaluations yet'))

  // Hover keyboard ArrowLeft -> tooltip shows Perplexity + Loss; toggle resets tooltip
  svgA.onkeydown({ key: 'ArrowLeft', preventDefault: () => {} })
  const tipA = mA.tipHost.children.find(c => c.className === 'tip')
  assert.equal(tipA.hidden, false)
  assert.equal(tipA.children[0].textContent, 'Perplexity 14.4')
  mA.radioPpl.checked = false; mA.radioLoss.checked = true; mA.radioLoss.onchange()
  assert.equal(tipA.hidden, true)
  assert.equal(findAll(svgA, c => c.className === 'last')[0].textContent, '2.67')

  // Scenario B: partial held-out (2+ points -> scoped dashed training reference + auto-zoomed log axis)
  const mB = mount({
    '/api/stats': baseStats,
    '/api/loss_history': {
      rounds: [
        { ts: 1700000000, round: 2, step: 11, loss: 7.1, lossMax: 10.07, deltas: 6 },
        { ts: 1700086400, round: 67, step: 8137, loss: 2.67, heldoutLoss: 2.90, deltas: 349 },
        { ts: 1700172800, round: 68, step: 8400, loss: 2.65, heldoutLoss: 2.80, deltas: 310 },
      ],
      pools: []
    },
    '/api/geo': { by_alpha2: { US: 5 } },
    '/api/public_log': { events: [] },
  })
  await new Promise(r => setTimeout(r, 50))
  const svgB = mB.chart.children.find(c => c.tagName === 'SVG')
  const pathsB = findAll(svgB, c => c.tagName === 'PATH')
  assert.equal(pathsB.length, 2)
  assert.equal(pathsB[0].className, 'line-ref')
  assert.equal(pathsB[1].className, 'line')
  assert.ok(!pathsB[0].attrs.d.includes('NaN') && !pathsB[1].attrs.d.includes('NaN'))
  // Auto-zoomed y-axis ticks should NOT stretch up to 30K when heldout starts at round 67!
  const yTicksB = findAll(svgB, c => c.tagName === 'TEXT' && c.attrs['text-anchor'] === 'end').map(t => t.textContent)
  assert.ok(!yTicksB.some(t => t.includes('K')), `expected zoomed held-out ticks without K, got ${yTicksB}`)
  assert.equal(findAll(svgB, c => c.className === 'last')[0].textContent, '16.4')
  assert.equal(mB.choices.textContent, '16.4')
  assert.equal(mB.choicesFirst.textContent, '18.2')
  assert.ok(mB.note.textContent.includes('Dashed line: training text.'))
  svgB.onkeydown({ key: 'ArrowLeft', preventDefault: () => {} })
  assert.equal(mB.tipHost.children.find(c => c.className === 'tip').children[0].textContent, 'Held-out perplexity 16.4')

  // Scenario C: held-out-only rounds (no training line -> no dashed-line claim in legend or note)
  const mC = mount({
    '/api/stats': baseStats,
    '/api/loss_history': {
      rounds: [
        { ts: 1700086400, round: 67, heldoutLoss: 2.90 },
        { ts: 1700172800, round: 68, heldoutLoss: 2.80 },
      ],
      pools: []
    },
    '/api/geo': { by_alpha2: { US: 5 } },
    '/api/public_log': { events: [] },
  })
  await new Promise(r => setTimeout(r, 50))
  const keyC = mC.chart.children.find(c => c.className === 'loss-key')
  assert.equal(keyC.children.length, 1, 'no dashed training legend when no training line')
  assert.ok(!mC.note.textContent.includes('Dashed line'))

  // Scenario D: malformed rounds never render literal "NaN" in choices
  const mD = mount({
    '/api/stats': { ...baseStats, lastLoss: NaN },
    '/api/loss_history': { rounds: [{ ts: 1700000000, loss: 'bad', heldoutLoss: '' }], pools: [] },
    '/api/geo': { by_alpha2: { US: 5 } },
    '/api/public_log': { events: [] },
  })
  await new Promise(r => setTimeout(r, 50))
  assert.equal(mD.choices.textContent, '–')
  assert.equal(mD.choicesFirst.textContent, '–')
})().catch(e => { console.error(e); process.exit(1) })
"""
        proc = subprocess.run(
            ["node", "-e", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")


if __name__ == "__main__":
    unittest.main()
