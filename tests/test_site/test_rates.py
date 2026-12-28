"""Exercise the actual website calculations with Node's built-in assertions."""
import json
import os
import pathlib
import shutil
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]


class RateTests(unittest.TestCase):
    def test_all_pages_load_the_shared_helper(self):
        for lang in ("", "de", "fr", "es", "pt", "zh", "ja"):
            for page in ("", "status", "console"):
                html = (ROOT / "docs" / lang / page / "index.html").read_text(encoding="utf-8")
                with self.subTest(lang=lang, page=page):
                    self.assertLess(html.index("static/rates.js"), html.index("static/site.js"))
                    if not page:
                        self.assertIn('data-n="tps"', html)

    def test_status_chart_translations_present(self):
        required = (
            "Tasks/hr",
            "Tokens/hr",
            "Tasks/day",
            "Tokens/day",
            "1 task/hr",
            "{n} tasks/hr",
            "{x} tokens/hr",
            "1 task/day",
            "{n} tasks/day",
            "{x} tokens/day",
            "Tasks and tokens finished in each of the last 24 hours, between {a} and {b} tasks and {c} to {d} tokens an hour. Use the arrow keys to read each hour.",
            "Tasks and tokens finished each day since the beginning, between {a} and {b} tasks and {c} to {d} tokens a day. Use the arrow keys to read each day.",
        )
        for lang in ("de", "es", "fr", "ja", "pt", "zh"):
            raw = (ROOT / "docs" / "static" / "lang" / f"{lang}.js").read_text(encoding="utf-8").strip()
            self.assertTrue(raw.startswith("window.L10N=") and raw.endswith(";"))
            data = json.loads(raw[len("window.L10N="):-1])
            for key in required:
                with self.subTest(lang=lang, key=key):
                    self.assertIn(key, data)
                    self.assertTrue(data[key].strip())

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_per_result_counts_and_rolling_hour(self):
        subprocess.run(["node", "-e", """
const assert = require('node:assert/strict')
require('./docs/static/rates.js')
const { work, hourly } = globalThis.CrowdRates
const stats = { modelVersion: 'v1.7', crossCheck: { targetBatchSize: 2 } }
const start = { ts: 1, type: 'pool_start', pool: 'p', steps: 816 }
const upload = { ts: 9900, type: 'submission', pool: 'p' }
assert.equal(work(start, upload, stats), 6684672)
assert.equal(work(start, upload, { ...stats, modelVersion: 'v1.6' }), 3342336)
assert.equal(work({ ...start, batchSize: 1, seqLen: 1024 }, upload, stats), 816 * 1024)
assert.equal(work(start, { ...upload, workIds: 123 }, stats), 123)
assert.equal(work(start, upload, {}), null)
assert.equal(work({ ...start, batchSize: 0 }, upload, stats), null)
const pools = [{ts: 6400, tokens: 200}, {ts: 9990, tokens: 3600}, {ts: 10001, tokens: 99}]
const a = hourly(stats, pools, [start, upload, upload], 10000)
assert.deepEqual(a.checked, { value: 1, estimate: true })
assert.equal(a.submitted.value, 13369344 / 3600)
assert.equal(hourly(stats, [], [upload], 10000).submitted, null)
assert.equal(hourly(stats, [], Array(2000).fill(upload), 10000).submitted, null)
assert.equal(hourly(stats, [], [], 10000).checked.value, 0)
const snap = { ...stats, throughput: { asOf: 10000, windowSeconds: 3600,
  submittedTokens: 62046208, checkedTokens: 14286848 } }
const b = hourly(snap, [], [], 999999)
assert.deepEqual(b.submitted, { value: 62046208 / 3600, estimate: false })
assert.equal(b.checked.value, 14286848 / 3600)
snap.throughput.checkedTokens = null
assert.equal(hourly(snap, pools, [], 999999).checked.value, 1)
snap.throughput.checkedTokens = 0
assert.equal(hourly(snap, pools, [], 999999).checked.value, 0)
"""], cwd=ROOT, check=True, timeout=15)

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_activity_dual_scale_and_compact_tokens(self):
        subprocess.run(["node", "-e", """
const assert = require('node:assert/strict')
require('./docs/static/rates.js')
const { activity, dualScale, compactTokens } = globalThis.CrowdRates

// 24-hour mode: exact bucket placement, varying pool sizes, out-of-window ignored
const now = 1_800_000_000
const pools = [
  { ts: now - 10, tokens: 40_960_000 },             // latest hour (index 23)
  { ts: now - 3599, tokens: 6_422_528 },            // latest hour (index 23)
  { ts: now - 3600, tokens: 1_507_328 },            // previous hour (index 22)
  { ts: now - 3601, tokens: 2_000_000 },            // previous hour (index 22)
  { ts: now - 3602, tokens: 1_000_000 },            // previous hour (index 22): 3 tasks, fewer tokens than idx 23's 2 tasks
  { ts: now - 23 * 3600 - 10, tokens: 500_000 },    // oldest hour (index 0)
  { ts: now - 24 * 3600, tokens: 999_999 },         // outside 24h window
  { ts: now + 60, tokens: 999_999 },                // future timestamp ignored
  { ts: now - 100, tokens: null },                  // missing tokens: still counts task, adds 0 tokens
  { ts: now - 101, tokens: -50 },                   // invalid negative tokens ignored
]
const day = activity(pools, [], now, 'day')
assert.equal(day.tasks.length, 24)
assert.equal(day.tokens.length, 24)
assert.equal(day.hasTokens, true)
assert.equal(day.span, 3600)
assert.equal(day.from(0), now - 24 * 3600)
assert.equal(day.from(23), now - 3600)
assert.equal(day.tasks[23], 4)
assert.equal(day.tokens[23], 40_960_000 + 6_422_528)
assert.equal(day.tasks[22], 3)
assert.equal(day.tokens[22], 4_507_328)
assert.equal(day.tasks[0], 1)
assert.equal(day.tokens[0], 500_000)

// Graceful fallback when token data is missing or zero
const noTok = activity([{ ts: now - 100 }, { ts: now - 200, tokens: 0 }, { ts: now - 300, tokens: NaN }], [], now, 'day')
assert.equal(noTok.tasks[23], 3)
assert.equal(noTok.tokens[23], 0)
assert.equal(noTok.hasTokens, false)
assert.equal(activity([], [], now, 'day').hasTokens, false)

// All-time daily mode: proportional distribution across UTC day boundary
const midnight = Math.floor(now / 86400) * 86400
const rounds = [
  // spans [midnight - 3600, midnight + 7200] => 1/3 on day 0, 2/3 on day 1
  { ts: midnight + 7200, deltas: 60, tokens: 300_000_000 },
  // spans [midnight + 7200, midnight + 18000] => 100% on day 1
  { ts: midnight + 18000, deltas: 40, tokens: 200_000_000 },
  // duplicate ts ignored safely (no divide-by-zero)
  { ts: midnight + 18000, deltas: 10, tokens: 50_000_000 },
]
const all = activity([], rounds, midnight + 36000, 'all')
assert.equal(all.span, 86400)
assert.equal(all.hasTokens, true)
assert.deepEqual(all.tasks, [10, 40])
assert.deepEqual(all.tokens, [100_000_000, 400_000_000])
assert.equal(all.from(0), midnight - 86400)
assert.equal(all.from(1), midnight)

// All-time fallback when rounds omit tokens or rounds are empty
const allNoTok = activity([], [{ ts: midnight + 7200, deltas: 20 }], midnight + 36000, 'all')
assert.equal(allNoTok.hasTokens, false)
assert.deepEqual(allNoTok.tasks, [3, 7])
const emptyAll = activity([], [], now, 'all')
assert.deepEqual(emptyAll.tasks, [])
assert.deepEqual(emptyAll.tokens, [])
assert.equal(emptyAll.hasTokens, false)

// Dual Y-axis scaling: aligned grid rows and coverage
for (const [tMax, tokMax] of [[55, 406_609_920], [524, 4_673_438_808], [1, 800], [3, 18_500_000], [12000, 95_000_000_000]]) {
  const s = dualScale(tMax, tokMax)
  assert.ok(s.rows >= 1 && s.rows <= 4, `unexpected rows ${s.rows} for ${tMax}`)
  assert.equal(s.taskStep * s.rows, s.taskTop)
  assert.ok(s.taskTop >= tMax)
  assert.ok(Math.abs(s.tokenStep * s.rows - s.tokenTop) < 1e-6)
  assert.ok(s.tokenTop >= tokMax)
}
const sLive = dualScale(55, 406_609_920)
assert.deepEqual(sLive, { rows: 3, taskStep: 20, taskTop: 60, tokenStep: 150_000_000, tokenTop: 450_000_000 })
const sFallback = dualScale(55, 0)
assert.deepEqual(sFallback, { rows: 3, taskStep: 20, taskTop: 60, tokenStep: 0, tokenTop: 0 })

// Compact token formatting
assert.equal(compactTokens(0), '0')
assert.equal(compactTokens(NaN), '0')
assert.equal(compactTokens(-5), '0')
assert.equal(compactTokens(800), '800')
assert.equal(compactTokens(524_288), '524.3K')
assert.equal(compactTokens(6_422_528), '6.42M')
assert.equal(compactTokens(207_831_040), '207.8M')
assert.equal(compactTokens(450_000_000, undefined, true), '450M')
assert.equal(compactTokens(1_500_000_000, undefined, true), '1.5B')
assert.equal(compactTokens(4_673_438_808), '4.67B')
assert.equal(compactTokens(999_990_000), '1B')
assert.equal(compactTokens(999_990), '1M')
assert.equal(compactTokens(1_500_000_000_000), '1.5T')
const deNum = (n, d = 0) => Number(n).toLocaleString('de', { maximumFractionDigits: d })
assert.equal(compactTokens(1_500_000_000, deNum, true), '1,5B')
"""], cwd=ROOT, check=True, timeout=15)

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_all_time_activity_pools_handoff_and_explicit_pool_counts(self):
        subprocess.run(["node", "-e", """
const assert = require('node:assert/strict')
require('./docs/static/rates.js')
const { activity } = globalThis.CrowdRates

const D = 86400
const day0 = 20800 * D // exact UTC midnight
const day1 = day0 + D
const day2 = day0 + 2 * D

// 1. Explicit r.pools on rounds[] (including 0) takes precedence over deltas / 2;
//    null / negative / missing falls back to deltas / 2.
const explicitRounds = [
  // spans [day0 + 1h, day0 + 4h]: 70 solo + 15 paired => deltas=100, pools=85
  { round: 1, ts: day0 + 4 * 3600, deltas: 100, pools: 85, tokens: 500_000_000 },
  // explicit zero pools honored (does not fall back to deltas / 2)
  { round: 2, ts: day0 + 7 * 3600, deltas: 20, pools: 0, tokens: 0 },
  // null / invalid pools fall back to deltas / 2
  { round: 3, ts: day0 + 10 * 3600, deltas: 30, pools: null, tokens: 100_000_000 },
  { round: 4, ts: day0 + 13 * 3600, deltas: 20, pools: -3, tokens: 50_000_000 },
]
const explicitGot = activity([], explicitRounds, day0 + 20 * 3600, 'all')
assert.deepEqual(explicitGot.tasks, [85 + 0 + 15 + 10])
assert.deepEqual(explicitGot.tokens, [650_000_000])

// 2. Boundary handoff between rounds[] and pools[]:
//    - Round 1 (day0): only in rounds[], uses explicit r.pools
//    - Round 2 (day0..day1): partial tail in pools[] (capped window), kept from rounds[]
//      with ZERO double-counting of its partial pools
//    - Round 3 (day1): solo-heavy + restart-truncated in rounds[] (deltas=4, tokens=10M),
//      completely repaired by pools[] (5 solo + 2 paired = 7 tasks, 70M tokens)
//    - Round 4 (day2): open in-progress round absent from rounds[], included via pools[]
const histRounds = [
  { round: 1, ts: day0 + 20 * 3600, deltas: 60, pools: 45, tokens: 200_000_000 },
  // spans [day0 + 20h, day1 + 2h] = 6h => 4h (2/3) on day0, 2h (1/3) on day1
  { round: 2, ts: day1 + 2 * 3600, deltas: 60, pools: 60, tokens: 300_000_000 },
  // restart-truncated round on day1: rounds[] only saw 4 deltas / 10M tokens
  { round: 3, ts: day1 + 12 * 3600, deltas: 4, tokens: 10_000_000 },
]
const handoffPools = [
  // partial tail of Round 2 (must NOT be double-counted on top of rounds[1])
  { round: 2, ts: day1 + 1 * 3600, n: 1, tokens: 50_000_000 },
  { round: 2, ts: day1 + 1.5 * 3600, n: 2, tokens: 50_000_000 },
  // full Round 3: 5 solo (n=1) + 2 paired (n=2) = 7 tasks, 70M tokens
  { round: 3, ts: day1 + 4 * 3600, n: 1, tokens: 10_000_000 },
  { round: 3, ts: day1 + 5 * 3600, n: 1, tokens: 10_000_000 },
  { round: 3, ts: day1 + 6 * 3600, n: 1, tokens: 10_000_000 },
  { round: 3, ts: day1 + 7 * 3600, n: 1, tokens: 10_000_000 },
  { round: 3, ts: day1 + 8 * 3600, n: 1, tokens: 10_000_000 },
  { round: 3, ts: day1 + 9 * 3600, n: 2, tokens: 10_000_000 },
  { round: 3, ts: day1 + 10 * 3600, n: 2, tokens: 10_000_000 },
  // open Round 4 on day2 (not yet in rounds[])
  { round: 4, ts: day2 + 1800, n: 1, tokens: 8_000_000 },
  { round: 4, ts: day2 + 2400, n: 2, tokens: 12_000_000 },
  // future pool (> now) ignored
  { round: 4, ts: day2 + 7200, n: 1, tokens: 99_000_000 },
]
const handoff = activity(handoffPools, histRounds, day2 + 3600, 'all')
// day0: 45 (R1) + 60 * 2/3 (R2) = 85; tokens = 200M + 200M = 400M
// day1: 60 * 1/3 (R2) + 7 (R3 from pools[]) = 27; tokens = 100M + 70M = 170M
// day2: 2 (open R4 from pools[]) = 2; tokens = 20M
assert.deepEqual(handoff.tasks, [85, 27, 2])
assert.deepEqual(handoff.tokens, [400_000_000, 170_000_000, 20_000_000])
assert.equal(handoff.from(0), day0)
assert.equal(handoff.from(1), day0 + D)
assert.equal(handoff.from(2), day0 + 2 * D)

// 3. Fresh run (< 2,000 pools) covering from the first round uses pools[] directly
//    (exact solo count and exact UTC day without 3-hour pre-round bleed into day0 - 1)
const freshRounds = [
  { round: 1, ts: day0 + 2 * 3600, deltas: 3, tokens: 30_000_000 },
]
const freshPools = [
  { round: 1, ts: day0 + 1800, n: 1, tokens: 10_000_000 },
  { round: 1, ts: day0 + 3600, n: 1, tokens: 10_000_000 },
  { round: 1, ts: day0 + 5400, n: 1, tokens: 10_000_000 },
  { round: 2, ts: day0 + 3 * 3600, n: 1, tokens: 15_000_000 },
]
const fresh = activity(freshPools, freshRounds, day0 + 4 * 3600, 'all')
assert.deepEqual(fresh.tasks, [4])
assert.deepEqual(fresh.tokens, [45_000_000])
assert.equal(fresh.from(0), day0)

// 4. Partial tail of the very first round (even with < 2,000 pools) must NOT drop R1
const partialFirst = activity(
  [
    { round: 1, ts: day0 + 7000, n: 1, tokens: 10_000_000 }, // only 1 of 30 pools in R1
    { round: 2, ts: day0 + 10000, n: 1, tokens: 15_000_000 },
  ],
  [{ round: 1, ts: day0 + 7200, deltas: 60, tokens: 300_000_000 }],
  day0 + 12000,
  'all'
)
// R1 spans [day0 - 3600, day0 + 7200]: 1/3 on day0-1 (10 tasks), 2/3 on day0 (20 tasks) + 1 task from R2
assert.deepEqual(partialFirst.tasks, [10, 21])
assert.deepEqual(partialFirst.tokens, [100_000_000, 215_000_000])

// 5. Brand-new run with pools[] before the first round closes (rounds === [])
const onlyPools = activity(
  [
    { round: 1, ts: day0 + 600, n: 1, tokens: 5_000_000 },
    { round: 1, ts: day0 + 1200, n: 2, tokens: 7_000_000 },
  ],
  [],
  day0 + 3600,
  'all'
)
assert.deepEqual(onlyPools.tasks, [2])
assert.deepEqual(onlyPools.tokens, [12_000_000])
assert.equal(onlyPools.from(0), day0)

// 6. Pools strictly after all closed rounds: keep all rounds[] + all pools[]
const afterClosed = activity(
  [{ round: 3, ts: day0 + 14 * 3600, n: 1, tokens: 9_000_000 }],
  [
    { round: 1, ts: day0 + 6 * 3600, deltas: 20, tokens: 100_000_000 },
    { round: 2, ts: day0 + 10 * 3600, deltas: 10, pools: 8, tokens: 80_000_000 },
  ],
  day0 + 16 * 3600,
  'all'
)
assert.deepEqual(afterClosed.tasks, [10 + 8 + 1])
assert.deepEqual(afterClosed.tokens, [189_000_000])

// 7. Unapplied gap round at boundary (rounds=[R2, R4], pools starts at R3): zero double-counting
const gapBoundary = activity(
  [
    { round: 3, ts: day0 + 9 * 3600, n: 1, tokens: 5_000_000 },
    { round: 4, ts: day0 + 11 * 3600, n: 1, tokens: 6_000_000 },
    { round: 4, ts: day0 + 12 * 3600, n: 1, tokens: 7_000_000 },
  ],
  [
    { round: 2, ts: day0 + 6 * 3600, deltas: 20, pools: 10, tokens: 50_000_000 },
    { round: 4, ts: day0 + 13 * 3600, deltas: 2, tokens: 13_000_000 },
  ],
  day0 + 16 * 3600,
  'all'
)
assert.deepEqual(gapBoundary.tasks, [10 + 3])
assert.deepEqual(gapBoundary.tokens, [50_000_000 + 18_000_000])

// 8. Timestamp-only fallback (no round numbers on pools or rounds)
const noRoundId = activity(
  [
    { ts: day0 + 9 * 3600, tokens: 5_000_000 },  // partial tail of round closing at +10h
    { ts: day0 + 11 * 3600, tokens: 10_000_000 }, // after +10h
    { ts: day0 + 12 * 3600, tokens: 15_000_000 }, // after +10h
  ],
  [
    { ts: day0 + 6 * 3600, deltas: 20, tokens: 100_000_000 },
    { ts: day0 + 10 * 3600, deltas: 40, tokens: 200_000_000 },
  ],
  day0 + 16 * 3600,
  'all'
)
assert.deepEqual(noRoundId.tasks, [10 + 20 + 2])
assert.deepEqual(noRoundId.tokens, [325_000_000])

// 9. Capped 2,000-pool window starting in R1 keeps R1 from rounds[] and uses pools[] for R2+
const cappedPools = []
for (let i = 0; i < 1000; i++) cappedPools.push({ round: 1, ts: day0 + 4 * 3600 + i, n: 1, tokens: 1000 })
for (let i = 0; i < 1000; i++) cappedPools.push({ round: 2, ts: day0 + 6 * 3600 + i, n: 1, tokens: 2000 })
const cappedRounds = [
  { round: 1, ts: day0 + 5 * 3600, deltas: 2400, pools: 1500, tokens: 1_500_000 },
  { round: 2, ts: day0 + 8 * 3600, deltas: 20, tokens: 50_000 }, // restart-truncated, repaired by pools[]
]
const capped = activity(cappedPools, cappedRounds, day0 + 10 * 3600, 'all')
assert.deepEqual(capped.tasks, [1500 + 1000])
assert.deepEqual(capped.tokens, [1_500_000 + 2_000_000])

// 10. Malformed timestamps (null/empty/boolean) and fractional post-midnight now
const resilient = activity(
  [
    { round: 1, ts: null, tokens: 999 },
    { round: 1, ts: '', tokens: 999 },
    { round: 1, ts: false, tokens: 999 },
    { round: 1, ts: day0, tokens: 5_000_000 },
  ],
  [{ round: 0, ts: null, deltas: 999 }],
  day0 + 0.5,
  'all'
)
assert.deepEqual(resilient.tasks, [1])
assert.deepEqual(resilient.tokens, [5_000_000])
assert.equal(resilient.from(0), day0)
assert.deepEqual(activity([], [], NaN, 'all').tasks, [])
"""], cwd=ROOT, check=True, timeout=15)

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_all_time_day_labels_are_utc_across_timezones(self):
        script = """
const fs = require('node:fs')
const vm = require('node:vm')
const assert = require('node:assert/strict')

function makeEl(tag, ns = null) {
  const attrs = {}, classes = new Set(), children = []
  let text = ''
  return {
    tagName: tag.toUpperCase(), ns, attrs, children,
    style: { setProperty() {} }, dataset: {}, hidden: false,
    clientWidth: 720, clientHeight: 240,
    classList: {
      add: (...cs) => cs.forEach(c => classes.add(c)),
      remove: (...cs) => cs.forEach(c => classes.delete(c)),
      toggle: (c, f) => (f === undefined ? !classes.has(c) : f) ? classes.add(c) : classes.delete(c),
      contains: c => classes.has(c),
    },
    get className() { return [...classes].join(' ') },
    set className(v) { classes.clear(); for (const c of String(v || '').split(/\\s+/).filter(Boolean)) classes.add(c) },
    get textContent() { return text + children.map(c => typeof c === 'string' ? c : c.textContent).join('') },
    set textContent(v) { text = String(v ?? ''); children.length = 0 },
    setAttribute(k, v) { attrs[k] = String(v); if (k === 'class') this.className = v },
    getAttribute(k) { return attrs[k] ?? null },
    removeAttribute(k) { delete attrs[k] },
    append(...nodes) { for (const n of nodes) { children.push(n); if (n && typeof n === 'object') n.parentNode = this } },
    appendChild(n) { this.append(n); return n },
    replaceChildren(...nodes) { text = ''; children.length = 0; this.append(...nodes) },
    remove() {},
    addEventListener() {},
    getBoundingClientRect() { return { left: 0, top: 0, width: 720, height: 240, bottom: 240, right: 720 } },
    querySelector(sel) { return this.querySelectorAll(sel)[0] || null },
    querySelectorAll(sel) {
      const out = []
      const walk = node => {
        for (const c of node.children) {
          if (c && typeof c === 'object') {
            if (
              (sel === '.col.on' && c.classList.contains('col') && c.classList.contains('on')) ||
              (sel === '.tok-here' && c.classList.contains('tok-here')) ||
              (/^\\[data-i="\\d+"\\]$/.test(sel) && c.attrs['data-i'] === sel.slice(9, -2))
            ) out.push(c)
            walk(c)
          }
        }
      }
      walk(this)
      return out
    },
  }
}

const dec26 = Date.UTC(2026, 11, 26) / 1000
const dec27 = Date.UTC(2026, 11, 27) / 1000
const dec28 = Date.UTC(2026, 11, 28) / 1000
const nowMs = (dec28 + 3600) * 1000

// Verify the negative-offset TZ actually shifts un-pinned UTC midnight back a day
if (Intl.DateTimeFormat().resolvedOptions().timeZone === 'America/Los_Angeles') {
  assert.equal(new Date(dec27 * 1000).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' }), '26 Dec')
}

const hoursBox = makeEl('div')
const rangeDay = Object.assign(makeEl('input'), { value: 'day', checked: false })
const rangeAll = Object.assign(makeEl('input'), { value: 'all', checked: true })
const body = makeEl('body')
const dummy = makeEl('div')
const rootEl = Object.assign(makeEl('html'), { lang: 'en', dataset: { root: '../' } })

const sandbox = {
  console, Math, Number, String, Array, Object, Set, Map, Intl, RegExp, Error, Promise, URL,
  encodeURIComponent, decodeURIComponent, parseFloat,
  Date: class extends Date {
    constructor(...args) { super(...(args.length ? args : [nowMs])) }
    static now() { return nowMs }
  },
  innerWidth: 1280, innerHeight: 800, scrollY: 0,
  navigator: { userAgent: 'Mozilla/5.0' },
  location: { hostname: 'www.crowdgpt.net', hash: '' },
  localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
  AbortSignal: { timeout: () => undefined },
  addEventListener() {},
  matchMedia: () => ({ matches: false, addEventListener() {} }),
  ResizeObserver: class { observe() {} },
  setInterval: () => 0, setTimeout,
  fetch: async url => ({
    ok: true,
    json: async () => {
      if (url.includes('/api/stats')) return { activeGpus: 10, totalTokens: 1e9, globalStep: 100, matchmaking: { trainingPools: 2, formingPools: 1 } }
      if (url.includes('/api/loss_history')) return {
        rounds: [
          { round: 1, ts: dec26 + 12 * 3600, deltas: 40, pools: 30, tokens: 300_000_000 },
          { round: 2, ts: dec27 + 12 * 3600, deltas: 6, tokens: 10_000_000 },
        ],
        pools: [
          { round: 1, ts: dec26 + 11 * 3600, n: 1, tokens: 10_000_000 }, // partial tail of R1
          { round: 2, ts: dec27 + 6 * 3600, n: 1, tokens: 100_000_000 },
          { round: 2, ts: dec27 + 8 * 3600, n: 1, tokens: 100_000_000 },
          { round: 2, ts: dec27 + 10 * 3600, n: 2, tokens: 100_000_000 },
          { round: 3, ts: dec28 + 1800, n: 1, tokens: 50_000_000 },
        ],
      }
      if (url.includes('/api/geo')) return { by_alpha2: { US: 1 } }
      if (url.includes('/api/public_log')) return { events: [] }
      return {}
    },
  }),
  document: {
    documentElement: rootEl, body, hidden: false,
    createElement: tag => makeEl(tag),
    createElementNS: (ns, tag) => makeEl(tag, ns),
    querySelector(sel) {
      if (sel === '.chart#hours') return hoursBox
      if (sel === '#hours-range input:checked') return rangeAll
      if (sel === '.search-open' || sel === 'dialog.search' || sel === '#q' || sel === '#hits' || sel === '.search .hint' || sel === '#menu') return dummy
      if (sel === '[data-n],[data-goal],[data-bar],#map,.chart#hours,.chart#loss') return hoursBox
      return null
    },
    querySelectorAll(sel) {
      if (sel === '#hours-range input') return [rangeDay, rangeAll]
      return []
    },
  },
}
sandbox.window = sandbox
sandbox.globalThis = sandbox
vm.createContext(sandbox)
vm.runInContext(fs.readFileSync('./docs/static/rates.js', 'utf8'), sandbox)
vm.runInContext(fs.readFileSync('./docs/static/site.js', 'utf8'), sandbox)

;(async () => {
  await new Promise(r => setImmediate(r))
  await new Promise(r => setTimeout(r, 10))
  const svgPic = hoursBox.children.find(c => c.tagName === 'SVG')
  const xTicks = svgPic.children
    .filter(c => c.tagName === 'TEXT' && c.attrs.y === '232')
    .map(c => c.textContent)
  assert.deepEqual(xTicks, ['26 Dec', '27 Dec', '28 Dec'])

  // Focus index 1 (27 Dec UTC): first ArrowLeft selects last (index 2), second moves to index 1
  svgPic.onkeydown({ key: 'ArrowLeft', preventDefault() {} })
  svgPic.onkeydown({ key: 'ArrowLeft', preventDefault() {} })
  const tip = body.children.find(c => c.classList.contains('tip'))
  assert.equal(tip.children[0].textContent, '3 tasks/day')
  assert.equal(tip.children[1], '300M tokens/day')
  assert.equal(tip.children[3], 'From 27 Dec to 28 Dec')
})().catch(e => { console.error(e); process.exit(1) })
"""
        for tz in ("America/Los_Angeles", "UTC", "Asia/Tokyo"):
            with self.subTest(tz=tz):
                env = {**os.environ, "TZ": tz}
                subprocess.run(["node", "-e", script], cwd=ROOT, env=env, check=True, timeout=15)
