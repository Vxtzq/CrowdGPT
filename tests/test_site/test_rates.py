"""Exercise the actual website calculations with Node's built-in assertions."""
import json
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
