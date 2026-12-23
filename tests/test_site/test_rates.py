"""Exercise the actual website calculations with Node's built-in assertions."""

import pathlib
import shutil
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]


class RateTests(unittest.TestCase):
    def test_all_pages_load_the_shared_helper(self):
        for lang in ("", "de", "fr", "es", "pt", "zh", "ja"):
            for page in ("", "people", "console"):
                html = (ROOT / "docs" / lang / page / "index.html").read_text(encoding="utf-8")
                with self.subTest(lang=lang, page=page):
                    self.assertLess(html.index("static/rates.js"), html.index("static/site.js"))
                    if not page:
                        self.assertIn('data-n="tps"', html)

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_per_result_counts_and_rolling_hour(self):
        subprocess.run(
            [
                "node",
                "-e",
                """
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
""",
            ],
            cwd=ROOT,
            check=True,
            timeout=15,
        )
