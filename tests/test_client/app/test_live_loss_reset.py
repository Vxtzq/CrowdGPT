"""The dashboard's current-task loss restarts when a native backend retries a task."""
import re
import shutil
import subprocess
import unittest
from pathlib import Path

HTML = (Path(__file__).resolve().parents[3] / "client.html").read_text(encoding="utf-8")


def _helper():
    match = re.search(r"^function pushLossPoint\(step,loss\)\{.*?^\}$", HTML, re.M | re.S)
    assert match, "pushLossPoint not found in client.html"
    return match.group()


_SCENARIO = r"""
const assert = require('node:assert/strict');
const S = {loss: []};
pushLossPoint(1, 3.0);
pushLossPoint(2, 2.5);
assert.deepEqual(S.loss, [[1, 3.0], [2, 2.5]]);
pushLossPoint(2, 2.7);
assert.deepEqual(S.loss, [[1, 3.0], [2, 2.7]]);
pushLossPoint(1, 3.2);
assert.deepEqual(S.loss, [[1, 3.2]]);
pushLossPoint(2, 4.0);
assert.deepEqual(S.loss, [[1, 3.2], [2, 4.0]]);
pushLossPoint(1, 0);
assert.deepEqual(S.loss, [[1, 3.2], [2, 4.0]]);
"""


@unittest.skipUnless(shutil.which("node"), "node not installed")
class LiveLossReset(unittest.TestCase):
    def test_retry_resets_the_live_loss_series(self):
        src = _helper() + "\n" + _SCENARIO
        result = subprocess.run(["node", "-"], input=src, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_status_restarts_clear_the_live_loss(self):
        match = re.search(r"if\(ev==='status'\)\{.*?;return\}", HTML)
        self.assertIsNotNone(match)
        for status in ("waiting", "downloading", "preparing", "idle"):
            self.assertIn(f"data==='{status}'", match.group(0))


if __name__ == "__main__":
    unittest.main()
