"""The dashboard leaderboard marks power users with the site's shield."""
import re
import shutil
import subprocess
import unittest
from pathlib import Path

HTML = (Path(__file__).resolve().parents[3] / "client.html").read_text(encoding="utf-8")


def _board_table():
    match = re.search(r"^function boardTable\(b,nCol,avg\)\{.*?^\}$", HTML, re.M | re.S)
    assert match, "boardTable not found in client.html"
    return match.group()


_SCENARIO = r"""
const assert = require('node:assert/strict');
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const compact = n => String(n);
const fmt = n => String(n);
const rate = v => String(v);
const personalEmpty = w => '';
const table = boardTable({rows: [
  {r: 1, name: 'Alice', tokens: 10, n: 2, me: false, power: true},
  {r: 2, name: 'Bob', tokens: 5, n: 1, me: false, power: false},
  {r: 3, name: '<me>', tokens: 4, n: 1, me: true, power: true},
], me: null, of: 3}, 'Tasks', false);
assert.equal((table.match(/class="shield"/g) || []).length, 2);
assert.match(table, />Alice<svg class="shield"/);
assert.match(table, />Bob<\/td>/);
assert.match(table, />You<svg class="shield"/);
assert(table.includes('viewBox="0 0 24 24"'));
assert(table.includes('aria-label="Power user"'));
assert(table.includes('M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'));
"""


class LeaderboardShieldStyle(unittest.TestCase):
    def test_css_matches_the_site_shield(self):
        self.assertIn(
            ".shield{width:17px;height:17px;margin-inline-start:8px;vertical-align:-2.5px;"
            "fill:none;stroke:var(--dz-shield-stroke);stroke-width:2.2;"
            "stroke-linecap:round;stroke-linejoin:round}",
            HTML,
        )
        self.assertIn(":root{--dz-shield-stroke:#008600}", HTML)
        self.assertIn("body.dark{--dz-shield-stroke:#2e9e4a}", HTML)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class LeaderboardShieldRendering(unittest.TestCase):
    def test_only_power_users_get_the_shield(self):
        result = subprocess.run(
            ["node", "-"], input=_board_table() + "\n" + _SCENARIO,
            capture_output=True, text=True, encoding="utf-8", timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
