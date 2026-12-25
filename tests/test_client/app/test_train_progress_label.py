"""The training bar's percentage moves outside the green fill when the fill is too narrow."""
import re
import shutil
import subprocess
import unittest
from pathlib import Path

HTML = (Path(__file__).resolve().parents[3] / "client.html").read_text(encoding="utf-8")


def _upd_train():
    match = re.search(r"^function updTrain\(\)\{.*?^\}$", HTML, re.M | re.S)
    assert match, "updTrain not found in client.html"
    return match.group()


def _fmt_time_left():
    match = re.search(r"^const fmtTimeLeft=.*$", HTML, re.M)
    assert match, "fmtTimeLeft not found in client.html"
    return match.group()


_STUBS = r"""
const assert = require('node:assert/strict');
const els = {};
function element(id) {
    const classes = new Set();
    return {id, textContent: '', style: {}, offsetWidth: 0, clientWidth: 0,
            classList: {toggle(c, on) { if (on) classes.add(c); else classes.delete(c); return on; },
                        contains: c => classes.has(c)}};
}
function $(id) { return els[id] ||= element(id); }
const fmt = n => String(n);
const plural = (n, w) => fmt(n) + ' ' + w + (n === 1 ? '' : 's');
let S = {status: 'training', stats: {step: 0, target: 1000, loss: 1.2, time_left: 33}};
const bar = $('dz-p-tr'); bar.firstElementChild = element('fill'); bar.clientWidth = 320;
const pe = $('dz-tr-pct'); pe.offsetWidth = 36;
const le = $('dz-tr-left'); le.offsetWidth = 70;
function render(step, target, width, time = 33, leftWidth = 70) {
    S.stats.step = step; S.stats.target = target; S.stats.time_left = time;
    bar.clientWidth = width; le.offsetWidth = leftWidth; updTrain();
}
"""

_SCENARIO = r"""
render(100, 1000, 320);
assert.equal(pe.textContent, '10%');
assert.equal(pe.style.left, '10%');
assert(pe.classList.contains('out'), '10% on a 320px bar should be outside the fill');
assert.equal(le.style.visibility, 'visible');

render(200, 1000, 320);
assert(!pe.classList.contains('out'), '20% on a 320px bar fits inside');

render(150, 1000, 200);
assert(pe.classList.contains('out'), '15% on a 200px bar is too narrow for the label');

render(0, 1000, 320);
assert(pe.classList.contains('out'));

render(900, 1000, 320);
assert(!pe.classList.contains('out'));
assert.equal(le.style.visibility, 'visible');
assert(le.classList.contains('on-left'), 'time left moves left when the fill reaches the right');
assert(le.classList.contains('on-fill'));

render(500, 1000, 320, 0.5, 73);
assert.equal(le.textContent, '<1 min left');
assert.equal(le.style.visibility, 'visible');
assert.equal(fmtTimeLeft(33), '33 min left');
assert.equal(fmtTimeLeft(33, true), '33 minutes left');
assert.equal(fmtTimeLeft(0.4, true), '<1 min left');

render(500, 1000, 80, 0.5, 73);
assert.equal(le.style.visibility, 'hidden');
"""


@unittest.skipUnless(shutil.which("node"), "node not installed")
class TrainProgressLabel(unittest.TestCase):
    def test_percentage_is_placed_where_it_fits(self):
        src = _STUBS + _fmt_time_left() + "\n" + _upd_train() + "\n" + _SCENARIO
        result = subprocess.run(["node", "-"], input=src, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
