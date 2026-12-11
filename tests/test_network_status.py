"""The dashboard shows the run's epoch and active GPUs (#183), as the website's home page does.

The client reads them from the public status.json on Hugging Face, not from the coordinator. The page
part runs in node against element stubs, like test_update_policy_display.

    python -m unittest discover -s tests -p test_network_status.py -v
"""
import json
import re
import shutil
import subprocess
import threading
import unittest
from pathlib import Path
from unittest import mock

from test_coordinator_rejected import client

_TEMPLATE = (Path(__file__).resolve().parent.parent / "client.html").read_text(encoding="utf-8")


def _response(status=200, body=None):
    r = mock.MagicMock(status_code=status)
    if isinstance(body, Exception): r.json.side_effect = body
    else: r.json.return_value = body
    return r


class FetchNetworkStatus(unittest.TestCase):
    def fetch(self, response):
        get = mock.MagicMock(side_effect=response) if isinstance(response, Exception) else mock.MagicMock(return_value=response)
        with mock.patch.object(client.requests, "get", get):
            out = client._fetch_network_status()
        return out, get

    def test_reads_step_and_gpus(self):
        out, get = self.fetch(_response(body={"globalStep": 822, "activeGpus": 29, "totalTokens": 5}))
        self.assertEqual(out, {"step": 822, "gpus": 29})
        self.assertEqual(get.call_args.args[0], client.NETWORK_STATUS_URL)
        self.assertIn("timeout", get.call_args.kwargs)

    def test_status_comes_from_hugging_face(self):
        self.assertTrue(client.NETWORK_STATUS_URL.startswith(f"https://huggingface.co/{client.HF_MODEL_REPO_ID}/"))

    def test_anything_unexpected_gives_none(self):
        for response in (_response(404, {"globalStep": 1, "activeGpus": 1}),
                         _response(body=ValueError("not json")),
                         _response(body={"globalStep": 822}),
                         _response(body={"globalStep": "822", "activeGpus": 29}),
                         _response(body={"globalStep": 822, "activeGpus": True}),
                         _response(body={"globalStep": -1, "activeGpus": 29}),
                         _response(body=[822, 29]),
                         ConnectionError("offline")):
            with self.subTest(response=response):
                self.assertIsNone(self.fetch(response)[0])


class NetworkStatusPoller(unittest.TestCase):
    def setUp(self):
        self.api = client.Api.__new__(client.Api)
        self.events = []
        self.got = threading.Semaphore(0)
        def emit(ev, data):
            self.events.append((ev, data)); self.got.release()
        self.api.emit = emit

    def tearDown(self):
        stop = getattr(self.api, "_network_stop", None)
        if stop is not None: stop.set()

    def test_emits_now_and_after_each_interval_and_skips_failures(self):
        readings = iter([{"step": 1, "gpus": 3}, None, {"step": 2, "gpus": 4}])
        with mock.patch.object(client, "_fetch_network_status", side_effect=lambda: next(readings, None)):
            self.api.start_network_status(interval=0.01)
            for _ in range(2): self.assertTrue(self.got.acquire(timeout=5))
        self.assertEqual(self.events, [("network", {"step": 1, "gpus": 3}), ("network", {"step": 2, "gpus": 4})])

    def test_a_second_start_does_nothing(self):
        with mock.patch.object(client, "_fetch_network_status", return_value={"step": 1, "gpus": 1}) as fetch:
            self.api.start_network_status(interval=60)
            stop = self.api._network_stop
            self.api.start_network_status(interval=60)
            self.assertTrue(self.got.acquire(timeout=5))
            self.assertIs(self.api._network_stop, stop)
            self.assertFalse(self.got.acquire(timeout=0.2))
        self.assertEqual(fetch.call_count, 1)


def _line(prefix):
    lines = [l for l in _TEMPLATE.splitlines() if l.startswith(prefix)]
    assert len(lines) == 1, (prefix, len(lines))
    return lines[0]


def _block(prefix, end):
    m = re.search(rf"^{re.escape(prefix)}.*?^{re.escape(end)}$", _TEMPLATE, re.M | re.S)
    assert m, prefix
    return m.group()


class Translations(unittest.TestCase):
    def test_every_language_has_the_line_with_both_numbers(self):
        i18n = _TEMPLATE[_TEMPLATE.index("const I18N={"):_TEMPLATE.index("\nlet lang=")]
        langs = re.findall(r"^\s*([a-z]{2}):\{", i18n, re.M)
        lines = re.findall(r'net_status:"([^"]*)"', i18n)
        self.assertEqual(len(lines), len(langs))
        for s in lines:
            self.assertIn("{step}", s); self.assertIn("{gpus}", s)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class DashboardLine(unittest.TestCase):
    def test_network_event_fills_the_line_and_follows_the_language(self):
        src = "\n".join([
            _TEMPLATE[_TEMPLATE.index("const I18N={"):_TEMPLATE.index("\nlet lang=")],
            "let lang='en';",
            _line("function t(k)"),
            _block("function renderNet() {", "}"),
            _block("window.handleEvent=function(ev,data){", "};"),
        ])
        script = r"""
const assert = require('node:assert/strict');
const line = {textContent: 'x', hidden: true};
const document = {getElementById: id => id === 'dash-net' ? line : null};
window.handleEvent('network', {step: 822, gpus: 29});
assert.equal(line.hidden, false);
assert.equal(line.textContent, 'Epoch ' + (822).toLocaleString() + ' · 29 GPUs active');
lang = 'fr'; renderNet();
assert.equal(line.textContent, 'Époque ' + (822).toLocaleString() + ' · 29 GPU actifs');
window.handleEvent('network', {step: 'n/a'});
assert.equal(line.hidden, true);
assert.equal(line.textContent, '');
"""
        result = subprocess.run(["node", "-e", "const window = {};\n" + src + "\n" + script],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_a_language_change_redraws_the_line(self):
        self.assertIn("renderNet()", _line("function applyT()"))


if __name__ == "__main__":
    unittest.main()
