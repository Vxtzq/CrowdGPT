"""Api.emit fans each event out to every registered sink (desktop window today, browsers later).

Reuses the stubbed client import from test_coordinator_rejected: no torch, no GUI, no network.

    python -m unittest discover -s tests -v
"""
import json
import threading
import unittest
from unittest import mock

from support.stub_client import client


class _Sink:
    def __init__(self): self.got = []
    def send(self, ev, data): self.got.append((ev, data))


def _bare_api():
    api = client.jsapi.Api.__new__(client.jsapi.Api)  # skip __init__: no backend probing, no files
    api._lp = 0.0
    return api


class EmitFanOut(unittest.TestCase):
    def setUp(self):
        self.api = _bare_api()
        p = mock.patch("builtins.print"); p.start(); self.addCleanup(p.stop)

    def test_every_sink_gets_sanitized_event(self):
        a, b = _Sink(), _Sink()
        self.api._add_sink(a); self.api._add_sink(b)
        self.api.emit("status", {"loss": float("nan"), 3: (1, 2)})
        expected = [("status", {"loss": 0.0, "3": [1, 2]})]
        self.assertEqual(a.got, expected)
        self.assertEqual(b.got, expected)

    def test_zero_sinks_is_a_noop(self):
        with mock.patch("builtins.print") as p:
            self.api.emit("log", "hello")  # must not raise, must not print
        p.assert_not_called()

    def test_failing_sink_does_not_starve_the_others(self):
        bad, good = mock.Mock(), _Sink()
        bad.send.side_effect = RuntimeError("boom")
        self.api._add_sink(bad); self.api._add_sink(good)
        self.api.emit("log", "x")
        self.assertEqual(good.got, [("log", "x")])

    def test_stats_throttle_still_applies(self):
        s = _Sink(); self.api._add_sink(s)
        with mock.patch.object(client.time, "time", side_effect=[100.0, 100.05, 100.2]):
            for i in range(3): self.api.emit("stats", {"i": i})
        self.assertEqual([d["i"] for _, d in s.got], [0, 2])

    def test_preview_loss_throttle_still_applies(self):
        s = _Sink(); self.api._add_sink(s)
        with mock.patch.object(client.time, "time", side_effect=[100.0, 100.3, 100.5]):
            for i in range(3): self.api.emit("preview_loss", i)
        self.assertEqual([d for _, d in s.got], [0, 2])


class PywebviewSinkPump(unittest.TestCase):
    def test_waits_for_ready_then_evaluates_same_script(self):
        window, ready, done = mock.Mock(), threading.Event(), threading.Event()
        window.evaluate_js.side_effect = lambda s: done.set()
        sink = client.event_sink.PywebviewSink(window, ready)
        sink.send("status", {"a": 1})
        self.assertFalse(done.wait(0.3), "pump must wait for the page to load")
        ready.set()
        self.assertTrue(done.wait(2.0))
        window.evaluate_js.assert_called_once_with(
            f'window.handleEvent({json.dumps("status")}, {json.dumps({"a": 1})});')

    def test_reuses_single_worker_thread_across_normal_and_failing_events(self):
        seen_threads = []
        window, ready = mock.Mock(), threading.Event()

        def eval_js(script):
            seen_threads.append(threading.get_ident())
            if script == "boom":
                raise RuntimeError("transient")

        window.evaluate_js.side_effect = eval_js
        sink = client.event_sink.PywebviewSink(window, ready)
        try:
            self.assertTrue(sink._eval("a()", timeout=1.0))
            self.assertFalse(sink._eval("boom", timeout=1.0))
            self.assertTrue(sink._eval("b()", timeout=1.0))
            self.assertEqual(len(seen_threads), 3)
            self.assertEqual(len(set(seen_threads)), 1, "expected one persistent ui-eval worker thread")
        finally:
            if sink._worker is not None:
                sink._worker.retire()
                sink._worker.thread.join(timeout=1.0)

    def test_timeout_retires_stuck_worker_spawns_replacement_and_caps_at_four(self):
        release = threading.Event()
        window, ready = mock.Mock(), threading.Event()

        def eval_js(script):
            if script.startswith("hang"):
                release.wait(5.0)

        window.evaluate_js.side_effect = eval_js
        sink = client.event_sink.PywebviewSink(window, ready)
        try:
            self.assertFalse(sink._eval("hang1", timeout=0.05))
            self.assertEqual(len(sink._stuck), 1)
            stuck_first = sink._stuck[0]
            # Replacement worker handles normal events while the retired one is still wedged.
            self.assertTrue(sink._eval("ok()", timeout=1.0))
            self.assertNotEqual(sink._worker.thread.ident, stuck_first.ident)
            # Three more hangs hit the cap of 4; a 5th event is dropped without calling evaluate_js.
            for i in (2, 3, 4):
                self.assertFalse(sink._eval(f"hang{i}", timeout=0.05))
            self.assertFalse(sink._eval("dropped()", timeout=0.05))
        finally:
            release.set()
            for th in list(sink._stuck):
                th.join(timeout=2.0)
            if sink._worker is not None:
                sink._worker.retire()
                sink._worker.thread.join(timeout=2.0)
        self.assertNotIn(mock.call("dropped()"), window.evaluate_js.call_args_list)
        self.assertFalse(any(th.is_alive() for th in sink._stuck), "retired workers should exit once unblocked")


if __name__ == "__main__":
    unittest.main()
