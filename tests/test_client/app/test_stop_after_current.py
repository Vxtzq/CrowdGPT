"""Stop after current task: the current round finishes and uploads, then training stops.

The deferred flag must never set the immediate stop event (that would abort the round mid-task
and discard its delta). It is honored before a task is claimed and between rounds, and toggling
it off again before the round ends cancels the stop.

    python -m unittest discover -s tests -p test_stop_after_current.py -v
"""

import argparse
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import SERVER, _Events, _fast_sleep, _FastEvent, _response, client

ROUNDS_SAFETY = 3


class StopAfterCurrentApi(unittest.TestCase):
    def setUp(self):
        api = self.api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = self.events = _Events()
        api.stop_event = threading.Event()
        api.stop_after_current_event = threading.Event()
        api.auth_token = "tok"
        api.server_url = SERVER
        api.selected_backend = "cuda"
        api.vram_gb = 0.0
        api._hw_changed = False
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        api._backend_file = Path(tmp) / "selected_backend.json"
        api._vram_file = Path(tmp) / "selected_vram.json"
        api.thread = mock.MagicMock()
        api.thread.is_alive.return_value = True  # a run is in progress
        api.get_backends = mock.MagicMock()
        api._check_updates_between_rounds = mock.MagicMock()
        self.patched = {}
        for p in (
            mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT, _gpu_preflight=mock.DEFAULT),
            mock.patch.multiple(client.vram_budget, apply_vram_override=mock.DEFAULT),
            mock.patch.multiple(client.tokenizer, start_tokenizer_loader=mock.DEFAULT),
            mock.patch.multiple(client.storage, _GPU_PIN=None),
        ):
            self.patched.update(p.start())
            self.addCleanup(p.stop)
        self.patched["_gpu_preflight"].return_value = True
        p = mock.patch.object(client.time, "sleep", side_effect=_fast_sleep(api.stop_event))
        p.start()
        self.addCleanup(p.stop)

    def _run(self, round_fn):
        with mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=round_fn):
            self.api._rs()

    def test_flag_set_mid_round_finishes_round_then_stops(self):
        outcome = []

        def round_fn(srv, tok, se, emit, **_kw):
            if not outcome:
                self.api.stop_after_current()
            outcome.append("submitted" if not se.is_set() else "discarded")
            if len(outcome) >= ROUNDS_SAFETY:
                se.set()  # safety: a regression fails instead of hanging

        self._run(round_fn)
        self.assertEqual(outcome, ["submitted"])
        self.assertFalse(self.api.stop_event.is_set())  # the deferred flag never aborts the round
        self.assertIn(("stop_after_current", {"pending": True}), self.events.items)
        self.assertIn(("status", "idle"), self.events.items)
        self.assertTrue(any("Stopping after the current task" in line for line in self.events.logs()))

    def test_toggle_off_mid_round_keeps_training(self):
        rounds = []

        def round_fn(srv, tok, se, emit, **_kw):
            rounds.append(1)
            if len(rounds) == 1:
                self.api.stop_after_current()
                self.api.stop_after_current()  # cancel again before the round ends
            if len(rounds) >= ROUNDS_SAFETY:
                se.set()

        self._run(round_fn)
        self.assertEqual(len(rounds), ROUNDS_SAFETY)
        self.assertIn(("stop_after_current", {"pending": True}), self.events.items)
        self.assertIn(("stop_after_current", {"pending": False}), self.events.items)

    def test_flag_preset_stops_before_first_round(self):
        self.api.stop_after_current_event.set()
        calls = []
        self._run(lambda *a, **k: calls.append(1))
        self.assertEqual(calls, [])
        self.assertTrue(any("Stopping as requested" in line for line in self.events.logs()))

    def test_flag_set_during_preflight_stops_before_round(self):
        def preflight(*_a, **_k):
            self.api.stop_after_current_event.set()
            return True

        self.patched["_gpu_preflight"].side_effect = preflight
        calls = []
        self._run(lambda *a, **k: calls.append(1))
        self.assertEqual(calls, [])

    def test_stop_after_current_with_no_run_is_noop(self):
        self.api.thread = None
        self.api.stop_after_current()
        self.assertFalse(self.api.stop_after_current_event.is_set())
        self.assertTrue(any("nothing is running" in line for line in self.events.logs()))
        self.assertNotIn(("stop_after_current", {"pending": True}), self.events.items)

    def test_failed_round_is_not_retried(self):
        rounds = []

        def round_fn(srv, tok, se, emit, **_kw):
            rounds.append(1)
            if len(rounds) == 1:
                self.api.stop_after_current()
            if len(rounds) >= ROUNDS_SAFETY:
                se.set()
            raise RuntimeError("boom")

        self._run(round_fn)
        self.assertEqual(len(rounds), 1)


class PreClaimWaits(unittest.TestCase):
    """The flag stops the pre-claim waits without touching the task fetch after a claim."""

    def test_wait_for_round_returns_none_when_flag_set(self):
        sac = threading.Event()
        sac.set()
        with mock.patch.object(client.transport, "_get_with_failover") as get, mock.patch.object(client.time, "sleep"):
            self.assertIsNone(
                client.round_wait.wait_for_round(SERVER, {}, threading.Event(), _Events(), stop_after=sac)
            )
        get.assert_not_called()

    def test_fetch_task_metadata_returns_none_when_flag_set(self):
        sac = threading.Event()
        sac.set()
        with mock.patch.object(client.transport, "_get_with_failover") as get, mock.patch.object(client.time, "sleep"):
            self.assertIsNone(
                client.task_fetch.fetch_task_metadata(SERVER, {}, threading.Event(), _Events(), stop_after=sac)
            )
        get.assert_not_called()


class HeadlessStopAfterCurrent(unittest.TestCase):
    def test_toggle_sets_clears_and_never_halts(self):
        control = client.run_control.HeadlessRunControl(None)
        control.toggle_stop_after_current()
        self.assertTrue(control.stop_after_current_event.is_set())
        self.assertFalse(control.halt_event.is_set())  # deferred: the round (and its upload) finish
        control.toggle_stop_after_current()
        self.assertFalse(control.stop_after_current_event.is_set())
        control.request_quit()
        control.toggle_stop_after_current()  # after quit: stays clear
        self.assertFalse(control.stop_after_current_event.is_set())

    def test_headless_stops_after_round_and_joins_upload_without_timeout(self):
        control = client.run_control.HeadlessRunControl(None)
        control.halt_event = _FastEvent()
        seen = []

        def round_fn(srv, tok, se, emit, **_kw):
            seen.append(_kw.get("stop_after"))
            control.toggle_stop_after_current()

        args = argparse.Namespace(
            password=None,
            token="tok",
            anon=False,
            user=None,
            server=SERVER,
            backend="cpu",
            vram_gb=0.0,
            no_tokenizer=True,
            dry_run=False,
            rounds=0,
            no_update=True,
        )
        with (
            mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT, _gpu_preflight=mock.DEFAULT) as m,
            mock.patch.multiple(client.vram_budget, apply_vram_override=mock.DEFAULT),
            mock.patch.object(client.headless.signal, "signal"),
            mock.patch.object(client.upload, "_join_upload") as join,
            mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=round_fn),
        ):
            m["_gpu_preflight"].return_value = True
            rc = client.headless._run_headless(args, _Events(), control=control)
        self.assertEqual(rc, 0)
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0], control.stop_after_current_event)
        join.assert_called_once()
        self.assertIsNone(join.call_args.kwargs["timeout"])  # deferred stop: the upload drains fully


class WaitEscapeOnStop(unittest.TestCase):
    """A client parked in a coordinator wait (round aggregation, outage retries, pool
    matchmaking) must leave that wait at once when Stop is pressed, instead of sleeping
    through the fixed retry pause — the overlay Stop button is useless if the backend
    stays parked for the whole pause or forever."""

    def test_sleep_unless_stopped_wakes_immediately(self):
        se = threading.Event()
        woke = []
        t = threading.Thread(target=lambda: woke.append(client.heartbeat._sleep_unless_stopped(se, 30)))
        t.start()
        se.set()
        t.join(3)
        self.assertFalse(t.is_alive())
        self.assertEqual(woke, [True])

    def test_sleep_unless_stopped_sleeps_full_duration(self):
        sleeps = []
        with mock.patch.object(client.heartbeat.time, "sleep", side_effect=lambda s: sleeps.append(s)):
            self.assertFalse(client.heartbeat._sleep_unless_stopped(threading.Event(), 3))
        self.assertEqual(sleeps, [1, 1, 1])

    def _parked_until_stopped(self, fn, se):
        """Run fn(se) in a thread and give it a moment to reach its retry pause."""
        box = {}
        t = threading.Thread(target=lambda: box.setdefault("r", fn(se)))
        t.start()
        se.wait(0.2)
        return t, box

    def test_wait_for_round_stops_promptly_during_outage(self):
        se = threading.Event()
        with mock.patch.object(
            client.transport, "_get_with_failover", return_value=_response(502, {"detail": "bad gateway"})
        ):
            t, box = self._parked_until_stopped(
                lambda e: client.round_wait.wait_for_round(SERVER, {}, e, _Events()), se
            )
            se.set()
            t.join(3)
        self.assertFalse(t.is_alive(), "wait_for_round stayed parked after Stop")
        self.assertIsNone(box.get("r"))

    def test_fetch_task_metadata_stops_promptly_on_5xx(self):
        se = threading.Event()
        with mock.patch.object(
            client.transport, "_get_with_failover", return_value=_response(503, {"detail": "unavailable"})
        ):
            t, box = self._parked_until_stopped(
                lambda e: client.task_fetch.fetch_task_metadata(SERVER, {}, e, _Events()), se
            )
            se.set()
            t.join(3)
        self.assertFalse(t.is_alive(), "fetch_task_metadata stayed parked after Stop")
        self.assertIsNone(box.get("r"))

    def test_wait_for_upload_abandons_on_stop_but_not_otherwise(self):
        se = threading.Event()
        se.set()
        with (
            mock.patch.object(client.upload, "_upload_active", return_value=True),
            mock.patch.object(client.upload.time, "sleep"),
        ):
            self.assertFalse(client.upload._wait_for_upload(se))  # stopped: give up waiting at once
        active = iter([True, False])
        with (
            mock.patch.object(client.upload, "_upload_active", side_effect=lambda: next(active)),
            mock.patch.object(client.upload.time, "sleep"),
        ):
            self.assertTrue(client.upload._wait_for_upload(threading.Event()))


class StopAfterCurrentUiAndReplay(unittest.TestCase):
    def test_client_html_has_balanced_divs_and_unique_ids(self):
        import collections
        import re

        html = (Path(__file__).resolve().parents[3] / "client.html").read_text(encoding="utf-8")
        body = html.split("<script", 1)[0]
        opens = len(re.findall(r"<div\b", body, re.IGNORECASE))
        closes = len(re.findall(r"</div\s*>", body, re.IGNORECASE))
        self.assertEqual(opens, closes, f"Unbalanced <div> tags in client.html: {opens} opens vs {closes} closes")
        dups = {k: v for k, v in collections.Counter(re.findall(r'\bid="([^"]+)"', body)).items() if v > 1}
        self.assertEqual(dups, {}, f"Duplicate DOM IDs in client.html: {dups}")

    def test_waiting_overlay_has_its_own_stop_button(self):
        html = (Path(__file__).resolve().parents[3] / "client.html").read_text(encoding="utf-8")
        overlay = html[html.index('id="overlay"') : html.index('id="stop-confirm"')]
        self.assertIn('id="btn-overlay-stop"', overlay)  # inside the overlay, reachable while it covers the dashboard
        handler = html[html.index("getElementById('btn-overlay-stop').addEventListener('click'") :]
        handler = handler[: handler.index("});", handler.index("askStop()")) + 3]
        self.assertIn("askStop()", handler)  # same confirmation flow as the main Stop button

    def test_websink_stop_after_current_preserves_started_and_clears_on_stop(self):
        from crowdgpt.client.app import web_sink

        sink = web_sink.WebSink()
        sink._publish("started", '{"ev":"started","data":{}}', {})
        sink._publish("stop_after_current", '{"ev":"stop_after_current","data":{"pending":true}}', {"pending": True})
        backlog = "".join(sink.backlog())
        self.assertIn('"ev":"started"', backlog)
        self.assertIn('"ev":"stop_after_current"', backlog)
        sink._publish("stopped", '{"ev":"stopped","data":{}}', {})
        self.assertNotIn('"ev":"stop_after_current"', "".join(sink.backlog()))


if __name__ == "__main__":
    unittest.main()
