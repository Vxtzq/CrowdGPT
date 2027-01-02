"""What a terminal run (plain logs or the dashboard) learns about updates.

  - an `update_available` event is logged, with the text of the start-up line, by the plain-log emit and by the
    dashboard's event handler;
  - HTTP 426 in a round: 'auto' installs and restarts (the between-rounds path), 'ask' says how to update, and
    `--no-update` does neither; the run still ends with exit code 7, which has a message.

    python -m unittest discover -s tests -p test_headless_updates.py -v
"""
import argparse
import logging
import threading
import types
import unittest
from collections import deque
from unittest import mock

from support.stub_client import client

REL = ("9.9", "a" * 64, "b" * 64)
EVENT = {"version": "9.9", "current": "1.0", "url": "u"}


class _Capture(logging.Handler):
    def __init__(self): super().__init__(logging.DEBUG); self.records = []
    def emit(self, record): self.records.append(record)


class Notice(unittest.TestCase):
    def setUp(self):
        self.cap = _Capture(); log = client.headless.log
        log.addHandler(self.cap); self.addCleanup(log.removeHandler, self.cap)
        self.old = log.level; log.setLevel(logging.DEBUG); self.addCleanup(log.setLevel, self.old)

    def _start_text(self, dev):
        with mock.patch.object(client.update_policy, "_update_mode", lambda: "ask"), \
             mock.patch.object(client.update_policy, "_UPDATE_PROMPTED", set()), \
             mock.patch.object(client.update_policy, "_dev_mode", lambda: dev), \
             mock.patch.object(client, "_fetch_remote_version", lambda: REL):
            client.update_policy._check_at_start()
        return [r.getMessage() for r in self.cap.records if "available" in r.getMessage()][-1]

    def test_the_plain_log_says_how_to_install_with_the_text_of_the_start(self):
        for dev in (False, True):
            with self.subTest(dev=dev):
                self.cap.records.clear()
                start = self._start_text(dev)
                self.cap.records.clear()
                with mock.patch.object(client.update_policy, "_dev_mode", lambda: dev):
                    client.headless._headless_emit(False)("update_available", EVENT)
                (record,) = self.cap.records
                self.assertEqual((record.levelno, record.getMessage()), (logging.WARNING, start))
                self.assertIn("CROWDGPT_UPDATE_POLICY=auto" if not dev else "--repair", start)

    def test_the_dashboard_logs_it_too(self):
        class Dash(client.tui_events.DashboardEvents): pass
        d = Dash(); d._lock = threading.RLock(); d._logs = deque()
        d.handle_event("update_available", EVENT)
        (_t, level, text), = d._logs
        self.assertEqual((level, text), ("WARNING", client.update_policy._available_text("9.9")))

    def test_ask_between_rounds_reaches_the_plain_log(self):
        with mock.patch.object(client.update_policy, "_update_mode", lambda: "ask"), \
             mock.patch.object(client.update_policy, "_UPDATE_PROMPTED", set()), \
             mock.patch.object(client, "_fetch_remote_version", lambda: REL):
            client.update_policy._check_updates_between_rounds(client.headless._headless_emit(False), lambda: False)
        self.assertTrue(any("version 9.9 is available" in r.getMessage() for r in self.cap.records))


class Refused426(unittest.TestCase):
    def _run(self, mode="auto", no_update=False, status=426):
        calls = []
        args = argparse.Namespace(password=None, token="t", anon=False, user=None, backend="cpu", vram_gb=None, no_tokenizer=True,
                                  dry_run=False, rounds=0, no_update=no_update, server="http://x", debug=False)
        bs = client.backend_setup
        with mock.patch.object(bs, "_do_backend_setup", lambda *a: None), mock.patch.object(bs, "_gpu_preflight", lambda *a: True), \
             mock.patch.object(client.vram_budget, "apply_vram_override", lambda *a: None), \
             mock.patch.object(client.headless, "_install_stop_signal_handlers", lambda *a: None), \
             mock.patch.object(client.upload, "_join_upload", lambda *a, **k: calls.append("join")), \
             mock.patch.object(client.rounds, "run_single_round_wrapper",
                               mock.Mock(side_effect=client.errors.CoordinatorRejected(f"HTTP {status}", status=status))), \
             mock.patch.object(client.update_policy, "_update_mode", lambda: mode), \
             mock.patch.object(client.update_policy, "_UPDATE_PROMPTED", set()), \
             mock.patch.object(client, "_newer_release", lambda: calls.append("newer") or ("9.9", ("c", "h", (b"m", "s")))), \
             mock.patch.object(client, "_fetch_remote_version", lambda: calls.append("fetch") or REL), \
             mock.patch.object(client, "_apply_update", lambda files: calls.append("apply") or True), \
             mock.patch.object(client, "_restart_self", lambda resume_training=False: calls.append(("restart", resume_training))), \
             mock.patch.object(client.upload, "_upload_active", lambda: False), \
             mock.patch.object(client.update_policy, "time", types.SimpleNamespace(sleep=lambda s: None)), \
             self.assertLogs("client", level="INFO") as logs:
            rc = client.headless._run_headless(args, client.headless._headless_emit(False))
        return rc, calls, [r.getMessage() for r in logs.records]

    def test_auto_installs_and_restarts_then_ends_with_7(self):
        rc, calls, _ = self._run("auto")
        self.assertEqual(rc, 7)
        self.assertEqual([c for c in calls if c != "join"], ["newer", "apply", ("restart", True)])

    def test_ask_says_how_to_update_even_when_it_was_said_before(self):
        rc, calls, logs = self._run("ask")
        self.assertEqual(rc, 7); self.assertNotIn("apply", calls)
        self.assertTrue(any("version 9.9 is available" in l for l in logs), logs)

    def test_no_update_does_nothing(self):
        rc, calls, _ = self._run("auto", no_update=True)
        self.assertEqual((rc, calls), (7, ["join"]))

    def test_off_does_nothing(self):
        rc, calls, _ = self._run("off")
        self.assertEqual((rc, calls), (7, ["join"]))

    def test_a_403_is_no_reason_to_update(self):
        rc, calls, _ = self._run("auto", status=403)
        self.assertEqual((rc, calls), (7, ["join"]))

    def test_exit_7_has_a_message(self):
        self.assertIn("426", client.tui._HEADLESS_EXIT_MESSAGES[7])


class RustEngineSessionEnd(unittest.TestCase):
    """A burn/rs/v2 engine runs every task in one process: the update check runs when it ends."""

    def _headless(self, rc=6, no_update=False, rounds=0, stopped=False):
        calls = []
        args = argparse.Namespace(password=None, token="t", anon=False, user=None, backend="v2-cuda", vram_gb=0.0,
                                  no_tokenizer=True, dry_run=False, rounds=rounds, no_update=no_update,
                                  server="http://x", debug=False)
        control = types.SimpleNamespace(halt_event=threading.Event(), stop_after_current_event=threading.Event())
        if stopped: control.halt_event.set()
        with mock.patch.object(client.backend_setup, "_do_backend_setup", lambda *a: None), \
             mock.patch.object(client.headless, "_install_stop_signal_handlers", lambda *a: None), \
             mock.patch.object(client.headless.burn_backend, "run_session", lambda *a, **k: rc), \
             mock.patch.object(client.update_policy, "_on_update_required", lambda emit, stop: calls.append(stop())):
            out = client.headless._run_headless(args, lambda *a: None, control=control)
        return out, calls

    def test_headless_checks_for_an_update_when_the_engine_ends(self):
        self.assertEqual(self._headless(rc=6), (6, [False]))

    def test_headless_skips_the_check_when_stopped_off_or_at_the_round_cap(self):
        self.assertEqual(self._headless(rc=0, stopped=True), (0, []))
        self.assertEqual(self._headless(rc=6, no_update=True), (6, []))
        self.assertEqual(self._headless(rc=0, rounds=3), (0, []))
        self.assertEqual(self._headless(rc=2), (2, []))

    def _window(self, rc=6, max_rounds=0, stopped=False):
        events = []
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.selected_backend = "v2-cuda"; api.server_url = "http://x"; api.auth_token = "t"; api.username = "u"
        api.max_rounds = max_rounds; api.vram_gb = 0.0; api.no_update = False
        api.stop_event = threading.Event(); api.stop_after_current_event = threading.Event()
        if stopped: api.stop_event.set()
        api.emit = lambda ev, data=None: events.append((ev, data))
        api._check_updates_between_rounds = lambda: events.append(("check", None))
        with mock.patch.object(client.api_training.burn_backend, "run_session", lambda *a, **k: rc), \
             mock.patch.object(client.api_training.burn_backend, "engine_name", lambda b: "v2"):
            api._run_burn_session()
        return [ev for ev, _ in events if ev in ("check", "status")]

    def test_window_checks_before_going_idle(self):
        self.assertEqual(self._window(rc=6), ["status", "check", "status"])

    def test_window_skips_the_check_when_stopped_or_at_the_round_cap(self):
        self.assertNotIn("check", self._window(rc=0, stopped=True))
        self.assertNotIn("check", self._window(rc=0, max_rounds=3))


class EarlyExitUploadDrain(unittest.TestCase):
    """Headless early exits inside the round loop must still drain an in-flight upload."""

    def _run_early_exit(self, round_exc, *, setup_side_effect=None, low_vram_ok=False):
        joins = []
        args = argparse.Namespace(
            password=None, token="t", anon=False, user=None, backend="cpu",
            vram_gb=None, no_tokenizer=True, dry_run=False, rounds=0,
            no_update=True, server="http://x", debug=False,
        )
        bs = client.backend_setup
        setup_fn = setup_side_effect if setup_side_effect is not None else (lambda *a: None)
        with mock.patch.object(bs, "_do_backend_setup", side_effect=setup_fn), \
             mock.patch.object(bs, "_gpu_preflight", lambda *a: True), \
             mock.patch.object(client.vram_budget, "apply_vram_override", lambda *a: None), \
             mock.patch.object(client.headless, "_install_stop_signal_handlers", lambda *a: None), \
             mock.patch.object(client.low_vram, "_low_vram_fallback_ok", lambda: low_vram_ok), \
             mock.patch.object(client.upload, "_join_upload", lambda se=None, timeout=None: joins.append(timeout)), \
             mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=round_exc):
            rc = client.headless._run_headless(args, lambda *a: None)
        return rc, joins

    def test_auth_rejected_drains_upload(self):
        rc, joins = self._run_early_exit(client.errors.AuthRejected("expired"))
        self.assertEqual(rc, 2)
        self.assertEqual(joins, [None])

    def test_arch_incompatible_drains_upload(self):
        rc, joins = self._run_early_exit(client.errors.ArchIncompatible("mismatch"))
        self.assertEqual(rc, 6)
        self.assertEqual(joins, [None])

    def test_low_vram_fallback_setup_failure_drains_upload(self):
        calls = []

        def setup(*_a):
            calls.append(1)
            if len(calls) > 1:
                raise RuntimeError("fallback setup failed")

        rc, joins = self._run_early_exit(
            client.errors.CohortMemoryAbort("oom"),
            setup_side_effect=setup,
            low_vram_ok=True,
        )
        self.assertEqual(rc, 3)
        self.assertEqual(joins, [None])


if __name__ == "__main__":
    unittest.main()
