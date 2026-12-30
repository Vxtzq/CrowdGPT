"""Unit tests for the shared GUI / headless round-loop engine (`session_loop`).

    python -m unittest tests/test_client/app/test_session_loop.py -v
"""
import argparse
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from support.stub_client import SERVER, _Events, _fast_sleep, client  # noqa: E402

sl = client.session_loop


class RetryWaitSeconds(unittest.TestCase):
    def test_exponential_backoff_progression_and_cap(self):
        expected = {
            -1: 10,
            0: 10,
            1: 10,
            2: 20,
            3: 40,
            4: 80,
            5: 160,
            6: 300,
            7: 300,
            12: 300,
        }
        for fails, want in expected.items():
            with self.subTest(fails=fails):
                self.assertEqual(sl.retry_wait_seconds(fails), want)


class WaitInterruptible(unittest.TestCase):
    def test_wakes_promptly_when_stop_event_is_set(self):
        stop = threading.Event()
        sac = threading.Event()
        woke = []
        started = time.monotonic()

        t = threading.Thread(target=lambda: woke.append(sl.wait_interruptible(30, stop, sac)), daemon=True)
        t.start()
        time.sleep(0.05)
        stop.set()
        t.join(5.0)
        elapsed = time.monotonic() - started
        self.assertFalse(t.is_alive(), "wait_interruptible did not wake on stop_event")
        self.assertEqual(woke, [True])
        self.assertLess(elapsed, 4.0)

    def test_wakes_promptly_when_stop_after_current_is_set(self):
        stop = threading.Event()
        sac = threading.Event()
        woke = []
        started = time.monotonic()

        t = threading.Thread(target=lambda: woke.append(sl.wait_interruptible(30, stop, sac)), daemon=True)
        t.start()
        time.sleep(0.05)
        sac.set()
        t.join(5.0)
        elapsed = time.monotonic() - started
        self.assertFalse(t.is_alive(), "wait_interruptible did not wake on stop_after")
        self.assertEqual(woke, [True])
        self.assertLess(elapsed, 4.0)

    def test_zero_seconds_returns_immediately(self):
        self.assertFalse(sl.wait_interruptible(0, threading.Event(), threading.Event()))

    def test_custom_sleep_stops_mid_wait_on_event(self):
        stop = threading.Event()
        ticks = []

        def _sleep(sec):
            ticks.append(sec)
            if len(ticks) == 2:
                stop.set()

        self.assertTrue(sl.wait_interruptible(10, stop, sleep=_sleep))
        self.assertEqual(ticks, [1, 1])

    def test_honors_patched_time_sleep_without_import_time_identity(self):
        sleeps = []
        stop = mock.MagicMock()
        stop.is_set.return_value = False
        fake_time = types.SimpleNamespace(sleep=lambda s: sleeps.append(s))
        with mock.patch.object(sl, "time", fake_time):
            self.assertFalse(sl.wait_interruptible(3, stop))
        self.assertEqual(sleeps, [1, 1, 1])
        stop.wait.assert_not_called()

    def test_polling_step_is_1s_without_stop_after_and_025s_with_stop_after(self):
        waits_plain = []
        ev_plain = mock.MagicMock()
        ev_plain.is_set.return_value = False
        ev_plain.wait.side_effect = lambda s: waits_plain.append(s) or False
        self.assertFalse(sl.wait_interruptible(2, ev_plain, stop_after=None))
        self.assertEqual(waits_plain, [1.0, 1.0])

        waits_sac = []
        ev_sac = mock.MagicMock()
        ev_sac.is_set.return_value = False
        ev_sac.wait.side_effect = lambda s: waits_sac.append(s) or False
        self.assertFalse(sl.wait_interruptible(1, ev_sac, stop_after=threading.Event()))
        self.assertEqual(waits_sac, [0.25, 0.25, 0.25, 0.25])


def _headless_args(**overrides):
    base = dict(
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
    base.update(overrides)
    return argparse.Namespace(**base)


class _GuiHarnessMixin:
    def _make_gui(self):
        tmp = Path(tempfile.mkdtemp(prefix="crowdgpt-sl-gui-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        token_file = tmp / "auth_token.json"
        token_file.write_text('{"token": "tok"}')
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        events = _Events()
        api.emit = events
        api.stop_event = threading.Event()
        api.stop_after_current_event = threading.Event()
        api.auth_token = "tok"
        api.server_url = SERVER
        api.selected_backend = "cuda"
        api.vram_gb = 0.0
        api.no_tokenizer = True
        api.max_rounds = 0
        api.thread = None
        api._hw_changed = False
        api._vram_file = tmp / "selected_vram.json"
        api._check_updates_between_rounds = mock.MagicMock()
        patched = {}
        for p in (
            mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT, _gpu_preflight=mock.DEFAULT),
            mock.patch.multiple(client.vram_budget, apply_vram_override=mock.DEFAULT),
            mock.patch.multiple(client.storage, AUTH_TOKEN_FILE=token_file),
        ):
            patched.update(p.start())
            self.addCleanup(p.stop)
        patched["_gpu_preflight"].return_value = True
        sleep = _fast_sleep(api.stop_event)
        p = mock.patch.object(client.time, "sleep", side_effect=sleep)
        p.start()
        self.addCleanup(p.stop)
        return api, events, token_file, patched


class HeadlessBackoff(unittest.TestCase):
    def test_exponential_backoff_on_failures_resets_after_success(self):
        waits = []
        control = client.run_control.HeadlessRunControl(None)
        outcomes = [
            RuntimeError("fail 1"),
            RuntimeError("fail 2"),
            RuntimeError("fail 3"),
            None,                      # success resets backoff to 10s
            RuntimeError("fail 4"),    # starts back at 10s
            None,                      # final round stops via control.request_quit
        ]
        idx = [0]

        def round_fn(*_a, **_k):
            i = idx[0]
            idx[0] += 1
            if i == len(outcomes) - 1:
                control.request_quit(announce=False)
                return
            out = outcomes[i]
            if out is not None:
                raise out

        args = _headless_args(rounds=0)
        with mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT, _gpu_preflight=mock.MagicMock(return_value=True)), \
             mock.patch.object(client.vram_budget, "apply_vram_override"), \
             mock.patch.object(client.headless, "_install_stop_signal_handlers"), \
             mock.patch.object(client.upload, "_join_upload"), \
             mock.patch.object(sl, "wait_interruptible", side_effect=lambda s, *a, **k: waits.append(s) or False), \
             mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=round_fn):
            rc = client.headless._run_headless(args, _Events(), control=control)

        self.assertEqual(rc, 0)
        self.assertEqual(waits, [10, 20, 40, 10, 10])

    def test_retryable_cohort_aborts_skip_update_check_and_back_off(self):
        waits = []
        outcomes = [
            client.errors.CohortMemoryAbort("oom"),
            client.errors.CohortKernelAbort("k1"),
            None,
        ]
        idx = [0]

        def round_fn(*_a, **_k):
            out = outcomes[idx[0]]
            idx[0] += 1
            if out is not None:
                raise out

        args = _headless_args(rounds=1, no_update=False)
        with mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT, _gpu_preflight=mock.MagicMock(return_value=True)), \
             mock.patch.object(client.vram_budget, "apply_vram_override"), \
             mock.patch.object(client.headless, "_install_stop_signal_handlers"), \
             mock.patch.object(client.upload, "_join_upload"), \
             mock.patch.object(client.low_vram, "_low_vram_fallback_ok", return_value=True), \
             mock.patch.object(client.update_policy, "_check_updates_between_rounds") as upd, \
             mock.patch.object(sl, "wait_interruptible", side_effect=lambda s, *a, **k: waits.append(s) or False), \
             mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=round_fn):
            rc = client.headless._run_headless(args, _Events())

        self.assertEqual(rc, 0)
        self.assertEqual(idx[0], 3)
        self.assertEqual(waits, [10, 20])
        upd.assert_not_called()


class RetryableAbortsDoNotConsumeMaxRounds(_GuiHarnessMixin, unittest.TestCase):
    def test_gui_memory_abort_with_fallback_does_not_consume_max_rounds_and_advances_cycle(self):
        api, events, _tf, patched = self._make_gui()
        api.max_rounds = 1
        outcomes = [client.errors.CohortMemoryAbort("oom"), None]
        calls = []

        def round_fn(*_a, **_k):
            out = outcomes[len(calls)]
            calls.append(1)
            if out is not None:
                raise out

        with mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=round_fn), \
             mock.patch.object(client.low_vram, "_low_vram_fallback_ok", return_value=True):
            api._rs()

        self.assertEqual(len(calls), 2)
        self.assertEqual(api.vram_gb, client.low_vram.LOW_VRAM_GB)
        self.assertEqual(patched["_do_backend_setup"].call_count, 2)
        logs = events.logs()
        self.assertTrue(any("Starting Round Cycle #1" in l for l in logs), logs)
        self.assertTrue(any("Starting Round Cycle #2" in l for l in logs), logs)
        self.assertTrue(any("Reached 1 rounds." in l for l in logs), logs)
        api._check_updates_between_rounds.assert_not_called()

    def test_gui_kernel_abort_does_not_consume_max_rounds(self):
        api, events, _tf, patched = self._make_gui()
        api.max_rounds = 1
        outcomes = [client.errors.CohortKernelAbort("fla failed"), None]
        calls = []

        def round_fn(*_a, **_k):
            out = outcomes[len(calls)]
            calls.append(1)
            if out is not None:
                raise out

        with mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=round_fn):
            api._rs()

        self.assertEqual(len(calls), 2)
        self.assertEqual(patched["_do_backend_setup"].call_count, 2)
        logs = events.logs()
        self.assertTrue(any("fla failed" in l for l in logs), logs)
        self.assertTrue(any("Starting Round Cycle #2" in l for l in logs), logs)
        self.assertTrue(any("Reached 1 rounds." in l for l in logs), logs)
        api._check_updates_between_rounds.assert_not_called()

    def test_headless_memory_abort_and_kernel_abort_do_not_consume_max_rounds(self):
        outcomes = [
            client.errors.CohortMemoryAbort("oom"),
            client.errors.CohortKernelAbort("fla failed"),
            None,
        ]
        calls = []

        def round_fn(*_a, **_k):
            out = outcomes[len(calls)]
            calls.append(1)
            if out is not None:
                raise out

        args = _headless_args(rounds=1)
        events = _Events()
        with mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT, _gpu_preflight=mock.MagicMock(return_value=True)) as bs, \
             mock.patch.object(client.vram_budget, "apply_vram_override"), \
             mock.patch.object(client.headless, "_install_stop_signal_handlers"), \
             mock.patch.object(client.upload, "_join_upload"), \
             mock.patch.object(client.low_vram, "_low_vram_fallback_ok", return_value=True), \
             mock.patch.object(sl, "wait_interruptible", return_value=False), \
             mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=round_fn):
            rc = client.headless._run_headless(args, events)

        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 3)
        self.assertEqual(args.vram_gb, client.low_vram.LOW_VRAM_GB)
        self.assertEqual(bs["_do_backend_setup"].call_count, 2)
        self.assertTrue(any("Switching to the low-VRAM mode" in l for l in events.logs()))
        self.assertTrue(any("fla failed" in l for l in events.logs()))


class ConsistentExceptionAndStopBehavior(_GuiHarnessMixin, unittest.TestCase):
    def _run_headless_with_exc(self, exc, *, no_update=True, fallback_ok=False):
        events = _Events()
        joins = []
        args = _headless_args(rounds=0, no_update=no_update)
        with mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT, _gpu_preflight=mock.MagicMock(return_value=True)), \
             mock.patch.object(client.vram_budget, "apply_vram_override"), \
             mock.patch.object(client.headless, "_install_stop_signal_handlers"), \
             mock.patch.object(client.upload, "_join_upload", side_effect=lambda *a, **k: joins.append(1)), \
             mock.patch.object(client.low_vram, "_low_vram_fallback_ok", return_value=fallback_ok), \
             mock.patch.object(client.update_policy, "_on_update_required") as upd, \
             mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=exc):
            rc = client.headless._run_headless(args, events)
        return rc, events, joins, upd

    def test_auth_rejected_consistent_across_gui_and_headless(self):
        api, events, token_file, _p = self._make_gui()
        with mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=client.errors.AuthRejected("401")):
            api._rs()
        self.assertIsNone(api.auth_token)
        self.assertFalse(token_file.exists())
        self.assertIn(("status", "idle"), events.items)
        self.assertIn("logged_out", events.names())
        self.assertFalse(any("👋" in l for l in events.logs()))

        rc, _ev, joins, _upd = self._run_headless_with_exc(client.errors.AuthRejected("401"))
        self.assertEqual((rc, joins), (2, [1]))

    def test_coordinator_rejected_426_triggers_update_check(self):
        api, events, _tf, _p = self._make_gui()
        api._check_updates_between_rounds.side_effect = lambda: events("update_check")
        with mock.patch.object(client.rounds, "run_single_round_wrapper",
                               side_effect=client.errors.CoordinatorRejected("old", status=426)):
            api._rs()
        self.assertEqual(api._check_updates_between_rounds.call_count, 1)
        self.assertGreater(events.items.index(("status", "idle")), events.names().index("update_check"))

        rc, _ev, joins, upd = self._run_headless_with_exc(
            client.errors.CoordinatorRejected("old", status=426), no_update=False
        )
        self.assertEqual((rc, joins), (7, [1]))
        upd.assert_called_once()

    def test_coordinator_rejected_403_skips_update_check(self):
        api, events, _tf, _p = self._make_gui()
        with mock.patch.object(client.rounds, "run_single_round_wrapper",
                               side_effect=client.errors.CoordinatorRejected("blocked", status=403)):
            api._rs()
        api._check_updates_between_rounds.assert_not_called()
        self.assertIn(("status", "idle"), events.items)

        rc, _ev, joins, upd = self._run_headless_with_exc(
            client.errors.CoordinatorRejected("blocked", status=403), no_update=False
        )
        self.assertEqual((rc, joins), (7, [1]))
        upd.assert_not_called()

    def test_cohort_abort_and_arch_incompatible_consistent(self):
        for exc_cls, msg in (
            (client.errors.CohortAbort, "incompatible optimizer"),
            (client.errors.ArchIncompatible, "sm_61 unsupported"),
        ):
            with self.subTest(exc=exc_cls.__name__):
                api, events, _tf, _p = self._make_gui()
                with mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=exc_cls(msg)):
                    api._rs()
                self.assertIn(("status", "idle"), events.items)
                self.assertTrue(any(msg in l for l in events.logs()))
                self.assertFalse(any("👋" in l for l in events.logs()))

                rc, _ev, joins, _upd = self._run_headless_with_exc(exc_cls(msg))
                self.assertEqual((rc, joins), (6, [1]))

    def test_gui_lab_boundary_set_only_when_sac_finishes_cleanly(self):
        # Clean round followed by stop_after_current sets _lab.boundary = True
        api, _events, _tf, _p = self._make_gui()
        api._lab = types.SimpleNamespace(boundary=False)

        def ok_then_sac(*_a, **_k):
            api.stop_after_current_event.set()

        with mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=ok_then_sac):
            api._rs()
        self.assertTrue(api._lab.boundary)

        # Failed round with stop_after_current leaves _lab.boundary = False
        api2, _events2, _tf2, _p2 = self._make_gui()
        api2._lab = types.SimpleNamespace(boundary=False)

        def fail_then_sac(*_a, **_k):
            api2.stop_after_current_event.set()
            raise RuntimeError("boom")

        with mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=fail_then_sac):
            api2._rs()
        self.assertFalse(api2._lab.boundary)

    def test_headless_stop_after_current_during_preflight_skips_round(self):
        control = client.run_control.HeadlessRunControl(None)

        def preflight(*_a, **_k):
            control.toggle_stop_after_current()
            return True

        args = _headless_args(rounds=0)
        with mock.patch.object(client.backend_setup, "_do_backend_setup"), \
             mock.patch.object(client.backend_setup, "_gpu_preflight", side_effect=preflight), \
             mock.patch.object(client.vram_budget, "apply_vram_override"), \
             mock.patch.object(client.headless, "_install_stop_signal_handlers"), \
             mock.patch.object(client.upload, "_join_upload") as join, \
             mock.patch.object(client.rounds, "run_single_round_wrapper") as run:
            rc = client.headless._run_headless(args, _Events(), control=control)

        self.assertEqual(rc, 0)
        run.assert_not_called()
        join.assert_called_once()

    def test_run_round_loop_result_metadata(self):
        sac = threading.Event()
        stop = threading.Event()
        calls = []

        def round_fn(*_a, **_k):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("transient")
            sac.set()

        with mock.patch.object(client.backend_setup, "_gpu_preflight", return_value=True), \
             mock.patch.object(client.vram_budget, "apply_vram_override"), \
             mock.patch.object(sl, "wait_interruptible", return_value=False), \
             mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=round_fn):
            res = sl.run_round_loop(
                server_url=SERVER,
                get_auth_token=lambda: "tok",
                get_vram_gb=lambda: 0.0,
                stop_event=stop,
                emit=_Events(),
                stop_after=sac,
            )

        self.assertEqual(res.rounds, 2)
        self.assertEqual(res.consecutive_failures, 0)
        self.assertTrue(res.stopped_by_sac)
        self.assertFalse(res.setup_failed)

    def test_headless_pause_and_resume_on_keyboard_interrupt(self):
        control = client.run_control.HeadlessRunControl(None)
        calls = []

        def round_fn(*_a, **_k):
            calls.append(1)
            if len(calls) == 1:
                control.toggle()  # pause
                raise KeyboardInterrupt()

        def resume_after_pause():
            self.assertTrue(control.pause_event.is_set())
            control.toggle()  # resume

        args = _headless_args(rounds=2)
        with mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT, _gpu_preflight=mock.MagicMock(return_value=True)), \
             mock.patch.object(client.vram_budget, "apply_vram_override"), \
             mock.patch.object(client.headless, "_install_stop_signal_handlers"), \
             mock.patch.object(client.upload, "_join_upload"), \
             mock.patch.object(control, "wait_while_paused", side_effect=resume_after_pause) as paused, \
             mock.patch.object(sl, "wait_interruptible", return_value=False), \
             mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=round_fn):
            rc = client.headless._run_headless(args, _Events(), control=control)

        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 2)
        paused.assert_called_once()


if __name__ == "__main__":
    unittest.main()
