"""Round-end upload reserve (PR #198) x desktop close drain (PR #201), driven by one synthetic clock.

Uses deterministic stubs for time, the coordinator, the uploader, and the fake pywebview window,
while exercising the real application closing handler registered by client.run_gui() and the real
round-cutoff helpers in client.py. No network, credentials, GPU, or display server is used.

    python -m unittest discover -s tests -p test_upload_lifecycle.py -v
"""

import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parents[2]
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from support import stub_client as tcr

client = tcr.client


class FakeClock:
    """Deterministic synthetic clock supporting advance() and instant sleep()."""

    def __init__(self, start_s=1_700_000_000.0):
        self._now = float(start_s)
        self.sleeps = []
        # Only the owning (test) thread may advance fake time. Patching the
        # global stdlib time.sleep means a stray thread in the same process
        # (e.g. under pytest-xdist) would otherwise advance this clock and
        # shift poll landings past exact boundaries (observed: +5s flake).
        self._owner = threading.get_ident()
        self._real_sleep = time.sleep

    def time(self):
        return self._now

    def advance(self, seconds):
        self._now += float(seconds)
        return self._now

    def advance_minutes(self, minutes):
        return self.advance(float(minutes) * 60.0)

    def sleep(self, seconds):
        if threading.get_ident() != self._owner:
            return self._real_sleep(seconds)
        self.sleeps.append(float(seconds))
        self.advance(seconds)


class FakeCoordinator:
    """Offline coordinator stub backed by FakeClock for /fl/round_status and /fl/heartbeat."""

    def __init__(self, clock, *, current_round=1, max_round_hours=2.0, auto_rollover=False):
        self.clock = clock
        self.current_round = current_round
        self.max_round_hours = float(max_round_hours)
        self.round_start_s = clock.time()
        self.auto_rollover = auto_rollover
        self.in_cooldown = False
        self.is_aggregating = False
        self.requests = []

    def _maybe_rollover(self):
        if not self.auto_rollover:
            return
        round_len_s = self.max_round_hours * 3600.0
        while self.clock.time() - self.round_start_s >= round_len_s:
            self.round_start_s += round_len_s
            self.current_round += 1

    def round_status(self):
        self._maybe_rollover()
        elapsed_hours = (self.clock.time() - self.round_start_s) / 3600.0
        return {
            "current_round": self.current_round,
            "in_cooldown": self.in_cooldown,
            "is_aggregating": self.is_aggregating,
            "max_round_hours": self.max_round_hours,
            "round_elapsed_hours": elapsed_hours,
        }

    def requests_get(self, url, *args, **kwargs):
        path = "/" + url.split("://", 1)[-1].split("/", 1)[1].split("?", 1)[0]
        self.requests.append((path, self.clock.time()))
        if path == "/fl/heartbeat":
            return tcr._response(200, {"status": "ok"})
        if path == "/fl/round_status":
            return tcr._response(200, self.round_status())
        raise AssertionError(f"unexpected coordinator request: {url}")


class _EventHook(list):
    def __iadd__(self, handler):
        self.append(handler)
        return self


class _WindowEvents:
    def __init__(self):
        self.closing = _EventHook()
        self.loaded = _EventHook()


class FakeWindow:
    """Deterministic fake pywebview window tracking availability and destroy count."""

    def __init__(self):
        self.events = _WindowEvents()
        self.available = True
        self.destroy_count = 0
        self.destroyed = threading.Event()
        self.close_results = []
        self._lock = threading.Lock()

    def evaluate_js(self, script):
        return None

    def destroy(self):
        with self._lock:
            self.destroy_count += 1
            self.available = False
            self.destroyed.set()

    def request_close(self):
        """Simulate pywebview firing window.events.closing on a user close request.

        If any closing handler returns False, close is vetoed and the window stays available.
        Otherwise pywebview destroys the window immediately.
        """
        allowed = all(bool(handler()) for handler in list(self.events.closing))
        self.close_results.append(allowed)
        if allowed:
            self.destroy()
        return allowed


class FakeUploader:
    """Local event-controlled replacement for client._upload_delta_file."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.completed = threading.Event()
        self.calls = []
        self.timed_out = False

    def __call__(self, srv, h, delta_path, delta_size, meta, emit, se):
        self.calls.append({"path": delta_path, "size": delta_size, "meta": dict(meta or {})})
        self.started.set()
        if not self.release.wait(5.0):
            self.timed_out = True
            raise TimeoutError("FakeUploader was not released before timeout")
        try:
            Path(delta_path).unlink(missing_ok=True)
        except OSError:
            pass
        self.completed.set()
        return True

    def finish(self):
        self.release.set()


def _install_real_gui_window(testcase):
    """Run client.run_gui() with a FakeWindow so the real _close_after_upload handler is registered."""
    window = FakeWindow()
    create = mock.MagicMock(return_value=window)
    testcase.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
    with (
        mock.patch.multiple(client.webviewlib, _WEBVIEW_OK=True, webview=mock.DEFAULT),
        mock.patch.multiple(client.device_state, _GUI_MODE=False),
        mock.patch.multiple(client.hw_warmup, _load_hw_cache=mock.DEFAULT),
        mock.patch.multiple(client.stall_watchdog, _start_stall_watchdog=mock.DEFAULT),
        mock.patch.multiple(client.dash_glue, _gpu_live_start=mock.DEFAULT),
        mock.patch.multiple(client.update_policy, _idle_update_start=mock.DEFAULT),
        mock.patch.multiple(client.ui_watchdog, _start_ui_health_watchdog=mock.DEFAULT),
        mock.patch.multiple(client.event_sink, PywebviewSink=mock.DEFAULT),
        mock.patch.multiple(client.webpage, _load_client_html_template=mock.MagicMock(return_value=tcr._TEMPLATE)),
        mock.patch.multiple(client.gui, _start_icon_kwargs=mock.MagicMock(return_value={}), _create_window_safe=create),
    ):
        rc = client.gui.run_gui(tcr._parse())
    testcase.assertEqual(rc, 0)
    testcase.assertEqual(len(window.events.closing), 1, "run_gui must register one closing handler")
    api = create.call_args[0][2]["js_api"]
    return window, api


def _join_close_threads():
    for thread in list(threading.enumerate()):
        if thread.name == "close-after-upload" and thread.is_alive():
            thread.join(5.0)


class RoundCutoffWithSyntheticClock(unittest.TestCase):
    """Exercise PR #198's round-cutoff predicate and both call paths before, at, and after deadline."""

    def test_predicate_before_at_and_after_reserved_deadline(self):
        clock = FakeClock()
        coord = FakeCoordinator(clock, current_round=1, max_round_hours=2.0)
        reserve_s = client.heartbeat.ROUND_UPLOAD_RESERVE_MIN * 60
        deadline_s = int(coord.max_round_hours * 3600) - reserve_s  # 7020s (117 min)
        self.assertEqual(client.heartbeat.ROUND_UPLOAD_RESERVE_MIN, 3)
        self.assertEqual(deadline_s, 7020)

        # Before reserved deadline (t = 0s and t = 7019s -> 181s remaining)
        self.assertFalse(client.heartbeat._round_at_upload_cutoff(coord.round_status()))
        clock.advance(deadline_s - 1)
        self.assertFalse(client.heartbeat._round_at_upload_cutoff(coord.round_status()))

        # Exactly at reserved deadline (t = 7020s -> 180s = 3.0 min remaining)
        clock.advance(1)
        self.assertTrue(client.heartbeat._round_at_upload_cutoff(coord.round_status()))

        # After reserved deadline (t = 7021s, t = 7200s end-of-round, t = 7260s overrun)
        for delta_s in (1, 179, 60):
            clock.advance(delta_s)
            self.assertTrue(client.heartbeat._round_at_upload_cutoff(coord.round_status()))

        # Decimal-hour rounding tolerance (1e-9 h ~= 3.6 us) and invalid payloads
        self.assertTrue(
            client.heartbeat._round_at_upload_cutoff(
                {
                    "max_round_hours": 2.0,
                    "round_elapsed_hours": 2.0 - (client.heartbeat.ROUND_UPLOAD_RESERVE_MIN / 60 + 5e-10),
                }
            )
        )
        self.assertFalse(
            client.heartbeat._round_at_upload_cutoff(
                {
                    "max_round_hours": 2.0,
                    "round_elapsed_hours": 2.0 - (client.heartbeat.ROUND_UPLOAD_RESERVE_MIN / 60 + 1e-6),
                }
            )
        )
        for invalid in (
            {},
            {"max_round_hours": None, "round_elapsed_hours": 0},
            {"max_round_hours": "nan", "round_elapsed_hours": 0},
        ):
            self.assertFalse(client.heartbeat._round_at_upload_cutoff(invalid))

    def _run_one_heartbeat_pass(self, coord):
        se = threading.Event()
        emit = tcr._Events()
        hb = client.heartbeat.HeartbeatManager(tcr.SERVER, {}, coord.current_round, se, emit)

        def single_pass_get(url, *args, **kwargs):
            resp = coord.requests_get(url, *args, **kwargs)
            if "/fl/round_status" in url:
                hb.shutdown.set()
            return resp

        with mock.patch.object(client.requests, "get", side_effect=single_pass_get):
            hb._r()
        return hb, emit

    def test_heartbeat_cutoff_before_at_and_after_deadline(self):
        clock = FakeClock()
        coord = FakeCoordinator(clock, current_round=1, max_round_hours=2.0)

        # Before deadline: 116 min elapsed (4 min left) -> keep training
        clock.advance_minutes(116)
        hb_before, emit_before = self._run_one_heartbeat_pass(coord)
        self.assertFalse(hb_before.should_stop())
        self.assertIsNone(hb_before.rejected)
        self.assertNotIn("round_note", emit_before.names())

        # At deadline: 117 min elapsed (3 min left) -> stop training, keep commit() allowed
        clock.advance_minutes(1)
        hb_at, emit_at = self._run_one_heartbeat_pass(coord)
        self.assertTrue(hb_at.should_stop())
        self.assertIsNone(hb_at.rejected)
        self.assertIn(("round_note", "Round 1 reached the 3-minute upload cutoff."), emit_at.items)
        self.assertTrue(hb_at.commit(), "a cutoff-ended round must still be allowed to hand off its delta")

        # After deadline: 118 min elapsed (2 min left) -> stop training, keep commit() allowed
        clock.advance_minutes(1)
        hb_after, emit_after = self._run_one_heartbeat_pass(coord)
        self.assertTrue(hb_after.should_stop())
        self.assertIsNone(hb_after.rejected)
        self.assertIn(("round_note", "Round 1 reached the 3-minute upload cutoff."), emit_after.items)
        self.assertTrue(hb_after.commit())

    def test_wait_for_round_before_at_and_after_deadline(self):
        clock = FakeClock()
        coord = FakeCoordinator(clock, current_round=1, max_round_hours=2.0, auto_rollover=True)

        # Before deadline (116 min): starts round 1 immediately
        clock.advance_minutes(116)
        emit_before = tcr._Events()
        with (
            mock.patch.object(client.time, "sleep", side_effect=clock.sleep),
            mock.patch.object(client.requests, "get", side_effect=coord.requests_get),
        ):
            st = client.round_wait.wait_for_round(tcr.SERVER, {}, threading.Event(), emit_before)
        self.assertEqual(st["current_round"], 1)
        self.assertEqual(clock.sleeps, [])
        self.assertEqual(emit_before.logs(), [])

        # At deadline (117 min) through after deadline (117.5..119.5 min) until round 2 (120 min)
        clock.advance_minutes(1)
        emit_wait = tcr._Events()
        with (
            mock.patch.object(client.time, "sleep", side_effect=clock.sleep),
            mock.patch.object(client.requests, "get", side_effect=coord.requests_get),
        ):
            st_next = client.round_wait.wait_for_round(tcr.SERVER, {}, threading.Event(), emit_wait)
        self.assertEqual(st_next["current_round"], 2)
        # wait_for_round polls every 30s in prod; elapsed at return can
        # legitimately overshoot rollover by up to one poll interval.
        self.assertAlmostEqual(st_next["round_elapsed_hours"], 0.0, delta=30 / 3600)
        cutoff_logs = [m for m in emit_wait.logs() if "reached the upload cutoff" in m]
        self.assertEqual(cutoff_logs, ["Round 1 reached the upload cutoff. Waiting for the next round."])
        self.assertIn("overlay_show", emit_wait.names())
        self.assertGreater(emit_wait.names().index("overlay_hide"), emit_wait.names().index("overlay_show"))


class DesktopCloseDuringUpload(unittest.TestCase):
    """Exercise PR #201's real _close_after_upload handler with a local event-controlled uploader."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="crowdgpt-lifecycle-")
        self.addCleanup(self.tmp.cleanup)
        self.uploader = FakeUploader()
        self.addCleanup(self.uploader.finish)
        self.addCleanup(_join_close_threads)
        for name, new in (("_upload_thread", None), ("_inflight_task_id", None)):
            p = mock.patch.object(client.upload, name, new)
            p.start()
            self.addCleanup(p.stop)
        p_up = mock.patch.object(client.upload, "_upload_delta_file", side_effect=self.uploader)
        p_up.start()
        self.addCleanup(p_up.stop)

    def _start_fake_upload(self, *, task_id="task-1", hb=None):
        delta = Path(self.tmp.name) / f"{task_id}.gz"
        delta.write_bytes(b"fake-delta")
        emit = tcr._Events()
        ok = client.upload._submit_delta_background(
            tcr.SERVER, {}, str(delta), 10, {"taskId": task_id}, emit, threading.Event(), hb=hb
        )
        self.assertTrue(ok)
        self.assertTrue(self.uploader.started.wait(5.0), "fake uploader thread never started")
        self.assertTrue(client.upload._upload_active())
        return delta

    def test_first_close_keeps_window_available_while_upload_active_then_destroys_once(self):
        window, api = _install_real_gui_window(self)
        emitted = []
        real_emit = api.emit
        real_join = client.upload._join_upload
        join_entered = threading.Event()

        def spy_emit(ev, data=None):
            emitted.append((ev, data))
            return real_emit(ev, data)

        def spy_join(*args, **kwargs):
            join_entered.set()
            return real_join(*args, **kwargs)

        self._start_fake_upload(task_id="active-upload")

        with (
            mock.patch.object(api, "emit", side_effect=spy_emit),
            mock.patch.object(client.upload, "_join_upload", side_effect=spy_join),
        ):
            # First close request while upload is active must veto closing and leave window available.
            self.assertFalse(window.request_close())
            self.assertTrue(join_entered.wait(5.0), "drain thread never entered _join_upload()")
            self.assertTrue(window.available, "window must stay available while upload is active")
            self.assertEqual(window.destroy_count, 0)
            self.assertFalse(window.destroyed.is_set())
            self.assertTrue(api.stop_event.is_set(), "drain must call api.stop() to stop new rounds")
            self.assertIn(
                ("log", "Finishing the upload before closing. Close the window again to quit now."),
                emitted,
            )
            self.assertTrue(client.upload._upload_active())

            # Finish upload -> drain completes and destroys the window exactly once.
            self.uploader.finish()
            self.assertTrue(window.destroyed.wait(5.0), "window was not destroyed after upload finished")
            _join_close_threads()

        self.assertFalse(self.uploader.timed_out)
        self.assertTrue(self.uploader.completed.is_set())
        self.assertFalse(client.upload._upload_active())
        self.assertFalse(window.available)
        self.assertEqual(window.destroy_count, 1)

    def test_close_after_upload_finishes_destroys_window_once_immediately(self):
        window, api = _install_real_gui_window(self)
        emitted = []
        real_emit = api.emit

        def spy_emit(ev, data=None):
            emitted.append((ev, data))
            return real_emit(ev, data)

        self._start_fake_upload(task_id="finished-upload")
        upload_thread = client.upload._upload_thread
        self.uploader.finish()
        upload_thread.join(5.0)
        self.assertTrue(self.uploader.completed.is_set())
        self.assertFalse(client.upload._upload_active())

        with (
            mock.patch.object(api, "emit", side_effect=spy_emit),
            mock.patch.object(client.upload, "_join_upload", wraps=client.upload._join_upload) as join_spy,
        ):
            self.assertTrue(window.request_close())

        join_spy.assert_not_called()
        self.assertFalse(any("Finishing the upload before closing" in str(d) for _, d in emitted))
        self.assertFalse(window.available)
        self.assertEqual(window.destroy_count, 1)


class RoundCutoffAndDesktopCloseSeparatePaths(unittest.TestCase):
    """Verify the actual sequential relationship between PR #198's cutoff and PR #201's close drain."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="crowdgpt-combined-")
        self.addCleanup(self.tmp.cleanup)
        self.uploader = FakeUploader()
        self.addCleanup(self.uploader.finish)
        self.addCleanup(_join_close_threads)
        for name, new in (("_upload_thread", None), ("_inflight_task_id", None)):
            p = mock.patch.object(client.upload, name, new)
            p.start()
            self.addCleanup(p.stop)
        p_up = mock.patch.object(client.upload, "_upload_delta_file", side_effect=self.uploader)
        p_up.start()
        self.addCleanup(p_up.stop)

    def test_cutoff_hands_off_upload_then_desktop_close_drains_independently_of_round_clock(self):
        clock = FakeClock()
        coord = FakeCoordinator(clock, current_round=1, max_round_hours=2.0)
        window, api = _install_real_gui_window(self)

        # Path 1 (PR #198): round hits the 3-minute upload cutoff in HeartbeatManager._r.
        clock.advance_minutes(117)
        hb_emit = tcr._Events()
        hb = client.heartbeat.HeartbeatManager(tcr.SERVER, {}, 1, api.stop_event, hb_emit)

        def single_pass_get(url, *args, **kwargs):
            resp = coord.requests_get(url, *args, **kwargs)
            if "/fl/round_status" in url:
                hb.shutdown.set()
            return resp

        with mock.patch.object(client.requests, "get", side_effect=single_pass_get):
            hb._r()

        self.assertTrue(hb.should_stop())
        self.assertIsNone(hb.rejected)
        self.assertFalse(api.stop_event.is_set(), "round cutoff stops the round, not the user session")

        # Training finishes and hands the delta to the real background uploader.
        delta = Path(self.tmp.name) / "cutoff-delta.gz"
        delta.write_bytes(b"cutoff-delta")
        self.assertTrue(
            client.upload._submit_delta_background(
                tcr.SERVER, {}, str(delta), 12, {"taskId": "cutoff-task"}, hb_emit, api.stop_event, hb=hb
            )
        )
        self.assertTrue(self.uploader.started.wait(5.0))
        self.assertTrue(client.upload._upload_active())

        # Path 2 (PR #201): desktop window close arrives on a separate call path while the upload runs.
        join_entered = threading.Event()
        real_join = client.upload._join_upload

        def spy_join(*args, **kwargs):
            join_entered.set()
            return real_join(*args, **kwargs)

        with mock.patch.object(client.upload, "_join_upload", side_effect=spy_join):
            self.assertFalse(window.request_close())
            self.assertTrue(join_entered.wait(5.0))
            self.assertTrue(window.available)
            self.assertEqual(window.destroy_count, 0)
            self.assertTrue(api.stop_event.is_set())

            # Advancing the synthetic clock past max_round_hours does NOT abort _close_after_upload.
            clock.advance_minutes(8)  # 125 min total (> 120 min max_round_hours)
            self.assertTrue(client.heartbeat._round_at_upload_cutoff(coord.round_status()))
            self.assertTrue(client.upload._upload_active())
            self.assertTrue(window.available)
            self.assertEqual(window.destroy_count, 0)

            # Because drain() called api.stop(), wait_for_round exits immediately instead of starting round 2.
            with mock.patch.object(client.requests, "get", side_effect=AssertionError("must not poll once stopped")):
                self.assertIsNone(client.round_wait.wait_for_round(tcr.SERVER, {}, api.stop_event, tcr._Events()))

            # Releasing the uploader completes the drain and destroys the window once.
            self.uploader.finish()
            self.assertTrue(window.destroyed.wait(5.0))
            _join_close_threads()

        self.assertFalse(client.upload._upload_active())
        self.assertFalse(window.available)
        self.assertEqual(window.destroy_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
