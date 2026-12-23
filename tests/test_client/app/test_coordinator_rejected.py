"""Regression tests: a coordinator refusal (HTTP 403 / 426, heartbeat "blocked") must stop the client.

Runs with the standard library only: torch, numpy and requests are replaced by stubs, client.py is
imported from a temporary copy and a temporary working directory (so its checkpoints/ migration never
touches a real folder), and every HTTP call is mocked. No GPU, no training, no network.

    python -m unittest discover -s tests -v
"""

import argparse
import contextlib
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from support.stub_client import (
    _STUBBED,
    _TMP,
    SERVER,
    _Events,
    _fast_sleep,
    _FastEvent,
    _load_client,
    _real_sleep,
    _response,
    client,
)

# ── fake HTTP ──────────────────────────────────────────────────────────────────────────────────────


# Response shapes taken from Vxtzq/CrowdGPT-Server server.py:
#  - 403 (GET /fl/task, /fl/round_status): HTTPException(403, detail=_banned_reason(...)) -> {"detail": reason}.
#    The reason may be temporary ("subnet temporarily blacklisted", timed bans) or not; no expiry is sent.
#  - 426 (GET /fl/task): _version_gate() -> {"status": "update_required", "minVersion", "message"}, X-Status: update.
#  - GET /fl/heartbeat for a banned client: 200 {"status": "blocked"} (no reason).
_UUID = "3f2b8c1e-9a4d-4e7b-8f10-2c6d5e4a1b90"
# (raw reason sent by the server, what the client shows after _http_detail redacts ids and IPs)
REASONS_403 = (
    (f"client banned (user:{_UUID}:dev:abc)", "client banned (user:<id>:dev:abc)"),
    ("client banned (ip:203.0.113.7)", "client banned (ip:<ip>)"),
    (f"account suspended ({_UUID})", "account suspended (<id>)"),
    ("subnet temporarily blacklisted", "subnet temporarily blacklisted"),
)
ROUND_OK = {
    "current_round": 1,
    "in_cooldown": False,
    "is_aggregating": False,
    "max_round_hours": 2,
    "round_elapsed_hours": 0,
}


def _resp_403(raw_reason):
    return _response(403, {"detail": raw_reason})


def _resp_426():
    return _response(
        426,
        {"status": "update_required", "minVersion": "9.9", "message": "Client 3.1 is too old; update to 9.9+"},
        {"X-Status": "update"},
    )


def _resp_wait():
    return _response(200, {"status": "wait"}, {"X-Status": "wait"})


class _Router:
    """requests.get replacement: routes by path; a route is a response or f(nth_call) -> response."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []
        self._lock = threading.Lock()

    def __call__(self, url, *a, **k):
        path = "/" + url.split("://", 1)[-1].split("/", 1)[1].split("?", 1)[0]
        with self._lock:
            self.calls.append(path)
            n = self.calls.count(path)
        route = self.routes[path]
        return route(n) if isinstance(route, types.FunctionType) else route  # a mock response is callable too

    def count(self, path):
        with self._lock:
            return self.calls.count(path)


class _FastHeartbeat(client.heartbeat.HeartbeatManager):
    """The real heartbeat logic, polling every 10 ms instead of 15 s."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.shutdown = _FastEvent()


def _block_during_weight_stream(stop_event, reason="subnet temporarily blacklisted"):
    """Routes for: round starts, metadata OK, weights stream from the coordinator, and once the stream is
    flowing the heartbeat reports "blocked" (round_status 403 with `reason`)."""
    streaming = threading.Event()

    def stream(n):
        if n == 1:  # metadata request (skip_weights=true)
            return _response(200, {"taskId": "t1"}, {"content-type": "application/json"})
        r = _response(200, headers={"content-length": str(1 << 30)})

        def chunks(*a, **k):
            end = time.monotonic() + 5
            while time.monotonic() < end:
                streaming.set()
                yield b"x" * 16
                _real_sleep(0.002)
            stop_event.set()  # deadline: the client never noticed the block

        r.iter_content.side_effect = chunks
        return r

    return {
        "/fl/round_status": lambda n: _resp_403(reason) if streaming.is_set() else _response(200, ROUND_OK),
        "/fl/heartbeat": lambda n: _response(200, {"status": "blocked" if streaming.is_set() else "ok"}),
        "/fl/task": stream,
    }


class _NoHeartbeat:
    def __init__(self, *a, **k):
        self.tid = None
        self.rejected = None

    def start(self):
        pass

    def stop(self):
        pass

    def should_stop(self):
        return False

    def commit(self):
        return self.rejected is None

    def close(self):
        return self.rejected


# ── tests ──────────────────────────────────────────────────────────────────────────────────────────


class ImportIsolation(unittest.TestCase):
    def test_import_leaves_stdio_and_logging_untouched(self):
        # Measured around a load of its own: other test modules import the real client, which does rewrap stdio.
        stdio, handlers = (sys.stdout, sys.stderr), list(logging.getLogger().handlers)
        _, tmp = _load_client()
        shutil.rmtree(tmp, ignore_errors=True)
        self.assertIs(sys.stdout, stdio[0])
        self.assertIs(sys.stderr, stdio[1])
        for s in (sys.stdout, sys.stderr):
            self.assertFalse(s.closed)
            if getattr(s, "buffer", None) is not None:
                self.assertFalse(s.buffer.closed)
            s.write("")
            s.flush()
        self.assertEqual(logging.getLogger().handlers, handlers)
        for name in _STUBBED:
            self.assertNotIsInstance(sys.modules.get(name), mock.MagicMock)

    def test_module_table_restore_keeps_blocked_entries(self):
        # sys.modules[name] = None (an import deliberately blocked) must survive another load, not be dropped
        had = "webview" in sys.modules
        orig = sys.modules.get("webview")
        sys.modules["webview"] = None
        try:
            _, tmp = _load_client()
            shutil.rmtree(tmp, ignore_errors=True)
            self.assertIn("webview", sys.modules)
            self.assertIsNone(sys.modules["webview"])
        finally:
            if had:
                sys.modules["webview"] = orig
            else:
                sys.modules.pop("webview", None)


class HttpDetailHtml(unittest.TestCase):
    """Proxy error pages (Cloudflare 502/530) must not dump raw HTML into the log."""

    def _html(self, status, text):
        r = _response(status, json_error=True)
        r.text = text
        return r

    def test_html_page_shows_its_title(self):
        page = (
            '<!DOCTYPE html> <html class="no-js" lang="en-US"> <head>\n'
            "<title>Cloudflare Tunnel error | server.crowdgpt.net | Cloudflare</title>"
            '<meta charset="UTF-8" /></head><body><div>lots of markup</div></body></html>'
        )
        self.assertEqual(
            client.transport._http_detail(self._html(530, page)),
            "Cloudflare Tunnel error | server.crowdgpt.net | Cloudflare",
        )

    def test_html_page_without_title_shows_nothing(self):
        page = '<!DOCTYPE html> <!--[if lt IE 7]> <html class="no-js ie6 oldie" lang="en-US"> <![endif]--> <body>x</body></html>'
        self.assertEqual(client.transport._http_detail(self._html(502, page)), "")

    def test_metadata_502_log_has_no_markup(self):
        page = "<!DOCTYPE html><html><head><title>server.crowdgpt.net | 502: Bad gateway</title></head><body></body></html>"
        responses = [self._html(502, page), _response(200, {"taskId": "t1"}, {"content-type": "application/json"})]
        emit = _Events()
        with mock.patch.object(client.time, "sleep"), mock.patch.object(client.requests, "get", side_effect=responses):
            client.task_fetch.fetch_task_metadata(SERVER, {}, threading.Event(), emit)
        logs = [p for k, p in emit.items if k == "log"]
        self.assertTrue(logs)
        self.assertFalse(any("<" in str(m) for m in logs), logs)
        self.assertIn("HTTP 502: server.crowdgpt.net | 502: Bad gateway", " ".join(map(str, logs)))

    def test_plain_text_detail_unchanged(self):
        r = _response(500, json_error=True)
        r.text = "upstream timed out"
        self.assertEqual(client.transport._http_detail(r), "upstream timed out")


class FetchRaisesOnRefusal(unittest.TestCase):
    """Both /fl/task fetchers raise CoordinatorRejected once, without retrying."""

    def setUp(self):
        self.se = threading.Event()
        # If a refusal were swallowed, the retry path sleeps: stop the loop there instead of hanging.
        p = mock.patch.object(client.time, "sleep", side_effect=lambda *_: self.se.set())
        p.start()
        self.addCleanup(p.stop)

    def _assert_rejected(self, fn, response, status, reason):
        emit = _Events()
        with (
            mock.patch.object(client.requests, "get", return_value=response) as get,
            mock.patch.object(client.accounts, "_clear_saved_token_if_matches") as clear_token,
        ):
            with self.assertRaises(client.errors.CoordinatorRejected) as cm:
                fn(emit)
        self.assertEqual(get.call_count, 1, "a refusal must not be retried")
        clear_token.assert_not_called()  # 403/426 are not auth failures: keep the session
        self.assertFalse(self.se.is_set())
        self.assertEqual(cm.exception.status, status)
        self.assertIn(reason, str(cm.exception), "the server's reason must reach the exception")
        return emit

    def _fetchers(self):
        return {
            "metadata": lambda e: client.task_fetch.fetch_task_metadata(SERVER, {}, self.se, e),
            "weight_stream": lambda e: client.task_fetch.fetch_task(SERVER, {}, "bf16", self.se, e),
        }

    def test_403_carries_server_reason(self):
        for name, fn in self._fetchers().items():
            for raw, shown in REASONS_403:
                with self.subTest(fetcher=name, reason=raw):
                    emit = self._assert_rejected(fn, _resp_403(raw), 403, shown)
                    self.assertIn(("login_error", {"code": "forbidden"}), emit.items)

    def test_426_carries_server_message(self):
        for name, fn in self._fetchers().items():
            with self.subTest(fetcher=name):
                self._assert_rejected(fn, _resp_426(), 426, "Client 3.1 is too old; update to 9.9+")

    def test_metadata_401_waits_and_keeps_session(self):
        # Since 623dd4e a confirmed 401 no longer logs the user out: the client keeps the saved session and
        # backs off (_wait_auth_rejected) until the server accepts it again. The fake wait sets the stop event,
        # since the real one blocks for 30 s to 5 min and the 401 never clears, so the loop would never end.
        with (
            mock.patch.object(client.requests, "get", return_value=_response(401)),
            mock.patch.object(client.accounts, "_clear_saved_token_if_matches") as clear_token,
            mock.patch.object(client.accounts, "_wait_auth_rejected", side_effect=lambda se, emit: se.set()) as wait,
        ):
            got = client.task_fetch.fetch_task_metadata(SERVER, {}, self.se, _Events())
        self.assertIsNone(got)
        wait.assert_called_once()
        clear_token.assert_not_called()

    def test_kernel_report_uses_actual_headers_and_does_not_override_assignment(self):
        for precision, assigned in (("bf16", "torch"), ("bf16", "fla"), ("fp32", "torch")):
            md = {
                "taskId": "t1",
                "crossCheck": {"enabled": True, "targetAutocast": precision, "targetDeltaNetKernel": assigned},
            }
            resp = _response(200, md, {"content-type": "application/json"})
            emit = _Events()
            headers = {"Authorization": "private", "X-Client-DeltaNet-Kernel": "torch"}
            with (
                mock.patch.object(client.requests, "get", return_value=resp),
                mock.patch.object(
                    client.task_fetch.client_headers,
                    "_hardware_headers",
                    return_value={"X-Client-DeltaNet-Kernel": "fla"},
                ),
            ):
                result = client.task_fetch.fetch_task_metadata(SERVER, headers, self.se, emit)
            self.assertEqual(result["crossCheck"]["targetDeltaNetKernel"], assigned)
            logs = str(emit.items)
            self.assertIn(f"advertised=fla assigned={assigned} autocast={precision}", logs)
            self.assertEqual("FP32 requires torch" in logs, precision == "fp32")
            self.assertNotIn("private", logs)

    def test_metadata_transient_error_still_retried(self):
        responses = [_response(503), _response(200, {"taskId": "t1"}, {"content-type": "application/json"})]
        with (
            mock.patch.object(client.time, "sleep"),
            mock.patch.object(client.requests, "get", side_effect=responses) as get,
        ):
            md = client.task_fetch.fetch_task_metadata(SERVER, {}, self.se, _Events())
        self.assertEqual(md, {"taskId": "t1"})
        self.assertEqual(get.call_count, 2)


class RoundEndDuringWeightDownload(unittest.TestCase):
    """fetch_task itself (issue 188, fixed in 6180045): a heartbeat stop arriving while the coordinator's
    weight stream is flowing is a round-lifecycle signal, not a user stop — it must close the response,
    return exactly (None, None) and leave the user's stop event clear, just like the matchmaking wait in
    the same function. A real user stop (se) mid-stream must still raise KeyboardInterrupt.
    No coordinator, no tokens, no checkpoint data: the /fl/task response is a fake stream, the heartbeat a fake."""

    class _RoundEndedHeartbeat:
        """Fake heartbeat that reports the round ended once `round_over` is set."""

        def __init__(self, round_over):
            self.round_over = round_over

        def should_stop(self):
            return self.round_over.is_set()

    @staticmethod
    def _fake_stream(past_first_chunk):
        """A 200 /fl/task response whose body yields one real chunk, then triggers `past_first_chunk`,
        then yields a second chunk so fetch_task sees the stop condition while streaming."""
        r = _response(200, headers={"content-length": str(1 << 30)})

        def chunks(*a, **k):
            yield b"x" * 16
            past_first_chunk()
            yield b"y" * 16

        r.iter_content.side_effect = chunks
        return r

    def test_heartbeat_round_end_mid_download_is_not_a_user_stop(self):
        se = threading.Event()
        round_over = threading.Event()
        r = self._fake_stream(round_over.set)  # the round ends right after the first chunk arrives
        emit = _Events()
        with mock.patch.object(client.requests, "get", return_value=r) as get:
            got = client.task_fetch.fetch_task(SERVER, {}, "bf16", se, emit, hb=self._RoundEndedHeartbeat(round_over))
        self.assertEqual(got, (None, None), "a round end mid-download must return, not raise")
        self.assertTrue(r.close.called, "the streamed response must be closed")
        self.assertFalse(se.is_set(), "the user stop event must stay clear")
        self.assertEqual(get.call_count, 1)  # no further /fl/task fetch: the caller starts the next cycle
        self.assertTrue(any("Round ended while downloading weights" in m for m in emit.logs()))

    def test_user_stop_mid_download_still_raises(self):
        se = threading.Event()
        r = self._fake_stream(se.set)  # the user presses Stop right after the first chunk arrives
        with mock.patch.object(client.requests, "get", return_value=r):
            with self.assertRaises(KeyboardInterrupt):
                client.task_fetch.fetch_task(SERVER, {}, "bf16", se, _Events(), hb=_NoHeartbeat())
        self.assertTrue(r.close.called, "the streamed response must be closed")


class WaitForRound(unittest.TestCase):
    def setUp(self):
        self.se = threading.Event()
        p = mock.patch.object(client.time, "sleep", side_effect=_fast_sleep(self.se))
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(client.accounts, "_clear_saved_token_if_matches")
        self.clear_token = p.start()
        self.addCleanup(p.stop)

    def test_403_raises_with_reason(self):
        for raw, shown in REASONS_403:
            with self.subTest(reason=raw):
                with mock.patch.object(client.requests, "get", return_value=_resp_403(raw)) as get:
                    with self.assertRaises(client.errors.CoordinatorRejected) as cm:
                        client.round_wait.wait_for_round(SERVER, {}, self.se, _Events())
                self.assertEqual(get.call_count, 1)
                self.assertEqual(cm.exception.status, 403)
                self.assertIn(shown, str(cm.exception))
                self.assertNotIn(_UUID, str(cm.exception))
        self.clear_token.assert_not_called()
        self.assertFalse(self.se.is_set())

    def test_403_after_waiting_hides_overlay(self):
        cooldown = _response(200, {**ROUND_OK, "in_cooldown": True})
        emit = _Events()
        with mock.patch.object(
            client.requests, "get", side_effect=[cooldown, _resp_403("subnet temporarily blacklisted")]
        ):
            with self.assertRaises(client.errors.CoordinatorRejected):
                client.round_wait.wait_for_round(SERVER, {}, self.se, emit)
        names = emit.names()
        self.assertIn("overlay_show", names)
        self.assertGreater(names.index("overlay_hide"), names.index("overlay_show"))

    def test_network_errors_429_and_5xx_still_retried(self):
        seq = [
            ConnectionError("down"),
            _response(429),
            _response(500),
            _response(502),
            _response(503),
            _response(504),
            _response(200, ROUND_OK),
        ]
        with mock.patch.object(client.requests, "get", side_effect=seq) as get:
            st = client.round_wait.wait_for_round(SERVER, {}, self.se, _Events())
        self.assertEqual(st, ROUND_OK)
        self.assertEqual(get.call_count, len(seq))
        self.assertFalse(self.se.is_set())


class Heartbeat(unittest.TestCase):
    """HeartbeatManager._r run synchronously in the test thread."""

    def _hb(self, routes, tid=None):
        self.se = threading.Event()
        self.emit = _Events()
        hb = client.heartbeat.HeartbeatManager(SERVER, {}, 1, self.se, self.emit)
        hb.tid = tid

        def stop_after(resp):  # end the polling loop after the first round_status check
            def _r(n):
                hb.shutdown.set()
                return resp

            return _r

        routes = {k: (stop_after(v) if k == "/fl/round_status" else v) for k, v in routes.items()}
        self.router = _Router(routes)
        with mock.patch.object(client.requests, "get", side_effect=self.router):
            hb._r()
        return hb

    def test_blocked_uses_round_status_reason(self):
        for raw, shown in REASONS_403:
            with self.subTest(reason=raw):
                hb = self._hb(
                    {"/fl/heartbeat": _response(200, {"status": "blocked"}), "/fl/round_status": _resp_403(raw)}
                )
                self.assertTrue(hb.should_stop())
                self.assertIn(shown, hb.rejected)
                self.assertNotIn(_UUID, hb.rejected)
                self.assertEqual(self.router.count("/fl/heartbeat"), 1)

    def test_blocked_without_reason(self):
        hb = self._hb(
            {"/fl/heartbeat": _response(200, {"status": "blocked"}), "/fl/round_status": _response(200, ROUND_OK)}
        )
        self.assertTrue(hb.should_stop())
        self.assertIn("client blocked by the coordinator", hb.rejected)

    def test_round_status_403_alone_rejects(self):
        hb = self._hb(
            {
                "/fl/heartbeat": _response(200, {"status": "ok"}),
                "/fl/round_status": _resp_403("subnet temporarily blacklisted"),
            }
        )
        self.assertTrue(hb.should_stop())
        self.assertIn("subnet temporarily blacklisted", hb.rejected)

    def test_ok_does_not_stop(self):
        hb = self._hb(
            {
                "/fl/heartbeat": _response(200, {"status": "ok", "task": "active"}),
                "/fl/round_status": _response(200, ROUND_OK),
            },
            tid="t1",
        )
        self.assertFalse(hb.should_stop())
        self.assertIsNone(hb.rejected)

    def test_stops_active_round_at_upload_cutoff(self):
        for maximum, elapsed in ((2.0, 1.95), (3.0, 2.95), (0.20, 0.15), ("0.20", "0.15")):
            with self.subTest(maximum=maximum, elapsed=elapsed):
                status = {**ROUND_OK, "max_round_hours": maximum, "round_elapsed_hours": elapsed}
                hb = self._hb(
                    {"/fl/heartbeat": _response(200, {"status": "ok"}), "/fl/round_status": _response(200, status)}
                )
                self.assertTrue(hb.should_stop())
                self.assertIsNone(hb.rejected)
                self.assertIn(("round_note", "Round 1 reached the 3-minute upload cutoff."), self.emit.items)

    def test_keeps_training_when_more_than_three_minutes_remain(self):
        status = {**ROUND_OK, "max_round_hours": 0.20, "round_elapsed_hours": 0.149999}
        hb = self._hb({"/fl/heartbeat": _response(200, {"status": "ok"}), "/fl/round_status": _response(200, status)})
        self.assertFalse(hb.should_stop())
        self.assertNotIn("round_note", self.emit.names())

    def test_task_gone_still_stops_without_rejection(self):
        hb = self._hb(
            {
                "/fl/heartbeat": _response(200, {"status": "ok", "task": "gone"}),
                "/fl/round_status": _response(200, ROUND_OK),
            },
            tid="t1",
        )
        self.assertTrue(hb.should_stop())
        self.assertIsNone(hb.rejected)

    def test_non_json_heartbeat_still_checks_round(self):
        hb = self._hb(
            {
                "/fl/heartbeat": _response(200, json_error=True),
                "/fl/round_status": _response(200, {**ROUND_OK, "current_round": 2}),
            }
        )
        self.assertTrue(hb.should_stop())
        self.assertIsNone(hb.rejected)
        self.assertIn(("round_note", "The coordinator moved on from round 1."), self.emit.items)


class HeartbeatRoundClose(unittest.TestCase):
    """The real HeartbeatManager thread vs. close()/commit(), ordered with events (no timing assumptions)."""

    def setUp(self):
        self.emit = _Events()
        self.in_request = threading.Event()
        self.release = threading.Event()
        self.hb = client.heartbeat.HeartbeatManager(SERVER, {}, 1, threading.Event(), self.emit)
        self.hb.shutdown = _FastEvent()  # poll every 10 ms

    def _start(self, round_status, heartbeat=None):
        router = _Router(
            {"/fl/heartbeat": heartbeat or _response(200, {"status": "ok"}), "/fl/round_status": round_status}
        )
        p = mock.patch.object(client.requests, "get", side_effect=router)
        p.start()
        self.addCleanup(p.stop)
        self.hb.start()
        self.addCleanup(lambda: (self.release.set(), self.hb._t.join(5)))

    def _blocked_until(self, event):
        def handler(n):
            self.in_request.set()
            threading.Event.wait(event, 5)  # plain Event.wait: _FastEvent would cut the wait short
            return _resp_403("subnet temporarily blacklisted")

        return handler

    def _refusal_logs(self):
        return [l for l in self.emit.logs() if "refused this client during the round" in l]

    def test_refusal_arriving_while_closing_is_kept(self):
        # the in-flight check returns its 403 only once close() has asked the thread to stop
        self._start(self._blocked_until(self.hb.shutdown))
        self.assertTrue(self.in_request.wait(5))
        reason = self.hb.close()  # joins: the in-flight check finishes and records the refusal first
        self.assertIn("subnet temporarily blacklisted", reason)
        self.assertFalse(self.hb._t.is_alive())
        self.assertEqual(len(self._refusal_logs()), 1)

    def test_check_still_running_after_join_timeout_changes_nothing(self):
        self.hb.JOIN_TIMEOUT = 0.05
        self._start(self._blocked_until(self.release))
        self.assertTrue(self.in_request.wait(5))
        self.assertIsNone(self.hb.close())
        self.assertTrue(self.hb._t.is_alive(), "join must have timed out with the check still running")
        self.release.set()
        self.hb._t.join(5)  # now the late 403 arrives
        self.assertFalse(self.hb._t.is_alive())
        self.assertIsNone(self.hb.rejected)
        self.assertFalse(self.hb.should_stop())
        self.assertEqual(self._refusal_logs(), [])

    BLOCKED = _response(200, {"status": "blocked"})

    def test_blocked_is_recorded_before_the_reason_lookup(self):
        # while the round_status lookup for the reason hangs, the block already prevents the hand-over
        self._start(self._blocked_until(self.release), heartbeat=self.BLOCKED)
        self.assertTrue(self.in_request.wait(5))
        self.assertTrue(self.hb.should_stop())
        self.assertFalse(self.hb.commit(), "a known block must stop the delta hand-over")
        self.release.set()
        self.hb._t.join(5)
        self.assertIn("subnet temporarily blacklisted", self.hb.close())  # the reason refines the refusal
        self.assertEqual(len(self._refusal_logs()), 1)

    def test_blocked_survives_a_failed_reason_lookup(self):
        def boom(n):
            self.in_request.set()
            raise ConnectionError("round_status down")

        self._start(boom, heartbeat=self.BLOCKED)
        self.hb._t.join(5)
        self.assertFalse(self.hb._t.is_alive())
        self.assertTrue(self.hb.should_stop())
        self.assertEqual(self.hb.close(), "coordinator rejected: client blocked by the coordinator")
        self.assertEqual(len(self._refusal_logs()), 1)

    def test_reason_arriving_after_close_keeps_the_recorded_refusal(self):
        self.hb.JOIN_TIMEOUT = 0.05
        self._start(self._blocked_until(self.release), heartbeat=self.BLOCKED)
        self.assertTrue(self.in_request.wait(5))
        self.assertEqual(self.hb.close(), "coordinator rejected: client blocked by the coordinator")
        self.release.set()
        self.hb._t.join(5)
        self.assertEqual(
            self.hb.rejected, "coordinator rejected: client blocked by the coordinator"
        )  # closed: not rewritten
        self.assertEqual(len(self._refusal_logs()), 1)

    def test_close_on_unstarted_or_own_thread_does_not_hang(self):
        self.assertIsNone(self.hb.close())  # never started: no join
        result = []
        hb2 = client.heartbeat.HeartbeatManager(SERVER, {}, 1, threading.Event(), self.emit)
        hb2._t = threading.Thread(target=lambda: result.append(hb2.close()), daemon=True)
        hb2.start()
        hb2._t.join(5)  # close() from the heartbeat thread itself must not self-join
        self.assertFalse(hb2._t.is_alive())
        self.assertEqual(result, [None])

    def test_refusal_after_commit_is_still_reported(self):
        # the hand-over transfers the file, not the right to report a refusal received before the round closed
        self.assertTrue(self.hb.commit())
        self.assertTrue(self.hb._reject("coordinator rejected: after hand-over"))
        self.assertEqual(self.hb.close(), "coordinator rejected: after hand-over")
        self.assertFalse(self.hb._reject("coordinator rejected: after close"))  # closed: only the next round sees it
        self.assertEqual(self.hb.rejected, "coordinator rejected: after hand-over")

    def test_commit_after_refusal_fails(self):
        self.assertTrue(self.hb._reject("coordinator rejected: early"))
        self.assertFalse(self.hb.commit())
        self.assertEqual(self.hb.close(), "coordinator rejected: early")


class UploadHandOver(unittest.TestCase):
    """_submit_delta_background with a refusal before / while waiting for / after the hand-over to the uploader."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="crowdgpt-upload-", dir=_TMP))
        self.delta = self.dir / "delta-this-round.gz"
        self.delta.write_bytes(b"delta")
        self.token_file = self.dir / "auth_token.json"
        self.token_file.write_text('{"token": "tok"}')
        self.se = threading.Event()
        self.emit = _Events()
        self.hb = client.heartbeat.HeartbeatManager(
            SERVER, {}, 1, self.se, self.emit
        )  # not started: _reject() stands in for its thread
        self.uploaded = []
        self.upload_gate = threading.Event()
        self.upload_entered = threading.Event()

        def fake_upload(srv, h, path, size, meta, emit, se):
            self.uploaded.append(path)
            self.upload_entered.set()
            self.upload_gate.wait(5)

        for target, name, kw in (
            (client.upload, "_upload_delta_file", {"side_effect": fake_upload}),
            (client.storage, "AUTH_TOKEN_FILE", {"new": self.token_file}),
            (client.upload, "_upload_thread", {"new": None}),
            (client.time, "sleep", {"side_effect": lambda *_: _real_sleep(0.002)}),
        ):
            p = mock.patch.object(target, name, **kw)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.upload_gate.set)

    def _submit(self):
        client.upload._submit_delta_background(SERVER, {}, str(self.delta), 5, {}, self.emit, self.se, hb=self.hb)

    def _assert_discarded(self):
        self.assertEqual(self.uploaded, [], "no new upload may start after a refusal")
        self.assertFalse(self.delta.exists(), "this round's file was not handed over and must be deleted")
        self.assertTrue(self.token_file.exists())
        self.assertIn("Coordinator refused this client; delta discarded, no upload.", self.emit.logs())

    def test_refusal_during_delta_preparation(self):
        self.hb._reject("coordinator rejected: HTTP 403 — subnet temporarily blacklisted")
        self._submit()
        self._assert_discarded()

    def test_refusal_while_waiting_for_previous_upload(self):
        prev_file = self.dir / "delta-previous-round.gz"
        prev_file.write_bytes(b"prev")
        prev_done = threading.Event()
        prev = threading.Thread(target=lambda: prev_done.wait(5), daemon=True)
        prev.start()
        self.addCleanup(lambda: (prev_done.set(), prev.join(5)))
        client.upload._upload_thread = prev
        waiting = threading.Event()

        def emit(ev, data=None):
            self.emit(ev, data)
            if ev == "log" and "Previous upload still in progress" in str(data):
                waiting.set()

        t = threading.Thread(
            target=lambda: client.upload._submit_delta_background(
                SERVER, {}, str(self.delta), 5, {}, emit, self.se, hb=self.hb
            )
        )
        t.start()
        self.assertTrue(waiting.wait(5))
        self.hb._reject("coordinator rejected: HTTP 403 — subnet temporarily blacklisted")
        t.join(5)
        self.assertFalse(t.is_alive())
        self._assert_discarded()
        # the previous round's upload is neither cancelled nor robbed of its file
        self.assertTrue(prev.is_alive())
        self.assertIs(client.upload._upload_thread, prev)
        self.assertTrue(prev_file.exists())

    def test_handed_over_file_is_left_to_the_uploader(self):
        self._submit()
        self.assertTrue(self.upload_entered.wait(5), "the uploader thread never started")
        self.assertEqual(self.uploaded, [str(self.delta)])
        uploader = client.upload._upload_thread
        self.assertTrue(self.hb._reject("coordinator rejected: after hand-over"))  # still reported...
        self.assertEqual(self.hb.close(), "coordinator rejected: after hand-over")
        self.assertTrue(
            self.delta.exists(), "a handed-over file belongs to the uploader"
        )  # ...but the upload is untouched
        self.assertTrue(uploader.is_alive(), "the started upload must not be cancelled")
        self.upload_gate.set()
        uploader.join(5)
        self.assertFalse(uploader.is_alive())


class DeltaFileOwnership(unittest.TestCase):
    """Real prune_hf_cache() and the real uploader: who may delete a delta file, and when."""

    def setUp(self):
        self.ckpt = Path(tempfile.mkdtemp(prefix="crowdgpt-ckpt-", dir=_TMP))
        p = mock.patch.object(client.storage, "CHECKPOINT_DIR", self.ckpt)
        p.start()
        self.addCleanup(p.stop)
        self.old_delta = self.ckpt / "delta-previous-round.gz"
        self.old_delta.write_bytes(b"prev")
        two_hours_ago = time.time() - 2 * 3600
        os.utime(self.old_delta, (two_hours_ago, two_hours_ago))
        self.finish = threading.Event()
        self.addCleanup(self.finish.set)

    def _active_upload(self):
        t = threading.Thread(target=lambda: threading.Event.wait(self.finish, 10), daemon=True)
        t.start()
        self.addCleanup(lambda: (self.finish.set(), t.join(5)))
        p = mock.patch.object(client.upload, "_upload_thread", t)
        p.start()
        self.addCleanup(p.stop)
        return t

    def test_prune_keeps_an_old_delta_while_an_upload_runs(self):
        self._active_upload()
        client.hf_cache.prune_hf_cache()
        self.assertTrue(self.old_delta.exists(), "a slow upload's file must not be pruned under it")

    def test_prune_still_removes_stale_deltas_when_idle(self):
        fresh = self.ckpt / "delta-fresh.gz"
        fresh.write_bytes(b"new")
        with mock.patch.object(client.upload, "_upload_thread", None):
            client.hf_cache.prune_hf_cache()
        self.assertFalse(self.old_delta.exists())
        self.assertTrue(fresh.exists())

    def test_refused_round_cleanup_keeps_the_previous_upload_file(self):
        # the wrapper's finally runs the real prune_hf_cache() before raising the refusal
        self._active_upload()
        hb_cls = WrapperPropagation._RejectedHeartbeat
        with (
            mock.patch.object(client.round_wait, "wait_for_round", return_value=ROUND_OK),
            mock.patch.object(client.heartbeat, "HeartbeatManager", hb_cls),
            mock.patch.object(client.task_fetch, "fetch_task_metadata", return_value=None),
        ):
            with self.assertRaises(client.errors.CoordinatorRejected):
                client.rounds.run_single_round_wrapper(SERVER, "tok", threading.Event(), _Events())
        self.assertTrue(self.old_delta.exists())

    def test_real_uploader_deletes_its_file_after_success_or_failure(self):
        for status, expected_log in ((200, "✅ Submitted successfully!"), (400, "❌ Round lost")):
            with self.subTest(status=status):
                delta = self.ckpt / f"delta-upload-{status}.gz"
                delta.write_bytes(b"delta")
                emit = _Events()
                with mock.patch.object(
                    client.requests, "post", return_value=_response(status, {"detail": "bad"} if status != 200 else {})
                ):
                    client.upload._upload_delta_file(SERVER, {}, str(delta), 5, {}, emit, threading.Event())
                self.assertFalse(delta.exists(), "the uploader owns the file and removes it when done")
                self.assertTrue(any(expected_log in l for l in emit.logs()), emit.logs())


class WrapperPropagation(unittest.TestCase):
    """run_single_round_wrapper turns a heartbeat refusal into CoordinatorRejected in the calling thread."""

    class _RejectedHeartbeat(_NoHeartbeat):
        def __init__(self, *a, **k):
            super().__init__()
            self.rejected = "coordinator rejected: HTTP 403 — subnet temporarily blacklisted"

        def should_stop(self):
            return True

    def _run(self, fetch_md, hb_cls, se=None):
        with (
            mock.patch.object(client.round_wait, "wait_for_round", return_value=ROUND_OK),
            mock.patch.object(client.heartbeat, "HeartbeatManager", hb_cls),
            mock.patch.object(client.hf_cache, "prune_hf_cache"),
            mock.patch.object(client.upload, "_submit_delta_background") as submit,
            mock.patch.object(client.task_fetch, "fetch_task_metadata", side_effect=fetch_md),
        ):
            try:
                return client.rounds.run_single_round_wrapper(SERVER, "tok", se or threading.Event(), _Events())
            finally:
                submit.assert_not_called()

    def _raised(self, *a, **k):
        try:
            self._run(*a, **k)
        except BaseException as e:
            return type(e)  # a stray KeyboardInterrupt must fail this test, not the run
        return None

    def test_heartbeat_abort_keyboardinterrupt_raises(self):
        # fetch_task aborts a weight download with KeyboardInterrupt when hb.should_stop() (se not set)
        def abort(*a, **k):
            raise KeyboardInterrupt("Stop requested")

        self.assertIs(self._raised(abort, self._RejectedHeartbeat), client.errors.CoordinatorRejected)

    def test_user_stop_wins(self):
        se = threading.Event()
        se.set()

        def abort(*a, **k):
            raise KeyboardInterrupt("Stop requested")

        self.assertIs(self._raised(abort, self._RejectedHeartbeat, se=se), KeyboardInterrupt)

    def test_early_return_raises(self):
        with self.assertRaises(client.errors.CoordinatorRejected) as cm:
            self._run(lambda *a, **k: None, self._RejectedHeartbeat)
        self.assertEqual(cm.exception.status, 403)
        self.assertIn("subnet temporarily blacklisted", str(cm.exception))

    def test_other_error_is_named_and_chained(self):
        def boom(*a, **k):
            raise RuntimeError("mid-round failure")

        with self.assertRaises(client.errors.CoordinatorRejected) as cm:
            self._run(boom, self._RejectedHeartbeat)
        self.assertIn("subnet temporarily blacklisted", str(cm.exception))
        self.assertIn("the round had also failed: RuntimeError: mid-round failure", str(cm.exception))
        self.assertIsInstance(cm.exception.__context__, RuntimeError)  # original traceback kept

    def test_other_exits_are_never_replaced(self):
        for original in (
            client.errors.CoordinatorRejected("update required: HTTP 426", status=426),
            SystemExit("exit"),
            GeneratorExit("gen"),
        ):
            with self.subTest(kind=type(original).__name__):

                def boom(*a, _orig=original, **k):
                    raise _orig

                try:
                    self._run(boom, self._RejectedHeartbeat)
                except BaseException as got:
                    self.assertIs(got, original)
                else:
                    self.fail("exception lost")

    def test_keyboardinterrupt_without_refusal_is_untouched(self):
        def interrupt(*a, **k):
            raise KeyboardInterrupt("Stop requested")

        self.assertIs(self._raised(interrupt, _NoHeartbeat), KeyboardInterrupt)

    def test_user_stop_with_normal_return_is_not_overridden(self):
        se = threading.Event()
        se.set()
        self.assertIsNone(self._raised(lambda *a, **k: None, self._RejectedHeartbeat, se=se))

    def test_user_stop_keeps_original_error(self):
        se = threading.Event()
        se.set()

        def boom(*a, **k):
            raise RuntimeError("mid-round failure")

        self.assertIs(self._raised(boom, self._RejectedHeartbeat, se=se), RuntimeError)

    def test_auth_rejected_wins(self):
        def boom(*a, **k):
            raise client.errors.AuthRejected("auth rejected: HTTP 401")

        with self.assertRaises(client.errors.AuthRejected):
            self._run(boom, self._RejectedHeartbeat)

    def test_no_rejection_returns_normally(self):
        self.assertIsNone(self._run(lambda *a, **k: None, _NoHeartbeat))

    def test_coordinator_cancels_download_without_cancelling_session(self):
        class Cutoff(_NoHeartbeat):
            def should_stop(self):
                return True

        def interrupt(*a, **k):
            raise KeyboardInterrupt("Stop requested")

        stop = threading.Event()
        self.assertFalse(self._run(interrupt, Cutoff, se=stop))
        self.assertFalse(stop.is_set())


class CohortHardware(unittest.TestCase):
    def test_cpu_fallback_obeys_the_task_policy(self):
        for allowed in (False, True):
            with self.subTest(allowed=allowed), mock.patch.object(client.accel, "_clear_accel_cache"):
                model = mock.Mock(backend_name="CUDA", loss_chunk_hint=16)
                model.main_device.type = "cuda"
                ladder = client.degrade_ladder.DegradeLadder(model, allow_cpu_fallback=allowed)
                ladder.stage = 5
                if allowed:
                    self.assertTrue(ladder.step_down(_Events()))
                    model.to_cpu_only.assert_called_once()
                else:
                    with self.assertRaises(client.errors.CohortAbort):
                        ladder.step_down(_Events())
                    model.to_cpu_only.assert_not_called()

    def test_optimizer_negotiation(self):
        for available in (False, True):
            with mock.patch.object(client.optim_capability, "_optimizer_8bit_available", return_value=available):
                for name in ("adamw_fp32", "adamw32"):
                    self.assertEqual(client.task_meta._cohort_optimizer(name, _Events()), "adamw32")
                for name in ("any", None, "future-mode"):
                    self.assertIsNone(client.task_meta._cohort_optimizer(name, _Events()))
                for name in ("adamw8", "adamw8bit"):
                    if available:
                        self.assertEqual(client.task_meta._cohort_optimizer(name, _Events()), "adamw8bit")
                    else:
                        with self.assertRaises(client.errors.CohortAbort):
                            client.task_meta._cohort_optimizer(name, _Events())


class GuiLoop(unittest.TestCase):
    """Api._rs (the GUI training loop) must stop instead of announcing 'Round complete' and relaunching."""

    MAX_ROUNDS = 3  # safety net so a regression fails instead of looping forever

    def setUp(self):
        self.token_file = Path(_TMP) / "auth_token.json"
        self.token_file.write_text('{"token": "tok"}')
        self.api = client.jsapi.Api.__new__(
            client.jsapi.Api
        )  # skip __init__: no backend probing, no saved-session files
        self.api.emit = self.events = _Events()
        self.api.stop_event = threading.Event()
        self.api.auth_token = "tok"
        self.api.server_url = SERVER
        self.api.selected_backend = "cpu"
        self.api.vram_gb = 0.0
        self.api.no_tokenizer = True  # Keep the preview loader out of mocked training rounds.
        self.api._check_updates_between_rounds = mock.MagicMock()
        self.rounds = 0
        self.patched = {}
        for p in (
            mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT),
            mock.patch.multiple(client.vram_budget, apply_vram_override=mock.DEFAULT),
            mock.patch.multiple(client.hf_cache, prune_hf_cache=mock.DEFAULT),
            mock.patch.multiple(client.upload, _submit_delta_background=mock.DEFAULT),
            mock.patch.multiple(client.storage, AUTH_TOKEN_FILE=self.token_file),
        ):
            self.patched.update(p.start())
            self.addCleanup(p.stop)
        self.sleep = _fast_sleep(self.api.stop_event)
        p = mock.patch.object(client.time, "sleep", side_effect=self.sleep)
        p.start()
        self.addCleanup(p.stop)

    def _run(self, round_fn):
        def wrapper(*a, **k):
            self.rounds += 1
            if self.rounds >= self.MAX_ROUNDS:
                self.api.stop_event.set()
            return round_fn(*a, **k)

        with mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=wrapper):
            self.api._rs()

    def _run_real_round(self, response):
        """Drive the real run_single_round_wrapper up to the /fl/task request, answered with `response`."""
        real = client.rounds.run_single_round_wrapper
        with (
            mock.patch.object(client.round_wait, "wait_for_round", return_value=ROUND_OK),
            mock.patch.object(client.heartbeat, "HeartbeatManager", _NoHeartbeat),
            mock.patch.object(client.requests, "get", return_value=response),
        ):
            self._run(real)

    def _run_routed(self, routes, hb_cls=None):
        self.router = _Router(routes)
        with (
            mock.patch.object(client.requests, "get", side_effect=self.router),
            mock.patch.object(client.heartbeat, "HeartbeatManager", hb_cls or client.heartbeat.HeartbeatManager),
        ):
            self._run(client.rounds.run_single_round_wrapper)

    def _final_message(self):
        return [l for l in self.events.logs() if l.startswith("⛔") and "Training stopped" in l]

    def _assert_stopped_keeping_session(self, reason=None, update_check=False):
        self.assertFalse(self.sleep.expired(), "hit the test deadline instead of stopping")
        self.assertEqual(self.rounds, 1, "the loop must not relaunch after a refusal")
        logs = self.events.logs()
        self.assertFalse(
            any("Round complete" in l or "Round failed" in l or "stopped by user" in l for l in logs), logs
        )
        self.assertNotIn("logged_out", self.events.names())
        self.assertEqual(self.api.auth_token, "tok")
        self.assertTrue(self.token_file.exists())
        self.assertIn(("status", "idle"), self.events.items)
        self.patched["_submit_delta_background"].assert_not_called()
        final = self._final_message()
        self.assertEqual(len(final), 1, final)
        self.assertNotIn("permanent", final[0].lower())
        if reason:
            self.assertIn(reason, final[0])
        self.assertEqual(self.api._check_updates_between_rounds.call_count, 1 if update_check else 0)
        return final[0]

    def test_cpu_8bit_task_stops_before_loading_weights(self):
        meta = {
            "taskId": "unit",
            "weights": {"source": "huggingface"},
            "crossCheck": {
                "enabled": True,
                "targetSeed": 1,
                "targetLocalSteps": 125,
                "targetBatchSize": 2,
                "targetAccumSteps": 8,
                "targetAutocast": "fp32",
                "targetOptimizer": "adamw8bit",
            },
        }
        with (
            mock.patch.object(client.device_state, "train_backend", "CPU"),
            mock.patch.object(client.weights, "fetch_weights_from_hf") as hf,
            mock.patch.object(client.task_fetch, "fetch_task") as coordinator,
        ):
            self._run_real_round(_response(200, meta, {"content-type": "application/json"}))
        self.assertEqual(self.rounds, 1)
        hf.assert_not_called()
        coordinator.assert_not_called()
        self.assertIn(("status", "idle"), self.events.items)
        self.assertTrue(any("AdamW8bit" in msg and "CPU" in msg for msg in self.events.logs()))
        self.assertFalse(any("Round complete" in msg for msg in self.events.logs()))
        self.patched["_submit_delta_background"].assert_not_called()

    def test_replacement_task_is_checked_before_decoding_weights(self):
        new_task = {
            "taskId": "two",
            "crossCheck": {
                "enabled": True,
                "targetSeed": 2,
                "targetLocalSteps": 125,
                "targetBatchSize": 2,
                "targetAccumSteps": 8,
                "targetAutocast": "fp32",
                "targetOptimizer": "adamw8",
            },
        }
        with (
            mock.patch.object(client.device_state, "train_backend", "CPU"),
            mock.patch.object(client.task_fetch, "fetch_task", return_value=(new_task, b"")) as fetch,
            mock.patch.object(client.dense_delta, "_bf16_from_bytes") as decode,
        ):
            self._run_real_round(_response(200, {"taskId": "one"}, {"content-type": "application/json"}))
        fetch.assert_called_once()
        decode.assert_not_called()
        self.assertEqual(self.rounds, 1)
        self.assertTrue(any("AdamW8bit" in msg for msg in self.events.logs()))
        self.patched["_submit_delta_background"].assert_not_called()

    def test_fl_task_403_stops_loop_and_shows_reason(self):
        for raw, shown in REASONS_403:
            with self.subTest(reason=raw):
                self.setUp()
                self._run_real_round(_resp_403(raw))
                final = self._assert_stopped_keeping_session(shown)
                self.assertNotIn("update", final.lower())

    def test_fl_task_426_stops_loop_shows_message_and_checks_update(self):
        self.api._check_updates_between_rounds.side_effect = lambda: self.events("update_check")
        self._run_real_round(_resp_426())
        self._assert_stopped_keeping_session("Client 3.1 is too old; update to 9.9+", update_check=True)
        # Start must not be re-enabled (status idle) while the update check is still running
        self.assertGreater(self.events.items.index(("status", "idle")), self.events.names().index("update_check"))

    def test_heartbeat_block_during_weight_download_stops(self):
        self._run_routed(_block_during_weight_stream(self.api.stop_event), hb_cls=_FastHeartbeat)
        self._assert_stopped_keeping_session("subnet temporarily blacklisted")

    def test_round_status_403_stops_loop(self):
        for raw, shown in REASONS_403:
            with self.subTest(reason=raw):
                self.setUp()
                self._run_routed({"/fl/round_status": _resp_403(raw)})
                self._assert_stopped_keeping_session(shown)
                self.assertEqual(self.router.calls, ["/fl/round_status"])

    def test_heartbeat_block_mid_round_stops_without_upload(self):
        self._run_routed(
            {
                "/fl/round_status": lambda n: (
                    _response(200, ROUND_OK) if n == 1 else _resp_403("subnet temporarily blacklisted")
                ),
                "/fl/heartbeat": _response(200, {"status": "blocked"}),
                "/fl/task": _resp_wait(),
            }
        )
        self._assert_stopped_keeping_session("subnet temporarily blacklisted")
        self.assertGreaterEqual(self.router.count("/fl/heartbeat"), 1)

    def test_heartbeat_block_without_reason(self):
        self._run_routed(
            {
                "/fl/round_status": _response(200, ROUND_OK),
                "/fl/heartbeat": _response(200, {"status": "blocked"}),
                "/fl/task": _resp_wait(),
            }
        )
        self._assert_stopped_keeping_session("client blocked by the coordinator")

    def test_auth_rejected_still_logs_out(self):
        def boom(*a, **k):
            raise client.errors.AuthRejected("auth rejected: HTTP 401")

        self._run(boom)
        self.assertEqual(self.rounds, 1)
        self.assertIn("logged_out", self.events.names())
        self.assertIsNone(self.api.auth_token)
        self.assertFalse(self.token_file.exists())

    def test_arch_incompatible_still_stops(self):
        def boom(*a, **k):
            raise client.errors.ArchIncompatible("GPU 0 has no matching kernels")

        self._run(boom)
        self.assertEqual(self.rounds, 1)
        self.assertNotIn("logged_out", self.events.names())

    def test_other_errors_still_relaunch(self):
        def boom(*a, **k):
            raise RuntimeError("transient")

        self._run(boom)
        self.assertEqual(self.rounds, self.MAX_ROUNDS)
        self.assertTrue(any("Round failed: transient" in l for l in self.events.logs()))
        self.assertEqual(self.api.auth_token, "tok")

    def test_successful_round_relaunches(self):
        self._run(lambda *a, **k: None)
        self.assertEqual(self.rounds, self.MAX_ROUNDS)
        self.assertTrue(any("Round complete" in l for l in self.events.logs()))


class Cli(unittest.TestCase):
    """_run_headless exits with 7 on a refusal and never reports success (0) for a blocked round."""

    def test_refusal_after_hand_over_before_close_exits_7_with_rounds_1(self):
        # Last (only) round: the delta is handed to the uploader, then - while close() is ending the round - the
        # heartbeat receives a 403. The refusal must still give exit 7; the started upload and its file are untouched.
        main, made = threading.current_thread(), []
        hb_entered, committed = threading.Event(), threading.Event()

        class HB(client.heartbeat.HeartbeatManager):
            def __init__(s, *a, **k):
                super().__init__(*a, **k)
                s.shutdown = _FastEvent()
                made.append(s)

            def commit(s):
                ok = super().commit()
                committed.set()
                return ok

        def round_status(n):
            if threading.current_thread() is main:
                return _response(200, ROUND_OK)
            hb_entered.set()
            threading.Event.wait(committed, 5)  # after the hand-over...
            threading.Event.wait(made[-1].shutdown, 5)  # ...and once close() has started
            return _resp_403("subnet temporarily blacklisted")

        delta = Path(_TMP) / "delta-last-round.gz"
        uploaded, upload_gate, file_seen_by_uploader = [], threading.Event(), []

        def fake_upload(srv, h, path, size, meta, emit, se):
            uploaded.append(path)
            threading.Event.wait(upload_gate, 10)
            file_seen_by_uploader.append(Path(path).exists())

        def end_of_training(srv, h, se, emit, hb=None, **_kw):
            # stands in for a finished training run: write the delta, hand it over, end the round
            self.assertTrue(threading.Event.wait(hb_entered, 5), "heartbeat check never started")
            delta.write_bytes(b"delta")
            client.upload._submit_delta_background(srv, h, str(delta), 5, {}, emit, se, hb=hb)

        real_join = client.upload._join_upload

        def join_upload(*a, **k):
            upload_gate.set()
            return real_join(*a, **k)

        self.addCleanup(lambda: (upload_gate.set(), delta.unlink(missing_ok=True)))
        with (
            mock.patch.object(client.task_fetch, "fetch_task_metadata", side_effect=end_of_training),
            mock.patch.object(client.upload, "_upload_delta_file", side_effect=fake_upload),
            mock.patch.object(client.upload, "_upload_thread", None),
            mock.patch.object(client.upload, "_join_upload", side_effect=join_upload),
        ):
            rc = self._run_cli(
                {"/fl/round_status": round_status, "/fl/heartbeat": _response(200, {"status": "ok"})},
                rounds=1,
                hb_cls=HB,
                real_submit=True,
            )
            uploader = client.upload._upload_thread
        self.assertEqual(rc, 7, "a refusal received before the last round closed must not end in success")
        self.assertEqual(uploaded, [str(delta)], "the delta was handed over before the refusal")
        self.assertEqual(file_seen_by_uploader, [True], "the handed-over file must not be deleted by the round")
        self.assertFalse(uploader.is_alive(), "the CLI waits for the upload instead of killing it")
        self.assertTrue(any("delta already handed to the uploader is left to finish" in l for l in self.events.logs()))

    def test_known_limitation_refusal_after_close_timeout_on_last_round_exits_0(self):
        # NOT solved (documented limitation): if the heartbeat's 403 arrives only after close() gave up waiting
        # (JOIN_TIMEOUT), the closed last round can't be changed and the CLI exits 0. With more rounds left, the
        # next wait_for_round gets the 403 and exits 7 (see the test above with rounds=2).
        release = threading.Event()
        self.addCleanup(release.set)

        def hb_round_status():
            threading.Event.wait(release, 30)
            return _resp_403("subnet temporarily blacklisted")

        rc = self._run_cli(self._race_routes(hb_round_status), rounds=1, hb_cls=self._capturing_hb(join_timeout=0.05))
        self.assertEqual(rc, 0)
        release.set()
        self.hbs[0]._t.join(5)
        self.assertIsNone(self.hbs[0].rejected)

    def _run_cli(self, routes, rounds=1, hb_cls=None, real_submit=False):
        control = client.run_control.HeadlessRunControl(None)
        control.halt_event = _FastEvent()  # the 10 s pause between CLI rounds becomes 10 ms
        if callable(routes):
            routes = routes(control.halt_event)
        self.router = _Router(routes)
        self.events = _Events()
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
            rounds=rounds,
            no_update=True,
        )
        patched = {
            client.backend_setup: dict(_do_backend_setup=mock.DEFAULT),
            client.vram_budget: dict(apply_vram_override=mock.DEFAULT),
            client.hf_cache: dict(prune_hf_cache=mock.DEFAULT),
            client.update_policy: dict(_check_updates_between_rounds=mock.DEFAULT),
            client.accounts: dict(_clear_saved_token_if_matches=mock.DEFAULT),
        }
        if not real_submit:
            patched[client.upload] = dict(_submit_delta_background=mock.DEFAULT)
        m = {}
        with (
            contextlib.ExitStack() as stack,
            mock.patch.object(client.headless.signal, "signal") as sig,
            mock.patch.object(client.time, "sleep", side_effect=(sleep := _fast_sleep(control.halt_event))),
            mock.patch.object(client.requests, "get", side_effect=self.router),
            mock.patch.object(client.heartbeat, "HeartbeatManager", hb_cls or client.heartbeat.HeartbeatManager),
        ):
            for module, names in patched.items():
                m.update(stack.enter_context(mock.patch.multiple(module, **names)))
            rc = client.headless._run_headless(args, self.events, control=control)
        self.assertTrue(sig.called)  # handlers were "installed" on the mock, not in the test process
        self.assertFalse(sleep.expired(), "hit the test deadline instead of stopping")
        if not real_submit:
            m["_submit_delta_background"].assert_not_called()
        m["_clear_saved_token_if_matches"].assert_not_called()
        return rc

    def test_cohort_memory_abort_drains_earlier_upload_and_exits_6(self):
        with (
            mock.patch.object(
                client.rounds, "run_single_round_wrapper", side_effect=client.errors.CohortAbort("GPU memory exhausted")
            ) as run,
            mock.patch.object(client.upload, "_join_upload") as drain,
        ):
            rc = self._run_cli({}, rounds=2)
        self.assertEqual(rc, 6)
        run.assert_called_once()
        drain.assert_called_once()
        self.assertTrue(any("GPU memory exhausted" in msg for msg in self.events.logs()))

    def test_round_status_403_exits_7(self):
        rc = self._run_cli({"/fl/round_status": _resp_403("subnet temporarily blacklisted")})
        self.assertEqual(rc, 7)
        self.assertTrue(any("subnet temporarily blacklisted" in l for l in self.events.logs()))

    def test_heartbeat_block_mid_round_exits_7(self):
        rc = self._run_cli(
            {
                "/fl/round_status": lambda n: (
                    _response(200, ROUND_OK) if n == 1 else _resp_403("subnet temporarily blacklisted")
                ),
                "/fl/heartbeat": _response(200, {"status": "blocked"}),
                "/fl/task": _resp_wait(),
            }
        )
        self.assertEqual(rc, 7)

    def test_heartbeat_block_during_weight_download_exits_7(self):
        rc = self._run_cli(_block_during_weight_stream, hb_cls=_FastHeartbeat)
        self.assertEqual(rc, 7)
        self.assertTrue(any("subnet temporarily blacklisted" in l for l in self.events.logs()))

    def test_fl_task_403_and_426_exit_7(self):
        for name, resp in (("403", _resp_403("subnet temporarily blacklisted")), ("426", _resp_426())):
            with self.subTest(status=name):
                rc = self._run_cli(
                    {
                        "/fl/round_status": _response(200, ROUND_OK),
                        "/fl/heartbeat": _response(200, {"status": "ok"}),
                        "/fl/task": resp,
                    }
                )
                self.assertEqual(rc, 7)

    def _race_routes(self, hb_round_status, main_round_status=lambda n: _response(200, ROUND_OK)):
        """round_status answered per caller: the CLI thread (wait_for_round) vs. the heartbeat thread."""
        main, main_calls, hb_entered = threading.current_thread(), [], threading.Event()

        def round_status(n):
            if threading.current_thread() is main:
                main_calls.append(1)
                return main_round_status(len(main_calls))
            hb_entered.set()
            return hb_round_status()

        def task(n):  # handshake: the round may only end once the heartbeat check is in flight
            if n == 1:
                self.assertTrue(threading.Event.wait(hb_entered, 5), "heartbeat check never started")
            return _response(404)  # three 4xx -> the round ends normally, without a task

        return {"/fl/round_status": round_status, "/fl/heartbeat": _response(200, {"status": "ok"}), "/fl/task": task}

    def _capturing_hb(self, join_timeout=None):
        made = self.hbs = []

        class HB(client.heartbeat.HeartbeatManager):
            def __init__(s, *a, **k):
                super().__init__(*a, **k)
                s.shutdown = _FastEvent()
                made.append(s)
                if join_timeout is not None:
                    s.JOIN_TIMEOUT = join_timeout

        return HB

    def test_refusal_at_round_end_exits_7(self):
        # The heartbeat's 403 lands exactly while the round is closing (after hb.close() asked it to stop).
        def hb_round_status():
            threading.Event.wait(self.hbs[-1].shutdown, 5)
            return _resp_403("subnet temporarily blacklisted")

        rc = self._run_cli(self._race_routes(hb_round_status), hb_cls=self._capturing_hb())
        self.assertEqual(rc, 7, "a refusal recorded before the round closed must not end in success")
        self.assertFalse(self.hbs[0]._t.is_alive())

    def test_refusal_after_join_timeout_is_dropped_and_next_round_exits_7(self):
        # The heartbeat check is still hanging when the round closes (join times out); its late 403 must not
        # change the closed round. The next round's wait_for_round sees the block and exits 7.
        release = threading.Event()
        self.addCleanup(release.set)

        def hb_round_status():
            threading.Event.wait(release, 30)
            return _resp_403("subnet temporarily blacklisted")

        routes = self._race_routes(
            hb_round_status,
            lambda n: _response(200, ROUND_OK) if n == 1 else _resp_403("subnet temporarily blacklisted"),
        )
        rc = self._run_cli(routes, rounds=2, hb_cls=self._capturing_hb(join_timeout=0.05))
        self.assertEqual(rc, 7)
        hb = self.hbs[0]
        self.assertTrue(hb._t.is_alive(), "the late check must still be running when the CLI returns")
        release.set()
        hb._t.join(5)
        self.assertFalse(hb._t.is_alive())
        self.assertIsNone(hb.rejected)
        self.assertFalse(any("refused this client during the round" in l for l in self.events.logs()))

    def test_refusal_waits_for_previous_upload_before_exit_7(self):
        # A daemon upload from an earlier round must not be killed by the process exit that follows rc 7.
        prev_file = Path(_TMP) / "delta-previous-round.gz"
        prev_file.write_bytes(b"prev")
        started, finish, done = threading.Event(), threading.Event(), threading.Event()

        def previous_upload():
            started.set()
            threading.Event.wait(finish, 10)
            done.set()

        prev = threading.Thread(target=previous_upload, daemon=True)
        prev.start()
        self.assertTrue(started.wait(5))
        self.addCleanup(lambda: (finish.set(), prev.join(5), prev_file.unlink(missing_ok=True)))
        joining = []
        real_join = client.upload._join_upload

        def join_upload(*a, **k):  # the CLI must be waiting for the upload before it may finish
            joining.append(1)
            finish.set()
            return real_join(*a, **k)

        with (
            mock.patch.object(client.upload, "_upload_thread", prev),
            mock.patch.object(client.upload, "_join_upload", side_effect=join_upload),
        ):
            rc = self._run_cli({"/fl/round_status": _resp_403("subnet temporarily blacklisted")})
        self.assertEqual(rc, 7)
        self.assertEqual(joining, [1])
        self.assertTrue(done.is_set(), "rc 7 was returned before the previous upload finished")
        self.assertTrue(prev_file.exists(), "the previous round's file is not ours to delete")

    def test_normal_round_still_exits_0(self):
        rc = self._run_cli(
            {
                "/fl/round_status": _response(200, ROUND_OK),
                "/fl/heartbeat": _response(200, {"status": "ok"}),
                "/fl/task": _response(404),  # three 4xx -> no task this round, round ends normally
            }
        )
        self.assertEqual(rc, 0)


class RoundDeadline(unittest.TestCase):
    def test_waits_for_next_round_at_upload_cutoff(self):
        next_round = {**ROUND_OK, "current_round": 2}
        for maximum, elapsed in ((2.0, 1.95), (3.0, 2.95), (0.20, 0.15)):
            with self.subTest(maximum=maximum, elapsed=elapsed):
                closing = _response(200, {**ROUND_OK, "max_round_hours": maximum, "round_elapsed_hours": elapsed})
                emit = _Events()
                with (
                    mock.patch.object(client.time, "sleep"),
                    mock.patch.object(client.requests, "get", side_effect=[closing, _response(200, next_round)]) as get,
                ):
                    self.assertEqual(client.round_wait.wait_for_round(SERVER, {}, _FastEvent(), emit), next_round)
                self.assertEqual(get.call_count, 2)
                self.assertTrue(any("upload cutoff" in line for line in emit.logs()))

    def test_starts_when_more_than_three_minutes_remain(self):
        status = {**ROUND_OK, "round_elapsed_hours": 1.949}
        with mock.patch.object(client.requests, "get", return_value=_response(200, status)) as get:
            self.assertEqual(client.round_wait.wait_for_round(SERVER, {}, threading.Event(), _Events()), status)
        get.assert_called_once()


class TrainingRam(unittest.TestCase):
    def test_uses_the_tightest_visible_limit_with_reclaimable_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            membership = root / "membership"
            membership.write_text("0::/slice/job\n")
            leaf = root / "slice" / "job"
            leaf.mkdir(parents=True)
            for group, limit, usage, inactive in ((leaf, 1000, 850, 40), (leaf.parent, 2000, 1980, 90)):
                (group / "memory.max").write_text(str(limit))
                (group / "memory.current").write_text(str(usage))
                (group / "memory.stat").write_text(f"anon 100\ninactive_file {inactive}\n")
            self.assertEqual(client.offload_plan._cgroup_memory_headroom(root, membership), 110)
            (leaf.parent / "memory.max").write_text("max")
            self.assertEqual(client.offload_plan._cgroup_memory_headroom(root, membership), 190)
            (leaf / "memory.current").write_text("2000")
            self.assertEqual(client.offload_plan._cgroup_memory_headroom(root, membership), 0)
            (leaf / "memory.current").unlink()
            self.assertIsNone(client.offload_plan._cgroup_memory_headroom(root, membership))

    def test_availability_never_exceeds_either_limit(self):
        psutil = types.SimpleNamespace(virtual_memory=lambda: types.SimpleNamespace(available=100))
        with (
            mock.patch.dict(sys.modules, {"psutil": psutil}),
            mock.patch.object(client.sys, "platform", "linux"),
            mock.patch.object(client.offload_plan, "_cgroup_memory_headroom") as headroom,
        ):
            for limit, expected in ((None, 100), (200, 100), (70, 70)):
                headroom.return_value = limit
                self.assertEqual(client.offload_plan._available_training_ram(), expected)

    def test_ram_pressure_pauses_without_waiting_for_more_samples(self):
        stop = threading.Event()
        monitor = client.autopause.UserActivityMonitor(stop, _Events())
        monitor.interval_s = 0.01
        monitor.samples_needed = 9
        with mock.patch.object(client.offload_plan, "_available_training_ram", return_value=0):
            monitor.start()
            try:
                self.assertTrue(stop.wait(1))
            finally:
                monitor.stop()


class ChunkedHttpResponses(unittest.TestCase):
    def test_finalize_returns_permanent_error_with_details(self):
        stopped = threading.Event()
        events = _Events()
        refused = _response(400, {"detail": "Invalid delta"})
        refused.raise_for_status.side_effect = RuntimeError("400 Client Error")  # as requests does
        with mock.patch.object(client.requests, "post", return_value=refused) as post:
            response = client.transport._post_json_with_retry(
                SERVER + "/fl/submit/finalize", {}, {}, events, stopped, srv=SERVER
            )
        self.assertIs(response, refused)
        self.assertIn(f"❌ 400 refused by {SERVER}/fl/submit/finalize: Invalid delta", events.logs())
        post.assert_called_once()

    def test_transient_client_errors_still_retry(self):
        success = _response(200, {"status": "success"})
        for status in (408, 425):
            with self.subTest(status=status):
                stopped = mock.Mock(is_set=lambda: False, wait=lambda seconds: False)
                transient = _response(status)
                transient.raise_for_status.side_effect = RuntimeError(f"HTTP {status}")
                with mock.patch.object(client.requests, "post", side_effect=[transient, success]) as post:
                    response = client.transport._post_json_with_retry(
                        SERVER + "/fl/submit/finalize", {}, {}, _Events(), stopped, srv=SERVER
                    )
                self.assertIs(response, success)
                self.assertEqual(post.call_count, 2)

    def test_init_rejection_skips_chunks(self):
        refused = _response(403, {"detail": "Client refused"})
        refused.raise_for_status.side_effect = RuntimeError("403 Client Error")
        with tempfile.TemporaryDirectory() as tmp:
            delta = Path(tmp) / "delta.gz"
            delta.write_bytes(b"update")
            with mock.patch.object(client.requests, "post", return_value=refused) as post:
                self.assertIs(
                    client.chunked_upload._chunked_submit_once(SERVER, {}, delta, {}, _Events(), threading.Event(), 64),
                    refused,
                )
        post.assert_called_once()

    def test_transient_502_then_success_within_budget(self):
        # A Cloudflare 502 (origin down) is waited out, not raised after one try.
        stopped = mock.Mock(is_set=lambda: False, wait=lambda seconds: False)
        down = _response(502)
        success = _response(200, {"status": "success"})
        with mock.patch.object(client.requests, "post", side_effect=[down, success]) as post:
            response = client.transport._post_json_with_retry(
                SERVER + "/fl/submit/init", {}, {}, _Events(), stopped, srv=SERVER, budget_s=900
            )
        self.assertIs(response, success)
        self.assertEqual(post.call_count, 2)

    def test_persistent_524_returns_response_when_budget_spent(self):
        stopped = mock.Mock(is_set=lambda: False, wait=lambda seconds: False)
        with mock.patch.object(client.requests, "post", return_value=_response(524)) as post:
            response = client.transport._post_json_with_retry(
                SERVER + "/fl/submit/finalize", {}, {}, _Events(), stopped, srv=SERVER, budget_s=12
            )
        self.assertEqual(response.status_code, 524)
        self.assertEqual(post.call_count, 2)  # waits 5s, then 5+10s would pass the budget

    def test_network_errors_retry_until_budget_spent(self):
        stopped = mock.Mock(is_set=lambda: False, wait=lambda seconds: False)
        with mock.patch.object(client.requests, "post", side_effect=OSError("down")) as post:
            with self.assertRaises(RuntimeError):
                client.transport._post_json_with_retry(
                    SERVER + "/fl/submit/init", {}, {}, _Events(), stopped, srv=SERVER, budget_s=20
                )
        self.assertGreaterEqual(post.call_count, 4)

    def test_async_finalize_polls_until_result(self):
        stopped = mock.Mock(is_set=lambda: False, wait=lambda seconds: False)
        init = _response(200, {"uploadId": "up1"})
        chunk = _response(200, {"ok": True})
        accepted = _response(202, {"status": "finalizing"})
        still = _response(202, {"status": "finalizing"})
        done = _response(200, {"status": "success"})
        with tempfile.TemporaryDirectory() as tmp:
            delta = Path(tmp) / "delta.gz"
            delta.write_bytes(b"update")
            with (
                mock.patch.object(client.requests, "post", side_effect=[init, chunk, accepted]) as post,
                mock.patch.object(client.requests, "get", side_effect=[still, done]) as get,
            ):
                result = client.chunked_upload._chunked_submit_once(
                    SERVER, {}, delta, {"taskId": "t1"}, _Events(), stopped, 64
                )
        self.assertIs(result, done)
        self.assertEqual(get.call_count, 2)
        self.assertTrue(post.call_args_list[2].kwargs["json"]["async"])

    def test_sync_finalize_answer_is_not_polled(self):
        # An older coordinator ignores "async" and answers 200 directly: no polling.
        stopped = mock.Mock(is_set=lambda: False, wait=lambda seconds: False)
        init = _response(200, {"uploadId": "up1"})
        chunk = _response(200, {"ok": True})
        done = _response(200, {"status": "success"})
        with tempfile.TemporaryDirectory() as tmp:
            delta = Path(tmp) / "delta.gz"
            delta.write_bytes(b"update")
            with (
                mock.patch.object(client.requests, "post", side_effect=[init, chunk, done]),
                mock.patch.object(client.requests, "get") as get,
            ):
                result = client.chunked_upload._chunked_submit_once(
                    SERVER, {}, delta, {"taskId": "t1"}, _Events(), stopped, 64
                )
        self.assertIs(result, done)
        get.assert_not_called()

    def test_malformed_retry_after_uses_default_and_remains_cancellable(self):
        stopped = mock.Mock(is_set=lambda: False, wait=lambda seconds: True)
        retry = _response(429, headers={"Retry-After": "invalid"})
        with mock.patch.object(client.requests, "post", return_value=retry):
            with self.assertRaises(KeyboardInterrupt):
                client.transport._post_json_with_retry(SERVER + "/fl/submit/init", {}, {}, _Events(), stopped)


class FinalizeAfterNoAnswer(unittest.TestCase):
    """Cloudflare answers 524 when finalize takes over 100 s, but the coordinator keeps going. A
    retry meanwhile gets 409 "Upload not open"; when the first call is done the server replays
    its result, or 404s if it kept none (Vxtzq/CrowdGPT-Server#74)."""

    URL = SERVER + "/fl/submit/finalize"

    @staticmethod
    def _gateway(status=524):
        r = _response(status, json_error=True)
        r.raise_for_status.side_effect = RuntimeError(f"{status} Server Error: <none>")  # as requests does
        return r

    def _finalize(self, responses, wait_s=900):
        """Run the finalize with a fake clock that only moves while the client waits."""
        now = [0.0]
        stopped = mock.Mock(is_set=lambda: False)
        stopped.wait.side_effect = lambda s: now.__setitem__(0, now[0] + s) or False
        events = _Events()
        with (
            mock.patch.object(client.requests, "post", side_effect=responses) as post,
            mock.patch.object(client.config, "FINALIZE_PENDING_WAIT_S", wait_s),
        ):
            try:
                result = client.chunked_upload._finalize_chunked_upload(
                    SERVER, {}, "up1", events, stopped, clock=lambda: now[0]
                )
            except client.errors.UploadUnconfirmed as e:
                result = e
        return result, events, post

    def test_a_409_after_a_524_waits_for_the_replayed_result(self):
        ok = _response(200, {"status": "success"})
        result, events, post = self._finalize(
            [
                self._gateway(),
                _response(409, {"detail": "Upload not open"}),
                _response(409, {"detail": "Upload not open"}),
                ok,
            ]
        )
        self.assertIs(result, ok)
        self.assertEqual(post.call_count, 4)
        self.assertFalse(any("refused" in l for l in events.logs()), "a 409 here is not a refusal")
        self.assertEqual(sum("still finalizing" in l for l in events.logs()), 1, events.logs())

    def test_a_409_on_the_first_attempt_is_still_a_refusal(self):
        refused = _response(409, {"detail": "Upload not open"})
        result, events, post = self._finalize([refused])
        self.assertIs(result, refused)
        post.assert_called_once()
        self.assertIn(f"❌ 409 refused by {self.URL}: Upload not open", events.logs())

    def test_a_404_after_a_timeout_is_unconfirmed_not_lost(self):
        result, _, post = self._finalize(
            [TimeoutError("Read timed out. (read timeout=900)"), _response(404, {"detail": "Unknown uploadId"})]
        )
        self.assertIsInstance(result, client.errors.UploadUnconfirmed)
        self.assertEqual(post.call_count, 2)

    def test_gives_up_unconfirmed_when_the_server_never_finishes(self):
        busy = _response(409, {"detail": "Upload not open"})
        result, _, post = self._finalize([self._gateway()] + [busy] * 50, wait_s=120)
        self.assertIsInstance(result, client.errors.UploadUnconfirmed)
        self.assertLess(post.call_count, 10)

    def test_other_refusals_after_a_524_are_returned(self):
        missing = _response(400, {"detail": "Missing chunks"})
        missing.raise_for_status.side_effect = RuntimeError("400 Client Error")
        result, _, _ = self._finalize([self._gateway(502), missing])
        self.assertIs(result, missing)

    def test_stop_while_waiting_ends_the_wait(self):
        stopped = mock.Mock(is_set=lambda: False, wait=lambda s: True)
        with mock.patch.object(client.requests, "post", side_effect=[self._gateway(), _response(409, {})]):
            with self.assertRaises(KeyboardInterrupt):
                client.chunked_upload._finalize_chunked_upload(SERVER, {}, "up1", _Events(), stopped)

    def test_the_uploader_reports_unconfirmed_and_does_not_send_it_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            for size in (5, client.config.MAX_DIRECT_UPLOAD_BYTES + 1):  # direct submit first, and chunked only
                with self.subTest(size=size):
                    delta = Path(tmp) / f"delta-{size}.gz"
                    delta.write_bytes(b"delta")
                    emit = _Events()
                    with (
                        mock.patch.object(client.requests, "post", return_value=_response(503)) as post,
                        mock.patch.object(
                            client.chunked_upload,
                            "chunked_submit_delta",
                            side_effect=client.errors.UploadUnconfirmed("no answer"),
                        ) as chunked,
                    ):
                        ok = client.upload._upload_delta_file(SERVER, {}, str(delta), size, {}, emit, threading.Event())
                    self.assertFalse(ok)
                    chunked.assert_called_once()
                    self.assertLessEqual(post.call_count, 1)
                    self.assertFalse(delta.exists())
                    self.assertFalse(any("Round lost" in l or "Upload failed" in l for l in emit.logs()), emit.logs())
                    self.assertTrue(any("not confirmed" in l for l in emit.logs()), emit.logs())
                    ends = [d for ev, d in emit.items if ev == "task_end"]
                    self.assertEqual([e["result"] for e in ends], ["not_counted"])  # as 4.25: the overview shows it

    def test_chunked_upload_goes_through_the_new_finalize(self):
        init = _response(200, {"uploadId": "up1"})
        chunk = _response(200, {"ok": True})
        ok = _response(200, {"status": "success"})
        now = [0.0]
        stopped = mock.Mock(is_set=lambda: False)
        stopped.wait.side_effect = lambda s: now.__setitem__(0, now[0] + s) or False
        with tempfile.TemporaryDirectory() as tmp:
            delta = Path(tmp) / "delta.gz"
            delta.write_bytes(b"update")
            with mock.patch.object(
                client.requests, "post", side_effect=[init, chunk, self._gateway(), _response(409, {}), ok]
            ):
                self.assertIs(
                    client.chunked_upload._chunked_submit_once(SERVER, {}, delta, {}, _Events(), stopped, 64), ok
                )


if __name__ == "__main__":
    unittest.main()
