"""The desktop window drain across an ordinary rejected (HTTP 422) chunked upload.

Unlike test_run_web.CloseDuringUpload (which mocks _upload_active and
_join_upload) and test_coordinator_rejected.ChunkedHttpResponses (which stops at
_post_json_with_retry), this runs the real uploader chain with a close requested mid-POST.

Integration under test: PR #201 (finish an in-flight upload before the desktop window closes) and
PR #192 (report permanent chunked upload errors). The two change disjoint functions and only meet
at runtime: a window close requested while the uploader is inside a coordinator POST, and that
coordinator then answering with a permanent 4xx. This test pins that meeting point:

  * the real _submit_delta_background -> _upload_delta_file -> chunked_submit_delta ->
    _chunked_submit_once -> _post_json_with_retry run, with requests.post replaced by a router;
  * the real _close_after_upload runs with the real _upload_active / _join_upload, against a fake
    window whose destroy() lands in the same ordered event log as everything else;
  * the init or finalize call is paused on an event, the first close is requested meanwhile, and
    the coordinator then answers an ordinary HTTP 422 carrying a small reason.

Checked: the window is kept alive while the call is paused; the normal failure event keeps the
coordinator's reason; the round is reported failed through its timing record; the permanent
response is never retried (not even to a configured standby orchestrator); the window is destroyed
exactly once, after the failure has settled. An init 422 skips chunk and finalize; a finalize 422
follows the synthetic chunk.

Standard library only. client.py is loaded through the stubbed loader in
tests/test_client/app/test_coordinator_rejected.py (no torch, no GUI toolkit, no live requests); only temporary
files, empty headers and .invalid hosts are used; no credentials, no auth-status codes.

    python -m unittest discover -s tests -p test_close_drain_rejected_upload.py -v
"""

import hashlib
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TESTS = Path(__file__).resolve().parents[2]
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))
from support import stub_client as tcr  # noqa: E402  the existing test stub: nothing live is imported

client = tcr.client  # client.py under the stub (torch / numpy / requests / webview replaced)

# No tearDownModule here: test_coordinator_rejected owns (and removes) the loader's temporary folder.


# ---- fixtures: exact coordinator errors ---------------------------------------------------------
SERVER = "http://coord.invalid"
STANDBY = "http://standby.invalid"  # a failover target, so "no retry" has somewhere to go
UPLOAD_ID = "upl-422-fixture"
TASK_ID = "task-422-fixture"
DELTA_BYTES = bytes(range(256)) * 16  # 4 KiB synthetic delta, written to a temporary folder only
REASON_422 = "Invalid delta: checksum mismatch"  # the coordinator's own reason, kept verbatim
DIRECT, INIT, CHUNK, FINALIZE = "/fl/submit", "/fl/submit/init", "/fl/submit/chunk", "/fl/submit/finalize"

# client.py's exact wording.
DRAINING_MSG = "Finishing the upload before closing. Close the window again to quit now."
ROUND_LOST_422 = "❌ Round lost — submit failed (HTTP 422): " + REASON_422
CHUNK_OK = "  ✓ chunk 1/1 (0.0/0.0 MB)"  # 4 KiB prints as 0.0 MB on both sides


def refused_422(path):
    return "❌ 422 refused by " + SERVER + path + ": " + REASON_422


def _path(url):
    return "/" + url.split("://", 1)[-1].split("/", 1)[1].split("?", 1)[0]


class _Response:
    """What the client reads from a requests.Response: status, headers, json(), text, raise_for_status()."""

    def __init__(self, status, body=None):
        self.status_code, self.headers, self._body = status, {}, body
        self.text = "" if body is None else json.dumps(body)

    def json(self):
        if self._body is None:
            raise ValueError("no JSON body")
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(str(self.status_code) + " Error")


class _Order:
    """One lock-protected sequence of everything that happened, across the test, uploader and drain threads."""

    def __init__(self):
        self.items = []
        self._lock = threading.Lock()

    def add(self, *item):
        with self._lock:
            self.items.append(item)

    def count(self, *item):
        with self._lock:
            return self.items.count(item)

    def index(self, *item):
        with self._lock:
            return self.items.index(item)

    def count_named(self, name):
        """Entries whose first element is `name`, whatever their payload (e.g. every finish() call)."""
        with self._lock:
            return sum(1 for it in self.items if it[0] == name)

    def wait_for(self, *item, timeout=5.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.count(*item):
                return True
            time.sleep(0.005)
        return self.count(*item) > 0

    def logs(self):
        with self._lock:
            return [it[2] for it in self.items if it[0] in ("emit", "api.emit") and it[1] == "log"]


class _FakeApi:
    """What _close_after_upload needs from the window's js_api: stop() and emit()."""

    def __init__(self, order):
        self.order = order

    def stop(self):
        self.order.add("api.stop")

    def emit(self, ev, data):
        self.order.add("api.emit", ev, data)


class _FakeWindow:
    """The native window: destroy() is the only call the drain makes, and it is what "closed" means."""

    def __init__(self, order):
        self.order = order
        self.destroyed = threading.Event()

    def destroy(self):
        self.order.add("destroy")
        self.destroyed.set()


class _Timing:
    """The round's TimingRecorder: finish(ok=False, error=...) is how a round is reported failed."""

    def __init__(self, order):
        self.order = order

    def phase(self, name, seconds, **kw):
        self.order.add("phase", name, kw.get("ok"))

    def finish(self, *, ok=True, error=None):
        self.order.add("finish", ok, error)


class _Events:
    """The training-side emit the GUI loop hands to _submit_delta_background."""

    def __init__(self, order):
        self.order = order

    def __call__(self, ev, data=None):
        self.order.add("emit", ev, data)


class RejectedUploadDuringWindowClose(unittest.TestCase):
    """A first close requested while init/finalize is paused keeps the window until the permanent
    422 has been reported and the round marked failed, then destroys the window exactly once."""

    def setUp(self):
        self.order = _Order()
        self.paused, self.release = threading.Event(), threading.Event()
        self.paused_path, self.routes, self.posts = None, {}, []
        tmp = tempfile.TemporaryDirectory(prefix="crowdgpt-verify-422-")
        self.addCleanup(tmp.cleanup)
        self.delta = Path(tmp.name) / "delta.gz"
        self.delta.write_bytes(DELTA_BYTES)
        for name in ("_upload_thread", "_upload_timing", "_inflight_task_id"):  # start idle
            p = mock.patch.object(client.upload, name, None)
            p.start()
            self.addCleanup(p.stop)
        client.upload._UPLOAD_ABORT.clear()
        env = mock.patch.dict(os.environ, dict(CROWDGPT_ORCHESTRATORS=STANDBY))
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(self.release.set)  # runs first: never leave the uploader paused after a failure

    # ---- the fake coordinator -----------------------------------------------------------------

    def _post(self, url, **kw):
        """requests.post replacement: routes by path; the scenario's endpoint waits on `release`."""
        path = _path(url)
        self.order.add("http", path)
        self.posts.append((path, url, kw))
        if path not in self.routes:
            raise AssertionError("fixture: unexpected POST " + url)
        if path == self.paused_path:
            self.paused.set()
            if not self.release.wait(10):
                raise RuntimeError("fixture: the paused call was never released")
        return self.routes[path]

    def _paths(self):
        return [p for p, _, _ in self.posts]

    def _close_while_paused(self, paused_path, calls_before_pause):
        self.paused_path = paused_path
        self.routes = dict(
            [
                (DIRECT, _Response(413, dict(detail="Payload too large"))),  # one POST refused: go chunked
                (INIT, _Response(200, dict(uploadId=UPLOAD_ID))),
                (CHUNK, _Response(200, dict(status="ok"))),
                (FINALIZE, _Response(200, dict(status="success"))),
                (paused_path, _Response(422, dict(detail=REASON_422))),
            ]
        )
        api, window, timing = _FakeApi(self.order), _FakeWindow(self.order), _Timing(self.order)
        with mock.patch.object(client.requests, "post", side_effect=self._post):
            handler = client.gui._close_after_upload(api, window)
            self.assertTrue(
                client.upload._submit_delta_background(
                    SERVER,
                    {},
                    str(self.delta),
                    len(DELTA_BYTES),
                    dict(taskId=TASK_ID),
                    _Events(self.order),
                    client.upload._UPLOAD_ABORT,
                    hb=None,
                    timing=timing,
                ),
                "_submit_delta_background did not start the upload",
            )
            uploader = client.upload._upload_thread
            self.assertIsNotNone(uploader)
            self.assertTrue(self.paused.wait(5), "the uploader never reached " + paused_path)
            self.assertEqual(self._paths(), calls_before_pause)

            # 1. The first close is requested while the coordinator's call is still paused.
            self.order.add("closing", 1)
            self.assertFalse(handler(), "the first close must keep the window while the upload runs")
            self.assertTrue(self.order.wait_for("api.stop", timeout=5), "the drain never stopped training")
            self.assertFalse(window.destroyed.is_set(), "the window was closed while the call was still paused")
            self.assertEqual(self.order.count("destroy"), 0)
            self.assertEqual(
                self.order.count_named("finish"), 0, "the round was settled before the coordinator answered"
            )
            self.assertNotIn(ROUND_LOST_422, self.order.logs())

            # 2. The coordinator answers with an ordinary, permanent 422.
            self.release.set()
            uploader.join(10)
            self.assertFalse(uploader.is_alive(), "the uploader did not settle after the 422")

            # 3. The window closes by itself, once, after the failure has been reported.
            self.assertTrue(window.destroyed.wait(10), "the window was never closed after the upload settled")
        time.sleep(0.1)  # the drain thread ends right after destroy(); give a stray second call time to show
        self.assertEqual(self.order.count("destroy"), 1)
        self.assertFalse(self.delta.exists(), "the real uploader did not delete the refused delta")

    # ---- what must hold for both endpoints --------------------------------------------------------

    def _assert_failure_settled(self, paused_path, expected_calls):
        order, logs = self.order, self.order.logs()
        # The normal failure event keeps the coordinator's reason, on both the refusal and the round.
        self.assertIn(refused_422(paused_path), logs)
        self.assertIn(ROUND_LOST_422, logs)
        self.assertEqual([l for l in logs if l.startswith("Upload failed:")], [], logs)  # reported, not raised
        self.assertIn(DRAINING_MSG, logs)
        self.assertEqual(order.count("api.emit", "log", DRAINING_MSG), 1)
        # No retry of a permanent response: one POST per endpoint, all on the primary server only.
        self.assertEqual(self._paths(), expected_calls)
        self.assertEqual(self._paths().count(paused_path), 1)
        self.assertTrue(all(u.startswith(SERVER + "/") for _, u, _ in self.posts), self.posts)
        for _, _, kw in self.posts:
            self.assertNotIn("Authorization", kw.get("headers") or {})  # empty headers: no credentials sent
        # The round is reported failed through its timing record, once.
        self.assertEqual(order.count_named("finish"), 1)
        self.assertEqual(order.count("finish", False, "upload_failed"), 1)
        self.assertEqual(order.count_named("phase"), 1)  # only the uploader's own "upload" phase
        self.assertEqual(order.count("phase", "upload", False), 1)
        self.assertIsNone(client.upload._inflight_task_id)
        self.assertIsNone(client.upload._upload_timing)
        # Order: paused call -> close request -> drain starts -> refusal -> round failed -> destroyed once.
        marks = (
            ("http", paused_path),
            ("closing", 1),
            ("api.stop",),
            ("emit", "log", ROUND_LOST_422),
            ("finish", False, "upload_failed"),
            ("destroy",),
        )
        for mark in marks:
            self.assertIn(mark, order.items)
        pos = [order.index(*m) for m in marks]
        self.assertEqual(pos, sorted(pos), order.items)
        self.assertLess(pos[-2], pos[-1], "the window closed before the failure settled")
        self.assertEqual(order.count("api.stop"), 1)

    def test_init_422_keeps_window_then_reports_failure_and_skips_chunk_and_finalize(self):
        self._close_while_paused(INIT, [DIRECT, INIT])
        self._assert_failure_settled(INIT, [DIRECT, INIT])
        init_kw = self.posts[1][2]
        self.assertEqual(init_kw["json"]["totalBytes"], len(DELTA_BYTES))
        self.assertEqual(init_kw["json"]["chunks"], 1)
        self.assertEqual(init_kw["json"]["taskId"], TASK_ID)
        self.assertEqual(init_kw["json"]["checksum"], hashlib.sha256(DELTA_BYTES).hexdigest())
        self.assertEqual(init_kw["headers"], {})  # empty headers reach the wire as {}
        self.assertNotIn(CHUNK_OK, self.order.logs())  # no chunk was ever sent

    def test_finalize_422_keeps_window_then_reports_failure_after_the_synthetic_chunk(self):
        self._close_while_paused(FINALIZE, [DIRECT, INIT, CHUNK, FINALIZE])
        self._assert_failure_settled(FINALIZE, [DIRECT, INIT, CHUNK, FINALIZE])
        chunk = [p for p in self.posts if p[0] == CHUNK]
        self.assertEqual(len(chunk), 1)
        _, url, kw = chunk[0]
        self.assertIn("uploadId=" + UPLOAD_ID, url)
        self.assertIn("index=0", url)
        self.assertEqual(
            kw["data"].getvalue(), DELTA_BYTES
        )  # the synthetic chunk, byte for byte (sent as a file object)
        self.assertEqual(kw["headers"].get("Content-Type"), "application/octet-stream")
        self.assertEqual(kw["headers"].get("X-Chunk-Sha256"), hashlib.sha256(DELTA_BYTES).hexdigest())
        self.assertEqual(
            self.posts[3][2]["json"], {"uploadId": UPLOAD_ID, "taskId": TASK_ID, "async": True}
        )  # finalize names that upload
        items = self.order.items
        self.assertLess(items.index(("emit", "log", CHUNK_OK)), items.index(("http", FINALIZE)))


if __name__ == "__main__":
    unittest.main()
