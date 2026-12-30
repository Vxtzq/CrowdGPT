"""Tests for interruptible stop-event waits during chunked upload retries."""
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from support.stub_client import _response, client

SERVER = "https://coord.invalid"


class _Http429Error(RuntimeError):
    def __init__(self, response):
        super().__init__("429 Too Many Requests")
        self.response = response


class ChunkedUploadInterruptibleWaitTests(unittest.TestCase):
    def setUp(self):
        self.sleep_mock = mock.Mock()
        # Patch the uploader's clock binding so other threads keep the real sleep.
        clock = SimpleNamespace(monotonic=time.monotonic, sleep=self.sleep_mock)
        self.enterContext(mock.patch.object(client.chunked_upload, "time", clock))

    def test_429_wait_uses_stop_event_and_aborts_when_set(self):
        init = _response(200, {"uploadId": "up1"})
        rate_limited = _response(429, headers={"Retry-After": "7200"})
        rate_limited.raise_for_status.side_effect = _Http429Error(rate_limited)
        stopped = mock.Mock(is_set=lambda: False)
        stopped.wait.return_value = True
        logs = []

        with tempfile.TemporaryDirectory() as tmp:
            delta = Path(tmp) / "delta.gz"
            delta.write_bytes(b"payload")
            with mock.patch.object(client.requests, "post", side_effect=[init, rate_limited]), \
                 mock.patch.object(client.config, "SUBMIT_TRANSIENT_BUDGET_S", 10_000):
                with self.assertRaises(KeyboardInterrupt):
                    client.chunked_upload._chunked_submit_once(
                        SERVER, {}, delta, {"taskId": "t1"}, lambda ev, msg=None: logs.append(msg), stopped, 64,
                    )

        stopped.wait.assert_called_once_with(3600)
        self.sleep_mock.assert_not_called()
        self.assertTrue(any("waiting 3600s" in m for m in logs if isinstance(m, str)), logs)

    def test_transient_chunk_retry_uses_stop_event_and_aborts_when_set(self):
        init = _response(200, {"uploadId": "up1"})
        stopped = mock.Mock(is_set=lambda: False)
        stopped.wait.return_value = True

        with tempfile.TemporaryDirectory() as tmp:
            delta = Path(tmp) / "delta.gz"
            delta.write_bytes(b"payload")
            with mock.patch.object(client.requests, "post", side_effect=[init, OSError("reset")]):
                with self.assertRaises(KeyboardInterrupt):
                    client.chunked_upload._chunked_submit_once(
                        SERVER, {}, delta, {"taskId": "t1"}, lambda *a: None, stopped, 64,
                    )

        stopped.wait.assert_called_once_with(2)
        self.sleep_mock.assert_not_called()

    def test_429_retries_and_succeeds_when_stop_event_not_set(self):
        init = _response(200, {"uploadId": "up1"})
        rate_limited = _response(429, headers={"Retry-After": "12"})
        rate_limited.raise_for_status.side_effect = _Http429Error(rate_limited)
        chunk_ok = _response(200, {"ok": True})
        final_ok = _response(200, {"status": "success"})
        stopped = mock.Mock(is_set=lambda: False)
        stopped.wait.return_value = False

        with tempfile.TemporaryDirectory() as tmp:
            delta = Path(tmp) / "delta.gz"
            delta.write_bytes(b"payload")
            with mock.patch.object(client.requests, "post",
                                   side_effect=[init, rate_limited, chunk_ok, final_ok]):
                res = client.chunked_upload._chunked_submit_once(
                    SERVER, {}, delta, {"taskId": "t1"}, lambda *a: None, stopped, 64,
                )

        self.assertIs(res, final_ok)
        stopped.wait.assert_called_once_with(12)
        self.sleep_mock.assert_not_called()



class ChunkRateLimitDeadlineTests(unittest.TestCase):
    def test_a_chunk_that_stays_rate_limited_gives_up_at_the_chunk_budget(self):
        init = _response(200, {"uploadId": "up1"})
        rate_limited = _response(429, headers={"Retry-After": "60"})
        rate_limited.raise_for_status.side_effect = _Http429Error(rate_limited)
        now = [0.0]
        stopped = mock.Mock(is_set=lambda: False)
        stopped.wait.side_effect = lambda s: now.__setitem__(0, now[0] + s) or False
        posts = [init] + [rate_limited] * 100

        with tempfile.TemporaryDirectory() as tmp:
            delta = Path(tmp) / "delta.gz"
            delta.write_bytes(b"payload")
            with mock.patch.object(client.requests, "post", side_effect=posts), \
                 mock.patch.object(client.config, "SUBMIT_TRANSIENT_BUDGET_S", 150), \
                 mock.patch.object(client.chunked_upload, "time", SimpleNamespace(monotonic=lambda: now[0])):
                with self.assertRaises(_Http429Error):
                    client.chunked_upload._chunked_submit_once(
                        SERVER, {}, delta, {"taskId": "t1"}, lambda *a: None, stopped, 64,
                    )

        # 60 s, 60 s, then only the 30 s left in the budget
        self.assertEqual([c.args[0] for c in stopped.wait.call_args_list], [60, 60, 30])
        self.assertEqual(now[0], 150)


class ChunkTooLargeMatchTests(unittest.TestCase):
    def test_an_error_that_only_mentions_413_does_not_shrink_the_chunks(self):
        err = RuntimeError("502 Server Error for url: https://coord.invalid/fl/submit/chunk?uploadId=ab413cd&index=0")
        with tempfile.TemporaryDirectory() as tmp:
            delta = Path(tmp) / "delta.gz"
            delta.write_bytes(b"payload")
            with mock.patch.object(client.chunked_upload, "_chunked_submit_once", side_effect=err) as once, \
                 mock.patch.object(client.config, "UPLOAD_CHUNK_BYTES", 64 * 1024 * 1024):
                with self.assertRaises(RuntimeError) as ctx:
                    client.chunked_upload.chunked_submit_delta(SERVER, {}, delta, {}, lambda *a: None, mock.Mock())
        self.assertIs(ctx.exception, err)
        self.assertEqual(once.call_count, 1)

    def test_chunk_too_large_still_halves_the_chunk_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            delta = Path(tmp) / "delta.gz"
            delta.write_bytes(b"payload")
            with mock.patch.object(client.chunked_upload, "_chunked_submit_once",
                                   side_effect=[RuntimeError("CHUNK_TOO_LARGE"), "done"]) as once, \
                 mock.patch.object(client.config, "UPLOAD_CHUNK_BYTES", 64 * 1024 * 1024):
                res = client.chunked_upload.chunked_submit_delta(SERVER, {}, delta, {}, lambda *a: None, mock.Mock())
        self.assertEqual(res, "done")
        self.assertEqual(once.call_args_list[1].args[6], 32 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
