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
            with mock.patch.object(client.requests, "post", side_effect=[init, rate_limited]):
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


if __name__ == "__main__":
    unittest.main()
