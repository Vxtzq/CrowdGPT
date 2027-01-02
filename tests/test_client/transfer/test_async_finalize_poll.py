"""Polling /fl/submit/status after a 202: only the coordinator's own answer ends the upload."""
import unittest
from unittest import mock

from support.stub_client import SERVER, _Events, _response, client


class AsyncFinalizePoll(unittest.TestCase):
    def _poll(self, responses):
        """Poll with a clock that only moves while the client waits."""
        now = [0.0]
        stopped = mock.Mock(is_set=lambda: False)
        stopped.wait.side_effect = lambda s: now.__setitem__(0, now[0] + s) or False
        with mock.patch.object(client.chunked_upload, "time", mock.Mock(monotonic=lambda: now[0])), \
             mock.patch.object(client.requests, "get", side_effect=responses) as get:
            try:
                result = client.chunked_upload._await_async_finalize(SERVER, {}, "u1", "t1", _Events(), stopped)
            except Exception as e:
                result = e
        return result, get.call_count

    def test_a_proxy_error_page_does_not_end_the_wait(self):
        done = _response(200, {"status": "success"})
        for status in (429, 502, 503, 524):
            with self.subTest(status=status):
                result, polls = self._poll([_response(202, {"status": "finalizing"}), _response(status, json_error=True), done])
                self.assertIs(result, done)
                self.assertEqual(polls, 3)

    def test_a_refusal_stored_by_the_coordinator_is_returned(self):
        for status, detail in ((400, "Checksum mismatch"), (500, "Finalize failed: disk"),
                               (503, {"reason": "round_ended_during_upload", "message": "Round ended during upload"})):
            with self.subTest(status=status):
                refused = _response(status, {"detail": detail})
                result, polls = self._poll([refused])
                self.assertIs(result, refused)
                self.assertEqual(polls, 1)

    def test_a_stored_server_busy_is_finalized_again(self):
        done = _response(200, {"status": "success"})
        for status, detail in ((503, "Server busy"), (429, "Too many uploads")):
            with self.subTest(status=status):
                busy = _response(status, {"detail": detail}, headers={"Retry-After": "120"})
                with mock.patch.object(client.chunked_upload, "_finalize_chunked_upload",
                                       return_value=_response(202, {"status": "finalizing"})) as fin:
                    result, polls = self._poll([_response(202, {"status": "finalizing"}), busy, done])
                self.assertIs(result, done)
                self.assertEqual(polls, 3)
                self.assertEqual(fin.call_count, 1)
                self.assertEqual(fin.call_args.kwargs["task_id"], "t1")

    def test_a_server_that_stays_busy_leaves_the_upload_unconfirmed(self):
        busy = lambda *a, **k: _response(503, {"detail": "Server busy"})
        with mock.patch.object(client.chunked_upload, "_finalize_chunked_upload", side_effect=busy):
            result, _ = self._poll(busy)
        self.assertIsInstance(result, client.errors.UploadUnconfirmed)

    def test_no_result_in_time_is_unconfirmed_not_lost(self):
        for name, make in (("still finalizing", lambda **k: _response(202, {"status": "finalizing"})),
                           ("proxy error", lambda **k: _response(502, json_error=True)),
                           ("no connection", mock.Mock(side_effect=OSError("connection refused")))):
            with self.subTest(name):
                result, _ = self._poll(lambda *a, **k: make(**k))
                self.assertIsInstance(result, client.errors.UploadUnconfirmed)


if __name__ == "__main__":
    unittest.main()
