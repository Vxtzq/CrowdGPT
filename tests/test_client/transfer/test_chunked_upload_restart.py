"""A coordinator that restarts keeps its pools but not its open uploads: the next chunk gets a 404."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import SERVER, _Events, _response, client


def _init(upload_id):
    r = _response(200, {"uploadId": upload_id})
    r.url = SERVER + "/fl/submit/init"
    return r


def _refused(status, detail):
    r = _response(status, {"detail": detail})
    r.raise_for_status.side_effect = RuntimeError(f"{status} Client Error")   # as requests does
    return r


class ChunkRefused(unittest.TestCase):
    def _submit(self, responses):
        """Send a two-chunk delta with a clock that only moves while the client waits."""
        now = [0.0]
        stopped = mock.Mock(is_set=lambda: False)
        stopped.wait.side_effect = lambda s: now.__setitem__(0, now[0] + s) or False
        events = _Events()
        with tempfile.TemporaryDirectory() as tmp:
            delta = Path(tmp) / "delta.gz"
            delta.write_bytes(b"0123456789")
            with mock.patch.object(client.config, "UPLOAD_CHUNK_BYTES", 5), \
                 mock.patch.object(client.chunked_upload, "time", mock.Mock(monotonic=lambda: now[0])), \
                 mock.patch.object(client.requests, "post", side_effect=responses) as post:
                try:
                    result = client.chunked_upload.chunked_submit_delta(SERVER, {}, delta, {"taskId": "t1"}, events, stopped)
                except Exception as e:
                    result = e
        return result, events, [c.args[0].removeprefix(SERVER + "/fl/submit/") for c in post.call_args_list], now[0]

    def test_a_forgotten_upload_is_started_again_from_the_first_chunk(self):
        done = _response(200, {"status": "success"})
        ok = _response(200, {"ok": True})
        result, events, paths, waited = self._submit(
            [_init("u1"), ok, _refused(404, "Unknown uploadId"),
             _init("u2"), ok, ok, done])
        self.assertIs(result, done)
        self.assertEqual(paths, ["init", "chunk?uploadId=u1&index=0", "chunk?uploadId=u1&index=1",
                                 "init", "chunk?uploadId=u2&index=0", "chunk?uploadId=u2&index=1", "finalize"])
        self.assertEqual(waited, 0)
        self.assertEqual(sum("no longer knows this upload" in l for l in events.logs()), 1, events.logs())

    def test_gives_up_when_the_coordinator_keeps_forgetting(self):
        tries = client.chunked_upload.MAX_UPLOAD_RESTARTS + 1
        result, _, paths, _ = self._submit([_init("u1"), _refused(404, "Unknown uploadId")] * tries)
        self.assertIn("Unknown uploadId", str(result))
        self.assertEqual(paths.count("init"), tries)

    def test_a_403_on_a_chunk_is_returned_at_once(self):
        refused = _refused(403, "client banned")
        result, _, paths, waited = self._submit([_init("u1"), refused])
        self.assertIs(result, refused)
        self.assertEqual(len(paths), 2)
        self.assertEqual(waited, 0)


if __name__ == "__main__":
    unittest.main()
