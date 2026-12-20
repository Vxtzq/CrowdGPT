"""Delta uploads over a slow uplink.

requests turns `timeout` into the socket timeout, and a bytes body goes out in one sendall(), where
that timeout covers the whole write. So a 64 MiB chunk with timeout=300 needed ~1.8 Mbit/s of upload
or it failed every time, even though data kept flowing. These tests run the real requests library
against a local HTTP server that reads slowly, with the timeouts scaled down from minutes to under a
second. Skipped when requests is not installed.

    python -m pytest tests/test_client/transfer/test_upload_slow_link.py
"""

import http.server
import importlib.util
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from unittest import mock

from support.stub_client import client

HAVE_REQUESTS = importlib.util.find_spec("requests") is not None
if HAVE_REQUESTS:
    import requests as real_requests
    import urllib3

SMALL_BUF = 64 * 1024  # socket buffers on both ends, so the kernel can't absorb the body
READ_RATE = 2 * 1024**2  # bytes/s the fake coordinator reads: 2 MiB takes ~1 s
TIMEOUT_S = 0.5  # stands in for the client's 300 s / 600 s


class _Coordinator(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, stall=False):
        self.stall = stall
        self.release = threading.Event()  # set at cleanup so a stalled handler returns
        self.bodies = []  # (path, bytes fully received)
        super().__init__(("127.0.0.1", 0), _Handler)

    def server_bind(self):
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, SMALL_BUF)  # inherited by accepted sockets
        super().server_bind()

    def handle_error(self, request, client_address):
        pass  # the client hanging up mid-body is what the old code did; not worth a traceback


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        path = self.path.split("?")[0]
        length = int(self.headers.get("Content-Length") or 0)
        if self.server.stall and path in ("/fl/submit", "/fl/submit/chunk"):
            self.server.release.wait(10)  # read nothing: the upload makes no progress at all
            return
        got = bytearray()
        while len(got) < length:
            piece = self.rfile.read(min(16 * 1024, length - len(got)))
            if not piece:
                return
            got += piece
            time.sleep(len(piece) / READ_RATE)
        self.server.bodies.append((path, bytes(got)))
        if path == "/fl/submit/init":
            self._reply({"uploadId": "u1"})
        else:
            self._reply({"status": "ok"})


class _SmallSendBuffer(real_requests.adapters.HTTPAdapter if HAVE_REQUESTS else object):
    def init_poolmanager(self, *args, **kwargs):
        kwargs["socket_options"] = list(urllib3.connection.HTTPConnection.default_socket_options) + [
            (socket.SOL_SOCKET, socket.SO_SNDBUF, SMALL_BUF)
        ]
        super().init_poolmanager(*args, **kwargs)


class _ShortTimeoutRequests:
    """The real requests module, except that post() uses TIMEOUT_S and a small send buffer."""

    def __init__(self, session):
        self._session = session

    def post(self, url, **kwargs):
        kwargs["timeout"] = TIMEOUT_S
        return self._session.post(url, **kwargs)

    def __getattr__(self, name):
        return getattr(real_requests, name)


@unittest.skipUnless(HAVE_REQUESTS, "needs the requests package")
class SlowUplink(unittest.TestCase):
    def start(self, stall=False):
        srv = _Coordinator(stall=stall)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.release.set)
        session = real_requests.Session()
        session.mount("http://", _SmallSendBuffer())
        self.addCleanup(session.close)
        short = _ShortTimeoutRequests(session)
        for p in (
            mock.patch.object(client.chunked_upload, "requests", short),  # the modules that post the delta
            mock.patch.object(client.upload, "requests", short),
            mock.patch.object(client.transport, "requests", short),
            mock.patch.object(client.config, "SUBMIT_TRANSIENT_BUDGET_S", 3),
            mock.patch.dict(os.environ, {"CROWDGPT_ORCHESTRATORS": ""}),
        ):
            p.start()
            self.addCleanup(p.stop)
        return srv, f"http://127.0.0.1:{srv.server_address[1]}"

    def delta(self, size):
        fd, path = tempfile.mkstemp(prefix="crowdgpt-test-delta-")
        with os.fdopen(fd, "wb") as f:
            f.write(os.urandom(size))
        self.addCleanup(lambda: os.path.exists(path) and os.unlink(path))
        return path

    def test_chunks_that_take_longer_than_the_timeout_still_arrive(self):
        srv, url = self.start()
        path = self.delta(4 * 1024**2)
        with open(path, "rb") as f:
            data = f.read()
        logs = []
        with mock.patch.object(client.config, "UPLOAD_CHUNK_BYTES", 2 * 1024**2):  # 2 chunks of ~1 s each
            r = client.chunked_upload.chunked_submit_delta(
                url, {}, path, {"taskId": "t1"}, lambda ev, msg=None: logs.append(msg), threading.Event()
            )
        self.assertEqual(r.status_code, 200)
        chunks = [b for p, b in srv.bodies if p == "/fl/submit/chunk"]
        self.assertEqual(b"".join(chunks), data)
        self.assertFalse([m for m in logs if isinstance(m, str) and "retry" in m], logs)

    def test_direct_submit_that_takes_longer_than_the_timeout_still_arrives(self):
        srv, url = self.start()
        size = 2 * 1024**2
        path = self.delta(size)
        with open(path, "rb") as f:
            data = f.read()
        logs = []
        ok = client.upload._upload_delta_file(
            url,
            {},
            path,
            size,
            {"taskId": "t1", "deltaCodec": "ngd1"},
            lambda ev, msg=None: logs.append(msg) if ev == "log" else None,
            threading.Event(),
        )
        self.assertTrue(ok, logs)
        self.assertIn("✅ Submitted successfully!", logs)
        self.assertEqual(srv.bodies, [("/fl/submit", data)])

    def test_an_upload_that_makes_no_progress_still_times_out(self):
        srv, url = self.start(stall=True)
        path = self.delta(4 * 1024**2)
        started = time.monotonic()
        with mock.patch.object(client.config, "UPLOAD_CHUNK_BYTES", 2 * 1024**2):
            with self.assertRaises(real_requests.exceptions.ConnectionError):
                client.chunked_upload.chunked_submit_delta(
                    url, {}, path, {"taskId": "t1"}, lambda *a: None, threading.Event()
                )
        self.assertLess(time.monotonic() - started, 15)
        self.assertFalse([p for p, _ in srv.bodies if p == "/fl/submit/chunk"])


if __name__ == "__main__":
    unittest.main()
