"""The check between rounds downloads a release once: the files it fetched while the upload was in flight are the
ones installed after the upload, not fetched a second time.

    python -m unittest discover -s tests -p test_update_single_download.py -v
"""

import collections
import hashlib
import shutil
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import _Events, client

NEWV = "9.9"
CODE = f'CLIENT_VERSION = "{NEWV}"\n'
HTML = "<!doctype html><html>__LOGO__ __LOGO_DARK__ __VERSION__</html>"
MANIFEST = (
    f"{NEWV}\nsha256_clientpy: {hashlib.sha256(CODE.encode()).hexdigest()}\n"
    f"sha256_clienthtml: {hashlib.sha256(HTML.encode()).hexdigest()}\n"
).encode()


class Resp:
    def __init__(self, body):
        self.content = body if isinstance(body, bytes) else body.encode()
        self.text = self.content.decode()
        self.status_code = 200

    def raise_for_status(self):
        pass


class OneDownload(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="single-")).resolve()
        self.addCleanup(shutil.rmtree, self.home, True)
        (self.home / "client.py").write_text("OLD\n")
        (self.home / "client.html").write_text("OLD\n")
        self.calls = collections.Counter()
        self.release = threading.Event()
        self.addCleanup(self.release.set)
        self.order = []

        def get(url, **kw):
            self.calls[url] += 1
            if url == client.VERSION_URL:
                return Resp(MANIFEST)
            if url == client.VERSION_SIG_URL:
                return Resp("sig")
            return Resp(HTML if url == client.HTML_URL else CODE)

        for p in (
            mock.patch.object(client.requests, "get", get),
            mock.patch.object(client, "__file__", str(self.home / "client.py")),
            mock.patch.object(client, "_verify_manifest", lambda *a, **k: True),
            mock.patch.object(
                client, "_restart_self", lambda resume_training=False: self.order.append(("restart", resume_training))
            ),
            mock.patch.object(client.update_policy, "_update_mode", lambda: "auto"),
            mock.patch.object(client.update_policy, "_UPDATE_APPROVED", threading.Event()),
            mock.patch.object(client.upload, "_upload_thread", None),
            mock.patch.object(
                client.update_policy,
                "time",
                types.SimpleNamespace(**{**vars(time), "sleep": lambda s: time.sleep(0.002)}),
            ),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _upload(self):
        def run():
            self.release.wait(10)
            self.order.append("uploaded")

        client.upload._upload_thread = threading.Thread(target=run, daemon=True)
        client.upload._upload_thread.start()

    def test_each_url_is_requested_once_across_the_upload_wait(self):
        emit = _Events()
        self._upload()
        t = threading.Thread(
            target=client.update_policy._check_updates_between_rounds, args=(emit, lambda: False), daemon=True
        )
        t.start()
        end = time.monotonic() + 5
        while not any("ready" in line for line in emit.logs()):
            self.assertLess(time.monotonic(), end)
            time.sleep(0.002)
        self.assertEqual(
            sorted(self.calls.values()), [1, 1, 1, 1], dict(self.calls)
        )  # manifest, signature, client.py, client.html
        self.release.set()
        t.join(5)
        self.assertEqual(self.order, ["uploaded", ("restart", True)])
        self.assertEqual(
            dict(self.calls),
            {client.VERSION_URL: 1, client.VERSION_SIG_URL: 1, client.CLIENT_URL: 1, client.HTML_URL: 1},
        )
        self.assertEqual((self.home / "client.py").read_text(), CODE)

    def test_each_url_is_requested_once_without_an_upload(self):
        client.update_policy._check_updates_between_rounds(_Events())
        self.assertEqual(sorted(self.calls.values()), [1, 1, 1, 1], dict(self.calls))
        self.assertEqual(self.order, [("restart", True)])


if __name__ == "__main__":
    unittest.main()
