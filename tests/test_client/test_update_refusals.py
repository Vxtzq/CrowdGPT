"""A refused update says why: `Update refused: <reason>` at WARNING; a network error is no refusal.

    python -m unittest discover -s tests -p test_update_refusals.py -v
"""
import datetime
import hashlib
import unittest
from unittest import mock

from support import release_signing
from support.stub_client import client

CODE = 'CLIENT_VERSION = "99.0"\nprint(1)\n'
HTML = "<!doctype html><html>__LOGO__ __LOGO_DARK__ __VERSION__</html>"
H_PY, H_HTML = hashlib.sha256(CODE.encode()).hexdigest(), hashlib.sha256(HTML.encode()).hexdigest()
MANIFEST = f"99.0\nsha256_clientpy: {H_PY}\nsha256_clienthtml: {H_HTML}\n".encode()


class Resp:
    def __init__(self, body=b"", status=200):
        self.content = body if isinstance(body, bytes) else body.encode()
        self.text = self.content.decode(); self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400: raise OSError(f"HTTP {self.status_code}")


def serve(code=CODE, html=HTML):
    return lambda url, **k: Resp(html if url.endswith(".html") else code)


class _Case(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(client, "UPDATE_PUBKEYS", [release_signing.PUBLIC_KEY]); p.start(); self.addCleanup(p.stop)
        p = mock.patch.object(client, "_LAST_REFUSAL", ""); p.start(); self.addCleanup(p.stop)     # whatever an earlier test left
        p = mock.patch.object(client, "_LAST_FAILURE", ""); p.start(); self.addCleanup(p.stop)

    def assertRefused(self, call, reason):
        with self.assertLogs("client", level="WARNING") as logs:
            self.assertIn(call(), (None, (None, None, None)))
        self.assertTrue(any(r.getMessage().startswith("Update refused: ") and reason in r.getMessage() for r in logs.records), logs.output)
        self.assertIn(reason, client._LAST_REFUSAL)

    def assertNotRefused(self, call):
        with self.assertLogs("client", level="INFO") as logs:
            call()
        self.assertFalse([r for r in logs.records if "refused" in r.getMessage().lower() or r.levelname == "WARNING"], logs.output)
        self.assertEqual(client._LAST_REFUSAL, "")


class ReadingTheManifest(_Case):
    def _read(self, body=MANIFEST, sig=None):
        sig = release_signing.sign(release_signing.SEED, body) if sig is None else sig
        return mock.patch.object(client.requests, "get", lambda url, **k: Resp(sig if url.endswith(".sig") else body))

    def test_a_bad_signature_is_refused(self):
        with self._read(sig="badsignature"):
            self.assertRefused(client._fetch_remote_version, "signature")
        with self._read(sig="badsignature"), self.assertLogs("client", level="WARNING"):
            rel = client._fetch_remote_version()
        self.assertEqual(rel, (None, None, None))
        self.assertIn("signature", getattr(rel, "refusal", ""))

    def test_a_manifest_without_valid_hashes_is_refused(self):
        body = b"99.0\nsha256_clientpy: nothex\n"
        with self._read(body):
            self.assertRefused(client._fetch_remote_version, "sha256")

    def test_no_key_is_refused(self):
        with mock.patch.object(client, "UPDATE_PUBKEYS", []):
            self.assertRefused(client._fetch_remote_version, "no update key")

    def test_a_good_manifest_is_not_refused(self):
        with self._read(), self.assertNoLogs("client", level="WARNING"):
            self.assertEqual(client._fetch_remote_version()[0], "99.0")
        self.assertEqual(client._LAST_REFUSAL, "")

    def test_an_expired_key_is_ignored(self):
        expired = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=1)
        with mock.patch.object(client, "UPDATE_PUBKEY_EXPIRES", {release_signing.PUBLIC_KEY: expired}):
            with self._read():
                self.assertRefused(client._fetch_remote_version, "signature")

    def test_the_network_being_down_is_not_a_refusal(self):
        def down(*a, **k): raise ConnectionError("network unreachable")
        with mock.patch.object(client.requests, "get", down):
            self.assertNotRefused(client._fetch_remote_version)

    def test_an_http_error_is_not_a_refusal(self):
        with mock.patch.object(client.requests, "get", lambda *a, **k: Resp(b"", 404)):
            self.assertNotRefused(client._fetch_remote_version)

    def test_the_reason_is_forgotten_by_the_next_read(self):
        with self._read(sig="badsignature"), self.assertLogs("client", level="WARNING"):
            client._fetch_remote_version()
        with self._read():
            client._fetch_remote_version()
        self.assertEqual(client._LAST_REFUSAL, "")


class DownloadingTheRelease(_Case):
    def _download(self, code=CODE, html=HTML, hash_py=H_PY, hash_html=H_HTML, version="99.0"):
        with mock.patch.object(client.requests, "get", serve(code, html)):
            return client._download_new_client(version, hash_py, hash_html)

    def test_a_good_download_is_accepted(self):
        with self.assertNoLogs("client", level="WARNING"):
            self.assertEqual(self._download(), (CODE, HTML))

    def test_each_refusal_has_its_reason(self):
        sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
        wrong_version = 'CLIENT_VERSION = "98.0"\n'
        broken = 'CLIENT_VERSION = "99.0"\ndef (:\n'
        no_placeholders = "<!doctype html><html>nothing</html>"
        not_html = "just text"
        cases = {
            "pins no valid sha256": dict(hash_py="x"),
            "client.py does not match": dict(code=CODE + "#tampered\n"),
            "client.html does not match": dict(html=HTML + "<!-- x -->"),
            "does not say it is version 99.0": dict(code=wrong_version, hash_py=sha(wrong_version)),
            "does not compile": dict(code=broken, hash_py=sha(broken)),
            "placeholders": dict(html=no_placeholders, hash_html=sha(no_placeholders)),
            "not an HTML page": dict(html=not_html, hash_html=sha(not_html)),
        }
        for reason, kw in cases.items():
            with self.subTest(reason):
                self.assertRefused(lambda: self._download(**kw), reason)

    def test_a_network_error_is_not_a_refusal(self):
        def down(*a, **k): raise ConnectionError("network unreachable")
        with mock.patch.object(client.requests, "get", down):
            self.assertNotRefused(lambda: client._download_new_client("99.0", H_PY, H_HTML))


class UpdateNow(_Case):
    def _say(self):
        return client.update_policy._no_update_text()

    def test_says_no_newer_release_when_nothing_was_refused(self):
        with mock.patch.object(client, "_LAST_REFUSAL", ""):
            self.assertIn("No newer release", self._say())

    def test_a_failed_download_says_so_not_up_to_date(self):
        def down(url, **k):
            if url.endswith(".html") or url.endswith(".py"): raise ConnectionError("network unreachable")
            return Resp(MANIFEST) if not url.endswith(".sig") else Resp(release_signing.sign(release_signing.SEED, MANIFEST))
        with mock.patch.object(client.requests, "get", down), mock.patch.object(client, "CLIENT_VERSION", "1.0"):
            self.assertFalse(client.check_for_update())
        text = self._say()
        self.assertNotIn("up to date", text); self.assertIn("could not be downloaded", text)

    def test_says_the_reason_when_a_release_was_refused(self):
        with mock.patch.object(client, "_LAST_REFUSAL", "the downloaded client.py does not compile"):
            self.assertEqual(self._say(), "Update refused: the downloaded client.py does not compile.")

    def test_end_to_end_a_bad_signature_reaches_the_text(self):
        with mock.patch.object(client.requests, "get", lambda url, **k: Resp("badsignature" if url.endswith(".sig") else MANIFEST)), \
             self.assertLogs("client", level="WARNING"):
            self.assertFalse(client.check_for_update())
        self.assertIn("signature", self._say())


if __name__ == "__main__":
    unittest.main()
