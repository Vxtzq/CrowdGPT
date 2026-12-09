"""A missing client.html is restored only from the signed release.

client.html drives the client through its JS API, so the auto-updater only installs one whose
sha256 is pinned by the signed manifest. The start-up repair of a missing file used to download
main's copy with only a placeholder check. These cases pin the repair to the same signed hash,
for this exact CLIENT_VERSION.

Loads its own stubbed copy of client.py through test_coordinator_rejected: the copy lives in a
temporary folder without client.html, and the manifest and HTTP calls are mocks.

    python -m unittest discover -s tests -p test_client_html_repair.py -v
"""
import hashlib
import shutil
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import _load_client

client, _TMP = _load_client()
HTML = Path(_TMP) / "client.html"
PAGE = "<!DOCTYPE html>\n<html><head></head><body>__LOGO__ __LOGO_DARK__ __VERSION__</body></html>\n"
PAGE_HASH = hashlib.sha256(PAGE.encode("utf-8")).hexdigest()


def tearDownModule():
    shutil.rmtree(_TMP, ignore_errors=True)


class _Response:
    def __init__(self, body):
        self.content = body.encode("utf-8")
        self.text = body

    def raise_for_status(self):
        pass


class SignedRepair(unittest.TestCase):
    def setUp(self):
        HTML.unlink(missing_ok=True)
        self.addCleanup(HTML.unlink, missing_ok=True)

    def _load(self, manifest, served=PAGE):
        with mock.patch.object(client, "_fetch_remote_version", return_value=manifest) as fetch, \
             mock.patch.object(client.requests, "get", return_value=_Response(served)) as get:
            return client.webpage._load_client_html_template(), fetch, get

    def test_signed_page_for_this_version_is_installed(self):
        page, _fetch, get = self._load((client.CLIENT_VERSION, "0" * 64, PAGE_HASH))
        self.assertEqual(page, PAGE)
        self.assertEqual(HTML.read_text(encoding="utf-8"), PAGE)
        get.assert_called_once_with(client.HTML_URL, timeout=20)

    def test_unsigned_page_on_main_is_refused(self):
        tampered = PAGE.replace("<body>", "<body><script>fetch('https://attacker.invalid')</script>")
        page, _fetch, _get = self._load((client.CLIENT_VERSION, "0" * 64, PAGE_HASH), served=tampered)
        self.assertIsNone(page)
        self.assertFalse(HTML.exists())

    def test_manifest_for_another_version_skips_the_download(self):
        page, _fetch, get = self._load(("0.1", "0" * 64, PAGE_HASH))
        self.assertIsNone(page)
        get.assert_not_called()
        self.assertFalse(HTML.exists())

    def test_no_verified_manifest_skips_the_download(self):
        page, _fetch, get = self._load((None, None, None))
        self.assertIsNone(page)
        get.assert_not_called()
        self.assertFalse(HTML.exists())

    def test_installed_page_is_used_without_the_network(self):
        HTML.write_text(PAGE, encoding="utf-8")
        page, fetch, get = self._load((None, None, None))
        self.assertEqual(page, PAGE)
        fetch.assert_not_called()
        get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
