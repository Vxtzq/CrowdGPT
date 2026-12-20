"""A missing client.html is reported, never downloaded at start.

The client changes no file unasked, and a development build may lack the page on purpose:
`python client.py --repair` is what restores it from the signed release. The desktop and --web
modes then exit with the reason; nothing is fetched or written.

Loads its own stubbed copy of client.py through test_coordinator_rejected: the copy lives in a
temporary folder without client.html, and HTTP calls are mocks.

    python -m unittest discover -s tests -p test_html_repair.py -v
"""

import shutil
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import _load_client

client, _TMP = _load_client()
HTML = Path(_TMP) / "client.html"
PAGE = "<!DOCTYPE html>\n<html><head></head><body>__LOGO__ __LOGO_DARK__ __VERSION__</body></html>\n"


def tearDownModule():
    shutil.rmtree(_TMP, ignore_errors=True)


class MissingPage(unittest.TestCase):
    def setUp(self):
        HTML.unlink(missing_ok=True)
        self.addCleanup(HTML.unlink, missing_ok=True)

    def _load(self):
        with (
            mock.patch.object(client, "_fetch_remote_version") as fetch,
            mock.patch.object(client.requests, "get") as get,
            self.assertLogs("client", "ERROR") as logs,
        ):
            page = client.webpage._load_client_html_template()
        fetch.assert_not_called()
        get.assert_not_called()
        return page, "\n".join(logs.output)

    def test_a_missing_page_is_reported_and_not_downloaded(self):
        page, said = self._load()
        self.assertIsNone(page)
        self.assertIn("client.html is missing", said)
        self.assertIn("--repair", said)
        self.assertFalse(HTML.exists())

    def test_a_page_without_its_placeholders_is_refused(self):
        HTML.write_text("<!DOCTYPE html><html></html>", encoding="utf-8")
        page, said = self._load()
        self.assertIsNone(page)
        self.assertIn("placeholders", said)

    def test_the_installed_page_is_used_without_the_network(self):
        HTML.write_text(PAGE, encoding="utf-8")
        with mock.patch.object(client.requests, "get") as get:
            self.assertEqual(client.webpage._load_client_html_template(), PAGE)
        get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
