"""What the updater delivers, and what happens when the sparse codec cannot be imported.

This is the most dangerous code in the client — a wrong updater strands or bricks the fleet. An
update is client.py and client.html, nothing else: the sparse codec used to travel as a third
file, and is now a module of the crowdgpt.client package, which client.py brings to its own
version at start (tests/test_client/test_package.py). A manifest that still carries the old
`sha256_clientsparse` key must not bring the third file back.
"""
import hashlib
import sys
from pathlib import Path

try:  # pragma: no cover - environment, not code
    import pytest  # noqa: F401
    import torch  # noqa: F401
except ImportError as _missing:  # pragma: no cover
    raise __import__("unittest").SkipTest(f"needs pytest and torch: {_missing}")

import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

CODE = 'CLIENT_VERSION = "9.9"\nprint("hi")\n'
HTML = "<!doctype html><html>__LOGO__ __LOGO_DARK__ __VERSION__</html>"
SPARSE = "class SparseConfig:\n    def __init__(self, frac=0.03, error_feedback=True):\n        pass\n"
CODEC = "crowdgpt.client.transfer.sparse"
SHA = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()


class _Resp:
    def __init__(self, text):
        self.text = text
        self.status_code = 200

    def raise_for_status(self):
        pass


class _Requests:
    """Serves files by URL suffix."""
    def __init__(self, files):
        self.files = files

    def get(self, url, timeout=None):
        for suffix, body in self.files.items():
            if url.endswith(suffix):
                return _Resp(body)
        raise AssertionError(f"unexpected URL {url}")


class UpdateShipsTheCodecTest(unittest.TestCase):
    def setUp(self):
        import client
        self.C = client
        self._saved = (client.requests, client._apply_update, client.__file__)

    def tearDown(self):
        self.C.requests, _, self.C.__file__ = self._saved
        self.C._REMOTE_EXTRA.clear()

    def _http(self):
        self.C.requests = _Requests({"client.py": CODE, "client.html": HTML})

    def test_an_update_is_two_files(self):
        self._http()
        got = self.C._download_new_client("9.9", SHA(CODE), SHA(HTML))
        self.assertEqual(got, (CODE, HTML))

    def test_an_old_style_pin_does_not_bring_back_a_third_file(self):
        self._http()                                      # serves no crowd_sparse.py: asking for it would fail
        self.C._REMOTE_EXTRA["crowd_sparse.py"] = SHA(SPARSE)
        self.assertEqual(self.C._download_new_client("9.9", SHA(CODE), SHA(HTML)), (CODE, HTML))

    def test_a_tampered_client_is_refused(self):
        self._http()
        self.assertIsNone(self.C._download_new_client("9.9", SHA(CODE + "# injected\n"), SHA(HTML)))

    def test_apply_update_writes_two_files_and_keeps_backups(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self.C.__file__ = str(tmp / "client.py")          # _apply_update writes next to this
            (tmp / "client.py").write_text("old\n")
            self.assertTrue(self.C._apply_update((CODE, HTML)))
            self.assertEqual((tmp / "client.py").read_text(), CODE)
            self.assertEqual((tmp / "client.html").read_text(), HTML)
            self.assertTrue((tmp / "client.py.bak").exists())
            self.assertEqual(sorted(f.name for f in tmp.iterdir()), ["client.html", "client.py", "client.py.bak"])

    def test_apply_update_ignores_what_follows_the_two_files(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self.C.__file__ = str(tmp / "client.py")
            self.assertTrue(self.C._apply_update((CODE, HTML, SPARSE)))
            self.assertEqual(sorted(f.name for f in tmp.iterdir()), ["client.html", "client.py"])
            self.assertEqual(((tmp / "client.py").read_text(), (tmp / "client.html").read_text()), (CODE, HTML))

    def test_apply_update_refuses_fewer_than_two_files(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self.C.__file__ = str(tmp / "client.py")
            self.assertFalse(self.C._apply_update((CODE,)))
            self.assertEqual(list(tmp.iterdir()), [])

    def test_a_missing_codec_module_degrades_with_one_message_not_a_traceback(self):
        """It must not raise at submit time; it must fall back and say so once."""
        package = sys.modules.get(CODEC.rpartition(".")[0])
        saved, attr = sys.modules.get(CODEC), getattr(package, "sparse", None)
        sys.modules[CODEC] = None                        # makes importing the codec raise
        if attr is not None: del package.sparse          # `from crowdgpt.client.transfer import sparse` would find it there
        try:
            self.C.sparse_delta._SPARSE.update(cfg=None, key=("unset",), _reported=False)
            self.assertIsNone(self.C.sparse_delta._sparse_config(0.03))
            self.assertTrue(self.C.sparse_delta._SPARSE.get("_reported"))
        finally:
            if saved is not None:
                sys.modules[CODEC] = saved
            else:
                sys.modules.pop(CODEC, None)
            if attr is not None: package.sparse = attr
            self.C.sparse_delta._SPARSE.update(cfg=None, key=("unset",), _reported=False)


class ManifestTest(unittest.TestCase):
    def test_the_new_field_round_trips(self):
        import client
        man = (b"4.8\nsha256_clientpy: " + b"a" * 64 + b"\nsha256_clienthtml: " + b"b" * 64 +
               b"\nsha256_clientsparse: " + b"c" * 64 + b"\nexpires: 2027-05-30\n")
        m = client._parse_manifest(man)
        self.assertEqual(m["sha256_clientsparse"], "c" * 64)
        self.assertEqual(m["version"], "4.8")


if __name__ == "__main__":
    unittest.main()
