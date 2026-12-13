"""The updater must be able to deliver crowd_sparse.py, and must not change what it did before.

This is the most dangerous code in the client — a wrong updater strands or bricks the fleet —
so the two behaviours that matter are pinned here: a manifest that pins the module produces a
three-file update, and a manifest that does not (every release before 4.8) produces exactly the
two-file update it always did.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CODE = 'CLIENT_VERSION = "9.9"\nprint("hi")\n'
HTML = "<!doctype html><html>__LOGO__ __LOGO_DARK__ __VERSION__</html>"
SPARSE = "class SparseConfig:\n    def __init__(self, frac=0.03, error_feedback=True):\n        pass\n"
SHA = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()


class _Resp:
    def __init__(self, text):
        self.text = text
        self.status_code = 200

    def raise_for_status(self):
        pass


class _Requests:
    """Serves the three files by URL suffix, and can be told to serve a wrong one."""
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

    def _http(self, sparse=SPARSE):
        files = {"client.py": CODE, "client.html": HTML}
        if sparse is not None:
            files["crowd_sparse.py"] = sparse
        self.C.requests = _Requests(files)

    def test_a_manifest_pinning_the_module_yields_a_three_file_update(self):
        self._http()
        self.C._REMOTE_EXTRA["crowd_sparse.py"] = SHA(SPARSE)
        got = self.C._download_new_client("9.9", SHA(CODE), SHA(HTML))
        self.assertIsNotNone(got)
        self.assertEqual(len(got), 3)
        self.assertEqual(got[2], SPARSE)

    def test_a_manifest_without_the_module_still_yields_two_files(self):
        """Every release before 4.8 looks like this and must keep working unchanged."""
        self._http()
        self.C._REMOTE_EXTRA.pop("crowd_sparse.py", None)
        got = self.C._download_new_client("9.9", SHA(CODE), SHA(HTML))
        self.assertEqual(got, (CODE, HTML, None))

    def test_a_tampered_module_is_refused(self):
        self._http(sparse=SPARSE + "# injected\n")
        self.C._REMOTE_EXTRA["crowd_sparse.py"] = SHA(SPARSE)
        self.assertEqual(self.C._download_new_client("9.9", SHA(CODE), SHA(HTML)), (None, None, None))

    def test_a_module_that_does_not_compile_is_refused(self):
        broken = "def (:\n"
        self._http(sparse=broken)
        self.C._REMOTE_EXTRA["crowd_sparse.py"] = SHA(broken)
        self.assertEqual(self.C._download_new_client("9.9", SHA(CODE), SHA(HTML)), (None, None, None))

    def test_apply_update_writes_three_files_and_keeps_backups(self):
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        self.C.__file__ = str(tmp / "client.py")          # _apply_update writes next to this
        (tmp / "client.py").write_text("old\n")
        ok = self.C._apply_update((CODE, HTML, SPARSE))
        self.assertTrue(ok)
        self.assertEqual((tmp / "client.py").read_text(), CODE)
        self.assertEqual((tmp / "client.html").read_text(), HTML)
        self.assertEqual((tmp / "crowd_sparse.py").read_text(), SPARSE)
        self.assertTrue((tmp / "client.py.bak").exists())

    def test_apply_update_still_accepts_two_files(self):
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        self.C.__file__ = str(tmp / "client.py")
        self.assertTrue(self.C._apply_update((CODE, HTML)))
        self.assertFalse((tmp / "crowd_sparse.py").exists())

    def test_a_missing_codec_module_degrades_with_one_message_not_a_traceback(self):
        """It must not raise at submit time; it must fall back and say so once."""
        saved = sys.modules.get("crowd_sparse")
        sys.modules["crowd_sparse"] = None               # makes `import crowd_sparse` raise
        try:
            self.C._SPARSE.update(cfg=None, key=("unset",), _reported=False)
            self.assertIsNone(self.C._sparse_config(0.03))
            self.assertTrue(self.C._SPARSE.get("_reported"))
        finally:
            if saved is not None:
                sys.modules["crowd_sparse"] = saved
            else:
                sys.modules.pop("crowd_sparse", None)
            self.C._SPARSE.update(cfg=None, key=("unset",), _reported=False)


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
