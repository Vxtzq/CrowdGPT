"""The handoff file of an update carries the manifest the new client.py was checked against.

Other threads read the signed manifest too (the idle look for a release, the hardware warm-up) and replace the
shared copy. The update takes its own copy when it verifies the release, and an update whose handoff cannot be
written is not installed: the new client.py would find an old package and run as a development build.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support.release_signing import signed_release
from support.stub_client import client

CODE = 'CLIENT_VERSION = "9.9"\nprint("hi")\n'
HTML = "<!doctype html><html>__LOGO__ __LOGO_DARK__ __VERSION__</html>"
_REAL_FETCH = client._fetch_remote_version
PINS = {"crowdgpt/client/core/config.py": "c" * 64}


class Handoff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        (self.base / "client.py").write_text("old", encoding="utf-8")
        (self.base / "client.html").write_text("old", encoding="utf-8")
        saved = (dict(client._REMOTE_EXTRA), list(client._REMOTE_ROOTS), list(client._REMOTE_MANIFEST))

        def restore():
            client._REMOTE_EXTRA.clear()
            client._REMOTE_EXTRA.update(saved[0])
            client._REMOTE_ROOTS[:] = saved[1]
            client._REMOTE_MANIFEST[:] = saved[2]

        self.addCleanup(restore)
        for p in (
            mock.patch.object(client, "__file__", str(self.base / "client.py")),
            mock.patch.object(client, "_fetch_remote_version", lambda: signed_release(client, "9.9", PINS)),
            mock.patch.object(client, "_download_new_client", lambda *_a: (CODE, HTML)),
        ):
            p.start()
            self.addCleanup(p.stop)

    def pending(self):
        return self.base / client.PENDING_FILE

    def test_the_handoff_is_the_manifest_that_was_verified_even_if_the_shared_copy_is_cleared(self):
        version, files = client._newer_release()
        self.assertEqual(version, "9.9")
        checked = bytes(client._REMOTE_MANIFEST[0])
        client._REMOTE_MANIFEST[:] = []  # another thread's read, between the check and the install
        self.assertTrue(client._apply_update(files))
        self.assertEqual(self.pending().read_bytes(), checked)
        self.assertEqual((self.base / "client.py").read_text(encoding="utf-8"), CODE)

    def test_the_shared_manifest_is_not_emptied_while_the_network_is_read(self):
        signed_release(client, "9.9", PINS)
        before = list(client._REMOTE_MANIFEST)
        seen = []

        def get(*_a, **_k):
            seen.append(list(client._REMOTE_MANIFEST))
            raise OSError("offline")

        with (
            mock.patch.object(client, "_fetch_remote_version", _REAL_FETCH),
            mock.patch.object(client, "UPDATE_PUBKEYS", ("x",)),
            mock.patch.object(client.requests, "get", side_effect=get),
        ):
            self.assertEqual(client._fetch_remote_version(), (None, None, None))
        self.assertEqual(seen, [before])

    def test_an_update_that_cannot_write_its_handoff_is_not_installed(self):
        _version, files = client._newer_release()
        with mock.patch.object(client, "_keep_manifest", return_value=False):
            self.assertFalse(client._apply_update(files))
        self.assertEqual((self.base / "client.py").read_text(encoding="utf-8"), "old")
        self.assertEqual((self.base / "client.html").read_text(encoding="utf-8"), "old")
        self.assertFalse(self.pending().exists())

    def test_a_caller_with_no_manifest_installs_without_a_handoff(self):
        client._REMOTE_MANIFEST[:] = []
        self.assertTrue(client._apply_update((CODE, HTML)))
        self.assertFalse(self.pending().exists())

    def test_a_concurrent_failed_read_cannot_leave_the_update_without_its_manifest(self):
        def fetch():
            release = signed_release(client, "9.9", PINS)
            client._REMOTE_MANIFEST[:] = []  # the idle look's read failed, right after ours
            return release

        with mock.patch.object(client, "_fetch_remote_version", fetch):
            version, files = client._newer_release()
        self.assertEqual(version, "9.9")
        self.assertTrue(client._apply_update(files))
        self.assertEqual(self.pending().read_bytes(), files[2][0])

    def test_a_release_read_without_its_manifest_is_not_installed(self):
        with mock.patch.object(client, "_fetch_remote_version", lambda: ("9.9", "a" * 64, "b" * 64)):
            self.assertEqual(client._newer_release(), (None, None))
        release = signed_release(client, "8.8", PINS)  # a manifest of another version
        with mock.patch.object(
            client, "_fetch_remote_version", lambda: client._Release(("9.9", "a" * 64, "b" * 64), release.manifest)
        ):
            self.assertEqual(client._newer_release(), (None, None))

    def test_repair_writes_the_manifest_it_read_even_if_the_shared_copy_is_cleared(self):
        def fetch():
            release = signed_release(client, "9.9", PINS)
            client._REMOTE_MANIFEST[:] = []
            return release

        with mock.patch.object(client, "_fetch_remote_version", fetch):
            restored, newer = client._repair(lambda *_a: None)
        self.assertEqual(newer, "9.9")
        self.assertEqual(self.pending().read_bytes(), signed_release(client, "9.9", PINS).manifest[0])

    def test_a_failed_update_puts_back_the_handoff_that_was_there(self):
        _version, files = client._newer_release()
        self.pending().parent.mkdir(parents=True, exist_ok=True)
        self.pending().write_bytes(b"older handoff")
        Path(str(self.pending()) + ".sig").write_bytes(b"older sig")
        with mock.patch.object(client, "_keep_manifest", return_value=False):
            self.assertFalse(client._apply_update(files))
        self.assertEqual(self.pending().read_bytes(), b"older handoff")
        self.assertEqual(Path(str(self.pending()) + ".sig").read_bytes(), b"older sig")
        self.assertIn("handoff", client._APPLY_ERROR)

    def test_repair_says_when_it_was_the_handoff_that_failed(self):
        with (
            mock.patch.object(client, "_keep_manifest", return_value=False),
            mock.patch.object(client, "_PACKAGE_RETRY_DELAYS", ()),
        ):
            with self.assertRaisesRegex(RuntimeError, "handoff"):
                client._repair(lambda *_a: None)


if __name__ == "__main__":
    unittest.main()
