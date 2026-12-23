"""The copies an update keeps: none of a file that already is the new one, dated now, and cleaned up after 24 h
(next to client.py and in the package folder `--repair` writes into).

    python -m unittest discover -s tests -p test_update_backups.py -v
"""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import client

NEW = ("NEW_PY\n", "NEW_HTML\n")
DAY = 24 * 60 * 60


class _Home(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="backups-")).resolve()
        import shutil

        self.addCleanup(shutil.rmtree, self.home, True)
        p = mock.patch.object(client, "__file__", str(self.home / "client.py"))
        p.start()
        self.addCleanup(p.stop)

    def put(self, name, text, age=0):
        path = self.home / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
        t = time.time() - age
        os.utime(path, (t, t))
        return path

    def baks(self):
        return sorted(p.relative_to(self.home).as_posix() for p in self.home.rglob("*.bak"))


class ApplyUpdate(_Home):
    def test_a_file_that_already_is_the_new_one_is_not_backed_up(self):
        self.put("client.py", "OLD_PY\n")
        self.put("client.html", NEW[1])
        self.put("client.html.bak", "THE REAL PREVIOUS HTML\n")
        self.assertTrue(client._apply_update(NEW))
        self.assertEqual(self.baks(), ["client.html.bak", "client.py.bak"])
        self.assertEqual(
            (self.home / "client.html.bak").read_text(),
            "THE REAL PREVIOUS HTML\n",
            "not overwritten by the same version",
        )
        self.assertEqual((self.home / "client.py.bak").read_text(), "OLD_PY\n")

    def test_installing_the_same_version_twice_keeps_the_first_backup(self):
        self.put("client.py", "OLD_PY\n")
        self.put("client.html", "OLD_HTML\n")
        self.assertTrue(client._apply_update(NEW))
        self.assertTrue(client._apply_update(NEW))
        self.assertEqual((self.home / "client.py.bak").read_text(), "OLD_PY\n")
        self.assertEqual((self.home / "client.html.bak").read_text(), "OLD_HTML\n")

    def test_when_both_files_match_the_handoff_is_still_written(self):
        self.put("client.py", NEW[0])
        self.put("client.html", NEW[1])
        with mock.patch.object(client, "_keep_manifest", return_value=True) as keep:
            self.assertTrue(client._apply_update((*NEW, (b"manifest", "sig"))))
        keep.assert_called_once()
        self.assertEqual(self.baks(), [])

    def test_a_backup_is_dated_now_not_like_the_old_file(self):
        self.put("client.py", "OLD_PY\n", age=30 * DAY)
        self.assertTrue(client._apply_update(NEW))
        self.assertLess(time.time() - (self.home / "client.py.bak").stat().st_mtime, 60)


class Prune(_Home):
    def _prune(self):
        hf_cache = client.hf_cache
        with (
            mock.patch.object(client, "CLIENT_FILE", self.home / "client.py"),
            mock.patch.object(hf_cache.storage, "CHECKPOINT_DIR", self.home / "ck"),
            mock.patch.object(hf_cache.upload, "_upload_active", lambda: False),
        ):
            (self.home / "ck").mkdir(exist_ok=True)
            hf_cache.prune_hf_cache()

    def test_old_copies_go_next_to_client_py_and_in_the_package_folder(self):
        old = 2 * DAY
        for name in ("client.py.bak", "client.html.bak", "crowdgpt/client/app/gui.py.bak", "crowdgpt/client/x.py.new"):
            self.put(name, "x", age=old)
        self._prune()
        self.assertEqual(sorted(p.relative_to(self.home).as_posix() for p in self.home.rglob("*") if p.is_file()), [])

    def test_a_copy_outside_the_release_folder_stays(self):
        self.put("crowdgpt/ng/notes.py.bak", "x", age=5 * DAY)
        self.put("crowdgpt/hivemind/a.py.bak", "x", age=5 * DAY)
        self._prune()
        self.assertEqual(self.baks(), ["crowdgpt/hivemind/a.py.bak", "crowdgpt/ng/notes.py.bak"])

    def test_a_copy_younger_than_24_h_stays(self):
        self.put("client.py.bak", "x", age=DAY - 600)
        self.put("crowdgpt/client/app/gui.py.bak", "x", age=60)
        self._prune()
        self.assertEqual(self.baks(), ["client.py.bak", "crowdgpt/client/app/gui.py.bak"])

    def test_files_that_are_not_copies_stay(self):
        self.put("crowdgpt/client/app/gui.py", "x", age=5 * DAY)
        self.put("client.py", "x", age=5 * DAY)
        self._prune()
        self.assertTrue((self.home / "crowdgpt/client/app/gui.py").exists() and (self.home / "client.py").exists())


if __name__ == "__main__":
    unittest.main()
