"""Resume files of tasks that never come back are deleted once they are old."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import client


class UnitCheckpointPrune(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(client.storage, "CHECKPOINT_DIR", directory))
        self.enterContext(mock.patch.object(client.storage, "_GPU_TAG", None))
        self.folder = directory / "unit_resume"
        self.folder.mkdir()

    def _file(self, name, age_h):
        f = self.folder / name
        f.write_bytes(b"x")
        t = time.time() - age_h * 3600
        os.utime(f, (t, t))
        return f

    def test_old_files_of_other_tasks_are_deleted(self):
        own = self._file("current.pt", 48)
        old = self._file("cut-off.pt", 13)
        old_tmp = self._file("crashed.tmp", 13)
        recent = self._file("recent.pt", 1)
        other = self._file("notes.txt", 48)
        with mock.patch.dict(client.os.environ, {"CROWDGPT_UNIT_CHECKPOINT_EVERY": "8"}):
            uck = client.unit_checkpoint.UnitCheckpoint.from_env("current")
        self.assertEqual(uck.path, own)
        self.assertTrue(own.exists())
        self.assertTrue(recent.exists())
        self.assertTrue(other.exists())
        self.assertFalse(old.exists())
        self.assertFalse(old_tmp.exists())

    def test_a_missing_folder_is_fine(self):
        self.folder.rmdir()
        client.unit_checkpoint.UnitCheckpoint.from_env("current")


if __name__ == "__main__":
    unittest.main()
