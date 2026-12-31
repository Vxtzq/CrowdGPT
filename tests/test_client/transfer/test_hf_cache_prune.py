"""Concurrent pruning safety for hf_cache.prune_hf_cache."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import client


def _make_blob(blobs: Path, name: str, size: int, mtime: float) -> Path:
    path = blobs / name
    path.write_bytes(b"x" * size)
    os.utime(path, (mtime, mtime))
    return path


class PruneHfCacheToctouTests(unittest.TestCase):
    def test_vanishing_blob_during_role_and_size_stat_does_not_abort_prune(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoints"
            blobs = ckpt / "hf_weights" / "blobs"
            blobs.mkdir(parents=True)
            vanished = _make_blob(blobs, "model__aaa__10.safetensors", 10, 100.0)
            old_blob = _make_blob(blobs, "model__bbb__10.safetensors", 10, 200.0)
            mid_blob = _make_blob(blobs, "model__ccc__10.safetensors", 10, 300.0)
            new_blob = _make_blob(blobs, "model__ddd__10.safetensors", 10, 400.0)
            stale_part = ckpt / "stale.part"
            stale_part.write_bytes(b"partial")
            os.utime(stale_part, (1.0, 1.0))

            real_stat = Path.stat

            def racing_stat(self_path, *args, **kwargs):
                if self_path == vanished:
                    raise FileNotFoundError(self_path)
                return real_stat(self_path, *args, **kwargs)

            logs = []
            with mock.patch.object(client.storage, "CHECKPOINT_DIR", ckpt), \
                 mock.patch.object(client.hf_cache.launcher, "CLIENT_FILE", Path(tmp) / "client.py"), \
                 mock.patch.object(client.hf_cache.upload, "_upload_active", lambda: False), \
                 mock.patch.object(Path, "stat", racing_stat):
                client.hf_cache.prune_hf_cache(log_fn=logs.append)

            self.assertFalse(old_blob.exists(), "revision beyond MAX_CACHED_REVISIONS=2 should be pruned")
            self.assertTrue(mid_blob.exists(), "second newest revision should be kept (canonical + canary)")
            self.assertTrue(new_blob.exists(), "newest revision should be kept")
            self.assertFalse(stale_part.exists(), "stale .part cleanup must still run")

    def test_size_cap_accounts_for_already_unlinked_victim_without_overpruning(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoints"
            blobs = ckpt / "hf_weights" / "blobs"
            blobs.mkdir(parents=True)
            # Distinct roles so role-pruning keeps all three; size cap must drop only the oldest.
            oldest = _make_blob(blobs, "a__1__600.safetensors", 600, 100.0)
            middle = _make_blob(blobs, "b__2__400.safetensors", 400, 200.0)
            newest = _make_blob(blobs, "c__3__400.safetensors", 400, 300.0)

            real_unlink = Path.unlink

            def racing_unlink(self_path, *args, **kwargs):
                if self_path == oldest:
                    real_unlink(self_path, *args, **kwargs)
                    raise FileNotFoundError(self_path)
                return real_unlink(self_path, *args, **kwargs)

            # Cap = 1000 bytes (middle + newest = 800 <= cap once oldest is gone)
            cap_gb = 1000 / 1024**3
            with mock.patch.object(client.storage, "CHECKPOINT_DIR", ckpt), \
                 mock.patch.object(client.hf_cache.launcher, "CLIENT_FILE", Path(tmp) / "client.py"), \
                 mock.patch.object(client.hf_cache.upload, "_upload_active", lambda: False), \
                 mock.patch.object(client.hf_cache, "MAX_HF_CACHE_GB", cap_gb), \
                 mock.patch.object(Path, "unlink", racing_unlink):
                client.hf_cache.prune_hf_cache()

            self.assertFalse(oldest.exists())
            self.assertTrue(middle.exists(), "middle blob must not be over-pruned after oldest vanished")
            self.assertTrue(newest.exists())

    def test_permission_error_on_locked_victim_continues_to_next_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoints"
            blobs = ckpt / "hf_weights" / "blobs"
            blobs.mkdir(parents=True)
            locked = _make_blob(blobs, "a__1__600.safetensors", 600, 100.0)
            middle = _make_blob(blobs, "b__2__400.safetensors", 400, 200.0)
            newest = _make_blob(blobs, "c__3__400.safetensors", 400, 300.0)

            real_unlink = Path.unlink

            def locked_unlink(self_path, *args, **kwargs):
                if self_path == locked:
                    raise PermissionError("file in use")
                return real_unlink(self_path, *args, **kwargs)

            cap_gb = 1000 / 1024**3
            with mock.patch.object(client.storage, "CHECKPOINT_DIR", ckpt), \
                 mock.patch.object(client.hf_cache.launcher, "CLIENT_FILE", Path(tmp) / "client.py"), \
                 mock.patch.object(client.hf_cache.upload, "_upload_active", lambda: False), \
                 mock.patch.object(client.hf_cache, "MAX_HF_CACHE_GB", cap_gb), \
                 mock.patch.object(Path, "unlink", locked_unlink):
                client.hf_cache.prune_hf_cache()

            self.assertTrue(locked.exists())
            self.assertFalse(middle.exists(), "locked victim stays counted so middle is pruned to reach cap")
            self.assertTrue(newest.exists())


if __name__ == "__main__":
    unittest.main()
