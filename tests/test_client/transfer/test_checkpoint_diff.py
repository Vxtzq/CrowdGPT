"""Exercise foreground/prefetch with real files and an in-memory pinned HF origin."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from unittest import mock
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from support.stub_client import client  # noqa: E402

w = client.weights
cp = w.checkpoint_diff
REV, BASE = "b" * 40, "a" * 40
REPO = "example/test"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def frame(data):
    data = zlib.compress(data, 3)
    return struct.pack("<I", len(data)) + data


class CheckpointDiffTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.stop = threading.Event()
        self.old = bytes(cp.BLOCK + 13)
        self.new = b"X" * len(self.old)
        self.delta = frame(self.new[:cp.BLOCK]) + frame(self.new[cp.BLOCK:])
        self.row = dict(size=len(self.new), baseSha256=sha(self.old), patchSha256=sha(self.delta),
                        targetSha256=sha(self.new), patchSize=len(self.delta))
        self.meta = dict(codec="xor-zlib-v1", patchOnly=True, baseRevision=BASE,
                         baseStep=10, step=11, files={"model": self.row})
        self.info = dict(size=len(self.new), sha256=sha(self.new))
        self.cfg = dict(repo=REPO, source="huggingface", step=11, revision=REV,
                        checkpointDiff=self.meta, files={"model": self.info})
        self.calls = []
        for name in ("CROWDGPT_CHECKPOINT_DIFF", "CROWDGPT_PREFETCH"):
            if name in os.environ:
                self.addCleanup(os.environ.__setitem__, name, os.environ[name])
            else:
                self.addCleanup(os.environ.pop, name, None)
            os.environ[name] = "1"
        self.start(mock.patch.object(w.storage, "CHECKPOINT_DIR", self.root))
        self.start(mock.patch.object(w.config, "MODELDATA_ENDPOINT", "https://huggingface.co"))
        self.start(mock.patch.object(w.config, "ENGRAM_ACTIVE", False))
        self.start(mock.patch.object(w, "_load_safetensors_flat", side_effect=lambda p, *_: p.read_bytes()))
        self.start(mock.patch.object(w.requests, "get", side_effect=self.get))
        self.start(mock.patch.object(w, "_hf_head_identity", return_value=(sha(self.old), len(self.old))))
        self.start(mock.patch.object(w.download.time, "sleep", return_value=None))
        self.base = w._weight_blob_path("model", sha(self.old), len(self.old), BASE)
        self.dest = w._weight_blob_path("model", sha(self.new), len(self.new), REV)

    def start(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def get(self, url, **kwargs):
        self.calls.append(url)
        response = mock.MagicMock(ok=True, status_code=200, headers={})
        response.__enter__.return_value = response
        prefix = f"https://huggingface.co/{REPO}/resolve/"
        if url == f"https://huggingface.co/api/models/{REPO}":
            response.json.return_value = {"sha": REV, "siblings": [{"rfilename": "checkpoint_diff.json"}]}
            return response
        if url == prefix + REV + "/checkpoint_diff.json":
            response.iter_content.return_value = [json.dumps(self.meta).encode()]
            return response
        data = {BASE + "/model_bf16.safetensors": self.old, REV + "/model_bf16.xor.bin": self.delta,
                REV + "/model_bf16.safetensors": self.new}[url.removeprefix(prefix)]
        response.iter_content.return_value = [data]
        return response

    def fetch(self):
        return w.fetch_weights_from_hf({"weights": self.cfg}, self.stop, lambda *args: None)

    def test_cold_then_cached_then_prune(self):
        self.assertEqual(self.fetch(), (self.new, None))
        self.assertEqual(len(self.calls), 2)
        self.assertIn(BASE, self.calls[0])
        self.assertTrue(self.calls[1].endswith(".xor.bin"))
        self.calls.clear()
        self.assertEqual(self.fetch(), (self.new, None))
        self.assertFalse(self.calls)
        client.hf_cache.prune_hf_cache()
        self.assertTrue(self.base.is_file())
        self.assertTrue(self.dest.is_file())
        # One newer revision (e.g. a canary track) keeps both the canonical target AND its patch anchor warm.
        latest = w._weight_blob_path("model", "c"*64, 1, "other")
        latest.write_bytes(b"z")
        os.utime(latest, (2_000_000_000, 2_000_000_000))
        client.hf_cache.prune_hf_cache()
        self.assertTrue(self.base.is_file())
        self.assertTrue(self.dest.is_file())
        # A second newer revision pushes dest past MAX_CACHED_REVISIONS=2, pruning both dest and its anchor.
        newest = w._weight_blob_path("model", "d"*64, 1, "newer")
        newest.write_bytes(b"w")
        os.utime(newest, (2_100_000_000, 2_100_000_000))
        client.hf_cache.prune_hf_cache()
        self.assertFalse(self.base.exists())
        self.assertFalse(self.dest.exists())
        self.assertTrue(latest.is_file())
        self.assertTrue(newest.is_file())

    def test_prefetch_and_foreground_share_verified_target(self):
        w.prefetch_latest_hf_weights(repo_id=REPO)
        self.assertEqual(self.dest.read_bytes(), self.new)
        self.assertEqual(len(self.calls), 4)
        self.calls.clear()
        self.assertEqual(self.fetch(), (self.new, None))
        self.assertFalse(self.calls)

    def test_bad_cache_is_repaired(self):
        self.base.write_bytes(self.new)
        self.dest.write_bytes(self.old)
        self.assertEqual(self.fetch(), (self.new, None))
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.base.read_bytes(), self.old)

    def test_paired_without_base_gets_only_full_target(self):
        self.meta["patchOnly"] = False
        self.assertEqual(self.fetch(), (self.new, None))
        self.assertEqual(len(self.calls), 1)
        self.assertIn(REV + "/model_bf16.safetensors", self.calls[0])

    def test_bad_patch_paired_falls_back_to_checked_full(self):
        self.meta["patchOnly"] = False
        self.base.write_bytes(self.old)
        self.row["patchSha256"] = "0"*64
        self.assertEqual(self.fetch(), (self.new, None))
        self.assertEqual(len(self.calls), 2)
        self.assertIn(REV + "/model_bf16.safetensors", self.calls[1])

    def test_bad_patch_only_never_substitutes_old_full(self):
        self.base.write_bytes(self.old)
        self.delta = self.delta[:-1] + bytes([self.delta[-1] ^ 1])
        with self.assertRaises(RuntimeError):
            self.fetch()
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.base.read_bytes(), self.old)

    def test_declined_or_invalid_required_patch_makes_no_request(self):
        for key, value in [("baseRevision", REV), ("baseRevision", "../outside"), ("codec", "other"),
                           ("step", 12), ("patchOnly", 1), ("baseStep", 11)]:
            with self.subTest(key=key), mock.patch.dict(self.meta, {key: value}), self.assertRaises(ValueError):
                self.fetch()
        for key, value in [("size", 1), ("patchSize", len(self.new)), ("targetSha256", "0"*64)]:
            with self.subTest(key=key), mock.patch.dict(self.row, {key: value}), self.assertRaises(ValueError):
                self.fetch()
        with mock.patch.dict(self.cfg, {"repo": "../foo"}), self.assertRaises(ValueError):
            self.fetch()
        os.environ["CROWDGPT_CHECKPOINT_DIFF"] = "0"
        with self.assertRaises(ValueError):
            self.fetch()
        self.assertFalse(self.calls)

    def test_wrong_bytes_even_with_correct_size_never_installed(self):
        self.meta["patchOnly"] = False
        self.new = self.old
        with self.assertRaises(RuntimeError):
            self.fetch()
        self.assertFalse(self.dest.exists())

    def test_corrupt_framing_keeps_existing_destination_intact(self):
        self.base.write_bytes(self.old)
        self.dest.write_bytes(b"existing")
        patch = self.root / "bad.bin"
        for data in (self.delta + b"x", self.delta[:-1], struct.pack("<I", 2**31),
                     frame(self.new + b"overflow"), frame(b""), frame(self.old)):
            patch.write_bytes(data)
            row = dict(self.row, patchSize=len(data), patchSha256=sha(data))
            with self.assertRaises(ValueError):
                cp.reconstruct(self.base, patch, self.dest, row, self.stop)
            self.assertEqual(self.dest.read_bytes(), b"existing")

    def test_cancelled_reconstruction_is_atomic(self):
        self.base.write_bytes(self.old)
        patch = self.root / "patch"
        patch.write_bytes(self.delta)
        stop = mock.Mock()
        stop.is_set.side_effect = [False, True]
        with self.assertRaises(KeyboardInterrupt):
            cp.reconstruct(self.base, patch, self.dest, self.row, stop)
        self.assertFalse(self.dest.exists())
        self.assertFalse(list(self.dest.parent.glob(".rebuild-*")))
