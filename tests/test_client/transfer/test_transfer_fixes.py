"""Regression tests for engram delta chunked transfer, interruptible task_fetch/transport waits, and active .part pruning guard."""
from __future__ import annotations

import os
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import client as stub_client

try:
    import numpy as np
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class TransferWaitAndCachePruningTests(unittest.TestCase):
    def test_get_with_failover_wakes_immediately_on_stop_event_during_retry_backoff(self):
        waits = []
        calls = []

        class _StopDuringWait:
            def is_set(self):
                return False

            def wait(self, timeout):
                waits.append(timeout)
                return True

        def fake_get(url, **kw):
            calls.append(url)
            raise OSError("temporary failure")

        with mock.patch.object(stub_client.transport.requests, "get", side_effect=fake_get), \
             mock.patch.object(stub_client.transport.time, "sleep", side_effect=AssertionError("must use se.wait")):
            with self.assertRaises(KeyboardInterrupt):
                stub_client.transport._get_with_failover(
                    "https://coord.example", "/fl/task", se=_StopDuringWait(), retries=4
                )
        self.assertEqual(len(calls), 1)
        self.assertEqual(waits, [1])

    def test_post_json_with_retry_caps_backoff_exponent_over_many_attempts(self):
        waits = []

        class _FakeEvent:
            def is_set(self):
                return False

            def wait(self, timeout):
                waits.append(timeout)
                return False

        with mock.patch.object(stub_client.transport.requests, "post", side_effect=OSError("down")):
            with self.assertRaises(RuntimeError):
                stub_client.transport._post_json_with_retry(
                    "https://coord.example/fl/submit", {}, {}, lambda *a: None,
                    _FakeEvent(), retries=100, budget_s=6000,
                )
        self.assertGreater(len(waits), 50)
        self.assertTrue(all(w <= 60 for w in waits))

    def test_fetch_task_non_200_wait_is_interruptible_via_stop_event(self):
        se = threading.Event()
        resp = types.SimpleNamespace(
            status_code=503,
            headers={},
            text="busy",
            json=lambda: {"detail": "busy"},
            close=mock.Mock(),
        )

        def fake_get(*a, **k):
            se.set()
            return resp

        with mock.patch.object(stub_client.transport, "_get_with_failover", side_effect=fake_get), \
             mock.patch.object(stub_client.heartbeat.time, "sleep", side_effect=AssertionError("must not sleep after stop")):
            md, wb = stub_client.task_fetch.fetch_task("https://coord.example", {}, "bf16", se, lambda *a: None)
        self.assertIsNone(md)
        self.assertIsNone(wb)

    def test_prune_hf_cache_skips_part_files_with_active_download_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            blobs = ckpt / "hf_weights" / "blobs"
            blobs.mkdir(parents=True)
            active_dest = blobs / "model__aaa__100.safetensors"
            active_part = blobs / "model__aaa__100.safetensors.part"
            stale_part = blobs / "model__bbb__100.safetensors.part"
            active_part.write_bytes(b"in-progress")
            stale_part.write_bytes(b"abandoned")
            old = time.time() - (stub_client.hf_cache.STALE_PART_AGE_SEC + 120)
            os.utime(active_part, (old, old))
            os.utime(stale_part, (old, old))

            lock = threading.Lock()
            lock.acquire()
            try:
                with mock.patch.object(stub_client.storage, "CHECKPOINT_DIR", ckpt), \
                     mock.patch.object(stub_client.upload, "_upload_active", return_value=True), \
                     mock.patch.dict(stub_client.download._DOWNLOAD_LOCKS, {active_dest: lock}, clear=True):
                    stub_client.hf_cache.prune_hf_cache()
            finally:
                lock.release()

            self.assertTrue(active_part.exists(), "active download .part must not be pruned")
            self.assertFalse(stale_part.exists(), "unlocked stale .part should be pruned")


@unittest.skipUnless(_HAS_TORCH, "requires torch")
class EngramDeltaChunkedTransferTests(unittest.TestCase):
    def test_engram_sparse_delta_never_copies_full_ref_table_to_device(self):
        import client

        n_rows, dim = 64, 16
        torch.manual_seed(0)
        table = torch.randn(n_rows, dim, dtype=torch.float32)
        base = table.to(torch.bfloat16).clone()
        # Move only a few rows noticeably
        table[5] += 2.0
        table[42] -= 1.5

        max_to_rows = [0]

        class _TrackedRef:
            """Mimics a CPU bf16 reference tensor on a different device from `table`."""
            def __init__(self, data):
                self._data = data
                self.device = torch.device("meta")  # differs from table.device ("cpu")

            def to(self, device):
                max_to_rows[0] = max(max_to_rows[0], int(self._data.shape[0]))
                return self._data.to("cpu")

            def __getitem__(self, item):
                return _TrackedRef(self._data[item])

            def float(self):
                return self._data.float()

        for codec in ("bf16", "q4"):
            with self.subTest(codec=codec):
                max_to_rows[0] = 0
                idx_ref, val_ref = client.engram_delta._engram_sparse_delta(
                    table, base, frac=0.25, chunk=16, codec=codec
                )
                idx_got, val_got = client.engram_delta._engram_sparse_delta(
                    table, _TrackedRef(base), frac=0.25, chunk=16, codec=codec
                )
                self.assertLessEqual(max_to_rows[0], 16, "must never copy the whole table at once")
                np.testing.assert_array_equal(idx_got, idx_ref)
                np.testing.assert_array_equal(val_got, val_ref)


if __name__ == "__main__":
    unittest.main()
