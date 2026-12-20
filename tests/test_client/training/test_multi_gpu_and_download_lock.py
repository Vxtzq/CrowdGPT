"""Tests for --gpus single-slot micro-batch parallelism and cross-process download lock."""

import ast
import contextlib
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

try:
    import torch
    from torch import nn

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

try:
    import msvcrt
except ImportError:
    msvcrt = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from support.client_files import REPO, client_source

CLIENT = REPO / "client.py"
SOURCE = client_source()  # client.py and the crowdgpt.client modules as one text
TREE = ast.parse(SOURCE)


def _load(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in names:
            if isinstance(node, ast.FunctionDef):
                node.decorator_list = [
                    d
                    for d in node.decorator_list
                    if not (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "no_grad")
                ]
            body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(CLIENT), "exec"), ns)
    return ns


class MultiGpuSpecTests(unittest.TestCase):
    def setUp(self):
        log = logging.getLogger("test_mgpu")
        log.addHandler(logging.NullHandler())
        self.ns = _load(
            ("_parse_gpus_spec", "_pin_multi_gpus", "_partition_microbatches"),
            {
                "log": log,
                "storage": SimpleNamespace(
                    _GPU_PIN=None, _MULTI_GPU_INDICES=[]
                ),  # the pin state lives in crowdgpt.client.core.storage
                "_gpu_devices": lambda backend=None: [
                    (0, "RTX 4090 A", "aaa"),
                    (1, "RTX 4090 B", "bbb"),
                    (2, "RTX 4090 C", "ccc"),
                ],
            },
        )

    def test_parse_gpus_spec_valid(self):
        parse = self.ns["_parse_gpus_spec"]
        self.assertEqual(parse("all"), "all")
        self.assertEqual(parse("ALL"), "all")
        self.assertEqual(parse("0,1"), [0, 1])
        self.assertEqual(parse("2, 0, 2"), [2, 0])
        self.assertEqual(parse("1"), [1])

    def test_parse_gpus_spec_rejects_invalid(self):
        parse = self.ns["_parse_gpus_spec"]
        for bad in ("", "  ", "-1", "0,-2", "abc", "0,", ",1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(bad)

    def test_pin_multi_gpus_sets_primary_and_indices(self):
        pin = self.ns["_pin_multi_gpus"]
        self.assertEqual(pin("1,2"), [1, 2])
        self.assertEqual(self.ns["storage"]._GPU_PIN, 1)
        self.assertEqual(self.ns["storage"]._MULTI_GPU_INDICES, [1, 2])

        self.assertEqual(pin("all"), [0, 1, 2])
        self.assertEqual(self.ns["storage"]._GPU_PIN, 0)
        self.assertEqual(self.ns["storage"]._MULTI_GPU_INDICES, [0, 1, 2])

    def test_pin_multi_gpus_rejects_missing_index(self):
        with self.assertRaises(RuntimeError) as cm:
            self.ns["_pin_multi_gpus"]("0,5")
        self.assertIn("GPU 5 not found", str(cm.exception))
        self.assertIn("0 = RTX 4090 A", str(cm.exception))

    def test_partition_microbatches_round_robin_covers_all(self):
        part = self.ns["_partition_microbatches"]
        items = list(range(8))
        buckets = part(items, 2)
        self.assertEqual(buckets, [[0, 2, 4, 6], [1, 3, 5, 7]])
        buckets3 = part(items, 3)
        self.assertEqual(sorted(x for b in buckets3 for x in b), items)
        self.assertEqual([len(b) for b in buckets3], [3, 3, 2])


class CrossProcessDownloadLockTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="crowdgpt-lock-"))
        self.addCleanup(lambda: [p.unlink(missing_ok=True) for p in self.tmp.glob("*")] or self.tmp.rmdir())
        self.ns = _load(
            ("_cross_process_lock",),
            {
                "os": os,
                "sys": sys,
                "time": time,
                "Path": Path,
                "contextmanager": contextlib.contextmanager,
                "msvcrt": msvcrt,
            },
        )

    def test_cross_process_lock_blocks_second_process_and_honors_stop_event(self):
        lock_file = self.tmp / "weights.safetensors.lock"
        # Spawn a child process that acquires the same OS file lock and holds it for 0.8s
        child_code = f"""
import os, sys, time
p = {str(lock_file)!r}
fd = os.open(p, os.O_CREAT | os.O_RDWR, 0o600)
if sys.platform == 'win32':
    import msvcrt
    os.write(fd, b'0')
    os.lseek(fd, 0, os.SEEK_SET)
    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
else:
    import fcntl
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
print('LOCKED', flush=True)
time.sleep(0.8)
if sys.platform == 'win32':
    os.lseek(fd, 0, os.SEEK_SET)
    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    fcntl.flock(fd, fcntl.LOCK_UN)
os.close(fd)
"""
        proc = subprocess.Popen(
            [sys.executable, "-c", child_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            line = proc.stdout.readline().strip()
            if line != "LOCKED":
                self.fail(f"child failed to lock: {line!r}, stderr={proc.stderr.read()!r}")

            # First verify stop_evt interrupts waiting immediately
            stop_evt = threading.Event()
            threading.Timer(0.15, stop_evt.set).start()
            t0 = time.monotonic()
            with self.assertRaises(KeyboardInterrupt):
                with self.ns["_cross_process_lock"](lock_file, stop_evt=stop_evt, poll_s=0.05):
                    pass
            self.assertLess(time.monotonic() - t0, 0.7)

            # Next verify parent acquires lock once child releases
            t1 = time.monotonic()
            with self.ns["_cross_process_lock"](lock_file, stop_evt=threading.Event(), poll_s=0.05):
                waited = time.monotonic() - t1
            self.assertGreaterEqual(waited, 0.2)
        finally:
            try:
                proc.wait(timeout=10)
            finally:
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()

    def test_download_lock_deduplicates_concurrent_downloaders(self):
        dest = self.tmp / "model_blob.safetensors"
        calls = {"get": 0}
        gate = threading.Event()

        class _FakeResp:
            status_code = 200
            headers: ClassVar[dict] = {"content-length": "8"}

            def iter_content(self, chunk_size=1024):
                gate.wait(timeout=2.0)
                yield b"12345678"

            def raise_for_status(self):
                pass

        def fake_get(url, **kw):
            calls["get"] += 1
            return _FakeResp()

        dl_ns = {
            "os": os,
            "sys": sys,
            "time": time,
            "threading": threading,
            "Path": Path,
            "contextmanager": contextlib.contextmanager,
            "msvcrt": msvcrt,
            "_DOWNLOAD_LOCKS": {},
            "_DOWNLOAD_LOCKS_GUARD": threading.Lock(),
            "storage": SimpleNamespace(_PART_SUFFIX=".part"),
            "STREAM_CONNECT_TIMEOUT": 5,
            "STREAM_READ_TIMEOUT": 5,
            "requests": SimpleNamespace(get=fake_get),
        }
        _load(("_cross_process_lock", "_download_file_with_progress"), dl_ns)
        # Use two separate in-process lock dicts to simulate two independent processes hitting the same file
        dl_ns2 = dict(dl_ns)
        dl_ns2["_DOWNLOAD_LOCKS"] = {}
        dl_ns2["_DOWNLOAD_LOCKS_GUARD"] = threading.Lock()
        dl_ns2["storage"] = SimpleNamespace(_PART_SUFFIX=".gpu-b.part")
        _load(("_cross_process_lock", "_download_file_with_progress"), dl_ns2)

        out = []
        stop = threading.Event()
        t1 = threading.Thread(
            target=lambda: out.append(
                dl_ns["_download_file_with_progress"](
                    "https://hf.invalid/m", dest, lambda *a: None, stop, expected_size=8
                )
            )
        )
        t2 = threading.Thread(
            target=lambda: out.append(
                dl_ns2["_download_file_with_progress"](
                    "https://hf.invalid/m", dest, lambda *a: None, stop, expected_size=8
                )
            )
        )
        t1.start()
        time.sleep(0.1)
        t2.start()
        time.sleep(0.15)
        gate.set()
        t1.join(timeout=5)
        t2.join(timeout=5)
        self.assertEqual(len(out), 2)
        self.assertEqual(dest.read_bytes(), b"12345678")
        self.assertEqual(calls["get"], 1, "Second worker should reuse completed blob instead of downloading twice")


@unittest.skipUnless(_HAS_TORCH, "requires torch")
class MultiGpuNumericParityTests(unittest.TestCase):
    def test_parallel_microbatch_reduction_matches_single_model_dense_and_sparse(self):
        ns = _load(
            ("_sync_replica_weights", "_reduce_replica_grads", "_partition_microbatches"),
            {
                "torch": torch,
            },
        )

        class TinyNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.main_device = torch.device("cpu")
                self.emb = nn.Embedding(32, 8)
                self.sparse_emb = nn.Embedding(64, 8, sparse=True)
                self.fc = nn.Linear(8, 8)

            def forward(self, x):
                return self.fc(self.emb(x) + self.sparse_emb(x % 64))

        torch.manual_seed(123)
        serial = TinyNet()
        primary = TinyNet()
        replica = TinyNet()
        ns["_sync_replica_weights"](serial, [primary, replica])

        accum = 8
        batches = [torch.randint(0, 32, (2, 6)) for _ in range(accum)]
        targets = [torch.randn(2, 6, 8) for _ in range(accum)]

        # Serial reference
        for xb, yb in zip(batches, targets):
            loss = ((serial(xb) - yb) ** 2).mean() / accum
            loss.backward()

        # Parallel 2-worker split: even batches on primary, odd batches on replica
        for pos, (xb, yb) in enumerate(zip(batches, targets)):
            m = primary if pos % 2 == 0 else replica
            loss = ((m(xb) - yb) ** 2).mean() / accum
            loss.backward()
        ns["_reduce_replica_grads"](primary, [replica])

        # Every dense and sparse gradient must match serial reference
        for (name, ps), (_, pp) in zip(serial.named_parameters(), primary.named_parameters()):
            gs = ps.grad.to_dense() if ps.grad.is_sparse else ps.grad
            gp = pp.grad.to_dense() if pp.grad.is_sparse else pp.grad
            self.assertTrue(torch.allclose(gs, gp, atol=1e-6, rtol=1e-5), f"grad mismatch on {name}")
        # Replica grads were cleared after reduction
        for rp in replica.parameters():
            self.assertIsNone(rp.grad)


class ClientSourceContractTests(unittest.TestCase):
    def test_client_py_parses_cleanly(self):
        ast.parse(SOURCE)

    def test_gpus_cli_flag_and_mutual_exclusion_present(self):
        self.assertIn('"--gpus"', SOURCE)
        self.assertIn("--gpu and --gpus cannot be combined", SOURCE)
        self.assertIn("_cross_process_lock", SOURCE)


if __name__ == "__main__":
    unittest.main()
