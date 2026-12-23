"""Cross-process file locking for throughput.json updates."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from support.client_files import REPO
from support.stub_client import client

_HOLD_LOCK_HELPER = """
import json, os, sys, time
from pathlib import Path

repo, path_s, ready_s, release_s = sys.argv[1:5]
sys.path.insert(0, repo)
from crowdgpt.client.core import launcher
launcher.bind({"CLIENT_FILE": Path(path_s).parent / "client.py", "_DOCTOR_ONLY": True})
from crowdgpt.client.core import storage

target = Path(path_s)
ready = Path(ready_s)
release = Path(release_s)

with storage._local_file_lock(f"{target}.lock"):
    ready.write_text("locked", encoding="utf-8")
    deadline = time.monotonic() + 10.0
    while not release.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    payload = {"devices": {"CUDA|GPU A": {"bf16": {"tok_s": 4000.0, "at": 1}}}}
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    os.replace(str(tmp), str(target))
"""


class ThroughputFileLockTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "throughput.json"
        patcher = mock.patch.object(client.throughput, "THROUGHPUT_FILE", self.path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_record_throughput_holds_sibling_lock_around_read_modify_write(self):
        events = []
        real_load = client.throughput._load_throughput
        real_replace = os.replace

        @contextmanager
        def spy_lock(lock_path):
            events.append(("lock_enter", str(lock_path)))
            try:
                yield
            finally:
                events.append(("lock_exit", str(lock_path)))

        def spy_load():
            events.append(("load", None))
            return real_load()

        def spy_replace(src, dst):
            events.append(("replace", str(dst)))
            return real_replace(src, dst)

        with (
            mock.patch.object(client.storage, "_local_file_lock", side_effect=spy_lock),
            mock.patch.object(client.throughput, "_load_throughput", side_effect=spy_load),
            mock.patch.object(client.throughput.os, "replace", side_effect=spy_replace),
        ):
            rate = client.throughput._record_throughput("CUDA|GPU A", "bf16", 600_000, 600.0)

        self.assertEqual(rate, 1000.0)
        self.assertEqual(
            events,
            [
                ("lock_enter", f"{self.path}.lock"),
                ("load", None),
                ("replace", str(self.path)),
                ("lock_exit", f"{self.path}.lock"),
            ],
        )

    def test_short_run_does_not_create_lock_or_state_file(self):
        self.assertIsNone(client.throughput._record_throughput("CUDA|GPU A", "bf16", 4096, 5.0))
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])

    def test_failed_replace_cleans_up_temp_file(self):
        with (
            mock.patch.object(client.throughput.os, "replace", side_effect=OSError("disk full")),
            mock.patch.object(client.throughput.log, "warning") as warn,
        ):
            rate = client.throughput._record_throughput("CUDA|GPU A", "fp32", 600_000, 600.0)
        self.assertEqual(rate, 1000.0)
        warn.assert_called_once()
        self.assertFalse(self.path.exists())
        self.assertEqual([p.name for p in Path(self.tmp.name).iterdir()], ["throughput.json.lock"])

    def test_cross_process_lock_prevents_clobbering_concurrent_worker(self):
        ready = Path(self.tmp.name) / "ready"
        release = Path(self.tmp.name) / "release"
        proc = subprocess.Popen(
            [sys.executable, "-c", _HOLD_LOCK_HELPER, str(REPO), str(self.path), str(ready), str(release)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        t = None
        try:
            deadline = time.monotonic() + 20.0
            while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            if not ready.exists():
                detail = proc.communicate(timeout=5) if proc.poll() is not None else "timed out"
                self.fail(f"helper failed before locking: {detail}")

            entered = threading.Event()
            acquired = threading.Event()
            real_lock = client.storage._local_file_lock

            @contextmanager
            def observe_lock(lock_path):
                entered.set()
                with real_lock(lock_path):
                    acquired.set()
                    yield

            result = {}

            def record_b():
                result["rate"] = client.throughput._record_throughput("CUDA|GPU B", "fp32", 900_000, 600.0)

            with mock.patch.object(client.storage, "_local_file_lock", side_effect=observe_lock):
                t = threading.Thread(target=record_b)
                t.start()
                self.assertTrue(entered.wait(timeout=5.0), "_record_throughput did not reach _local_file_lock")
                time.sleep(0.15)
                self.assertFalse(acquired.is_set(), "_record_throughput acquired lock while helper still held it")
                self.assertTrue(t.is_alive(), "_record_throughput did not wait for the cross-process file lock")

                release.write_text("go", encoding="utf-8")
                stdout, stderr = proc.communicate(timeout=10)
                self.assertEqual(proc.returncode, 0, f"helper failed: stdout={stdout!r} stderr={stderr!r}")
                t.join(timeout=15)
                self.assertFalse(t.is_alive(), "_record_throughput did not finish after lock release")
                self.assertTrue(acquired.is_set())
        finally:
            if proc.poll() is None:
                proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            for stream in (proc.stdout, proc.stderr):
                if stream is not None and not stream.closed:
                    stream.close()
            if t is not None and t.is_alive():
                t.join(timeout=15)

        self.assertEqual(result.get("rate"), 1500.0)
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(saved["devices"]["CUDA|GPU A"]["bf16"]["tok_s"], 4000.0)
        self.assertEqual(saved["devices"]["CUDA|GPU B"]["fp32"]["tok_s"], 1500.0)


if __name__ == "__main__":
    unittest.main()
