"""X-Client-Tokens-Per-Sec: the training throughput this device measured on its own tasks.

The coordinator sizes a pool's micro-steps from X-Client-Vram-Gb, which on an iGPU/APU,
a Mac or a CPU is most of system RAM, so those machines got tasks they could not finish
before the pool deadline. With a measured tokens/s the coordinator can lower the count.

    PYTHONPATH=tests python -m unittest test_throughput_header
"""
import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import torch  # noqa: F401  (client imports it)
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import client  # noqa: E402

HEADER = "X-Client-Tokens-Per-Sec"
HEADER_BF16 = "X-Client-Tokens-Per-Sec-Bf16"
HEADER_FP32 = "X-Client-Tokens-Per-Sec-Fp32"


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "throughput.json"
        self.real_path = getattr(client.throughput, "THROUGHPUT_FILE", None)
        # create=True: on a client without the feature the attribute does not exist.
        patcher = mock.patch.object(client.throughput, "THROUGHPUT_FILE", self.path, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def fn(self, name):
        f = getattr(client.throughput, name, None)
        if f is None:
            self.fail(f"client.{name} not found")
        return f

    def record(self, mode, tok_s, seconds=600.0, key=None):
        key = key or self.fn("_throughput_key")()
        return self.fn("_record_throughput")(key, mode, int(tok_s * seconds), seconds)


class HeaderTest(_Base):
    def test_bf16_kernel_rates_do_not_pollute_each_other(self):
        key = client.throughput._throughput_key()
        def measure(kernel, rate):
            client.throughput._record_throughput(key, "bf16", rate * 600, 600, kernel=kernel)
        measure("fla", 8000)
        with mock.patch.object(client.accel, "_pick_autocast", return_value=(True, None)), \
                mock.patch.object(client.client_headers.crowd_v17, "_detect_deltanet_kernel",
                                  return_value="torch") as kernel:
            self.assertNotIn(HEADER_BF16, client.client_headers._hardware_headers())
            measure("torch", 3000)
            measure("fla", 9000)
            self.assertEqual(client.client_headers._hardware_headers()[HEADER_BF16], "3000")
            kernel.return_value = "fla"
            self.assertEqual(client.client_headers._hardware_headers()[HEADER_BF16], "8500")
            with mock.patch.object(client.client_headers.gpu_pin, "_multi_gpu_heterogeneous", return_value=True):
                self.assertEqual(client.client_headers._hardware_headers()["X-Client-DeltaNet-Kernel"], "torch")

    def test_absent_before_any_measured_task(self):
        self.assertFalse(self.path.exists())
        h = client.client_headers._hardware_headers()
        self.assertNotIn(HEADER, h)
        self.assertNotIn(HEADER_BF16, h)
        self.assertNotIn(HEADER_FP32, h)

    def test_present_after_one_task(self):
        self.record("fp32", 450.0)
        h = client.client_headers._hardware_headers()
        self.assertEqual(h.get(HEADER), "450")
        self.assertEqual(h.get(HEADER_FP32), "450")
        self.assertNotIn(HEADER_BF16, h)

    def test_bf16_device_still_reports_the_slower_estimate(self):
        # A device training in bf16 keeps the old min() cap on the legacy header while
        # advertising each precision independently on the per-precision headers.
        with mock.patch.object(client.accel, "_pick_autocast", return_value=(True, None)):
            self.record("bf16", 4267.0)
            h = client.client_headers._hardware_headers()
            self.assertEqual(h.get(HEADER), "4267")
            self.assertEqual(h.get(HEADER_BF16), "4267")
            self.assertNotIn(HEADER_FP32, h)
            self.record("fp32", 2001.0)
            h = client.client_headers._hardware_headers()
            self.assertEqual(h.get(HEADER), "2001")
            self.assertEqual(h.get(HEADER_BF16), "4267")
            self.assertEqual(h.get(HEADER_FP32), "2001")

    def test_fp32_device_ignores_a_stale_bf16_estimate(self):
        # #338: a gfx10xx card trains in fp32 (bf16 there is emulated and ~5x slower). The bf16
        # rate measured before the switch must not pin the legacy report at the slow value forever --
        # the coordinator kept its pools at 208 steps because of it.
        with mock.patch.object(client.accel, "_pick_autocast", return_value=(False, None)):
            self.record("bf16", 325.0)
            h = client.client_headers._hardware_headers()
            self.assertNotIn(HEADER, h)  # nothing measured in fp32 yet
            self.assertEqual(h.get(HEADER_BF16), "325")
            self.assertNotIn(HEADER_FP32, h)
            self.record("fp32", 1685.0)
            h = client.client_headers._hardware_headers()
            self.assertEqual(h.get(HEADER), "1685")
            self.assertEqual(h.get(HEADER_BF16), "325")
            self.assertEqual(h.get(HEADER_FP32), "1685")

    def test_estimate_follows_recent_tasks(self):
        self.record("fp32", 400.0)
        self.record("fp32", 500.0)
        h = client.client_headers._hardware_headers()
        self.assertEqual(h.get(HEADER), "450")
        self.assertEqual(h.get(HEADER_FP32), "450")
        self.assertNotIn(HEADER_BF16, h)

    def test_another_device_does_not_leak_in(self):
        self.record("fp32", 150.0, key="CPU|CPU")
        h = client.client_headers._hardware_headers()
        self.assertNotIn(HEADER, h)
        self.assertNotIn(HEADER_BF16, h)
        self.assertNotIn(HEADER_FP32, h)

    def test_malformed_precision_entries_are_ignored_and_read_once(self):
        key = self.fn("_throughput_key")()
        payload = {
            "devices": {
                key: {
                    "bf16": {"tok_s": 1200.0, "at": 1},
                    "fp32": {"tok_s": True, "at": 1},
                    "bad_zero": {"tok_s": 0.0},
                    "bad_neg": {"tok_s": -10.0},
                    "bad_str": {"tok_s": "999"},
                    "bad_shape": "not-a-dict",
                    "fp16": {"tok_s": 500.0},
                }
            }
        }
        self.path.write_text(json.dumps(payload), encoding="utf-8")
        with mock.patch.object(client.accel, "_pick_autocast", return_value=(True, None)), \
                mock.patch.object(client.throughput, "_load_throughput", wraps=client.throughput._load_throughput) as spy:
            h = client.client_headers._hardware_headers()
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(h.get(HEADER), "500")
        self.assertEqual(h.get(HEADER_BF16), "1200")
        self.assertNotIn(HEADER_FP32, h)
        self.assertNotIn("X-Client-Tokens-Per-Sec-Fp16", h)


class ShortRunTest(_Base):
    def test_short_or_empty_runs_are_not_recorded(self):
        record = self.fn("_record_throughput")
        key = self.fn("_throughput_key")()
        for tokens, seconds in ((4096 * 50, 5.0), (4096 * 500, 119.0), (0, 600.0), (-1, 600.0),
                                (4096, float("nan")), (4096, float("inf")), (None, 600.0)):
            self.assertIsNone(record(key, "bf16", tokens, seconds), (tokens, seconds))
        self.assertFalse(self.path.exists())
        self.assertNotIn(HEADER, client.client_headers._hardware_headers())

    def test_a_short_run_does_not_move_an_existing_estimate(self):
        self.record("fp32", 450.0)
        self.fn("_record_throughput")(self.fn("_throughput_key")(), "fp32", 4096 * 2, 3.0)
        self.assertEqual(client.client_headers._hardware_headers().get(HEADER), "450")


class PersistenceTest(_Base):
    def test_value_is_saved_next_to_the_other_state_files(self):
        # CHECKPOINT_DIR, beside device_id.json and auth_token.json (a volume in Docker).
        self.assertEqual(self.real_path, client.storage.CHECKPOINT_DIR / "throughput.json")
        self.record("fp32", 450.0)
        self.assertTrue(self.path.exists())
        self.assertEqual(sorted(p.name for p in Path(self.tmp.name).iterdir()),
                         ["throughput.json", "throughput.json.lock"])

    def test_value_survives_a_restart(self):
        self.record("fp32", 450.0)
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(list(saved["devices"].values())[0]["fp32"]["tok_s"], 450.0)
        # A fresh interpreter, i.e. a restarted client, reading the same file.
        out = Path(self.tmp.name) / "headers.json"
        code = ("import json, sys; from pathlib import Path; import client; "
                "client.throughput.THROUGHPUT_FILE = Path(sys.argv[1]); "
                "Path(sys.argv[2]).write_text(json.dumps(client.client_headers._hardware_headers()))")
        env = dict(os.environ, PYTHONPATH=str(REPO))
        subprocess.run([sys.executable, "-c", code, str(self.path), str(out)], cwd=self.tmp.name,
                       env=env, check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        hdrs = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(hdrs.get(HEADER), "450")
        self.assertEqual(hdrs.get(HEADER_FP32), "450")
        self.assertNotIn(HEADER_BF16, hdrs)

    def test_corrupt_file_is_ignored_and_replaced(self):
        self.path.write_text("{not json", encoding="utf-8")
        self.assertNotIn(HEADER, client.client_headers._hardware_headers())
        self.record("fp32", 300.0)
        self.assertEqual(client.client_headers._hardware_headers().get(HEADER), "300")


class DirectMLKeyTest(_Base):
    def test_directml_key_is_backend_only_and_adopts_legacy_entry(self):
        with mock.patch.object(client.device_state, "train_backend", "DIRECTML"):
            self.assertEqual(client.throughput._throughput_key(), "DIRECTML")
            self.record("fp32", 450.0, key="DIRECTML|DIRECTML")
            self.assertEqual(client.throughput._reported_tokens_per_sec(), 450.0)
            self.assertEqual(client.throughput._reported_tokens_per_sec_by_precision(), {"fp32": 450.0})
            self.record("fp32", 300.0)
            devices = json.loads(self.path.read_text())["devices"]
            self.assertIn("DIRECTML", devices)


class TrainingLoopTest(unittest.TestCase):
    def test_training_loop_records_tokens_over_training_time(self):
        src = inspect.getsource(client.rounds.run_single_round_wrapper)
        for needle in ("_train_tt0 = tt",
                       "_train_s = time.monotonic() - _train_t0",
                       'throughput._record_throughput(\n            throughput._throughput_key(), "bf16" if ua else "fp32", tt - _train_tt0, _train_s,',
                       'kernel=getattr(model, "deltanet_kernel", None) if is_v17 else None',
                       # skipped after a Stop/activity pause
                       "_tps = None if se.is_set() else throughput._record_throughput("):
            self.assertTrue(needle in src, f"run_single_round_wrapper lacks {needle!r}")
        # Recorded before the stop/round-ended exits, so a slow device cut off at the deadline counts.
        # (#198 reworded both exits' log lines.)
        for exit_log in ('"Training interrupted. Partial progress was not submitted."',
                         'ended before local training finished. Partial progress was not submitted."'):
            self.assertLess(src.index("_record_throughput("), src.index(exit_log))

if __name__ == "__main__":
    unittest.main()
