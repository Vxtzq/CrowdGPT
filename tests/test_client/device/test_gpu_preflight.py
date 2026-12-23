"""The GPU preflight waits until a round's smallest footprint is free, not just 1 GB.

With 1 GB as the floor, a GPU shared with another program (2.7 GB free on an 11 GB card) took a
task, joined a pool, downloaded the weights and hit OOM at its first step with every block already
streamed: "GPU memory exhausted. This cohort cannot switch to CPU during a round." The pool's other
member then lost its round as well, since a single delta is never merged.

    python -m unittest discover -s tests -p test_gpu_preflight.py -v
"""

import os
import threading
import types
import unittest
from unittest import mock

from support.stub_client import client

GB = 1024**3


class GpuPreflight(unittest.TestCase):
    def setUp(self):
        self.logs = []
        self.stop = threading.Event()
        env = {k: v for k, v in os.environ.items() if k != "CROWDGPT_MIN_FREE_VRAM_GB"}
        for p in (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(client.device_state, "train_backend", "CUDA"),
            mock.patch.object(client.device_state, "train_device", None),
            mock.patch.object(client.kernels, "_MX250_ATTN_DEVICE", None),
            mock.patch.object(client.device_state, "memory_config", {}),
            mock.patch.object(client.accel, "_clear_accel_cache", lambda *a: None),
            mock.patch.object(client.time, "sleep", lambda s: None),
            # create=True: client.torch is a shared stub (test_coordinator_rejected); an earlier
            # file in this worker may have patched-and-deleted cuda.is_available off it (#295).
            mock.patch.object(client.torch.cuda, "is_available", return_value=True, create=True),
        ):
            p.start()
            self.addCleanup(p.stop)

    def emit(self, kind, msg):
        self.logs.append((kind, msg))

    def run_preflight(self, readings, total_gb=10.9):
        """readings: free GB per mem_get_info call. Returns (result, calls made)."""
        frees = iter(readings)

        def mem_get_info(_idx):
            try:
                return int(next(frees) * GB), int(total_gb * GB)
            except StopIteration:
                self.stop.set()
                return 0, int(total_gb * GB)

        with mock.patch.object(client.torch.cuda, "mem_get_info", side_effect=mem_get_info, create=True) as m:
            return client.backend_setup._gpu_preflight(0.0, self.stop, self.emit), m.call_count

    def floor(self):
        return client.placement._min_round_vram_gb() + client.config.SAFETY_MARGIN_GB

    def test_waits_when_free_memory_is_below_a_rounds_footprint(self):
        floor = self.floor()
        self.assertGreater(floor, 2.7)
        ok, calls = self.run_preflight([2.7, 9.0])
        self.assertTrue(ok)
        self.assertEqual(calls, 2)
        waiting = [m for k, m in self.logs if k == "log" and m.startswith("⏸️")]
        self.assertEqual(len(waiting), 1)
        self.assertIn(f"a round needs {floor:.1f} GB", waiting[0])

    def test_enough_free_memory_passes_at_once(self):
        ok, calls = self.run_preflight([self.floor() + 0.1])
        self.assertTrue(ok)
        self.assertEqual(calls, 1)

    def test_the_safety_margin_is_part_of_the_floor(self):
        # The smallest placement alone fits, but the auto budget keeps SAFETY_MARGIN_GB below free memory.
        ok, calls = self.run_preflight([client.placement._min_round_vram_gb() + 0.1, 9.0])
        self.assertTrue(ok)
        self.assertEqual(calls, 2)

    def test_a_card_that_cannot_hold_the_floor_keeps_1gb(self):
        # Waiting would never end on a 4 GB card: keep the old floor and let the OOM ladder decide.
        ok, calls = self.run_preflight([2.5], total_gb=3.9)
        self.assertTrue(ok)
        self.assertEqual(calls, 1)

    def test_the_environment_variable_still_sets_the_floor(self):
        os.environ["CROWDGPT_MIN_FREE_VRAM_GB"] = "2"
        ok, calls = self.run_preflight([2.7])
        self.assertTrue(ok)
        self.assertEqual(calls, 1)

    def test_zero_still_disables_it(self):
        os.environ["CROWDGPT_MIN_FREE_VRAM_GB"] = "0"
        ok, calls = self.run_preflight([0.1])
        self.assertTrue(ok)
        self.assertEqual(calls, 0)

    def test_the_mx250_path_keeps_1gb(self):
        with mock.patch.object(client.kernels, "_MX250_ATTN_DEVICE", object()):
            ok, calls = self.run_preflight([1.5], total_gb=2.0)
        self.assertTrue(ok)
        self.assertEqual(calls, 1)


class MinRoundFootprint(unittest.TestCase):
    cuda = types.SimpleNamespace(type="cuda")

    def test_is_the_planners_fully_streamed_placement(self):
        # Just above the floor the planner can only stream everything; well below it, it can't do better.
        for act in (2, 4):
            floor = client.placement._min_round_vram_gb(bs=2, act_bytes=act)
            for budget in (floor + 0.01, floor - 1.0):
                head_gpu, n, lc = client.placement._plan_placement(self.cuda, "CUDA", budget, bs=2, act_bytes=act)
                self.assertEqual((head_gpu, n, lc), (False, 0, 32))

    def test_matches_the_fixed_cost_plus_head_streaming(self):
        D, V, L, M = client.config.DIM, client.config.VOCAB_SIZE, client.config.N_LAYERS, client.config.MLP_HIDDEN
        bs, sl, act = 2, client.config.MAX_SEQ_LEN, 4
        want = (
            L * bs * sl * D * 4
            + bs * sl * (D * 12 + M * 3) * 4
            + client.memory_estimate._bytes_per_block_params() * act * 2
            + bs * 32 * V * 4 * 3
            + int(client.config.ALLOCATOR_RESERVE_GB * GB)
            + V * D * act * 2
        ) / GB
        self.assertAlmostEqual(client.placement._min_round_vram_gb(), want, places=9)


if __name__ == "__main__":
    unittest.main()
