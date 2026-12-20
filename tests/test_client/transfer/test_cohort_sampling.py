"""Cohort sampling: which windows of its slice a pool member trains on, and in what order.

A cohort reads one slice of its chunk for the whole task, and every member must read identical
batches (the cross-check compares their deltas). Drawing windows with replacement from a fixed
10 MiB slice repeated ~34% of a 566-step bs-2 task's windows and left ~41% of the slice unread;
the slice is now sized to the task and read as a seeded permutation, one pass at a time.

Run:  PYTHONPATH=tests python -m unittest test_cohort_sampling -v
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import numpy as np
    import torch  # noqa: F401  (client imports it)
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs numpy and torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402

MIB = 1024 * 1024
TPS = 2049  # tokensPerSample: 2048 + 1 target, uint32 each
SS = 10 * MIB  # the coordinator's subChunkSize
CHUNK = 353_000_000  # ~ one chunk of the 500B-token corpus (5 659 chunks, 4 bytes a token)
SEED = 1_234_567_891  # a cohort seed (the server's are < 2**31)


class _Stubbed:
    """Patch the dataset's I/O: a chunk whose token at byte offset b holds b // 4."""

    def __init__(self, chunk=CHUNK):
        self.chunk = chunk
        self.reads = []

    def __enter__(self):
        reads, chunk = self.reads, self.chunk

        def fake_slice(ds, off):
            end = min(off + ds.sub_size, chunk)
            reads.append((off, end))
            return np.arange(off // 4, end // 4, dtype=np.uint32).tobytes()

        self._p = [
            mock.patch.object(client.dataset.StreamingShardDataset, "_discover", lambda ds, idx: chunk),
            mock.patch.object(client.dataset.StreamingShardDataset, "_slice", fake_slice),
            mock.patch.object(client.transport, "_fetch_with_retry", side_effect=AssertionError("network")),
        ]
        for p in self._p:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self._p:
            p.stop()


def _windows(ds, x):
    """Window indices (within the slice) of a batch's input rows."""
    return [(int(t) - ds.off // 4) // ds.tps for t in x[:, 0]]


def _cohort(seed=SEED, steps=566, bs=2, chunk=CHUNK):
    with _Stubbed(chunk) as io:
        ds = client.dataset.StreamingShardDataset(
            "org/data", 7, SS, TPS, seed, None, cohort_mode=True, steps=steps, bs=bs
        )
        if ds._pft:
            ds._pft.join(5)
    return ds, io


def _run(ds, steps, bs, start=0):
    """The training loop's calls: one get_batch per micro-step, at the cohort's own step."""
    return [_windows(ds, ds.get_batch(bs, seed=None, step=k)[0]) for k in range(start, steps)]


class CohortSamplingTest(unittest.TestCase):
    def test_a_566_step_bs2_task_reads_no_window_twice(self):
        # Called as the training loop on main did (no task sizing, a per-step seed), so the
        # same test shows main's number. 566 x 2 = 1 132 draws from the slice's 1 279 windows.
        with _Stubbed():
            ds = client.dataset.StreamingShardDataset("org/data", 7, SS, TPS, SEED, None, cohort_mode=True)
            seen = []
            for k in range(566):
                sd = (SEED * 100_003 + k * 1009) & 0xFFFFFFFF
                seen += _windows(ds, ds.get_batch(2, seed=sd)[0])
        self.assertEqual(ds.n, 1279)
        self.assertEqual(len(seen), 1132)
        self.assertEqual(round(len(set(seen)) / len(seen), 3), 1.0)

    def test_same_seed_same_batches_and_another_seed_differs(self):
        a, _ = _cohort(SEED)
        b, _ = _cohort(SEED)
        c, _ = _cohort(SEED + 1)
        ra, rb, rc = _run(a, 566, 2), _run(b, 566, 2), _run(c, 566, 2)
        self.assertEqual((a.off, a.n), (b.off, b.n))
        self.assertEqual(ra, rb)
        self.assertNotEqual(ra, rc)

    def test_a_member_resumed_mid_task_reads_what_it_would_have(self):
        # UnitCheckpoint resumes at micro_step k; the order is a function of the step, not of call count.
        a, _ = _cohort()
        b, _ = _cohort()
        self.assertEqual(_run(a, 1406, 2)[700:], _run(b, 1406, 2, start=700))

    def test_the_slice_covers_the_task_and_stays_inside_the_chunk(self):
        for steps, bs in ((100, 2), (500, 2), (566, 2), (1406, 2), (2500, 2), (2500, 1)):
            for seed in (0, 1, 7, SEED, 2**31 - 1):
                ds, io = _cohort(seed, steps, bs)
                with self.subTest(steps=steps, bs=bs, seed=seed):
                    self.assertGreaterEqual(ds.n, steps * bs)
                    self.assertGreaterEqual(ds.sub_size, SS)
                    self.assertEqual(ds.sub_size % MIB, 0)
                    self.assertEqual(ds.off % ds.sub_size, 0)
                    self.assertLessEqual(ds.off + ds.sub_size, CHUNK)
                    self.assertEqual(io.reads, [(ds.off, ds.off + ds.sub_size)])  # one slice, no prefetch
        self.assertEqual(_cohort(steps=1406)[0].sub_size, 22 * MIB)  # 1406 x 2 x 2049 x 4 B = 21.98 MiB
        self.assertEqual(_cohort(steps=2500)[0].sub_size, 40 * MIB)
        self.assertEqual(_cohort(steps=566)[0].sub_size, SS)  # under the server's slice: unchanged
        self.assertEqual(_cohort(steps=10**6)[0].sub_size, client.dataset.StreamingShardDataset.COHORT_MAX_SLICE)
        small, io = _cohort(steps=1406, chunk=15 * MIB + 123)  # task wants more than the chunk has
        self.assertEqual((small.off, small.sub_size), (0, 15 * MIB + 123))
        self.assertEqual(io.reads, [(0, 15 * MIB + 123)])

    def test_a_task_longer_than_its_slice_reshuffles_each_pass(self):
        # A 1 MiB chunk holds 127 windows; 200 steps x bs 2 = 400 draws = 3 passes and a bit.
        ds, _ = _cohort(steps=200, chunk=MIB)
        self.assertEqual(ds.n, 127)
        flat = [w for b in _run(ds, 200, 2) for w in b]
        passes = [flat[i : i + ds.n] for i in range(0, len(flat), ds.n)]
        for p in passes[:3]:
            self.assertEqual(sorted(p), list(range(ds.n)))  # each full pass reads every window once
        self.assertEqual(len(set(passes[3])), len(passes[3]))
        self.assertNotEqual(passes[0], passes[1])
        self.assertNotEqual(passes[1], passes[2])
        again, _ = _cohort(steps=200, chunk=MIB)
        self.assertEqual(flat, [w for b in _run(again, 200, 2) for w in b])

    def test_outside_a_cohort_the_next_slice_is_still_prefetched(self):
        with _Stubbed() as io:
            ds = client.dataset.StreamingShardDataset(
                "org/data", 7, SS, TPS, 3, None, cohort_mode=False, steps=2500, bs=2
            )
            ds._pft.join(5)
        self.assertEqual(ds.sub_size, SS)  # task sizing is a cohort-only change
        self.assertEqual(io.reads, [(3 * SS, 4 * SS), (4 * SS, 5 * SS)])


if __name__ == "__main__":
    unittest.main()
