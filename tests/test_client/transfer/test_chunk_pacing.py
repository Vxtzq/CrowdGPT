"""Chunk pacing: how much of its slice a client reads before moving on.

The coordinator sizes `datasetConfig.subChunkSize` to the pool's own step budget, so the
client can no longer assume a fixed 10 MiB slice. A cohort must still never advance -- every
member has to read the identical bytes or the cross-check compares two different shards.

Reuses the stubbed client import from test_coordinator_rejected: no torch, no numpy, no network.

    python -m unittest discover -s tests -v
"""
import unittest

from support.stub_client import client


def _ds(n, cohort):
    """A dataset object with only the fields needs_new_subchunk reads."""
    d = client.dataset.StreamingShardDataset.__new__(client.dataset.StreamingShardDataset)
    d.cohort_mode = cohort
    d.n = n              # windows of tokensPerSample in the loaded slice
    d.steps_used = 0
    return d


class ChunkPacing(unittest.TestCase):
    def test_a_cohort_never_advances(self):
        d = _ds(1279, cohort=True)
        d.steps_used = 10 ** 6
        self.assertIs(d.needs_new_subchunk(2), False)

    def test_an_empty_slice_always_needs_one(self):
        self.assertIs(_ds(0, cohort=False).needs_new_subchunk(2), True)

    def test_a_10mib_slice_is_covered_in_639_steps_at_bs2(self):
        # 10 MiB = 1 279 windows of 2049 tokens = 2 619 392 tokens; bs=2 -> 2 windows per step.
        d = _ds(1279, cohort=False)
        d.steps_used, d.STEPS_PER_SUBCHUNK = 638, 500
        self.assertIs(d.needs_new_subchunk(2), False)
        d.steps_used = 639
        self.assertIs(d.needs_new_subchunk(2), True)

    def test_a_bigger_slice_is_not_cut_short_by_the_500_step_constant(self):
        # 18.2 MB, the budget of a 1110-step pool: the old constant would cut it at 500.
        d = _ds(2221, cohort=False)
        d.steps_used, d.STEPS_PER_SUBCHUNK = 900, 500
        self.assertIs(d.needs_new_subchunk(2), False)
        d.steps_used = 1110
        self.assertIs(d.needs_new_subchunk(2), True)

    def test_a_tiny_slice_is_read_once_then_the_client_advances(self):
        # Since 4.16 there is no 500-step floor: re-reading a small slice overfit it (#222).
        # 50 windows at bs=2 are covered in 25 steps.
        d = _ds(50, cohort=False)
        d.steps_used, d.STEPS_PER_SUBCHUNK = 24, 500
        self.assertIs(d.needs_new_subchunk(2), False)
        d.steps_used = 25
        self.assertIs(d.needs_new_subchunk(2), True)


if __name__ == "__main__":
    unittest.main()
