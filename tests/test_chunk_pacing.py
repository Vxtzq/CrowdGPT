"""Chunk pacing: how much of its slice a client reads before moving on.

The coordinator sizes `datasetConfig.subChunkSize` to the pool's own step budget, so the
client can no longer assume a fixed 10 MiB slice. A cohort must still never advance -- every
member has to read the identical bytes or the cross-check compares two different shards.

Run with -s: client.py rebinds stdout at import and closes the stream pytest captures.
    python -m pytest tests/test_chunk_pacing.py -q -s
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import client  # noqa: E402


def _ds(n, cohort):
    """A dataset object with only the fields needs_new_subchunk reads."""
    d = client.StreamingShardDataset.__new__(client.StreamingShardDataset)
    d.cohort_mode = cohort
    d.n = n              # windows of tokensPerSample in the loaded slice
    d.steps_used = 0
    return d


def test_a_cohort_never_advances():
    d = _ds(1279, cohort=True)
    d.steps_used = 10 ** 6
    assert d.needs_new_subchunk(2) is False


def test_an_empty_slice_always_needs_one():
    assert _ds(0, cohort=False).needs_new_subchunk(2) is True


def test_a_10mib_slice_is_covered_in_639_steps_at_bs2():
    # 10 MiB = 1 279 windows of 2049 tokens = 2 619 392 tokens; bs=2 -> 2 windows per step.
    d = _ds(1279, cohort=False)
    d.steps_used, d.STEPS_PER_SUBCHUNK = 638, 500
    assert d.needs_new_subchunk(2) is False
    d.steps_used = 639
    assert d.needs_new_subchunk(2) is True


def test_a_bigger_slice_is_not_cut_short_by_the_500_step_constant():
    # 18.2 MB, the budget of a 1110-step pool: the old constant would cut it at 500.
    d = _ds(2221, cohort=False)
    d.steps_used, d.STEPS_PER_SUBCHUNK = 900, 500
    assert d.needs_new_subchunk(2) is False
    d.steps_used = 1110
    assert d.needs_new_subchunk(2) is True


def test_the_500_step_floor_still_applies_to_a_tiny_slice():
    # A slice smaller than the floor must not make the client advance every few steps.
    d = _ds(50, cohort=False)
    d.steps_used, d.STEPS_PER_SUBCHUNK = 499, 500
    assert d.needs_new_subchunk(2) is False
    d.steps_used = 500
    assert d.needs_new_subchunk(2) is True
