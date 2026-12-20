# CD-029: the paradigm tests share one fake trunk from `tests/support/fake_models.py`

- **Status:** proposed
- **Grounding:** stated (commit message `439b733`; docstrings of `fake_models.py` and `test_solo.py`)
- **Open question:** Q042

## Decision

`_FakeModel` and `_batch`, a small trunk with the attributes the paradigm code reads from `SotaGPT`,
are in `tests/support/fake_models.py`. The solo, mosaic and registry tests import them from there.
`delta_models.py` holds, for the delta tests, a small model in the server's flat-vector layout and
helpers to read a delta back.

## Why

- `test_crowd_mosaic.py` and `test_crowd_paradigm.py` imported `_FakeModel` and `_batch` from
  `test_crowd_solo.py` (see [CD-026](CD-026-tests-never-import-tests.md)).
- The tests run against a tiny fake model rather than `SotaGPT` "so they stay fast and do not need the
  564 M-parameter config or a GPU" (docstring of `test_solo.py`).

## Alternatives considered

Using a small real `SotaGPT`: not written about; the docstring gives the size as the reason against it.

## Consequences

- Not established: which `SotaGPT` attributes are in the contract, and what keeps the fake from drifting
  when `SotaGPT` or a paradigm changes. The class docstring says "the slice of `SotaGPT` that
  `solo_step` touches" and one method says it mirrors `SotaGPT.embed`; no test compares the two. To find
  out: whether such a test is wanted, for example one that builds a small `SotaGPT` and checks the fake's
  methods against it.

## Code

- [tests/support/fake_models.py:21-53](../../../tests/support/fake_models.py#L21-L53) (`_FakeModel`).
- [tests/support/fake_models.py:56-60](../../../tests/support/fake_models.py#L56-L60) (`_batch`).
- [tests/support/delta_models.py](../../../tests/support/delta_models.py).
