# CD-024: client tests sit in folders that mirror `crowdgpt/client/`

- **Status:** proposed
- **Grounding:** stated (commit message `439b733`; `docs/repo-architecture.md`)
- **Open question:** none

## Decision

Tests for the client are in `tests/test_client/<area>/` (`core`, `device`, `model`, `transfer`,
`training`, `training/paradigms`, `app`), mirroring the package. Each test file is named after the module
it tests.

## Why

- `tests/` was one flat folder of test files named after modules that no longer exist, or after features
  (`test_ng_timing.py` tests the client's timing code). A test could not be found from the code it covers.
- Test bodies were left unchanged apart from path depth and imports (commit message).

Explained in: [docs/repo-architecture.md](../../repo-architecture.md), "Tests sit in folders that mirror
what they test".

## Code

- [tests/test_client/core/test_throughput.py](../../../tests/test_client/core/test_throughput.py), [tests/test_client/app/test_stop_after_current.py](../../../tests/test_client/app/test_stop_after_current.py) (examples of renamed files).
