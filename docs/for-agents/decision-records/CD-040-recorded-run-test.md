# CD-040: a recorded real task is replayed on a small seeded model

- **Status:** proposed
- **Grounding:** stated (commit message `3b1cf4c`; `docs/TUNING-MODEL-TRAINING.md`; the docstring of `tests/test_client/training/test_recorded_run.py`)
- **Open question:** none

## Decision

`scripts/capture_training_run.py` runs the real client for one task and records the task, every batch
and the losses, stopping before the upload. `make-fixture` cuts the recording down to a 14 KB fixture in
`tests/fixtures/recorded_run/`. The test replays the recorded batches on a small seeded CPU model
through the client's own training step, guard, warmup, optimizers and embedding projection, and compares
losses, parameter norms, update norms and batch order.

## Why

- The docstring of `tests/test_client/training/test_recorded_run.py` says: "The tests pin the chain
  that makes a pool's members train identically: the task's settings as the client reads them, the
  reading order the seed gives, and the numbers the client's own training code produces from those
  batches (on a small seeded model; the real one needs 2 GB of weights)."
- The replay runs the client's own training code, so a change to it that alters the numbers fails the
  test.

Explained in: [docs/TUNING-MODEL-TRAINING.md](../../TUNING-MODEL-TRAINING.md), "The recorded run".

## Code

- [scripts/capture_training_run.py:45-137](../../../scripts/capture_training_run.py#L45-L137) (`capture`).
- [scripts/capture_training_run.py:165-190](../../../scripts/capture_training_run.py#L165-L190) (`make_fixture`).
- [tests/support/training_replay.py:74-103](../../../tests/support/training_replay.py#L74-L103) (`replay`).
- [tests/test_client/training/test_recorded_run.py:53-175](../../../tests/test_client/training/test_recorded_run.py#L53-L175) (settings, window order and replay tests).
