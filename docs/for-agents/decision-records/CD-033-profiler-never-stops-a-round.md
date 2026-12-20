# CD-033: a profiler failure never stops a round

- **Status:** proposed
- **Grounding:** stated (commit messages `df4381d` and `a00c1f1`; decided in the review of #256)
- **Open question:** none

## Decision

`begin()` and `end()` catch every exception and only log a `[PROFILE]` line. `end()` never replaces the
round's own exception. Writing the file, reading memory and syncing the device queue each swallow their
errors; a log that cannot be written is named in the report. A round that timed any section gets a
report; only a round in which nothing was timed (no task) gets none.

## Why

- A diagnostic that raised on a bad log path or a device error could end a round that was training
  correctly (before `df4381d`, a path like `~nosuchuser/...` failed every round).
- Decided in the review of #256: the profiler must never stop a round.
- `a00c1f1` widened the report from "a round with a step" to "any timed section", because the first fix
  had also dropped the profile of an out-of-memory model build, of calibration and of every multi-GPU
  round.

Explained in: [docs/PROFILING-MEMORY-USAGE.md](../../PROFILING-MEMORY-USAGE.md), "Using it".

## Code

- [core/profiler.py:218-228](../../../crowdgpt/client/core/profiler.py#L218-L228) (`begin`).
- [core/profiler.py:231-252](../../../crowdgpt/client/core/profiler.py#L231-L252) (`end`).
