# CD-031: a round profiler, started with `--profile-log`, off by default

- **Status:** proposed
- **Grounding:** stated (commit message `aa17737`; the PR description; decided in the review of #256)
- **Open question:** none

## Decision

`--profile-log PATH` (or `CROWDGPT_PROFILE_LOG`) starts a profiler for each round. It writes JSON lines
for timed sections, one memory sample per second and a summary with the hotspots it found. Without the
option, `section()` returns a shared no-op object.

## Why

- Inferred: a round could be timed per phase (`core/phase_timing.py`) but not inside the training
  step, and nothing recorded memory over time, so a slow or out-of-memory round had to be guessed
  at.
- It was added to check that the refactor did not slow training down. A benchmark of the training step
  puts the old and new client within about 1% in bf16.
- Decided in the review of #256: the profiler stays in this pull request, because it is how the
  restructure was checked to change nothing.

Explained in: [docs/PROFILING-MEMORY-USAGE.md](../../PROFILING-MEMORY-USAGE.md) and
[docs/TUNING-MODEL-TRAINING.md](../../TUNING-MODEL-TRAINING.md), "Profiling a round".

## Code

- [core/profiler.py:34-37](../../../crowdgpt/client/core/profiler.py#L34-L37) (`section`).
- [core/profiler.py:218-228](../../../crowdgpt/client/core/profiler.py#L218-L228) (`begin`).
- [app/arguments.py:41-42](../../../crowdgpt/client/app/arguments.py#L41-L42) (`--profile-log`).
- [app/cli.py:25](../../../crowdgpt/client/app/cli.py#L25) (hands the path to the profiler).
