# CD-032: profiler sections wrap the existing calls of the training step

- **Status:** proposed
- **Grounding:** stated (the PR description, "Other behaviour changes"; `docs/PROFILING-MEMORY-USAGE.md`)
- **Open question:** none

## Decision

Existing calls are wrapped in `with profiler.section("name"):` in five files: `training/rounds.py`
(`build`, `data`, `step`, `optimizer`, `checkpoint`, `encode`), `training/trainstep.py`
(`step.forward`, `step.backward`), `model/transformer.py` (`forward.embed`), `model/block_runner.py`
(`forward.block.device` / `forward.block.ram`) and `training/cross_entropy.py` (`forward.loss`).
Names nest (`step.forward` inside `step`), and the report sums them. The calls inside are the ones
that ran before.

## Why

- The step and the round loop had no timing points, so the profiler had nothing to split a step into.
- Without `--profile-log` a wrapper costs one lookup and does nothing. The delta payload of a seeded
  offline round was byte-identical before and after the hooks were added (PR description).

Explained in: [docs/PROFILING-MEMORY-USAGE.md](../../PROFILING-MEMORY-USAGE.md) and
[docs/TUNING-MODEL-TRAINING.md](../../TUNING-MODEL-TRAINING.md), "Profiling a round" (the "Time per
section" item).

## Code

- [training/rounds.py:305-313](../../../crowdgpt/client/training/rounds.py#L305-L313) (`data`, `step`, `optimizer`).
- [training/trainstep.py:14-17](../../../crowdgpt/client/training/trainstep.py#L14-L17) (`step.forward`, `step.backward`).
- [model/block_runner.py:17](../../../crowdgpt/client/model/block_runner.py#L17) (`forward.block.*`).
- [model/transformer.py:94](../../../crowdgpt/client/model/transformer.py#L94) (`forward.embed`).
- [training/cross_entropy.py:123-125](../../../crowdgpt/client/training/cross_entropy.py#L123-L125) (`forward.loss`).
- [training/rounds.py:128](../../../crowdgpt/client/training/rounds.py#L128) (`build`).
- [training/rounds.py:316](../../../crowdgpt/client/training/rounds.py#L316) (`checkpoint`).
- [training/rounds.py:378](../../../crowdgpt/client/training/rounds.py#L378) (`encode`).
