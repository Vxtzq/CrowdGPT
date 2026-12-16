# CD-011: five self-contained steps leave the round function; the calibration and accumulation loops stay

- **Status:** proposed
- **Grounding:** stated (commit message `5d9a4b0`; `docs/repo-architecture.md`)
- **Open question:** none

## Decision

`run_single_round_wrapper` in `training/rounds.py` keeps the sequence of a round. Five steps with clear
inputs and outputs have their own modules: `round_autocast`, `offload_plan` (in `device/`), `model_build`,
`loss_summary` and `delta_encode` (in `transfer/`). The calibration and accumulation loops stay in
`rounds.py`. Optimizers, the non-finite guard, gradients and warmup are modules of their own.

## Why

- The round function did everything a round needs in one body, about 460 lines (commit `5d9a4b0`).
- The loops share the round's counters and stop conditions, so cutting them out would mean rewriting
  code, not moving it.
- The extracted code was moved as it was: the header fields keep their order, so the encoded header is
  byte-identical (commit message).

Explained in: [docs/repo-architecture.md](../../repo-architecture.md), "Two things are deliberately not
cut further".

## Code

- [training/rounds.py:19-421](../../../crowdgpt/client/training/rounds.py#L19-L421) (`run_single_round_wrapper`).
- [training/trainstep.py:11-44](../../../crowdgpt/client/training/trainstep.py#L11-L44) (`_train_step_safe`).
- [training/guard.py:13-80](../../../crowdgpt/client/training/guard.py#L13-L80) (`_NonFiniteGuard`).
