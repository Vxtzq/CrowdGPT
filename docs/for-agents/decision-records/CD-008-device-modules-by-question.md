# CD-008: hardware code is split by the question each module answers

- **Status:** proposed
- **Grounding:** stated (commit message `085fcb0`; `docs/repo-architecture.md`)
- **Open question:** Q009

## Decision

Backend choice, GPU pinning, the memory budget and block placement are fifteen modules in
`crowdgpt/client/device/`, each taking one question; for example, which device (`hardware`,
`hwprobe`, `gpu_pin`), how much memory (`vram_budget`, `memory_estimate`, `low_vram`), and what fits
where (`placement`, `offload_plan`, `batch_sizing`). Function bodies were moved unchanged.

## Context

These functions lived in the same file as the model and the UI, with nothing to mark which of them
formed the hardware layer. The first split (`0819910`) made `hardware` and `placement`; `085fcb0`
then cut `hardware` into `hardware`, `device_state`, `hwprobe`, `gpu_pin`, `accel`, and `placement`
into `placement`, `vram_budget`, `optim_capability`, `memory_estimate`, `batch_sizing`,
`offload_plan`.

## Why

- The commit message gives the rule: modules that still mixed concerns are split, with a one-line
  responsibility taken from each module's first line into the architecture guide.
- Moving whole definitions, not rewriting them, kept the behaviour of the memory code as it was. The
  weight hash of a seeded four-step run was identical before and after (PR description, "Verification").

## Alternatives considered

None written for this area.

## Consequences

- The thresholds in `low_vram.py` (`LOW_VRAM_GB = 2.0`, `LOW_VRAM_AUTO_MAX_GB = 4.5`,
  `LOW_VRAM_RESERVE_GB = 0.75`) and `_placement_budget_gb` (RAM budget minus `PLACEMENT_SAFETY_GB`) come from `main` unchanged. Comments say
  what each does (the stock reserve leaves too little on a 2 GiB card; on MPS the memory fraction is set
  to 1.0 so an oversized batch raises an OOM instead of swapping), not why those numbers.
- Not documented anywhere: the order in which the budget, the low-VRAM switch, placement and the
  degrade ladder are decided. To find out: ask the author of those modules, or trace
  `training/model_build.py` and `training/degrade_ladder.py`.

## Code

- [device/hardware.py:32](../../../crowdgpt/client/device/hardware.py#L32) (`_pick_cuda_device`).
- [device/vram_budget.py:12-35](../../../crowdgpt/client/device/vram_budget.py#L12-L35) (`install_hard_vram_cap`).
- [device/low_vram.py:11-13](../../../crowdgpt/client/device/low_vram.py#L11-L13) (the thresholds).
- [device/placement.py:8-9](../../../crowdgpt/client/device/placement.py#L8-L9) (`_placement_budget_gb`).
- Guide: [docs/repo-architecture.md](../../repo-architecture.md), `device/`.
