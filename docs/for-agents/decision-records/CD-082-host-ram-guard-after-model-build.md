# CD-082: the host-RAM guard is checked after the model build, and a cohort aborts on a refusal

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; commit `8bee9fc`; the comment in `rounds.py`; issue #280, fix PR #281 for `main`)
- **Open question:** Q025

## Decision

After the model is built, `run_single_round_wrapper` trims the heap, then measures the model's host-RAM
footprint against what is available. On failure it logs the shortfall and the ways out (free RAM, a
larger `--vram-gb`, `CROWDGPT_ENGRAM=0`, `CROWDGPT_HOST_RAM_GUARD=0`), then ends the round. In a cohort
it raises `CohortAbort` instead.

## Context

Commit `dde7e3f` intended this call and the one at ladder rung 6 (see
[CD-083](CD-083-host-ram-guard-at-ladder-rung-6.md)). The merge `c78fea1` on `main` dropped both, so on `main` and
in 4.25 the guard is defined but never called here.

## Why

- Without the call, a placement that needs more RAM than is available goes ahead.
- The heap is trimmed first, so the transient of the build (CPU-side copies freed by the device moves) is
  not read as steady state (the comment above the call).
- The same restoration is proposed for `main` in #281.

To find out: why a cohort aborts as a whole rather than letting this member drop out (the code raises
`CohortAbort` and does not say why), and where the sequence should be described (README gives the switch
and the reserve, not this check). The PR notes that outside a cohort a refusal makes the client fetch the
task and build again every 10 s, with no back-off. That exists on `main` too and is not fixed here.

## Alternatives considered

- **Leave the guard uncalled after the build, as `main` does.**
- **Drop only this member from the cohort:** the code does not take it.

## Code

- [crowdgpt/client/training/rounds.py:132-150](../../../crowdgpt/client/training/rounds.py#L132-L150) (the check in `run_single_round_wrapper`).
- [crowdgpt/client/device/offload_plan.py:125-134](../../../crowdgpt/client/device/offload_plan.py#L125-L134) (`_host_ram_fits`).
