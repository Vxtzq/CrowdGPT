# CD-083: the host-RAM guard is asked at rung 6 of the out-of-memory ladder

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; commit `8bee9fc`; issue #280, fix PR #281 for `main`)
- **Open question:** Q024

## Decision

Before `to_cpu_only`, rung 6 (hard fallback to CPU-only) calls `_ladder_host_ram_ok(m, False, 0, emit,
engram_on_gpu=False)`. If the guard refuses, the ladder logs that the rung "would exceed the RAM
reserve" and skips it. Rung 6 is the last, so the loop reaches the end and `step_down` returns `False`.
Rungs 1 to 3 already asked the guard.

## Context

Commit `dde7e3f` (the guard, #265) added the call at rung 6. The merge `c78fea1` on `main` dropped it, so
`main` and 4.25 never ask the guard at rung 6. The port keeps the guard's own code as it is on `main`
and restores the call.

## Why

- Without the call, a round can fall back to a placement that needs more system RAM than is free, which
  is what the guard exists to refuse (README: swap the OS into a freeze).
- The decision is to follow what `dde7e3f` intended, not what the merge left.
- The same restoration is proposed for `main` in #281, so `main` and this branch agree.
- On `False` the caller raises the out-of-memory error again (`trainstep.py` line 43 logs "OOM even
  at CPU-only" first; line 72), so the round fails instead of running on CPU.

To find out: why rung 6 is asked with `engram_on_gpu=False` and no GPU layers. The README row for
`CROWDGPT_HOST_RAM_GUARD` does not mention the rung.

## Alternatives considered

- **Leave the call out, as `main` does:** the guard would never cover the last rung.

## Consequences

On a machine short of RAM, a round that would have fallen back to CPU-only now fails with the
out-of-memory error instead of swapping.

## Code

- [crowdgpt/client/training/degrade_ladder.py:46-52](../../../crowdgpt/client/training/degrade_ladder.py#L46-L52) (rung 6).
- [crowdgpt/client/device/offload_plan.py:149-158](../../../crowdgpt/client/device/offload_plan.py#L149-L158) (`_ladder_host_ram_ok`).
- What a `False` leads to: [crowdgpt/client/training/trainstep.py:43](../../../crowdgpt/client/training/trainstep.py#L43), [trainstep.py:72](../../../crowdgpt/client/training/trainstep.py#L72).
