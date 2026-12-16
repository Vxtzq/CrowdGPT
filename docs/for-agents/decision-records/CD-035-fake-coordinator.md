# CD-035: a fake coordinator that also stands in for Hugging Face

- **Status:** proposed
- **Grounding:** stated (commit message `c43a32a`; docstring of `tests/support/fake_coordinator.py`)
- **Open question:** none

## Decision

`FakeCoordinator` is a local HTTP server that answers the client as the coordinator and Hugging Face
would: round status, task, weights, shard, direct and chunked upload. It decodes the uploaded delta and
checks it against the task (`check_delta`). Scenarios make it misbehave on purpose: `wait`,
`submit-503`, `bad-chunk`, `sync-finalize`, `refused`, `update-required`.

## Why

- It lets the unmodified client run one round end to end, against a server that also serves the
  weights and a token shard (commit `c43a32a`).
- It is written from what the client expects, not from the real coordinator, whose code is not in this
  repository (docstring). A passing run is not proof that the real coordinator accepts the delta.

Explained in: [docs/TUNING-MODEL-TRAINING.md](../../TUNING-MODEL-TRAINING.md), steps 3 and 5 of "A
complete round, offline" and the `--scenario` paragraph.

## Code

- [tests/support/fake_coordinator.py:26-35](../../../tests/support/fake_coordinator.py#L26-L35) (`SCENARIOS`).
- [tests/support/fake_coordinator.py:51-114](../../../tests/support/fake_coordinator.py#L51-L114) (`check_delta`).
- [tests/support/fake_coordinator.py:117-296](../../../tests/support/fake_coordinator.py#L117-L296) (`FakeCoordinator`).
