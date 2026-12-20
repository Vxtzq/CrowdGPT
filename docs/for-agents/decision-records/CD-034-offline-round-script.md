# CD-034: a whole round can be run offline against a fake coordinator

- **Status:** proposed
- **Grounding:** stated (commit message `c43a32a`; the PR description; decided in the review of #256)
- **Open question:** none

## Decision

`scripts/offline_round.py` (also the command `crowdgpt-offline-round`) copies `client.py` and its package
to a temporary folder, makes a seeded small model and token shard (or uses the cached real weights),
starts a fake coordinator on localhost, runs the unmodified client for one round in a child process, and
checks the delta it uploaded.

## Why

- Inferred: nothing ran the client from task request to upload without the real coordinator and the
  real 2 GB weights, so a change to the round could only be checked on a GPU against the live
  service.
- It is how the restructure was checked to change nothing. Decided in the review of #256: the offline
  round and the profiler stay in this pull request.
- It shows the client's whole path works, not that the real coordinator would accept the result.

Explained in: [docs/TUNING-MODEL-TRAINING.md](../../TUNING-MODEL-TRAINING.md), "A complete round,
offline", and the [README](../../../README.md).

## Code

- [scripts/offline_round.py:174-302](../../../scripts/offline_round.py#L174-L302) (`run`).
- [scripts/offline_round.py:318-352](../../../scripts/offline_round.py#L318-L352) (`main`).
- [pyproject.toml:53-56](../../../pyproject.toml#L53-L56) (the command).
- [crowdgpt/__main__.py:21-27](../../../crowdgpt/__main__.py#L21-L27) (`offline_round`).
