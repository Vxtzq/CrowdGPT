# CD-036: the offline-round launcher stops the client it started

- **Status:** proposed
- **Grounding:** stated (commit message `1411695`; comments in `scripts/offline_round.py`)
- **Open question:** Q035

## Decision

The client runs as a child process inside a temporary folder. `_child` always ends in `_stop(proc)`:
terminate, wait 10 s, then kill. `_end_on_signals` turns SIGTERM and SIGHUP into `SystemExit`, so the
`finally` blocks stop the client and delete the temporary folder. A signal already ignored (SIGHUP under
`nohup`) stays ignored, and a second signal cannot interrupt the clean-up.

## Why

- If the launcher was killed (a CI timeout, a signal), the client would keep running in a folder about to
  be deleted.
- A signal that is already ignored is left alone (docstring of `_end_on_signals`; `nohup` sets
  SIGHUP to be ignored).
- The 10 s: not stated. To find out: whether it was measured against how long the client takes to end.

## Alternatives considered

None written. Commit `1411695` added the stop to the script of `c43a32a`, after a review of the split.

## Consequences

- After `kill -9` of the launcher nothing runs: no `finally` block, so the temporary folder is left, and
  the client is not stopped by the launcher. Not tested.
- Covered by tests: an ignored hangup stays ignored, a second signal cannot interrupt the clean-up,
  SIGTERM stops the client and removes the folder.

## Code

- [scripts/offline_round.py:105-111](../../../scripts/offline_round.py#L105-L111) (`_stop`).
- [scripts/offline_round.py:114-134](../../../scripts/offline_round.py#L114-L134) (`_child`).
- [scripts/offline_round.py:305-315](../../../scripts/offline_round.py#L305-L315) (`_end_on_signals`).
- [tests/test_e2e/test_offline_round.py:381-453](../../../tests/test_e2e/test_offline_round.py#L381-L453) (`SignalHandlers`, `StoppingTheLauncher`).
- Guide: [docs/TUNING-MODEL-TRAINING.md](../../TUNING-MODEL-TRAINING.md), the paragraph after `--scenario`.
