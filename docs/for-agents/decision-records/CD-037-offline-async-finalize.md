# CD-037: the offline round exercises the asynchronous finalize against a server

- **Status:** proposed
- **Grounding:** stated (the client's own comments; commit messages `602efa1` and `1411695`)
- **Open question:** Q036

## Decision

The fake coordinator answers an `async` finalize with 202 and returns the result on a later
`GET /fl/submit/status`. The `sync-finalize` scenario answers 200 at once, as a coordinator that ignores
the flag does. `scripts/offline_round.py` fails the run in two cases: the finalize was `async` and the
client never collected the result, and the finalize was synchronous outside the `sync-finalize` scenario
(the client did not ask for an asynchronous finalize).

## Context

The asynchronous finalize is in the client on `main` (commit `602efa1`). Before this change it was
exercised only with mocked HTTP calls.

## Why

- Why the client asks for `async` (comment in `chunked_upload.py`): it asks the coordinator to finish in
  the background and answer 202, so that the wait is not cut by the proxy timeout. The config comment
  gives the figure: a finalize the proxy gives up on (Cloudflare answers 524 after 100 s) keeps running on
  the coordinator. Older coordinators ignore the flag and answer synchronously, which the client passes
  through.
- Polling does not fail over to another orchestrator: the `uploadId` exists only on the node that took
  the chunks (commit `602efa1`).
- The two checks make a client that stops asking for `async`, or stops collecting the result, fail the
  offline round instead of passing silently.

## Alternatives considered

Keep testing the finalize only with mocked calls, which cannot show the order of the real requests.

## Consequences

The docs describe the 202 and the poll, and `sync-finalize`, but not the two failure checks. To find out:
whether both checks should be documented in "A complete round, offline".

## Code

- [transfer/chunked_upload.py:67-74](../../../crowdgpt/client/transfer/chunked_upload.py#L67-L74) (the client asks for `async`).
- [core/config.py:42-46](../../../crowdgpt/client/core/config.py#L42-L46) (`FINALIZE_PENDING_*` and the 524 comment).
- [tests/support/fake_coordinator.py:217-229](../../../tests/support/fake_coordinator.py#L217-L229) (`_status`).
- [tests/support/fake_coordinator.py:274-293](../../../tests/support/fake_coordinator.py#L274-L293) (finalize).
- [scripts/offline_round.py:278-281](../../../scripts/offline_round.py#L278-L281) (the two checks).
