# CD-010: everything that crosses the network is in `transfer/`

- **Status:** proposed
- **Grounding:** stated (commit message `085fcb0`; `docs/repo-architecture.md`)
- **Open question:** Q011

## Decision

HTTP plumbing, heartbeat, task and weight fetch, the dataset, the delta codecs (dense, sparse, engram,
ngd1) and the uploader are modules of `crowdgpt/client/transfer/`, one concern each. A reader looking
for "where the client talks to the network" looks there.

## Context

Retries, heartbeat, task fetch, weight download, delta encoding and chunked upload were interleaved in
one file. The `network` module of the first split was cut into `transport`, `client_headers`,
`accounts`, `heartbeat`, `round_wait`, `task_fetch`; `weights` into `weights`, `download`, `hf_cache`;
`upload` into `upload` and `chunked_upload`.

## Why

- Stated (`085fcb0`): modules that still mixed concerns were split, each with a one-line
  responsibility in the architecture guide.
- The layout is described in [docs/repo-architecture.md](../../repo-architecture.md) and the
  crossing points in [docs/project-architecture.md](../../project-architecture.md), "What crosses the
  network".

## Alternatives considered

None written for this area.

## Consequences

- The retry and failover policy is in `transport.py` and `chunked_upload.py`, and in `core/config.py`
  (`MAX_CHUNK_RETRY = 4`, `SUBMIT_TRANSIENT_BUDGET_S = 900`, `FINALIZE_PENDING_WAIT_S = 900`). The config
  comment gives one reason: observed origin outages run 3 to 7 minutes (Cloudflare 502s) and the old
  fixed counts gave up after about 20 s. No document states the whole policy (attempts per error,
  back-off, when to switch orchestrator). To find out: read `_fetch_with_retry` and `_post_json_with_retry`
  and write it into "What crosses the network".

## Code

- [transfer/transport.py:31-37](../../../crowdgpt/client/transfer/transport.py#L31-L37) (`_fetch_with_retry`).
- [transfer/transport.py:63-120](../../../crowdgpt/client/transfer/transport.py#L63-L120) (`_post_json_with_retry`).
- [transfer/chunked_upload.py:36-74](../../../crowdgpt/client/transfer/chunked_upload.py#L36-L74) (`_chunked_submit_once`).
- [core/config.py:36-46](../../../crowdgpt/client/core/config.py#L36-L46) (the retry budgets).
- Guide: [docs/repo-architecture.md](../../repo-architecture.md), `transfer/`.
