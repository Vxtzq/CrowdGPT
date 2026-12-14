# CD-016: `crowd_dash.py` moves unchanged; the code that feeds it is a separate module

- **Status:** proposed
- **Grounding:** inferred (the entry states what moved, not why the glue is apart); the reader thread's stop: decided in the review of #256
- **Open question:** Q013

## Decision

The overview dashboard's data module moved from the repository root to `crowdgpt/client/app/dash.py`
with no change (git shows a pure rename). The functions in `client.py` that start it and feed its GPU
box became `crowdgpt/client/app/dash_glue.py`.

## Context

On `main`, `crowd_dash.py` was an extra module the updater fetched at first use, pinned by
`sha256_crowddash`. It is now a package module signed with the rest ([CD-001](CD-001-package-signed-whole.md)).

Upstream 4.28 added a retry and a refresh for downloading `crowd_dash.py` as an extra module
(`DASH_FETCH_RETRY_S`, `_extra_module_outdated`, `_ensure_extra_modules(refresh=True)`, and a `refresh()`
thread in `_dash_start`). They are not ported: `dash.py` ships inside the signed package and is
verified with it, so there is nothing to fetch at first use and no older copy to replace. The rest of
4.28's changes to `crowd_dash.py` (user names compared without regard to case, the cache kept per
account) came in with the merge, so `dash.py` is still the same file as `main`'s.

## Why

Inferred: keeping `dash.py` byte-identical lets the move be checked as a rename, and the code that
touches the client's events, the GPU pin and the hardware probe is client code, so it sits next to the
other `app/` modules rather than inside the data module. No document or commit says this.

Written in the code (docstrings, from `main`): the dashboard is optional (`CROWDGPT_DASH=0` turns it
off, and any failure leaves the client as it was). `_gpu_live_reading` reads the precision the
client last used, and, on CUDA only, memory in use, memory total and temperature from `nvidia-smi`,
which needs no CUDA context.

`_gpu_live_start` sends a reading every 5 s until `_gpu_live_stop` is called when the window or web
server stops. The stop is new in this change. Decided in the review of #256: the reader thread
leaked into tests that patch `time.sleep` and never ended.

To find out: why the dashboard is optional by design (what failure it guards against), and whether the
GPU box should read the same values on AMD and Apple devices.

## Alternatives considered

None written. The glue could have stayed in `client.py`, which the restructure set out to shrink.

## Consequences

- A change to the dashboard page's data goes in `dash.py`; a change to what the client sends it goes in
  `dash_glue.py`.

## Code

- [app/dash_glue.py:13-25](../../../crowdgpt/client/app/dash_glue.py#L13-L25) (`_dash_start`).
- [app/dash_glue.py:47-60](../../../crowdgpt/client/app/dash_glue.py#L47-L60) (`_gpu_live_start`).
- [app/dash_glue.py:62-65](../../../crowdgpt/client/app/dash_glue.py#L62-L65) (`_gpu_live_stop`).
- [app/dash.py:1-12](../../../crowdgpt/client/app/dash.py#L1-L12) (the module docstring).
- Guide: [docs/repo-architecture.md](../../repo-architecture.md), the `dash` and `dash_glue` rows.
