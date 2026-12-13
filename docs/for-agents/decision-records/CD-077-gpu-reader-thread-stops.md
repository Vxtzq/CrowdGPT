# CD-077: the dashboard's GPU reader thread stops with the window or the web server

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; commit `af3faa4`; `docs/CHANGELOG.md`)
- **Open question:** Q033

## Decision

`_gpu_live_start` keeps a stop `Event` on the api and waits on it between readings, so setting it ends
the thread at once and no reading is emitted afterwards. `run_gui` sets it in a `finally` after the
window closes, and `run_web` sets it before it stops the server.

## Context

On `main` the thread sent the GPU box a reading every 5 seconds and slept in `time.sleep`, with no
way to stop it. Commit `af3faa4` mainly added signed-commit downloads, which `b6ea79b` later
replaced with the `release` branch; the reader's stop is the part of it that stays.

## Why

- The thread kept running after the window closed or the web server stopped.
- It leaked into tests that patch `time.sleep` and never ended (decided in the review of #256;
  commit `af3faa4`: it "no longer leaks into tests that patch `time.sleep`"). This is the cost that
  was observed.
- Waiting on an event instead of sleeping is what lets it end at once.

The dashboard lifecycle (`_dash_start`, and `_gpu_live_stop` called from `run_gui` and `run_web`) is
described only by one line in `docs/CHANGELOG.md` and a mention of `dash_glue` in
`docs/repo-architecture.md`. To find out: where it should be written down.

## Alternatives considered

- **Keep `main`'s endless `time.sleep` loop:** the thread dies only with the process, not with the
  window or the server.

## Code

- [crowdgpt/client/app/dash_glue.py:44-64](../../../crowdgpt/client/app/dash_glue.py#L44-L64) (`_gpu_live_start`, `_gpu_live_stop`).
- [crowdgpt/client/app/gui.py:171-172](../../../crowdgpt/client/app/gui.py#L171-L172) (`run_gui`).
- [crowdgpt/client/app/web_runner.py:63](../../../crowdgpt/client/app/web_runner.py#L63) (`run_web`).
