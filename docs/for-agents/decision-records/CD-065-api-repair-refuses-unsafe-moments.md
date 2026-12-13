# CD-065: `Api.repair` refuses unsafe moments itself, whatever the page does

- **Status:** proposed
- **Grounding:** stated (the docstring of `Api.repair`; commit `85d46ae`)
- **Open question:** none

## Decision

`Api.repair` emits a `repair_result` event with a code and a log line, instead of acting, when
`--no-update` means a launcher manages the files (`managed`), a round is training (`training`), or an
upload is still in flight after waiting (`uploading`). One repair runs at a time, and training cannot
start while it runs. After the repair the client restarts. The web UI lists `repair` among the calls it
allows, behind its access token.

## Why

- The disabled button is only the page's view. A repair sent straight to the client's API during a
  round, or over an upload, would restart the client and lose work.
- It waits for an upload in flight the way `update_now` does, then gives up after
  `REPAIR_UPLOAD_WAIT` (600 s). Why 10 minutes and not another figure is not written anywhere.
- The lock that keeps one repair at a time also stops `start()`, because the client restarts when the
  repair ends.

Explained in: [docs/guides/repair-mode.md](../../guides/repair-mode.md), "Confirmation and checks
(dashboard only)" (the page "is not the authority").

## Code

- [crowdgpt/client/app/api_updates.py:47-81](../../../crowdgpt/client/app/api_updates.py#L47-L81) (`repair`).
- [crowdgpt/client/app/update_policy.py:20-21](../../../crowdgpt/client/app/update_policy.py#L20-L21) (`_REPAIR_RUNNING`, `REPAIR_UPLOAD_WAIT`).
- [crowdgpt/client/app/api_training.py:25-26](../../../crowdgpt/client/app/api_training.py#L25-L26) (training does not start meanwhile).
- [crowdgpt/client/app/web_app.py:59-61](../../../crowdgpt/client/app/web_app.py#L59-L61) (`WEB_API_METHODS`).
