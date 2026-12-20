# CD-005: an open web tab reloads only when the client process changed

- **Status:** proposed
- **Grounding:** stated (the change's discussion and tests)
- **Open question:** Q020

## Decision

`start_web` draws a random id for each client process (64 bits). The page carries it, and `/healthz`
returns it. When the page's event stream is lost and then reconnects, the page asks `/healthz`; if the
id differs from its own, it reloads. A reconnect to the same process does nothing.

## Context

After a repair, an update or any restart, the open tab reconnected to the new process but kept the old
process's state on screen, for example a "Repairing..." overlay that never went away. The new process
does not know what the old page showed, and its event numbering starts again at 1.

## Why

- Only a new process leaves the page with state nobody will clear, so only then is a reload needed.
- Reloading on every reconnect would also reload when a phone suspends the tab or the network blips,
  throwing away what the volunteer was looking at or typing, for no reason.
- A random id per process is the simplest way to tell "same process" from "new process"; it reveals
  nothing about the machine or the account, so `/healthz` can keep answering without the web token.

## Alternatives considered

- **Reload on every reconnect:** reloads needlessly on network blips.
- **Have the new process send the page a reset:** it does not know the old page's state.

## Consequences

- A login form being typed into when the client restarts is reloaded (the old process's state is gone
  anyway).
- If the restarted process first shows the update screen on the same port, the old page's stream ends
  for good and no reload happens; the page shows its "closed" badge.

## Code

- [crowdgpt/client/app/web_app.py:25-41](../../../crowdgpt/client/app/web_app.py#L25-L41) (`_WEB_SHIM`).
- `start_web` in [crowdgpt/client/app/web.py](../../../crowdgpt/client/app/web.py).
- Guide: [docs/guides/repair-mode.md](../../guides/repair-mode.md).
