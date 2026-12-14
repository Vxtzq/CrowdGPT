# CD-003: the browser update screen waits for its port

- **Status:** proposed
- **Grounding:** inferred (the docstring states the behaviour, not the reason)
- **Open question:** Q018

## Decision

With `--web`, while the package is being fetched, the update screen is served on the address and port
the web UI will use. If that port is busy, the client tries again every 3 seconds, says so once in the
terminal, and goes on with the fetch. It never moves to another port and never stops the update
because of the port.

## Context

The update screen replaces the web UI while the package is missing (the web UI's code is in the
package). Once the package is installed the real web UI starts on that same address, and the page
reloads itself when it answers.

## Why

- The volunteer opens, or already has open, one address: the web UI's. A screen on another port would
  not be found, and the page's hand-over to the real UI relies on the address staying the same.
- The usual cause of a busy port is the previous client process still shutting down after a restart,
  which frees it within seconds.
- The fetch matters more than the screen: an update must not stop because a page could not be shown.
  Terminal lines report the same steps.

## Alternatives considered

- **Another port:** the volunteer would not know it, and the hand-over would break.
- **Stop the update:** leaves the client unable to start (it has no package) for a display problem.

## Consequences

If the port is held by an unrelated program for good, there is no update screen in the browser for
the whole fetch; the terminal still shows progress, and the web UI itself will then fail to bind too.

## Code

- [client.py:677-727](../../../client.py#L677-L727) (`_update_screen_serve`).
- Guide: [docs/guides/autoupdate.md](../../guides/autoupdate.md), the update screen.
