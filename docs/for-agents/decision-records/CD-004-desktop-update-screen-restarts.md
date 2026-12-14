# CD-004: the desktop update screen restarts the client

- **Status:** proposed
- **Grounding:** stated (the docstring of `_update_screen_desktop`)
- **Open question:** Q019

## Decision

In the desktop window, while the package is fetched, `client.py` opens a small pywebview window with
the update screen and runs the fetch in a worker thread. When the package is installed, the client
restarts itself; the new process finds its package and opens the real window. Closing the update
window stops the client.

## Why

- A GUI toolkit owns the main thread, so the fetch has to run in another thread.
- pywebview starts once per process: after the update window has run, the same process cannot start
  it again for the real window. A restart is the reliable way to get a fresh window with the newly
  installed code.
- Restarting also means the real window runs the package from a clean import, not modules loaded
  half-way through an update.
- Closing the window is a clear "stop": files are written whole or not at all, so the next start
  carries on where this one stopped.

## Alternatives considered

- **Open the real window in the same process:** not possible once pywebview has started.
- **No window, terminal only:** a desktop launch (Start menu, dock) has no visible terminal, so the
  volunteer would see nothing for minutes.

## Consequences

One restart on the first update. Without pywebview or a display there is no window, only terminal
lines.

## Code

- [client.py:738-781](../../../client.py#L738-L781) (`_update_screen_desktop`).
- Guide: [docs/guides/autoupdate.md](../../guides/autoupdate.md), the update screen.
