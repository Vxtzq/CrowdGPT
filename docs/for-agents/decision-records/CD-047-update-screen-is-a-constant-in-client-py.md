# CD-047: the update screen is one page held in `client.py` and shows progress only

- **Status:** proposed
- **Grounding:** stated (the comment above `_UPDATE_HTML`; `SECURITY.md`)
- **Open question:** none

## Decision

While the package is fetched, `client.py` shows a screen of its own where the interface will be. The
page is one self-contained string in `client.py` that loads nothing from the network or the disk.
`_ensure_package` reports each step (checking, downloading file i of n, writing, waiting, done, failed)
to `_package_progress`, which updates the status the page reads and prints `[update]` lines on the
terminal. The status holds the step, the counts and the version, and never a path, an account or an
error text.

## Why

- Splitting `client.py` into a package means an updated client must download the package before it can
  show its interface, and until then the volunteer saw nothing.
- Nothing outside `client.py` is verified yet, so the page lives in the one file the signed manifest
  already pins, and nothing is executed before it is verified.
- A status with only progress and the version leaves nothing to protect (so the web status needs no
  token) and gives the page no way to act on the client.

## Alternatives considered

- **Terminal lines only:** a desktop launch has no visible terminal, so the volunteer would see
  nothing for minutes (see [CD-004](CD-004-desktop-update-screen-restarts.md) for the desktop window, [CD-003](CD-003-update-screen-waits-for-its-port.md) for the browser).

## Consequences

On a normal start none of this exists: no window, no port, no import. `CROWDGPT_UPDATE_SCREEN=0` keeps
the terminal lines only.

## Explained in

[docs/guides/autoupdate.md](../../guides/autoupdate.md) (step 9) and
[SECURITY.md](../../../SECURITY.md) (what the update screen serves).

## Code

- [client.py:495-561](../../../client.py#L495-L561) (`_UPDATE_HTML`).
- [client.py:563-566](../../../client.py#L563-L566) (`_update_say`).
- [client.py:589-635](../../../client.py#L589-L635) (`_update_status`, `_package_progress`).
