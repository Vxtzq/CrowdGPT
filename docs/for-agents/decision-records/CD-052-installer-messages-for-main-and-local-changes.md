# CD-052: the installers say what a `main` checkout and client-made changes mean

- **Status:** proposed
- **Grounding:** stated (commit `b6ea79b`; `docs/guides/release-signing.md`)
- **Open question:** none

## Decision

For a checkout on `main` that it does not switch, the installer warns that this is a development build
that never updates itself and how to switch (`git checkout release`). When an install it owns has local
changes, it stops and explains that the files the client updated itself (`client.py`, `client.html`)
count as changes, and gives `git stash` or `git checkout -- .` to reset them.

## Why

- A single "commit or stash" message was wrong advice for an install whose `client.py` and
  `client.html` the client had replaced on its own.
- The warning for `main` says it is a development build that never updates itself, and how to follow
  releases (`git checkout release`).

## Alternatives considered

- **One generic message:** the previous behaviour.

## Consequences

Reinstalling over an install the client updated in place needs one extra command, or deleting the
folder.

## Explained in

[docs/guides/release-signing.md](../../guides/release-signing.md) (step 4) and
[SECURITY.md](../../../SECURITY.md).

## Code

- [install.sh:166-181](../../../install.sh#L166-L181) (the `main` warning, "Local changes detected").
- [install.bat:111-130](../../../install.bat#L111-L130) (the same in batch).
