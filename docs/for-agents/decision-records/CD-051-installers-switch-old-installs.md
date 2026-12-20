# CD-051: the installers switch an old install on `main` to `release`

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; comments in `install.sh` and `install.bat`)
- **Open question:** none

## Decision

After `git fetch`, a checkout on `main` that the installer owns, or whose `HEAD` is an ancestor of
`origin/release` (an old install), is switched with `git checkout -B release origin/release`, after the
local-changes check. A checkout the script was started from that holds unreleased work stays on `main`
and gets a warning.

## Why

- The installer used to sync to whatever branch the folder was on, so an existing install on `main`
  stayed there and never moved to signed releases.
- Rerunning the installer from inside an old install must not turn it into a development build. A clean
  `main` whose commit is in `release` sits on an old release commit; unreleased work is not in
  `release`, so work in progress is never switched.

## Alternatives considered

- **Leave every `main` checkout alone:** what happened before, with old installs never leaving `main`.
- **Switch every checkout on `main`:** not chosen; the ancestor test keeps a checkout with unreleased
  work on `main`.

## Consequences

A developer's clean checkout at or behind the latest release commit is switched too; `git checkout
main` takes it back, and the log line says so.

## Explained in

[docs/guides/release-signing.md](../../guides/release-signing.md) (step 4) and
[SECURITY.md](../../../SECURITY.md).

## Code

- [install.sh:152-188](../../../install.sh#L152-L188) (the `OWNED` and `SWITCH` logic).
- [install.bat:94-137](../../../install.bat#L94-L137) (the same in batch).
