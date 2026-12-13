# CD-044: the package is downloaded and checked whole before any file is written

- **Status:** proposed
- **Grounding:** stated (comments in `_install_package`; `docs/guides/autoupdate.md`)
- **Open question:** none

## Decision

`_install_package` downloads every listed file that is absent or differs, checks each against its
signed hash (and that a Python file compiles), and keeps all of them in memory. Only then does it
write each file through a temporary copy flushed to disk and renamed into place, and it writes
`release.txt` last. A file of the previous release that the new one no longer lists is deleted only if
it still has that release's hash.

## Why

- The old code wrote each module as soon as it arrived, so one failure left a half-installed package.
- A flushed temporary copy means a power cut cannot leave an empty module under a manifest that says the
  package is complete.
- Removing a dropped file only when it still has the old release's hash keeps someone's own file safe:
  anything else is work in progress.

## Alternatives considered

- **Write each file when it arrives:** the old behaviour, with no clean state after a failure.

## Consequences

Downloads are held in memory until all pass (about 150 modules). Nothing unverified is ever written
or imported, so a later start simply repeats the check.

## Explained in

[docs/guides/autoupdate.md](../../guides/autoupdate.md) (steps 10 and 12) and
[docs/guides/release-signing.md](../../guides/release-signing.md) (step 7).

## Code

- [client.py:800-878](../../../client.py#L800-L878) (`_install_package`).
