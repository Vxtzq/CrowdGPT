# CD-085: #256 is merged and released in one go

- **Status:** confirmed
- **Grounding:** stated (raised by jpmlima in the review of #256, 2026-12-13; decided by the author, 2026-12-14)
- **Open question:** none

## Decision

The commit that merges this change into `main` is followed at once by a signed release above 4.36,
pushed with `git push --atomic origin main main:release` ([CD-041](CD-041-release-branch-for-updates.md)).
Nothing else lands on `main` in between. The root copies of the helper modules are not kept for an
extra release.

## Context

Clients up to 4.36 read `main`, not `release`. Besides `client.py` and `client.html` at an update, they
download some modules from the root of `main` the first time they need them, pinned by the manifest:

- `crowd_dash.py`, for the overview dashboard;
- `mx250_tiled.py`, `mx250_head.py`, `mx250_budget.py` and `mx250_engram_pages.py`, for low-VRAM
  mode on NVIDIA cards with about 2 GB.

This change moves them into the package (`crowdgpt/client/app/dash.py`,
`crowdgpt/client/training/lowmem/mx250/`). Between the merge and the next release, `main`'s manifest
is still 4.36's and still pins them, but the files are gone from the root, so these downloads fail:

- The overview has no data until the client updates.
- Low-VRAM mode cannot start, because 4.36's backend setup imports `mx250_tiled` right after the
  download. A low-VRAM card cannot train.

Only clients that have never downloaded the file are affected; a copy already on disk is used.

## Why

- Releasing with the merge closes the window: the release's manifest and `client.py` are on `main`,
  old clients update to this layout, and the new client takes these modules from its own package.
- Keeping root copies for one release would mean two copies of each module, pinned under the old keys,
  to keep in step for that release. `crowd_dash.py` has already changed since the move (4.28), so they
  would have to be updated, not just left in place.

## Alternatives considered

- **Leave the root copies for one more release:** proposed by jpmlima as the other option. It keeps a
  later release date possible, at the cost of duplicate files.

## Consequences

- The maintainer merges #256 when a release can follow right away. A release made later leaves
  low-VRAM machines on 4.36 unable to train for that time, if they had not downloaded the modules yet.
- The changelog workflow fails until the release is pushed, because the last signed commit has the
  old layout (`tools/sign_release.py`, not `scripts/`).
- The standalone installer binaries on the GitHub release are rebuilt in the same sitting: the ones
  built from 4.36 download `main.zip`, which becomes a development build that never updates once
  `main` moves on.
- `docs/guides/release-signing.md` says so under step 4.
