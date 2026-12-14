# CD-070: the client judges its own files against the signed release at every start

- **Status:** proposed
- **Grounding:** stated (the module's comments; commit `17cd8f7`)
- **Open question:** none

## Decision

Once the package is imported, `client.py`, `client.html` and every file the saved signed manifest lists
are hashed, and the manifest's root folders are scanned for files it does not list. The result is
`release` (all match), `dev` (some differ, are missing or are unlisted) or `unknown` (no signed manifest
of this version on disk). It reads the disk only, never the network, and it changes nothing.

## Why

- Before, the package check compared a version file only, so an edited or damaged module went
  unnoticed (commit `17cd8f7`).
- The result is what the dashboard notice, `--doctor` and the update policy read (see
  [CD-066](CD-066-dashboard-dev-notice.md), [CD-068](CD-068-doctor-reports-package-state.md) and [CD-067](CD-067-dev-mode-offers-updates.md)), so it
  is computed once at start and kept.
- It is detection only: nothing is downloaded, rewritten or refused.

Explained in: [docs/guides/dev-mode.md](../../guides/dev-mode.md), steps 1 to 5.

## Code

- [crowdgpt/client/core/package_state.py:21-39](../../../crowdgpt/client/core/package_state.py#L21-L39) (`_package_state`, `_note_package_state`).
- The saved signed manifest of this version: [client.py:463-468](../../../client.py#L463-L468) (`_local_release`, which reads it through `_signed_manifest`).
- The call at start: [client.py:1069](../../../client.py#L1069).
