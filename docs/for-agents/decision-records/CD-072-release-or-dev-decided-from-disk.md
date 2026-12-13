# CD-072: release, update or dev build is decided from the disk, before the package is imported

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; the docstring of `_ensure_package`)
- **Open question:** none
- **See also:** [CD-042](CD-042-package-checked-from-disk-before-import.md), the same decision seen from the update: how the package is fetched and installed when an update is to finish.

## Decision

Before importing the package, `client.py` checks the saved signed manifest against the files on disk.
A release (every listed file has its hash, no other file in the root folders) is imported at once, with
no network. Only an update to finish (the handoff file left by the updater, or no package at all)
fetches files. Anything else is a development build: used as it is, never fetched, changed or stopped,
online or offline.

## Why

- The signed manifest is the only source of truth: `client.py` names no path of a release.
- A volunteer must be able to start a release offline, and a developer must be able to keep work in
  progress. Dev builds are meant to hold work in progress, so the client never touches them.
- The previous client applies the update and delivers only `client.py` and `client.html`; the package
  is fetched by the new `client.py`, so "no package" and the handoff file are the two signs of an
  update left to finish.
- Only finishing an update or an explicit `--repair` writes files.

Explained in: [docs/guides/autoupdate.md](../../guides/autoupdate.md), "The new `client.py` checks its
package"; [docs/guides/dev-mode.md](../../guides/dev-mode.md), "The files are used as they are".

## Code

- [client.py:749-785](../../../client.py#L749-L785) (`_ensure_package`).
- [client.py:787-798](../../../client.py#L787-L798) (`_release_matches`, `_must_fetch`).
