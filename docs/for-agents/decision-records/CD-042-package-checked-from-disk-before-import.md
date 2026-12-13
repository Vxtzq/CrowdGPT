# CD-042: the package is checked on disk, with no network, before it is imported

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; the docstring of `_ensure_package`)
- **Open question:** none
- **See also:** [CD-072](CD-072-release-or-dev-decided-from-disk.md), the same decision seen from dev mode: what each of the three states means for a development build.

## Decision

Before importing anything of its own, `client.py` reads the disk only (`_must_fetch`) and sorts the
start into one of three cases:

- **A release:** a signed manifest of this version is on disk, every file it lists has its hash and its
  root folders hold no other file. The package is imported and the network is not used.
- **An update to finish:** a handoff file whose signature verifies and whose version is this
  client's is on disk, or there is no `crowdgpt/client/` folder. The listed files are fetched.
- **Anything else is a development build:** it is used as it is. Nothing is fetched, changed or stopped,
  online or not.

## Context

The client used to be one file, so there was no package to check. Once the code moved into
`crowdgpt/client/`, an update done by an installed client (which replaces only `client.py` and
`client.html`) leaves the new `client.py` without its package.

## Why

- The new `client.py` has to find out by itself that its package is missing or belongs to another
  release, and it cannot import the package to ask.
- Dev builds are meant to hold work in progress: a module refactored away, a file added, a version
  raised before signing. The client therefore never fetches, replaces or stops one.
- Deciding from the disk means the answer does not depend on the network, so an offline start of a
  release or a dev build behaves like an online one.

## Alternatives considered

- **Compare a version file in the package:** what the first version of this check did. It missed an
  edited or damaged module (commit `17cd8f7`), and the package now has no version number of its own.

## Consequences

An edited checkout with a raised `CLIENT_VERSION` starts as a development build instead of trying to
fetch a release that does not exist. If a dev build's code cannot run, the error is Python's own, at
import; `--repair` puts the release back when asked.

## Explained in

[docs/guides/autoupdate.md](../../guides/autoupdate.md) (step 8) and
[docs/guides/release-signing.md](../../guides/release-signing.md) (step 6).

## Code

- [client.py:749-785](../../../client.py#L749-L785) (`_ensure_package`).
- [client.py:787-798](../../../client.py#L787-L798) (`_release_matches`, `_must_fetch`).
- [client.py:401-406](../../../client.py#L401-L406) (`_local_release`).
