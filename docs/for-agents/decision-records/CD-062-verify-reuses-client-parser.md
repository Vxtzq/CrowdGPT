# CD-062: `verify` runs the client's own manifest code

- **Status:** proposed
- **Grounding:** stated (the docstring of `cmd_verify`; `docs/guides/release-signing.md`)
- **Open question:** none

## Decision

`cmd_verify` does not parse the manifest with its own code. `_client_manifest_code` executes the part
of `client.py` that holds the Ed25519 check, the path rules, the folder scan and the manifest parser,
without importing the client. `verify` then checks the signature, the `client.py` and `client.html`
hashes, every `file` line against the working tree, and that the manifest and the root folders list the
same files.

## Why

- A green result must mean a real client would accept the release, so the check uses the client's code
  path and not a copy of it that could drift.
- Before, `verify` checked `client.py`, `client.html` and each known extra module against its own key.

## Alternatives considered

- **A parser of its own in the script:** not used; the docstring's point is that `verify` follows the
  client's own code path.

## Consequences

The script slices `client.py` between two markers (`_ED_P = 2 **` and `def _fetch_remote_version`),
so those markers have to stay in place when `client.py` is edited. `release` uses the same slice to
list the files and check their paths, so the markers matter to signing as well.

## Explained in

[docs/guides/release-signing.md](../../guides/release-signing.md) (steps 2 and 3).

## Code

- [scripts/sign_release.py:56-62](../../../scripts/sign_release.py#L56-L62) (`_client_manifest_code`).
- [scripts/sign_release.py:193-221](../../../scripts/sign_release.py#L193-L221) (`cmd_verify`).
