# CD-056: `client.py` names no path of a release

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; the comment above `PACKAGE`)
- **Open question:** none

## Decision

`client.py` knows only what a path of a release may look like (`_signed_path`, `_UNSIGNED`) and how to
list the files under the manifest's roots (`_signed_files_on_disk`). The list of files and folders
comes from the signed manifest. A module added to the package needs no listing in `client.py`.

## Why

- `client.py` is the trust root, fetched by name by the installer and every installed updater. Before,
  it held the list of files of a release (the extra modules and `crowd_sparse.py`), so every new module
  meant editing it.
- With the list in the signed manifest, a new module needs no change to the trust root.

## Alternatives considered

- **A list of signed folders in `client.py`** (`SIGNED_ROOTS`): built in commit `226c081`, replaced by
  the manifest's `root:` lines in commit `33627ac`.

## Consequences

The signing script owns the setting (`ROOTS` and `FILES`), so what a release contains is decided at
signing time and checked by clients against the signature.

## Explained in

[docs/guides/release-signing.md](../../guides/release-signing.md) ("Which files") and
[docs/repo-architecture.md](../../repo-architecture.md).

## Code

- [client.py:207-218](../../../client.py#L207-L218) (the comment, `PACKAGE`, `PACKAGE_URL`, `_UNSIGNED`).
- [client.py:220-235](../../../client.py#L220-L235) (`_signed_path`, `_signed_files_on_disk`).
