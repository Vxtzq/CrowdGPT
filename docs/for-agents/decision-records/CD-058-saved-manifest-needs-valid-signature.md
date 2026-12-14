# CD-058: a manifest kept on disk counts only with a valid signature and this version

- **Status:** proposed
- **Grounding:** stated (the docstring and comment of `_signed_manifest`; `docs/guides/dev-mode.md`)
- **Open question:** Q022

## Decision

`_signed_manifest` reads `crowdgpt/release.txt` (or `docs/version.txt` in a checkout). It returns the
manifest only if its version equals `CLIENT_VERSION` and its signature verifies with the keys embedded
in `client.py`; otherwise it returns `None` and never raises. It tries the bytes as read and then with
CRLF turned to LF.

## Context

Before, the client read no manifest from disk (a checkout's `docs/version.txt` was never read, and
an install kept none), so nothing could be checked without the network.

## Why

- A manifest on disk is what lets a start decide between release and dev build offline (see
  [CD-042](CD-042-package-checked-from-disk-before-import.md)). It is only worth believing if it cannot be forged by
  editing it: a manifest rewritten to match tampered files, or signed with another key, is ignored,
  so the start is never judged a release (state `unknown`).
- The version is compared before the signature is verified, since a manifest of another release is not
  worth verifying.
- The CRLF retry covers a git checkout that converts line ends: what was signed has LF.

## Alternatives considered

- **Trust the file without a signature:** not chosen; the signature is what stops a rewritten manifest
  from passing.

## Consequences

The retry applies to both names, since the function is the same for `release.txt` and `docs/version.txt`.
`.gitattributes` already pins `docs/version.txt` and its signature to LF, so the retry is a safety
net. To find out: which checkouts still hold CRLF there (an install made before `.gitattributes`, a
hand-set `core.autocrlf`) and whether any real install needs it.

## Explained in

[docs/guides/dev-mode.md](../../guides/dev-mode.md) (steps 2 and 3).

## Code

- [client.py:447-461](../../../client.py#L447-L461) (`_signed_manifest`).
- [client.py:463-468](../../../client.py#L463-L468) (`_local_release`).
