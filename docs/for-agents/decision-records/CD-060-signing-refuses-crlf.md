# CD-060: signing refuses a file git would store with CRLF

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; the docstring of `_crlf_in_release`; `.gitattributes`)
- **Open question:** none

## Decision

`_crlf_in_release` stages the release files in a throw-away git index and stops the signing when any
of them would be stored with CRLF line ends, before the passphrase is asked for. `.gitattributes` keeps
`*.py`, `client.html` and the manifest files at LF in the repository and in every checkout.

## Why

- A client hashes the bytes it downloads, but compares its own copy with Windows line ends not counted.
  A file stored with CRLF therefore could not be both signed and recognised.
- Nothing stopped one from being signed before.
- The throw-away index leaves the real index and the working tree untouched.

## Alternatives considered

Not stated. The script already hashes with CRLF turned to LF, as a client does for its own copy; the
refusal covers the stored bytes, which are what clients download.

## Consequences

The signer fixes the line ends in the repository before a release can be signed. A checkout on Windows
hashes the same as one on Linux because of `.gitattributes`.

## Explained in

[docs/guides/release-signing.md](../../guides/release-signing.md) ("What a release is") and
[SECURITY.md](../../../SECURITY.md).

## Code

- [scripts/sign_release.py:97-109](../../../scripts/sign_release.py#L97-L109) (`_crlf_in_release`).
- [.gitattributes:1-6](../../../.gitattributes#L1-L6) (`eol=lf`).
