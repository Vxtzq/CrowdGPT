# CD-055: one bad manifest line refuses the whole manifest

- **Status:** proposed
- **Grounding:** stated (the docstring of `_parse_manifest`; `docs/guides/release-signing.md`)
- **Open question:** none

## Decision

A `file` path that `_signed_path` refuses (absolute, `..`, odd characters, a cache, `.bak` or `.new`
file, or `client.py` / `client.html`), a `root` that is not a folder, a path named twice, or a malformed
hash makes `_parse_manifest` raise `ValueError`. The manifest is then refused as a whole.

## Why

- Before, the parser accepted any `key: value` line and looked at neither paths nor hash formats.
- A signed manifest is already trusted, but the check means even a signing mistake cannot make a client
  write outside its folder.

## Alternatives considered

- **Accept any `key: value` line:** the previous behaviour.

## Consequences

A release with one unsafe path cannot be installed by any client; `scripts/sign_release.py` stops
before signing on a path a client would refuse.

## Explained in

[docs/guides/release-signing.md](../../guides/release-signing.md) ("Which paths a manifest may name").

## Code

- [client.py:250-273](../../../client.py#L250-L273) (`_parse_manifest`).
- [client.py:220-227](../../../client.py#L220-L227) (`_signed_path`).
