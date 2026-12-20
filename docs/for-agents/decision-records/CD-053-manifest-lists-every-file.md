# CD-053: the signed manifest lists every file of a release

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; commit `226c081`; the docstring of `_parse_manifest`)
- **Open question:** none

## Decision

Besides `sha256_clientpy` and `sha256_clienthtml`, the signed manifest holds one `file <path>: <sha256>`
line for every other file of the release, and `root: <folder>/` lines for the folders the release
owns. `_parse_manifest` reads them into `files` and `roots`. The manifest is the only source of truth
for which files make up a release.

## Why

- Each extra module needed its own manifest key (`sha256_clientsparse`, `sha256_mx250*`,
  `sha256_crowddash`), and both `client.py` and the signing tool had to name every file, so a module
  added to the client could not be shipped without editing both.
- One list lets the client fetch exactly the release and judge release or development build by it.
- Clients from before these lines read them as keys they do not know and ignore them, so the format
  adds no break for installed clients.

## Alternatives considered

- **Keep one key per module:** does not scale to a package (see [CD-001](CD-001-package-signed-whole.md)).
- **A fixed list of package files in `client.py`** (`PACKAGE_FILES`, `sha256_pkg_*` keys): built, then
  removed in commit `226c081`.

## Consequences

A release from this branch must be signed with the new script, otherwise updated clients cannot fetch
their package.

## Explained in

[docs/guides/release-signing.md](../../guides/release-signing.md) ("What a release is") and
[docs/guides/autoupdate.md](../../guides/autoupdate.md) (step 1).

## Code

- [scripts/sign_release.py:175-182](../../../scripts/sign_release.py#L175-L182) (the `file` lines, in `cmd_release`).
- [client.py:250-273](../../../client.py#L250-L273) (`_parse_manifest`).
