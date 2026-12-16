# CD-020: maintainer tools live in `scripts/`, and signing lists the manifest from git

- **Status:** proposed
- **Grounding:** stated (commit messages `37c46c0` and `33627ac`; decided in the review of #256)
- **Open question:** none

## Decision

`tools/*.py` and the root `sign.py` became `scripts/*.py` (none is imported by the client). The signing
script writes the manifest from git: a `file <path>:` line for every tracked file under its `ROOTS`
(`crowdgpt/client/`) and for its `FILES` (`crowdgpt/__init__.py`, `crowdgpt/__main__.py`), and a `root:`
line for each folder. `client.py` names no path of a release.

## Why

- Maintainer commands were split between `tools/` and a root `sign.py`, and the signing tool pinned root
  files by name (`SPARSE`, `EXTRA`).
- Decided in the review of #256: the signed manifest is the only source of truth for what a release
  contains. A module added to the package then needs no listing anywhere; the next signed release lists
  it. Earlier versions read the list from `client.py` (`PACKAGE_FILES` and the `sha256_pkg_*` keys, then
  `SIGNED_ROOTS`); commit `33627ac` removed it, so `client.py` names no path of a release.

Explained in: [docs/guides/release-signing.md](../../guides/release-signing.md) ("Which files"),
[docs/repo-architecture.md](../../repo-architecture.md) ("The manifest is the list"), and
[SECURITY.md](../../../SECURITY.md).

## Code

- [scripts/sign_release.py:32-33](../../../scripts/sign_release.py#L32-L33) (`ROOTS`, `FILES`).
- [scripts/sign_release.py:65-82](../../../scripts/sign_release.py#L65-L82) (`_release_files`).
- [scripts/sign.py](../../../scripts/sign.py) (the command).
