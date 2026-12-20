# CD-059: the signing script lists the release's files from the folders and from git

- **Status:** proposed
- **Grounding:** stated (the docstring of `_release_files`; `docs/guides/release-signing.md`)
- **Open question:** none

## Decision

`ROOTS` (`crowdgpt/client/`) and `FILES` (`crowdgpt/__init__.py`, `crowdgpt/__main__.py`) in
`scripts/sign_release.py` say what a release is, besides `client.py` and `client.html`.
`_release_files` lists the files in the roots with the client's own code and stops when a file of
`FILES` is missing, when a root holds a file `git ls-files` does not track, or when a path is one a
client would refuse.

## Why

- What is signed must be what is pushed: an untracked file would be signed but never reach `release`.
- Before, the script hashed a fixed list of modules and only printed a warning when one was missing.
- Using the client's own path rules means a path the client would refuse is found at signing time, not
  after the release.

## Alternatives considered

- **A fixed list of files in the script:** the previous behaviour; every new module needed an edit.

## Consequences

A file added to `crowdgpt/client/` is signed with the next release without being listed anywhere, as long
as git tracks it. The rest of `crowdgpt/` (`ng/`, `hivemind/`, `research/`) is not client code and is
not signed.

## Explained in

[docs/guides/release-signing.md](../../guides/release-signing.md) (step 2) and
[SECURITY.md](../../../SECURITY.md) ("For the maintainer").

## Code

- [scripts/sign_release.py:28-33](../../../scripts/sign_release.py#L28-L33) (`ROOTS`, `FILES`).
- [scripts/sign_release.py:65-82](../../../scripts/sign_release.py#L65-L82) (`_release_files`).
