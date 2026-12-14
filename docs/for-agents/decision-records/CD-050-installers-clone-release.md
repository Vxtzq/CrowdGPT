# CD-050: the installers clone the `release` branch

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; `docs/CHANGELOG.md`)
- **Open question:** none

## Decision

`install.sh` and `install.bat` run `git clone -b release`, whatever the repository's default branch is.
When no branch can be read from an existing folder, `BRANCH` defaults to `release`.

## Why

- New installs cloned the default branch, so every volunteer machine followed `main`, the development
  branch. A fresh install should be a release, not a development build.
- Naming the branch means a change of the repository's default branch cannot change what installers do.

## Alternatives considered

- **Clone the default branch:** what the installers did; it follows whatever `main` holds.

## Consequences

`release` must exist before installers that clone it are in use. A fresh install made before the next
release is a 4.28 client that reads `main`, and it moves to `release` at that release.

## Explained in

[SECURITY.md](../../../SECURITY.md) and [docs/guides/release-signing.md](../../guides/release-signing.md)
(step 4).

## Code

- [install.sh:133-148](../../../install.sh#L133-L148) (`git clone -b release`).
- [install.bat:88-90](../../../install.bat#L88-L90) (`git clone -b release`).
