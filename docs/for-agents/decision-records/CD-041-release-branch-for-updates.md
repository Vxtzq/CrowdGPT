# CD-041: clients read the `release` branch, never `main`

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; commit `b6ea79b`; `docs/guides/autoupdate.md`, "Decisions")
- **Open question:** none

## Decision

`VERSION_URL`, `CLIENT_URL`, `HTML_URL` and the new `PACKAGE_URL` all point at the `release` branch of
the repository. `release` receives only signed release commits, so every file a client downloads
from its tip is the one the signed manifest there describes. `main` is the development branch and
clients never read it.

## Why

- Before, the client read `main`, where pull requests also land: whatever merged there could reach
  volunteers' machines, and releases and development were one branch.
- On `release` every commit carries the files and the manifest together, so the files always match
  their manifest.
- The maintainer chose this branch model: pull requests target `main`, a release is signed on `main`
  and pushed with `git push --atomic origin main main:release`.

## Alternatives considered

- **A version tag per release:** considered, not chosen.
- **A commit id in the signed manifest, so clients download from that commit:** built in commit
  `af3faa4`, reverted in `19e3334` (then `main` held releases and `dev` the work), and replaced by
  the `release` branch in `b6ea79b`.

## Consequences

- Clients up to 4.26 still read `main`. They update only while `main`'s manifest, `client.py` and
  `client.html` are the release's, so changes to those three are held off for a while after a release.
- A change pushed to `release` without a new signature breaks updating clients (see the guide).

## Explained in

[docs/guides/autoupdate.md](../../guides/autoupdate.md) ("Decisions", step 1) and
[docs/guides/release-signing.md](../../guides/release-signing.md) (step 4, the two branches).

## Code

- [client.py:146-149](../../../client.py#L146-L149) (`VERSION_URL`, `CLIENT_URL`, `HTML_URL`).
- [client.py:210-211](../../../client.py#L210-L211) (`PACKAGE`, `PACKAGE_URL`).
