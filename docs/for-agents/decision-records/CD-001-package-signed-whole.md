# CD-001: the package is signed and installed whole

- **Status:** proposed
- **Grounding:** stated (the change's discussion; `docs/CHANGELOG.md`)
- **Open question:** Q016

## Decision

Every client module lives in the `crowdgpt/client/` package. The signed manifest lists every file of
it (`file <path>: <sha256>` lines) and the folder itself (`root: crowdgpt/client/`), and the package is
installed all at once by the update. No module is downloaded the first time a feature needs it.

## Context

Before, the client was one `client.py` plus helper files kept in the repository root:
`crowd_sparse.py` (the delta codec), `crowd_dash.py` (the overview dashboard) and four `mx250_*.py`
files (the small-card path). The updater only installed `client.py` and `client.html`, so these
helpers were fetched separately, when first needed, each checked against its own manifest key
(`sha256_clientsparse`, `sha256_crowddash`, `sha256_mx250*`).

## Why

- A module fetched on first use needs the network at that moment, possibly in the middle of a round.
- Each helper needed its own manifest key and its own fetch code, and a new helper meant changing
  `client.py` and the signing script.
- What ran on a machine depended on which features had been used, so two clients of the same version
  could hold different files.
- Once the client is a package of about 150 modules, fetching them one by one on demand is not
  workable; listing them all in the manifest is.

## Alternatives considered

- **Keep fetching on first use, one key per module:** does not scale to a package, and keeps the
  mid-round network dependency.
- **Ship helpers only with installers:** existing clients update in place and would never get them.

## Consequences

- A first update downloads the whole package (150 files) once, behind the update screen.
- A module added to the package needs no listing anywhere: the next signed release lists it.
- The entrypoint of the Docker image no longer has helper files to link (see CD-006).
- Old clients that still expect `sha256_mx250*` keys can no longer fetch a missing `mx250_*.py`.

## Code

- The package fetch and install: [client.py:787-916](../../../client.py#L787-L916) (`_ensure_package`,
  `_install_package`).
- The dashboard module now imported directly: [crowdgpt/client/app/dash_glue.py:13-25](../../../crowdgpt/client/app/dash_glue.py#L13-L25).
- The manifest lines: [scripts/sign_release.py](../../../scripts/sign_release.py) (`ROOTS`, `FILES`).
- Guide: [docs/guides/release-signing.md](../../guides/release-signing.md).
