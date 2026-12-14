# CD-046: a newer release found while finishing an update replaces this `client.py`

- **Status:** proposed
- **Grounding:** stated (the comment in `_install_package`; commit `72a282a`)
- **Open question:** none

## Decision

When `_install_package` reads a signed manifest whose version is newer than this `client.py`, it does
not fetch this version's package. It downloads that release's `client.py` and `client.html` with
`_download_new_client`, installs them with `_apply_update`, and restarts. The newer `client.py` then
fetches its own package. This path does not consult the update policy.

## Why

- If a release is published before a client has fetched its package, the files of the client's version
  are no longer served on `release`, so the fetch could never succeed. Before, such a client refused
  to start for ever.
- The client cannot start without its package, so asking the policy ("off", "ask") would leave it
  stuck; the new files are checked against the signed manifest exactly as the updater would.

## Alternatives considered

- **Refuse and wait for a repair by hand:** the previous behaviour, with a machine down until then.

## Consequences

A client with the policy `off` or `ask` can still move to a newer release in this one case. A dev
build never gets here, because it is never fetched.

## Explained in

[docs/guides/autoupdate.md](../../guides/autoupdate.md) (step 10) and [docs/CHANGELOG.md](../../CHANGELOG.md).

## Code

- [client.py:872-882](../../../client.py#L872-L882) (`_install_package`, the newer-release branch).
- [client.py:331-345](../../../client.py#L331-L345) (`_download_new_client`).
