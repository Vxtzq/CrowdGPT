# CD-013: `client.py` stays small: trust root, package check, update screen and repair

- **Status:** proposed
- **Grounding:** stated (commit message `0819910`; `docs/repo-architecture.md`)
- **Open question:** none

## Decision

`client.py` (about 1,000 lines) keeps the version, the signature check of the manifest, the self-update,
`_ensure_package`, the update screen and `--repair`. It then imports every module of the package under
its own name and calls `cli.main()`. Everything that can wait until the package is imported lives in the
package.

## Why

- An installed client can only update `client.py` and `client.html` (it cannot deliver a folder), so
  `client.py` is the one file a client is guaranteed to receive.
- What must run while the package is missing or cannot be imported has to be in `client.py`: the package
  check and download, the screen shown meanwhile, and the repair.

Explained in: [docs/repo-architecture.md](../../repo-architecture.md), "`client.py` is deliberately small",
and [docs/guides/autoupdate.md](../../guides/autoupdate.md), step 8. Related: [CD-001](CD-001-package-signed-whole.md) (the package is
signed whole), [CD-002](CD-002-apply-update-takes-two-files.md) (`_apply_update`), [CD-003](CD-003-update-screen-waits-for-its-port.md) to [CD-005](CD-005-web-tab-reloads-on-new-process.md) (the update screen).

## Code

- [client.py:814-850](../../../client.py#L814-L850) (`_ensure_package`).
- [client.py:959-1014](../../../client.py#L959-L1014) (`_repair`).
- [client.py:1096-1101](../../../client.py#L1096-L1101) (the imports, one line per area).
- [client.py:1112-1113](../../../client.py#L1112-L1113) (`cli.main()`).
