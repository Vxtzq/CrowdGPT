# CD-086: a release whose package does not import is fixed by the next release

- **Status:** proposed
- **Grounding:** stated (suggested by jpmlima in the review of #256, approved by the author on 2026-12-14; the reasoning is in the docstring of `_fix_broken_package`)
- **Open question:** none

## Decision

The imports in `client.py` that follow `_ensure_package()` (the launcher bind, `webviewlib`, `torch`, the package
modules, `package_state._note_package_state()`) run inside a `try`. When one raises an `Exception` (an
`ImportError` or a `SyntaxError` at import included; `KeyboardInterrupt` and `SystemExit` pass), `_fix_broken_package`
runs, then the original exception is raised again with its traceback.

`_fix_broken_package` does something only on a release install: the files must be those a signed manifest of this version
lists (`_local_release` and `_release_matches`, as in `_must_fetch`). It reads the signed manifest with
`_fetch_remote_version` and, only if the release is strictly newer than `CLIENT_VERSION`, does what the
newer-release branch of `_install_package` does ([CD-046](CD-046-newer-release-replaces-unfinished-update.md)):
`_download_new_client`, `_apply_update(files, manifest)` (which writes the handoff), `_restart_self`. In every other case
(not newer, no network, bad signature, download or apply failure) it prints one line saying why no fix was applied and
returns, and the original exception is raised.

## Context

Before this, a release whose package failed to import on some platform could not be fixed by the next release: the
check for a newer release lives in the package (step 2 of the update guide), which runs after the import. Those machines
needed `--repair` or a reinstall, which restore the same broken files of the same release.

## Why

- `client.py` is the one file that runs while the package cannot, so the escape has to be in it, and it already holds
  everything the fix needs (manifest check, download, apply, restart).
- It cannot loop: the restart is only into a strictly newer version, and the next start imports (or, if still broken,
  looks for a version newer than that).
- A development build is never fetched, changed or stopped: no manifest of this version that matches the files means
  no fix is looked for and no network call is made. A development build is meant to hold work in progress, and its
  import error is Python's own ([CD-042](CD-042-package-checked-from-disk-before-import.md)).
- `--no-update` and `CROWDGPT_NO_UPDATE=1` are respected, because a launcher or container that sets them manages the
  files. The update policy (off / ask / auto) is not read: it is kept by the package that cannot be imported, and, as in
  CD-046, a client that cannot start is not an update to ask about. The new files are checked against the signed
  manifest exactly as the updater checks them.

## Alternatives considered

- **Leave it to `--repair` and a reinstall:** the earlier state; both put the same broken files back.
- **Move the update check out of the package:** a larger change to `client.py`, which the restructure set out to keep small.
- **Honour the update policy:** the client would stay down until the user answered, with no window to answer in.

## Consequences

A client with the policy `off` or `ask` can move to a newer release when its own package does not import. A broken
release is fixed only when a newer one is signed. Without a network the original error is shown, as before.

## Explained in

[docs/guides/autoupdate.md](../../guides/autoupdate.md) (step 8) and [docs/CHANGELOG.md](../../CHANGELOG.md).

## Code

- [client.py:1035-1066](../../../client.py#L1035-L1066) (`_fix_broken_package`).
- [client.py:1075-1107](../../../client.py#L1075-L1107) (the imports in a `try`, the handler).
- Tests: [tests/test_client/test_broken_package.py](../../../tests/test_client/test_broken_package.py).
