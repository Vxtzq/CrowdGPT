# CD-086: a release whose package does not import is fixed by the next release

- **Status:** proposed
- **Grounding:** stated (suggested by jpmlima in the review of #256, approved by the author on 2026-12-14; the reasoning is in the docstring of `_fix_broken_package`)
- **Open question:** none

## Decision

The imports in `client.py` that follow `_ensure_package()` (the launcher bind, `webviewlib`, `torch`, the package
modules, `package_state._note_package_state()`) run inside a `try`. When one raises an `Exception` (an
`ImportError` or a `SyntaxError` at import included; `KeyboardInterrupt` and `SystemExit` pass) and `client.py` is the
entry point (`__name__ == "__main__"`, not a script or test that loads the file), `_fix_broken_package` runs, then the
original exception is raised again with its traceback.

`_fix_broken_package` looks for a fix only when all of these hold, and uses the network only after they do:

1. The error is a fault of the package of this install (`_fault_in_package`), by three rules in this order:
   (a) an `ImportError` (`ModuleNotFoundError` included) whose `name` is set and is not a `crowdgpt` module is the
   machine's: a library that is missing or does not load (torch, pywebview, a graphics library), whoever imports it,
   including a package module that does `import somelib`; (b) an `ImportError` naming a `crowdgpt` module, or a
   `SyntaxError` in a file of `crowdgpt/`, is the package's; (c) anything else is the package's when any frame of its
   traceback is in a file of `crowdgpt/`, i.e. package code was running, even if the last frame is a library's (a
   missing attribute of a library, a bad `re.compile`). Frames of `client.py` and libraries alone (an `OSError`
   from `import torch` in `client.py`) are not.
2. This is a release install (`_is_release_install`): `client.py`, `client.html` and every package file are those of a
   signed manifest of this version, with nothing else in its root folders. It is the judgement of `package_state`
   ("release"), made without the package. A development build, with any one of those files edited, is never
   fetched, changed or stopped, and no network call is made.
3. Updates are not turned off (`_updates_turned_off`): `--no-update`, `CROWDGPT_NO_UPDATE=1`, an off value
   (`a`, `off`, `never`, `no`, `0`) in `CROWDGPT_UPDATE_POLICY`, or, if that is not set to a known value, in
   `checkpoints/update_policy.json`. `ask` and `auto` do not stop it.

It then reads the signed manifest with `_fetch_remote_version` and, only if the release is strictly newer than
`CLIENT_VERSION`, does what the newer-release branch of `_install_package` does
([CD-046](CD-046-newer-release-replaces-unfinished-update.md)): `_download_new_client`,
`_apply_update(files, manifest)` (which writes the handoff), `_restart_self`. In every other case (not newer, no
network, bad signature, download or apply failure) it prints one line saying why no fix was applied and returns, and
the original exception is raised.

## Context

Before this, a release whose package failed to import on some platform could not be fixed by the next release: the
check for a newer release lives in the package (step 2 of the update guide), which runs after the import. Those machines
needed `--repair` or a reinstall, which restore the same broken files of the same release.

## Why

- `client.py` is the one file that runs while the package cannot, so the escape has to be in it, and it already holds
  everything the fix needs (manifest check, download, apply, restart).
- It cannot loop: the restart is only into a strictly newer version, and the next start imports (or, if still broken,
  looks for a version newer than that).
- A development build is never fetched, changed or stopped: client.py, client.html and the package files must all
  match a signed manifest of this version, so a checkout whose `client.py` import list was edited is left alone. A
  development build is meant to hold work in progress, and its import error is Python's own
  ([CD-042](CD-042-package-checked-from-disk-before-import.md)).
- Only the package's own faults are looked into: a broken torch, a missing graphics library or a third-party module that
  the package imports and the machine lacks is the machine's, and updating against the user's policy for it would
  change files for nothing. The last frame is not enough to tell: importlib's frames are hidden, so a failed
  `import somelib` looks like the package's line, and a library that raises when the package calls it looks like the
  library's, so rule (a) goes first and rule (c) looks at every frame.
- An explicit "off" wins, wherever it is set: the command line, the environment or the saved choice. The saved choice is
  a plain JSON file, so it can be read without the package. "ask" does not stop the fix: as in CD-046, a client that
  cannot start is not an update to ask about, and there is no window to ask in. The new files are checked against the
  signed manifest exactly as the updater checks them.
- Only as the entry point: `crowdgpt/ng/loss_gate.load_client_module` and `scripts/reproduce_eval.py` load `client.py`
  as a library, and must not install a release.

## Alternatives considered

- **Leave it to `--repair` and a reinstall:** the earlier state; both put the same broken files back.
- **Move the update check out of the package:** a larger change to `client.py`, which the restructure set out to keep small.
- **Honour `ask` as well:** the client would stay down until the user answered, with no window to answer in.

## Consequences

A client with the policy `ask` (not `off`) can move to a newer release when its own package does not import. A broken
release is fixed only when a newer one is signed. Without a network the original error is shown, as before.

One package fault is left alone on purpose: package code doing `from torch import new_api` on a torch that lacks it
raises an `ImportError` named `torch`, which rule (a) counts as the machine's, while `torch.new_api` (an
`AttributeError` raised with a package frame) counts as the package's. The miss keeps the old behaviour (the error is
shown, nothing is fetched). Telling them apart would need `ImportError.name_from` (Python 3.12 and later) and was not
worth a fourth rule. Rule (c) would also count a library's runtime failure while package code runs at import, such
as a CUDA driver error; no package module touches the GPU or starts a thread at import today.

## Explained in

[docs/guides/autoupdate.md](../../guides/autoupdate.md) (step 8) and [docs/CHANGELOG.md](../../CHANGELOG.md).

## Code

- [client.py:1035-1043](../../../client.py#L1035-L1043) (`_is_release_install`), [client.py:1045-1065](../../../client.py#L1045-L1065) (`_fault_in_package`), [client.py:1067-1078](../../../client.py#L1067-L1078) (`_updates_turned_off`).
- [client.py:1080-1111](../../../client.py#L1080-L1111) (`_fix_broken_package`).
- [client.py:1119-1152](../../../client.py#L1119-L1152) (the imports in a `try`, the handler).
- Tests: [tests/test_client/test_broken_package.py](../../../tests/test_client/test_broken_package.py).
