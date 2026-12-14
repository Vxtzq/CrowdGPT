# CD-073: `--repair` is answered before the package is imported, and handles newer, older and unlisted files

- **Status:** proposed
- **Grounding:** stated (commit `23b3a19`; the comment on the `--repair` line and the docstrings of `_repair`, `_repair_cli`)
- **Open question:** none

## Decision

`client.py` handles `--repair` before it imports the package: plain lines on the terminal, exit
status 0 or non-zero with the reason, no training. A file in a root folder that the release does not
list is removed if it is still a previous release's file (same hash), and otherwise set aside as
`<name>.bak`. A newer signed release is installed instead, and the repair says so. An older,
unreadable, or package-less release changes nothing and gives the reason.

## Why

- The comment on the call says it: the package "may be too damaged to import", so repair code that
  lived inside the package could not run.
- A repair that copied blindly could leave stray files, install an older release over a newer client,
  or act on a manifest it could not read. Each case now refuses or reports.
- With a newer release, the files of this version are no longer the release, so repairing means
  installing the newer one. Its `client.py` then runs in a child process to restore its own package files.
- A file the release does not list, other than a previous release's own, is someone's work or a
  stray file; setting it aside keeps it.

Explained in: [docs/guides/repair-mode.md](../../guides/repair-mode.md), "From the command line",
"Which release is it?" and "Write the files, keeping copies".

## Code

- [client.py:1016-1033](../../../client.py#L1016-L1033) (`_repair_cli`).
- [client.py:1112-1113](../../../client.py#L1112-L1113) (the call, before `_ensure_package`).
- [client.py:984-995](../../../client.py#L984-L995) (the newer, older and no-package cases in `_repair`).
- [client.py:929-939](../../../client.py#L929-L939) (unlisted files removed or set aside as `.bak`, in `_install_package`).
