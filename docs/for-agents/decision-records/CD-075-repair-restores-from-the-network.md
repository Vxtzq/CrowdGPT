# CD-075: `--repair` restores differing files from the signed release read on the network

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; commit `23b3a19`; the comments above `_repair`)
- **Open question:** none

## Decision

`python client.py --repair` reads the signed manifest from the network, downloads only the files that
differ or are missing (`client.py`, `client.html` and the package), checks every hash before writing
anything, and keeps each replaced file as `<name>.bak`. A failed download is retried with the same
pauses as an update. Outside an update this is the only code that replaces a differing file, and it
runs only when the user asks.

## Why

- Short of reinstalling, an install damaged without anyone editing it (antivirus, sync or backup tool,
  disk error, `git pull` in the install folder) could not be put back to the signed release. Such an
  install is in dev mode, and dev mode never repairs or auto-updates.
- The hashes come from the manifest read at that moment, never from the copy kept on disk, which may be
  the damaged part.
- Nothing repairs itself: an edited checkout keeps running untouched until someone asks.

Explained in: [docs/guides/repair-mode.md](../../guides/repair-mode.md), "When to use it", steps 5a and 7.

## Code

- [client.py:959-1014](../../../client.py#L959-L1014) (`_repair`).
- [client.py:865-946](../../../client.py#L865-L946) (`_install_package`, with `backup=True`).
- [crowdgpt/client/app/arguments.py:47-48](../../../crowdgpt/client/app/arguments.py#L47-L48) (the `--repair` option).
