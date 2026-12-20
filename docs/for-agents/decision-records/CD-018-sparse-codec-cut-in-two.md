# CD-018: `crowd_sparse.py` is cut into `sparse` and `spk2`, and no longer pinned by the manifest

- **Status:** proposed
- **Grounding:** stated (commit messages `37c46c0` and `f260f2d`; the PR description)
- **Open question:** none

## Decision

`crowd_sparse.py` became two modules of `crowdgpt/client/transfer/`: `sparse.py` (configuration, top-k
selection, error feedback, the SK1 block) and `spk2.py` (the 2-bit SK2 container). `crowd_mtp.py` became
`training/mtp.py`. The manifest does not pin them: they are package files, signed with the rest.

## Why

- `crowd_sparse.py` was a root file pinned in the manifest and delivered as the third update file.
  `crowd_mtp.py` was a root file the updater never delivered, so an installed client had it only if
  its install did. In the package both are signed with the rest.
- Inferred: the cut follows the one-responsibility rule (commit `085fcb0`): the codec's selection
  and error feedback are one concern, the container format another. The delta writer and the tests
  import `spk2` for the SK2 names.
- An update is `client.py` and `client.html` again, and the package carries the rest ([CD-001](CD-001-package-signed-whole.md), [CD-002](CD-002-apply-update-takes-two-files.md)).

Explained in: [docs/guides/release-signing.md](../../guides/release-signing.md) ("Which files"),
[docs/repo-architecture.md](../../repo-architecture.md) ("The manifest is the list"), and
[docs/guides/autoupdate.md](../../guides/autoupdate.md).

## Code

- [transfer/sparse.py:148-178](../../../crowdgpt/client/transfer/sparse.py#L148-L178) (`ErrorFeedback`).
- [transfer/spk2.py:152-247](../../../crowdgpt/client/transfer/spk2.py#L152-L247) (`SPK2Writer`).
- [training/mtp.py](../../../crowdgpt/client/training/mtp.py) (multi-token prediction).
