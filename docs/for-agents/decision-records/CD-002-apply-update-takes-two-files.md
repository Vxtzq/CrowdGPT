# CD-002: `_apply_update` needs `client.py` and `client.html`, and ignores anything after them

- **Status:** proposed
- **Grounding:** not established
- **Open question:** Q017

## Decision

`_apply_update(new_files)` refuses anything that is not a tuple of at least two strings, then writes
the first two as `client.py` and `client.html` (whole or not at all, keeping a backup) and ignores any
further item.

## Context

On `main`, `_apply_update` accepted two or three files: the third was `crowd_sparse.py`, which the
manifest pinned. With the package (CD-001) the update installs the package separately, so only two
files go through this function. The change that made it so is commit `eb3d57b` ("update takes two or
more files").

## Why

The refusal of fewer than two files is clear: a partial update must not replace `client.py` without
`client.html`. The reason for accepting and ignoring a third item, rather than refusing it, is not
established. The function is only called by this client's own code
([client.py:389](../../../client.py#L389), [client.py:848](../../../client.py#L848),
[client.py:971](../../../client.py#L971)), and an older release never calls the new function (it
runs its own copy), so compatibility with old releases does not explain it.

To find out: whether any caller still builds a three-item tuple (for example from an older download
helper), and if none does, whether the function should refuse anything but exactly two files.

## Alternatives considered

- **Exactly two files, refuse a third:** stricter; safe if no caller passes three.
- **Keep accepting three and write the third:** what `main` did; no longer has a third file to write.

## Consequences

A caller that passes extra items gets no error and no warning; those items are dropped.

## Code

- [client.py:331-372](../../../client.py#L331-L372) (`_apply_update`).
