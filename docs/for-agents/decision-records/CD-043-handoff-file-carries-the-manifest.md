# CD-043: the updater leaves the signed manifest as a handoff file for the new `client.py`

- **Status:** proposed
- **Grounding:** stated (the comment on `PENDING_FILE`; `docs/guides/autoupdate.md`)
- **Open question:** none

## Decision

After `_apply_update` has written `client.py` and `client.html`, it saves the signed manifest it
installed from, with its signature, as `crowdgpt/release-pending.txt`. The new `client.py` trusts that
file only if its signature verifies and its version is its own. When the package is complete,
`_save_release` writes the manifest as `crowdgpt/release.txt`, after every other file, and then
deletes the handoff.

## Why

- The old updater left no record of which release it had installed, so a new `client.py` could not
  tell an update to finish from a stale or edited copy.
- With the handoff it knows it is a release. A signed release online that looks older, such as a stale
  cached copy, is waited out and not taken for a development build.
- `release.txt` is written last so that an interrupted run leaves no record of a finished install, and
  the next start repeats the check and downloads only the files that still differ.

## Alternatives considered

- **A version number inside the package:** dropped. The signed manifest is the only record of which
  release the files are.

## Consequences

If `release.txt` cannot be written, the client still starts and the next start reads the signed
release again.

The first update from a single-file client has no handoff, because its updater is the old code. A
missing `crowdgpt/client/` folder therefore also counts as an update to finish (`_must_fetch`,
[client.py:863](../../../client.py#L863)).

## Explained in

[docs/guides/autoupdate.md](../../guides/autoupdate.md) (steps 6, 8 and 12).

## Code

- [client.py:349-401](../../../client.py#L349-L401) (`_apply_update`, the call of `_keep_manifest`).
- [client.py:439-445](../../../client.py#L439-L445) (`RELEASE_FILE`, `PENDING_FILE`).
- [client.py:470-486](../../../client.py#L470-L486) (`_keep_manifest`).
- [client.py:488-504](../../../client.py#L488-L504) (`_save_release`).
