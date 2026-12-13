# CD-057: a file added in a root folder makes a development build

- **Status:** proposed
- **Grounding:** stated (commit `33627ac`; `docs/guides/release-signing.md`, "What a root is for")
- **Open question:** none

## Decision

A start counts as a release only if every listed file has its hash and the manifest's `root:` folders
hold no unlisted file. An added file, like an edited or missing one, makes it a development build.
Outside the root folders a file the manifest does not list is ignored.

## Why

- Only files the manifest names were compared, so an extra file dropped into the package folder was not
  noticed, and a module added to `crowdgpt/client/` would have gone unnoticed.
- Scanning everything next to `client.py` instead would count checkpoints and data, so every install
  would be a development build. A root folder settles the question for one place.

## Alternatives considered

- **Compare only the listed files:** misses added files.
- **Scan the whole install folder:** every install would count as a development build.

## Consequences

An update removes a dropped file only if the previous release had it with that hash, and `--repair`
sets an unlisted file in a root folder aside as `<name>.bak`.

## Explained in

[docs/guides/release-signing.md](../../guides/release-signing.md) ("What a root is for") and
[docs/guides/autoupdate.md](../../guides/autoupdate.md) (step 1).

## Code

- [client.py:787-790](../../../client.py#L787-L790) (`_release_matches`).
- [client.py:229-235](../../../client.py#L229-L235) (`_signed_files_on_disk`).
- [crowdgpt/client/core/package_state.py:21-30](../../../crowdgpt/client/core/package_state.py#L21-L30) (`_package_state`).
