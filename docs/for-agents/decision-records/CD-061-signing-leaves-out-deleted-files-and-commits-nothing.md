# CD-061: signing leaves deleted files out of the manifest and commits nothing

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; commits `19e3334` and `b6ea79b`; the closing line of `cmd_release`)
- **Open question:** none

## Decision

A release file that `HEAD` has and the working tree lacks (deleted or renamed away) is left out of the
manifest, with a note to commit its removal with the release. `scripts/sign_release.py release` writes
the manifest and its signature and makes no commit. It prints
`git push --atomic origin main main:release`, so that `release` never lags behind `main`'s release
commit.

## Why

- A release file deleted or renamed since `HEAD` is part of the release: it is left out of the
  manifest, and its removal is committed with the rest (the docstring of `scripts/sign_release.py`).
  The old closing line told the operator to commit and push to the default branch.
- Inferred: if the removal were not committed, `release` would keep a file in a root folder that the
  manifest does not list, so every checkout of it would be a development build
  ([docs/guides/release-signing.md](../../guides/release-signing.md), step 4, "A file added in a
  root folder").
- The files and the manifest are committed together by the signer on `main`, so `release` only ever
  receives a commit that carries both, and never holds the files without the manifest or the
  reverse. The script made commits only for the signed-commit download (`af3faa4`); with that
  mechanism reverted in `19e3334`, it writes and signs and the signer commits.
- With two separate pushes, an old client that checks in between installs the new `client.py` from
  `main` and then reads `release`, which still describes the old version; it retries for about 9
  minutes and does not start until `release` is pushed.

## Alternatives considered

- **The script makes the commits itself:** built in `af3faa4` (two commits, for the signed-commit
  download), then reverted in `19e3334` with the commit id in the manifest.

## Consequences

The signer must run the `git add -A ... && git commit` step by hand so that deletions are included, and
must push with `--atomic`.

## Explained in

[docs/guides/release-signing.md](../../guides/release-signing.md) (steps 2 and 4) and
[docs/guides/autoupdate.md](../../guides/autoupdate.md) (step 1).

## Code

- [scripts/sign_release.py:89-94](../../../scripts/sign_release.py#L89-L94) (`_deleted_release_files`).
- [scripts/sign_release.py:156-190](../../../scripts/sign_release.py#L156-L190) (`cmd_release`: the note on removed files and the closing push line).
