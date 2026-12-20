# CD-063: CI checks the release signature only on `release`

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; the comment in `.github/workflows/checks.yml`)
- **Open question:** none

## Decision

The step "Release signature matches client files" runs `scripts/sign_release.py verify` for pushes and
manual runs on `release`, and for pull requests whose base is `release`. It never runs in a fork. On
`main`, and on pull requests that target it, nothing is checked.

## Why

- The check ran on every push and manual run outside forks. With `main` holding unreleased work, it
  would fail on every push there.
- On `main` a mismatch is expected until the next release is signed, and `release` is where it matters:
  every commit on it is a signed release.
- A fork cannot sign a release, so every pushed branch of one that touches the client would fail.

## Alternatives considered

- **Check every push, as before:** fails on `main` whenever work is unreleased.

## Consequences

CI does not report a mismatch on `main`. It is checked when the release is signed (the script runs
`verify` on what it wrote) and on `release`.

## Explained in

[docs/guides/release-signing.md](../../guides/release-signing.md) (step 3) and
[SECURITY.md](../../../SECURITY.md).

## Code

- [.github/workflows/checks.yml:69-81](../../../.github/workflows/checks.yml#L69-L81) ("Release signature matches client files").
