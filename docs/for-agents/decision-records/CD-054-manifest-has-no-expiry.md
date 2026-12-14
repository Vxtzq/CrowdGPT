# CD-054: the manifest has no `expires` date

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; the comment in `_fetch_remote_version`; commit `3a4b346`)
- **Open question:** none

## Decision

`scripts/sign_release.py` no longer writes an `expires:` line, and `--expires-days` and `--no-expiry`
are gone. The client does not read the line, and `--doctor` does not report it. Older manifests that
carry it still verify.

## Why

- A manifest past its date was refused. A date would stop updates, first installs and `--repair`
  whenever no release is signed for a while.
- An old release cannot be installed anyway: only a newer version is installed, so version numbers
  that only go up already protect against replaying an old signed release.

## Alternatives considered

- **Keep reading the date:** the previous behaviour, with the stop described above.

## Consequences

Nothing in the manifest ages out. Protection against an old signed manifest rests on the version
check alone.

## Explained in

[docs/guides/release-signing.md](../../guides/release-signing.md) ("What a release is", the `expires` row).

## Code

- [client.py:283-312](../../../client.py#L283-L312) (`_fetch_remote_version`, the comment on `expires`).
- [crowdgpt/client/app/doctor_probes.py:55-84](../../../crowdgpt/client/app/doctor_probes.py#L55-L84) (`_doctor_update_probe`).
- [crowdgpt/client/app/doctor_report.py:150-168](../../../crowdgpt/client/app/doctor_report.py#L150-L168) (the "Updates" lines of `--doctor`).
