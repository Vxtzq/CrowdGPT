# CD-068: `--doctor` reports the package state from the start-up check

- **Status:** proposed
- **Grounding:** stated (commit `23b3a19`; `docs/guides/dev-mode.md`)
- **Open question:** none

## Decision

`--doctor` shows a `Client / package` line read from the state found at start, without the network:
`ok` for a release, a warning in dev mode naming up to ten differing files and `python client.py
--repair`, and `info` when no signed manifest of this version is on disk.

## Why

- Before, `--doctor` compared only `client.py` and `client.html` with the remote manifest, so it could
  not say that package files differ or point to the way back.
- Reading the state found at start keeps the check local: no network, and the same answer the
  dashboard gives.

Explained in: [docs/guides/dev-mode.md](../../guides/dev-mode.md), "`--doctor` shows a warning".

## Code

- [crowdgpt/client/app/doctor_probes.py:30-32](../../../crowdgpt/client/app/doctor_probes.py#L30-L32) (`_doctor_package_probe`).
- [crowdgpt/client/app/doctor_report.py:23-35](../../../crowdgpt/client/app/doctor_report.py#L23-L35) (the line it adds).
