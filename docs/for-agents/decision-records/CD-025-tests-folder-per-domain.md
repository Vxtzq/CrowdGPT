# CD-025: other tests get a folder per domain, named `test_<domain>`

- **Status:** proposed
- **Grounding:** stated (commit message `439b733`; `docs/repo-architecture.md`)
- **Open question:** none

## Decision

Tests outside the client are in `test_ng`, `test_hivemind`, `test_research`, `test_scripts`,
`test_install`, `test_docker`, `test_site` and `test_e2e`. The top-level folders keep a `test_` prefix.

## Why

- Tests for `ng`, research code, the public site and the installers were mixed with client tests under
  similar names (`test_ng_*`, `test_crowd_*`).
- A package `tests/client/` would shadow `client.py`, and `tests/crowdgpt/` the real package, once
  `tests/` is on the import path. `python -m unittest discover -s tests` puts it there.

Explained in: [docs/repo-architecture.md](../../repo-architecture.md), the `tests/` section.

## Code

- [tests/test_ng/test_diloco.py](../../../tests/test_ng/test_diloco.py), [tests/test_research/test_jepa.py](../../../tests/test_research/test_jepa.py), [tests/test_site/test_loss_label.py](../../../tests/test_site/test_loss_label.py), [tests/test_install/test_installer_icon.py](../../../tests/test_install/test_installer_icon.py).
