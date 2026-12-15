# CD-017: server-side, HiveMind and prototype code sit in `crowdgpt/ng`, `hivemind` and `research`

- **Status:** proposed
- **Grounding:** stated (commit message `37c46c0`; `docs/repo-architecture.md`)
- **Open question:** none

## Decision

Code is placed as `crowdgpt/<domain>/<area>/<module>.py`, and the domain says who it is for. `crowdgpt_ng/`
became `crowdgpt/ng/`, the `hivemind_*.py` files `crowdgpt/hivemind/`, and `crowd_diloco.py` and
`crowd_jepa.py` `crowdgpt/research/`. The research modules are tested but not imported by the client, and
only `crowdgpt/__init__.py`, `crowdgpt/__main__.py` and `crowdgpt/client/` are in the release manifest.

## Why

- The root held 23 Python files with no sign of which belonged to the client, which to the server side
  and which to nothing at all.
- A folder named `research/` says an idea is not wired in yet, and "Where new code goes" in the guide
  tells a contributor to put such an idea there, with tests.

Explained in: [docs/repo-architecture.md](../../repo-architecture.md), "The rest of `crowdgpt/`" and
"Where new code goes".

## Code

- [crowdgpt/ng/__init__.py](../../../crowdgpt/ng/__init__.py), [crowdgpt/hivemind/bridge.py](../../../crowdgpt/hivemind/bridge.py), [crowdgpt/research/diloco.py](../../../crowdgpt/research/diloco.py), [crowdgpt/research/jepa.py](../../../crowdgpt/research/jepa.py).
