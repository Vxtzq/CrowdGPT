
<img src="https://raw.githubusercontent.com/Vxtzq/CrowdGPT/refs/heads/main/docs/diagram.jpeg" alt="The CrowdGPT architecture"/>


# System architecture
The CrowdGPT framework is Split into two parts:

- The server
- The client

The server exposes a simple api that allows any compatible client (having a GUI or not) to contribute

## Server architecture
The server acts as a centralized coordinator that assembles all the clients contributions, and merge these on the main model.

## Client architecture
The client is a simple pytorch training loop wrapper that trains the main model on provided data. It then bring back its updates on the main model to the server, which saves these updates after further verification.

The client trains for 1 hour, then sends back the trained model to the server as a weight delta.

**The client is therefore 100% auditable, opensource, and safe to use** (no arbitrary code coming from server is ever executed)

## Repository layout
| Path | What it holds |
|---|---|
| `client.py`, `client.html` | The client's entry point and its dashboard page. Installed clients fetch these two by name when they update, so they stay in the root. |
| `crowdgpt/client/` | The client's code (see below). |
| `crowdgpt/hivemind/` | HiveMind integration: protocol bridge and the held-out loss check. |
| `crowdgpt/ng/` | The next-generation protocol: records, round certificates, evaluation, DiLoCo and EGGROLL prototypes. |
| `crowdgpt/research/` | Modules that are tested but not wired into the client (DiLoCo round loop, LLM-JEPA loss). |
| `installer.py`, `uninstall.py`, `install.sh`, `install.bat` | Installation. They stay in the root: the install commands and the launchers of existing installs point at them. |
| `scripts/` | Maintainer and operator tools: release signing, benchmarks, evaluation services. |
| `experiments/`, `research/` | One-off experiment scripts and the write-ups of their results. |
| `tests/` | Tests, in folders that mirror what they test: `test_client/<area>/`, `test_hivemind/`, `test_ng/`, `test_research/`, `test_scripts/`, `test_install/`, `test_docker/`, `test_site/`. `tests/support/` holds the shared helpers; test modules import from it, never from each other. |
| `docs/`, `docker/` | The public site and documentation, container files. |

`pyproject.toml` and `uv.lock` describe the project for working from a checkout with
[uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra cpu                 # or --extra cuda / --extra rocm; add --extra web, --extra gui
uv run crowdgpt --headless --anon   # same arguments as `python client.py`
uv run pytest                       # or: uv run python -m unittest discover -s tests
```

Volunteers are not installed that way: the installer builds an environment from `requirements*.txt`
and the client updates itself in place.

## Client code layout
`client.py` is the entry point: the file the installer and the updater fetch by name. It keeps the
release version, the signed-manifest check and the self-update, and it checks the
`crowdgpt/client/` package next to it against the signed release before importing it. Everything
else is in that package, laid out as `<area>/<module>.py`:

| Area | Modules |
|---|---|
| `core/` | `config` (hyperparameters, tunables), `errors`, `storage` (`checkpoints/`, session, device id), `filelog`, `telemetry` (timing, tokens per second), `launcher` (access to what `client.py` keeps) |
| `device/` | `hardware` (backends, GPU selection and pinning), `placement` (memory budget, batch size, which layers fit on the GPU), `autopause` |
| `model/` | `attention` (rotary positions, kernels, grouped-query attention), `transformer` (blocks, engram memory, `SotaGPT`), `tokenizer` |
| `transfer/` | `network` (coordinator API), `dataset` (token shards), `weights` (base-weight download and cache), `deltas` (delta containers), `sparse` (sparse codec), `upload` |
| `training/` | `rounds` (one round end to end), `train` (one step: loss, OOM ladder), `optim`, `multigpu`, `mtp` (multi-token prediction) |
| `training/paradigms/` | `registry` (the `CROWDGPT_PARADIGM` switch), `solo`, `mosaic`, `relora`, `dust` |
| `training/lowmem/mx250/` | Low-memory path for 2 GiB cards: `tiled` attention, streamed `head`, memory `budget`, `engram_pages` |
| `app/` | `cli` (arguments, runners, `main()`), `tui`, `gui`, `web` (FastAPI web UI), `jsapi` (the API the dashboard calls), `webpage`, `icons`, `doctor`, `update_policy`, `webviewlib` |

The modules split out of `client.py` import each other in one direction only;
`tests/test_client/test_package.py` enforces the order. `client.<name>` still resolves names that live
in the package, so tools and tests that `import client` keep working.

## Website
The public site is `docs/`: GitHub Pages publishes this repository's `main`
branch from `/docs`. It is the only copy of the site. `docs/index.html` is the
landing page and `docs/status.html` is the network status page the navigation
links to.

There used to be a second copy under `website/`. Pages never served it, so a
change made only there passed CI and merged without ever appearing on the site —
which is exactly what happened to the status page. That directory was removed
rather than kept in step by hand; if a second copy is ever reintroduced, the
Pages source has to change with it.
