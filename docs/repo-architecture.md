# Repository architecture

Where things are in this repository, why they are there, and where new code goes. For what the
system does (server, client, rounds), see [ARCHITECTURE.md](ARCHITECTURE.md).

## At a glance

```
client.py  client.html          the client's entry point and its dashboard page
crowdgpt/                       everything importable
  client/                       the volunteer client
    core/  device/  model/  transfer/  training/  app/
  hivemind/                     HiveMind integration
  ng/                           next-generation protocol and evaluation
  research/                     tested, but not wired into the client
scripts/                        maintainer and operator tools
tests/                          tests, laid out like the code
docker/                         Dockerfile, compose files, entrypoint, run.sh
docs/                           the public site and the documentation
experiments/  research/         one-off experiment scripts and their write-ups
installer.py  uninstall.py  install.sh  install.bat      installation
pyproject.toml  uv.lock  requirements*.txt               dependencies
```

Code is placed as `crowdgpt/<domain>/<area>/<module>.py`: the domain is who it is for (`client`,
`hivemind`, `ng`, `research`), the area is what it is responsible for, the module is one concern.

## What stays in the root, and why

| File | Why it is in the root |
|---|---|
| `client.py` | The entry point. Installed clients download it by this exact path when they update, and launchers run it by name. |
| `client.html` | The dashboard page; downloaded next to `client.py` by the same updater. |
| `installer.py`, `uninstall.py`, `install.sh`, `install.bat`, `detect_amd_gpu.ps1` | The documented install commands and the launchers of existing installs point at them. |
| `requirements*.txt` | Read by the installer and the Docker image, one file per PyTorch build. |
| `pyproject.toml`, `uv.lock` | Project metadata for working from a checkout with uv. |

Everything else that used to be a root-level Python file is now under `crowdgpt/` or `scripts/`.

## `client.py` and `crowdgpt/client/`

`client.py` is deliberately small. It keeps three things, because it is the one file an
already-installed client is guaranteed to receive:

1. **The trust root**: the release version, the public keys, the Ed25519 check of the signed
   manifest (`docs/version.txt` + `.sig`) and the self-update of `client.py` and `client.html`.
2. **The package check** (`_ensure_package`): before importing anything, it compares the version in
   `crowdgpt/client/__init__.py` with its own. If the package is missing or older, it downloads the
   files the signed manifest pins and verifies each hash before writing any of them.
3. **Compatibility**: `client.<name>` still resolves names that live in the package (reading,
   assigning and `mock.patch`), so tools and tests that `import client` keep working.

The code is in `crowdgpt/client/`:

| Area | Modules |
|---|---|
| `core/` | `config` (hyperparameters, tunables), `errors`, `storage` (`checkpoints/`, session, device id), `filelog`, `telemetry` (timing, tokens per second), `launcher` (access to what `client.py` keeps) |
| `device/` | `hardware` (backends, GPU selection and pinning), `placement` (memory budget, batch size, which layers fit on the GPU), `backend_setup` (prepare the backend before a round), `autopause` |
| `model/` | `rotary` (position tables), `kernels` (attention kernels and the per-device choice), `attention` (grouped-query attention), `swiglu`, `transformer_block`, `engram` (hashed bigram memory), `param_layout` (the server's flat parameter layout), `compiling` (`torch.compile` of resident blocks), `transformer` (`SotaGPT`: embedding, block runner, final norm), `tokenizer` |
| `transfer/` | `network` (coordinator API), `dataset` (token shards), `weights` (base-weight download and cache), `dense_delta`, `sparse_delta`, `engram_delta`, `ngd1` (delta containers), `sparse` (sparse codec), `upload` |
| `training/` | `rounds` (one round end to end, with the accumulation loop), `task_meta` and `learning_rate` (what the coordinator sets for a task), `model_build`, `cross_entropy` (forward and chunked loss), `trainstep` (backward with the out-of-memory ladder), `multigpu` |
| `training/` (optimizer step) | `adamw` (builds the optimizers), `offload_adamw`, `engram_adam`, `gradients` (clipping, finiteness), `guard` (guarded step), `warmup`, `projection` (embedding projection) |
| `training/` (other) | `mtp` and `mtp_hook` (multi-token prediction), `paradigm_hook`, `unit_checkpoint`, `heap` |
| `training/paradigms/` | `registry` (the `CROWDGPT_PARADIGM` switch), `solo`, `mosaic`, `relora`, `dust` |
| `training/lowmem/mx250/` | Low-memory path for 2 GiB cards: `tiled` attention, streamed `head`, memory `budget`, `engram_pages` |
| `app/` | `cli` (arguments, runners, `main()`), `tui`, `gui`, `web` (FastAPI web UI), `jsapi` (the API the dashboard calls), `webpage`, `icons`, `doctor`, `update_policy`, `webviewlib` |

Each step of the model and of the training pipeline has its own module. Three steps are methods of
`SotaGPT` (token embedding, block runner, final LayerNorm) and one is the loop inside the round
function (gradient accumulation); they live with their owner, in `model/transformer.py` and
`training/rounds.py`.

Two rules hold this together, and `tests/test_client/test_package.py` enforces both:

- **One import direction.** The modules that came out of `client.py` are ordered (the order is
  `_MODULES` in `client.py`), and a module only imports modules before it. A name from another
  module is written `module.name`, never imported directly, so patching `module.name` reaches
  every caller.
- **Every file is listed.** `PACKAGE_FILES` in `client.py` names every file under
  `crowdgpt/client/`. A file missing from the list is not pinned by the signed manifest, and an
  installed client that updates would never receive it.

`crowdgpt/__main__.py` provides the `crowdgpt` command and `python -m crowdgpt`; both run
`client.py`.

## The rest of `crowdgpt/`

| Package | Contents |
|---|---|
| `hivemind/` | `bridge` (headers, delta packing, Multi-Krum helpers for the HiveMind integration), `loss_check` (held-out loss computed on a GPU and verified on CPU), `loss_check_service` (job and receipt coordinator) |
| `ng/` | `protocol` (wire objects, round certificates), `records` (round records from the coordinator's published data), `eval` (held-out evaluation with pinned data), `loss_gate`, `diloco` and `eggroll` (prototypes) |
| `research/` | `diloco` (DiLoCo round loop), `jepa` (LLM-JEPA auxiliary loss). Tested, not imported by the client. |

These are not part of what a volunteer's client downloads: only `crowdgpt/__init__.py` and
`crowdgpt/client/` are pinned in the release manifest.

## `scripts/`

Tools run by hand by maintainers and operators. None is imported by the client.

| Script | Purpose |
|---|---|
| `sign.py`, `sign_release.py` | Sign a release: hash `client.py`, `client.html` and every package file, write and sign `docs/version.txt`. See [SECURITY.md](../SECURITY.md). |
| `check_site_sync.py` | CI guard for the public site in `docs/`. |
| `bench_throughput.py`, `bench_eggroll.py`, `bench_eggroll_model.py` | Benchmarks. |
| `numerical_audit.py` | Checks the compiled model path against eager execution. |
| `build_eval_manifest.py`, `reproduce_eval.py`, `domain_eval.py` | Build and reproduce the held-out evaluation. |
| `hivemind_eval_service.py` | HiveMind evaluation service adapter. |
| `jev_moderator.py` | Moderation of the dataset review queue. |
| `rocm_client_push.py` | Push the client to a ROCm test machine. |

## `tests/`

Tests sit in folders that mirror what they test:

```
tests/
  support/                 shared helpers
  test_client/             client.py itself: package check, update files, contracts
    core/ device/ model/ transfer/ training/ app/
    training/paradigms/
  test_hivemind/  test_ng/  test_research/
  test_scripts/   test_install/  test_docker/  test_site/
```

- The top-level folders carry a `test_` prefix because a `tests/client/` package would shadow
  `client.py`, and `tests/crowdgpt/` the real package, once `tests/` is on the import path.
- **Tests never import other tests.** Anything shared lives in `tests/support/`: the client loaded
  under stubbed torch/numpy/requests (`stub_client`), the client with the real torch
  (`real_client`), small fake models, web helpers, and file helpers.
- Many tests load a private copy of `client.py` and the package from a temporary folder, to get
  fresh module state; `support/client_files.py` does the copying.

Running them:

| Command | What it does |
|---|---|
| `python -m unittest discover -s tests` | What CI runs. Works without pytest; without torch, the tests that need it are skipped. |
| `uv run pytest` | The same tests plus the function-style ones, in parallel (one worker per core). |
| `uv run pytest -n 0` | In a single process. |
| `uv run pytest tests/test_client/transfer` | One folder; a file or a single test id works too. |
| `uv run pytest --cov` | With coverage of `client.py` and `crowdgpt/`; add `--cov-report=html` for `htmlcov/`. Put paths before `--cov`. |
| `uv run pytest -n 0 --show-output` | Prints what the code under test writes, live. |

By default pytest shows only its own progress and summary. What the code under test prints goes to
a log file, deleted when the run passes and named in the summary when a test fails
(`tests/conftest.py` explains why pytest's own capture cannot be used).

## `docker/`

`Dockerfile`, the compose file and one overlay per backend (`cuda`, `cuda-noruntime`, `rocm`,
`xpu`, `cpu`, plus `rocm-prebuilt`), `docker-entrypoint.sh`, `install-deps.sh` and `run.sh`, the
wrapper that picks the overlay for the host's GPU. Usage is in [DOCKER.md](../DOCKER.md).

## Dependencies and tooling

| File | Used by |
|---|---|
| `requirements.txt`, `requirements_cuda.txt`, `requirements_rocm.txt`, `requirements_directml.txt` | The installer and the Docker image: one PyTorch build each. |
| `pyproject.toml` | uv, pytest and coverage. One extra per PyTorch build (`cpu`, `cuda`, `rocm`, `xpu`) plus `web` and `gui`; test dependencies in the `dev` group. |
| `uv.lock` | The pinned resolution for those extras. |
| `.github/workflows/checks.yml` | CI: compile every file, run the unit tests with and without torch, validate the compose files, verify the release signature on push. |
| `.github/workflows/*-images.yml` | Build and publish the container images. |

Setting up and running from a checkout is described in the README, section "Run locally through UV".

## Where new code goes

| You are adding | Put it in |
|---|---|
| Client behaviour | The matching area of `crowdgpt/client/`, and add the file to `PACKAGE_FILES` in `client.py`. |
| An alternative training method | `crowdgpt/client/training/paradigms/`, registered in `registry.py`. |
| Support for a constrained device | `crowdgpt/client/training/lowmem/<device>/`. |
| Server-side or evaluator code | `crowdgpt/ng/` or `crowdgpt/hivemind/`. |
| An idea that is not wired in yet | `crowdgpt/research/`, with tests. |
| A command-line tool for maintainers | `scripts/`. |
| A one-off experiment | `experiments/`, with its write-up in `research/`. |
| A test | The folder under `tests/` that mirrors the code; shared helpers in `tests/support/`. |

Changes to `client.py` itself should stay rare: it is the trust root, and any change to it or to
`crowdgpt/client/` needs a new signed release before installed clients will accept it.
