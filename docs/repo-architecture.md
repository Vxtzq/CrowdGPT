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
crowdgpt_rs/                    crowdgpt-rs, the Rust trainer Flash mode can use
crowdgpt_burn/                  the Burn port of the trainer (its window is burn_gui.py)
scripts/                        maintainer and operator tools
tools/                          Burn v1.7 checks against PyTorch, and the chat page's WASM engine
tests/                          tests, laid out like the code
docker/                         Dockerfile, compose files, entrypoint, run.sh
docs/                           the public site and the documentation
changes/  CHANGELOG.md          changelog notes for the next release, and the changelog
eval/                           the pinned held-out evaluation set (ng-eval-v1)
data/                           round records exported from the coordinator's published data
res/                            logos, and the tokens badge
experiments/  research/         one-off experiment scripts and their write-ups
installer.py  uninstall.py  install.sh  install.bat      installation
installer_bootstrap.py                                   what the standalone installer binaries are built from
sign.py                                                  signs a release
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
| `installer_bootstrap.py` | Built into the standalone installer binaries, which download `installer.py` from `release` and run it. |
| `sign.py` | `python3 sign.py` signs a release. It runs `scripts/sign_release.py release`. |
| `CHANGELOG.md` | Written by the changelog workflow from the notes in `changes/next/` when a release is signed. |
| `burn_gui.py` | The desktop window for the Burn trainer, reusing `client.html`. A Flash install without the torch stub falls back to it by this path. |

Everything else that used to be a root-level Python file is now under `crowdgpt/` or `scripts/`.

## `client.py` and `crowdgpt/client/`

`client.py` is deliberately small. It keeps three things, because it is the one file an
already-installed client is guaranteed to receive:

1. **The trust root**: the release version, the public keys, the Ed25519 check of the signed
   manifest (`docs/version.txt` + `.sig`) and the self-update of `client.py` and `client.html`.
2. **The package check** (`_ensure_package`): before importing anything, it decides from the disk
   alone whether this is a release (exactly the files a signed manifest of its version lists, kept
   as `crowdgpt/release.txt` or `docs/version.txt` in a checkout), an update to finish (the
   handoff `crowdgpt/release-pending.txt`, or no package at all) or a development build, which is
   used as it is. Only an update downloads the files the signed manifest lists and verifies each
   hash before writing any of them. Each step goes
   to one hook, `_package_progress`, which prints it and feeds the update screen (the window, or
   the web UI's address with `--web`); that screen lives in `client.py` because nothing else is
   verified yet.
3. **The repair** (`_repair`): `--repair`, answered before the package is imported so that it works
   on a package that no longer imports, and the dashboard's Repair button (`Api.repair` in
   `app/api_updates.py`). It reads the signed manifest from the network and restores every file that
   differs, through the same `_install_package`, `_download_new_client` and `_apply_update` an update
   uses, keeping each replaced file as `<name>.bak`. Nothing calls it at start-up: dev mode never
   repairs itself.

What `client.py` keeps is what must run while the package is missing or cannot be imported: the
package check and download, the update screen shown meanwhile, and the repair. Everything that can
wait until the package is imported lives in the package, including the dev-mode check
(`core/package_state.py`). See [guides/autoupdate.md](guides/autoupdate.md),
[guides/dev-mode.md](guides/dev-mode.md) and [guides/repair-mode.md](guides/repair-mode.md).

`client.py` imports every module of the package under its own name, so code that loads it reaches
the client's code as `client.<module>.<name>`, for example `client.rounds.run_single_round_wrapper`.
The names of the old single file (`client.SotaGPT`, `client.DIM`) no longer resolve.

The code is in `crowdgpt/client/`:

Each module has one responsibility, stated in its first line:

**`core/`** — Shared foundations

| Module | Responsibility |
|---|---|
| `config` | Model hyperparameters, repository names and numeric tunables |
| `device_id` | The persistent identifier of this machine |
| `envvars` | Small readers for environment settings |
| `errors` | Exceptions shared by the networking, training and UI layers |
| `filelog` | Rotating client log file with secrets redacted, and crash diagnostics |
| `gpu_extras` | Optional v1.7 GPU wheels for the installer's private environment |
| `jsonsafe` | Make floats and nested values safe to serialise as JSON |
| `launcher` | Handle on client.py, the entry point |
| `migration` | One-time move of a checkpoints folder left in the working directory by old versions |
| `package_state` | Dev mode: at every start, whether the files on disk are those of the signed release (`release`, `dev`, `unknown`) |
| `phase_timing` | Opt-in per-round phase timing log |
| `profiler` | Opt-in profile of a round: time per training section, memory over time, and the hotspots found (`--profile-log`) |
| `storage` | Where the client keeps its files: the checkpoints folder, per-worker state folders, private writes, file locks |
| `throughput` | The measured tokens-per-second estimate reported to the coordinator |
| `torch_stub` | Minimal torch stand-in for the Flash (Burn-only) install, where PyTorch is not installed |
| `training_opts` | Persisted opt-in training optimisations: attention kernel, R9700 FLA profile, custom CUDA kernels, the CrowdGPT v2 Rust engine |
| `ui_prefs` | Dashboard preferences kept on disk (theme, favicon) |

**`device/`** — The machine the client runs on

| Module | Responsibility |
|---|---|
| `accel` | Accelerator helpers: out-of-memory detection, cache release, DirectML checks, autocast choice |
| `autopause` | Pause training while another application is using the machine |
| `backend_setup` | Selects and prepares the training backend before a round (and the MX250 self-tests) |
| `batch_sizing` | The batch size the client declares for this device |
| `burn_backend` | Runs the Rust Burn trainer as a backend of the normal client |
| `device_state` | The device and backend the client currently trains on, and its memory budget |
| `gpu_pin` | Pinning a worker to one GPU (--gpu) or to several (--gpus), the saved GPU choice, and the GPUs ticked in the window (they switch the `--gpus` engine on from the next round) |
| `hardware` | Choosing the training device: per-backend picks and architecture warnings |
| `hwprobe` | Hardware probe in a child process, its on-disk cache, and the list of usable backends and GPUs |
| `low_vram` | The low-VRAM CUDA mode: when it turns on (VRAM <= 2 GB, MX250, environment), its limits, and when a cohort out-of-memory switches to it |
| `memory_probe` | Reads the memory in use on the training device and by the process, and waits for the device's queue (for the profiler) |
| `memory_estimate` | Byte estimates for a batch, and whether activation and loss-head checkpointing can be turned off |
| `offload_plan` | Whether to keep optimizer state in host RAM, and how much host RAM is available for it |
| `optim_capability` | Whether 8-bit AdamW (bitsandbytes) works here, and which optimizer the client will use |
| `placement` | Which blocks, and whether the head, go on the GPU within the memory budget |
| `rocm_blas` | Which BLAS library ROCm uses for matrix products: rocBLAS where hipBLASLt regresses (gfx1100) |
| `rs_release` | The crowdgpt-rs binary the signed release names: downloaded next to client.py against its hash, and its `--check` on each device before Flash mode prefers it to Burn |
| `v2_release` | Opt-in CrowdGPT v2 pure-Rust engine: per-platform binaries checked against a pinned SHA-256 |
| `vram_budget` | How much device memory the client may use: detection, shared-memory ceiling, hard cap, user override, and the budget of each further card in a multi-GPU run |

**`model/`** — The model

| Module | Responsibility |
|---|---|
| `attention` | Grouped-query attention: 16 query heads over 4 key/value heads, rotary positions, causal |
| `base_weights` | Loads the server's flat weight vector into a model's parameters |
| `block_runner` | Runs a range of blocks, with activation checkpointing, streaming the ones that are not on the device |
| `compiling` | torch.compile of the blocks that live on the device, with warm-up and fallback to eager |
| `crowd_v17` | The Crowd-v1.7 runtime, used when the coordinator serves a v1.7 model config: the `CrowdV17` model, its architecture helpers, and the FLA/DeltaNet choice |
| `cuda_rtc` | NVIDIA CUDA runtime compiler and launcher (NVRTC and the Driver API), with no extra dependency |
| `deltanet_cuda` | Fused CUDA/PTX chunkwise gated DeltaNet for NVIDIA GPUs |
| `deltanet_metal` | Metal gated DeltaNet kernels for Apple Silicon (MPS, fp32, chunk size 64, head dim 96) |
| `embedding` | Token embedding plus the engram term: the input of the first block |
| `engram` | Engram memory: a hashed bigram embedding table added to the token embedding |
| `engram_cuda` | Deterministic GPU engram lookup and scatter backward |
| `kernel_select` | Choosing an attention kernel per device, by probing, and demoting one that fails |
| `kernels` | The attention kernels: SDPA, expanded, chunked, host, tiled, and the Metal ones (flash_metal, mlx_metal) |
| `linear_cuda` | Fused CUDA/PTX bf16 weight cast and concat, and linear ops with an fp32 weight gradient |
| `mlx_metal_source` | MLX's Metal attention kernel sources, vendored and generated by `scripts/gen_mlx_metal.py` |
| `param_layout` | Which parameters occupy a slot in the server's flat vector (and which are local only) |
| `qk_norm_rope_cuda` | Fused CUDA/PTX QK RMSNorm, interleaved RoPE and value residual |
| `registry` | The supported model versions, inner optimisers and client capabilities, so `rounds.py` does not dispatch on them |
| `residency` | Which parts of a model live on the device: moving blocks and the head between GPU and RAM |
| `rmsnorm_cuda` | Fused CUDA/PTX RMSNorm, with Loop-FiLM, an optional residual add and bf16 output |
| `rotary` | Rotary position tables and the half-rotation they are applied with |
| `swiglu` | The SwiGLU feed-forward layer |
| `swiglu_cuda` | Fused CUDA/PTX SwiGLU MLP and down projection for NVIDIA GPUs, keeping few activations |
| `swiglu_metal` | Fused Metal SwiGLU and down projection for Apple Silicon (MPS, fp32) |
| `tokenizer` | Prediction previews. Crowd-v1.7 ships a decode-only byte-level vocabulary |
| `transformer` | SotaGPT, the Crowd-v1.6 model |
| `transformer_block` | One pre-norm transformer block, and running a block whose weights are streamed from RAM |
| `vocab_head_cuda` | Fused CUDA/PTX vocabulary head: chunked cross-entropy, z-loss and MTP |
| `vocab_head_metal` | Chunked vocabulary projection with a fused Metal cross-entropy and z-loss head for Apple Silicon (MPS, fp32) |

**`transfer/`** — Everything that crosses the network

| Module | Responsibility |
|---|---|
| `accounts` | Login, registration, the saved session token, and what to do when the coordinator rejects it |
| `checkpoint_diff` | Bounded, one-hop bf16 checkpoint reconstruction, with no tensor or pickle deserialisation |
| `chunked_upload` | Chunked submission of a delta file |
| `client_headers` | The X-Client-* headers that describe this machine to the coordinator |
| `dataset` | Streaming token-shard dataset |
| `delta_codec` | Which delta codec this round uses: local setting, coordinator instruction, or dense |
| `delta_encode` | Encodes a trained model as the delta file to upload: engram rows, base codec, header |
| `dense_delta` | Dense weight delta in bf16, the shared iteration over server parameters, and the gzip container |
| `download` | Resumable file download with progress, deduplicated across processes by a lock file |
| `engram_delta` | Sparse engram delta: only the rows that carry the update mass |
| `heartbeat` | Heartbeat to the coordinator while a task runs, and the upload cutoff of a round |
| `hf_cache` | Pruning old weight revisions and stale partial files |
| `ngd1` | 1-bit delta container |
| `round_wait` | Waiting for a round to open |
| `sparse` | Sparse top-k deltas with error feedback — the transfer cut, client side |
| `sparse_delta` | Sparse weight delta containers (sk1 / sk2) with error feedback between solo rounds |
| `spk2` | SK2 container: chunk-wise top-k selection with 2-bit quantised values (the SparseLoCo configuration) |
| `spk3` | SPK3 for Crowd-v1.7: fp32 control tensors, then SPK2 over the other coordinates |
| `task_fetch` | Fetching a task: its metadata, and the weights when the coordinator serves them |
| `transport` | HTTP plumbing: retries, orchestrator failover, error detail, file hashes |
| `upload` | The single background uploader and the upload of one delta file |
| `weights` | Base weights from Hugging Face: content-addressed cache, safetensors loading, prefetch |

**`training/`** — Training

| Module | Responsibility |
|---|---|
| `adamw` | Builds the dense and engram optimizers for a model |
| `cross_entropy` | Forward pass and chunked cross-entropy over the tied output head |
| `degrade_ladder` | The out-of-memory ladder: the placements to fall back to, in order |
| `engram_adam` | Sparse Adam for the engram table, with state only for the rows it has touched |
| `gradients` | Gradient clipping, finiteness check and rescaling of a partial accumulation window |
| `guard` | Guarded optimizer step: never let NaN or Inf reach the weights or the upload |
| `head_projection` | The vocabulary projection, with its input gradient summed in slices on MPS |
| `heap` | Resident-memory reading and heap trimming between tasks |
| `learning_rate` | Learning rate and warmup length, as set per pool by the coordinator |
| `loss_summary` | Mean and spread of a task's per-step losses, as reported to the coordinator |
| `model_build` | Builds the model for a task: placement, base weights, optional objectives |
| `mps_adamw8bit` | Blockwise 8-bit AdamW for Apple Silicon (MPS), compatible with bitsandbytes |
| `mtp` | Multi-token prediction: extra heads that must predict tokens 2..k ahead |
| `mtp_hook` | Attaches the optional multi-token prediction objective (crowdgpt.client.training.mtp) |
| `multigpu` | Replica runner that spreads the micro-batches of one accumulation window over several GPUs |
| `offload_adamw` | AdamW whose moments and fp32 master copy live in host RAM (optimizer offload) |
| `paradigm_hook` | Attaches the alternative training paradigm selected with CROWDGPT_PARADIGM |
| `projection` | Shared-mode projection of the embedding step |
| `r9700` | Opt-in single-device Crowd-v1.7 profile for the 32 GiB Radeon AI PRO R9700 |
| `round_autocast` | Whether a round trains in bf16: what the device can do, and what the pool requires |
| `rounds` | Runs one training round: sequences the steps of a task, with the calibration and accumulation loops |
| `saved_act_compress` | Keeps saved activations in bf16 during fp32 training (for example on Apple Silicon) |
| `solo_adamw` | Keeps the inner AdamW state across consecutive solo tasks (DiLoCo warm start) |
| `task_meta` | Reads a task's cross-check settings: seed, steps, batch size, optimizer, autocast |
| `trainstep` | One training step: backward with out-of-memory recovery, or the attached paradigm's step |
| `unit_checkpoint` | Opt-in mid-task checkpoint of model, optimizers and counters |
| `warmup` | Linear learning-rate warmup |

**`training/paradigms/`** — Alternative training methods

| Module | Responsibility |
|---|---|
| `dust` | DUST as a selectable v2 paradigm: perturbation-only gradients |
| `mosaic` | MOSAIC: module-sharded local learning with infrequent, clipped uploads |
| `registry` | One runtime switch for the v2 training paradigms |
| `relora` | ReLoRA: high-rank training through low-rank updates (arXiv 2307.05695) |
| `solo` | SOLO — shared-output local learning for the Crowd-v1 client |

**`training/lowmem/mx250/`** — Low-memory path for 2 GiB cards

| Module | Responsibility |
|---|---|
| `budget` | Experimental memory planner for the MX250 |
| `engram_pages` | Bound the temporary RAM for sparse CPU Engram updates |
| `head` | Streamed FP32 vocabulary projection and cross-entropy for the GeForce MX250 |
| `tiled` | Causal FP32 attention in tiles of 64 query positions for the GeForce MX250 (2 GiB) |

**`app/`** — Front ends

| Module | Responsibility |
|---|---|
| `account_cli` | --register and --login from the command line |
| `api_account` | The dashboard API's account actions: sign in, register, anonymous, sign out |
| `api_devices` | The dashboard API's device settings: backends, GPU, memory budget |
| `api_training` | The dashboard API's training control: start, stop, and the loop that runs the rounds |
| `api_updates` | The dashboard API's update actions |
| `arguments` | Command-line arguments |
| `cli` | Picks the runner for the given arguments; main() |
| `dash` | Data for the overview dashboard: a local journal of this client's tasks plus the public coordinator data, pushed to the page as one `dash` event |
| `dash_glue` | Hands the client's events to the overview dashboard, and feeds the page's GPU box (memory, temperature, precision) |
| `doctor` | `--doctor`: print the diagnostics report and set the exit code |
| `doctor_probes` | The individual checks of --doctor: package versions, saved session, signed release, network reachability, device self-test |
| `doctor_report` | Collects the --doctor checks into one report |
| `event_sink` | Delivers client events to the pywebview page |
| `gui` | The desktop window: pywebview start-up and shutdown |
| `headless` | The headless runner: terminal events, stop signals, the round loop |
| `hw_warmup` | Hardware warm-up at desktop start: cached probe, background refresh, update check |
| `icons` | The embedded application icon and the icon files made from it |
| `jsapi` | The API object the dashboard page calls (pywebview js_api and the web UI) |
| `lab` | One explicit, non-persistent SENECA job per client process |
| `lab_desktop` | Isolated adapter for the SENECA Lab desktop v1 protocol |
| `lab_preload` | Optional installer step that caches the signed client's pinned ZIP without running it |
| `lab_runner` | Runs the reviewed SENECA package as a separate desktop child, with no coordinator configuration |
| `lab_update` | Signed SENECA desktop packages. Only the CrowdGPT release can change trust or protocol |
| `logos` | The logo (the three-colour mark, drawn in the code), as data URIs for the dashboard page |
| `richlib` | Optional import of rich; the client runs with plain line logs without it |
| `run_control` | Pause, resume and stop of a headless run |
| `session_loop` | The round loop shared by the GUI and headless runners |
| `stall_watchdog` | Dumps thread stacks when the UI thread stalls |
| `tui` | The terminal dashboard |
| `tui_events` | The terminal dashboard's event handling: client events become dashboard state |
| `tui_keys` | The terminal dashboard's keyboard controls, on POSIX and Windows |
| `tui_labels` | The texts the terminal dashboard shows for each status and overlay |
| `tui_panels` | The terminal dashboard's rendering: its panels and layout |
| `tui_text` | Text formatting for the terminal dashboard: numbers, durations, bars, charts |
| `ui_watchdog` | Detects a dashboard page that lost its session and restores it |
| `update_policy` | Update consent (off / ask / auto), the between-rounds update check (it waits for the upload in flight before it installs), and the look for a newer release while the window is idle |
| `web` | Starting the web UI: the server thread, and wiring configuration, token, page and login together |
| `web_app` | The web application: the page, the API routes, the event stream |
| `web_asgi` | Sends a plain ASGI response |
| `web_auth` | The web UI's access token: where it comes from, and the gate that checks it on every request |
| `web_config` | Web UI settings: host, port, authentication mode and allowed hosts, from arguments and environment |
| `web_hosts` | Addresses of the web UI: allowed Host headers, the URLs to show, and the gate that refuses other hosts |
| `web_login` | Signing the web UI in from command-line credentials or a saved session |
| `web_runner` | The web UI runner (--web) |
| `web_sink` | Fans client events out to every connected browser, with replay after a reconnect |
| `webpage` | client.html template loading and rendering |
| `webviewlib` | Optional pywebview import |
| `win_icon` | Setting the window and taskbar icon on Windows |

Two things are deliberately not cut further. `training/rounds.py` sequences a round and still
contains the calibration and accumulation loops, which share the round's counters and stop
conditions. The classes `Api` (`app/jsapi.py`) and `TerminalDashboard` (`app/tui.py`) are assembled
from mixin classes, one per concern, each in its own module.

Two rules hold this together, and `tests/test_client/test_package.py` enforces both:

- **No import cycle.** The package's modules can be put in an order where each imports only modules
  before it: the test sorts them by their imports and fails on a cycle, and `client.py` imports them
  in such an order (the block of `from crowdgpt.client... import` lines near the end of [client.py](../client.py), one line per area). A name from another
  module is written `module.name`, never imported directly, so patching `module.name` reaches
  every caller.
- **The manifest is the list.** `scripts/sign_release.py` writes a `file <path>:` line for every
  file git tracks in its `ROOTS` folders (`crowdgpt/client/`) and for its `FILES`
  (`crowdgpt/__init__.py`, `crowdgpt/__main__.py`), and a `root:` line for each folder, where a
  file nobody listed counts as a change. Nothing in `client.py` names a path of the release.

`crowdgpt/__main__.py` provides the `crowdgpt` command and `python -m crowdgpt`; both run
`client.py`.

## The rest of `crowdgpt/`

| Package | Contents |
|---|---|
| `hivemind/` | `bridge` (headers, delta packing, Multi-Krum helpers for the HiveMind integration), `loss_check` (held-out loss computed on a GPU and verified on CPU), `loss_check_service` (job and receipt coordinator) |
| `ng/` | `protocol` (wire objects, round certificates), `records` (round records from the coordinator's published data), `eval` (held-out evaluation with pinned data), `loss_gate`, `diloco` and `eggroll` (prototypes) |
| `research/` | `diloco` (DiLoCo round loop), `jepa` (LLM-JEPA auxiliary loss). Tested, not imported by the client. |

These are not part of what a volunteer's client downloads: only `crowdgpt/__init__.py`,
`crowdgpt/__main__.py` and `crowdgpt/client/` are listed in the release manifest.

## `scripts/`

Tools run by hand by maintainers and operators. None is imported by the client.

| Script | Purpose |
|---|---|
| `sign.py`, `sign_release.py` | Sign a release (the root `sign.py` runs the same thing): hash `client.py`, `client.html` and every package file, write and sign `docs/version.txt`. See [SECURITY.md](../SECURITY.md). |
| `check_site_sync.py` | CI guard for the public site in `docs/`. |
| `sign_lab_update.py` | Sign a SENECA Lab desktop package offline. |
| `changelog.py` | The changelog: notes in `changes/next/`, released versions in `CHANGELOG.md`. Run by the changelog workflow. |
| `bench_throughput.py`, `bench_eggroll.py`, `bench_eggroll_model.py`, `bench_cohort_vram.py` | Benchmarks. `bench_cohort_vram.py` compares CUDA or ROCm training peaks offline. |
| `numerical_audit.py` | Checks the compiled model path against eager execution. |
| `build_eval_manifest.py`, `reproduce_eval.py`, `domain_eval.py` | Build and reproduce the held-out evaluation. |
| `hivemind_eval_service.py` | HiveMind evaluation service adapter. |
| `jev_moderator.py` | Moderation of the dataset review queue. |
| `rocm_client_push.py` | Push the client to a ROCm test machine. |
| `build_installer.py`, `build_installer_bootstrap.py`, `publish_installer_bootstrap.sh` | Build the standalone installer and its bootstrap with PyInstaller, and put the bootstraps on a release. |
| `gen_mlx_metal.py` | Regenerate the vendored MLX Metal attention sources in `model/mlx_metal_source.py`. |
| `build_preview_vocab.py` | Rebuild the offline Crowd-v1.7 preview table from the released tokenizer. |
| `replay_training_plan.py` | Offline arithmetic for a training-plan proposal at a pinned revision. |
| `offline_round.py` | Run the client through one complete round offline, against the fake coordinator in `tests/support/fake_coordinator.py`. Also the `crowdgpt-offline-round` command. See [TUNING-MODEL-TRAINING.md](TUNING-MODEL-TRAINING.md). |
| `capture_training_run.py` | Record one real task without uploading it, and cut the recording into the fixture of the recorded-run test. See [TUNING-MODEL-TRAINING.md](TUNING-MODEL-TRAINING.md). |

## `tests/`

Tests sit in folders that mirror what they test:

```
tests/
  support/                 shared helpers
  fixtures/                recorded data: one real task and its first batches (recorded_run/)
  test_client/             client.py itself: package check, update files, contracts
    core/ device/ model/ transfer/ training/ app/
    training/paradigms/
  test_hivemind/  test_ng/  test_research/
  test_e2e/                complete rounds against the fake coordinator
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
| `python -m pytest` | What CI runs, once without torch (the tests that need it are skipped) and once with it, under `--cov`. |
| `python -m unittest discover -s tests` | Works without pytest, for the unittest-style tests. |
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
| `requirements.txt`, `requirements_cuda.txt`, `requirements_rocm.txt` | The installer and the Docker image: one PyTorch build each. |
| `pyproject.toml` | uv, pytest and coverage. One extra per PyTorch build (`cpu`, `cuda`, `rocm`, `xpu`) plus `web` and `gui`; test dependencies in the `dev` group. |
| `uv.lock` | The pinned resolution for those extras. |
| `.github/workflows/checks.yml` | CI: compile every file, run the unit tests with and without torch, validate the compose files, verify the release signature on push. |
| `.github/workflows/*-images.yml` | Build and publish the container images. |

Setting up and running from a checkout is described in the README, section "From source".

## Where new code goes

| You are adding | Put it in |
|---|---|
| Client behaviour | The matching area of `crowdgpt/client/`; the next signed release lists the file by itself. |
| An alternative training method | `crowdgpt/client/training/paradigms/`, registered in `registry.py`. |
| Support for a constrained device | `crowdgpt/client/training/lowmem/<device>/`. |
| Server-side or evaluator code | `crowdgpt/ng/` or `crowdgpt/hivemind/`. |
| An idea that is not wired in yet | `crowdgpt/research/`, with tests. |
| A command-line tool for maintainers | `scripts/`. |
| A one-off experiment | `experiments/`, with its write-up in `research/`. |
| A test | The folder under `tests/` that mirrors the code; shared helpers in `tests/support/`. |

Changes to `client.py` itself should stay rare: it is the trust root, and any change to it or to
`crowdgpt/client/` needs a new signed release before installed clients will accept it.

## Documentation review

[review/OPEN_QUESTIONS.md](review/OPEN_QUESTIONS.md) lists what the documentation does not explain about the client, and where it
contradicts the code, as numbered questions; [review/changemap.html](review/changemap.html) shows the same audit change by change.
`python3 scripts/review_refs.py check` verifies every reference in it, and `build` regenerates the list.
A question that has a decision record in [for-agents/decision-records/](for-agents/decision-records/) shows it as a proposed answer; `check` verifies that
the question and the record's `Open question:` line name each other.
