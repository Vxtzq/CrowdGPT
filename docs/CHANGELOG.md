# Changelog

## Update pipeline fixes (branch `fix/update-pipeline`, on top of #256)

Seven problems of the self-update found in review of #256, fixed in `client.py` and `crowdgpt/client/app/`.
Each has a test; the guide is [docs/guides/autoupdate.md](guides/autoupdate.md).

- A refused update says why: `Update refused: <reason>` at WARNING for a bad signature, bad hash format, hash
  mismatch, version mismatch, a client.py that does not compile or a page without its placeholders; a network error
  is logged at INFO and is no refusal. "Update now" shows the reason or "No newer release" (`client._refuse`,
  `_LAST_REFUSAL`, `update_policy._no_update_text`).
- An update is not installed after you asked to stop (a 426 or the check between rounds), and a restart that follows an
  install is skipped when a repair began meanwhile (`update_policy._repair_blocks_restart`). A file `--repair` sets aside is
  dated when it is set aside, so the 24 h clean-up no longer deletes it. "Update now" says when the download failed
  (`_LAST_FAILURE`) instead of "up to date".
- The window and `--web` install and restart at start with the policy `auto`, unless something runs
  (`hw_warmup`). `_apply_update` no longer copies a file that already is the new one over its `.bak`, backups are
  dated when made, and the 24 h clean-up covers the `.bak` and `.new` files of `--repair` under `crowdgpt/client/`
  (`hf_cache`).
- With `auto` the idle window installs and restarts, with the guards asked again right before the install; `ask`
  only shows the notice ([CD-087](for-agents/decision-records/CD-087-auto-installs-while-idle.md)).
- The check between rounds installs the release it downloaded while it waited for the upload, instead of
  downloading it again (`update_policy._check_updates_between_rounds`).
- Headless runs: `update_available` is logged (and shown by the terminal dashboard) with the start-up text, HTTP
  426 in a round runs the update before exit 7, and exit 7 has a message (`update_policy._available_text`,
  `_on_update_required`, `tui._HEADLESS_EXIT_MESSAGES`).
- One update, repair or package install at a time (`client._UPDATE_LOCK`, non-blocking: the second caller does
  nothing and says so); a failed install puts the handoff back only if it had reached it; installs and repairs
  use the file list of the release they fetched.

## Repository restructure (branch `refactor/repo-layout`)

Base: upstream `main` at `095093f` (client 4.36, signed). Client version: 4.36, the same as `main`.

The goal was a repository where each file has one job and can be found by its path, without
changing what the client computes. Everything a volunteer's machine trains, uploads or displays
is meant to be the same as before; the differences in behaviour are listed under "Functional
changes" and are small.

### Merged from upstream `main` (client 4.30)

The branch follows upstream `main` up to 4.30, and each change of 4.27 to 4.30 is in the package layout.

4.27 and 4.28:
a newer release that is ready waits for the upload in flight before it installs (`update_policy`, with the
`stop` the training loops pass), a window that trains nothing looks for a release now and then
(`update_policy._idle_update_start`, started by `gui`), GPUs ticked in the window train together from the next
round (`gpu_pin`, `hwprobe`, `api_devices`, `backend_setup`), each further card plans its memory from its own
VRAM (`vram_budget._card_budget`, used by `multigpu`), the GPU box reads each ticked card (`dash_glue`), and on
Windows a restart from a thread ends the whole process (`client.py`). The 4.28 changes to the dashboard data
module (`dash.py`, user names compared without regard to case) came in as they were.

4.29:
Stop works from the waiting overlay (a Stop button in `client.html`, and the waits for the coordinator and the
task end at once on Stop: `heartbeat._sleep_unless_stopped`, used by `round_wait` and `task_fetch`;
`upload._wait_for_upload` gives up on a full Stop). The activity monitor pauses for low RAM only when it lasts
about two minutes, at once below 0.5 GB, and on a Mac the floor is 0.5 GB (`autopause`, `config.RAM_CRITICAL_GB`).
The last log line says "stopped by user" only when the user stopped it (`api_training`). Choosing "update
automatically" with nothing running no longer starts training after the restart
(`update_policy._check_updates_between_rounds(resume=)`). `--no-tokenizer` holds for the web UI and the window
(`jsapi.Api.no_tokenizer`, `web_runner`, `gui`). The window object is private in the js_api (`Api._window`), so
pywebview does not walk into the native form. The overview lists the pause line (`dash.py`, as upstream), and
`scripts/reproduce_eval.py` takes the model repository from the client (`config.HF_MODEL_REPO_ID`).

4.30:
The window's logo is drawn in the code and its application icon is a new embedded one, because an update brings
`client.py` but not `docs/` (`app/logos.py`: the three-colour mark, light and dark; `app/icons.py`:
`_EMBEDDED_ICO_B64`, which the installer reads for `icon.ico`). The files `docs/logo-black.svg` and
`docs/logo-white.svg` and the old embedded logos are no longer read.

The new site of upstream `main` (#317) is merged as it is, with the installer commands in its install pages
(`docs/install/` and one per language, and the search index) pointing at `release`, as the README's do. Upstream
removed `test_site_loss_label.py` with the old `docs/index.html` (kept as `docs/index_old.html`), so
`tests/test_site/` is gone here too, and `test_release_branch` reads the install pages instead of `docs/index.html`.
The site's pages are built outside this repository, so the same change (`release` in the install commands and
in their "read it first" links) has to be made in the site's source, or the next build puts `main` back and
`test_release_branch` fails. The site's "inside the program" page still lists `crowd_web.py`, `crowd_dash.py`,
`crowd_sparse.py` and `mx250_*.py` as root files; after this change they live in `crowdgpt/client/`.

The release that ships this branch must carry a version above 4.36: a 4.36 client reading `main` takes only a
strictly newer version for an update.
It is released together with the merge ([CD-085](for-agents/decision-records/CD-085-merge-and-release-together.md)):
until then, clients up to 4.36 that need `crowd_dash.py` or the `mx250_*.py` modules for the first time
cannot download them from the root of `main`, and low-VRAM mode cannot start.

Not ported: the retry and the refresh of `crowd_dash.py` as an extra module (`DASH_FETCH_RETRY_S`,
`_extra_module_outdated`, `_ensure_extra_modules(refresh=True)`, the `refresh()` thread of `_dash_start`, and
their tests). `dash.py` ships inside the signed package and is verified with it, so there is no download at
first use and no older copy to replace ([CD-016](for-agents/decision-records/CD-016-dashboard-module-moved-unchanged.md)).

### Merged from upstream `main` (client 4.31–4.36)

The branch follows upstream `main` up to 4.36. Upstream changed `client.py`, `crowd_dash.py` and
`mx250_engram_pages.py` as single files; each change is made in the module its function lives in now. `client.py`
itself only took the version (`CLIENT_VERSION = "4.36"`) and the restart below.

4.31 and 4.32:
`CROWDGPT_ATTN` can force `mlx_metal`, MLX's Metal attention kernels, which are the default on a Mac whose chip is a
Max or Ultra: the forward and backward kernels and their set-up are in `model/kernels.py` (`_mx_forward`,
`_mx_backward`, `_attn_mlx_metal`), the vendored Metal sources in the new `model/mlx_metal_source.py` (written by
`scripts/gen_mlx_metal.py`), the chip check in `kernel_select._apple_chip_name` and the order in
`kernel_select._attn_default_order`. The attention set-up check also compares the gradients at a length past one
backward block (`kernel_select._attn_probe`). On ROCm gfx1030 chunked attention goes first with SDPA behind it, and
the query chunk follows the RDNA2 Infinity Cache (`kernels._rocm_gfx`, `_rocm_chunk_cs`, `_rocm_sdpa_default`,
`attention.GroupedQueryAttention._chunked_attn`). On ROCm gfx10xx bf16 is emulated, so autocast takes fp32
(`accel._bf16_emulated_rocm`, `accel._pick_autocast`, `CROWDGPT_AUTOCAST`), the ROCm profile line says so
(`memory_estimate._rocm_profile`, `backend_setup`), and the reported tokens a second skip the stale bf16 rate
(`throughput._reported_tokens_per_sec(mode=)`). On gfx1100 rocBLAS replaces hipBLASLt (new
`device/rocm_blas.py`, applied by `backend_setup`). The 4.32 change that leaves out GPUs the ROCm build has no
code for was already in as #331. Uploads: a chunk or a direct upload goes to `requests` as a file object, so its
timeout counts the time with nothing moving (`chunked_upload`, `upload`; `config.UPLOAD_CHUNK_BYTES` comment).
The host-RAM guard is called at rung 6 (already in `degrade_ladder`) and after the model build, and after the
build it only warns (`rounds.run_single_round_wrapper`; before, the branch refused the placement).

4.33 and 4.34:
Throughput is reported per precision as well, in `X-Client-Tokens-Per-Sec-Bf16` and `-Fp32`, and the legacy header
takes the fp32 rate on a device that trains in fp32 (`throughput._reported_tokens_per_sec_by_precision`,
`client_headers._hardware_headers`, the log line in `rounds`). A DirectML card is reported by its name and its
estimate is keyed by the backend alone (`hardware._DIRECTML_DEVICE_NAME`, `throughput._throughput_key`). The web
UI's `auto` backend resolves to the one training or probed, for the GPU box and the backend list
(`dash_glue._effective_live_backend`, `hwprobe._publish_backends`). The weights kept in RAM give the same result
on Intel and AMD processors: AdamW for them is the fused one (`offload_adamw._ram_adamw`, used by `adamw` and
`_OffloadAdamW`), the engram square root is taken in numpy (`engram_adam._sqrt_`, also used by
`mx250_engram_pages`), and the engram lookup uses `F.embedding` (`model/engram.py`). The fix for the UI renderer's
memory growth is in `client.html` (merged as it was) and in the restart on Windows, which always ends the process
(`client.py:_restart_self`, except for the update screen's worker, see "Not ported").

4.35 and 4.36:
The overview has the all-time loss chart, an optional activity grid, the display settings and the "Open install
folder" button: `client.html` and `dash.py` (merged as they were), the two new preference keys
(`ui_prefs.UI_PREF_KEYS`) and `api_updates.UpdateActions.open_install_folder`, which opens the folder `client.py` is
in. The tokenizer loads without `trust_remote_code` (`model/tokenizer.py`). `docs/technical_paper.md` is rewritten
upstream and taken as it is, with the three places that name `client.py`, `crowd_sparse.py` and the file list of
the manifest pointing at the package.

Other upstream changes, taken as they are: the changelog tooling (`changes/`, `CHANGELOG.md`, the changelog pages
and `.github/workflows/changelog.yml`; `scripts/changelog.py` counts `crowdgpt/client/*` as what people get, where
upstream listed `client.py`, `crowd_*.py` and `mx250_*.py`), `scripts/build_installer.py` and the installer's
standalone source fetch, the Windows `crowdgpt` and `crowdgpt-uninstall` commands and `--keep-data` of
`uninstall.py`, the Windows and Python 3.12 legs of CI, the site, `docs/paper/`, and the signed manifest
`docs/version.txt` with its signature.

The release that ships this branch must carry a version above 4.36, as above, and `release` is still at 4.26.
The manifest is upstream's: it signs upstream's `client.py`, not this branch's, so `scripts/sign_release.py
verify` fails here until the release is signed again with the new script.

Changed while porting: the installer's standalone source fetch downloads the `release` branch, not `main`
(`installer.GITHUB_SOURCE_URL`), like `install.sh` and `install.bat`.

Not ported:
- The Windows restart keeps `_SCREEN_WORKER_RESTARTS`. Upstream now ends the process in every case; here the update
  screen's worker still ends only its thread, because the main thread holds that window, shows the last line and
  leaves. Everything else ends the process at once, as upstream.
- `client_legacy.py`: upstream's one change (`trust_remote_code=False`) is for a file this branch removed.
- The MLX Metal sources are not kept in `client.py` or `kernels.py` but in their own module, written by
  `scripts/gen_mlx_metal.py` as before (`tools/` is `scripts/` here).

### Functional changes

What someone running or operating the client can notice.

**Unchanged on purpose**

- Training numerics. The same task gives the same weights: checked by a weight-hash comparison
  before and after the split, by a benchmark of the old and new client on the same GPU (within
  1% in bf16), and by a full real task trained on a ROCm GPU.
- The coordinator protocol, the delta formats, the signed-release trust model and the public keys.
- `client.py` stays the entry point, with the same arguments.
- `requirements*.txt`, `install.sh`, `install.bat`, `installer.py` and the Docker images install
  the same packages as before.

**Self-update**

- A release whose package does not import is fixed by the next release: `client.py` wraps the imports that follow
  `_ensure_package()`, and when one raises on a release install it installs a strictly newer signed release (with
  the handoff) and restarts; otherwise the original error is raised. Development builds are never touched
  ([CD-086](for-agents/decision-records/CD-086-broken-release-fixed-by-the-next.md)).
- `client.py` is now a small entry point; the code lives in the `crowdgpt/client/` package.
  Installed clients only know how to update `client.py`, `client.html` and `crowd_sparse.py`, so the new `client.py`
  checks the package on start-up and, to finish an update, downloads each file the signed
  manifest lists (`file <path>: <sha256>` lines in `docs/version.txt`) and verifies it against
  its hash. A file that does not match, or an unsafe path, is refused.
- The signed manifest is the list of a release's files: `scripts/sign_release.py` writes every
  file git tracks in `crowdgpt/client/`, plus `crowdgpt/__init__.py` and `crowdgpt/__main__.py`,
  and `client.py` names none of them. Its `root:` lines name the folders the release owns whole: a
  file in one that the manifest does not list is a change. An update removes a file the previous release had and the new
  one does not, if it is still that release's.
- Release or development build is decided from the disk alone: a release has exactly the files a
  signed manifest of its version lists (`crowdgpt/release.txt`, written after every file, or
  `docs/version.txt` in a checkout). The package is fetched only to finish an update: the updater
  leaves the manifest it installed from as `crowdgpt/release-pending.txt`, or there is no package
  yet. Anything else is a development build, used as it is: never fetched, changed or stopped,
  online or not. The package has no version number of its own: `CLIENT_VERSION` is the only one.
- A headless client with the update policy `ask` says at start, in the log, that a newer signed
  release is available and how to install it; before, it said nothing.
- A missing `client.html` is no longer downloaded at start: the desktop window and `--web` exit
  with a line that names `python client.py --repair`, which restores it from the signed release.
- New guide `docs/guides/release-signing.md`: signing, `verify`, and every check a client makes
  against the signed list.
- `scripts/sign_release.py` writes that list. **A release from this branch must be signed with the new script**,
  otherwise updated clients cannot fetch their package.
- Branches: `main` is the development branch, where every pull request merges and a release is prepared;
  `release` holds releases only, every commit on it a signed release, and clients, the release images and
  the installers use it; `install.sh` / `install.bat` now clone it explicitly (`git clone -b release`),
  whatever the repository's default branch, and an existing install they made on `main` is switched to `release`
  (a checkout the script is run from, or on another branch, is left alone). A release is signed and committed on
  `main`, then `main` and `release` are pushed together (`git push --atomic origin main main:release`, so `release` never lags behind the release commit). CI checks
  the signature on pushes to `release` and on pull requests that target it, not on `main`, where a checkout is
  normally a development build. Clients up to 4.36 read `main`: they fetch its manifest, `client.py` and `client.html`
  (the rest of the package comes from `release`), so they update as long as those three are the release's, i.e.
  right after a release commit and until a change to one of them lands on `main` (changes to them are held off for a
  while after a release); a client that misses that window stays on its version until a later release, or until it is
  reinstalled (the installers stop on files the client updated in place and say how to reset the folder; a checkout on `main` they are run from gets a warning and is left on `main`). `scripts/sign_release.py release`
  commits nothing; it refuses a file git would store with CRLF (clients hash the bytes they download; `.gitattributes`
  keeps `*.py`, `client.html` and the manifest LF) and leaves a release file deleted or renamed since HEAD out of the
  manifest.
- The dashboard's GPU reading stops when the window closes (or the web server stops) instead of polling
  for ever.
- The update no longer fetches separate helper files (`crowd_sparse.py`, `crowd_dash.py`, `mx250_*.py`): they are
  part of the package.
- A failed fetch never needs a repair by hand. The fetch is retried after 5, 15, 30, 60, 120 and
  300 seconds, keeping the files already verified; nothing unverified is ever written, so a later
  start simply repeats the check. This also covers the minutes during which `release` and the
  manifest are out of step. If a newer release was published before this one got its package,
  `client.py` installs that release's signed `client.py` and restarts; this path does not consult
  the update policy, because the client cannot start otherwise.
- At start-up, without the network, `client.py` compares itself, `client.html` and every package
  file with the hashes of the signed manifest it has on disk: the one the package was fetched
  against (kept as `crowdgpt/release.txt` and `.sig`), or `docs/version.txt` in a checkout or a
  fresh install. The result is `release` (all match), `dev` (some differ: one log line names
  them) or `unknown` (no signed manifest of this version on disk), and `--doctor` shows it. This
  only detects: changed files are used as they are, nothing is downloaded, repaired or refused,
  so a checkout with local changes starts as before. It adds about 4 ms to a start.
- While the package is fetched the client shows an update screen where its interface will be: in
  the application window (desktop), or at the web UI's address (`--web`), with the step, "file i
  of n", and during a pause the countdown and the reason. The terminal gets the same steps as
  plain `[update]` lines. The desktop client then restarts once to open its real window; the web
  page reloads itself when the web UI answers. The page is part of `client.py`, loads nothing
  else, and its status address (`/crowdgpt-update-status`, GET only) gives the step, the counts and
  the version, nothing about the machine or the account. `CROWDGPT_UPDATE_SCREEN=0` keeps the
  terminal lines only. A start that finds its package never creates any of this.
- The update screen is translated into the dashboard's five languages (English, French, Spanish,
  German, Turkish). The page picks one from the browser's language list (the system language in
  the desktop window), matching the primary subtag (`fr-CA` is French), English otherwise; there is
  no setting. The status gains a message key for its text and its reason (`key`, `reason_key`) next
  to the unchanged English; the terminal `[update]` lines stay English. In a browser the tab now
  reads "Updating CrowdGPT" in the chosen language; the desktop window's title stays "CrowdGPT".
- Known limits: the desktop launchers do not restart the client, so after the retries run out a
  volunteer has to start it again (the window keeps saying so until it is closed). The update
  screen needs pywebview and a display on the desktop, and speaks only the dashboard's five languages (English otherwise).

**New options and commands**

- `--repair`: restores every file that differs from the signed release, for an install that was
  damaged without anyone editing it (antivirus, sync or backup tool, disk error, `git pull` in the
  install folder) and is therefore in dev mode, where updates no longer install by themselves. It
  reads the signed manifest from the network (never the copy on disk), downloads only what
  differs, verifies everything before writing anything, keeps each replaced file as `<name>.bak`,
  prints plain `[repair]` lines and exits 0, or non-zero with the reason. It is answered by
  `client.py` before the package is imported, so it works on a package that no longer imports. A
  newer signed release is installed instead (and said so); a release that cannot be read, or that
  is older than the client, changes nothing. In dev mode the dashboard shows a dismissible notice
  with the number of differing files, the list on demand, and a Repair button that asks for
  confirmation, runs the same repair and restarts; the button is disabled while the page shows training, the client refuses it then too, it waits
  for an upload in flight, and in the web UI is one more allow-listed call behind the access
  token. `--doctor`'s dev-mode warning now ends with the command. Nothing repairs itself: without
  the flag or the confirmed button no differing file is ever rewritten. With `--repair` in the
  argument list, `--re` is no longer a valid abbreviation of `--register` (`--reg` is).
- `--profile-log PATH` (or `CROWDGPT_PROFILE_LOG`): profiles each round. Time per section of the
  training step, a memory sample per second, and a report naming what slows the round down. Off
  by default. See `docs/PROFILING-MEMORY-USAGE.md`.
- `CROWDGPT_MODELDATA_ENDPOINT`: the address weights and token shards are fetched from, previously written in
  the code in seven places; six now read the setting (`--doctor` still probes huggingface.co). Set, the
  shards, the default weights and the prefetched weights come from it, and the coordinator may name
  weight URLs on that host. Hugging Face's own `HF_ENDPOINT` is not read, so a mirror set for other
  tools does not change where the client downloads from. Weight URLs the coordinator names are used as given:
  they are only checked against the two accepted origins, `https://huggingface.co` and the
  `CROWDGPT_MODELDATA_ENDPOINT` origin. Unset, nothing changes.
- `CROWDGPT_MODELDATA_ENDPOINT` is used only if it is `http://host[:port]` or `https://host[:port]` (no path other
  than `/`, no user name or password, query or fragment). Anything else, `hf-mirror.com` without a
  scheme for one, is ignored: the client uses `https://huggingface.co` and logs one warning at start-up.
- `uv run crowdgpt`: the client from a checkout, through `pyproject.toml` and `uv.lock`
  (extras `cpu`, `cuda`, `rocm`, `xpu`). The web UI and the desktop window, with its Qt backend,
  are installed by default.
- `uv run crowdgpt-offline-round`: one complete round against a fake coordinator on localhost,
  with a small model on the CPU or the real model from the cached weights; scenarios replay a
  waiting pool, a 503, a lost chunk, a synchronous finalize and refusals.
- `python scripts/capture_training_run.py`: records one real task without uploading it.

**Changed behaviour**

- **`client.<name>` no longer resolves the names that moved into the package.** A script that did
  `import client; client.SotaGPT` now uses `client.transformer.SotaGPT`, or imports
  `crowdgpt.client.model.transformer`. The tests, `scripts/` and `experiments/` were rewritten this
  way (870 uses). An earlier state of this branch kept the old names working through a
  compatibility layer; it was removed.
- An update is `client.py` and `client.html`: `_apply_update` refuses fewer than two files and
  ignores anything after them.
- In dev mode (files that differ from the signed release) an "auto" update policy behaves as
  "ask", whether it was saved, is the default, or comes from `CROWDGPT_UPDATE_POLICY`: an update is
  offered, never installed unasked.

- When the desktop window cannot open because `pywebview` is missing, the error now says which
  command to use instead.
- `install_old.sh` and `install_old.bat` are removed: `installer.py` already picks the ROCm 6.0
  wheel index for old AMD cards (gfx906 / MI50), and now logs why.
- Docker: `Dockerfile` and the compose files moved to `docker/`. Commands become
  `./docker/run.sh auto up -d`, or `docker compose -f docker/docker-compose.yml ...`. A running
  container updates the `crowdgpt/` package along with `client.py`.

### Technical changes

**Layout: `<domain>/<area>/<module>.py`**

| Before | After |
|---|---|
| `client.py`, 9,700 lines | `client.py`, 1,011 lines (trust root, package check and its update screen, repair) and `crowdgpt/client/`, 148 modules |
| `crowd_web.py`, `crowd_dash.py`, `crowd_sparse.py`, `crowd_mtp.py`, paradigm and MX250 files in the root | `crowdgpt/client/app/` (`web*.py`, `dash.py`), `transfer/`, `training/`, `training/paradigms/`, `training/lowmem/mx250/` |
| `crowdgpt_ng/` | `crowdgpt/ng/` (imports change from `crowdgpt_ng` to `crowdgpt.ng`) |
| `hivemind_bridge.py`, loss-check files | `crowdgpt/hivemind/` |
| `crowd_diloco.py`, `crowd_jepa.py` | `crowdgpt/research/` |
| `tools/`, `sign.py` | `scripts/` |
| `Dockerfile`, `docker-compose*.yml` | `docker/` |
| `client_legacy.py`, `install_old.sh`, `install_old.bat` | removed |

The client package has six areas. Its modules do not import each other in a circle, which a test
enforces; the areas themselves are not layered (`device`, `model` and `training` use each other):

- `core/`: configuration, storage, logging, timing, profiler
- `device/`: hardware probe, backend choice, memory budget and placement
- `model/`: the layers, attention kernels, weights loading, residency
- `transfer/`: coordinator requests, downloads, dataset, delta codecs, upload
- `training/`: the round, the training step, optimizers, guard, paradigms
- `app/`: command line, terminal dashboard, web UI, desktop window, doctor

Each module has a single responsibility; the larger classes (`SotaGPT`, the dashboard API, the
terminal dashboard) delegate to modules or mixins, and five self-contained steps were taken out
of the round function. Cross-module names are written `module.name`.

**Tests**

- Laid out like the code: `tests/test_client/<area>/`, `test_ng/`, `test_hivemind/`,
  `test_scripts/`, `test_install/`, `test_docker/`, `test_e2e/`. Tests no longer
  import each other; shared helpers are in `tests/support/`.
- Runs under pytest as well as unittest: parallel by default, quiet output (the code under
  test logs to a file), coverage with `--cov`.
- New tests: package layout and import direction, update files and package pins, package fetch failures, the recorded
  run (one real task replayed on a small seeded model), the fake coordinator and three complete
  offline rounds, the profiler, ROCm install hints.
- Counts: 1,070 passed with torch, plus one failure that exists on upstream `main`
  (`test_gradient_accumulation_scale_is_applied_for_self_assigning_paradigms`); 793 under
  unittest without torch.

**Tooling**

- The [uv](https://docs.astral.sh/uv/) package manager for local development: `pyproject.toml`
  and `uv.lock` describe the project, `uv sync --extra <cpu|cuda|rocm|xpu>` creates an isolated
  `.venv/` with pinned versions, and `uv run` executes inside it without activating anything.
  `crowdgpt` and `crowdgpt-offline-round` are console commands of that environment. Volunteers
  do not need any of it: the installers and Docker images still use `requirements*.txt`.
- Under uv the desktop window's Qt backend (`pywebview[qt]`) is a default dependency. On Linux
  `pywebview` has no window backend of its own, so `uv run crowdgpt` failed there with "You must
  have either QT or GTK"; `install.sh` already installed Qt for the same reason.
- `ruff` is in the development dependencies. It is not configured or enforced yet.
- CI workflows follow the moved paths (`scripts/`, `docker/`).

**Documentation**

- New: `docs/repo-architecture.md`, `docs/project-architecture.md`, `docs/PROFILING-MEMORY-USAGE.md`,
  `docs/guides/autoupdate.md`, `docs/guides/dev-mode.md`, `docs/guides/repair-mode.md`,
  `docs/TUNING-MODEL-ARCHITECTURE.md`, `docs/TUNING-MODEL-TRAINING.md`,
  `docs/TUNING-MODEL-JUDGING.md`, and "Run locally through UV" in the README.
- New: `docs/for-agents/decision-records/`, one record per design decision of this change (what was
  decided, why, what else was considered, what it costs, how sure the reason is), for agents and
  contributors to read before changing that code and for the maintainer to confirm. All are `proposed`.
- Updated for the new paths: `SECURITY.md`, `DOCKER.md`, `docs/ARCHITECTURE.md`,
  `docs/ROCM_TUNING.md` and the NG and HiveMind documents.
- `docs/review/` holds an audit of the documentation (every change and client module mapped to the docs that explain it, 151 numbered questions, 9 contradictions between docs and code) and `scripts/review_refs.py`, which verifies it; each question that has a decision record in `docs/for-agents/decision-records/` links it as a proposed answer; it changes no behaviour and answers no question itself (three of its contradictions were already fixed in the docs when #256 and 4.38 landed).

### Verification

| Check | Result |
|---|---|
| Weight hash of a seeded 4-step run, before and after the split | identical |
| Throughput, old against new client, ROCm bf16, two runs each | 4,973 and 4,939 against 4,935 and 4,911 tok/s |
| One full real task on ROCm (861 steps, bf16) at the code before the fetch retries were added, profiler on, upload replaced by a capture | completed, 5,652 tok/s, delta encoded, no out-of-memory event |
| Update from a single-file install, simulated with a locally signed release | 145 files fetched and verified; a second start makes no request; a tampered file refused |
| Update with network faults injected (manifest unreachable, failure mid-download, kill mid-write, releases out of step) | recovers by itself in every case; 21 tests |
| Offline rounds: small model in eight variants, real model in bf16 and fp32 | all pass |

Not verified: Windows, macOS, NVIDIA GPUs, the desktop window, DirectML, Intel XPU, the real CDN,
the CI workflows, and an upload accepted by
the real coordinator (no unreleased code was allowed to submit).

### Found on the way, not fixed here

- On a ROCm card (gfx1201), an fp32 task runs about 13 times slower than bf16 (one block's
  forward pass: 80 ms against 2.9 ms). Addressed in #259.
- In fp32 the client reserved 14.25 GB against a 13.79 GB budget on a 16 GB card. Addressed in #274.
- After a round, the card can still report the client's released memory as in use; the next
  start in the same process then waits for "other programs" to free it.
- When the host-RAM guard refuses a placement outside a cohort, the client fetches the task and the
  weights and builds the model again every 10 s, with no back-off; a model build that runs out of
  memory does the same.

A round that raises is logged and the headless client still exits 0: that is intended, a failed
round is not a failure of the client (non-zero codes are for the client itself failing).
