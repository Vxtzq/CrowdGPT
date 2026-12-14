<p align="center">
  <a href="https://crowdgpt.net">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/docs/logo-dark.webp">
      <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/docs/logo-light.webp">
      <img
        src="https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/docs/logo-light.webp"
        alt="CrowdGPT"
        width="100%"
        style="width: 100%; max-width: 100%; height: auto; display: block; border-radius: 12px;"
      >
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://crowdgpt.net">Website</a> ·
  <a href="https://discord.gg/2Shwqj3Xpx">Discord</a> ·
  <a href="./docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="./docs/DATA.md">Training Data</a> ·
  <a href="https://github.com/Vxtzq/CrowdEval">Benchmarks</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/License-GPL--3.0-green?style=for-the-badge">
  <img src="https://img.shields.io/badge/Version-v4.28-green?style=for-the-badge">
  <a href="https://discord.gg/2Shwqj3Xpx"><img src="https://img.shields.io/badge/Discord-Join%20Server-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <img src="https://img.shields.io/endpoint?style=for-the-badge&url=https%3A%2F%2Fhuggingface.co%2FVxtzq%2FCrowd-v1.6%2Fraw%2Fmain%2Fbadge_tokens.json" alt="Tokens Processed">
</p>

<p align="center">
  <strong>The best 0$ AI.</strong>
</p>

# 📢 CrowdGPT v4.29 changelog
**Crowd-v1.6 is learning properly. We are already getting convincing results on benchmarks.**
- Implemented SparseLoCo to support 100+ clients without blowing up disk
- Merged many pull requests
- Revamped the client UI
- Multi-GPU in GUI client support
  
## Crowd-v1.6 training run started 🥳
Train as much as you want.
- Five training paradigms, multi-token prediction, and two
  ways to send less over the wire. Everything below is **opt-in** - with no flags
  and no environment variables the client behaves exactly as it did in v1, so a
  v1.5 coordinator still serves v1 volunteers.

# 📊 Crowd-v1.6 Benchmarks
<p align="center">
  <a href="https://crowdgpt.net">
    <picture>
      <img
        src="https://raw.githubusercontent.com/Vxtzq/CrowdGPT/refs/heads/main/docs/benchmarks/benchmarks3.webp"
        alt="CrowdGPT"
        width="100%"
        style="width: 100%; max-width: 100%; height: auto; display: block; border-radius: 12px;"
      >
    </picture>
  </a>
</p>

**Disclaimer: This does not mean Crowd-v1 is an intelligent model. It just means it is good at general english** (these benchmarks are generally not hard)

## What is CrowdGPT?

CrowdGPT is a **project for training arbitrary big LLMs** using volunteered compute.

Instead of one datacenter doing all the work, CrowdGPT distributes training across participating machines.

**All of this working without money, API keys or any centralized GPU clusters.**

### How it works

1. The client asks the server for a task and is placed in a pool of volunteers with compatible hardware (currently 2, `poolSize` in `/fl/round_status`).
2. It downloads the current weights from Hugging Face and trains on its shard of the dataset. All members of a pool get the same shard, seed and step count.
3. It uploads the weight delta. The server merges the deltas into the global model at the end of the round. Comparing a pool's deltas to drop outliers is not on yet (`objectiveGate` in `/fl/round_status`).
4. The new weights are published to [Vxtzq/Crowd-v1](https://huggingface.co/Vxtzq/Crowd-v1) and the next round starts.

The current model, Crowd-v1, is a 658M-parameter decoder (24 layers, 2048-token context, Qwen3 tokenizer) with an engram lookup table. The client runs no code from the server: it only receives weights and data. New code reaches your machine through the client's own update from this repo, see [Updates](#updates). More in [ARCHITECTURE.md](./docs/ARCHITECTURE.md).

## 💻 Supported hardware

| Hardware | Backend | Notes |
|---|---|---|
| NVIDIA | CUDA | GTX 10xx and older need the cu126 PyTorch build. 8-bit optimizer via `bitsandbytes` |
| AMD | ROCm or DirectML | ROCm on Linux. On Windows, ROCm for supported GPUs and DirectML for the rest |
| Intel Arc | XPU | |
| Apple Silicon | MPS | |
| Anything else | CPU | Works, but slow |

The installer detects the hardware and installs the matching PyTorch build. Small GPUs work too: layers that don't fit in VRAM are kept in RAM and streamed in. Training the engram table adds about 1.4 GB of RAM (`CROWDGPT_ENGRAM=0` turns it off).

# Installation

## ⚡ Quick installation (one command)

For Linux/MacOS

```bash
curl -sSL https://raw.githubusercontent.com/Vxtzq/CrowdGPT/release/install.sh | bash
```

For Windows

```
cmd /c "curl.exe -fsSL -o install.bat https://raw.githubusercontent.com/Vxtzq/CrowdGPT/release/install.bat && install.bat"
```

## 🐳 Docker (Linux - NVIDIA, AMD ROCm, Intel Arc, CPU)

### Run a prebuilt image (Use at your own risk, images are third party)

Choose one command for your backend. Docker downloads the image on first use.

```bash
# CPU
docker run -d --name crowdgpt --init --restart unless-stopped --stop-timeout 120 --shm-size 8g --network host -v crowdgpt-data:/data -e CROWDGPT_BACKEND=cpu ghcr.io/vxtzq/crowdgpt:cpu-latest

# NVIDIA CUDA (requires NVIDIA Container Toolkit)
docker run -d --name crowdgpt --init --restart unless-stopped --stop-timeout 120 --shm-size 8g --network host --gpus all -v crowdgpt-data:/data -e CROWDGPT_BACKEND=cuda ghcr.io/vxtzq/crowdgpt:cuda-latest

# AMD ROCm (replace rocm-gfx120x-latest with your GPU family's tag from the table below)
docker run -d --name crowdgpt --init --restart unless-stopped --stop-timeout 120 --network host --ipc=host --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined --ulimit memlock=-1 -v crowdgpt-data:/data -e CROWDGPT_BACKEND=rocm -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:False -e MIOPEN_CUSTOM_CACHE_DIR=/data/cache/miopen -e HIP_CACHE_DIR=/data/cache/hip ghcr.io/vxtzq/crowdgpt:rocm-gfx120x-latest
```

AMD images are built for one GPU family each. Pick the tag for your card:

| AMD GPU | Tag |
|---|---|
| RX 6000 series, Steam Deck, Ryzen 6000 / 7000 iGPUs (RDNA2) | `rocm-gfx103x-latest` |
| RX 7000 series, Radeon 780M / 760M iGPUs (RDNA3) | `rocm-gfx110x-latest` |
| Ryzen AI 300 and Ryzen AI Max iGPUs (RDNA3.5) | `rocm-gfx115x-latest` |
| RX 9060 / 9070 series (RDNA4) | `rocm-gfx120x-latest` |

For other AMD GPUs, [build from source](#build-from-source). The ROCm command uses `--ipc=host` instead of `--shm-size`; see [AMD ROCm](./DOCKER.md#3-amd-rocm) for why, for Podman, and for the Compose file.

The `xpu-test` tag becomes available after the first successful manual test build. GPU acceleration on Intel Arc is still unverified.

```bash
docker run -d --name crowdgpt --init --restart unless-stopped --stop-timeout 120 --shm-size 8g --network host --device /dev/dri --security-opt seccomp=unconfined -v crowdgpt-data:/data -e CROWDGPT_BACKEND=xpu ghcr.io/vxtzq/crowdgpt:xpu-test
```

Follow the logs. Press `Ctrl+C` to close the log view.

```bash
docker logs -f crowdgpt
```

To sign in to CrowdGPT, enter your password at the prompt. After a successful login, restart the container to load the saved session. See [Accounts & Authentication](./DOCKER.md#4-accounts--authentication) for other login options.

```bash
docker exec -it --user crowd crowdgpt python client.py --login --user YOUR_USERNAME
docker restart crowdgpt
```

#### Update or remove the container

The client inside the container updates itself: it installs signed client releases as they come out and keeps them in the `crowdgpt-data` volume. See [Updating CrowdGPT](./DOCKER.md#7-updating-crowdgpt).

Pull a new image now and then for new dependencies. Pull the same tag you used to start the container. This example uses CUDA.

```bash
docker pull ghcr.io/vxtzq/crowdgpt:cuda-latest
```

Stop and remove the container.

```bash
docker stop crowdgpt
docker rm crowdgpt
```

Then rerun the matching `docker run` command above. Reuse the `crowdgpt-data` volume to keep your saved login, checkpoints, and downloaded weights.

To remove the downloaded image, use the tag you ran. Here is the command for CUDA.

```bash
docker image rm ghcr.io/vxtzq/crowdgpt:cuda-latest
```

To also delete the saved login, checkpoints, and downloaded weights, remove the volume.

```bash
docker volume rm crowdgpt-data
```

### Build from source

Use this method for AMD GPUs without a prebuilt image (e.g. RX 5000, Vega, Instinct), or to build the image yourself.

```bash
git clone https://github.com/Vxtzq/CrowdGPT.git
cd CrowdGPT
./docker/run.sh auto build
./docker/run.sh auto up -d
./docker/run.sh auto logs -f
```

`./docker/run.sh` auto-detects NVIDIA CUDA, AMD ROCm, Intel XPU, or CPU and persists checkpoints and downloaded weights in a `/data` volume across image rebuilds. See [DOCKER.md](./DOCKER.md) for account configuration, non-toolkit NVIDIA hosts, and backend overrides.


## 🛠️ Manual Installation
```bash
git clone https://github.com/Vxtzq/CrowdGPT.git
cd CrowdGPT
pip install -r requirements.txt
python client.py
```

# ▶️ Running

The installer adds a `crowdgpt` command and a desktop / Start Menu shortcut. The app opens a window by default.

On a server or over SSH, run without a window:

```bash
crowdgpt --headless                      # reuses the login saved by the app
export CROWDGPT_PASSWORD= "<your password>"
crowdgpt --headless --user NAME
crowdgpt --headless --anon               # train without an account
crowdgpt --headless --rounds 5           # stop after 5 rounds
```

To use the dashboard in a browser instead of the window, run `crowdgpt --web` (add `--no-browser` on a server, then open the printed address). See [Web UI](./DOCKER.md#5-web-ui) for the settings and remote access.

### Several GPUs in one machine

In the window or the web UI, open **Settings** and tick the GPUs to use. They share each task and count as one client, from the next task on. Without the window, `--gpus` does the same:

```bash
crowdgpt --headless --gpus 0,1    # or --gpus all
```

Each card gets the same share of a task, so this is best with equal cards: a slow one holds the others back, and NVIDIA cards of different generations train in fp32 together.

To run the cards as separate clients instead, each with its own task, log in once, then start one headless process per GPU from the same install:

```bash
crowdgpt --headless --gpu 0      # terminal 1
crowdgpt --headless --gpu 1      # terminal 2
```

`--gpu N` (or `CROWDGPT_GPU=N`) picks the CUDA, ROCm or XPU device and gives that process its own device id, derived from the install's id and the card's UUID (or its index), so the coordinator counts each GPU as a separate client. Its delta and resume files go to `checkpoints/gpu-<last 8 characters of its id>/`; the login, settings and weight cache stay shared. With `--web`, GPU N's page listens on port 8765 + N unless `--web-port` is set. Your own GPUs never share a pool (one account per pool); each joins pools with other volunteers. Anonymous clients are told apart by IP address, so this needs an account. Without `--gpu` nothing changes.

Create an account without opening the desktop app:

```bash
crowdgpt --register --user NAME --email you@example.com
# prompts for the password without echoing it

crowdgpt --register --user NAME --email you@example.com --password '...'
```

Prefer the hidden prompt. Passing `--password` is intended for automation and may
leave the value in shell history or the process list. Registration saves the session
token in `checkpoints/auth_token.json`, so the next `crowdgpt --headless` run can
reuse it. Registration exits without training.

Log in to an existing account and save the session, again without the desktop app:

```bash
crowdgpt --login --user NAME
# prompts for the password without echoing it
```

`--login` also accepts `CROWDGPT_PASSWORD` or `--password`, with the same caveat as above. It saves the session in `checkpoints/auth_token.json` and exits without training.


## Run locally through UV

[uv](https://docs.astral.sh/uv/) sets up the environment from `pyproject.toml` and `uv.lock`, and
runs the client from a checkout. This is meant for working on the code; to simply contribute
compute, the one-command installer above is easier.

**1. Install uv** (once)

| Platform | Command |
|---|---|
| Linux, macOS | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Windows (PowerShell) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |

**2. Install the project and its dependencies** (from the repository root; creates `.venv/`)

| Platform | Command |
|---|---|
| Linux, NVIDIA | `uv sync --extra cuda` |
| Linux, AMD (ROCm) | `uv sync --extra rocm` |
| Linux, Intel Arc | `uv sync --extra xpu` |
| Linux, no GPU | `uv sync --extra cpu` |
| macOS (Apple Silicon uses its GPU through this build) | `uv sync --extra cpu` |
| Windows, NVIDIA | `uv sync --extra cuda` |
| Windows, Intel Arc | `uv sync --extra xpu` |
| Windows, no GPU | `uv sync --extra cpu` |

Pick exactly one of `cpu`, `cuda`, `rocm`, `xpu`. The web UI and the desktop window need no
extra: their packages, including the window's Qt backend (about 200 MB), are installed with the
project. Run the same command again after a `git pull` to update the
environment. Windows with an AMD GPU (DirectML) is not covered: use `install.bat` there.

**3. Run the client** (same on every platform; the arguments are those of `python client.py`)

| Purpose | Command |
|---|---|
| Terminal, without an account | `uv run crowdgpt --headless --anon` |
| Terminal, with your account | `uv run crowdgpt --headless --user YOUR_USERNAME` (password from `--password` or the `CROWDGPT_PASSWORD` variable) |
| Web UI | `uv run crowdgpt --headless --web` |
| Desktop window | `uv run crowdgpt` |
| Diagnostics | `uv run crowdgpt --doctor` |
| Tests | `uv run pytest` |
| One complete round offline, small model on the CPU | `uv run crowdgpt-offline-round` |
| The same with the real model, from the weights the client has cached | `uv run crowdgpt-offline-round --profile full` |

`uv run` uses the extras chosen in the last `uv sync`.

`crowdgpt-offline-round` starts a fake coordinator on localhost and runs the unmodified client
against it for one round: task, weights, data, training, delta, upload. It needs no account and
no network, and nothing leaves the machine. `--scenario` replays a misbehaving coordinator (a lost
chunk, a 503, a refusal); `--help` lists the options. Run `uv sync` once after a `git pull` that
adds the command.

**4. Docker** does not use uv: the image installs its own dependencies. On a Linux host, from the
repository root (`auto` detects the GPU; or name it: `cuda`, `rocm`, `xpu`, `cpu`):

| Purpose | Command |
|---|---|
| Build the image | `./docker/run.sh auto build` |
| Start | `./docker/run.sh auto up -d` |
| Follow the logs | `./docker/run.sh auto logs -f` |
| Rebuild after `git pull` and restart | `./docker/run.sh auto build && ./docker/run.sh auto up -d --force-recreate` |
| Apply changed `.env` settings | `./docker/run.sh auto up -d --force-recreate` |
| Stop | `./docker/run.sh auto down` |

A running container also updates its own client between rounds, without a rebuild. See
[DOCKER.md](DOCKER.md) for prebuilt images, accounts and the web UI.

## Files, logs and settings

The CrowdGPT Windows installation is located at `C:\Users\<User>\AppData\Local\CrowdGPT`

The CrowdGPT Linux installation is located at `~/.local/share/crowdgpt`

The CrowdGPT MacOS installation is located at `~/Library/Application Support/CrowdGPT`

Client logs and project files are in these folders.

### Uninstall

Run `crowdgpt-uninstall` (on Windows: Settings → Apps → CrowdGPT). It removes the install folder, the `crowdgpt` command and the shortcuts. `--keep-data` keeps `checkpoints/` (login, downloaded weights) and the settings, `--dry-run` only prints what it would remove.

Installs from before December 6, 2026 have an older `crowdgpt-uninstall` that ignores these options and always deletes everything, `checkpoints/` included ([#248](https://github.com/Vxtzq/CrowdGPT/issues/248)). Run the installer again first: it keeps `checkpoints/` and replaces the uninstaller.

### Diagnostics

CrowdGPT also records logs in `logs/client.log` next to the installation, or in the persistent data
directory when `checkpoints` is a symlink. The log rotates at 5 MiB with three backups. Set
`CROWDGPT_LOG_FILE=0` to disable it, or use `CROWDGPT_LOG_LEVEL`, `CROWDGPT_LOG_MAX_BYTES`,
and `CROWDGPT_LOG_BACKUPS` to adjust the defaults.

Before reporting a launch or training problem, run the read-only environment check:

```bash
crowdgpt --doctor
crowdgpt --doctor --json > doctor.json
```

It checks the client version and paths, OS/Python/architecture, CPU/RAM/disk and
checkpoint writability, Python package versions, available and requested backends,
GPU names/VRAM/architecture compatibility, the memory/batch/optimizer plan, whether a
saved session is present, the signed update manifest, Hugging Face and coordinator
reachability, and a tiny device matmul. Tokens and passwords are never printed.
`--doctor` does not apply updates or start training. It exits `1` only for blocking
failures; warnings are reported without failing the command. `--server`, `--backend`,
and `--vram-gb` are honored for the checks.
`crowdgpt --help` lists all options. A few settings can also be set through environment variables:

| Variable | Description |
|---|---|
| `CROWDGPT_TOKEN` / `CROWDGPT_PASSWORD` | Credentials for headless runs |
| `CROWDGPT_EMAIL` | Email for `--register` |
| `CROWDGPT_VRAM_GB` | Same as `--vram-gb` |
| `CROWDGPT_LOW_VRAM` | Low-VRAM mode for NVIDIA (CUDA) cards with about 2 GB: attention in 64-query tiles, the vocabulary weight in RAM, CPU AdamW in chunks, and a 768 MiB CUDA reserve. It starts self-tests and is on automatically for the GeForce MX250, when `VRAM ≤ 2 GB` is selected (or `--vram-gb 2`), and after a cohort round on a CUDA card up to 4 GB runs out of GPU memory. `1` forces it on, `0` turns it off. Only the MX250 has been tested on real hardware |
| `CROWDGPT_OPTIM_OFFLOAD` | `auto` (default), `1` or `0`. Keeps AdamW state for GPU-resident parameters in host RAM so small cards keep the head and more blocks on the GPU. `auto` uses it on CUDA with fp32 AdamW when it improves the placement and enough RAM is free (~12 GB); `1` always (CUDA + fp32 AdamW); `0` off |
| `CROWDGPT_ENGRAM=0` | Don't train the engram table (same as `--no-engram`) |
| `CROWDGPT_HOST_RAM_GUARD` | `1` (default) or `0`. Refuses placements and VRAM-degrade rungs whose estimated host-RAM footprint (streamed/offloaded weights, grads, optimizer moments, engram, flat weights) would leave less than the reserve free, instead of swapping the OS into a freeze. `0` restores legacy behavior |
| `CROWDGPT_HOST_RAM_RESERVE_GB` | Host RAM (GiB) the guard keeps free; default `2` |
| `CROWDGPT_UNIT_CHECKPOINT_EVERY` | Number of micro-steps between local checkpoints. The default is `0` (off). The client saves after an optimizer step. After a resume, the first save can come sooner. A restart of the same task resumes only when the base optimizers have the same types and parameter shapes. A different split of the parameters across devices (for example after an OOM step-down), optimizer offload, or 8-bit/fp32 mode discards the checkpoint, and the unit starts again. |
| `CROWDGPT_CLIENT_OPTIM` | Inner optimizer: `auto` (default), `adamw`, `sgd`. `auto` picks SGD+Nesterov when the server asks for ≤ 2 optimizer steps per round, because a cold AdamW's first step is `sign(g)` per coordinate and averaging signs across shards is a coin flip |
| `CROWDGPT_CLIENT_LR` | Inner learning rate. Unset = derived from the server's optimizer-step budget |
| `CROWDGPT_CLIENT_LR_RULE` | `linear` (default), `sqrt` or `none`: how the lr scales with the larger batch a shorter round implies |
| `CROWDGPT_CLIENT_LR_REF_STEPS` | `16`: the optimizer steps per round the base lr (`CROWDGPT_CLIENT_BASE_LR`, default `1e-4`) was tuned at |
| — | Micro-batches per optimizer step come from the task payload's `targetAccumSteps` (32 = v1's batch); the client uses it verbatim and reports the actual optimizer-step count it ran |
| `CROWDGPT_CLIENT_ENGRAM_LR` | Engram learning rate, default `1e-4`. Independent of the base lr |
| `CROWDGPT_CLIENT_GRAD_CLIP` | Gradient-clip norm for the base model, default `1.0` |

A round trains the same number of tokens whatever the optimizer-step budget is: the server
sends `crossCheck.targetOptimizerSteps`, and the client groups its 500 micro-steps into that
many optimizer steps (`accum = ceil(500 / targetOptimizerSteps)`) instead of deriving `accum`
from the batch size. The delta then reports `optimizerSteps` and `accum` so the coordinator can
normalise by the steps actually taken.

The headless client opens a full-screen terminal dashboard on a TTY. It shows the same
training metrics as the desktop app: round, step progress, loss graph, tokens/sec, ETA,
download/upload state, recent model predictions, and an activity log. Use `--no-tui`
for plain log lines, or `--tui` to force the dashboard.

While the dashboard is running:

- `s` stops training at the next safe step; press `s` again to start a new round.
- `x` stops after the current task finishes and uploads, instead of aborting it mid-round; press `x`
  again before the round ends to cancel. If no task is in flight, training stops before the next one starts.
- `q` or `Ctrl+C` quits.
- The layout reflows when the terminal is resized. `s`, `x` and `q` are ordinary characters,
  so they do not conflict with `tmux`/`screen` prefix bindings.
- The dashboard needs a normal UTF-8 terminal. It falls back to plain logs on
  `TERM=dumb`/`unknown` and on legacy Windows consoles without VT support; use
  `--tui` to override the auto-fallback. Modern Windows Terminal is the
  recommended Windows host.

### Updates

The client checks for updates on start and between rounds. An update is only installed if its manifest is signed with the maintainer's key, so a compromised repository or account can't push code to clients. `--no-update` (or `CROWDGPT_NO_UPDATE=1`) skips the check. Headless and web runs install signed updates automatically, the desktop app asks first. Set `CROWDGPT_UPDATE_POLICY=off` to stay on the version you have. Details in [SECURITY.md](./SECURITY.md).

**Branches.** `main` is the development branch: every pull request targets it, and a checkout of it is normally a development build (some file differs from the signed release). `release` holds signed releases only; the installers, the client's updates and the release images all use it, and a checkout of it is a release. A release is prepared on `main` (`python3 scripts/sign.py`, commit) and published with one atomic push, `git push --atomic origin main main:release`, so `release` never lags behind `main`'s release commit. Clients up to 4.30 still read `main`: they fetch its manifest, `client.py` and `client.html`, so they update as long as those three are the release's, i.e. right after a release commit and until a change to one of them lands on `main` (other files do not close the window; hold off changes to those files for a while after a release). One that misses that window stays on its version until a later release, or until you reinstall (the installers clone `release`). Reinstalling over an install whose `client.py` or `client.html` the client has updated in place stops with "Local changes detected" (those updates count as local changes): if you edited nothing, run `git -C <dir> stash` (or `git -C <dir> checkout -- .`) and rerun the installer, or delete the folder and install again. A checkout the installer is run from that sits on `main` is a development build: the installer warns, stays on `main`, and tells you to `git checkout release` to follow the releases. The exception is an old install: a clean checkout on `main` whose commit `release` contains (unreleased commits are not in it, so a checkout with work not yet released stays on `main`) counts as the installer's own, so rerunning the installer from inside it switches it to `release`; `git checkout main` takes it back.

**AMD (ROCm) installs update like the others.** Up to version 4.23, a client on a ROCm build of PyTorch skipped the update check unless `CROWDGPT_ROCM_AUTOUPDATE=1` was set, which only the Docker images did, so an install made with `install.sh` stayed on its version without saying so. If you are on 4.23 or older with an AMD GPU outside Docker, update once by hand (run the installer again from outside the install folder, or start the client once with `CROWDGPT_ROCM_AUTOUPDATE=1`); later releases arrive on their own. `CROWDGPT_ROCM_AUTOUPDATE` is now deprecated and the client warns when it is set; to turn updates off, set `CROWDGPT_NO_UPDATE=1` (any backend, in or out of Docker). On ROCm, `CROWDGPT_ROCM_AUTOUPDATE=0` is read as `CROWDGPT_NO_UPDATE=1` for now; other values, and any value on other backends, do nothing.

When releasing a client change, bump `CLIENT_VERSION` in `client.py` (the client's only version number) to a strictly newer value and re-sign `docs/version.txt` (the client fetches `docs/version.txt.sig`). Clients ignore a version they already run, so re-signing the same version will not reach anyone.


## 🔧 Troubleshooting

- **Stuck on "Pool matchmaking (waiting for peers)"**: each round is trained by a pool of clients with compatible hardware and precision. When few people are online, waiting is normal.
- **GPU not used**: check the `Backend:` line in the log. GTX 10xx and older need the cu126 PyTorch build (see `requirements_cuda.txt`). `--backend` forces a specific one.
- **Out of memory**: `--vram-gb` limits how much VRAM the client plans to use. Layers that don't fit are streamed from RAM.
- **"dev mode" although you changed nothing** (a line in the log, a notice at the top of the dashboard, a warning in `--doctor`): some file of the client differs from the signed release. An antivirus, a sync or backup tool, a damaged disk or a `git pull` in the install folder can do that. Put the released files back with `python client.py --repair` (in the installed app, the **Repair** button of the notice does the same, then restarts). It downloads only the files that differ, checks each against the signed release before writing anything, and keeps what it replaces next to it as `<name>.bak`. It works even when the client no longer starts. Nothing is ever repaired without you asking: if you edit the code yourself, ignore the notice.
- **Files**: login, settings and downloaded weights are in `checkpoints/` next to `client.py` (`~/.local/share/crowdgpt` on Linux, `~/Library/Application Support/CrowdGPT` on macOS, `%LOCALAPPDATA%\CrowdGPT` on Windows).


## ⏳ Legacy installation (deprecated)

```bash
git clone https://github.com/Vxtzq/CrowdGPT.git
cd CrowdGPT
```

Install the dependencies for your hardware:

```bash
# NVIDIA
pip install -r requirements_cuda.txt

# AMD
pip install -r requirements_rocm.txt

# Windows / DirectML
pip install -r requirements_directml.txt

# CPU / Apple Silicon
pip install -r requirements.txt
```

Then:

```bash
python client.py
```

---


## 🧠 Contribute

- **Training data** is curated through pull requests. See [`docs/DATA.md`](./docs/DATA.md).
- **Code**: pull requests are welcome. CI checks that the Python files compile and that `install.sh` parses.
- **Bugs**: open an issue with the bug report template, and include the client version and the log.
- **Server**: the coordinator lives in [Vxtzq/CrowdGPT-Server](https://github.com/Vxtzq/CrowdGPT-Server).

### CrowdGPT power-trainers applications are open!! 

Power-trainers can train by themselves, without any checks. Reach a trust-score of 1, and you're eligible. You must've trained on 1B tokens as well (2B+ is better), so we can make sure you won't destroy what you used compute for.

## 📄 License

GPL-3.0. See [LICENSE](./LICENSE).

---

<p align="center">
  <a href="https://crowdgpt.net"><strong>crowdgpt.net</strong></a>
  ·
  <a href="./docs/ARCHITECTURE.md">Architecture</a>
  ·
  <a href="./docs/DATA.md">Data</a>
</p>

# Experimental features
### Choosing a training rule

`--paradigm` (or `CROWDGPT_PARADIGM`) selects how a round is trained and what is
uploaded. Unset means the stock backprop path.

| paradigm | what a volunteer trains | extra switches |
|---|---|---|
| `backprop` | the whole model, ordinary CE | — |
| `solo` | its module, through a local auxiliary head | `CROWDGPT_SOLO_MODULES` (default 2) |
| `relora` | low-rank adapters only, folded into the weight slice on upload | `CROWDGPT_RELORA_RANK` (default 8) |
| `dust` | a random-direction ensemble estimate (no gradients) | `CROWDGPT_DUST_POPULATION`, `CROWDGPT_DUST_SIGMA` |
| `mosaic` | one contiguous slice, aggregated by the server | `CROWDGPT_MOSAIC_SLICES`, `CROWDGPT_MOSAIC_LOCAL_STEPS` |

The upload is the server's flat whole-model layout under every paradigm, so the
coordinator does not need to know which rule a volunteer used. Measured
trade-offs, including which paradigms are *not* worth deploying, are in
`research/V2_PARADIGMS.md`, `research/V2_SCALE_306M.md` and `research/V2_COMPAT.md`.

### Sending less

Two independent knobs, both off by default:

- **Engram rows.** Only the rows carrying `CROWDGPT_ENGRAM_DELTA_MASS` (default
  0.995) of the update mass are uploaded, capped at
  `CROWDGPT_ENGRAM_DELTA_MAX_FRAC` (default 0.10) of the table.
- **Delta codec.** `CROWDGPT_DELTA_CODEC=sparse` sends the top
  `CROWDGPT_SPARSE_FRAC` (default 0.02) of coordinates by magnitude with error
  feedback on the residual (`CROWDGPT_SPARSE_FEEDBACK`, default on); the server
  reconstructs and scatters them (`SPK1` blocks, declared block length). `ngd1`
  is the existing 1-bit sign codec. Measured cost and fidelity per setting are in
  `research/V2_TRANSFER.md` — it is a bandwidth knob with a real fidelity price,
  and **low-rank is the better direction** at equal bytes (0.23 vs 0.94 relative
  error at 4.8 MB), which is why the dense default stays.

### Multi-token prediction

`CROWDGPT_MTP_TOKENS=4` (and optionally `CROWDGPT_MTP_WEIGHT`, default 0.2) adds
prediction heads for the next 4 tokens on top of the next-token loss. The
projections are identity-initialised, live only on the volunteer, and never reach
the wire. Backprop path only — a MOSAIC or SOLO slice has no readout of its own.

### Coordinator side (CrowdGPT-Server)

- `CROWDGPT_OUTER_MOMENTUM` — DiLoCo's outer step (default 0.0 = plain FedAvg).
- `CROWDGPT_ANCHOR_EVERY` + `CROWDGPT_ANCHOR_FACTORY=module:callable` — one
  full-model step on the server every N rounds. This is the only change that beat
  backprop at an equal round budget (306 M: 5.5941 vs 5.7631); leave it off in a
  token-bound deployment.
- The objective cross-check judges submissions on **paired per-window deltas** and
  refuses to pretend when it cannot measure: `/fl/round_status` reports
  `objectiveGate` with levels `unmeasured` / `degraded` / `ok`, and an unmeasured
  gate logs an error every round instead of silently accepting everything.

  
### Pre-flight a coordinator before a real round

`scripts/rocm_client_push.py --url <coordinator> --token <token>` syncs the current
client to the ROCm test box, runs `--doctor`, then `--dry-run` — which exercises
auth and `GET /fl/task?skip_weights=true` and returns before any training or
upload, so exit 0 means a real round will get that far. (Bulk file transfer goes
over `scp`, not the shell helper: an inlined client is ~633 KB and exceeds the
~128 KB per-argument ceiling.)

First real round stays conservative: `--rounds 1 --paradigm backprop
--no-tokenizer --no-update` with **dense** deltas, because a coordinator built
before this branch has no `SPK1` sparse decoder. Then repeat the same round count
with `--paradigm mosaic` to compare.
