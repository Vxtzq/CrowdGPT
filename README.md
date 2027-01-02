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
  <a href="https://crowdgpt.net/docs/">Documentation</a> ·
  <a href="https://discord.gg/2Shwqj3Xpx">Discord</a> ·
  <a href="./docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="./docs/DATA.md">Training Data</a> ·
  <a href="https://github.com/Vxtzq/CrowdEval">Benchmarks</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/License-GPL--3.0-green?style=for-the-badge">
  <img src="https://img.shields.io/github/v/tag/Vxtzq/CrowdGPT?sort=semver&style=for-the-badge&label=Version&color=green">
  <a href="https://discord.gg/2Shwqj3Xpx"><img src="https://img.shields.io/badge/Discord-Join%20Server-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <img src="https://img.shields.io/endpoint?style=for-the-badge&url=https%3A%2F%2Fhuggingface.co%2FCrowdGPT%2FCrowd-v1.7%2Fraw%2Fmain%2Fbadge_tokens.json" alt="Tokens Processed">
</p>

CrowdGPT trains a language model on computers lent by volunteers. This repository holds the client: the desktop app, the headless and browser modes, the installers and the Docker images. The coordinator that hands out tasks and merges the results is [CrowdGPT-Server](https://github.com/Vxtzq/CrowdGPT-Server).

## How it works

The client asks the coordinator for a task and joins a pool with another volunteer whose machine trains at a similar speed. Both download the current weights of [Crowd-v1.7](https://huggingface.co/CrowdGPT/Crowd-v1.7) from Hugging Face, train on the same slice of the dataset with the same seed and step count, and upload their weight delta in chunks. The coordinator compares the two deltas, applies them to the global model and publishes the new weights for the next tasks.

The client never runs code sent by the coordinator. It receives weights and data only, and new code reaches it as a client release signed with the maintainer's key (see [Updates](#updates)).

Crowd-v1.7 has about 1.01B parameters: a 661M-parameter core and a 350M-parameter lookup table (the engram). The core has 20 blocks. The 8 in the middle run twice and mostly use Gated DeltaNet, and the first and last 6 use full attention, so the model works as 28 layers. It has its own tokenizer of 65,536 tokens and reads 4,096 tokens at a time. Crowd-v1.6, the previous model, had 658M parameters, 24 layers and the Qwen3 tokenizer. Details are on [The model](https://crowdgpt.net/docs/the-model/) and in [ARCHITECTURE.md](./docs/ARCHITECTURE.md).

<p align="center">
  <img
    src="./docs/benchmarks/benchv17.webp"
    alt="Crowd-v1.7 benchmark results at step 1680"
    width="100%"
    style="width: 100%; max-width: 100%; height: auto; display: block; border-radius: 12px;"
  >
</p>

These are the results of Crowd-v1.7 at step 1680 (14.11B tokens), next to Crowd-v1.6, Qwen3.5-0.8B, Qwen3-0.6B and Pythia-1B. They measure general English, not reasoning. They are run with [CrowdEval](https://github.com/Vxtzq/CrowdEval).

## Requirements

| Hardware | PyTorch backend | Notes |
|---|---|---|
| NVIDIA | CUDA | GTX 10xx and older get the cu126 build; the installer picks it from the card's compute capability |
| AMD | ROCm or DirectML | ROCm on Linux. On Windows, ROCm for supported cards and DirectML for the rest |
| Intel Arc | XPU | |
| Apple Silicon | MPS | |
| No supported GPU | CPU | Works, but slowly |

- Python 3.11. The installers download it with [uv](https://docs.astral.sh/uv/), so it does not need to be installed first.
- git.
- About 8 GB of disk for the Full install: 6 GB for the program and PyTorch, 2 GB for the model. The Flash install stays under 1 GB, plus the model.
- The engram table adds about 1.4 GB of RAM (`--no-engram` turns it off). Layers that do not fit in VRAM are kept in RAM and streamed to the GPU.
- On Windows, Crowd-v1.7 needs Triton for its fast kernels. Without it, training is several times slower ([#407](https://github.com/Vxtzq/CrowdGPT/issues/407)).

More on [Requirements](https://crowdgpt.net/docs/requirements/).

## Install

Linux and macOS:

```bash
curl -sSL https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/install.sh | bash
```

Windows:

```
cmd /c "curl.exe -fsSL -o install.bat https://raw.githubusercontent.com/Vxtzq/CrowdGPT/main/install.bat && install.bat"
```

The installer first asks for Flash or Full. Full is the PyTorch client this page describes, about 6 GB installed. Flash installs `crowdgpt-burn`, an experimental trainer written in Rust with [Burn](https://burn.dev), under 1 GB and slower than Full. It is offered only where a `crowdgpt-burn` build is published, which today is Linux x86_64. In Full mode the installer detects the GPU, installs the matching PyTorch build in its own environment, and adds a `crowdgpt` command and a desktop or Start menu shortcut. On Linux and macOS the command is in `~/.local/bin`; on Windows `crowdgpt.cmd` and `crowdgpt-uninstall.cmd` are in `%LOCALAPPDATA%\CrowdGPT\bin`, which the installer adds to your user PATH (open a new terminal to use it). On a machine without a display, pass `--headless` to `install.sh`; `--backend` forces a backend.

| OS | Install folder |
|---|---|
| Linux | `~/.local/share/crowdgpt` |
| macOS | `~/Library/Application Support/CrowdGPT` |
| Windows | `%LOCALAPPDATA%\CrowdGPT` |

The login, settings and downloaded weights are in `checkpoints/` inside that folder, and the log is `logs/client.log`. `crowdgpt-uninstall` removes the install (on Windows, so does Settings > Apps > CrowdGPT); `--keep-data` keeps `checkpoints/` and `logs/`. Older Windows installs have no `crowdgpt` command yet — auto-update does not add it; run the installer once to add the command and its PATH entry. Installs from before 6 December 2026 have an older uninstaller that always deletes `checkpoints/`: run the installer once to replace it. See [Files](https://crowdgpt.net/docs/files/) and [Uninstall](https://crowdgpt.net/docs/uninstall/).

### Docker

Images for CPU, NVIDIA, AMD ROCm (one per GPU family) and Intel Arc are built by this repository's workflows and published to `ghcr.io/vxtzq/crowdgpt`. On NVIDIA, with the NVIDIA Container Toolkit:

```bash
docker run -d --name crowdgpt --init --restart unless-stopped --stop-timeout 120 --shm-size 8g \
  --network host --gpus all -v crowdgpt-data:/data -e CROWDGPT_BACKEND=cuda \
  ghcr.io/vxtzq/crowdgpt:cuda-latest
docker exec -it --user crowd crowdgpt python client.py --login --user YOUR_USERNAME
docker restart crowdgpt
docker logs -f crowdgpt
```

The commands for the other backends, the AMD tags, building the image locally (`./docker/run.sh auto build`) and the web UI are in [DOCKER.md](./DOCKER.md) and on [Docker](https://crowdgpt.net/docs/docker/).

### From source

[uv](https://docs.astral.sh/uv/) sets up the environment from `pyproject.toml` and `uv.lock`:

```bash
git clone https://github.com/Vxtzq/CrowdGPT.git
cd CrowdGPT
uv sync --extra cuda                  # one of cuda, rocm, xpu, cpu (see below)
uv run crowdgpt --no-update           # same options as python client.py
```

| Hardware | Extra |
|---|---|
| NVIDIA | `cuda` |
| AMD on Linux | `rocm` |
| Intel Arc | `xpu` |
| CPU, Apple Silicon | `cpu` |

The app window and the web dashboard need no extra. AMD on Windows (DirectML) is not covered by uv; use `install.bat` there. Run `uv sync` again after a `git pull`. `--no-update` keeps a newer release from replacing the files you are working on.

`uv run crowdgpt-offline-round` plays one complete round (task, weights, data, training, delta, upload) against a fake coordinator on localhost, with no account and no network; `--profile full` uses the real model from the cached weights, and `--help` lists the scenarios.

## Run

`crowdgpt` opens the app. Without a display:

```bash
crowdgpt --login --user NAME          # asks for the password and saves the session
crowdgpt --headless                   # trains with the saved session
crowdgpt --headless --anon            # trains without an account
crowdgpt --web --no-browser           # dashboard on http://127.0.0.1:8765
```

| Option | Environment variable | Effect |
|---|---|---|
| `--user NAME --password ...` | `CROWDGPT_PASSWORD`, `CROWDGPT_TOKEN` | Credentials for a headless run; prefer the password prompt of `--login` |
| `--register --user NAME --email ...` | | Creates an account and saves the session |
| `--gpus 0,1`, `--gpus all` | | Trains each task on several GPUs as one client (also in Settings) |
| `--gpu N` | `CROWDGPT_GPU` | Runs this process as a separate client on GPU N. Works with PyTorch and `v2-cuda`, `v2-rocm`, `v2-vulkan`, not with `rs-*`, `burn-*` or `v2-metal` (since 4.69 the client stops with a message) |
| `--vram-gb N` | `CROWDGPT_VRAM_GB` | VRAM the client plans to use |
| `--no-engram` | `CROWDGPT_ENGRAM=0` | Does not train the engram table |
| `--no-update` | `CROWDGPT_NO_UPDATE=1` | Skips the update check |
| `--doctor` | | Read-only check of the install, hardware and network; `--json` for a report |

`crowdgpt --help` lists every option. The rest are described on [Command line](https://crowdgpt.net/docs/command-line/), [Environment variables](https://crowdgpt.net/docs/environment-variables/) and [Several GPUs](https://crowdgpt.net/docs/several-gpus/).

### SENECA Lab

For **SENECA Lab** in a browser, run `crowdgpt --web --no-browser --web-auth token`
and open the private link printed at startup. After login, choose **SENECA Lab**
to run Speed or Async on the client machine. [Web UI settings](DOCKER.md#seneca-lab)
explain when the tab appears.

For **Async training**, select **Async device** in the desktop or authenticated Web UI.
GPU BF16 remains the default. Experimental FP32 works with an existing PyTorch
environment on older CUDA or ROCm GPUs (requires bitsandbytes), Apple Silicon
(MPS) or CPU. CPU and MPS need 20 GiB of free system memory. Allow 14 GiB of
free disk space and up to three hours per block on slower devices. Check the
monthly limit before starting. CPU use always requires an explicit selection.

FP32 skips GPU benchmarks. Choose **Settings → Before training → Peer cross-checks**
to train or verify blocks for another participant. This also shares your backend,
memory tier, rounded throughput and block progress with the Lab. To resume an
interrupted upload, choose the same device and peer setting again.

### Full SENECA benchmark

In **SENECA Lab → Speed**, tick **Add the full benchmark (24 + 600 microsteps)**. Leaving this
off keeps the short Speed test local. The client fetches the verified test
package automatically and asks before installing optional dependencies.

After calibration, the 24 and 600 microstep runs each start from the same
checkpoint. The 600 microstep stage allows up to three hours per attempt.
Check the monthly limit in **Options** before starting. Setup and transfers
count towards it. If interrupted, select the same option again to retry the
unfinished stage. A new run after submission gets a separate receipt.

The full test asks for consent to send measurements and two compressed
updates (around 170 MB) to SENECA for private comparison against the R9700.
It can send limited diagnostics if a stage fails. It does not update the
community model or publish the results.

### Updates

The client checks for a release at start and between tasks. With an `rs-*`, `burn-*` or `v2-*` backend all tasks run in one engine process, so it checks when that process stops on its own, for example after the server refuses the version. It installs a release only when `docs/version.txt` carries a valid signature from the maintainer's key and every file matches its hash, so a compromised repository or account cannot push code to clients. The app asks first; headless and web runs update on their own unless `CROWDGPT_UPDATE_POLICY=off` is set. See [Updates](https://crowdgpt.net/docs/updates/) and [SECURITY.md](./SECURITY.md).

Pull requests go to `main`, so a checkout of `main` is usually a development build. The `release` branch holds signed releases only; the installers, the updates and the release images use it. Clients up to 4.36 still update from `main`.

### Troubleshooting

Run `crowdgpt --doctor` first. If the log, the dashboard or `--doctor` says "dev mode" although you changed nothing, some file differs from the signed release (an antivirus, a sync tool or a `git pull` in the install folder can do that): `crowdgpt --repair`, or the Repair button of the notice, downloads the files that differ and checks each against the signed release before writing it. Common cases (waiting for a pool, GPU not used, out of memory) are on [Troubleshooting](https://crowdgpt.net/docs/troubleshooting/).

## Project structure

| Path | Contents |
|---|---|
| `client.py` | Entry point: the version, updates and repair, and the start of the `crowdgpt/client/` package |
| `crowdgpt/client/` | The client: `app/` (command line, app, web dashboard, doctor), `core/`, `device/` (GPU detection and memory), `model/`, `training/` (training loop, low-VRAM mode, opt-in training rules) and `transfer/` (coordinator protocol, downloads, uploads, delta codecs) |
| `client.html` | The app and web dashboard |
| `pyproject.toml`, `uv.lock` | Dependencies and the `crowdgpt` commands |
| `install.sh`, `install.bat`, `installer.py`, `installer_bootstrap.py`, `uninstall.py` | Installers and uninstaller |
| `crowdgpt_burn/`, `burn_gui.py` | The Rust Burn trainer of the Flash install and its window ([DIFFERENCES.md](./crowdgpt_burn/DIFFERENCES.md)) |
| `docker/` | Container images and compose files |
| `tests/` | Test suite |
| `scripts/` | Release signing (`sign.py`), the offline round, benchmarks and evaluation scripts |
| `docs/` | The [crowdgpt.net](https://crowdgpt.net) website (GitHub Pages) and design notes |
| `research/`, `experiments/`, `eval/`, `crowdgpt/ng/`, `crowdgpt/research/`, `crowdgpt/hivemind/` | Measurements and prototypes for later models; the client does not import them |

The opt-in training rules (`--paradigm`), sparse deltas and multi-token prediction are off by default. Their switches and measurements are in [research/V2_PARADIGMS.md](./research/V2_PARADIGMS.md) and [research/V2_TRANSFER.md](./research/V2_TRANSFER.md).

## Testing

```bash
uv run pytest
```

`pyproject.toml` runs the suite on one worker per core. CI runs two jobs on every push and pull request: `checks` (compiles the code, runs the tests with torch stubbed, parses the shell scripts, validates the compose files, checks that website changes reach `docs/` and that the release signature matches the client files) and `unit-tests-torch` (the suite with CPU PyTorch, with coverage).

A release bumps `CLIENT_VERSION` in `client.py`, re-signs `docs/version.txt` with `python3 scripts/sign.py` and goes out with one push, `git push --atomic origin main main:release`, so `release` never lags behind. Only the maintainer holds the key.

## Contributing

Pull requests are welcome; [Contribute code](https://crowdgpt.net/docs/contribute-code/) describes the layout and the checks. A change that people will notice brings a short note in `changes/next/` ([changes/README.md](./changes/README.md)), which goes into [CHANGELOG.md](./CHANGELOG.md) and the [changelog page](https://www.crowdgpt.net/changelog/) when the next version is signed. Training data is added through pull requests as described in [docs/DATA.md](./docs/DATA.md). Report bugs with the issue template, including the client version and `logs/client.log`. Report security problems through GitHub's private vulnerability reporting, not in public issues. Questions go to [Discord](https://discord.gg/2Shwqj3Xpx).

## Code Signing Policy

Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

Official Windows installer executables are built automatically on GitHub-hosted runners from `main` in this repository and signed through SignPath. See [docs/CODE_SIGNING_POLICY.md](./docs/CODE_SIGNING_POLICY.md) for team roles, build provenance, and privacy details.

## License

GPL-3.0. See [LICENSE](./LICENSE).
