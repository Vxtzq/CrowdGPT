# Running CrowdGPT in Docker (NVIDIA / AMD ROCm / Intel XPU / CPU)

The Docker setup runs `client.py` in `--headless` mode with an unprivileged user (`crowd`).

The image holds PyTorch, the GPU runtime and the other dependencies, plus the client at the version it was built with. The client then updates itself. It runs from `/data/client` and installs signed client releases as they come out, so you keep training when a release needs a newer client, without waiting for a new image. See [Updating CrowdGPT](#7-updating-crowdgpt).

State is kept in the `crowdgpt-data` volume mounted at `/data` (`/app/checkpoints` is symlinked to `/data/checkpoints`). It keeps these across rebuilds.

- `checkpoints/auth_token.json` and `checkpoints/device_id.json`
- `checkpoints/selected_backend.json` and `checkpoints/selected_vram.json`
- `checkpoints/hf_weights/` (content-addressed model and engram weights)
- Hugging Face, Torch, CUDA, MIOpen, and SYCL caches

---

## 1. Prerequisites by backend

| Backend | Host requirements | Overlay used by `./docker/run.sh` |
|---|---|---|
| **NVIDIA CUDA** (with toolkit) | NVIDIA driver + [`nvidia-container-toolkit`](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) | `docker/docker-compose.cuda.yml` |
| **NVIDIA CUDA** (no toolkit fallback) | NVIDIA driver only (auto-selected when toolkit is absent, or `CROWDGPT_CUDA_NORUNTIME=1`) | `docker/docker-compose.cuda-noruntime.yml` |
| **AMD ROCm** | `amdgpu` kernel driver exposing `/dev/kfd` and `/dev/dri` (no ROCm install needed on the host; the image brings its own). See [AMD ROCm](#3-amd-rocm) | `docker/docker-compose.rocm.yml` |
| **Intel Arc / Data Center (XPU)** | `i915` or `xe` kernel driver exposing `/dev/dri` | `docker/docker-compose.xpu.yml` |
| **CPU** | Docker Engine + Compose v2 | `docker/docker-compose.cpu.yml` |

The `cuda-noruntime` overlay runs the container in `--privileged` mode so it can create NVIDIA device nodes. Prefer installing [`nvidia-container-toolkit`](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and using the standard `cuda` overlay if possible.

---

## 2. Quickstart

`./docker/run.sh` auto-detects your host GPU (`cuda`, `rocm`, `xpu`, or `cpu`) and chains the matching Compose overlay:

```bash
./docker/run.sh auto build
./docker/run.sh auto up -d
./docker/run.sh auto logs -f
```

`./docker/run.sh` uses `docker compose` when it is installed and falls back to `podman-compose` otherwise, so rootless Podman hosts work with the same commands.

You can also target a backend explicitly (or run `docker compose --env-file .env -f docker/docker-compose.yml -f docker/docker-compose.<backend>.yml ...` from the repository root; `--env-file .env` is needed because Compose otherwise looks for `.env` next to the Compose files, in `docker/`; for ROCm, prefer `./docker/run.sh`, which picks the image for your GPU and works around a `podman-compose` limitation, see [AMD ROCm](#3-amd-rocm)):

```bash
./docker/run.sh cuda up -d
./docker/run.sh rocm up -d
./docker/run.sh xpu up -d
./docker/run.sh cpu up -d

# NVIDIA host without nvidia-container-toolkit installed:
CROWDGPT_CUDA_NORUNTIME=1 ./docker/run.sh cuda up -d
```

### Prebuilt NVIDIA and CPU images

You can also pull a ready-made image instead of building one. They are published for each client release.

| Tag | Meaning |
|---|---|
| `ghcr.io/vxtzq/crowdgpt:cuda-latest` | NVIDIA, the newest release |
| `ghcr.io/vxtzq/crowdgpt:cpu-latest` | CPU only, the newest release |
| `cuda-<version>-b<build>`, `cpu-<version>-b<build>` | One specific release build. Pin this to stay on a version. |
| `cuda-test`, `cpu-test`, `xpu-test` | Pre-release builds for testing. Not for normal use. Intel Arc images are only published here. |

The `docker run` command for `cuda-latest` is in the [README](./README.md#docker). AMD images are in [AMD ROCm](#3-amd-rocm).

---

## 3. AMD ROCm

### Prebuilt images

For supported GPU families you can pull a ready-made image instead of building one. That
skips the local PyTorch install and the bitsandbytes compile, which take the longest in a
ROCm build.

| Family | GPUs | Image |
|---|---|---|
| `gfx103x` (RDNA2) | RX 6000 series, Steam Deck, Ryzen 6000 / 7000 iGPUs (`gfx1030` to `gfx1036`) | `ghcr.io/vxtzq/crowdgpt:rocm-gfx103x-latest` |
| `gfx110x` (RDNA3) | RX 7000 series, Radeon 780M / 760M iGPUs (`gfx1100` to `gfx1103`) | `ghcr.io/vxtzq/crowdgpt:rocm-gfx110x-latest` |
| `gfx115x` (RDNA3.5) | Ryzen AI 300 (Strix Point), Ryzen AI Max (Strix Halo) iGPUs (`gfx1150` to `gfx1153`) | `ghcr.io/vxtzq/crowdgpt:rocm-gfx115x-latest` |
| `gfx120x` (RDNA4) | RX 9060 / 9070 series (`gfx1200`, `gfx1201`) | `ghcr.io/vxtzq/crowdgpt:rocm-gfx120x-latest` |

Each image holds PyTorch 2.15 on ROCm 10.2 (Python 3.12) and bitsandbytes, both built only
for that family's GPUs, plus the client. Images are published for each client release.

| Tag | Meaning |
|---|---|
| `rocm-<family>-latest` | The newest release. Use this one. |
| `rocm-<family>-<version>-b<build>` | One specific release build, e.g. `rocm-gfx120x-4.11-b12`. Pin this to stay on a version. |
| `rocm-<family>-test` | Pre-release builds for testing. Not for normal use. |
| `rocm-base-<family>-<hash>` | PyTorch and bitsandbytes only, without the client. Used to build the others. |

To run one with Compose, use `docker/docker-compose.rocm-prebuilt.yml` on its own (it does not
combine with `docker/docker-compose.yml`, and it also works copied out of the repository):

```bash
docker compose -f docker/docker-compose.rocm-prebuilt.yml up -d
# podman-compose ignores the ipc key, so pass it yourself:
podman-compose --podman-run-args=--ipc=host -f docker/docker-compose.rocm-prebuilt.yml up -d
```

Compose reads the `.env` next to the file, so from a checkout add `--env-file .env` to use the
one at the repository root. Set `CROWDGPT_IMAGE` (in `.env` or the shell) to pick another family or pin a release, e.g.
`ghcr.io/vxtzq/crowdgpt:rocm-gfx120x-4.11-b12`. The file fixes the project name to
`crowdgpt`, so it reuses the `crowdgpt_crowdgpt-data` volume of an existing Compose install.
Like `docker-compose.yml`, it uses bridge networking and publishes the web UI on the host's
`127.0.0.1:8765`; see "Choosing where it listens" under Web UI.

Without Compose, start it with `docker run` or `podman run`. The command applies the same
settings as `docker/docker-compose.rocm.yml`:

```bash
docker run -d --init --name crowdgpt --pull=always \
  --network host --ipc=host \
  --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined --ulimit memlock=-1 \
  --stop-timeout 120 \
  -v crowdgpt-data:/data \
  --env-file .env \
  -e CROWDGPT_BACKEND=rocm \
  -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:False \
  -e MIOPEN_CUSTOM_CACHE_DIR=/data/cache/miopen \
  -e HIP_CACHE_DIR=/data/cache/hip \
  ghcr.io/vxtzq/crowdgpt:rocm-gfx120x-latest
```

Plain `run` does not read `.env` by itself, so `--env-file` passes it in. Write values
without quotes (`CROWDGPT_WEB_TOKEN=abc…`, not `"abc…"`), because `--env-file` keeps quotes
as part of the value. Drop the flag if you have no `.env`.

Compose names its volume after the project, usually `crowdgpt_crowdgpt-data`. To keep the
login, device ID and downloaded weights from a Compose install, mount that volume instead of
`crowdgpt-data`.

The build-time variables (`BASE_IMAGE`, `TORCH_INDEX`, `BNB_ROCM_ARCH`) have no effect on a
prebuilt image. Logs and the web UI token are in `docker logs -f crowdgpt`, see [Web UI](#5-web-ui).

The client updates itself while it runs. Pull a new image now and then for new dependencies
and the modules the updater does not ship: run the same command again with `--replace`
(Podman), or `docker rm -f crowdgpt` first (Docker). Your state in `/data` is kept.

If your GPU is not listed, or you set `HSA_OVERRIDE_GFX_VERSION`, build the image yourself
with `./docker/run.sh rocm build`, as described below.

<details>
<summary>Verify an image's signature</summary>

Release images are signed with [cosign](https://docs.sigstore.dev/cosign/) by the
`rocm-images` workflow of this repository, keyless. To check an image before running it:

```bash
cosign verify ghcr.io/vxtzq/crowdgpt:rocm-gfx120x-latest -a channel=release \
  --certificate-identity https://github.com/Vxtzq/CrowdGPT/.github/workflows/rocm-images.yml@refs/heads/release \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

Test images are signed with `channel=test` instead. To run exactly what you verified, use
the digest from the output (`ghcr.io/vxtzq/crowdgpt@sha256:…`) in place of the tag.

</details>

### Image selection

When you build the image yourself (`rocm` backend), `./docker/run.sh` reads the GPU target from the kernel
(`/sys/class/kfd/kfd/topology/nodes/*/properties`, so no ROCm tools are needed on the host)
and picks the base image:

| Detected GPU | Base image | PyTorch |
|---|---|---|
| A target the ROCm 10.2 image ships: RDNA1 to RDNA4 (`gfx1010` to `gfx1036`, `gfx1100` to `gfx1103`, `gfx1150` to `gfx1153`, `gfx1200`, `gfx1201`), `gfx1250`, and `gfx908` / `gfx90a` / `gfx942` / `gfx950` | `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0` | 2.15, Python 3.12 |
| Anything else, e.g. Vega (`gfx900`) or Radeon VII / MI50 (`gfx906`) | `rocm/pytorch:rocm6.4.4_ubuntu22.04_py3.10_pytorch_release_2.6.0` | 2.6, Python 3.10 |
| No GPU detected | ROCm 10.2 | |

With several GPUs, ROCm 10.2 is used only if every one of them is supported. The choice is
printed on each run, for example:

```text
[run.sh] ROCm GPU: gfx1201 -> supported by ROCm 10.2
[run.sh]   base image: rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0
[run.sh]   bitsandbytes arch: gfx1201
```

If `HSA_OVERRIDE_GFX_VERSION` is set, its target is used instead of the detected one (e.g.
`10.3.0` → `gfx1030`), because that is what the ROCm runtime will treat the GPU as.

Values you set yourself always win: `BASE_IMAGE`, `TORCH_INDEX` and `BNB_ROCM_ARCH` from
your shell or `.env` are left untouched. Rebuild after changing GPU or image:
`./docker/run.sh rocm build`.

### 8-bit AdamW (bitsandbytes)

The PyPI `bitsandbytes` package has no build for ROCm 10.x, so the ROCm image compiles
bitsandbytes 0.50.2 from source for the detected GPU (`BNB_ROCM_ARCH`). This makes the
first build take noticeably longer. With an empty `BNB_ROCM_ARCH` (for example when no GPU
was detected), bitsandbytes is built for its own default list of GPUs instead: slower, but
it runs on any card in that list.

At startup the client runs a one-step `AdamW8bit` self-test on the GPU. A passing run logs
`bnb8=True` and `optim=adamw8bit`; if the test fails, the client falls back to fp32 AdamW,
which needs four times the optimizer memory. Set `CROWDGPT_DISABLE_BNB=1` to force fp32.

### Host IPC namespace

The ROCm container must share the host IPC namespace (`ipc: host` in
`docker/docker-compose.rocm.yml`). Without it, the GPU is detected but the first allocation aborts
with `Memory critical error by agent node-0 ... Reason: Memory in use` (exit code 139).

`podman-compose` (tested with 1.6.0) silently ignores the `ipc:` key, so `./docker/run.sh`
passes `--ipc=host` to `podman run` itself. If you call `podman-compose` directly, add it
yourself:

```bash
podman-compose --podman-run-args="--ipc=host" \
  -f docker/docker-compose.yml -f docker/docker-compose.rocm.yml up -d
```

Host IPC uses the host's `/dev/shm`, so the ROCm overlay removes the base `shm_size`
setting (Podman refuses both together).

### Tested hardware

| GPU | Image | Status |
|---|---|---|
| RX 9070 XT (`gfx1201`, RDNA4) | Prebuilt `rocm-gfx120x` (ROCm 10.2, PyTorch 2.15) | Trained with rootless Podman (`podman run`, client 4.10) |
| RX 9070 XT (`gfx1201`, RDNA4) | ROCm 10.2, bitsandbytes built for `gfx1201` | Run end to end (login, cohort, 500 training steps with `adamw8bit`, upload) with rootless Podman and `podman-compose` 1.6.0 |
| RX 7700 XT (`gfx1101`, RDNA3) | ROCm 6.4 (previous default, PyPI bitsandbytes) | Reported working by a user; not yet run on ROCm 10.2 |

Other GPUs in the table above are supported by the image but have not been run, and the
ROCm 6.4 fallback with a source-built bitsandbytes has not been tested on hardware.

To stay on the previous ROCm 6.4 image on a GPU that would now get 10.2, pin it in `.env`
and rebuild:

```dotenv
BASE_IMAGE=rocm/pytorch:rocm6.4.4_ubuntu22.04_py3.10_pytorch_release_2.6.0
TORCH_INDEX=https://download.pytorch.org/whl/rocm6.4
```

See [docs/ROCM_TUNING.md](./docs/ROCM_TUNING.md) for measurements and ROCm tuning variables.

---

## 4. Accounts and login

By default, the container trains anonymously when no credentials or saved session are found.

### Option A, register or log in interactively

This saves the token to `/data/checkpoints/auth_token.json`.

```bash
./docker/run.sh auto run --rm crowdgpt \
  python client.py --register --user YOUR_USER --email you@example.com
```

### Option B, set it in `.env`

Copy `.env.example` to `.env` and set either:

```dotenv
CROWDGPT_USER=your_username
CROWDGPT_PASSWORD=your_password
```

or:

```dotenv
CROWDGPT_TOKEN=your_token
```

Then restart:

```bash
./docker/run.sh auto up -d --force-recreate
```

---

## 5. Web UI

The container can serve the same dashboard as the desktop app over HTTP. Turn it on in `.env` and recreate the container:

```dotenv
CROWDGPT_WEB=1
```

```bash
./docker/run.sh auto up -d --force-recreate
```

`./docker/run.sh … up -d` prints the address (`[run.sh] Web UI: http://localhost:8765 (token: see logs)`). With plain `docker compose`, find it in the logs:

```bash
docker compose --env-file .env -f docker/docker-compose.yml -f docker/docker-compose.<backend>.yml logs crowdgpt | grep '\[web\]'
```

In web mode the container logs in with your credentials or saved session and starts training, as without the web UI. Set `CROWDGPT_WEB_AUTOSTART=0` to wait for **Start** in the page instead. A run that was training when it restarted for an update starts again on its own either way, also without a saved session. With no credentials and no saved session, the page shows its login screen and training starts from there. `CROWDGPT_ROUNDS` still applies.

### Variables

| Variable | Default | Description |
|---|---|---|
| `CROWDGPT_WEB` | `0` | Set `1` (or `true`, `yes`, `on`) to serve the web UI (adds `--web --no-tui`) |
| `CROWDGPT_WEB_PUBLISH` | `127.0.0.1` | Host address the port is published on. `127.0.0.1` is this machine only; `0.0.0.0` is every interface |
| `CROWDGPT_WEB_PORT` | `8765` | Port, `1` to `65535` |
| `CROWDGPT_WEB_AUTH` | `auto` | `auto` asks for a token off loopback, `token` always, `none` never |
| `CROWDGPT_WEB_TOKEN` | empty | Use this token (at least 16 characters) instead of the generated one |
| `CROWDGPT_WEB_AUTOSTART` | `1` | Start training after login; `0` waits for **Start** in the page, except after an update restart while training |
| `CROWDGPT_WEB_ALLOWED_HOSTS` | empty | Extra comma-separated host names the page may be opened under (for a reverse proxy or DNS name); `*` turns the Host check off |

### SENECA Lab

SENECA Lab appears after login when CrowdGPT requires a Web UI token.
Use `CROWDGPT_WEB_AUTH=token` (or `--web-auth token`) to require one even on
loopback. The default `auto` also works when the client listens off loopback.
An account login or a reverse proxy password alone does not enable Lab.

The client machine runs the test and any downloads. Give the web token only
to people you trust to use its CPU or GPU and approve optional software installation.
The [Async device selector](README.md#seneca-lab) uses the runtime on that host.
**Speed** keeps measurements on that client. **Async** asks before sharing
the profile and compressed updates with SENECA. Reopening the dashboard
shows the latest job while the client is still running.

### Choosing where it listens

The Compose file uses bridge networking, so it also runs rootless. Inside the container the web UI listens on `0.0.0.0` (`CROWDGPT_WEB_HOST` is fixed there), and `CROWDGPT_WEB_PUBLISH` decides which host address the port is published on. Because the container's bind is not loopback, `CROWDGPT_WEB_AUTH=auto` always asks for a token: open the `[web] open http://localhost:8765/?token=…` link from the logs once.

- **Same machine (default):** keep `127.0.0.1` and open the token link from the logs.
- **Another machine, safely:** keep `127.0.0.1` and tunnel over SSH, then open the token link on your own computer:
  ```bash
  ssh -L 8765:127.0.0.1:8765 user@training-box
  ```
- **Your LAN:** set `CROWDGPT_WEB_PUBLISH=0.0.0.0` and list the name or address you browse to in `CROWDGPT_WEB_ALLOWED_HOSTS` (the container cannot see the host's own names, so they are not allowed by default). Traffic is plain HTTP, so anyone on the network path can read it; prefer the SSH tunnel, or put a TLS reverse proxy in front and list its host name there too.

Two log lines describe the container, not the host: `[web] on your network:` shows the container's internal address, and `[WARNING] [web] http://0.0.0.0:8765 is reachable from other machines` refers to the container's bind. Ignore both; `CROWDGPT_WEB_PUBLISH` decides what the host exposes. `CROWDGPT_WEB_AUTH=none` skips the token, which is reasonable while the port is published on `127.0.0.1` only. With `CROWDGPT_WEB_PUBLISH=0.0.0.0` it lets anyone who can reach the port control training.

Containers created before this change keep host networking until recreated: run `./docker/run.sh <backend> up -d --force-recreate`. If your `.env` sets `CROWDGPT_WEB_HOST=0.0.0.0` for LAN access, replace it with `CROWDGPT_WEB_PUBLISH=0.0.0.0` and `CROWDGPT_WEB_ALLOWED_HOSTS`.

### The token

- It is generated on first start and saved in `/data/checkpoints/web_token` (owner-only, `0600`), so it survives rebuilds.
- The log line `[web] open http://…/?token=…` is a ready-to-click link. Opening it stores the token in a cookie and drops it from the address bar.
- Scripts can send it as `Authorization: Bearer <token>`.
- To rotate it, delete the file and restart, or set `CROWDGPT_WEB_TOKEN`:
  ```bash
  ./docker/run.sh auto exec crowdgpt rm /data/checkpoints/web_token
  ./docker/run.sh auto restart
  ```

`/healthz` answers without a token; the Compose healthcheck uses it.

---

## 6. Checking GPU access

Run the built-in environment doctor inside the container:

```bash
./docker/run.sh auto run --rm crowdgpt python client.py --doctor
```

Or run backend-specific checks:

```bash
# NVIDIA CUDA
./docker/run.sh cuda run --rm crowdgpt \
  python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# AMD ROCm
./docker/run.sh rocm run --rm crowdgpt \
  python -c "import torch; print('hip:', torch.version.hip, 'avail:', torch.cuda.is_available())"

# Intel XPU
./docker/run.sh xpu run --rm crowdgpt \
  python -c "import torch; print('xpu:', torch.xpu.is_available())"

# CPU
./docker/run.sh cpu run --rm crowdgpt \
  python -c "import torch; print('torch:', torch.__version__)"
```

---

## 7. Updating CrowdGPT

### The client updates itself

When a container starts, the entrypoint copies the image's client into `/data/client` and links
the rest of `/app` next to it, then runs the client from there. The client checks for a new
signed release at startup and between rounds, installs it and restarts. Updates it installed
are kept when you recreate the container; a newer image replaces them.

The updater verifies each release's signature and hashes and only replaces `client.py` and
`client.html`; the updated `client.py` then brings its code in `crowdgpt/client/` to the same
release, checked against the same signed hashes. The Python dependencies come from the image.

To turn updates off, set `CROWDGPT_NO_UPDATE=1`: the container then runs the image's client as
it is. Choosing **Never update** in the web UI also stops them. To return to the image's client,
remove the copy and restart:

```bash
./docker/run.sh auto exec crowdgpt rm -rf /data/client
./docker/run.sh auto restart
```

### Updating the image

Rebuild for new dependencies and modules. Your weights and credentials in `/data` are kept:

```bash
git pull
./docker/run.sh auto build
./docker/run.sh auto up -d --force-recreate
```

### Migrating from the legacy `crowdgpt-app` volume

If you used the previous Docker setup (which stored everything in the `crowdgpt-app` volume), copy your existing `checkpoints/` directory into the new `crowdgpt-data` volume once:

```bash
docker run --rm \
  -v crowdgpt_crowdgpt-app:/old:ro \
  -v crowdgpt_crowdgpt-data:/data \
  alpine sh -c "mkdir -p /data/checkpoints && cp -a /old/checkpoints/. /data/checkpoints/"
```

---

## 8. Environment variables

Set these in `.env` or in your shell:

| Variable | Default | Description |
|---|---|---|
| `CROWDGPT_BACKEND` | `auto` | Runtime backend override (`auto`, `cuda`, `rocm`, `xpu`, `cpu`) |
| `CROWDGPT_ANON` | `1` | Train anonymously if no token/user/saved session is present |
| `CROWDGPT_USER` / `CROWDGPT_PASSWORD` | empty | Account credentials |
| `CROWDGPT_TOKEN` | empty | Pre-existing bearer token |
| `CROWDGPT_VRAM_GB` | auto | Cap VRAM budget in GB (layers exceeding budget stream from RAM) |
| `CROWDGPT_OPTIM_OFFLOAD` | `auto` | Keep AdamW state in host RAM so more layers fit on the GPU (`auto`, `1`, `0`) |
| `CROWDGPT_ROUNDS` | `0` | Stop after N rounds (`0` = unlimited) |
| `CROWDGPT_ENGRAM` | `1` | Set `0` to disable engram training (~1.4 GB less RAM) |
| `CROWDGPT_NO_UPDATE` | `0` | Set `1` to turn off client updates and run the image's client as built |
| `CROWDGPT_ROCM_AUTOUPDATE` | unset | Deprecated, and the client warns when it is set. On ROCm, `0` turns client updates off like `CROWDGPT_NO_UPDATE=1`, but keeps running the client in `/data/client`; other values do nothing |
| `CROWDGPT_NO_TOKENIZER` | `1` | Skip loading the tokenizer in headless mode |
| `CROWDGPT_NO_TUI` | `0` | Set `1` (or `true`, `yes`, `on`) to force plain log lines even when attached to a TTY |
| `CROWDGPT_DEBUG` | `0` | Verbose debug logging |
| `CROWDGPT_EXTRA_ARGS` | empty | Extra CLI flags appended to `python client.py --headless` |
| `CROWDGPT_WEB`, `CROWDGPT_WEB_*` | see [Web UI](#5-web-ui) | Serve the dashboard over HTTP: bind address, port, auth mode, token, autostart, allowed hosts |
| `CROWDGPT_CUDA_NORUNTIME` | `auto` | Auto-falls back to `cuda-noruntime` when `nvidia-container-toolkit` is absent (`1` = force fallback, `0` = force toolkit) |
| `HSA_OVERRIDE_GFX_VERSION` | empty | ROCm architecture override for consumer Radeon GPUs (e.g. `10.3.0`, `11.0.0`); `./docker/run.sh` also builds bitsandbytes for this target |
| `BASE_IMAGE` | per GPU (ROCm) | Base image override; for ROCm, `./docker/run.sh` picks 10.2 or 6.4 from the detected GPU unless this is set |
| `TORCH_INDEX` | per image | PyTorch wheel index, used only if the base image's PyTorch does not match the backend |
| `BNB_ROCM_ARCH` | detected GPU | ROCm GPU target(s) to build bitsandbytes for, `;`-separated (e.g. `gfx1201`, `gfx1100;gfx1030`); empty builds bitsandbytes' default list |
| `CROWDGPT_DISABLE_BNB` | unset | Set `1` to skip the bitsandbytes self-test and train with fp32 AdamW |

---

## 9. Troubleshooting

- **NVIDIA Blackwell (RTX 50-series) `ArchIncompatible` (`sm_120`):**
  Your image is an old local build. The default base image already supports these cards, so rebuild it, or pull `ghcr.io/vxtzq/crowdgpt:cuda-latest`:
  ```bash
  ./docker/run.sh cuda build
  ```
- **NVIDIA host without `nvidia-container-toolkit`:**
  `./docker/run.sh` automatically falls back to `docker/docker-compose.cuda-noruntime.yml` when `nvidia-container-toolkit` is not detected. You can also force it explicitly with `CROWDGPT_CUDA_NORUNTIME=1 ./docker/run.sh cuda up -d`.
- **AMD ROCm reports `ROCm reports no usable GPU` on consumer Radeon cards:**
  Check the GPU line `./docker/run.sh rocm build` prints. RDNA1 to RDNA4 cards are supported natively by the ROCm 10.2 image and normally need no override. For a card outside that list, set `HSA_OVERRIDE_GFX_VERSION` in `.env` to the nearest supported target (for example `10.3.0` for RDNA2 or `11.0.0` for RDNA3), then rebuild and recreate the container.
- **AMD ROCm crashes with `Memory critical error ... Reason: Memory in use` (exit 139):**
  The container is not in the host IPC namespace. Start it with `./docker/run.sh rocm up -d`, or pass `--ipc=host` yourself when using `podman-compose` directly (see [Host IPC namespace](#host-ipc-namespace)).
- **ROCm startup log shows `bnb8=False`:**
  bitsandbytes failed its self-test and the client is using fp32 AdamW. Make sure the image was built for your GPU (the `bitsandbytes arch:` line from `./docker/run.sh rocm build`), or set `BNB_ROCM_ARCH` explicitly and rebuild.
- **`cuda-noruntime` only exposes the first GPU (`/dev/nvidia0`):**
  The noruntime fallback creates device nodes for a single GPU. Multi-GPU hosts should install `nvidia-container-toolkit` and use the standard `cuda` overlay, or run one container per GPU with explicit `CUDA_VISIBLE_DEVICES` values.
  Each container trains on one GPU. To pick one of several visible GPUs, pass `--gpu N` through `CROWDGPT_EXTRA_ARGS`. It also gives that client its own device identity (see [Several GPUs](https://crowdgpt.net/docs/several-gpus/)).
- **Web page answers `400 Bad Request`, or asks for a token you didn't expect:**
  Open it by the address the logs print. A reverse proxy or DNS name must be listed in `CROWDGPT_WEB_ALLOWED_HOSTS`; any non-loopback bind asks for the token under `auto`.
- **ROCm base image override:**
  `./docker/run.sh` picks a pinned ROCm image from your GPU (see [Image selection](#image-selection)). To use a different one, set `BASE_IMAGE` in `.env` or your shell:
  ```bash
  BASE_IMAGE=your-image:tag ./docker/run.sh rocm build
  ```
