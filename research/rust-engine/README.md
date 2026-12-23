# Running crowdgpt-rs from the client

crowdgpt-rs is a Rust trainer for Crowd-v1.6 and v1.7 with its own CUDA, ROCm and Metal kernels. It's GPL-3.0 like the client. This note puts its speed next to the PyTorch client and Burn, and sketches how it could ship as one more engine inside the client without touching the GUI.

## Speed

Every number here comes from the same consumer card, which has no native bf16, so bf16 is emulated there. Same weights and the same tokens per update for all three engines. Tokens per second count each micro-step plus its share of the optimizer step.

| Tokens per second | v1.7 fp32 | v1.7 bf16 | v1.6 fp32 | v1.6 bf16 |
|---|---|---|---|---|
| crowdgpt-rs | 937 | 905 | 1374 | 1317 |
| PyTorch client | 508 | 402 | 974 | 702 |
| Burn | 228 | n/a | 365 | 210 |

The PNG files next to this note chart the same numbers, plus memory use and the one native bf16 run so far (crowdgpt-rs PR #12).

## How it would plug in

The client already runs Burn as a child process in `crowdgpt/client/device/burn_backend.py`. It finds the binary through `CROWDGPT_BURN_BIN` or the PATH, starts `crowdgpt-burn run` with the server, device, layout and VRAM cap, hands over the token in an environment variable, turns the `[status]`, `[train]` and `[progress]` lines into the usual GUI events and stops it with SIGINT. The installer fetches the binaries from the rolling `burn-latest` release. crowdgpt-rs can take the same road, so the window, dashboard, login and updates stay exactly as they are.

1. crowdgpt-rs prints Burn's line format and stops cleanly on SIGINT at the end of a micro-step. Today its log lines are different and it dies mid-step.
2. `burn_backend.py` grows into a small external engine module with rs-cuda, rs-rocm and rs-metal next to the burn keys, plus `CROWDGPT_RS_BIN` for local builds. The line parser, stop watcher, log file and OOM message stay shared.
3. A workflow builds crowdgpt-rs for Linux x86_64 against an old glibc and for macOS arm64, and publishes it to an `rs-latest` release with sha256 sums that the installer checks. The same Linux build can go into WSL2 and the Docker images.
4. The server learns an `X-Client-Engine` header. crowdgpt-rs sends the same `X-Client-Backend` as PyTorch today, so the server can't tell them apart. Until cross-check numbers show the deltas agree, Rust clients only get paired with each other.
5. Windows comes last, since crowdgpt-rs doesn't build there yet.

## Still open

The native bf16 loss match in crowdgpt-rs PR #12 is one run. Before Rust and PyTorch clients share a pool we'd want cross-check numbers from the live server with a few volunteers on each side.

crowdgpt-rs doesn't offload weights or optimizer state to host RAM, so small cards would stay on PyTorch or Burn for v1.7.

`results.json` has every number and `charts.py` redraws the figures.
