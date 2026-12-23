# Running crowdgpt-rs from the client

crowdgpt-rs is a Rust trainer for Crowd-v1.6 and v1.7 with its own CUDA, ROCm and Metal kernels. It's GPL-3.0 like the client. This note puts its speed next to the PyTorch client and Burn, and sketches how it could ship as one more engine inside the client without touching the GUI.

## Speed

Every number here comes from the same consumer card, which has no native bf16, so bf16 is emulated and slower than fp32 for all three engines. Same weights and the same tokens per update everywhere. Tokens per second count each micro-step plus its share of the optimizer step.

| Tokens per second | v1.7 fp32 | v1.7 bf16 | v1.6 fp32 | v1.6 bf16 |
|---|---|---|---|---|
| crowdgpt-rs | 937 | 905 | 1374 | 1317 |
| PyTorch client | 508 | 402 | 974 | 702 |
| Burn | 228 | n/a | 365 | 210 |

![v1.7 speed](v17-throughput.png)

![v1.6 speed](v16-throughput.png)

On v1.7 at context 4096 the PyTorch client and Burn fit by keeping part of the model in host RAM and running the two rows one after the other. crowdgpt-rs doesn't offload, so on this card it runs batch 1 with accum 16. That's the same 65,536 tokens per update, and it's also what it reports to the coordinator. Burn's v1.7 trainer is fp32 only, and since `crowdgpt-burn bench` only covers v1.6 I timed it with a small local test that runs five micro-steps of a full-size task. On v1.6 Burn used the head layout the client passes on CUDA. The auto layout was slower (174 tok/s in fp32).

![v1.7 memory](v17-memory.png)

crowdgpt-rs uses more VRAM on purpose. After the first micro-step it fills the free memory with activations its backward would otherwise recompute, which is a good part of the speed. `--vram-gb` caps it, and the client already passes that flag to Burn.

The only native bf16 run so far is in crowdgpt-rs PR #12, a 500-step v1.7 task on two R9700s with the same data for both engines. crowdgpt-rs did 2836 tok/s against 2422 for PyTorch, peaked at 15.5 GiB of VRAM against 24 GiB, and ended at a loss of 4.16624 against 4.16607. There's no Burn number on native bf16 yet.

![native bf16](native-bf16.png)

## How it would plug in

The client already runs Burn as a child process in `crowdgpt/client/device/burn_backend.py`. It finds the binary through `CROWDGPT_BURN_BIN` or the PATH, starts `crowdgpt-burn run` with the server, device, layout and VRAM cap, hands over the token in an environment variable, turns the `[status]`, `[train]` and `[progress]` lines into the usual GUI events and stops it with SIGINT. The installer fetches the binaries from the rolling `burn-latest` release. crowdgpt-rs can take the same road, so the window, dashboard, login and updates stay exactly as they are.

![engine path](engine-path.png)

1. crowdgpt-rs prints Burn's line format and stops cleanly on SIGINT at the end of a micro-step. Today its log lines are different and it dies mid-step.
2. `burn_backend.py` grows into a small external engine module with rs-cuda, rs-rocm and rs-metal next to the burn keys, plus `CROWDGPT_RS_BIN` for local builds. The line parser, stop watcher, log file and OOM message stay shared.
3. A workflow builds crowdgpt-rs for Linux x86_64 against an old glibc and for macOS arm64, and publishes it to an `rs-latest` release with sha256 sums that the installer checks. The same Linux build can go into WSL2 and the Docker images.
4. The server learns an `X-Client-Engine` header. crowdgpt-rs sends the same `X-Client-Backend` as PyTorch today, so the server can't tell them apart. Until cross-check numbers show the deltas agree, Rust clients only get paired with each other.
5. Windows comes last, since crowdgpt-rs doesn't build there yet.

## Still open

The loss match above is one run. Before Rust and PyTorch clients share a pool we'd want cross-check numbers from the live server with a few volunteers on each side.

crowdgpt-rs doesn't offload weights or optimizer state to host RAM, so small cards would stay on PyTorch or Burn for v1.7.

`results.json` has every number behind the figures and `charts.py` redraws them.
