# ROCm tuning and diagnostics

The ROCm path is still CUDA-shaped in several places. This document describes the
tuning hooks added for ROCm and what must be validated on real hardware before
relying on the optional paths.

## Automatic behavior

- ROCm batch selection is memory-aware instead of capped at 1. The planner uses
  85% of the detected budget by default (`CROWDGPT_ROCM_VRAM_FRACTION`), and the
  existing OOM ladder remains the safety net.
- `bitsandbytes` is self-tested with a tiny `AdamW8bit` step on the ROCm device.
  If the step does not change the parameter, the client reports `adamw32` and
  does not advertise 8-bit AdamW to the coordinator. The self-test only catches
  Python errors: a GPU fault inside the step kills the process, so a broken
  bitsandbytes build shows up as a crash at startup rather than a fallback.
  The window and `--doctor` run it in a child process. It never runs on a chip
  the build has no code for (see below). `CROWDGPT_DISABLE_BNB=1` skips it.
- The Docker image builds bitsandbytes from source for the detected GPU, since the
  PyPI package has no ROCm 10.x build (see [DOCKER.md](../DOCKER.md#3-amd-rocm)).
- Startup logs one profile line: `gfx`, whether the target appears in
  `torch.cuda.get_arch_list()`, bf16 support, and the bnb self-test result.
- On an APU the VRAM pool is system RAM, so `mem_get_info` reports the whole
  machine as free VRAM. The budget is capped by a share of physical RAM
  (`CROWDGPT_UMA_VRAM_SHARE`) instead of trusting that number.
- Attention picks the kernel per architecture: `gfx115*` uses the manual chunked
  kernel; RDNA2 `gfx1030` (the measured part) prefers it too, with SDPA kept as a
  fallback, at a chunk size that tracks the Infinity Cache (256 on gfx1030/31,
  128 on gfx1032/33/34; `CROWDGPT_ATTN_CHUNK` overrides). The other RDNA2 dies and
  everything else try SDPA first until measured; `CROWDGPT_ROCM_SDPA` overrides the
  kernel choice.
- On `gfx1100` (RDNA 3), the client prefers rocBLAS over PyTorch's default hipBLASLt
  (`preferred_blas_library("cublas")`) to avoid a severe fp32 GEMM regression measured
  on ROCm 7.2.4. `CROWDGPT_ROCM_BLAS` or `TORCH_BLAS_PREFER_HIPBLASLT` overrides it.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `CROWDGPT_ROCM_BATCH` | unset (auto) | Hard cap on the recommended batch; set to `1` to restore the old behavior. |
| `CROWDGPT_ROCM_VRAM_FRACTION` | `0.85` | Fraction of the detected budget used for batch selection. |
| `CROWDGPT_ROCM_LOSS_CHUNK` | `128` | Loss chunk size; raise to 256 only if memory allows. |
| `CROWDGPT_DISABLE_BNB` | unset | Set to `1` to force fp32 AdamW. |
| `CROWDGPT_ENGRAM_GPU` | unset | Set to `1` to keep the engram table on the GPU when spare VRAM exceeds 2 GiB. Validated on gfx1150 (see below); still opt-in. |
| `CROWDGPT_UMA_VRAM_SHARE` | `0.75` | On an APU, cap the budget at this share of physical RAM; clamped to 0.4-1.0. Ignored on discrete cards. |
| `CROWDGPT_ROCM_AUTOUPDATE` | unset | Deprecated, and the client warns when it is set. On ROCm, `0` is read as `CROWDGPT_NO_UPDATE=1`; use that instead. Other values do nothing. Up to 4.23 updates were skipped on ROCm unless this was `1`; see "Updates" in the README. |
| `CROWDGPT_ROCM_SDPA` | per-arch | `0` forces the manual chunked attention kernel, `1` forces SDPA. Unset uses chunked attention on `gfx115*` (no enabled AOTriton backend) and RDNA2 `gfx1030` (chunked preferred, SDPA as fallback), SDPA elsewhere. The other RDNA2 dies can opt in with `0` until someone measures them. |
| `CROWDGPT_ATTN_CHUNK` | per-arch | Query-chunk size for the manual chunked attention kernel. Unset tracks the RDNA2 Infinity Cache: 256 on gfx1030 (Navi 21, 128 MB) and gfx1031 (Navi 22, 96 MB), 128 on the smaller-cache gfx1032/33/34 (32 MB down to 16 MB), 64 elsewhere. The per-chunk score block is `[B, H, cs, S]` fp32; set this if a different size fits your card's cache better. |
| `CROWDGPT_ROCM_BLAS` | per-arch | `rocblas` forces rocBLAS, `hipblaslt` forces hipBLASLt, `default` leaves PyTorch's default untouched. Unset prefers rocBLAS on `gfx1100` unless `TORCH_BLAS_PREFER_HIPBLASLT` is set. |

The four measurement sections below were taken on the v1.6 model (`SotaGPT`, 2048 context).
Crowd-v1.7 has 4096 context, a 4352-wide MLP and gated DeltaNet in 6 of its 8 core blocks, so
its numbers on these cards will differ.

## Measured on gfx1201 (RX 9070 XT), Docker

Hardware: Radeon RX 9070 XT (RDNA4, 16 GB), Fedora 44 host, rootless Podman with
`podman-compose` 1.6.0. Image `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0`
(torch 2.15.0+rocm10.2.0, HIP 7.17), bitsandbytes 0.50.2 built from source with
`BNB_ROCM_ARCH=gfx1201`, `CROWDGPT_VRAM_GB=8`.

| Check | Result |
|---|---|
| `_rocm_profile()` | `gfx1201`, `arch_supported=True`, `bf16=True`, `bnb8=True` |
| `AdamW8bit` vs `torch.optim.AdamW`, 1M params, 50 steps | finite; mean difference 2% of the mean parameter update |
| Training round | 500 micro-steps, bs2, accum 32, bf16, `optim=adamw8bit`; loss 7.44 to 5.33 |
| Throughput | about 3,570 tok/s once warm (about 1,100 tok/s on the first step) |
| Delta upload | 989.7 MB in 16 chunks, accepted by the coordinator |

Findings:

- **Host IPC is required.** Without `--ipc=host` every GPU allocation, in plain torch as well as
  bitsandbytes, aborts with `Memory critical error by agent node-0 ... Reason: Memory in use`.
  The memlock limit made no difference (rootless Podman cannot raise it anyway).
  `podman-compose` 1.6.0 ignores the `ipc:` key, so `docker/run.sh` passes the flag itself.
- **The 8 GB cap cost a batch size.** With `CROWDGPT_VRAM_GB=8` the planner estimated bs1 and
  pre-degraded the head placement to meet the cohort's bs2. On a 16 GB card, a higher cap
  avoids that.
- **The ROCm 10.2 image ships ROCm as Python wheels** (`rocm-sdk`), not under `/opt/rocm`.
  `docker/install-deps.sh` points the bitsandbytes build at `rocm-sdk path --root`.

## Measured on gfx1150 (Strix Halo / Radeon 890M)

Hardware: 24-core Strix Halo, 30.48 GB shared RAM, system ROCm 7.2, torch 2.14.1+rocm7.2,
`gcnArchName gfx1150`, bf16 supported, `bitsandbytes` absent.

| Check | Result |
|---|---|
| `_rocm_profile()` | `gfx1150`, `arch_supported=True`, `bf16=True`, `bnb8=False` |
| bnb self-test | correctly reports unavailable, fp32 AdamW fallback trains (finite loss, 8.1 s/step at bs2) |
| bf16 matmul (2048^3) | 10.2 TFLOPS vs 1.05 fp32, so bf16 autocast is mandatory |
| Throughput, real `_fwl`, bs4 sl512 | 447.9 tok/s (4.57 s/step), peak 11.39 GB; bs8 487.9 tok/s |
| VRAM estimator vs reality | bs4 estimate 11.361 GB vs 11.393 GB peak reserved (+0.03 GB) |
| Attention op, real GQA shape | SDPA 16.8 ms vs chunked 6.3 ms; end-to-end 4.79 s to 4.09 s per step with `CROWDGPT_ROCM_SDPA=0` |
| Loss chunk 64 / 128 / 256 | 4.12 / 4.04 / 4.10 s per step, so the 128 clamp costs nothing |
| Engram on GPU + `SparseAdam` | table on `cuda:0`, sparse grads accepted, 261,888 rows updated in one step, 15.18 GB peak |
| `_clear_accel_cache` | reserved 0.371 GB to 0.117 GB |
| `UserActivityMonitor` | no spurious pause on an idle 24-core box |

The one defect this found: on the APU the budget was 30.34 GB out of 30.48 GB RAM (the whole
shared pool counted as VRAM) and the recommended batch was 16, leaving nothing for the
desktop. The cap above yields 21.9 GB and a batch that fits alongside the OS.

## Measured on gfx1100 (Radeon PRO W7800), WSL 2

Hardware: Radeon PRO W7800 (RDNA 3, 48 GB), Windows 11 + WSL 2 (Ubuntu 24.04),
ROCm 7.2.4, `torch 2.10.0+rocm7.2.4`, `gcnArchName gfx1100`.

| Check | hipBLASLt (PyTorch default) | rocBLAS (`preferred_blas_library("cublas")`) |
|---|---|---|
| fp32 GEMM `4096x1536x2560` | 15.50 ms (2.08 TFLOPS) | 1.78 ms (18.08 TFLOPS, 8.7x) |
| bf16 GEMM `4096x1536x2560` | 0.60 ms (53.97 TFLOPS) | 0.50 ms (64.93 TFLOPS, 1.2x) |
| `Block` fwd+bwd, `torch.compile`, fp32 (`bs2, sl2048`) | 222.69 ms/block | 50.25 ms/block (4.4x) |
| Live training throughput (fp32 cohort) | ~530 tok/s | ~2,232 tok/s (4.2x) |
| Live training throughput (bf16 cohort) | ~4,925 tok/s | ~5,397 tok/s (+9.6%) |

## Measured on gfx1030 (Radeon PRO V620)

Hardware: Radeon PRO V620 (RDNA2 / gfx1030, 128 MB Infinity Cache, 32 GB GDDR6),
system ROCm 6.4, torch 2.9.1+rocm6.4, trained in fp32 (autocast off - bf16 is emulated
and slow on gfx10xx). Production cohort: bs2, sl2048, the v1.6 SotaGPT attention shape (16 heads,
head_dim 96).

| Check | Result |
|---|---|
| Attention kernel (auto) | `chunked` at cs=256 - now the default for gfx1030 (the other RDNA2 dies opt in via `CROWDGPT_ROCM_SDPA=0`) |
| End-to-end throughput | SDPA (math) 1,685 tok/s vs chunked cs=256 1,940 tok/s: **+15.1%** (steady-state median of 12 samples, same cohort and seed, only the kernel differed) |
| Attention op alone (compiled) | SDPA math 22.98 ms vs chunked cs=256 13.39 ms (1.72x) |
| Numerics | chunked matches sdpa-expanded to 1.4e-06 (fp32, production shape) |

Why cs=256: the per-chunk score block is `[B, H, cs, S]` fp32 - 64 MiB at cs=256, bs2,
sl2048 - which fits the 128 MB Infinity Cache, and the larger chunk amortizes the
backward, which is launch-bound [dominated by launching many small GPU kernels rather
than doing math]. cs=64 (the previous default, tuned on Apple MPS and a 2 GB MX250) is
launch-bound here and a regression. RDNA2 parts with a smaller Infinity Cache get a
conservative cs=128 instead: gfx1031 (Navi 22, 96 MB) keeps cs=256, while the
smaller gfx1032 (32 MB, RX 6600 XT) and gfx1034 (16 MB, RX 6500 XT) use cs=128.
`CROWDGPT_ATTN_CHUNK` overrides.

## Wheel selection

`installer.py` maps the detected ROCm version to the matching PyTorch index. PyTorch
publishes one index per ROCm minor (6.1, 6.2, 6.3, 7.0, 7.1, 7.2), so a 7.2 machine gets
`rocm7.2` and anything newer clamps to the newest published index. `gfx906` (MI50,
Radeon VII) is the exception: ROCm 6.4 and later dropped its kernels, so the installer pins such a
card to the `rocm6.0` index whatever ROCm the host has, and pins `transformers` to 4.x for the
older PyTorch that index carries. `requirements_rocm.txt` targets the current 7.2 tree.

This applies to native installs. Docker builds instead use the PyTorch shipped in the base
image, which `docker/run.sh` picks from the detected GPU: ROCm 10.2 for supported targets,
ROCm 6.4 otherwise (see [DOCKER.md](../DOCKER.md#image-selection)).

## Review requirements

The following were validated on gfx1150 and remain opt-in (gfx1201 in Docker also
validated the bnb self-test with bitsandbytes present, `bnb8=True`, and a full training round):

- the bnb self-test on the actual `gfx` target (absent here, so the fallback was exercised);
- GPU engram placement with `SparseAdam`;
- bf16 availability and the fp32 fallback;
- `torch.cuda.get_arch_list()` matching the installed wheel;
- the memory fraction on APUs that share system RAM.

Still unvalidated on hardware: cards other than gfx1150 and gfx1201 (an RX 7700 XT,
gfx1101, was reported working on the previous ROCm 6.4 Docker image), Windows ROCm, and multi-GPU
placement.

## GPUs the build has no code for

ROCm doesn't fail cleanly on a chip that the installed PyTorch has no code for. The first
tensor placed on it can end the process with a segfault, which no `try` catches. So the
client compares each GPU's gfx target with `torch.cuda.get_arch_list()` and never selects
one that is missing. With no ROCm GPU left it trains on the next backend, usually the CPU,
and the log says why. `--backend rocm` stops with the same message instead.
`crowdgpt --doctor` runs its GPU test in a child process, so a crash there is reported as
a failed check rather than ending the doctor.

`HSA_OVERRIDE_GFX_VERSION` makes ROCm report another target, and the check follows it.
That only helps when the build has code for the target you pick. Vega integrated graphics
(gfx90c, in the Ryzen 4000 and 5000 G-series) are usually run as gfx900 with
`HSA_OVERRIDE_GFX_VERSION=9.0.0`, but PyTorch's current ROCm wheels start at gfx908, so
this needs an older build that still has gfx900. That combination is untested here.
