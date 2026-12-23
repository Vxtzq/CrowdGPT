# Changelog

Changes to crowdgpt-rs, newest first, grouped by the day they reached `main`.
Each entry links to its pull request. Throughput figures are what each change
measured on its own test card unless noted, for Crowd-v1.7 at
sequence length 2048. They depend on the machine's load, so compare them only
within an entry.

Add a line under **Unreleased** with each pull request.

## Unreleased

### Added

- **`--check` says whether this machine can train**
  ([#25](https://github.com/jpmlima/crowdgpt-rs/pull/25)).
  It opens the GPU, compiles the kernels and checks one kernel and one GEMM
  against the CPU, then prints `[check] ok <device>` or
  `[check] fail <reason>` and exits 0 or 1. It needs no weights and doesn't
  talk to the coordinator, so the CrowdGPT client can run it before it picks
  crowdgpt-rs over Burn. It takes about 3 s, most of it the kernel compile.

- **Lives in CrowdGPT, whose CI builds the binaries**
  ([CrowdGPT#474](https://github.com/Vxtzq/CrowdGPT/pull/474)).
  The code moved from jpmlima/crowdgpt-rs to `crowdgpt_rs/` in
  [Vxtzq/CrowdGPT](https://github.com/Vxtzq/CrowdGPT). Its CI checks every pull
  request that touches it and, on `main`, builds Linux x86_64 and macOS arm64
  for each new version of the code. Each binary goes on the
  [crowdgpt-rs](https://github.com/Vxtzq/CrowdGPT/releases/tag/crowdgpt-rs)
  prerelease as soon as its build finishes, named after the git tree of
  `crowdgpt_rs/`, with `.sha256` and `.commit`. A published binary is never
  replaced, and the newest 20 versions are kept along with the one the signed
  client release uses. Linux runs the tests first and fails if the binary links
  a GPU library or `--check` doesn't fail on a machine without a GPU. The
  rs-latest release of jpmlima/crowdgpt-rs
  ([#22](https://github.com/jpmlima/crowdgpt-rs/pull/22) to
  [#24](https://github.com/jpmlima/crowdgpt-rs/pull/24)) is no longer updated.

- **Uses the CrowdGPT venv's CUDA libraries without `run.sh`**
  ([#22](https://github.com/jpmlima/crowdgpt-rs/pull/22)).
  On Linux, when the CrowdGPT Python venv has the CUDA 12 NVRTC and cuBLAS,
  the program links them into `~/.cache/crowdgpt-rs/libshim` and starts
  itself again with them first on the loader's path, as `run.sh` does. A
  system CUDA 13 found first no longer stops Pascal cards, and a machine
  without a CUDA toolkit runs the downloaded binary as it is.
  `CROWDGPT_RS_CUDA_LIBS=0` keeps the loader's own search.

- **Requests name the program**
  ([#21](https://github.com/jpmlima/crowdgpt-rs/pull/21)).
  Every request to the coordinator carries
  `X-Client-Engine: crowdgpt-rs/<version>`, so the coordinator can tell
  crowdgpt-rs from the Python client. `X-Client-Version` keeps the Python
  client protocol level crowdgpt-rs follows.

- **Runs under the CrowdGPT client's Burn launcher**
  ([#20](https://github.com/jpmlima/crowdgpt-rs/pull/20)).
  - **What changed:**
    - A leading `run` is dropped, `--device cuda|rocm|metal` picks the
      backend unless `CROWDGPT_BACKEND` is set, and `--no-tui` and
      `--layout` are accepted and ignored. `--device vulkan` exits with an
      error.
    - A `[status] waiting|downloading|preparing|training|uploading` line
      at each phase. The training line is now
      `[train] step N/M loss=X tps=N left=Mm`, where M is the cohort's
      step count or, for a solo task, the steps the deadline allows at the
      pace so far.
    - Between rounds the client logs `Round complete. Next round in 10s...`
      or `Round failed (N in a row). Retrying in 10s...`.
    - Ctrl+C or SIGTERM stops at the end of the micro-step, submits no
      partial work, takes no new task and gives an upload or a wait 15 s
      more. A second signal quits at once (exit 130).
  - **Checked:** the client's line parser (`_LineParser` in
    `crowdgpt/client/device/burn_backend.py` on CrowdGPT main) reads these
    lines into the same states it reads from Burn: status, stats, upload in
    flight, and the stop after the current task.
  - **Not yet tried:** a whole round started by the client.

### Fixed

- **v1.7 benchmark warms up twice by default**
  ([#18](https://github.com/jpmlima/crowdgpt-rs/pull/18)).
  - **The bug:** with one warm-up micro-step the timed run began with the
    first micro-step after the keeps were planned. The keep buffers take
    blocks out of the allocator cache, so that micro-step allocated its
    scratch again and the benchmark reported a few cache misses per
    micro-step that are really a one-off.
  - **The fix:** `--warmup` defaults to 2 and the README's v1.7 example
    uses it. Training itself is unchanged, the refill happens once per
    session.
  - **Measured** (fp32, batch 2 x 2048, 5 blocks kept): misses per timed
    micro-step 8.8 → 0.2 with keeps on and 4.2 → 0.0 with them off.
    Tokens per second unchanged within noise.

### Performance

- **v1.7 fewer passes around the attention and DeltaNet layers**
  ([#19](https://github.com/jpmlima/crowdgpt-rs/pull/19)).
  - **What changed:**
    - GQA q and k go from the projection to the attention input in one
      kernel each (`k_gqa_qk_prep`: layout, qk-norm, RoPE and, for k, the
      kv-head expansion), and v in one more (`k_gqa_v_prep`: layout, value
      residual, expansion). Before, each took four to six kernels and
      copies.
    - The DeltaNet q and k get their layout and L2 norm in one kernel
      (`k_dn_l2_prep`), g its layout and SiLU (`k_dn_g_prep`), and the
      output its norm, gate and layout (`k_dn_out`).
    - The block backward builds the residual gradient in its output buffer
      and adds the norm1 gradient onto it, dropping a copy and an add.
    - `CROWDGPT_FUSED_PREP=0` keeps one kernel per step, the path of
      backends without the new kernels (Metal).
  - **Values:** unchanged. Gradients match main within atomic noise, in
    fp32 and emulated bf16.
  - **Scope:** CUDA and ROCm; Metal is unchanged.
  - **Results** (fp32, batch 2): the kernels that changed take 47 ms less
    GPU time per micro-step, about 1.2%.

- **v1.7 DeltaNet chunk recurrence in one kernel per layer**
  ([#17](https://github.com/jpmlima/crowdgpt-rs/pull/17)).
  - **What changed:** the batched DeltaNet path walks the state recurrence
    in one kernel per layer, forward (`k_dn_recur_fwd`) and backward
    (`k_dn_recur_bwd`). Before, each chunk took four small batched GEMMs
    and a state update, about 5,300 launches per micro-step. Each thread
    block keeps 32 value columns of one head's state in shared memory for
    the whole sequence. `CROWDGPT_DN_FUSED=0` restores the old path; the
    benchmark JSON reports `config.deltanetFused`.
  - **Values:** same maths, summed in a different order. Against the
    PyTorch DeltaNet the error is the same as the old path's (relative
    max ≤ 3e-6 at T = 2048); gradients match main within fp32 noise.
  - **Scope:** CUDA and ROCm, fp32 and bf16 (the recurrence is fp32 in
    both), chunk 64 and head dim 96. Metal and the streamed path are
    unchanged.
  - **Results** (fp32, batch 2): recurrence 91 → 52 ms of GPU time per
    micro-step; micro-step 3859 → 3789 ms (−1.8%).

- **v1.7 bf16 rounds fewer tensors in separate passes**
  ([#16](https://github.com/jpmlima/crowdgpt-rs/pull/16)).
  - **What changed:** the MLP gate and up outputs are rounded by SwiGLU
    when it reads them, in the forward and the backward. The block's
    attention or DeltaNet output projection and its MLP down projection
    are rounded by the residual add (new kernel `k_round_add_bf16`).
  - **Values:** unchanged. Gradients match within atomic noise, emulated
    and native.
  - **Scope:** CUDA and ROCm bf16 only; fp32 and Metal are unchanged.
  - **Results** (emulated bf16, batch 2): `k_bf16_round` 76.7 → 23.1 ms per
    micro-step; about 985 → 1011 tok/s.

### Documentation

- **CHANGELOG and README update**
  ([#15](https://github.com/jpmlima/crowdgpt-rs/pull/15)).
  - **CHANGELOG.md:** new, with the history below.
  - **README memory section:** describes the v1.7 memory planning.
  - **Switch table:** adds the 9 switches it was missing.
  - **Requirements:** adds the GB10 (sm_121) and the NVRTC architecture
    rule.

## 2026-12-23

### Performance

- **v1.7 memory planning no longer depends on luck**
  ([#14](https://github.com/jpmlima/crowdgpt-rs/pull/14)).
  - **Before:** on 11–16 GB cards, whether micro-step 0 ran out of memory
    decided the keeps:
    - if it did not, the CUDA block cache still held the working set and
      nothing was kept;
    - if it did, the plan kept more than fit, and every micro-step then
      released the whole cache twice.
  - **Block cache:** reuses a free block up to 1/8 larger than the request.
    When memory runs out, it uses a cached block up to twice the size, or
    frees only the blocks the allocation needs.
  - **Planner:** budgets from free memory plus the cached blocks, less the
    peak scratch of the first micro-step.
  - **Results:**
    - fp32, batch 2: 0 → 16 attention layers and 6 blocks kept, about
      950 → 1008 tok/s.
    - fp32, batch 1: 20 → 28 blocks kept, 1036 → 1081 tok/s.
    - Peak reserved memory without keeps: 10.09 → 9.34 GB.
- **v1.7 keeps block activations**
  ([#10](https://github.com/jpmlima/crowdgpt-rs/pull/10)).
  - **What is kept:** what the projection GEMMs of a block produce, for as
    many blocks as memory allows, so the backward does not recompute those
    GEMMs.
  - **Results at batch 1:** fp32 997 → 1068 tok/s, bf16 950 → 1011 tok/s.
  - **Shared budget:** the attention keep, the bf16 weight copies and the
    activation keep now share one memory budget. On memory shared with the
    host, it leaves room for the optimizer state, and it respects
    `--vram-gb`.
- **Native bf16 converts each GEMM operand once**
  ([#9](https://github.com/jpmlima/crowdgpt-rs/pull/9)).
  - **Weights:** converted once per optimizer step.
  - **Output gradient:** converted once per linear backward.
  - **Normed inputs:** converted once per group of projections that read
    them.
  - **Logits gradient:** converted once for all vocabulary slices of the CE
    and MTP heads.
  - **Why:** on a GB10 these conversions had taken 18% of a bf16
    micro-step.

### Added

- **ROCm native bf16 GEMMs** through hipBLAS 3.x `hipblasGemmEx`, by drluc1
  ([#12](https://github.com/jpmlima/crowdgpt-rs/pull/12)).
  - **Selection:** probed at start-up, automatic on gfx1201, and
    `CROWDGPT_BF16_GEMM=native` on other AMD GPUs.
  - **Batched bf16 attention:** opt-in on ROCm with `CROWDGPT_BF16_ATTN=1`.
- **Allocator counters in the v1.7 benchmark:** it prints the cache misses
  and blocks freed per micro-step
  ([#14](https://github.com/jpmlima/crowdgpt-rs/pull/14)).

### Changed

- **v1.7 bf16 rounding follows PyTorch autocast more closely**, by drluc1
  ([#12](https://github.com/jpmlima/crowdgpt-rs/pull/12)).
  - **What changed:** the rounding of the residual stream, the main, Q/K,
    loop and final RMSNorms, and the rotary embeddings.
  - **bf16 on CUDA** (emulated, on a card without native bf16): the mean per-parameter
    gradient difference from fp32 fell from 2.1% to 0.6%.
  - **fp32:** changes only in the last bits; losses are unchanged.
- **`CROWDGPT_BF16_GEMM` accepts on and off words**
  ([#11](https://github.com/jpmlima/crowdgpt-rs/pull/11)): `false`, `no` and
  `off` select the emulation, and `true`, `yes` and `on` select native.

### Documentation

- **README bf16 section** describes the native and emulated paths and their
  switches ([#11](https://github.com/jpmlima/crowdgpt-rs/pull/11)).
- **Doc comment fix:** the `ALLOC_COUNT` doc comment is back on its item
  ([#13](https://github.com/jpmlima/crowdgpt-rs/pull/13)).

## 2026-12-22

### Fixed

- **CUDA start-up on newer GPUs**
  ([#8](https://github.com/jpmlima/crowdgpt-rs/pull/8)).
  - **The bug:** an NVRTC older than the GPU failed at start-up, as the
    CUDA 12 NVRTC does on a GB10 (sm_121).
  - **The fix:** kernels are now compiled for the device's architecture, or
    for the newest one below it that NVRTC supports.
  - **When nothing fits** (CUDA 13 NVRTC on Pascal), the client says so.
- **v1.7 benchmark and Hugging Face fallback**
  ([#4](https://github.com/jpmlima/crowdgpt-rs/pull/4)).
  - **`--dtype`:** the benchmark resolves it like the client does.
  - **Zero arguments:** it rejects zero steps, accumulation, batch or
    sequence length.
  - **MSRV:** raised to 1.88.
  - **Failed download:** a v1.7 task whose Hugging Face download fails is
    released instead of streaming the weights from the coordinator.
- **The Metal backend compiles on macOS**, by twof
  ([#1](https://github.com/jpmlima/crowdgpt-rs/pull/1)).

### Performance

- **CUDA kernel work** ([#7](https://github.com/jpmlima/crowdgpt-rs/pull/7)).
  - **In-place fp32 GEMM autotuner:** 772.8 → 920.6 tok/s (+19%) at
    batch 2.
  - **DeltaNet backward:** coalesced kernels.
  - **Uninitialised scratch:** 14.8 → 0.9 GB of memset per micro-step.
  - **RMSNorm and L2-norm:** warp-per-row kernels, 2.8–3.8× faster.
  - **Attention keep:** the attention output is kept for the backward:
    974 → 1035 tok/s.
- **v1.7 about 21% faster:** 562 → 681 tok/s (commit 4e420ed).
  - **Batched DeltaNet path:** per block, the core forward went 23 → 9.5 ms
    and the backward 71 → 32.5 ms.
  - **CUDA caching block allocator:** freed blocks are kept for reuse,
    because each `cuMemFree` synchronizes the device.

### Added

- **Native bf16 GEMMs on CUDA**
  ([#6](https://github.com/jpmlima/crowdgpt-rs/pull/6)).
  - **What:** bf16 linear layers and LM head on cuBLAS bf16 GEMMs, using
    tensor cores on compute capability 8.0 and newer.
  - **Start-up check:** with a fallback to the fp32 emulation.
- **Profiling and debug switches**
  ([#7](https://github.com/jpmlima/crowdgpt-rs/pull/7)):
  - `CROWDGPT_KPROF` gives GPU time per kernel;
  - `CROWDGPT_POISON_ALLOC` catches reads of uninitialised scratch;
  - `CROWDGPT_GEMM_TUNE` controls the autotuner.
- **v1.7 benchmark JSON and CI**
  ([#5](https://github.com/jpmlima/crowdgpt-rs/pull/5)).
  - **JSON shape:** `ng-throughput-1`, with `peakReservedGb` measured on
    CUDA.
  - **Headers:** the client sends tokens per second per precision.
  - **CI:** fmt, clippy, tests, an MSRV check and a macOS build.
- **Crowd-v1.7 training**
  ([#2](https://github.com/jpmlima/crowdgpt-rs/pull/2)).
  - **Model:** looped DeltaNet/GQA, engram, MTP head and SPK3 deltas.
  - **Checked against PyTorch:** all 285 parameter gradients agree within
    1e-3.

## 2026-12-21

- **First release:** Rust + CUDA port of the CrowdGPT volunteer client.
- **ROCm and Metal backends** behind a common device layer, in fp32 or bf16
  autocast parity.
- **Host optimizer step:** 2.7 → 1.7 s.
- **Smaller changes:**
  - the password is hidden at the login and register prompts;
  - weight lock files are pruned;
  - advanced environment variables are documented;
  - clippy is clean.
