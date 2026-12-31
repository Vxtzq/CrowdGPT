# crowdgpt-rs

GPU client for the CrowdGPT volunteer network, a port of the Python client. It
trains both the Crowd-v1.6 and the Crowd-v1.7 models, whichever the
coordinator's task asks for. It supports NVIDIA (CUDA), AMD (ROCm) and Apple
(Metal) with two training precisions, fp32 and bf16 autocast parity. It runs on
Linux and macOS. Windows is not supported (WSL2 works).

When the Python client starts it, the binary reports the Python client's
version to the coordinator (`CROWDGPT_CLIENT_VERSION`). Run on its own, it
sends its built-in `X-Client-Version: 4.45`, so a coordinator with a higher
minimum version refuses it with HTTP 426.

The binary has three modes:

- **volunteer client** (default): logs in, fetches tasks from the coordinator,
  trains on the local GPU and uploads the sparse delta;
- **`--bench`**: local training-step throughput benchmark (`ng-throughput-1`),
  for v1.6 or, with `--v17`, for v1.7;
- **`--check`**: tells whether this machine can train. It opens the GPU, which
  loads NVRTC and cuBLAS and compiles the kernels, then checks one kernel and
  one GEMM against the CPU. It prints one `[check] ok <device>` or
  `[check] fail <reason>` line and exits 0 or 1, without weights and without
  talking to the coordinator. `--device cuda|rocm|metal` picks the backend.

[CHANGELOG.md](./CHANGELOG.md) lists what has changed, with the speed-ups
each change measured.

## Download

GitHub Actions builds `crowdgpt_rs/` of
[Vxtzq/CrowdGPT](https://github.com/Vxtzq/CrowdGPT) for every change on `main`
and puts the binaries on the
[crowdgpt-rs](https://github.com/Vxtzq/CrowdGPT/releases/tag/crowdgpt-rs)
prerelease. Each one is named after the git tree of `crowdgpt_rs/` it was built
from, `crowdgpt-rs-<tree>-linux-x86_64` for Linux with an NVIDIA or AMD card
(glibc 2.35 or newer) and `crowdgpt-rs-<tree>-macos-aarch64` for Macs with
Apple silicon. Next to each binary, `.sha256` holds its SHA-256 sum and
`.commit` names a commit with that tree. From a checkout of CrowdGPT:

```bash
tree=$(git rev-parse origin/main:crowdgpt_rs | cut -c1-12)
name=crowdgpt-rs-$tree-linux-x86_64
base=https://github.com/Vxtzq/CrowdGPT/releases/download/crowdgpt-rs
curl -LO "$base/$name" -LO "$base/$name.sha256"
sha256sum -c "$name.sha256"
install -m 755 "$name" ~/.local/bin/crowdgpt-rs
```

The Mac build can wait for a runner, so its newest binary may be a version
behind the Linux one.

With the CrowdGPT client installed no CUDA toolkit is needed, the program uses
the CUDA 12 NVRTC and cuBLAS of the client's venv. A Mac binary downloaded with
a browser may need `xattr -d com.apple.quarantine` before macOS runs it.

## Backends and precision

| Backend | Detection | Runtime compiler | BLAS | Default precision | `X-Client-Backend` |
|---|---|---|---|---|---|
| NVIDIA CUDA | `libcuda.so.1` | NVRTC (dynamic) | cuBLAS (dynamic) | `bf16` | `CUDA` |
| AMD ROCm | `libamdhip64.so` | hipRTC (dynamic) | hipBLAS (dynamic) | `bf16` | `ROCM` |
| Apple Metal | system Metal | Metal Shading Language | MPSMatrixMultiplication | `fp32` | `MPS` |

`CROWDGPT_BACKEND=auto|cuda|rocm|metal` forces a backend. On Linux `auto` tries
CUDA first and then ROCm; macOS uses Metal.

`--dtype auto|fp32|bf16` (or `CROWDGPT_DTYPE`) selects the numeric mode; in the
volunteer client `CROWDGPT_DTYPE` is the environment fallback. `auto`
chooses bf16 on CUDA/ROCm and fp32 on Metal, matching the official Python
client. A cohort task can override this with `crossCheck.targetAutocast`
(`bf16` or `fp32`); a client that cannot run bf16 aborts the round cleanly.

### bf16 mode

The bf16 path follows PyTorch bf16 autocast, using explicit
round-to-nearest-even at every point where autocast inserts a bf16 cast:

- linear projections round inputs, weights and output to bf16 while accumulating
  in fp32 (`C = round_bf16(round_bf16(A) @ round_bf16(W)^T)`);
- LayerNorm, softmax, embedding and cross-entropy stay fp32;
- SwiGLU rounds its intermediate and output;
- by default attention runs fp32 math on bf16-rounded Q/K/V and rounds the result;
- in v1.7 the residual stream stays in fp32 across loop and MTP boundaries.
  Fused RMSNorm rounds after scaling. Rotary embeddings follow the eager
  PyTorch bf16 products in both forward and backward;
- every micro-batch gradient contribution is rounded to bf16 before being added
  to the fp32 master gradient.

The tensors the model keeps stay fp32, so the same code runs on every backend.
The GPU determines how the bf16 matrix products run.

- **Native (CUDA, compute capability 8.0 and newer: Ampere, Ada, Hopper,
  Blackwell).** The linear layers and the LM head run on cuBLAS bf16 GEMMs
  (tensor cores) with fp32 accumulation. An operand that several GEMMs read
  is converted to packed bf16 once: dY once per linear backward, a normed input
  once per group of projections, and the weight matrices once per optimizer
  step when their bf16 copies fit in memory (about 1.3 GB for v1.7). Attention keeps the fp32 math on
  bf16-rounded Q/K/V.
- **Native (Linux ROCm, hipBLAS 3.x).** Automatic selection enables packed
  bf16 GEMMs on gfx1201. Set `CROWDGPT_BF16_GEMM=native` to request them on
  another ROCm GPU. Check the startup log for `hipblasGemmEx`. If support is
  missing or the startup probe fails, the backend uses emulation.
- **Emulated (older CUDA cards such as Pascal and Turing, other ROCm GPUs by
  default, Metal).** The
  operands are rounded to bf16 values in fp32 tensors and multiplied with fp32
  GEMMs. On cards without bf16 tensor cores this is also the fastest path.

With default attention, both paths round at the same points. Differences in
fp32 accumulation order can affect the low bits. Check the bf16 mode by
comparing model losses and per-parameter gradient norms against the official
Python client on identical inputs.

To compare the paths on one card, `CROWDGPT_BF16_GEMM=emulate` forces the
emulated path. On CUDA, `=native` forces cuBLAS bf16 GEMMs, even on pre-Ampere
cards where cuBLAS runs them without tensor cores. On the native path,
`CROWDGPT_BF16_WEIGHT_COPY=0` drops the bf16 weight copies to save memory
and converts the weights at each GEMM. `CROWDGPT_BF16_COPIES=0` turns off
every bf16 copy, converting both operands at every GEMM.

For offline v1.7 experiments, `CROWDGPT_BF16_ATTN=1` also enables native
batched BF16 GEMMs for grouped-query attention on supported ROCm systems.
The default is off. Look for `ROCm BF16 attention: hipblasGemmStridedBatchedEx`
at startup. A missing symbol or failed probe keeps the original SGEMM path.
The new path packs Q/K/V and the output gradient once per attention pass
when the copy cache is available. It rounds attention probabilities and
score gradients on input to the batched products. Accumulation, softmax
and DeltaNet recurrence stay in fp32. This changes rounding. Test compatibility
with peers on your hardware before enabling it in a shared pool.

Run the ROCm checks on an idle GPU with
`CROWDGPT_BACKEND=rocm CROWDGPT_BF16_GEMM=native CROWDGPT_BF16_ATTN=1 cargo test --release bf16 -- --ignored --test-threads=1`.

## Memory and speed (v1.7)

The backward recomputes each block's forward from its checkpoint. After the
first micro-step, the v1.7 engine uses the memory left over to keep tensors
that spare that work, in this order:

1. **Attention output of the GQA layers.** The backward then does not
   recompute the attention. Each layer costs 24 MiB at batch 2 × 2048.
2. **bf16 copies of the weight matrices**, on the native bf16 path only.
   The GEMMs then read the weights without converting them. The copies take
   about 1.3 GB.
3. **Block activations**: the q/k/v projections (DeltaNet: q/k/v/g/α/β), the
   attention output projection, and the MLP gate and up projections. The
   backward then skips the GEMMs of its recompute. This costs about 205 MiB
   per GQA block and 270 MiB per DeltaNet block at batch 2 × 2048.

On CUDA, the budget for these is:

- free memory, plus the blocks cached by the allocator;
- less the peak scratch that the first micro-step needed;
- less `CROWDGPT_ATTN_KEEP_MARGIN_MB` (256 MiB).

Other backends use the driver's free memory less the margin. On memory
shared with the host (integrated GPUs, Apple silicon), the budget also
leaves room for the optimizer state. `--vram-gb` caps the total.
`CROWDGPT_ATTN_KEEP_LOG=1` prints the decisions:

```
attention kept for 16 of 16 GQA layers (384 MiB)
activations kept for 6 of 28 blocks (1176 MiB)
```

On an 11 GB card, fp32 at batch 2 × 2048 keeps every attention
layer and 5–6 blocks, and batch 1 keeps all 28 blocks. Keeping changes
speed only. Gradients match the recompute path within the run-to-run noise
of atomic adds. `CROWDGPT_ATTN_KEEP=0` and `CROWDGPT_ACT_KEEP=0` turn the
keeps off.

Profiling tools:

- `CROWDGPT_KPROF=1` (CUDA) prints the GPU time per kernel and GEMM shape,
  for the micro-step and for the window end;
- `CROWDGPT_V17_PROF=1` prints the time per phase;
- the v1.7 benchmark prints allocations, cache misses and blocks freed per
  micro-step. Misses and frees should be close to 0 once the cache has warmed
  up, which takes two warm-up micro-steps (the default). The keeps planned
  after the first one take blocks out of the cache, so the next micro-step
  allocates its scratch again. With `--warmup 1` those allocations land in
  the timed run and show up as a few misses per micro-step.

## Testing and build

```bash
cargo build --release
cargo test --release
```

On Linux no CUDA/ROCm toolkit is needed at build time: CUDA is loaded
dynamically through `cudarc` and ROCm through `libloading`. On macOS the Metal
framework ships with the OS.

On Linux the binary itself prefers the CUDA 12 NVRTC and cuBLAS of the
CrowdGPT Python venv when it has them. It links them into
`~/.cache/crowdgpt-rs/libshim` and starts itself again with that directory
first on `LD_LIBRARY_PATH`, because the loader reads that path only at start-up
and a CUDA 13 NVRTC no longer compiles for Pascal. `CROWDGPT_RS_CUDA_LIBS=0`
turns this off.

`run.sh` extends `LD_LIBRARY_PATH` automatically using, in order:
`CROWDGPT_NVIDIA_DIR` (a `site-packages/nvidia` dir), the CrowdGPT Python venv
(`~/.local/share/crowdgpt/.venv`), and the system CUDA toolkit
(`/opt/cuda`, `/usr/local/cuda`). ROCm libraries are found via `ROCM_PATH` /
`HIP_PATH` or `/opt/rocm/lib`.

```bash
./run.sh --help
```

## Requirements

- NVIDIA: GPU compute capability 5.0 or newer. NVRTC compiles the kernels at
  start-up for the card's architecture. When NVRTC is older than the card,
  it compiles for the newest architecture it knows below it, and the driver
  compiles that PTX for the GPU. Users run it on cards from Pascal (sm_61)
  to Blackwell (sm_120) and the GB10 (sm_121). CUDA 13's NVRTC no longer
  targets Pascal: use the CUDA 12 libraries from the CrowdGPT venv on those
  cards.
- VRAM: about 6–7 GB free for v1.6 at batch 2 × seq 2048. v1.7 needs more:
  its weights alone are about 2.6 GB in fp32, and at batch 2 × 2048 it peaks
  at about 9.3 GB in fp32 before keeping anything (see
  [Memory and speed](#memory-and-speed-v17) and `peakReservedGb` in the
  benchmark JSON).
- AMD: ROCm 6 or 7 with HIP, hipBLAS and hipRTC (`libamdhip64`,
  `libhipblas`, `libhiprtc`). The kernels are compiled by hipRTC for the
  device's gfx target.
- Apple: macOS with Metal.
- Rust 1.88+ (edition 2024; the locked dependencies need 1.88).

## Volunteer client

```bash
./run.sh --login --user NAME          # asks for the password, saves the session
./run.sh --register --user NAME --email ADDR
./run.sh --dry-run                    # fetch task metadata only (exit 0 ok, 5 no task;
                                      # waits while the coordinator is matchmaking)
./run.sh                              # train until stopped
./run.sh --rounds 1                   # train one round and exit
./run.sh --dtype fp32                 # force fp32
./run.sh --dtype bf16                 # force bf16 autocast parity
```

The session, device id, throughput history and Hugging Face weight cache live
in `~/.local/share/crowdgpt/checkpoints` (shared with the Python client;
override with `--state-dir` or `CROWDGPT_STATE_DIR`). Other options:

- `--server URL` coordinator; `--token T` / `CROWDGPT_TOKEN`; `--user` +
  `--password` / `CROWDGPT_PASSWORD` for a one-off login; `--anon` to train
  without an account
- `--no-engram` (or `CROWDGPT_ENGRAM=0`) to train without the engram table
- `--vram-gb N` caps the GPU memory budget (default: free memory minus 1.5 GB)
- `--sparse-container sk2|sk1` (or `CROWDGPT_SPARSE_CONTAINER`), default `sk2`
- `--no-hf` (or `CROWDGPT_HF_WEIGHTS=0`) streams weights from the coordinator
  instead of Hugging Face

Exit codes: `0` ok, `1` error, `2` authentication/usage error, `5` no task
(`--dry-run`), `6` cohort abort, `7` coordinator rejected this client.

`--password` and `--token` are visible to other users of the machine in the
process list (`ps`). Prefer `--login` once (the password prompt does not echo)
or the `CROWDGPT_PASSWORD` / `CROWDGPT_TOKEN` environment variables.

### Running from the CrowdGPT client

Since 4.50 the CrowdGPT client lists crowdgpt-rs (CUDA), (ROCm) and (Metal)
among its backends. It runs the binary set in `CROWDGPT_RS_BIN`, else a
`crowdgpt-rs` next to its `client.py`, else the one on the `PATH`.

The client runs `crowdgpt-rs run --server URL --no-tui --device cuda ...`.
The leading `run` is dropped, `--device cuda|rocm|metal` sets
`CROWDGPT_BACKEND` unless it is set already, and `--no-tui` and `--layout`
are accepted and ignored. There is no Vulkan backend here, so
`--device vulkan` exits with an error. Status, training and round lines
follow Burn's format, so the client's dashboard follows the run. Ctrl+C or
SIGTERM ends the current micro-step without submitting the partial work and
gives an upload 15 s more. A second signal quits at once.

### Advanced environment variables

These are for testing and debugging. Most override what the coordinator asks
for, and a delta it does not expect can be rejected.

| Variable | Default | Effect |
|---|---|---|
| `CROWDGPT_ORCHESTRATORS` | — | Comma-separated extra coordinator URLs, tried in turn when one fails |
| `CROWDGPT_DELTA_CODEC` | from server, else `off` | Force the base delta codec: `off` (dense bf16), `sparse` or `ngd1` |
| `CROWDGPT_SPARSE_FRAC` | from server, else `0.02` | Fraction of entries kept by the sparse codec |
| `CROWDGPT_SPARSE_MIN_ENTRIES` | `1` | Minimum entries the sparse codec emits |
| `CROWDGPT_ENGRAM_CODEC` | from server, else `bf16` | Engram row codec: `bf16` or `q4` |
| `CROWDGPT_ENGRAM_DELTA_MAX_FRAC` | `0.10` | Largest share of engram rows uploaded |
| `CROWDGPT_ENGRAM_DELTA_MASS` | `0.995` | Share of the engram update mass the uploaded rows should cover |
| `CROWDGPT_CLIENT_LR` | `1e-4` | Base learning rate (ignored when a cohort task sets `targetLr`) |
| `CROWDGPT_CLIENT_ENGRAM_LR` | `1e-4` | Engram learning rate (same rule) |
| `CROWDGPT_EMB_SHARED` | `0.1` | Shared-embedding projection factor; `1` turns the projection off |
| `CROWDGPT_EMB_SHARED_AT` | `2026-12-05T18:00:00Z` | Tasks created before this UTC time train without the projection |
| `CROWDGPT_DILOCO_INNER` | `0` | Value reported as `dilocoInner` in the submit metadata |
| `CROWDGPT_ROCM_VRAM_FRACTION` | — | `0.5`–`1.0`: scale the memory budget on discrete AMD GPUs |
| `CROWDGPT_EMAIL` | — | Email for `--register` |
| `CROWDGPT_VENV_NVIDIA` | Python venv path | `site-packages/nvidia` dir of the CrowdGPT venv, for `run.sh` and the binary |
| `CROWDGPT_RS_CUDA_LIBS` | — | `0`: the binary keeps the loader's own search for NVRTC and cuBLAS instead of the venv's |

Settings that also have a command-line option or are described above:
`CROWDGPT_BACKEND`, `CROWDGPT_DTYPE`, `CROWDGPT_STATE_DIR`, `CROWDGPT_TOKEN`,
`CROWDGPT_PASSWORD`, `CROWDGPT_ENGRAM` (`0` = `--no-engram`),
`CROWDGPT_HF_WEIGHTS` (`0` = `--no-hf`), `CROWDGPT_SPARSE_CONTAINER`.

Performance and debugging switches. Boolean switches are on when set to
anything but `0`, `false`, `no`, `off` or empty:

| Variable | Effect |
|---|---|
| `CROWDGPT_DN_STREAMED` | v1.7: use the streamed DeltaNet path (one chunk at a time, less memory, slower) instead of the batched one |
| `CROWDGPT_DN_FUSED` | v1.7 batched DeltaNet path, CUDA and ROCm: `0` walks the chunk recurrence with five small launches per chunk instead of one fused kernel per layer |
| `CROWDGPT_FUSED_PREP` | v1.7, CUDA and ROCm: `0` prepares the GQA q/k/v (layout, qk-norm, RoPE, value residual, kv expansion) and the DeltaNet inputs and output (layout, L2 norm, SiLU, output norm and gate) with one kernel per step instead of one per tensor |
| `CROWDGPT_BF16_GEMM` | CUDA bf16 mode: `native` (or `1`/`true`/`yes`/`on`) forces cuBLAS bf16 GEMMs, `emulate` (or `0`/`false`/`no`/`off`) the fp32 emulation; default native on compute capability 8.0+ (see [bf16 mode](#bf16-mode)) |
| `CROWDGPT_BF16_WEIGHT_COPY` | Native bf16, v1.7: on by default; `0` drops the bf16 copies of the weight matrices |
| `CROWDGPT_BF16_COPIES` | Native bf16: on by default; `0` turns off every bf16 operand copy |
| `CROWDGPT_BF16_ATTN` | ROCm, v1.7: opt-in native bf16 batched GEMMs for grouped-query attention (see [bf16 mode](#bf16-mode)) |
| `CROWDGPT_ATTN_KEEP` | v1.7: `0` turns off keeping the attention outputs; `all` keeps every GQA layer regardless of memory (see [Memory and speed](#memory-and-speed-v17)) |
| `CROWDGPT_ACT_KEEP` | v1.7: `0` turns off keeping block activations; `all` keeps every block regardless of memory |
| `CROWDGPT_ATTN_KEEP_MARGIN_MB` | v1.7: memory in MiB that the keeps and the bf16 weight copies leave free (default 256) |
| `CROWDGPT_ATTN_KEEP_LOG` | v1.7: print how many layers, blocks and bf16 weight matrices were kept |
| `CROWDGPT_NO_ALLOC_CACHE` | CUDA: free device memory immediately instead of caching freed blocks |
| `CROWDGPT_GEMM_TUNE` | CUDA: `0` turns off the fp32 GEMM autotuner. Its choices are timed, so runs can differ in the last bits; turn it off for bit-for-bit comparisons |
| `CROWDGPT_GEMM_TUNE_LOG` | CUDA: print the autotuner's decisions |
| `CROWDGPT_KPROF` | CUDA: GPU time per kernel, GEMM shape, copy and memset, printed by the benchmarks; `2` also splits kernels by grid and block size |
| `CROWDGPT_POISON_ALLOC` | Fill scratch buffers that skip zeroing with NaN, to catch a read before the write |
| `CROWDGPT_TRACE_ALLOC` / `CROWDGPT_TRACE_ALLOC_ALL` | Log device allocations of 1 MiB and more / all of them |
| `CROWDGPT_V17_PROF` | v1.7: print per-phase times (syncs the device at each phase) |
| `CROWDGPT_V17_DEBUG` | v1.7: extra diagnostics on stderr |
| `CROWDGPT_V17_SERIAL` | v1.7 bench: run the batch row by row on a one-row engine |
| `CROWDGPT_V17_LAYOUT` | v1.7 bench: print the parameter layout |
| `CROWDGPT_V17_DUMP=DIR` | v1.7 `--ref-json`: dump block-0 tensors to `DIR` |
| `CROWDGPT_V17_SPK3_OUT=DIR` | v1.7 bench: write the SPK3 block and the raw fp32 delta to `DIR` |
| `CROWDGPT_DN_TEST=DIR` | v1.7 bench: run only the DeltaNet core on `DIR/in.bin` and write `DIR/rust.bin` (`CROWDGPT_DN_REPS` repeats it) |

## Benchmark

```bash
./run.sh --bench --steps 4 --warmup 1 --batch 2 --seq 2048 --out /tmp/bench.json
./run.sh --bench --dtype fp32 --steps 4 --batch 2 --seq 2048
./run.sh --bench --dtype bf16 --steps 4 --batch 2 --seq 2048
./run.sh --bench --v17 --steps 4 --warmup 2 --batch 2 --seq 2048
```

By default it picks the newest `model__*.safetensors` and
`engram__*.safetensors` from
`~/.local/share/crowdgpt/checkpoints/hf_weights/blobs`; override with
`--model`, `--engram` or `--blobs-dir`. Other options:

- `--steps N --warmup N --batch N --seq N`
- `--no-engram` benchmarks the model without the engram table
- `--accum N` (default `max(1, round(131072 / (batch*seq)))`)
- `--seed N` for the token RNG
- `--x-file FILE --y-file FILE`: raw little-endian i32 `batch*seq` tokens for
  reproducible verification against a reference
- `--debug`: backend, precision, timings, loss and gradient norm on stderr
- `--grad-report`: per-parameter dense gradient norms after the first warm-up
  step. With `--v17`, `CROWDGPT_GRAD_REPORT_STEP=N` reports after warm-up
  micro-step N instead, with the gradients summed over micro-steps 0 to N.
- `--v17`: benchmark Crowd-v1.7 (blobs are picked by size, so v1.6 and v1.7
  blobs can share the directory)
- `--ref-json FILE` (with `--v17`): compare one micro-step against a PyTorch
  reference (loss, per-parameter gradient norms, sampled gradient values)

`--dtype` defaults to `CROWDGPT_DTYPE`, else `auto`, for both models. The JSON
records `backend`, `device`, `cuda`/`hip` version (the loaded cuBLAS/HIP
library), `weightDtype`, `throughput.autocast` and `throughput.peakReservedGb`
(measured allocator high-water mark on CUDA, an estimate elsewhere). The v1.7
document has the same shape plus `throughput.gradNorm`, `throughput.finite`,
allocations per micro-step, `config.deltanetPath` and `config.deltanetFused`.
The v1.7 benchmark also prints, on stderr, the allocator cache misses and
blocks freed per micro-step.

## Architecture

- `src/backend/`: `Device` / `Buf` / `Arg` abstraction and the CUDA, ROCm and
  Metal implementations. Kernels live in `src/kernels.cu` (compiled by NVRTC or
  hipRTC) and `src/kernels.metal` (Metal Shading Language). The CUDA backend
  also has the caching block allocator, the fp32 GEMM autotuner, the kernel
  profiler and the bf16 operand copies. `src/backend/rocm/bf16.rs` holds the
  ROCm native bf16 GEMMs.
- `src/engine.rs`: Crowd-v1.6 training step (embedding + engram, 24 transformer
  blocks with RoPE/GQA/chunked causal attention/SwiGLU, activation
  checkpointing, fused chunked cross-entropy head, fp32/bf16 modes, dense
  AdamW + sparse engram Adam + shared-component projection).
- `src/v17.rs`, `src/v17_engine.rs`: Crowd-v1.7 config, parameter layout and
  training step (6 entry blocks, 8 core blocks looped twice with FiLM, 6 exit
  blocks; GQA attention and DeltaNet blocks, value residual, engram, MTP head,
  z-loss).
- `src/dn.rs`: chunked DeltaNet forward/backward. With T a multiple of the
  chunk size it runs the state-independent work for all chunks at once
  (batched path, more memory) and walks only the state recurrence chunk by
  chunk, in one kernel per layer on CUDA and ROCm (`k_dn_recur_fwd` and
  `k_dn_recur_bwd`, which keep the state in shared memory); otherwise, or if
  that scratch does not fit, it streams one chunk at a time.
- `src/delta.rs`: SPK3 (v1.7), SPK2/SPK1 sparse, dense bf16, NGD1 and engram
  q4 codecs.
- `src/client/`: coordinator protocol, auth, Hugging Face cache, rounds,
  heartbeat and uploads.

## License

GPL-3.0, the same license as [CrowdGPT](https://github.com/Vxtzq/CrowdGPT), of
which this is a port. See [LICENSE](./LICENSE).
