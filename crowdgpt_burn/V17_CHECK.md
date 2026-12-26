# Crowd v1.7 training in Burn

Crowd v1.7 is the default for `crowdgpt-burn run` and `crowdgpt-burn task`. Existing launchers that pass `--v17` still work. Use `--v16` (or `CROWDGPT_BURN_V16=1`) only for the legacy Crowd v1.6 task; `CROWDGPT_BURN_V17=0` also selects the legacy path. Use `CROWDGPT_BURN_BIN` to point a launcher at the newly built executable. An old binary cannot run a v1.7 task. A server setting alone cannot install the binary.

**Keep this experimental build on an isolated coordinator until paired multi-update tests pass.** The offline commands below never request a task or upload a delta. A command using `run` participates in training and submits updates.

## Supported tasks

- The v1.7 preset uses 65536 vocabulary entries, 4096 positions, 20 physical blocks, 28 effective layers, tied readout, 2/3-gram Engram, MTP and Z-loss. The loader reads 661,049,233 core parameters and 349,999,616 table entries. It checks all tensor lengths against Python in the offline test.
- The coordinator supplies a BF16 checkpoint, a shard of little-endian uint16 tokens, a fixed batch of one or two, accumulation, learning rate and warmup. Burn uses the assigned chunk and reported dataset size. No 3000-chunk assumption is necessary. A v1.7 client announces the current 4.56 protocol, its own BURN device backend, FP32 AdamW and the reference DeltaNet kernel family (`torch` in the protocol). Its implementation uses Rust tensor operations. BF16 compute, FLA, AdamW8bit and free batch sizing are unsupported. Verified HF checkpoint patches (`xor-zlib-v1`) are downloaded, reconstructed and checked against the base, target and patch SHA-256 values before use.
- The trainer keeps FP32 master weights, gradients, moments and block inputs in host memory. It processes sequences serially, recomputes each block during backward, tiles causal attention and both readouts, and updates only touched table rows. Allow substantial host memory. The v1.6 low-VRAM placement estimates, preview cards and layout settings do not describe this experimental path.
- Without a control codec, a sparse task uses SPK2. [Server PR 112](https://github.com/Vxtzq/CrowdGPT-Server/pull/112) can request `v17-fp32-1` at 6.25% density. SPK3 preserves the 124 small tensors in FP32 before sparsifying the other parameters. Each task starts with zero residual, as in the Python client. Other protected densities and unknown codecs stop the task. Q4 and BF16 Engram rows use the existing upload format.

## Reproduce the checks

Start at the client root with the usual Python client dependencies, NumPy, PyTorch, safetensors and a supported Rust toolchain. The optional data comparison uses the same local raw 10 MiB slice with at least 602 complete windows of 4097 IDs for both commands. Omit both `--shard` options to skip it.

```sh
python tools/burn_v17_reference.py fixture.json --shard /path/to/slice.bin
cd crowdgpt_burn
cargo test --locked
cargo run --locked -- v17-check ../fixture.json --device cpu --shard /path/to/slice.bin
```

To check a synthetic full-layout SPK3 packet separately, append `--spk3-output ../sample.spk3` to the last command and use a new output file. From the crate directory, with a checkout containing server PR 112 and its Python dependencies, run the following with assertions enabled.

```sh
python ../tools/burn_v17_check_spk3.py /path/to/server ../fixture.json ../sample.spk3
```

## Full checkpoint replay

From the crate directory, set `BURN_V17_FIXTURE` to a writable test directory containing the matching flat `model_bf16.safetensors`, `engram_bf16.safetensors` and `slice.bin`. The test uses the first 17 token IDs for one 16-position CPU update by default. It runs all 28 layers and writes a local `delta-*.gz`. Use the printed filename in the comparison command. The Python script replays that step, decodes both SPK3 blocks with the server parser, checks the Q4 trailer structure and reports similarity. It can require tens of GB of RAM. These measurements do not establish an acceptance threshold.

```sh
export BURN_V17_FIXTURE=/path/to/local/fixture
cargo test --locked full_size_v17_checkpoint -- --ignored --nocapture
python ../tools/burn_v17_compare.py /path/to/server "$BURN_V17_FIXTURE/delta-<pid>-0.gz"
```

For a separate hardware check with the same test, use a slice with at least 4097 IDs, set `BURN_V17_POSITIONS=4096` and select a device with `BURN_V17_DEVICE=rocm`, `cuda`, `metal` or `vulkan`. Build an optimised binary for throughput tests. GPU kernel compilation may take several minutes.

## Measurements on 21 December 2026

- CPU unit suite on Linux with Burn 0.22.1 and Rust 1.100.1 passed 116 tests. The full checkpoint test is opt-in and ran separately. Two runs produced byte-identical compressed files.
- A loopback coordinator received the v1.7 headers from the actual CPU executable. An incompatible v1.6 assignment stopped before weight download.
- The small full-depth model uses width 32, a 128-token vocabulary and two 17-position examples. Across 286 tensors the full graph's relative gradient error against Python was 0.0000164. The checkpointed trainer's one-step update differed by 0.041% in relative L2 at LR 0.0004. All 301 real-shard batch pairs matched the Python hashes.
- On a full-size v1.7 checkpoint rounded to BF16, CPU training at LR 0.0004 for one 16-position step gave loss 1.612972 in Burn and 1.612932 in PyTorch. The two decoded SPK3 core updates had cosine 0.99874, norm ratio 0.999995 and 99.89% index overlap. Both moved the Engram gate by +0.000400007. The server decoder read 41,457,553 entries including all 151,441 controls. Its Q4 decoder also read 30 Engram rows of width 512.
- Earlier component checks on an AMD Radeon AI PRO R9700 with ROCm passed 11 DeltaNet forward/backward cases and the small full-graph model. The long DeltaNet case used two heads of width 16. The width-96 case used 129 positions. These checks predate the checkpointed trainer.

## Full-context ROCm replay, 22 December 2026

The first 4096-position FP32 run returned non-finite loss. Repeated squaring
in the Gated DeltaNet triangular solve overflowed for strongly correlated
keys. The new blockwise inverse avoids those high matrix powers. A regression
test checks the outputs and gradients against a direct recurrence for
143 repeated keys, spanning two chunks and a partial chunk.

On one AMD Radeon AI PRO R9700, a single offline 4096-position training step
with batch size one completed forward, backward, AdamW and SPK3 encoding.
Burn loss was 4.754341 versus 4.754323 in PyTorch FP32. The decoded core
updates had cosine 0.998725, norm ratio 0.999986 and 99.86% index overlap.
Both moved the Engram gate by +0.000400007. The server decoder read 151,441
finite controls and 5,965 finite Q4 rows. The Q4 codec selects rows by mass.
This check did not establish per-row numerical equivalence.

The test took 601 seconds end to end. Sampled peaks were 5.15 GiB of device
memory and 13.01 GiB of host RSS. This single test includes startup costs
and cannot predict sustained throughput. No live task was requested and
no update was uploaded. The Rust suite passed 117 tests with this hardware
test run separately.

## Before general release

Measure full-size 4096-position throughput, peak host RAM and VRAM on each supported device. Run two same-backend clients on identical multi-update assignments on an isolated coordinator. Verify cross-check acceptance, round deadlines, interrupted tasks and retries before rolling out a rebuilt client. A one-step CPU comparison cannot establish long-run agreement or hardware support.
