# Efficiency measurements

Every efficiency change has to move one metric, measured the same way:
**tokens per GPU per day** and **round wall-clock**. Otherwise a win in one
place silently becomes a loss in another — a faster delta codec that costs
0.05 nats makes more tokens cheaper and the model worse.

## The harness

```bash
# the shipped configuration on whatever accelerator is present
python scripts/bench_throughput.py --steps 50

# a quick, heavily trimmed smoke run (CPU)
python scripts/bench_throughput.py --device cpu --seq 32 --batch 2 --layers 2 --steps 2
```

It drives `client.py`'s production step (`_fwl` → chunked cross-entropy, the
same autocast pick, the same optimizers) rather than a synthetic matmul, so the
number includes the parts that actually cost time.

The harness builds the v1.6 model (`SotaGPT` at 2048 context), and `--round-seq`
defaults to 2048. It does not measure Crowd-v1.7, and every number on this page
was taken on v1.6.

Output (`schema: ng-throughput-1`):

| Field | Meaning |
|---|---|
| `throughput.tokensPerSecond` | tokens of training per wall-clock second, one process |
| `throughput.tokensPerGpuDay` | `tokensPerSecond * 86400` — the headline metric |
| `throughput.peakReservedGb` | `torch.cuda.max_memory_reserved` (CUDA/ROCm only) |
| `throughput.autocast` | which dtype the step actually ran in |
| `projection.roundHours` | `roundSteps * roundSeq / tokensPerSecond / 3600` |
| `projection.tokensPerDayAtThisSize` | the same rate across `--devices` GPUs |
| `config.trimmedLayers` | non-zero means `--layers` cut the model: **smoke test only** |

`--overheads` additionally runs the step with checkpointing on and off
(`model.use_ckpt`), reporting `checkpointingCostPct` where positive means
checkpointing costs throughput.

## Measured

Radeon 890M (gfx1150, ROCm 7.2, torch 2.14.1+rocm7.2), full 658M+350M model,
bf16 autocast, `seq 512`, `bs 4`, `loss_chunk` 128 — measured with the
validation harnesses in PR #116, before this tool existed:

| Setting | tok/s | Round (500 × 2048) |
|---|---|---|
| bs 1 | 233.1 | 1.22 h |
| bs 4 (recommended, 11.4 GB) | 447.9 | 2.54 h |
| bs 8 | 487.9 | 4.66 h |
| bs 4, SDPA forced on (old default) | 427.7 | — |
| bs 4, chunked attention (new default) | 501.3 | — |

CPU, trimmed (2 of 24 blocks, `seq 64`, `bs 2`), torch 2.6.0+cu124 on 16 cores:

| Check | Value |
|---|---|
| tokens/s | 31.0 |
| checkpointing on | 30.6 tok/s |
| checkpointing off | 34.4 tok/s |
| `checkpointingCostPct` | **10.9 %** |

That CPU row is a methodology check: checkpointing costs real throughput, and
the harness measures it. It says nothing about accelerator throughput.

## Attention kernel and torch.compile (opt-in)

The attention kernel is picked once per device at model build, not on every
forward. `CROWDGPT_ATTN` sets the policy: `auto` (default, the order the old
inline dispatch used, so numerics are unchanged), `fastest` (times each
kernel that passes the check, forward+backward at the training length),
`legacy` (the old dispatch verbatim) or one of `sdpa`, `sdpa_expanded`,
`chunked`, `cudnn`. `cudnn` (CUDA bf16/fp16 only) is opt-in by name and is
never tried by `auto` or `fastest`; it falls back to the normal order when
the setup probe fails. The log line `⚡ Attention kernel: …` says which one ran.

Block compilation is **always on, on every device** (there is no flag). The
exception is v1.7 on ROCm with torch older than 2.10, which runs eager. It
compiles the blocks resident on the training device (streamed blocks, the head
and the loss stay eager). `CROWDGPT_COMPILE_BACKEND` defaults to `inductor`;
`aot_eager` checks the plumbing without generating kernels. A compile failure at
the warm-up leaves every block eager, so a device that cannot compile still
trains. Measured on an M1 Max (bs 2, seq 2048, MPS, AC power): 592 tok/s eager
vs 694 tok/s compiled, +17%.

```bash
python scripts/bench_throughput.py --steps 20                       # baseline
python scripts/bench_throughput.py --steps 20 --attn fastest        # kernel pick
python scripts/bench_throughput.py --steps 20 --no-ckpt             # if it fits
```

`--profile` adds a per-phase breakdown of one step (embedding, blocks,
head forward/backward, both optimizers), with the device synchronised at
every boundary: read the shares, not the total. On MPS it also splits the
vocab projection's backward into the split-K input gradient and the weight
gradient.

```bash
python scripts/bench_throughput.py --device mps --steps 5 --profile
```

`config.attention`, `config.attentionTried` and `config.compile` in the JSON
record what ran. Before this change the harness did not synchronise MPS, so
earlier Apple-silicon tokens/s from it are optimistic.

## What is not measured yet

- **GPU/ROCm overheads.** `--overheads` has only run on CPU. The command for a
  GPU is the same without `--device cpu`.
- **Codec loss impact (N2.3).** Requires 10 paired rounds `bf16` vs `ngd1` on
  one seed; blocked on an idle GPU.
- **Fleet-level tokens/day.** `--devices N` is arithmetic, not a scheduler
  simulation: it assumes every GPU is busy for the whole day, which the
  0.1 % download-to-contribution funnel does not deliver.

## Rule

Do not quote a number from a `--layers`/`--seq`-trimmed run as throughput.
`config.trimmedLayers` and `config.seq` are in the JSON precisely so a reader
can tell the difference.
