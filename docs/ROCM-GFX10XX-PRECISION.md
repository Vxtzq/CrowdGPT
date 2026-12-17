# ROCm gfx10xx (RDNA1/RDNA2): bf16 autocast is emulated and ~5x slower than fp32

**TL;DR** — On RDNA1/RDNA2 GPUs (`gfx1010`–`gfx1036`, e.g. PRO V620, RX 6900 XT, RX 5700 XT),
`torch.cuda.is_bf16_supported()` returns `True`, but bf16 has no native math in the ISA:
rocBLAS emulates the GEMMs and every bf16 elementwise op pays convert overhead. Measured
end-to-end on a PRO V620 (gfx1030, ROCm 6.4): **bf16 autocast trains at 332 tok/s where fp32
trains at 1,596 tok/s — bf16 is 4.8x slower.** This client therefore skips bf16 autocast on
gfx10xx by default and trains in fp32 instead (same cohort semantics, ~5x the throughput per
card). `CROWDGPT_AUTOCAST=bf16` forces the old behavior; `CROWDGPT_AUTOCAST=fp32` forces fp32
everywhere.

## Environment

| | |
|---|---|
| GPU | 2x AMD Radeon PRO V620 (gfx1030, RDNA2, 32 GiB GDDR6) |
| ROCm | 6.4 (PyTorch ROCm build, `torch.version.hip` set) |
| Client | v4.31 |
| Model | dim=1536, 24 layers, 16 heads / 4 KV heads (GQA), head_dim=96, mlp=2560, vocab=151,669, tied embeddings (~658M params + engram) |
| Training shape | bs=2 x seq_len=2048 (4,096 tokens/microbatch), accum=8, adamw_fp32, lr=1e-4 |

## Measurements

Three independent methods, all on the same cards:

### 1. Raw GEMM microbenchmark (single matmul, 32 warmup + 100 timed iters)

TFLOPS per shape (M=4096 tokens):

| Shape | fp32 | bf16 | fp16 |
|---|---|---|---|
| Q/O-proj `[4096,1536] x [1536,1536]` | 19.0 | 11.0 | 33.2 |
| MLP up/gate `[4096,1536] x [1536,2560]` | 19.3 | 10.2 | 25.7 |
| MLP down `[4096,2560] x [2560,1536]` | 16.9 | 9.6 | 24.0 |
| Head `[4096,1536] x [1536,151669]` | 15.8 | 9.6 | 21.9 |

- bf16 is **1.4-1.8x slower than fp32 on every shape** (emulated; no native bf16 math).
- fp16 is **1.4-1.8x faster than fp32** (RDNA2 has native packed fp16 ALU).
- `torch.set_float32_matmul_precision("high")` is a **no-op on ROCm** (identical numbers to
  `"highest"`) — the usual fast-fp32 escape hatch does not exist here.

### 2. SDPA backend probe (bs=2, 16h/4kv, sl=2048, hd=96, causal)

| Backend | Result |
|---|---|
| FLASH_ATTENTION | **FAIL — no available kernel on gfx1030** |
| EFFICIENT_ATTENTION | **FAIL — no available kernel on gfx1030** |
| MATH | OK — 15.97 ms/call (materializes the full `[2,16,2048,2048]` score matrix) |

No flash/efficient attention kernel exists for gfx1030, so SDPA always falls back to MATH.

### 3. Full-model fwd+bwd+optimizer replica (block grad-checkpointed, chunked CE, 8 steps, median)

| Mode | Step time | tok/s | Effective TFLOPS |
|---|---|---|---|
| bf16 autocast | 12.33 s | 332 | 1.31 |
| fp32 | 2.57 s | **1,596** | 6.30 |
| fp16 autocast | 2.21 s | 1,851 | 7.31 |

The bf16 replica (332 tok/s) matches the production client's measured bf16 throughput
(324.6 tok/s) within 2.5% — the replica is faithful, and the fp32/fp16 numbers are
representative of what the same client would do in those modes.

### 4. Live client A/B (production client, server-assigned rounds)

| Configuration | tok/s/card | Evidence |
|---|---|---|
| bf16 autocast (server default pool) | **324.6** | steps 60-94, 12.65 s/step |
| fp32 (server-assigned fp32 cohort) | **~1,685** | steps 30-132, two rounds completed + uploaded |

Same card, same bs=2 x accum=8, same adamw32, same data-slice mechanism — the only variable
was the autocast dtype. **Ratio: 5.2x.**

## Root cause

1. **No native bf16 math on RDNA1/RDNA2.** bf16 GEMMs are emulated (rocBLAS converts and runs
   fp32-class kernels with conversion overhead): 9.6-11.0 TFLOPS vs 15.8-19.3 for fp32.
2. **Non-GEMM ops are the bigger tax.** Raw bf16 GEMM reaches 10.7 TFLOPS, but the full bf16
   autocast pipeline only achieves **1.31 TFLOPS** (12% of its own GEMM ceiling), while fp32
   achieves 6.30 (33% of its ceiling). Under autocast, softmax/LayerNorm run in fp32 anyway,
   and every bf16 elementwise op pays convert-to/compute-convert-back on an ALU with no native
   bf16 path.
3. **No flash/efficient SDPA kernel on gfx1030** — MATH backend materializes full attention
   score matrices (268 MiB bf16 / 537 MiB fp32 per layer at this shape).

fp16 avoids all three (native packed ALU, 33 TFLOPS GEMMs) but this client has no fp16
autocast path and fp16 training additionally needs loss scaling (GradScaler) to avoid gradient
underflow — tracked as future work below.

## Change

`_pick_autocast()` now skips bf16 autocast on ROCm gfx10xx (RDNA1/RDNA2) and returns fp32
instead, unless overridden:

- `CROWDGPT_AUTOCAST=bf16` — force bf16 autocast (old behavior; e.g. to deliberately join a
  bf16 pool for testing).
- `CROWDGPT_AUTOCAST=fp32` — force fp32 everywhere.
- unset/`auto` — new default: fp32 on gfx10xx, bf16 everywhere else (unchanged).

The decision flows through the single existing call path, so capability reporting
(`X-Client-Autocast`), attention-kernel selection, block compilation, training dtype, and the
cohort autocast check all stay consistent. The ROCm profile log line now reads e.g.
`bf16=True (emulated - preferring fp32)` so operators can see why.

Scope of the gfx10xx rule: **measured on gfx1030**; applied family-wide (gfx1010-gfx1036)
because no RDNA1/RDNA2 part has native bf16 math in the ISA. RDNA3 (gfx11xx) and CDNA2+
(gfx90a, gfx94x) have native bf16 and are unaffected. Unknown archs keep the old behavior.

`_reported_tokens_per_sec()` (the `X-Client-Tokens-Per-Sec` header) now skips the bf16
estimates for a device that trains in fp32. Before, it always reported the *slower* of the
bf16/fp32 rates, so a card that switched to fp32 stayed pinned to the bf16 number measured
before the switch: during the A/B above the coordinator was told 325 tok/s while the client
actually trained at 1,687, and kept its pools at the bf16-sized 208-step count. Devices that
still train in bf16 keep the slower-of-the-two cap, which exists to stop a fast rate from
sizing a task too long for the pool deadline.

## Validation

- Unit: `tests/test_rocm_fp32_autocast.py` exercises `_pick_autocast` against stubbed
  hardware — 12 cases (gfx1010/1030/1031 -> fp32; gfx1100/gfx90a/gfx942/CUDA -> bf16;
  both env overrides; `gfx1030:special` suffix; unknown-arch fallback; bf16-unsupported path).
  The throughput fix above is covered by `tests/test_throughput_header.py`.
- Integration: patched client run on a real gfx1030 with no other changes — profile line
  `bf16=True (emulated - preferring fp32)`, server assigned an fp32 cohort natively
  (`[COHORT] ... autocast=fp32`), training ran in fp32 at ~1,600+ tok/s.

## Future work

- **fp16 autocast + GradScaler**: measured 1,851 tok/s on gfx1030 (~16% over fp32 end-to-end;
  the raw GEMM advantage is larger but non-GEMM ops dominate). Needs a loss-scaling path and
  convergence validation across rounds before it is safe as a default.

- **Attention on gfx10xx**: a chunked/Triton attention path that avoids MATH-backend score
  materialization would cut both memory and time on RDNA2 (the client already ships one for
  other backends; wiring/validating it here is a candidate).

## Reproduction

1. Raw GEMM / SDPA / full-model replica: any PyTorch ROCm build on gfx10xx; benchmark shapes
   above; `torch.cuda.is_bf16_supported()` will report True — that is part of the problem.
2. Live A/B: run the client normally (bf16 pool) and compare `[THROUGHPUT]` against a run with
   `CROWDGPT_AUTOCAST=fp32` (or this patch) on the same card and cohort shape.
