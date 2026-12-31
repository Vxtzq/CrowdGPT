# Crowd-v1.8 Candidate #1: Architecture, Optimizer, and Empirical Rationale

**Status:** Draft Canary Candidate (`modelVersion: "v1.8"`, `architecture: "CrowdV18"`, `innerOptimizer: "normuon"`)  
**Scope:** Strictly dormant for canonical `Crowd-v1.6` and `Crowd-v1.7` clients. Registered via `crowdgpt/client/model/registry.py` so updated clients advertise `X-Client-Model-Versions: v1.6,v1.7,v1.8` and can serve Canary Server Mode tracks without touching canonical `v1.7`.

---

## 1. Executive Summary

`Crowd-v1.8` Candidate #1 is the synthesis of 20 controlled research waves (~400 timed GPU runs on identical 500W RTX 5090 hardware, ~500M pure Epoch-1 FineWeb tokens per 40-minute run, verified with 512-window paired tests and `n=1,000` `lm-eval` + 4K WikiText-2 + in-context copying benchmarks).

At production scale (`d=1536`, 6 entry + 8 looped core $\times$ 2 + 6 exit = 20 physical / 28 effective blocks, 65,536 vocab, 4,096 context), **Candidate #1 uses slightly fewer dense parameters than `Crowd-v1.7` (`657.96M` vs. `661.05M` core, `-0.47%`; `1.008B` total including the `350.0M` sparse Engram table)** while compounding every positive architectural, initialization, optimization, and online-aggregation finding discovered across the research campaign:

- **Solo 40m (`d=512`, `72.3M` total, ~500M tokens):**
  - First sub-`3.15` 40-minute held-out loss (**`3.1482`**, `wall_TR = 2.736x` vs. dense B0; vs. **`3.3203`** for Ep-1 `v1.7` dense baseline, `3.2815` raw `held_64`).
  - First `>41%` `n=1,000` 5-task zero-shot average (**`41.42%`** with monotonic batch ramp; **`41.02%`** with core FFN reallocation), **WikiText-2 4K PPL = `32.12`**, **LAMBADA = `21.3%` / `199.0` PPL** (`v0_rmsnorm` reached **`198.6` PPL**).
- **Synchronous 200-step DiLoCo (`40m`):** **`3.2056`** held-out (`-0.0197` nats, `t = -23.43`, `464/512` windows won over Wave 18 best; first sub-34 DiLoCo WT-2 at **`33.95`**).
- **Production Online Async (`CROWDGPT_AGG_MODE="online"`, `40m`):** **`3.3706`** held-out (**`-0.0574` nats, `t = -66.85`, `510/512` windows won** over the prior `v1.7+` online best; **`39.32%`** 5-Avg, first sub-40 online WT-2 at **`39.73`**, and **`-173.0`** LAMBADA PPL improvement `523.5 -> 350.5`).

---

## 2. Production Geometry (`Crowd-v1.7` vs. `Crowd-v1.8` Candidate #1)

| Component | `Crowd-v1.7` (Canonical) | `Crowd-v1.8` Candidate #1 (Canary) | Param Delta |
|---|---:|---:|---:|
| Width / Heads / Context / Vocab | `d=1536`, `16Q/4KV x 96`, `4096`, `65,536` | Identical | `0` |
| Physical / Effective Blocks | `6 + 8x2 + 6` (`20` phys / `28` eff, `maxLoops=3`) | `6 + 8x2 + 6` (`20` phys / `28` eff, `maxLoops=2`) | `-26.1K` (no dead `lp=2` slices) |
| Feed-Forward Network | 3-matrix SwiGLU (`4352` uniform) | 2-matrix `ReLU^2` (`entry=[6528,6528,4864x4]`, `core=8x8192`, `exit=[4864x4,6528,6528]`) | **`0`** (`+7.3%` eff. FFN capacity) |
| Value Residual Anchor (`v0`) | Raw `v` from `entry[0]` | `RMSNorm(v)` (`v0RmsNorm=True`, `embScale=1.0`) | `0` |
| Core Loop Specialization | Shared GDN `ab` bias, shared `v_res_alpha`, scalar `loop_alpha` | Per-loop GDN `ab_bias`, per-loop `v_res_alpha`, per-channel `loop_alpha_vec`, scalar core `resid/x0` anchors | `+1.8K` |
| Cross-Layer Residual Mixing | None | Phase-boundary MUDD (`L1.B0` `J=10` + `PostCore` `J=18`, BF16 snapshots, zero-init) | `+90.0K` |
| Gated DeltaNet (`6` core layers) | `beta in (0,1)`, `S_0=0`, no short-conv, stateless chunk step | `beta in (0, 1.90)` Householder, per-loop rank-8 `S_0` (`max_frob=2.2`), causal `k=4 + SiLU` conv on `qkv`, causal chunk momentum | `+433.5K` |
| Attention Output Gating (`14` GQA layers) | Ungated SDPA output | Qwen3 headwise `Linear(d, 16)` + bias `+2.0` | `+344.3K` |
| Sparse Engram (`683,593 x 512`) | Uncanonicalized 2/3-gram avg + scalar `tanh(gate)` | Context-gated (`k_proj`/`v_proj` RMSNorm dot gate, bias `-2.0`) + pure 2-gram (`engram_2only`) + offline Racine N1 ByteLevel canon | `+789.5K` core (`0` table delta) |
| Training Auxiliary Objective | Dense `t+2` MTP head (`mtpWeight=0.2`) + Z-loss (`1e-4`) | 1/4-strided cosine loop self-distillation (`loopDistillWeight=0.25`) + Z-loss (`1e-4`), `mtpWeight=0.0` | `-4,723.2K` |
| **Total Core Parameters** | **`661,049,233`** | **`657,959,004`** | **`-3,090,229` (`-0.47%`)** |
| **Sparse Engram Table** | **`349,999,616`** | **`349,999,616`** | **`0`** |
| **Grand Total Parameters** | **`1,011,048,849`** | **`1,007,958,620`** | **`-3,090,229` (`-0.31%`)** |

---

## 3. Reasoning & Empirical Evidence for Each Alteration

Every change in Candidate #1 passed isolated 1-change ablations, stacked interaction checks, and paired 512-window significance testing against the preceding champion before promotion.

### 3.1 Architecture Alterations (`crowdgpt/client/model/crowd_v18.py`)

1. **Iso-Parameter 2-Matrix `ReLU^2` MLP + 128-Aligned Core-Weighted Width Reallocation**
   - **What changed:** Replaces `Crowd-v1.7`'s 3-matrix SwiGLU (`gate_proj`, `up_proj`, `down_proj`, width `4352`) with a 2-matrix `ReLU^2` MLP (`up_proj`, `down_proj`, uniform iso-param width `6528`), and shifts FFN width from the 8 interior entry/exit blocks (`4864`) into the 8 looped core blocks (`8192`) while keeping the outermost entry blocks (`entry[0..1]`, pre-Engram) and readout exit blocks (`exit[4..5]`) at full `6528`. All widths are multiples of `128`.
   - **Why:**
     - Switching SwiGLU to iso-param `ReLU^2` won **`-0.0088` nats** (`t = -11.55`, Wave 19), cut one matmul per block, reduced activation memory (saving 1 pre-activation tensor instead of 2), and simplified NorMuon bucketing.
     - Because every core block runs twice per forward pass, shifting zero-net parameters into the looped core increases effective 28-block FFN capacity by **`+7.3%`** (`196,096` vs. `182,784` effective width) at `0` extra parameters.
     - In Wave 20 (`w20_v18_cand1_realloc`), exact iso-param core reallocation tied wall-clock FineWeb CE (`3.1553` vs. `3.1552`) while sweeping downstream generalization: **`41.02%`** `n=1,000` 5-Avg (#2 all-time), **all-time `ARC-Easy = 39.5%`**, **tied #1 `WT-2 @4K = 32.12`**, **all-time early-position `0-16 = 4.621`**, and **sharpest Wave 20 copying (`rep2 = 0.634`)**.

2. **Decoupled Value-Residual Anchor Normalization (`v0RmsNorm=True`, `embScale=1.0`)**
   - **What changed:** Applies `RMSNorm` to the raw value tensor `v0` extracted from `entry_blocks[0]` before injecting it into downstream Full-GQA value residuals, while explicitly keeping token embedding scale at `1.0`.
   - **Why:** Without normalization, `v0`'s scale drifts over training relative to deeper blocks' `v` projections, distorting the `(1 - lam) * v + lam * v0` blend. Wave 19 accidentally coupled `v0_rmsnorm` with `emb_scale = sqrt(d)` (which blew up early residual scale and hurt by `+0.0151` nats). Decoupling `v0_rmsnorm=True` with `emb_scale=1.0` in Wave 20 flipped that by **`-0.0221` nats** into a **`-0.0070` landslide win (`t = -10.58`, `347/512` windows)** — setting the **first sub-3.15 40-minute held-out loss (`3.1482`, `wall_TR = 2.736x`)**, `WT-2 = 32.14`, and `LAMBADA PPL = 198.6` at `0` extra parameters and `0.0%` wall-clock cost.

3. **Loop-Specialized Core Dynamics + Scalar Core Anchors (`loopCore=True`, `loopAnchors=True`)**
   - **What changed:** Gives each core loop pass its own GDN decay/write bias (`ab_bias[lp]`), its own Full-GQA value-residual gate (`v_res_alpha[lp]`), per-channel loop-reentry interpolation (`loop_alpha_vec[lp-1, d]`), and per-block per-loop scalar residual/entry anchors (`x = resid_lambda * x + x0_lambda * x_entry`). Also sets `maxLoops = numLoops = 2` so zero untrained `lp=2` slices sit idle in the flat weight vector.
   - **Why:** In `v1.7`, the core weights run twice with identical gating biases and only a single scalar `loop_alpha` between loops, forcing pass 1 (local feature assembly) and pass 2 (global refinement) to share identical recurrence timescales. Loop specialization unlocked strong pass-1 vs. pass-2 divergence (`ab_bias` separation and loop-specific `S_0` norms) with `<0.01%` parameter overhead and measurable gains both solo and under DiLoCo.

4. **Phase-Boundary MUDD Cross-Layer Mixing (`muddBoundaries=True`)**
   - **What changed:** Places lightweight input-dependent cross-layer residual mixing generators (`MuddMixGen`, Xiao et al., arXiv:2502.12170) strictly at the **two core phase boundaries** — loop-1 entry (`J = 10` snapshots) and post-core exit (`J = 18` snapshots) — storing BF16 layer snapshots while keeping the live residual stream in FP32, and preserving the cheap intra-loop scalar anchors. Initialized with `w2 = 0, a = 0` for exact `0.0` step-0 identity.
   - **Why:** Placing MUDD at *every* core block (`mudd_cross`) added ~2.5% memory traffic and degraded under DiLoCo (`+0.0110` nats worse) because 9 dense generators competed with outer averaging. Restricting MUDD strictly to phase boundaries (`mudd_boundaries`) beat full MUDD by **`-0.0061` solo** and **`-0.0110` under DiLoCo** (Wave 18/19), capturing multi-depth routing right where representation phases change for just `90K` parameters (`0.014%` of core).

5. **Upgraded Gated DeltaNet (`beta_scale=1.90`, Low-Rank `S_0`, Causal `k=4 + SiLU` Short-Conv, Chunk Momentum)**
   - **Householder `beta_scale = 1.90` (bias-matched):** Extends the DeltaNet step size from `(0, 1)` to `(0, 1.90)`, allowing negative eigenvalues (`I - beta k k^T`) so the fast-weight state can actively reflect/erase stale associations instead of only decaying them. Bias is initialized to `logit(sigmoid(-1.6) / 1.90) = -2.3332` for exact step-0 parity with `v1.7`.
   - **Per-Loop Low-Rank Initial State `S_0` (`rank=8`, `max_frob=2.2`):** Factors each `(loop, head)` initial memory state as `S_0 = s0_a^T @ s0_b` bounded by `S_0 / (1 + ||S_0||_F / 2.2)`. Complementary half-zero `N(0, hd^-0.5)` initialization guarantees `S_0 == 0` identically at step 0 while providing full-rank gradients to both factors at step 1 (and contiguous slices for streaming server initialization).
   - **Causal Short-Conv `k=4 + SiLU` on `(q, k, v)`:** Lag-0 initialized to `1.0` and lags `1..3` to `0.0` (exact linear-tap identity before `SiLU`), giving linear-attention heads local n-gram phase alignment before L2-normalized key/query updates.
   - **Forward-Pass Chunk Momentum (`gdn_momentum`):** Adds a learned per-loop, per-head fast-weight velocity accumulator (`S_n = exp(g_n) S_{n-1} + dS_n + lam * M_{n-1}`, `M_n = eta * M_{n-1} + (1 - eta) * dS_n`, with `eta = 0.85 * sigmoid(p0)` and `lam = 0.80 * tanh(p1)` initialized to `lam = 0`). Gives GDN test-time second-order state smoothing strictly across causal chunk boundaries; beat Titans-style surprise gating (`gdn_surprise`) cleanly on both solo and DiLoCo in Waves 15–17.
   - Together, these four GDN upgrades stacked super-additively (`108.5%` combined retention in Waves 12–16).

6. **Qwen3 Headwise Gated Attention (`attnGateHeadwise=True`, `attnGateBias=2.0`)**
   - **What changed:** Multiplies each Full-GQA head's SDPA output by `sigmoid(Linear(d, H)(h) + bias)` (`bias = +2.0` -> `sigmoid = 0.881` at step 0) before `o_proj`.
   - **Why:** Eliminates attention-sink energy accumulation and gives each head an input-dependent "no-op" gate (Qwen3-Next finding). Headwise gating (`Linear(d, 16)`) captured the full quality win of elementwise gating (`Linear(d, 1536)`) at `96x` fewer parameters (`344K` vs. `33M`) and `<0.15%` compute overhead (Wave 15).

7. **Context-Gated Pure 2-Gram Engram + Offline Racine N1 Canonicalization (`engram_canon.py`)**
   - **What changed:** Keeps the exact `683,593 x 512` (`350M`) sparse table, but:
     1. Replaces `v1.7`'s scalar `tanh(gate)` with input-dependent RMSNorm dot-product context gating (`sigmoid(<RMSNorm(k_proj(e)), RMSNorm(h)> / sqrt(d) - 2.0) * v_proj(e)`), allowing the model to reject hash collisions based on context.
     2. Applies offline **Racine N1 ByteLevel key canonicalization** directly from the bundled `v17_preview.txt` (folds `15,035 / 65,472` case/space/accent alphabetic duplicates with `0` false collisions on code/punctuation/UTF-8 bytes, `0` trainable params, `0` network downloads).
     3. Switches from 2/3-gram averaging to **pure 2-gram (`engram_2only`)**, cutting hash lookups, CPU-GPU sparse transfers, and scatter work in half while eliminating cross-order hash collisions in the shared table (Wave 17).
   - **Why we kept Engram (Direct Necessity Proof):** A dedicated Wave 20 from-scratch `no_engram` control (`engramBuckets = 0`, identical KR 500W 5090 silicon, `7,734` steps / `506.9M` tokens vs. `cand1_final`'s `7,618` steps / `499.3M` tokens) proved that removing Engram only saves **`0.95%`** P9 step time (`303.5 ms` vs. `306.4 ms`; `1.52%` full-run average `310.3 ms` vs. `315.1 ms`) while degrading held-out CE by **`+0.0382` nats (`t = +42.49`, Engram won `502/512` windows!)** (`3.1934` vs. `3.1552`), hurting `n=1,000` **WikiText-2 4K PPL by `+1.46`** (`33.98` vs. `32.52`), **LAMBADA by `-1.9pp` / `+19.1` PPL** (`18.6% / 220.0` vs. `20.5% / 200.9`), and **in-context copying `rep2_64` by `+0.271`** (`1.161` vs. `0.890`). At ~1% compute cost for `-0.038` nats, Engram is one of the highest-ROI components in the stack.

8. **1/4-Strided Cosine Loop Self-Distillation Replacing Dense MTP (`loopDistillWeight=0.25`, `mtpWeight=0.0`)**
   - **What changed:** Removes `v1.7`'s training-only `4.72M`-param `t+2` MTP head by default (`mtpWeight = 0.0`) and adds a lightweight 1/4-strided cosine alignment loss from loop-0 core output to the detached final core output (`0.25 * (1 - cos(h_loop0[:, off::4], h_core[:, off::4].detach()))`).
   - **Why:** Dense MTP adds a full second `65,536`-vocab projection and backward pass (~15–18% wall-clock tax in `v1.7`) that consistently lost wall-clock CE against plain CE + loop distillation across Waves 11–19. Strided cosine loop distillation teaches pass 1 to form cleaner early representations for pass 2 at **`0` extra parameters**, **`0` inference cost**, and `<0.2%` training cost. (`mtpWeight` remains a live `modelConfig` knob if future 1B+ ablations re-enable it.)

---

### 3.2 Inner Optimizer & Training Dynamics (`normuon.py`, `batch_ctrl.py`)

9. **Global `NorMuon` + Polar Express + Cautious Weight Decay (`innerOptimizer: "normuon"`)**
   - **What changed:** Replaces plain AdamW on 2-D hidden weight matrices (`q/k/v/o/g`, `up/down`, GDN projections) with shape-bucketed **NorMuon** combining:
     - **Polar Express** 5-step minimax quintic orthogonalization (Amsel et al., arXiv:2505.16932, `1.01` BF16 safety scaling): cuts ill-conditioned BF16 orthogonalization error by ~2x versus stationary Newton-Schulz in the exact same 5 batched matmuls (`0.00 ms` tax; Wave 17/18).
     - **Long-axis EMA variance equalization** (`beta2 = 0.95`) with exact Frobenius norm preservation (`arXiv:2510.05491`), preventing wide/tall FFN matrices from developing dead rows/columns.
     - **Cautious Weight Decay** (`muonWeightDecay = 0.03`, Chen et al. 2025): applies decay only where the orthogonalized update and weight agree in sign (`u * p > 0`), eliminating destructive shrinkage against active gradient directions (Wave 17/19/20).
     - **Strict parameter routing:** Embeddings (`embed_tokens`), 1-D norms/biases, attention output gates (`o_gate`), MUDD generators, GDN control/state params (`ab_bias`, `s0_a/b`, `conv_w/b`, `mom_p`), and Engram projections stay on **AdamW (`beta2 = 0.999`)**, and `engram.table` stays on `_EngramAdam`. `warmup._set_optimizers_lr` preserves `muonLrScale` (`1.25 / 1.40 = 0.893`) across linear warmup.
   - **Why:** NorMuon + Polar Express + CWD is the single largest optimizer multiplier in the entire research program (Waves 6–20), lifting wall-clock efficiency by `~1.35x` over AdamW and transferring cleanly through both synchronous DiLoCo and online asynchronous aggregation.

10. **Opt-In Monotonic Noise-Scale Batch Ramp (`batch_ctrl.py`, Solo/Canary Only)**
    - **What changed:** Provides `MonotonicNoiseBatch` + bounded-VRAM `MicroNoiseProbe` (`<= 32 MiB`) for solo/canary tasks when `modelConfig.batchCtrlMonotonic` is enabled. Estimates McCandlish `B_simple = tr(Sigma) / ||G||^2` via pooled EMAs and ratchets gradient accumulation strictly upward (`new_acc = min(hi, max(accum, target))`). **Never active inside paired cross-check cohorts.**
    - **Why:** Plain unconstrained noise-scale batch control crashed by `+0.0152` nats in Wave 19 due to noisy downward drops (`7 -> 3`). Adding the 1-line monotonic ratchet in Wave 20 (`w20_v18_cand1_mono_batch`) produced a smooth `2 -> 3 -> 4 -> 5 -> 6` ramp and flipped the result by **`-0.0213` nats** into **`3.1491` held-out**, **all-time raw loss `3.2283`**, **first `>3.0x` `step_TR` (`3.185x`)**, **first `>41%` `5-Avg` (`41.42%`)**, **all-time `PIQA = 59.2%`**, and **all-time `LAMBADA = 21.3%`**.

---

### 3.3 Server-Side Initialization & Online Aggregation (`CrowdGPT-Server`)

11. **Frequency-Ranked Nyström Bigram-PPMI Embedding Init (`tools/svd_init_v18.py`)**
    - Initializes `embed_tokens.weight` (`[65536, 1536]`) before step 0 using the exact PSD eigendecomposition of the top-4096 frequent-token Bigram-PPMI matrix extended via Nyström to all 65,536 tokens, matched to `std = 0.02`.
    - **Why:** Because `embed_tokens` is tied to `lm_head`, starting with `E_a . E_b ~ BigramPPMI(a, b)` gives the model structured bigram semantics on step 0 at **`0` training FLOPs, `0` inference FLOPs, `0` extra params, and `0` bandwidth**. Delivered **`-0.0274` nats (`t = -34.31`)** at 40 minutes in Wave 19 with `0/489` held-window overlap.

12. **Trunk-Only Momentum Lookahead (`MLA`, `CROWDGPT_OUTER_MLA_ALPHA=0.9`)**
    - In `CrowdGPT-Server`, applies `d_eff = d + alpha * (d - d_prev)` on trunk parameters `[wte_end:]` (strictly excluding `wte` where `wte_outer_momentum = 0.0`) inside the streaming 16 MiB banded aggregator before outer Nesterov (`server_lr = 0.7`, `outer_momentum = 0.5`).
    - **Why:** In `CROWDGPT_AGG_MODE="online"`, volunteers compute deltas against stale checkpoints (`lag` pools behind). MLA first-order extrapolation directly cancels async staleness lag: in Wave 20 (`w20_online_cand1_mla`), Candidate #1 + MLA achieved **`3.3706` (`-0.0574` nats, `t = -66.85`, `510/512` windows won)**, first sub-40 online `WT-2 = 39.73`, and **`-173.0` LAMBADA PPL**. Strictly `0.0` (off) on `v1.6` and `v1.7`.

13. **EDM2 PowerEMA `gamma = 16.97` Default for `v1.8`**
    - Lowers `v1.8`'s default PowerEMA exponent from `64.0` to `16.97` (`mean lag ~ T / 19`), matching the optimal noise-smoothing window verified across Waves 10–20 (`v1.7` retains `64.0` unchanged).

---

## 4. What Was Deliberately Left Out (and Why)

| Tested Idea | Result | Why Excluded from Candidate #1 |
|---|---|---|
| Full-core MUDD (`mudd_cross`) | `+0.0110` worse under DiLoCo vs. `mudd_boundaries` | 9 dense generators fight outer averaging; boundary-only captures the gain at 1/5 the cost. |
| `emb_scale = sqrt(d)` | `+0.0151` loss (Wave 19) | Inflates early residual norm and slows convergence; `v0_rmsnorm` alone wins `-0.0070`. |
| Unconstrained (non-monotonic) `NoiseBatch` | `+0.0152` crash (Wave 19) | Noisy gradient variance spikes shrink `accum` mid-run; monotonic ratchet flips it to `-0.0061`. |
| Dense `t+2` MTP (`mtpWeight=0.2`) | Slower wall-clock CE (Waves 11–19) | Full second 65k vocab head costs ~15–18% wall-clock; loop self-distillation is free at inference. |
| `4-gram` / `split23` Engram | Neutral-to-worse vs. `engram_2only` (Wave 17) | Higher lookup traffic & hash sparsity without beating pure 2-gram + N1 canon. |
| Titans `gdn_surprise` | Lost to `gdn_momentum` under DiLoCo (Wave 17) | Chunk momentum is smoother and more stable under delayed outer updates. |
| BF16-TC K-FAC Emb Preconditioner (`kfac32`) | `0.00 ms` tax, `196.1` LAMB PPL, `+0.0028` CE trade-off (Wave 20) | Kept out of core stack for simplicity on top of `svd_init`; remains an optional future knob. |
| Elastic Loop Depth (`ELR`) | Strong `k=3` (`3.1815`, Wave 19) | Adds mid-run switching schedule complexity; best evaluated in a follow-up canary track (`v1.8-cand2`). |
| Outer Muon on online async server | Lost by `+0.0179` (`0.70/0.50`) to `+0.1423` (`0.40/0.85`) vs. Online Nesterov (Wave 18) | Sync 200-step DiLoCo strong, but online per-pool server needs MLA + Nesterov (`0.70/0.50`) for low-RAM streaming stability. |

---

## 5. Launching as a Canary Track

Once Canary Server Mode (`CrowdGPT-Server` PR #195) and this candidate are deployed, an operator can create the `v1.8-cand1` canary track at 10% solo traffic with zero impact on canonical `Crowd-v1.7`:

```bash
curl -fsS -X POST "https://node.example/api/admin/canary/tracks" \
  -H "X-Admin-Secret: $CROWDGPT_ADMIN_SECRET" \
  -H "Content-Type: application/json" \
  -d '{
    "trackId": "v1.8-cand1",
    "label": "Crowd-v1.8 Candidate #1 (ReLU2 + MUDD-B + v1.8-GDN + NorMuon)",
    "modelVersion": "v1.8",
    "basePreset": "v1.8",
    "hfRepoId": "CrowdGPT/Crowd-v1.8-cand1",
    "initMode": "ln_identity",
    "requiredCapabilities": ["v18_cand1", "normuon", "polar_express", "cwd"],
    "trafficShare": 0.10,
    "leaseTasks": 5,
    "targetLr": 0.0004,
    "targetWarmupSteps": 10,
    "targetLocalSteps": 500,
    "serverLr": 0.7,
    "outerMomentum": 0.5,
    "wteOuterMomentum": 0.0,
    "minAggDeltas": 1
  }'
```

*(Optional pre-step-0 upgrade: run `python tools/svd_init_v18.py --shards <prefix_shards> --patch-bin <track_dir>/checkpoints/model_latest.bin` while the track is `paused` before setting `status: "active"` to inject Nyström Bigram-PPMI initial embeddings.)*
