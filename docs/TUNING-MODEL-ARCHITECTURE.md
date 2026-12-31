# Tuning the model: architecture

How the model is built, step by step, and where each step lives in the code. Companion
documents: [training](TUNING-MODEL-TRAINING.md) (how the loss becomes a weight update) and
[judging](TUNING-MODEL-JUDGING.md) (how a prediction and a whole model are scored).

Paths are relative to the repository root. Line numbers are those of the commit that last changed this
file; the symbol name next to each link is what to search for if they have moved.

## The whole picture

One pass through the system, from the layer sizes to an accepted update of the global model.
The three coloured groups are the three documents. The model is Crowd-v1.7. The v1.6 model it
replaced is described at the end.

```mermaid
flowchart TD
    subgraph ARCH["Architecture: build the model"]
        A1["Layer sizes<br/>the task's modelConfig"] --> A2["Create layers<br/>model/crowd_v17.py"]
        A2 --> A3["Load base weights<br/>CrowdV17.load_base_weights"]
        A3 --> A4["Decide what fits on the GPU<br/>_v17_plan_placement"]
    end
    subgraph FWD["Forward pass: make a prediction"]
        F1["Token ids x"] --> F2["Token embedding<br/>CrowdV17.embed_only"]
        F2 --> F3["6 entry blocks, engram after the 2nd,<br/>8 core blocks run twice, 6 exit blocks"]
        F3 --> F4["Final RMSNorm"]
        F4 --> F5["Project onto the vocabulary<br/>tied to the embedding"]
        F5 --> F6["A score for each of 65,536 tokens"]
    end
    subgraph JUDGE["Judging: score the prediction"]
        J1["Probability given to the true next token"] --> J2["Loss = -log of that probability,<br/>plus z-loss and the MTP term<br/>CrowdV17.forward_loss"]
        J2 --> J3["Mean over all positions"]
    end
    subgraph TRAIN["Training: turn the loss into an update"]
        T1["Backward pass<br/>training/trainstep.py"] --> T2["Accumulate, clip, guard<br/>training/gradients.py, guard.py"]
        T2 --> T3["Optimizer step<br/>training/adamw.py, engram_adam.py"]
        T3 --> T4["Delta = trained - base<br/>transfer/delta_encode.py"]
        T4 --> T5["Upload<br/>transfer/upload.py"]
    end
    subgraph SERVER["Coordinator (not in this repository)"]
        S1["Cross-check and merge deltas"] --> S2["Candidate global model"]
        S2 --> S3{"Held-out loss gate<br/>(optional, off by default)"}
        S3 -- accepted --> S5["New base weights"]
        S3 -- rejected --> S6["Round rolled back"]
    end
    A4 --> F1
    F6 --> J1
    J3 --> T1
    T5 --> S1
    S5 --> A3
```

## Steps and where they are implemented

Everything in this table is in [crowdgpt/client/model/crowd_v17.py](../crowdgpt/client/model/crowd_v17.py)
unless another file is named.

| # | Step | What happens | Code |
|---|---|---|---|
| 1 | Layer sizes | Sent by the coordinator with each task. Vocabulary 65,536, width 1536, 20 physical blocks (6 entry, 8 core, 6 exit), the core run twice for 28 effective layers, 16 query heads, 4 key/value heads, head dimension 96, sequence length 4096, MLP width 4352, tied input/output embedding. The client's defaults are the same numbers. | `CrowdV17.__init__` (line 1159), and `MODEL_PRESETS["v1.7"]` in the coordinator |
| 2 | Parameter count | 661,049,233 core parameters in 285 tensors, plus 349,999,616 engram entries (683,593 rows of 512). The client refuses weights of another size. | `load_base_weights` (line 1746) |
| 3 | Which model | The task's `modelVersion` or `modelConfig` picks `CrowdV17`. A v1.6 task still builds `SotaGPT`. | `resolve_model_spec` in [model/registry.py](../crowdgpt/client/model/registry.py#L217), `_build_model` in [training/model_build.py](../crowdgpt/client/training/model_build.py#L9) |
| 4 | Token embedding | Looks up one 1536-wide vector per token id. The same matrix is the output head. | `embed_tokens`, `embed_only` (line 1500) |
| 5 | Block | Pre-norm with RMSNorm: `x = x + mix(norm1(x))`, then `x = x + mlp(norm2(x))`. `mix` is attention or gated DeltaNet. | `_v17_Block` (line 783) |
| 6 | Attention | Grouped-query attention, 16 query heads over 4 key/value heads, causal, with RMSNorm on queries and keys and interleaved rotary positions (base 50,000). The values of the first block are mixed into the values of later attention blocks (value residual). | `_v17_Block.forward`, `_v17_build_rope_tables` (line 206) |
| 7 | Gated DeltaNet | A linear-time recurrent layer that replaces attention in 6 of the 8 core blocks (the 4th and 8th core blocks keep attention). It is computed in chunks of 64 positions. | `_v17_GatedDeltaNetAttention` (line 594) |
| 8 | DeltaNet kernel | `fla` (fla-core on Triton) where the GPU and its versions allow it, otherwise `torch`, the pure PyTorch version. The client reports its choice in `X-Client-DeltaNet-Kernel` so a pool pairs identical kernels. On Apple Silicon a Metal kernel is used, and on NVIDIA the custom CUDA kernels when they are switched on. | `_detect_deltanet_kernel` (line 126), [model/deltanet_metal.py](../crowdgpt/client/model/deltanet_metal.py), [model/deltanet_cuda.py](../crowdgpt/client/model/deltanet_cuda.py) |
| 9 | Attention kernel | The attention blocks use the same kernels as v1.6, picked per device by probing. | [model/kernels.py](../crowdgpt/client/model/kernels.py), `_select_attention` in [model/kernel_select.py](../crowdgpt/client/model/kernel_select.py) |
| 10 | Feed-forward | SwiGLU: `down(silu(gate x) * up x)`, 1536 to 4352 to 1536. | `_v17_Block.forward`, with fused versions in [model/swiglu_cuda.py](../crowdgpt/client/model/swiglu_cuda.py) and [model/swiglu_metal.py](../crowdgpt/client/model/swiglu_metal.py) |
| 11 | Engram memory | Added once, after the 2nd entry block. Each position hashes its 2-gram and 3-gram of token ids into a table of 683,593 rows of width 512, averages the two rows, then normalises, projects to 1536 and scales by a learned gate. | `_v17_CompactEngramTable` (line 543) |
| 12 | Looped core | The 8 core blocks run twice. Before each pass a learned loop embedding is added, and from the second pass on the input is mixed with the output of the entry blocks. The core blocks also scale their norms per loop (Loop-FiLM). | `_v17_LoopConditioner` (line 522), `forward_features` (line 1574) |
| 13 | Final norm and head | RMSNorm, then the embedding matrix as the projection onto the vocabulary. | `forward_features`, `head_weight` |
| 14 | MTP head | In training only, a small head combines each position's features with the embedding of the next token and predicts the token two ahead. | `_v17_ExitMTPHead` (line 530), `forward_loss` (line 1660) |
| 15 | Base weights | Copies the coordinator's flat weight vector into the parameters, in their registration order. | `load_base_weights` (line 1746), [model/param_layout.py](../crowdgpt/client/model/param_layout.py) |
| 16 | Placement | Decides how many blocks, and whether the head and the engram table, live on the GPU within the memory budget, and which effective layers are checkpointed. | `_v17_plan_placement` (line 948), `_v17_initial_ckpt_plan` |
| 17 | Compilation | `torch.compile` of the blocks that live on the device, with fallback to eager. On ROCm with torch older than 2.10 v1.7 runs eager. | [model/compiling.py](../crowdgpt/client/model/compiling.py), `CROWDGPT_V17_ROCM_COMPILE` |
| 18 | Build for a task | Puts 3, 15, 16 and 17 together, and retries with a smaller batch when memory runs out. | `_build_model`, `build_with_oom_retry` in [training/model_build.py](../crowdgpt/client/training/model_build.py#L9) |

## The forward pass in detail

```mermaid
flowchart LR
    X["x: token ids<br/>B x 4096"] --> E["embed_tokens<br/>65,536 x 1536"]
    E --> EN["Entry blocks 1-2<br/>attention"]
    X --> G["engram lookup<br/>2-gram and 3-gram hash<br/>683,593 x 512"]
    EN --> P(("+"))
    G --> P
    P --> EN2["Entry blocks 3-6<br/>attention"]
    EN2 --> C["Core x 2 loops<br/>8 blocks: 3 DeltaNet, 1 attention,<br/>3 DeltaNet, 1 attention"]
    C --> EX["Exit blocks x 6<br/>attention"]
    EX --> LN["Final RMSNorm"]
    LN --> H["Output head<br/>same weights as embed_tokens"]
    H --> L["logits<br/>B x 4096 x 65,536"]
```

Each block is `RMSNorm, attention or DeltaNet, residual add, RMSNorm, SwiGLU 1536 - 4352 - 1536,
residual add`.

## What can be tuned, and what cannot

**Fixed for everyone.** The sizes in step 1, the engram table size, the layer types and the
parameter order of step 15. The base weights and every other volunteer's delta assume exactly this
shape, so a different value does not give a better model: it gives weights the coordinator
rejects. Changing them means starting a new model, with a coordinated release. Crowd-v1.7 was
such a change.

**Tunable per machine.** These change speed and memory use, not what the model computes:

| Setting | Effect | Read in |
|---|---|---|
| `--vram-gb`, `CROWDGPT_VRAM_GB` | Memory budget the placement works within. | [device/vram_budget.py](../crowdgpt/client/device/vram_budget.py#L96) |
| `CROWDGPT_UMA_VRAM_SHARE` | Share of system RAM counted as GPU memory on integrated graphics. | [device/vram_budget.py](../crowdgpt/client/device/vram_budget.py) |
| `CROWDGPT_ATTN` | Try an attention kernel first (`sdpa`, `sdpa_expanded`, `chunked`, `cudnn`). Use `cudnn` to request NVIDIA cuDNN on CUDA BF16/FP16. A failed setup probe restores the normal selection order. Unset the variable to return to `auto`. | [model/kernels.py](../crowdgpt/client/model/kernels.py#L30) |
| `CROWDGPT_ROCM_SDPA` | On ROCm, try the built-in attention before the chunked one, or not. | [model/kernels.py](../crowdgpt/client/model/kernels.py) |
| `CROWDGPT_COMPILE_BACKEND` | Backend used by `torch.compile`. | [model/compiling.py](../crowdgpt/client/model/compiling.py) |
| `CROWDGPT_V17_ROCM_COMPILE` | On ROCm, compile the v1.7 blocks (`1`), keep them eager (`0`), or decide from the torch version and DeltaNet kernel (unset). | [model/compiling.py](../crowdgpt/client/model/compiling.py) |
| `CROWDGPT_CUDA_KERNELS=1` | Switches on the custom CUDA kernels for v1.7 on NVIDIA (DeltaNet, SwiGLU, RMSNorm, vocabulary head and others). Same as the toggle in Settings, Training. Off by default. | [model/cuda_rtc.py](../crowdgpt/client/model/cuda_rtc.py) |
| `CROWDGPT_GDN_METAL=0`, `CROWDGPT_LEAN_SWIGLU_METAL=0`, `CROWDGPT_BMM_HEAD_METAL=0` | On Apple Silicon, use the PyTorch DeltaNet, SwiGLU or vocabulary head instead of the Metal kernels. | [model/deltanet_metal.py](../crowdgpt/client/model/deltanet_metal.py), [swiglu_metal.py](../crowdgpt/client/model/swiglu_metal.py), [vocab_head_metal.py](../crowdgpt/client/model/vocab_head_metal.py) |
| `CROWDGPT_OPTIM_OFFLOAD` | Keep optimizer state in host RAM so more blocks fit on the GPU (`auto`, `1`, `0`). | [device/offload_plan.py](../crowdgpt/client/device/offload_plan.py) |
| `CROWDGPT_ENGRAM=0`, `--no-engram` | Runs without the engram term. This does change what is computed; use it only for experiments. | [core/config.py](../crowdgpt/client/core/config.py) |

Activation checkpointing and where each block runs are chosen automatically from the budget
(`_v17_initial_ckpt_plan` in `crowd_v17.py`, `_initial_use_ckpt` in
[device/memory_estimate.py](../crowdgpt/client/device/memory_estimate.py) for v1.6).

## Checking a change

- `uv run pytest tests/test_client/model` covers attention kernel selection, the embedding and the
  head, the v1.7 model (`test_crowd_v17_dormant.py`) and its Metal and CUDA kernels.
- `scripts/numerical_audit.py` compares the compiled path with eager execution. It builds the
  v1.6 `SotaGPT` only.
- `tests/test_client/transfer/test_delta_layout.py` checks that the v1.6 parameter order still
  matches what the server expects.

## The v1.6 model

Crowd-v1.6 (`SotaGPT`) is the model v1.7 replaced. The client still builds it when a task asks
for it. It has a 151,669-token vocabulary (Qwen3), 24 identical blocks of grouped-query attention
and a 2560-wide SwiGLU, sequence length 2048, LayerNorm, a 227,865-row bigram engram added to the
token embedding, and 657,787,392 dense parameters. Its sizes are `MODEL_CONFIG` in
[core/config.py](../crowdgpt/client/core/config.py), the model is `SotaGPT` in
[model/transformer.py](../crowdgpt/client/model/transformer.py), and its blocks run through
[model/block_runner.py](../crowdgpt/client/model/block_runner.py) and
[model/transformer_block.py](../crowdgpt/client/model/transformer_block.py).
