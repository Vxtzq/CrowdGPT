# Tuning the model: architecture

How the model is built, step by step, and where each step lives in the code. Companion
documents: [training](TUNING-MODEL-TRAINING.md) (how the loss becomes a weight update) and
[judging](TUNING-MODEL-JUDGING.md) (how a prediction and a whole model are scored).

Paths are relative to the repository root. Line numbers are those of the commit that added this
file; the symbol name next to each link is what to search for if they have moved.

## The whole picture

One pass through the system, from the layer sizes to an accepted update of the global model.
The three coloured groups are the three documents.

```mermaid
flowchart TD
    subgraph ARCH["Architecture: build the model"]
        A1["Layer sizes<br/>core/config.py"] --> A2["Create layers<br/>model/transformer.py"]
        A2 --> A3["Load base weights<br/>model/base_weights.py"]
        A3 --> A4["Decide what fits on the GPU<br/>device/placement.py"]
    end
    subgraph FWD["Forward pass: make a prediction"]
        F1["Token ids x"] --> F2["Embedding + engram<br/>model/embedding.py"]
        F2 --> F3["24 transformer blocks<br/>model/block_runner.py"]
        F3 --> F4["Final LayerNorm<br/>model/transformer.py"]
        F4 --> F5["Project onto the vocabulary<br/>training/head_projection.py"]
        F5 --> F6["A score for each of 151,669 tokens"]
    end
    subgraph JUDGE["Judging: score the prediction"]
        J1["Probability given to the true next token"] --> J2["Loss = -log of that probability<br/>training/cross_entropy.py"]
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
        S2 --> S3["Held-out loss<br/>crowdgpt/ng/eval.py"]
        S3 --> S4{"Better than before?"}
        S4 -- yes --> S5["New base weights"]
        S4 -- no --> S6["Round rolled back"]
    end
    A4 --> F1
    F6 --> J1
    J3 --> T1
    T5 --> S1
    S5 --> A3
```

## Steps and where they are implemented

| # | Step | What happens | Code |
|---|---|---|---|
| 1 | Layer sizes | Vocabulary 151,669, width 1536, 24 layers, 16 query heads, 4 key/value heads, head dimension 96, sequence length 2048, MLP width 2560, tied input/output embedding. | `MODEL_CONFIG` in [crowdgpt/client/core/config.py](../crowdgpt/client/core/config.py#L36) |
| 2 | Parameter count | 657,787,392 dense parameters, computed from the sizes; the client refuses weights of another size. | `_calc_model_size` in [core/config.py](../crowdgpt/client/core/config.py#L71) |
| 3 | Model object | Creates the embedding, the engram table, the blocks, the final LayerNorm and the output head, and ties the head to the embedding. | `SotaGPT.__init__` in [model/transformer.py](../crowdgpt/client/model/transformer.py#L14) |
| 4 | Token embedding | Looks up one 1536-wide vector per token id. | `embed` in [model/embedding.py](../crowdgpt/client/model/embedding.py#L9) |
| 5 | Engram memory | Adds a second vector chosen by hashing the previous and current token into a 227,865-row table. | `EngramMemory` in [model/engram.py](../crowdgpt/client/model/engram.py#L8) |
| 6 | Transformer block | `x = x + attention(norm(x))`, then `x = x + mlp(norm(x))`. | `Block` in [model/transformer_block.py](../crowdgpt/client/model/transformer_block.py#L9) |
| 7 | Attention | Grouped-query attention: 16 query heads share 4 key/value heads; causal. | `GroupedQueryAttention` in [model/attention.py](../crowdgpt/client/model/attention.py#L9) |
| 8 | Positions | Rotary position tables, applied to queries and keys. | `precompute_freqs` in [model/rotary.py](../crowdgpt/client/model/rotary.py#L5) |
| 9 | Attention kernel | Several implementations of the same attention; one is picked per device by probing. | [model/kernels.py](../crowdgpt/client/model/kernels.py#L455), `_select_attention` in [model/kernel_select.py](../crowdgpt/client/model/kernel_select.py#L93) |
| 10 | Feed-forward | SwiGLU: `w3(silu(w1 x) * w2 x)`, 1536 to 2560 to 1536. | `SwiGLU` in [model/swiglu.py](../crowdgpt/client/model/swiglu.py#L8) |
| 11 | Running the blocks | Runs the 24 blocks with activation checkpointing; blocks that do not fit on the GPU are streamed from RAM. | `run_blocks` in [model/block_runner.py](../crowdgpt/client/model/block_runner.py#L7) |
| 12 | Final LayerNorm | Normalises the last block's output into the hidden features. | `forward_features` in [model/transformer.py](../crowdgpt/client/model/transformer.py#L93) |
| 13 | Output head | The embedding matrix reused as the projection onto the vocabulary. | `head_weight` in [model/transformer.py](../crowdgpt/client/model/transformer.py#L81), `_head_linear` in [training/head_projection.py](../crowdgpt/client/training/head_projection.py#L38) |
| 14 | Base weights | Copies the coordinator's flat weight vector into the parameters, in a fixed order. | `load_base_weights` in [model/base_weights.py](../crowdgpt/client/model/base_weights.py#L7), order in [model/param_layout.py](../crowdgpt/client/model/param_layout.py#L38) |
| 15 | Placement | Decides how many blocks, and whether the head, live on the GPU within the memory budget. | `_plan_placement` in [device/placement.py](../crowdgpt/client/device/placement.py#L27), `set_gpu_layers` in [model/residency.py](../crowdgpt/client/model/residency.py#L11) |
| 16 | Compilation | `torch.compile` of the blocks that live on the device, with fallback to eager. | `_apply_block_compile` in [model/compiling.py](../crowdgpt/client/model/compiling.py#L81) |
| 17 | Build for a task | Puts 3, 14, 15 and 16 together, and retries with a smaller batch when memory runs out. | `_build_model`, `build_with_oom_retry` in [training/model_build.py](../crowdgpt/client/training/model_build.py#L9) |

## The forward pass in detail

```mermaid
flowchart LR
    X["x: token ids<br/>B x 2048"] --> E["wte lookup<br/>151,669 x 1536"]
    X --> G["engram lookup<br/>hash(prev, cur)"]
    E --> P(("+"))
    G --> P
    P --> B["Block x 24"]
    subgraph Block
        N1["LayerNorm"] --> AT["Grouped-query attention<br/>16 heads over 4 key/value heads<br/>rotary positions, causal"]
        AT --> R1(("+"))
        R1 --> N2["LayerNorm"]
        N2 --> ML["SwiGLU MLP<br/>1536 - 2560 - 1536"]
        ML --> R2(("+"))
    end
    B --> LN["Final LayerNorm"]
    LN --> H["Output head<br/>same weights as wte"]
    H --> L["logits<br/>B x 2048 x 151,669"]
```

## What can be tuned, and what cannot

**Fixed for everyone.** The sizes in step 1, the engram table size, the layer types and the
parameter order of step 14. The base weights and every other volunteer's delta assume exactly this
shape, so a different value does not give a better model: it gives weights the coordinator
rejects. Changing them means starting a new model, with a coordinated release.

**Tunable per machine.** These change speed and memory use, not what the model computes:

| Setting | Effect | Read in |
|---|---|---|
| `--vram-gb`, `CROWDGPT_VRAM_GB` | Memory budget the placement works within. | [device/vram_budget.py](../crowdgpt/client/device/vram_budget.py#L65) |
| `CROWDGPT_UMA_VRAM_SHARE` | Share of system RAM counted as GPU memory on integrated graphics. | [device/vram_budget.py](../crowdgpt/client/device/vram_budget.py) |
| `CROWDGPT_ATTN` | Force an attention kernel (`sdpa`, `sdpa_expanded`, `chunked`) instead of probing. | [model/kernels.py](../crowdgpt/client/model/kernels.py#L30) |
| `CROWDGPT_ROCM_SDPA` | On ROCm, try the built-in attention before the chunked one, or not. | [model/kernels.py](../crowdgpt/client/model/kernels.py) |
| `CROWDGPT_COMPILE_BACKEND` | Backend used by `torch.compile`. | [model/compiling.py](../crowdgpt/client/model/compiling.py#L54) |
| `CROWDGPT_OPTIM_OFFLOAD` | Keep optimizer state in host RAM so more blocks fit on the GPU (`auto`, `1`, `0`). | [device/offload_plan.py](../crowdgpt/client/device/offload_plan.py) |
| `CROWDGPT_ENGRAM=0`, `--no-engram` | Runs without the engram term. This does change what is computed; use it only for experiments. | [core/config.py](../crowdgpt/client/core/config.py#L54) |

Activation checkpointing and where each block runs are chosen automatically from the budget
(`_initial_use_ckpt` in [device/memory_estimate.py](../crowdgpt/client/device/memory_estimate.py#L68)).

## Checking a change

- `uv run pytest tests/test_client/model` covers attention kernel selection, the embedding and the
  head.
- `scripts/numerical_audit.py` compares the compiled path with eager execution on the real model.
- `tests/test_client/transfer/test_delta_layout.py` checks that the parameter order of step 14
  still matches what the server expects.
