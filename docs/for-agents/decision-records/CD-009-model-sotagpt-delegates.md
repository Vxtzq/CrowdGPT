# CD-009: `SotaGPT` keeps construction and forward, and its former methods are separate modules

- **Status:** proposed
- **Grounding:** stated (commit messages `2fc87bc`, `f260f2d` and `085fcb0`; the PR description)
- **Open question:** Q010

## Decision

The model classes are one module each in `crowdgpt/client/model/` (attention, feed-forward, block,
engram table, `SotaGPT`). `SotaGPT` keeps construction, `forward`/`forward_features` (with the final
LayerNorm) and thin methods that delegate to `embedding`, `block_runner`, `base_weights` and
`residency` (which calls `compiling`). The attention kernels and their choice per device (`kernels`,
`kernel_select`) are separate modules used by the attention layer and the model build.

## Context

`SotaGPT` was one class of about 150 lines that also handled where each block lives and how it runs.
Commit `2fc87bc` first cut the model files so that a step "can be found by its name". Commit `f260f2d`
then moved the code of `SotaGPT`'s former methods into `embedding`, `block_runner`, `base_weights` and
`residency`; the methods now delegate to them. The kernel choice was split from the kernels in `085fcb0`.

## Why

- Stated: a step of the model should be found by its name, and a module should have one
  responsibility.
- Stated: the move changed no weights. The four-step comparison run gave the same weights after the
  split (commit `f260f2d`); a benchmark of the training step put the old and new client within about
  1% (PR description, "Verification").
- Not stated: why residency (placing blocks and the head) left `SotaGPT` rather than staying as
  methods; the commit messages give the naming rule only.

## Alternatives considered

Commit `2fc87bc` left the token embedding, the block runner and the final LayerNorm as methods of
`SotaGPT` "rather than being cut out by hand"; `f260f2d` later moved the embedding and the block
runner out; the final LayerNorm stays in `forward_features`.

## Consequences

- `SotaGPT` is now about 90 lines
  ([model/transformer.py:14-100](../../../crowdgpt/client/model/transformer.py#L14-L100)).
- The order of the steps (placement before compile, probe before kernel demotion) is not written in the
  architecture guide; each module has a one-line row in its table. To find out: the author of
  `model/kernel_select.py` and `model/compiling.py`.

## Code

- [model/transformer.py:14-100](../../../crowdgpt/client/model/transformer.py#L14-L100) (`SotaGPT`).
- [model/attention.py](../../../crowdgpt/client/model/attention.py) (`GroupedQueryAttention`), [model/transformer_block.py](../../../crowdgpt/client/model/transformer_block.py) (`Block`), [model/engram.py](../../../crowdgpt/client/model/engram.py) (`EngramMemory`).
- Guide: [docs/repo-architecture.md](../../repo-architecture.md), `model/`.
