# Tuning the model: judging

How a single prediction is scored, how that score steers training, and how a whole model is
judged, step by step, with where each step lives in the code. Companion documents:
[architecture](TUNING-MODEL-ARCHITECTURE.md) (how the model is built; it also has the diagram of
the whole system) and [training](TUNING-MODEL-TRAINING.md) (how the loss becomes a weight update).

Paths are relative to the repository root. Line numbers are those of the commit that added this
file; the symbol name next to each link is what to search for if they have moved.

## One number, two uses

The model is judged by **next-token cross-entropy**: at each position it gives a probability to
every possible next token, and its loss is the negative logarithm of the probability it gave to
the token that actually came next. A confident correct prediction costs almost nothing, a
confident wrong one costs a lot. A model that guessed uniformly over Crowd-v1.7's 65,536 tokens
would score about 11.09 (11.93 over v1.6's 151,669); lower is better.

The same number is used in two ways:

- **To steer.** During training it is back-propagated, which is the only thing that moves the
  weights toward better predictions.
- **To judge.** Measured on text the model never trains on, it tells whether the global model
  improved. This use produces no gradients: it can only accept or reject what training produced.

```mermaid
flowchart TD
    subgraph PRED["Score one prediction"]
        P1["Hidden features at one position<br/>1536 numbers"] --> P2["Project onto the vocabulary<br/>one score per token"]
        P2 --> P3["Softmax: scores to probabilities"]
        P3 --> P4["Probability given to the true next token"]
        P4 --> P5["loss = -log(probability)"]
    end
    subgraph STEER["Steer: training loss, on each volunteer's machine"]
        S1["Mean over every position of the batch"] --> S2["Backward pass, optimizer step"]
        S2 --> S3["Weight delta sent to the coordinator"]
        S1 --> S4["Loss mean and spread reported with the delta"]
    end
    subgraph JUDGE["Judge: held-out loss, on the evaluator"]
        J1["Evaluation set pinned by hash<br/>eval/ng-eval-v1 (v1.6 only)"] --> J2["Sample fixed windows of 2048 tokens"]
        J2 --> J3["Same loss, no gradients"]
        J3 --> J4["Mean and bootstrap interval"]
        J4 --> J5{"Coordinator's gate:<br/>no worse than the accepted model?"}
        J5 -- yes --> J6["Round accepted"]
        J5 -- no --> J7["Round rolled back"]
    end
    P5 --> S1
    P5 --> J3
    S3 --> J5
```

## Scoring a prediction: steps and code

Steps 1 to 5 are the v1.6 path. On Crowd-v1.7 the forward pass is `CrowdV17.forward_features` and
the loss is `CrowdV17.forward_loss`, both in
[crowdgpt/client/model/crowd_v17.py](../crowdgpt/client/model/crowd_v17.py), which `_fwl` calls.
It computes the next-token cross-entropy, a z-loss on the scores (weight 1e-4) and the
two-tokens-ahead MTP loss (weight 0.2), over chunks of positions (1024 by default). The custom CUDA
and Metal heads (`model/vocab_head_cuda.py`, `model/vocab_head_metal.py`) compute the same sum.
The objective that is back-propagated is that sum. The loss the client reports is the plain
next-token cross-entropy, kept apart as `last_next_token_ce`.

| # | Step | What happens | Code |
|---|---|---|---|
| 1 | Hidden features | The model's output before the head: one 1536-wide vector per position. | `forward_features` in [crowdgpt/client/model/transformer.py](../crowdgpt/client/model/transformer.py#L93) |
| 2 | Scores | The features are projected onto the vocabulary with the embedding matrix, 64 positions at a time. | `_head_linear` in [training/head_projection.py](../crowdgpt/client/training/head_projection.py#L38) |
| 3 | Loss of each position | `F.cross_entropy` applies softmax and takes the negative log-probability of the true token. | `_chunk_ce` in [training/cross_entropy.py](../crowdgpt/client/training/cross_entropy.py#L13) |
| 4 | Loss of the batch | Summed in fp32 over chunks of 256 positions and divided by the number of positions: the plain mean. | `_fwl` in [training/cross_entropy.py](../crowdgpt/client/training/cross_entropy.py#L88) |
| 5 | Preview | For a few positions the client decodes the predicted and the true token and their probability, for the dashboard. | the `cards` built at the end of `_fwl`, [training/cross_entropy.py](../crowdgpt/client/training/cross_entropy.py#L132) |

Steps 2 to 4 are computed in slices only to limit memory; the value is that of one cross-entropy
over the whole batch. On 2 GiB cards the same loss is computed with the head kept on the CPU
(`StreamedCrossEntropy` in
[training/lowmem/mx250/head.py](../crowdgpt/client/training/lowmem/mx250/head.py)).

## Steering: how the score moves the weights

| # | Step | Code |
|---|---|---|
| 6 | Second term: predicting tokens further ahead, weight 0.2. Built into v1.7 (one token further, always on in training). On v1.6 it is optional, 2 to k tokens ahead, and off by default. | v1.7: `forward_loss` in `crowd_v17.py`. v1.6: `mtp_loss` in [training/mtp.py](../crowdgpt/client/training/mtp.py#L88) |
| 7 | The loss is back-propagated. | `_train_step_safe` in [training/trainstep.py](../crowdgpt/client/training/trainstep.py#L11) |
| 8 | Gradients are accumulated, clipped, checked and applied. | See the [training document](TUNING-MODEL-TRAINING.md), steps 13 to 19. |
| 9 | The task's loss is summarised: mean and standard deviation of the finite step losses. On v1.7 these are the next-token cross-entropies, without the z-loss and MTP terms. | `loss_summary`, `NextTokenCE` in [training/loss_summary.py](../crowdgpt/client/training/loss_summary.py) |
| 10 | That summary travels in the delta's header (`loss`, `lastLoss`, `lossStd`, `lossSamples`). | `submit_extra` in [training/rounds.py](../crowdgpt/client/training/rounds.py), `encode` in [transfer/delta_encode.py](../crowdgpt/client/transfer/delta_encode.py#L9) |

The loss a client reports is measured on its own training data while it is learning from it, so
it is optimistic and noisy. It is a health signal, not the measure of the global model.

## Judging: the held-out loss

This part only works with the v1.6 model. `eval/ng-eval-v1` is Qwen3 tokens (vocabulary 151,643
in its manifest) in windows of 2048, and the evaluator builds `SotaGPT`. It cannot score
Crowd-v1.7 until there is a set in the v1.7 tokenizer and the evaluator can build `CrowdV17`.

| # | Step | What happens | Code |
|---|---|---|---|
| 11 | Evaluation set | Token shards kept out of training, each pinned by SHA-256, with the sequence length, stride and tokenizer. | [eval/ng-eval-v1/manifest.json](../eval/ng-eval-v1/manifest.json), `load_manifest`, `verify_shards` in [crowdgpt/ng/eval.py](../crowdgpt/ng/eval.py#L279) |
| 12 | Windows | A fixed sample of windows, chosen by seed so that two runs score the same text. | `sample_windows` in [crowdgpt/ng/eval.py](../crowdgpt/ng/eval.py#L325) |
| 13 | Scoring | The same per-token loss as step 3, averaged per window, then over windows, with a bootstrap confidence interval. | `evaluate` in [crowdgpt/ng/eval.py](../crowdgpt/ng/eval.py#L380) |
| 14 | Report | Loss, interval, number of windows and tokens, seed, and the hashes that make the number comparable. | `EvalReport` in [crowdgpt/ng/eval.py](../crowdgpt/ng/eval.py#L146) |
| 15 | Running the client's model | Builds the client's own model from a checkpoint to produce the logits being scored. | `client_logits_from_arrays` in [crowdgpt/ng/loss_gate.py](../crowdgpt/ng/loss_gate.py#L283) |
| 16 | Gate | The coordinator stages a candidate model and asks for its held-out loss before accepting a round. | `evaluate_gate`, `make_gate_scorer` in [crowdgpt/ng/loss_gate.py](../crowdgpt/ng/loss_gate.py#L124) |
| 17 | Service | The HTTP service that answers `/eval` (loss of the current model) and `/gate` (loss of a candidate). | [scripts/hivemind_eval_service.py](../scripts/hivemind_eval_service.py) |
| 18 | GPU check, CPU verification | A community GPU computes the loss and signs a receipt; the backend verifies it on CPU. | `LossCheckReceipt`, `verify_receipt` in [crowdgpt/hivemind/loss_check.py](../crowdgpt/hivemind/loss_check.py#L325), [loss_check_service.py](../crowdgpt/hivemind/loss_check_service.py#L80) |
| 19 | Decision | Accept the round or roll it back, with what tolerance. | The coordinator, not in this repository. See [LOSS_CHECK_RUNBOOK.md](LOSS_CHECK_RUNBOOK.md). |

Tools around it:

| Tool | Purpose |
|---|---|
| [scripts/build_eval_manifest.py](../scripts/build_eval_manifest.py) | Build a hash-pinned evaluation set from raw text. |
| [scripts/reproduce_eval.py](../scripts/reproduce_eval.py) | Reproduce the published held-out loss from a fresh clone. |
| [scripts/domain_eval.py](../scripts/domain_eval.py) | Held-out loss per domain, optionally next to a reference model. |

## What can be tuned

| What | Where | Notes |
|---|---|---|
| What the model is rewarded for | v1.7: `forward_loss` in `crowd_v17.py`, with `zLossWeight` and `mtpWeight` from the task's model config. v1.6: the `F.cross_entropy` call in [training/cross_entropy.py](../crowdgpt/client/training/cross_entropy.py#L13) | No label smoothing, no per-token weights. Every volunteer has to run the same objective, so a change here is a coordinated release. |
| An additional reward for looking further ahead | v1.6 only: `CROWDGPT_MTP_TOKENS`, `CROWDGPT_MTP_WEIGHT` in [training/mtp.py](../crowdgpt/client/training/mtp.py#L125) | The only local switch that changes the objective. v1.7 has MTP built in. |
| Memory used to compute the loss | v1.7: `chunkedCeTokens` and the placement's loss chunk. v1.6: `LOSS_CHUNK` in [core/config.py](../crowdgpt/client/core/config.py), `pos_step` in `_chunk_ce` | Does not change the value. |
| What the model is judged on | The manifest: shards, sequence length, stride | A new evaluation set is a new manifest with a new name; numbers from different manifests are not comparable. |
| How precisely it is judged | `count`, `seed`, `bootstrap_iterations` of `evaluate` | More windows narrow the interval. |
| Whether a worse round is rejected | `CROWDGPT_LOSS_CHECK_MODE` (`off`, `log`, `enforce`) on the coordinator | Off by default; see the runbook. |

## Checking a change

- `uv run pytest tests/test_ng` covers the evaluator, the manifest, the gate and the certificates.
- `uv run pytest tests/test_hivemind tests/test_scripts` covers the loss check and the service.
- `python scripts/reproduce_eval.py` checks a v1.6 model against the published number.
