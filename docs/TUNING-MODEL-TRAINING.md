# Tuning the model: training

How one volunteer's machine turns a task into a weight update, step by step, and where each step
lives in the code. Companion documents: [architecture](TUNING-MODEL-ARCHITECTURE.md) (how the
model is built; it also has the diagram of the whole system) and
[judging](TUNING-MODEL-JUDGING.md) (how a prediction and a whole model are scored).

Paths are relative to the repository root. Line numbers are those of the commit that added this
file; the symbol name next to each link is what to search for if they have moved.

## One task, end to end

```mermaid
flowchart TD
    subgraph SETUP["Set up the task"]
        A["Task from the coordinator<br/>seed, steps, batch size, accumulation,<br/>precision, optimizer, learning rate, warmup"] --> B["Base weights"]
        B --> C["Build the model"]
        A --> D["Token shard: windows of 4097 tokens<br/>(2049 on v1.6)"]
    end
    subgraph STEP["One micro-step, repeated"]
        E["Batch x, y<br/>y is x shifted by one token"] --> F["Forward pass"]
        F --> G["Cross-entropy loss"]
        G --> H["+ z-loss and MTP term on v1.7<br/>(optional MTP on v1.6)"]
        H --> I["Scale by 1 / accumulation"]
        I --> J["Backward pass<br/>out-of-memory ladder on failure"]
    end
    subgraph UPDATE["One optimizer step, every 'accumulation' micro-steps"]
        K["Rescale a partial window"] --> L["Clip dense gradients to norm 1.0"]
        L --> M{"Gradients finite?"}
        M -- no --> N["Skip this step<br/>abandon the task after 3"]
        M -- yes --> O["Warmup: scale the learning rate"]
        O --> P["AdamW step on dense weights"]
        P --> Q["Embedding projection"]
        Q --> R["Sparse Adam step on engram rows"]
    end
    subgraph FINISH["Finish the task"]
        S["Weights finite?"] --> T["Loss mean and spread"]
        T --> U["Delta = trained - base<br/>dense, sparse or 1-bit"]
        U --> V["Upload in the background"]
    end
    C --> E
    D --> E
    J --> K
    R --> E
    R --> S
```

## Steps and where they are implemented

| # | Step | What happens | Code |
|---|---|---|---|
| 1 | Task | The coordinator assigns a shard and, for a cross-checked pool, the exact settings every member must use. | `fetch_task_metadata` in [crowdgpt/client/transfer/task_fetch.py](../crowdgpt/client/transfer/task_fetch.py#L8), `_parse_task_meta` in [training/task_meta.py](../crowdgpt/client/training/task_meta.py#L29) |
| 2 | Learning rate and warmup | Read from the task, bounded, with a local default of 1e-4 and no warmup. For v1.7 the coordinator's default peak is 4e-4, and it can follow a warmup-stable-decay schedule set on the coordinator. | `_parse_target_lr`, `_parse_target_warmup_steps` in [training/learning_rate.py](../crowdgpt/client/training/learning_rate.py#L37) |
| 3 | Base weights | Downloaded from Hugging Face or the coordinator, cached by content. | `fetch_weights_from_hf` in [transfer/weights.py](../crowdgpt/client/transfer/weights.py#L65) |
| 4 | Data | Streams a slice of a token shard; a batch is `bs` windows, inputs and targets shifted by one. On v1.7 a window is 4097 uint16 tokens from `CrowdGPT/CrowdGPT-v2-600B`. In a pool, every member reads the same windows in the same order. | `StreamingShardDataset`, `get_batch` in [transfer/dataset.py](../crowdgpt/client/transfer/dataset.py#L12) |
| 5 | Precision | bf16 where the device supports it, unless the pool requires fp32. | `resolve` in [training/round_autocast.py](../crowdgpt/client/training/round_autocast.py#L5) |
| 6 | Batch size | From the memory budget, or the pool's value. | `recommend_batch_size` in [device/batch_sizing.py](../crowdgpt/client/device/batch_sizing.py#L8) |
| 7 | Model build | See the [architecture document](TUNING-MODEL-ARCHITECTURE.md). | `build_with_oom_retry` in [training/model_build.py](../crowdgpt/client/training/model_build.py#L29) |
| 8 | Accumulation | Micro-batches per optimizer step: the pool's value, or about 131,072 tokens' worth. Each loss is scaled by its inverse. | `as_`, `ls` in [training/rounds.py](../crowdgpt/client/training/rounds.py#L131) |
| 9 | Calibration | Outside a pool, a few timed steps to estimate how many steps fit in the round. | [training/rounds.py](../crowdgpt/client/training/rounds.py#L204) |
| 10 | Forward and loss | Hidden features, then next-token cross-entropy in chunks. On v1.7 `_fwl` hands over to `CrowdV17.forward_loss`, which adds the z-loss and the MTP term. See the [judging document](TUNING-MODEL-JUDGING.md). | `_fwl`, `_chunk_ce` in [training/cross_entropy.py](../crowdgpt/client/training/cross_entropy.py#L13), `forward_loss` in [model/crowd_v17.py](../crowdgpt/client/model/crowd_v17.py) |
| 11 | Multi-token term | Optional, and v1.6 only. Extra projections predict tokens 2 to k ahead through the same head. v1.7 has its own MTP head, always on in training. | `mtp_loss` in [training/mtp.py](../crowdgpt/client/training/mtp.py#L88), `_add_mtp` in [training/mtp_hook.py](../crowdgpt/client/training/mtp_hook.py#L35) |
| 12 | Backward | `loss.backward()`. On out-of-memory, the same batch is retried on a smaller placement. On v1.7 checkpointing is tightened first, in stages. | `_train_step_safe` in [training/trainstep.py](../crowdgpt/client/training/trainstep.py#L11), `DegradeLadder` in [training/degrade_ladder.py](../crowdgpt/client/training/degrade_ladder.py#L11) |
| 13 | Accumulation loop | Repeats 10 to 12 until the window is full, the pool's step count is reached or the round's deadline passes. | [training/rounds.py](../crowdgpt/client/training/rounds.py#L265) |
| 14 | Gradient hygiene | Rescales a window cut short; clips the dense gradients to norm 1.0. | `_rescale_partial_grads`, `_clip_base_grads` in [training/gradients.py](../crowdgpt/client/training/gradients.py#L7) |
| 15 | Guarded step | Skips the optimizer step when a gradient is NaN or Inf; abandons the task after three. | `_NonFiniteGuard` in [training/guard.py](../crowdgpt/client/training/guard.py#L13) |
| 16 | Warmup | Linear ramp of the learning rate over the first optimizer steps. | `_warmup_lr_scale` in [training/warmup.py](../crowdgpt/client/training/warmup.py#L4) |
| 17 | Dense optimizer | AdamW, betas 0.9 / 0.95, weight decay 0.01 except on norms and the embedding. Optionally 8-bit, or with its state in host RAM. | `_build_optimizers` in [training/adamw.py](../crowdgpt/client/training/adamw.py#L37), [training/offload_adamw.py](../crowdgpt/client/training/offload_adamw.py#L5) |
| 18 | Embedding projection | Keeps 10% of the part of each embedding step that is common to every vocabulary row. | `_wte_project_step` in [training/projection.py](../crowdgpt/client/training/projection.py#L57) |
| 19 | Engram optimizer | Sparse Adam with state only for the rows touched. | `_EngramAdam` in [training/engram_adam.py](../crowdgpt/client/training/engram_adam.py#L8) |
| 20 | Alternative paradigm | Optional, and v1.6 only. SOLO, ReLoRA, MOSAIC or DUST replace steps 10 to 12. | `_attach_paradigm` in [training/paradigm_hook.py](../crowdgpt/client/training/paradigm_hook.py#L7), [training/paradigms/registry.py](../crowdgpt/client/training/paradigms/registry.py#L30) |
| 21 | Final checks | The task is dropped if the weights contain NaN or Inf, or if a pool's step count was not reached. | `_weights_finite` in [training/guard.py](../crowdgpt/client/training/guard.py#L82), [training/rounds.py](../crowdgpt/client/training/rounds.py) |
| 22 | Reported loss | Mean and standard deviation of the finite step losses. On v1.7 these are the plain next-token cross-entropies, without the z-loss and MTP terms. | `loss_summary` in [training/loss_summary.py](../crowdgpt/client/training/loss_summary.py#L5) |
| 23 | Delta | Trained minus base weights, in the codec the round uses, plus the engram rows that moved. | `encode` in [transfer/delta_encode.py](../crowdgpt/client/transfer/delta_encode.py#L9), [dense_delta.py](../crowdgpt/client/transfer/dense_delta.py#L13), [sparse_delta.py](../crowdgpt/client/transfer/sparse_delta.py#L129), [engram_delta.py](../crowdgpt/client/transfer/engram_delta.py#L44) |
| 24 | Upload | Chunked, in the background, while the next task starts. | `_submit_delta_background` in [transfer/upload.py](../crowdgpt/client/transfer/upload.py#L47) |
| 25 | Merge | The coordinator cross-checks pool members against each other and merges the deltas. | Not in this repository. |

The sequencing of all of this is `run_single_round_wrapper` in
[training/rounds.py](../crowdgpt/client/training/rounds.py#L19).

## What can be tuned

**Set by the coordinator for a pool.** In a cross-checked pool, the seed, step count, batch size,
accumulation, precision, optimizer, learning rate and warmup come from the task, and the client
uses them even when a local setting says otherwise. Members of a pool must train identically, or
their deltas are flagged as outliers.

**Local settings.** They apply outside a pool, or where the pool leaves a choice:

| Setting | Default | Effect | Read in |
|---|---|---|---|
| `CROWDGPT_CLIENT_LR` | 1e-4 | Learning rate of the dense weights, when the task sets none. | [training/adamw.py](../crowdgpt/client/training/adamw.py#L37) |
| `CROWDGPT_CLIENT_ENGRAM_LR` | same as above | Learning rate of the engram table. | [training/adamw.py](../crowdgpt/client/training/adamw.py#L37) |
| `CROWDGPT_CLIENT_GRAD_CLIP` | 1.0 | Norm the dense gradients are clipped to. | [training/gradients.py](../crowdgpt/client/training/gradients.py#L7) |
| `CROWDGPT_EMB_SHARED` | 0.1 | Share of the common embedding shift that is kept; 1 disables the projection. | [training/projection.py](../crowdgpt/client/training/projection.py#L14) |
| `CROWDGPT_MTP_TOKENS`, `CROWDGPT_MTP_WEIGHT` | off, 0.2 | Multi-token prediction depths and weight, v1.6 only. | [training/mtp.py](../crowdgpt/client/training/mtp.py#L125) |
| `CROWDGPT_PARADIGM` and its options | backprop | Alternative training method, v1.6 only. | [training/paradigm_hook.py](../crowdgpt/client/training/paradigm_hook.py#L7) |
| `CROWDGPT_DELTA_CODEC`, `CROWDGPT_SPARSE_FRAC`, `CROWDGPT_SPARSE_CONTAINER` | server's choice | How the delta is encoded; this affects upload size, not training. | [transfer/delta_codec.py](../crowdgpt/client/transfer/delta_codec.py#L23), [transfer/sparse.py](../crowdgpt/client/transfer/sparse.py) |
| `CROWDGPT_UNIT_CHECKPOINT_EVERY` | off | Save a resumable checkpoint every N micro-steps of a task (checked at optimizer steps). | [training/unit_checkpoint.py](../crowdgpt/client/training/unit_checkpoint.py#L11) |
| `CROWDGPT_ROCM_LOSS_CHUNK`, `CROWDGPT_CPU_CAL_TOKENS` | | Memory and calibration details. | [device/placement.py](../crowdgpt/client/device/placement.py), [training/task_meta.py](../crowdgpt/client/training/task_meta.py) |

**Hard-coded.** AdamW's betas (0.9, 0.95) and weight decay (0.01), the 131,072-token accumulation
target, the three-strike limit of the guard and the v1.6 loss are constants in the files above.
The v1.7 loss weights (`zLossWeight` 1e-4, `mtpWeight` 0.2) come with the task's model config.

A change to any of these alters the delta a client sends. A client that trains differently from
its pool is treated as an outlier, so a change meant for everyone has to ship as a release and be
required by the coordinator, as the embedding projection was (it switches on at a server-side
timestamp so that a whole pool changes together).

## Checking a change

- `uv run pytest tests/test_client/training` covers the optimizers, the guard, warmup, the
  projection, checkpoints and the paradigms.
- `scripts/bench_throughput.py` measures tokens per second through the real training step.
- For a real end-to-end check, `uv run crowdgpt --headless --anon` trains one task against the
  coordinator; stop it before the upload if the code is not a released version.

### Profiling a round

`--profile-log PATH` (or `CROWDGPT_PROFILE_LOG=PATH`) profiles every round: the client appends JSON
lines to PATH and logs a `[PROFILE]` report when the round ends. It is off by default and costs
nothing then; when on, the device is made to finish its queue at both ends of each timed section,
which slows a round slightly.

```
uv run crowdgpt --headless --anon --profile-log profile.jsonl
uv run crowdgpt-offline-round --profile full -- --profile-log profile.jsonl     # no network
```

The report has three parts:

- **Time per section**, with calls, total, mean and longest: `data` (reading a batch), `step` and
  inside it `step.forward` and `step.backward`, `forward.embed`, `forward.block.device` and
  `forward.block.ram` (one call per block, on the device or streamed from system RAM),
  `forward.loss`, `optimizer`, `checkpoint`, and once per round `build` and `encode`. Sections are
  nested, so their shares overlap.
- **Memory peaks**, from a sample every second: allocated and reserved by the client on the
  device, the device's total use, the planned budget, what other programs hold, and the
  process's RAM. Every sample is a `mem` row in the file, with the section it was taken in.
- **Hotspots**: what the numbers say is slowing the round down. For example a task trained in
  fp32 on a device that can do bf16, blocks streamed from RAM because of a low memory limit, a
  full device, other programs holding memory, steps more than twice as long as the median, or
  an unusual share of time spent reading batches or in the optimizer.

Full description, with the file format and every rule: [PROFILING-MEMORY-USAGE.md](PROFILING-MEMORY-USAGE.md).

Code: sections and report in [core/profiler.py](../crowdgpt/client/core/profiler.py) (`diagnose`
holds the hotspot rules), device readings in
[device/memory_probe.py](../crowdgpt/client/device/memory_probe.py).

### A complete round, offline

`uv run crowdgpt-offline-round` (or `python scripts/offline_round.py`) runs the unmodified client
through one whole round without the network:

1. A copy of `client.py` and its package is made in a temporary folder, with its own
   `checkpoints/`.
2. Base weights and a token shard are prepared: a small seeded model and random tokens
   (`--profile tiny`, the default, a few seconds on the CPU), or the real weights from
   `checkpoints/hf_weights/blobs` (`--profile full`, about a minute on a GPU).
3. A fake coordinator starts on `127.0.0.1`
   ([tests/support/fake_coordinator.py](../tests/support/fake_coordinator.py)). It also serves the
   weights and the shard: the client is pointed at it through `CROWDGPT_MODELDATA_ENDPOINT`. The client is started
   with `127.0.0.1` and `localhost` added to `NO_PROXY`, so a proxy set in the environment is not used.
4. The client runs with `--headless --anon --rounds 1 --server http://127.0.0.1:PORT`: round
   status, task, weights, shard, training, delta encoding, upload.
5. The fake coordinator decodes the uploaded delta and compares it with the task: task id, seed,
   steps, batch size, accumulation, optimizer steps, codec, sizes, finite and non-zero values.
6. A summary is printed; the exit status is 0 only if every check passed.

`--scenario` makes the coordinator misbehave: `wait`, `submit-503`, `bad-chunk`, `sync-finalize`,
`refused`, `update-required`. `--upload chunked` and `--codec dense` choose the other upload and codec paths,
and anything after `--` goes to the client (`-- --gpu 1`). A chunked upload is finalized the way the client
asks (answer 202, then `GET /fl/submit/status` until the result); `sync-finalize` answers at once, as a
coordinator that ignores the request does. Stopping the launcher (Ctrl-C, SIGTERM) stops the client and
deletes the temporary folder. `tests/test_e2e/test_offline_round.py` runs four of these rounds with the small model.

What it does not show: the fake coordinator is written from what the client expects, so a passing
run means the client's whole path works, not that the real coordinator would accept the result.
The tokens are random, so the loss stays near its starting value; a falling loss is what the
recorded run below and a real task are for.

### The recorded run

`tests/test_client/training/test_recorded_run.py` replays one real task offline. The fixture in
`tests/fixtures/recorded_run/` was cut from a task the client trained against the coordinator: the
task as it was sent (`task.json`), the first batches of tokens and the window numbers they came
from (`batches.npz`), a summary of the real run (`recording.json`) and the numbers the replay must
give (`expected.json`). The test checks three things:

- the client reads from the task the seed, step count, batch size, accumulation, precision,
  optimizer, learning rate and warmup the run was recorded with;
- the seed alone gives back the order the windows were read in;
- the client's own training step, guard, warmup, optimizers and embedding projection, run on the
  recorded batches with the task's settings, give the recorded losses, parameter norms and update
  norms, and give exactly the same numbers twice.

The replay trains a small seeded model on the CPU (the v1.6 vocabulary, two narrow layers), not
the real one, which needs the 2 GB base weights. So the test fails when a change alters what a
step computes, and says nothing about the quality of the real model. The recorded task is a v1.6
task, with 2049-token windows from `Vxtzq/CrowdGPT`, so the replay does not cover the v1.7 model.
A change that is meant to alter the numbers needs a new `expected.json`, written with the CPU
build of torch the tests use:

```
python scripts/capture_training_run.py expected tests/fixtures/recorded_run
```

To record a new task (about 15 minutes on a GPU, nothing is uploaded) and rebuild the fixture:

```
python scripts/capture_training_run.py capture /tmp/recorded_run
python scripts/capture_training_run.py make-fixture /tmp/recorded_run tests/fixtures/recorded_run
```

The first command runs the real client anonymously for one task and stops where the upload would
start. The second keeps two optimizer steps of batches, each window cut to 128 tokens (`--steps`
and `--tokens` change that), and removes credential fields and URL query strings from the task.
