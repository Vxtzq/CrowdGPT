# Profiling memory use and training speed

The client can profile a round: how long each part of the training step takes, how much memory
it uses on the device and in RAM over time, and what the numbers say is slowing it down. It is
off by default and costs nothing then.

Paths are relative to the repository root. Line numbers are those of the commit that added this
file; the symbol name next to each link is what to search for if they have moved.

## Using it

```
uv run crowdgpt --headless --anon --profile-log profile.jsonl
python client.py --headless --profile-log profile.jsonl
CROWDGPT_PROFILE_LOG=profile.jsonl python client.py --headless
```

To profile without the network or an account, on the real model from the cached weights:

```
uv run crowdgpt-offline-round --profile full -- --profile-log profile.jsonl
uv run crowdgpt-offline-round --profile full --autocast fp32 -- --profile-log profile.jsonl --vram-gb 8
```

Every round appends to the file, and logs a `[PROFILE]` report when it ends if any section was timed
(a round with no task logs none; a model build that runs out of memory still gets one). The profiler never stops a round: a path
it cannot use turns it off for that round (`[PROFILE] off for this round: …`), a file it cannot write
is named in the report (`[PROFILE] could not write …`), and an error while reporting is logged and
ignored. A profiled round is
slightly slower than a normal one: to time a GPU, the client waits for the device to finish its
queue at both ends of every timed section.

## How it works

```mermaid
flowchart TD
    A["1. Switch on<br/>--profile-log PATH or CROWDGPT_PROFILE_LOG"] --> B["2. A round starts:<br/>profiler created, sampler thread started"]
    B --> C["3. Sampler, every second:<br/>read device and process memory,<br/>write a mem row, keep the peaks"]
    B --> D["4. Model is built:<br/>placement, precision and budget recorded"]
    D --> E["5. Training loop:<br/>each named section is timed"]
    E --> E1["data: read a batch"]
    E --> E2["step: forward and backward"]
    E --> E3["optimizer: guarded optimizer step"]
    E --> E4["checkpoint: resume checkpoint"]
    E2 --> F1["forward.embed"]
    E2 --> F2["forward.block.device<br/>forward.block.ram<br/>one call per block"]
    E2 --> F3["forward.loss"]
    E2 --> F4["step.backward"]
    E --> G["6. Delta is encoded: encode section"]
    C --> H["7. Round ends:<br/>stop the sampler, total the sections,<br/>find slow steps"]
    G --> H
    H --> I["8. Hotspot rules<br/>turn the numbers into sentences"]
    I --> J["9. Report:<br/>summary row in the file,<br/>[PROFILE] lines in the log"]
```

## Steps and where they are implemented

| # | Step | What happens | Code |
|---|---|---|---|
| 1 | Switch on | `--profile-log PATH` is copied into `CROWDGPT_PROFILE_LOG`, which is what the round reads. | `parse_args` in [app/arguments.py](../crowdgpt/client/app/arguments.py#L41), `main` in [app/cli.py](../crowdgpt/client/app/cli.py#L23), `ENV_VAR` in [core/profiler.py](../crowdgpt/client/core/profiler.py#L22) |
| 2 | Start | At the start of a round a `Profiler` is created with two functions for the device (read memory, wait for the queue), and becomes the active one. Without a path nothing is created. | `begin` in [core/profiler.py](../crowdgpt/client/core/profiler.py#L218), called from `run_single_round_wrapper` in [training/rounds.py](../crowdgpt/client/training/rounds.py#L21) |
| 3 | Memory samples | A background thread reads the memory every second, writes a `mem` row with the section it was taken in, and keeps the highest value of each reading. | `Profiler.start` and `Profiler.sample` in [core/profiler.py](../crowdgpt/client/core/profiler.py#L88); the readings in `snapshot` in [device/memory_probe.py](../crowdgpt/client/device/memory_probe.py#L14) |
| 4 | Facts of the round | Once the model is built: number of blocks, how many are on the device, where the output head is, precision used and required, whether bf16 is available, batch size, the memory budget and the automatic budget, whether blocks are compiled. | `note` in [core/profiler.py](../crowdgpt/client/core/profiler.py#L39), called in [training/rounds.py](../crowdgpt/client/training/rounds.py#L152) |
| 5 | Timed sections | `with profiler.section(name):` waits for the device, starts a timer, and on exit waits again and adds the time to that name (calls, total, longest). With no active profiler it returns a shared do-nothing object. | `section` and `_Section` in [core/profiler.py](../crowdgpt/client/core/profiler.py#L34); the wait in `sync` in [device/memory_probe.py](../crowdgpt/client/device/memory_probe.py#L39) |
| 5a | `data`, `step`, `optimizer`, `checkpoint` | The four parts of the accumulation loop. | [training/rounds.py](../crowdgpt/client/training/rounds.py#L304) |
| 5b | `step.forward`, `step.backward` | The two halves of a step. | `_train_step_safe` in [training/trainstep.py](../crowdgpt/client/training/trainstep.py#L14) |
| 5c | `forward.embed` | Token embedding plus the engram term. | `forward_features` in [model/transformer.py](../crowdgpt/client/model/transformer.py#L94) |
| 5d | `forward.block.device`, `forward.block.ram` | One call per transformer block, named by whether the block lives on the device or is streamed from system RAM. | `run_blocks` in [model/block_runner.py](../crowdgpt/client/model/block_runner.py#L17) |
| 5e | `forward.loss` | Projection onto the vocabulary and cross-entropy. | `_fwl` in [training/cross_entropy.py](../crowdgpt/client/training/cross_entropy.py#L123) |
| 6 | `build`, `encode` | Once per round: building and placing the model, and encoding the delta. | [training/rounds.py](../crowdgpt/client/training/rounds.py#L127) |
| 7 | End of round | The sampler is stopped, the sections are totalled, and the durations of the `step` section give the median step and the steps that took more than twice as long (the first two steps, which include compilation, are left out). | `Profiler.finish` and `_step_stats` in [core/profiler.py](../crowdgpt/client/core/profiler.py#L117); called through `end` from the round's `finally` in [training/rounds.py](../crowdgpt/client/training/rounds.py#L399) |
| 8 | Hotspots | A list of rules reads the report and writes one sentence per problem found. | `diagnose` in [core/profiler.py](../crowdgpt/client/core/profiler.py#L149) |
| 9 | Report | The report is written as the `summary` row and logged line by line. | `format_report` and `end` in [core/profiler.py](../crowdgpt/client/core/profiler.py#L195) |

Sections 5c, 5d and 5e are only recorded on the v1.6 model (`SotaGPT`). Crowd-v1.7
(`CrowdV17` in [model/crowd_v17.py](../crowdgpt/client/model/crowd_v17.py)) has no sections of
its own, so a v1.7 report stops at `step.forward` and `step.backward`. The hotspot about blocks
in system RAM still comes from the placement facts of step 4, but without the per-block times.

## The file

One JSON object per line.

| `kind` | When | Fields |
|---|---|---|
| `start` | A round starts | `at` |
| `mem` | Every second, and once at the end | `t` (seconds since the start), `in` (section being timed, or null), and in bytes: `allocated`, `reserved`, `device_used`, `device_total`, `other`, `rss` |
| `summary` | A round ends | `wall_seconds`, `sections` (per name: `calls`, `seconds`, `mean_ms`, `max_ms`), `peaks`, `facts`, `steps`, `hotspots` |

The memory readings:

| Reading | Meaning |
|---|---|
| `allocated` | Memory the client's tensors occupy on the device. |
| `reserved` | Memory the client holds on the device, including what its allocator keeps for reuse. This is what the budget is compared with. |
| `device_used`, `device_total` | The whole device, all programs included. |
| `other` | `device_used` minus `reserved`: the desktop and other programs. |
| `rss` | RAM held by the client process. |

A backend that cannot give a reading leaves it out (the CPU gives only `rss`).

Memory the client has released can stay counted as in use by the device for a while, which
would look like another program's. The peak of `other` is therefore only taken from samples
where the client is at its own highest reservation
([core/profiler.py](../crowdgpt/client/core/profiler.py#L100)).

## Reading the report

This example is from a v1.6 round (24 blocks). A v1.7 round has 20 blocks and no `forward.*`
lines.

```
[PROFILE] 124.5 s profiled, 8 steps, median step 10186 ms
[PROFILE] memory peaks: allocated 4.17 GB, reserved 4.36 GB, budget 3.00 GB, device 5.38 of 15.9 GB in use, other programs 1.01 GB, RAM 16.10 GB
[PROFILE]   step                         82.25 s   66.0%        8 calls  mean  10280.71 ms  max  10683.30 ms
[PROFILE]   step.backward                60.49 s   48.6%        8 calls  mean   7561.86 ms  max   8011.49 ms
[PROFILE]   forward.block.ram            17.33 s   13.9%      192 calls  mean     90.23 ms  max    315.81 ms
[PROFILE] hotspot: The task was trained in fp32 because the pool required it; this device can do bf16, ...
[PROFILE] hotspot: 24 of 24 blocks run from system RAM instead of the device; they take 80% of the forward pass; none is compiled.
[PROFILE] hotspot: The memory budget is 3.00 GB, a limit set by hand (--vram-gb or the VRAM setting); the automatic budget would be 13.79 GB; the device has 15.9 GB.
```

- Sections are nested (`step` contains `step.forward`, which contains the `forward.*` ones), so
  the percentages are shares of the profiled time and add up to more than 100.
- `step.backward` includes running every block a second time when activation checkpointing is
  on; that recomputation is not split per block.
- Compare the mean of `forward.block.ram` with `forward.block.device` to see what streaming a
  block from RAM costs on your machine.

## The hotspot rules

Each rule is a few lines in `diagnose`
([core/profiler.py](../crowdgpt/client/core/profiler.py#L149)); add one there.

| Reported when | What to do about it |
|---|---|
| The task ran in fp32 on a device that can do bf16 | Nothing on a pool task: the pool sets the precision, usually because a member cannot do bf16. |
| Some blocks run from system RAM | Raise the memory limit if it was set by hand (the next line of the report says so), or free memory on the device. |
| The output head is kept in RAM | Same cause as above: the budget is too small for the head. |
| The device's memory was full (95% or more) | Lower the limit with `--vram-gb`: a full device slows every step, and some drivers then move memory to system RAM. |
| Other programs held more than 2 GB of the device | Close them, or accept the smaller budget. |
| The client reserved 95% or more of its budget | One more allocation can run out of memory; the planner's estimate was too low for this task. |
| Some steps took more than twice the median | Look at the `mem` rows around them: another program, a swap, or an out-of-memory retry. |
| Reading batches is over 10% of the loop, the optimizer over 25%, or the checkpoint over 5% | Disk or network for batches; the optimizer state kept in host RAM for the optimizer. |
| Backward is over 80% of a step | Activation checkpointing recomputes every block; it is on because memory is tight. |

## Checking a change to the profiler

- `uv run pytest tests/test_client/core/test_profiler.py` covers the sections, the samples, the
  report and every rule, with the device readings replaced by plain functions.
- `tests/test_e2e/test_offline_round.py` profiles one complete offline round and checks the
  sections it records.
