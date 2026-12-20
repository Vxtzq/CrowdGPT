# CD-007: shared foundations are small modules in `core/`, and a name from another module is written `module.name`

- **Status:** proposed
- **Grounding:** stated (commit messages `0819910` and `085fcb0`; `docs/repo-architecture.md`)
- **Open question:** Q008

## Decision

Settings, file locations, errors, logging, timing and the throughput estimate are one module each in
`crowdgpt/client/core/`, and the first line of each module states its one job. Code that needs a
name from another module writes `module.name` (for example `config.DEFAULT_SERVER`). At the top of a
module it never imports the name directly; the few imports inside functions (the paradigm registry,
`param_layout`) are deliberate back-references.

## Context

Before, these were globals spread through one 9,700-line `client.py`, between imports and embedded
data. The first split gave a few larger modules (`config`, `storage`, `telemetry`); commit `085fcb0`
cut those again (`storage` into `storage`, `ui_prefs`, `migration`, `device_id`; `telemetry` into
`phase_timing` and `throughput`).

## Why

- A reader can find a setting or a file location by the module name, and the one-line responsibility in
  [docs/repo-architecture.md](../../repo-architecture.md) says what a module is for.
- A name written `module.name` is looked up in the module at call time, so patching `module.name`
  reaches every caller (the rule is stated in the architecture guide).

## Alternatives considered

- **A few larger modules (`config`, `storage`, `telemetry`):** the first split (`0819910`);
  `085fcb0` split them again because they still mixed concerns.
- **`from module import name`:** rejected by the guide, for the patching reason above.

## Consequences

- Every use of a moved name changed spelling, which is why the diff touches every module.
- Context, from the comments of the throughput code
  ([core/throughput.py:11-17](../../../crowdgpt/client/core/throughput.py#L11-L17)): without the
  measured speed the coordinator sized a pool's steps from the memory budget alone, so an iGPU, a
  Mac or a CPU got hours of work against a 75-minute deadline. A run shorter than 120 s is mostly
  warm-up and is not counted. The newest task weighs 0.5 in the running estimate. The estimate
  reported is the slower of the bf16 and fp32 rates, because the coordinator only uses it to lower a
  step count ([core/throughput.py:59-69](../../../crowdgpt/client/core/throughput.py#L59-L69),
  `_reported_tokens_per_sec`).
- Not written anywhere: why the minimum is 120 s and the weight 0.5 (the comments say what each
  does, not why that value), and what `CROWDGPT_TIMING_LOG` (`core/phase_timing.py`, one row per
  round phase) is for next to `--profile-log` (see [CD-031](CD-031-profiler-profile-log.md)). Those values came from
  `main` unchanged.

## Code

- [core/throughput.py:15-17](../../../crowdgpt/client/core/throughput.py#L15-L17) (`THROUGHPUT_FILE`, `THROUGHPUT_MIN_TRAIN_S`, `THROUGHPUT_EMA`).
- [core/storage.py:14](../../../crowdgpt/client/core/storage.py#L14) (`CHECKPOINT_DIR`).
- [core/config.py:5](../../../crowdgpt/client/core/config.py#L5) (`DEFAULT_SERVER`).
- [core/phase_timing.py:9](../../../crowdgpt/client/core/phase_timing.py#L9) (`TimingRecorder`).
- Guide: [docs/repo-architecture.md](../../repo-architecture.md), "Each module has one responsibility".
