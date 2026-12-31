# Project architecture

The whole project end to end: who the parts are, what flows between them, and where each step
lives in this repository. For narrower views:

- [repo-architecture.md](repo-architecture.md): where the code, tests and scripts are, module by
  module.
- [TUNING-MODEL-ARCHITECTURE.md](TUNING-MODEL-ARCHITECTURE.md),
  [TUNING-MODEL-TRAINING.md](TUNING-MODEL-TRAINING.md),
  [TUNING-MODEL-JUDGING.md](TUNING-MODEL-JUDGING.md): the model, its training and its scoring, step
  by step.
- [guides/release-signing.md](guides/release-signing.md), [guides/autoupdate.md](guides/autoupdate.md),
  [guides/dev-mode.md](guides/dev-mode.md), [guides/repair-mode.md](guides/repair-mode.md): how a
  release is signed and checked, how the client updates itself, what happens when its files differ
  from the release, and how to put them back, step by step.
- [ARCHITECTURE.md](ARCHITECTURE.md): the short introduction.

Paths are relative to the repository root. Line numbers are those of the commit that added this
file; the symbol name next to each link is what to search for if they have moved.

## The parts

| Part | What it does | Where |
|---|---|---|
| Volunteer client | Runs on a volunteer's machine: trains the shared model on a slice of data for a round and sends back a weight delta. | `client.py`, `crowdgpt/client/` |
| Coordinator | Hands out tasks, cross-checks and merges the deltas, publishes the new weights. | `server.crowdgpt.net`. Its code is not in this repository. |
| Hugging Face | Stores the base weights and the pre-tokenised training shards. Each task names both repositories. Today they are `CrowdGPT/Crowd-v1.7` and `CrowdGPT/CrowdGPT-v2-600B`. | External. The task's `weights.repo` and `datasetConfig.repoId`. The names in [crowdgpt/client/core/config.py](../crowdgpt/client/core/config.py) are only fallbacks and still name the v1.6 repositories. |
| Release channel | The signed manifest and the client files that installed clients update from. | `docs/version.txt`, `docs/version.txt.sig`, this repository's `release` branch, which holds signed releases only (work happens on `main`, the development branch) |
| Evaluator | Measures a model's loss on held-out text, for publishing and for the coordinator's accept-or-roll-back gate. The gate is off unless the coordinator sets `CROWDGPT_LOSS_CHECK_MODE`. The evaluator and its set `eval/ng-eval-v1` only work with the v1.6 model (Qwen3 tokens, 2048 per window), so they cannot score Crowd-v1.7 yet. | `crowdgpt/ng/`, `crowdgpt/hivemind/`, `scripts/hivemind_eval_service.py` |
| Installer and containers | Put a working client on a machine. | `installer.py`, `install.sh`, `install.bat`, `docker/` |
| Public site | Landing page and network status. | `docs/` (GitHub Pages), `data/` |

## End to end

```mermaid
flowchart TD
    subgraph REL["Release (maintainer)"]
        R1["Sign client.py, client.html<br/>and every package file<br/>scripts/sign_release.py"] --> R2["docs/version.txt + .sig<br/>on the release branch"]
    end

    subgraph SETUP["On a volunteer's machine: start"]
        I1["Install<br/>installer.py or docker/"] --> C1["client.py starts"]
        C1 --> C2["Verify the signed manifest,<br/>update client.py if newer"]
        C2 --> C3["Check the crowdgpt/client package,<br/>fetch the listed files to finish an update"]
        C3 --> C4["Pick a front end:<br/>terminal, web UI or desktop window"]
        C4 --> C5["Probe hardware, choose backend and GPU,<br/>set the memory budget"]
        C5 --> C6["Sign in, or continue anonymously"]
    end

    subgraph ROUND["One round, repeated"]
        T1["Wait for a round,<br/>start the heartbeat"] --> T2["Get a task:<br/>shard, seed, steps, batch size,<br/>learning rate, codec"]
        T2 --> T3["Base weights<br/>from Hugging Face or the coordinator"]
        T2 --> T4["Token shard<br/>from Hugging Face"]
        T3 --> T5["Build the model,<br/>place it on GPU and RAM"]
        T4 --> T6["Train:<br/>loss, backward, guarded optimizer step"]
        T5 --> T6
        T6 --> T7["Encode the delta<br/>trained minus base"]
        T7 --> T8["Upload in the background"]
    end

    subgraph COORD["Coordinator (not in this repository)"]
        S1["Receive deltas"] --> S2["Cross-check pool members<br/>against each other"]
        S2 --> S3["Merge into a candidate model"]
        S3 --> S4{"Held-out loss gate<br/>(optional, off by default)"}
        S4 -- accepted --> S5["Publish new base weights<br/>and the round's records"]
        S4 -- rejected --> S6["Roll the round back"]
    end

    subgraph EVAL["Evaluator"]
        E1["Evaluation set pinned by hash<br/>eval/ng-eval-v1 (v1.6 only)"] --> E2["Held-out loss with interval<br/>crowdgpt/ng/eval.py"]
    end

    subgraph PUB["Public"]
        P1["Status site<br/>docs/, data/"]
    end

    R2 --> C2
    R2 --> C3
    C6 --> T1
    T8 --> S1
    S3 --> E2
    E2 --> S4
    S5 --> T3
    S5 --> P1
    T8 -. "next round, and an update check" .-> T1
```

## Steps and where they are implemented

### Release

| Step | Code |
|---|---|
| Hash `client.py`, `client.html` and every file under `ROOTS`, write and sign the manifest | `cmd_release` in [scripts/sign_release.py](../scripts/sign_release.py#L156); procedure in [SECURITY.md](../SECURITY.md) |
| The list of files a release is made of | the `file` lines of `docs/version.txt`, and the folders it owns whole, its `root:` lines, both written by `_release_files` from `ROOTS` and `FILES` in [scripts/sign_release.py](../scripts/sign_release.py); `client.py` names no path of the release |

### Start-up

| Step | Code |
|---|---|
| Install: detect the GPU, pick the PyTorch build, create the environment and launchers | `InstallerAPI` in [installer.py](../installer.py#L582); containers in [docker/](../docker), `prepare_client_dir` in [docker/docker-entrypoint.sh](../docker/docker-entrypoint.sh#L87) |
| Verify the manifest's signature | `_fetch_remote_version`, `ed25519_verify` in [client.py](../client.py#L195) |
| Update `client.py` and `client.html` when a newer release exists | `check_for_update` in [client.py](../client.py#L414) |
| Bring the package to the client's version | `_ensure_package` in [client.py](../client.py#L814) |
| Arguments and choice of runner | `parse_args` in [crowdgpt/client/app/arguments.py](../crowdgpt/client/app/arguments.py#L9), `main` in [app/cli.py](../crowdgpt/client/app/cli.py#L20) |
| Front ends | terminal: `run_headless` in [app/headless.py](../crowdgpt/client/app/headless.py#L62) and [app/tui.py](../crowdgpt/client/app/tui.py); web: `run_web` in [app/web_runner.py](../crowdgpt/client/app/web_runner.py#L38) and `app/web*.py`; desktop: `run_gui` in [app/gui.py](../crowdgpt/client/app/gui.py#L95) |
| The API the dashboard page calls | `Api` in [app/jsapi.py](../crowdgpt/client/app/jsapi.py#L10) and `app/api_*.py` |
| Hardware probe, backend and device choice | `hw_probe` in [device/hwprobe.py](../crowdgpt/client/device/hwprobe.py#L258), `detect_training_backend` in [device/hardware.py](../crowdgpt/client/device/hardware.py#L86), `_do_backend_setup` in [device/backend_setup.py](../crowdgpt/client/device/backend_setup.py#L60) |
| Sign in | `do_login` in [transfer/accounts.py](../crowdgpt/client/transfer/accounts.py#L30) |
| Diagnostics (`--doctor`) | `run_doctor` in [app/doctor.py](../crowdgpt/client/app/doctor.py#L24) |

### One round

| Step | Code |
|---|---|
| The loop that runs rounds, with the update check between them | `_rs` in [app/api_training.py](../crowdgpt/client/app/api_training.py#L74), `_run_headless` in [app/headless.py](../crowdgpt/client/app/headless.py), `_check_updates_between_rounds` in [app/update_policy.py](../crowdgpt/client/app/update_policy.py#L89) |
| Wait for a round | `wait_for_round` in [transfer/round_wait.py](../crowdgpt/client/transfer/round_wait.py#L8) |
| Heartbeat, and stopping when the coordinator says so | `HeartbeatManager` in [transfer/heartbeat.py](../crowdgpt/client/transfer/heartbeat.py#L20) |
| Describe this machine to the coordinator | `_hardware_headers` in [transfer/client_headers.py](../crowdgpt/client/transfer/client_headers.py#L12) |
| Get the task | `fetch_task_metadata` in [transfer/task_fetch.py](../crowdgpt/client/transfer/task_fetch.py#L8) |
| Base weights | `fetch_weights_from_hf` in [transfer/weights.py](../crowdgpt/client/transfer/weights.py#L65) |
| Token shard | `StreamingShardDataset` in [transfer/dataset.py](../crowdgpt/client/transfer/dataset.py#L13) |
| Requests with retry and failover between coordinator addresses | `_get_with_failover` in [transfer/transport.py](../crowdgpt/client/transfer/transport.py#L122) |
| Sequence the round | `run_single_round_wrapper` in [training/rounds.py](../crowdgpt/client/training/rounds.py#L19) |
| Build the model | `build_with_oom_retry` in [training/model_build.py](../crowdgpt/client/training/model_build.py#L29); see [TUNING-MODEL-ARCHITECTURE.md](TUNING-MODEL-ARCHITECTURE.md) |
| Train | `_train_step_safe` in [training/trainstep.py](../crowdgpt/client/training/trainstep.py#L11), `_NonFiniteGuard` in [training/guard.py](../crowdgpt/client/training/guard.py#L13); see [TUNING-MODEL-TRAINING.md](TUNING-MODEL-TRAINING.md) |
| Pause while the machine is in use | `UserActivityMonitor` in [device/autopause.py](../crowdgpt/client/device/autopause.py#L32) |
| Encode the delta | `encode` in [transfer/delta_encode.py](../crowdgpt/client/transfer/delta_encode.py#L9) |
| Upload | `_submit_delta_background` in [transfer/upload.py](../crowdgpt/client/transfer/upload.py#L47), `chunked_submit_delta` in [transfer/chunked_upload.py](../crowdgpt/client/transfer/chunked_upload.py#L112) |

### Coordinator side and evaluation

| Step | Code |
|---|---|
| Cross-check, merge, publish | The coordinator; not in this repository. |
| Held-out loss of a model | `evaluate` in [crowdgpt/ng/eval.py](../crowdgpt/ng/eval.py#L380); see [TUNING-MODEL-JUDGING.md](TUNING-MODEL-JUDGING.md) |
| Gate request from the coordinator | `evaluate_gate` in [crowdgpt/ng/loss_gate.py](../crowdgpt/ng/loss_gate.py#L124), service in [scripts/hivemind_eval_service.py](../scripts/hivemind_eval_service.py) |
| Loss computed on a community GPU and verified on CPU | [crowdgpt/hivemind/loss_check.py](../crowdgpt/hivemind/loss_check.py), [loss_check_service.py](../crowdgpt/hivemind/loss_check_service.py) |
| Round records and certificates of the next-generation protocol | [crowdgpt/ng/records.py](../crowdgpt/ng/records.py), `verify_round_certificate` in [crowdgpt/ng/protocol.py](../crowdgpt/ng/protocol.py#L925) |
| Public status data and site | `data/`, [docs/index.html](index.html) |

## What crosses the network

| From the client's point of view | To or from | Content |
|---|---|---|
| Manifest and client files | GitHub (this repository's `release`) | Signed manifest; `client.py`, `client.html` and the package files, each checked against its hash |
| Login, round status, heartbeat, task | Coordinator | Small JSON requests, with headers describing the machine |
| Base weights | Hugging Face, or the coordinator as a fallback | About 2 GB in bf16, cached by content hash |
| Training data | Hugging Face | A slice of one token shard per task |
| Delta | Coordinator | The weight change, dense or sparse, with a JSON header (loss, steps, settings used) |

The client never executes code received from the coordinator: tasks are data, and code only
arrives through the signed release channel.

## Trust boundaries

- **Client code** is trusted through the release signature: the public keys are in `client.py`,
  and every other file is pinned by hash in the signed manifest.
- **A volunteer's delta** is not trusted by the coordinator on its own: members of a pool train
  the same task with the same seed and are compared with each other, and a round can be measured
  on held-out data before it is accepted when the coordinator turns that gate on.
- **A published loss** is reproducible by anyone: the evaluation set is pinned by hash and
  `scripts/reproduce_eval.py` recomputes the number from a fresh clone. This holds for the v1.6
  model only. This repository has no pinned set for Crowd-v1.7 yet.
