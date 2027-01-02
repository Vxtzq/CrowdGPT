# Changelog

Every version of the CrowdGPT server, newest first. After a merge the notes in `changes/next/` become
the next version here and in `SERVER_VERSION` in server.py, and the running server shows its version
in `/health` and in `/api/stats` (`serverVersion`). The format follows Keep a Changelog 1.1.0, with
New in place of Added.

## 3.65 - 2027-01-02

### Fixed
- Raising the desktop minimum client version, with force_update or periodic HF patches, no longer locks every browser tab out with "Update required". The browser trainer has its own floor in `CROWDGPT_MIN_WEB_CLIENT_VERSION`, off by default (#223).

## 3.64 - 2027-01-02

### Fixed
- User, client key and subnet bans are now saved to bans.json and come back after a restart. Bans that ran out while the server was down are dropped (#222).

## 3.63 - 2027-01-02

### Fixed
- Round record roots and /api/audit proofs now use the same Merkle tree as the client's ng protocol, so they can be checked with crowdgpt.ng.protocol. Each published round says which tree its roots use in a new merkle field, and rounds published before this keep version 1 and can still be checked with the server module (#221).

## 3.62 - 2027-01-02

### Fixed
- With a target batch size of 0 (per-client batch sizes), a cross-check submission now matches its ticket whatever batch size the client used, so those clients are no longer held to the minimum training time and submit interval (#224).

## 3.61 - 2027-01-02

### Fixed
- After a hard kill the server now goes back to the step of the weights it saved, instead of counting updates those weights do not hold, and drops the outer momentum of the lost updates. A pool whose deltas were being checked when the server restarted is now completed again after the restart, instead of losing its work. A restart in the middle of a round keeps the tokens and weight that round already applied, so the round no longer ends as if no pool had completed (#216).

## 3.60 - 2027-01-02

### Fixed
- A finalize that is still waiting for a busy upload slot now tells the client how long to wait before it tries again. In periodic checkpoint-diff mode a current client is no longer told to update when it cannot get Hugging Face weights. The coordinator asks it to wait and try again instead (#219).

## 3.59 - 2027-01-02

### Fixed
- A weight snapshot for downloads is no longer built while an aggregation is changing the weights, so clients can't get a model that is half one step and half the next. When a failed norm check restores the weights from a bf16 snapshot, the log now says the restore is rounded to bf16 instead of calling it exact (#217).
- The refusal counts in /fl/round_status and the public log now show the reason, and /fl/round_status no longer fails now and then while peers join or leave. A full run reset through the admin API now continues after the last published round, so the signed records of the new run are kept. Replay evaluators that return one loss now get their bf16 band, and the cleanup drops submission counters of old rounds (#218).
- Docker Compose now passes every setting in `.env` to the server, so `CROWDGPT_HF_REPO_ID`, `CROWDGPT_DATASET_REPO_ID` and the other tuning variables are no longer ignored in silence (#220).

### Security
- Bans, per-network submission limits and the one-seat-per-actor pool rule now treat an IPv6 /64 as one network, the way an IPv4 /24 already was (#218).

## 3.58 - 2027-01-01

### Fixed
- The public loss log drops the single implausible 0.102 point from round 84 while keeping every other solo pool in the history.

## 3.57 - 2027-01-01

### New
- Public loss history ignores submissions below the plausible-loss floor, including admin-authorized low-loss rounds.

## 3.56 - 2027-01-01

### New
- Admin-authorized training submissions can report a loss below the public floor without being refused as implausible.

## 3.55 - 2027-01-01

### New
- Super power users always train solo and skip cohort cross-checks, with an admin-only POST /api/admin/super_power_user endpoint to grant or revoke the flag.

## 3.54 - 2027-01-01

### Changed
- Pull requests get area labels and a label when they conflict with main, and Dependabot keeps the pinned GitHub Actions current. Nothing changes in the running server (#205).

## 3.53 - 2026-12-31

### Security
- Solo tasks are only handed out and accepted when the server can check them properly.

## 3.52 - 2026-12-31

### Changed
- The README, the deployment guide and the notes on sparse deltas, the orchestrator modules, pool overflow and the v1.7 WSD schedule now describe the v1.7 server, and the pull request template asks for the version bump and changelog entry (#202).

## 3.51 - 2026-12-31

### Fixed
- The admin custom dataset route no longer holds the users lock on the event loop, so it can't stall other requests, and the task contract tests know about the new custom dataset helper (#203).

## 3.50 - 2026-12-31

### New
- Added the admin-only `POST /api/admin/custom_dataset` route to authorize one account to train solo on an arbitrary Hugging Face dataset spec, with `GET /api/admin/custom_datasets` to inspect assignments and `{"clear": true}` to remove one. A matched account is forced into a power-solo pool and its task `datasetConfig.custom` carries the dataset repo, config, split, format and options, while normal pools and the primary dataset pointers are untouched.

## 3.49 - 2026-12-30

### Fixed
- On/off settings such as `CROWDGPT_POOL_RESCUE`, `CROWDGPT_CROSS_CHECK_ENABLED` and `CROWDGPT_POWER_SOLO_ENABLED` now all accept 1/true/yes/on and 0/false/no/off, and anything else keeps the default and logs a warning. Before, `CROWDGPT_POOL_RESCUE=false` left rescue on and `CROWDGPT_CROSS_CHECK_ENABLED=true` turned cross-checking off (#201).
- The `crossCheck` block of `/api/stats` and the other public payloads now shows the pool size and overflow seats matchmaking really uses (2 and 0 by default) instead of 3 and 1, and `maxCohortSize` in `/fl/round_status` includes the overflow seats. `CROWDGPT_POOL_OVERFLOW_MAX` also accepts values like `1.0` now (#201).
- `/fl/round_status` now pulls `max_round_hours` in when an admin forces the round to end early, so clients stop training before the forced close (#201).
- Corrected comments that gave the wrong outer momentum default (0.5, not 0.7) and the wrong power solo defaults and merge behaviour (#201).

## 3.48 - 2026-12-30

### Fixed
- The step checkpoint files are now built by one helper that keeps them inside the checkpoint folder, so the path-injection alerts on handle_checkpoints stop coming back. Nothing changes for a running server (#200).

## 3.47 - 2026-12-30

### Fixed
- Power-solo MathMix forcing (`CROWDGPT_POWER_SOLO_MATHMIX=1`) now stops based on actual verified applied tokens trained on the auxiliary dataset (`CROWDGPT_POWER_SOLO_MATHMIX_MAX_TOKENS`, default `10,000,000,000` = 10B tokens; `0` = unlimited) instead of stopping after a single 50-chunk pointer wrap (when `epochsCompleted` reached 1, which only trained ~410M tokens because each solo task samples one ~8.2M-token sub-chunk from a 200M-token chunk). Verified auxiliary tokens are persisted in `auxDatasetStats.totalTokensTrained` across restarts, and `auxDataset` telemetry now exposes `totalTokensTrained`, `powerSoloMaxTokens`, and `powerSoloProgressPct`.

## 3.46 - 2026-12-30

### Changed
- Power-solo MathMix forcing now ends after one full auxiliary epoch (the 50 chunks / 10B tokens of `CrowdGPT/CrowdGPT-v2-MathMix-10B`): the power user returns to normal matchmaking and the primary 600B dataset instead of repeating MathMix in later epochs. `auxDataset` telemetry exposes `powerSoloActive`, `powerSoloExhausted` and `powerSoloMaxEpochs`.

## 3.45 - 2026-12-30

### New
- Added optional auxiliary binary dataset pool mixing through `CROWDGPT_AUX_DATASET_REPO_ID` and `CROWDGPT_AUX_POOL_PROB` (disabled when unset or `0.0`), with an independent auxiliary chunk discovery/permutation/pointer, persisted per-pool dataset metadata, identical `datasetConfig` for every cohort member and graceful fallback to the primary dataset. Rebased from draft PR #194 by drluc1.
- Added `CROWDGPT_POWER_SOLO_MATHMIX=1` so a power user's solo pool always trains on the auxiliary dataset (defaulting to `CrowdGPT/CrowdGPT-v2-MathMix-10B` when `CROWDGPT_AUX_DATASET_REPO_ID` is unset) without joining public pools or moving the primary network dataset. `auxDataset.powerSolo` is exposed in the dataset telemetry.

## 3.44 - 2026-12-30

### Fixed
- Added sanitized Hugging Face checkpoint upload diagnostics (`hfUpload` with `consecutiveFailures`, `lastError`, `lastErrorAt`, `lastOkAt`, `backoffSeconds`, and `nextAttemptInSeconds`) to `/fl/round_status`, `/api/stats`, `/api/admin/disk`, and `/api/admin/push_hf`, plus a sanitized `hf_upload_failed` public log event so upload failures (including missing commit SHAs, failed HF file verification, or memory-guard skips) can be diagnosed without shell access while scrubbing tokens, secrets, IPs, and UUIDs.
- Extended `/api/admin/disk` with per-mount free/total GiB (`checkpoints`, `tmp`, `hf_system_cache`, `root`) and `hfSystemCacheGB` so separate-mount rootfs or `hf_xet` cache exhaustion is visible remotely.
- Added exponential retry backoff (`CROWDGPT_HF_RETRY_BASE_SECONDS` = 300 s up to `CROWDGPT_HF_RETRY_MAX_SECONDS` = 1800 s, measured from attempt completion) to periodic HF uploads and stopped failed periodic syncs from pushing redundant extra `chore: update stats` commits to Hugging Face (#191).

## 3.43 - 2026-12-29

### Fixed
- A very slow pool keeps its longer deadline when the server restarts. Before, the pool went back to the normal 75 minutes and could be dropped while its members were still training.

## 3.42 - 2026-12-28

### Fixed
- Fixed a matchmaking deadlock near round end under `UNIFIED_POOL` (and slow-peer fallback) where a starved slow pool (e.g., `CPU-fp32`) that can no longer fit the minimum 2 optimizer steps in the remaining round time held top priority (`s_tier = 0`), causing every faster GPU to repeatedly join, fail `_activate_pool()`, roll back, and loop on `Matching pool (0/2)`. `_matchmake` now skips forming pools whose slowest member cannot fit the 2-optimizer-step floor in the remaining round time, iterates through sorted candidates when `_activate_pool()` declines activation instead of bailing out with `0/2`, and `_starved_peer_waiting()` ignores un-activatable peers so fast pools are not held open for overflow seats that cannot activate.

## 3.41 - 2026-12-28

### Changed
- Switched disk-backed weight averaging (`model_ema_bf16.safetensors` / `engram_ema_bf16.safetensors`) from legacy fixed decay (`0.95` per effective outer step, ~3.4B-token mean lag at current online step fractions) to continuous-time EDM2 PowerEMA (`CROWDGPT_WEIGHT_EMA_MODE=power`, `CROWDGPT_WEIGHT_EMA_POWER_GAMMA=64.0`, `sigma_rel ~= 1.5%`). Keyed on cumulative applied WSD tokens when active (invariant to online batch coalescing and round vs. online mode, falling back to `global_step` when WSD is absent), its retention factor `(t_prev / t_now) ** (gamma + 1)` telescopes across `min_dt` right-endpoint disk batching with zero added RAM or SSD wear, keeping mean lag around ~500M tokens (~68 steps) at 33B tokens and scaling smoothly as training matures. Upgrading from a legacy fixed-decay EMA file clears stale disk EMA state at boot and re-seeds cleanly from live weights; set `CROWDGPT_WEIGHT_EMA_MODE=fixed` to restore the previous schedule or `CROWDGPT_WEIGHT_EMA_MODE=off` / `CROWDGPT_WEIGHT_EMA_DECAY=0` / `CROWDGPT_WEIGHT_EMA_POWER_GAMMA=0` to disable.
- Round-end Hugging Face uploads (`intermediate=False`) now flush any pending EMA step under `_apply_lock` and always publish synchronized `model_ema_bf16.safetensors` / `engram_ema_bf16.safetensors` alongside `model_bf16.safetensors` while preserving `CROWDGPT_WEIGHT_EMA_UPLOAD_HOURS` (`6.0`h) and mid-round XOR diff patches. Recorded `weightEmaUploaded`, `weightEmaStep`, `weightEmaUpdates`, and `weightEmaMode` in `training_state.json` (reflecting the actual HF-published EMA state) and added `mode`, `diskMode`, `clockUnit`, and `powerGamma` to `/fl/round_status`.

## 3.40 - 2026-12-28

### Changed
- Crowd-v1.7 now uses a single unified cross-check pool across desktop PyTorch backends (`CUDA`, `ROCM`, `MPS`, `XPU`, `DIRECTML`, `CPU`) and explicitly allowlisted external engines (`CROWDGPT_UNIFIED_ENGINES`, defaulting to `crowdgpt-v2` on `v1.7` across `CUDA`, `ROCM`, `VULKAN`, `METAL`, `CPU`; building on #178), resolving each member's task payload to its own native precision, optimizer, and DeltaNet kernel without forcing BF16-to-FP32, FLA-to-Torch, or 8-bit-to-FP32 downgrades. Extreme throughput mismatches (`CROWDGPT_SPEED_MATCH_MAX_RATIO`, default `4.0`) and GPU/CPU pairs wait up to `CROWDGPT_MATCH_FALLBACK_S` for a closer-speed peer before pairing anyway so slow nodes never starve. Same-actor, Engram, `BURN-*`, unlisted engines (`crowdgpt-rs`), and WebGPU boundaries and targets are unchanged. Set `CROWDGPT_UNIFIED_POOL=0` to restore legacy silos, or `CROWDGPT_UNIFIED_ENGINES=none` to restrict unified pooling to PyTorch clients.
- Per-member throughput pacing (`_measured_tok_s`), adaptive-solo `no_downgrade` rescue checks (allowing unified `"any"`/`"auto"` rescue seats that preserve native precision and kernel), and `/api/stats` hardware breakdowns now resolve each client's own native precision and hardware family inside unified pools, and `_force_fp32_arch` no longer forces native-BF16 datacenter/MI350X GPUs to FP32 under unified mode.

## 3.39 - 2026-12-28

### Fixed
- Adaptive-solo rescue checks now require strict precision, DeltaNet-kernel, and optimizer parity (`no_downgrade=True`), stopping fast BF16/FLA solo veterans from being pulled into slow FP32 fallback rescue seats while letting native FP32 veterans rescue FP32 seats and BF16/FLA veterans rescue matching BF16/FLA seats.
- BF16-capable clients that rapidly release an FP32 pool (within `CROWDGPT_FP32_RELEASE_FAST_S`, default 5 min) now enter an FP32-fallback cooldown (`CROWDGPT_FP32_RELEASE_COOLDOWN_S`, default 30 min) across both matchmaking directions and rescue seats, breaking infinite FP32 OOM/release loops while keeping BF16 matching immediate.

## 3.38 - 2026-12-28

### Fixed
- Round summaries in `loss_history.json` and `/api/loss_history` now persist in-progress round accumulators across mid-round server restarts (falling back to reconstructing open rounds from persisted `pools` when upgrading from older `loss_history.json` files) and deduplicate replayed pool IDs, preventing pre-restart pools, deltas and tokens from being dropped or double-counted at round end.
- Round summaries now record an explicit `pools` count (distinct surviving pools/tasks) alongside `deltas` and `tokens`, and online-mode `round_end` events report that pool count instead of `0`, so downstream charts no longer miscount adaptive-solo tasks by halving `deltas`.

## 3.37 - 2026-12-27

### Changed
- Online staleness damping now uses true outer-step movement (`outer_lag`) exclusively whenever available, with `CROWDGPT_STALE_DAMP_HALF_OUTER` raised from `1.0` to `1.5`, falling back to raw update-count damping (`CROWDGPT_STALE_DAMP_HALF_STEPS`) only when `outer_lag` is unavailable (such as immediately after a restart) or disabled. This removes the double-damping penalty that kept fresh bounded pools at ~0.48x weight.
- Lowered default `CROWDGPT_ONLINE_STEP_TOKENS` from `100M` to `75M` (cleanly resetting carried outer momentum on upgrade) to recover effective learning pace while keeping `2x` (`1000`-step) pool bounds and bounded outer-step lag.

### Fixed
- Adaptive-solo-eligible clients now check compatible open rescue seats before starting a solo pool, preventing stranded paired pools from timing out and discarding their partner's delivered delta while preserving the rescuer's pending solo grant for their next task.

## 3.36 - 2026-12-27

### Fixed
- Online staleness damping now accounts for true outer-step movement (`poolLagOuter` with `CROWDGPT_STALE_DAMP_HALF_OUTER=1.0`) in addition to raw update count, preventing 3-to-5-outer-step stale deltas from compounding into weight-norm overshoot under high solo throughput.
- Raised default `CROWDGPT_ONLINE_STEP_TOKENS` from `50M` to `100M` (also cleanly resetting any carried outer momentum buffer on upgrade), raised `CROWDGPT_MAX_STALE_STEPS` to `128`, and capped per-pool `target_steps` at `2x` `TARGET_LOCAL_STEPS` (`1000` micro-steps / `125` optimizer steps) so fast GPUs submit fresher, bounded updates instead of oversized 2500-step single-step norm kicks.

## 3.35 - 2026-12-27

### Changed
- Adaptive replication now defaults to a 25% minimum pairing probability for eligible accounts. New and anonymous participants still pair. Saved admin settings and explicit environment values take precedence. Set `min_rate=1.0` in the adaptive replication admin API to restore full pairing immediately (#177).

## 3.34 - 2026-12-27

### Fixed
- Short pools capped by slow peers or round-end budgets now cap `targetWarmupSteps` to 25% of their optimizer steps (minimum 2 steps so cold-start AdamW still damps step 0 at `0.5x` LR), preventing 2-to-10-optimizer-step pools from spending their entire task inside warmup.
- Matchmaking now breaks ties among equally compatible non-starved forming pools by throughput proximity (`tok/s` bucket), reducing unnecessary step-budget collapses when fast and slow GPUs are waiting together while keeping starved slow peers prioritized.

## 3.33 - 2026-12-26

### Fixed
- The orchestrator state store now supports nested transactions with SQLite savepoints instead of failing and rolling back the outer one, and loading pools, pool stats and proposals runs a few batched queries instead of one or two per pool or proposal (#176).

## 3.32 - 2026-12-26

### Changed
- Crowd-v1.7 coordinators publishing weights to Hugging Face now default to paired checkpoint patches, keeping full weights available for WebGPU browser, Rust and older clients while letting 4.56+ Python clients download smaller verified diffs. Set `CROWDGPT_HF_PATCH_MODE=periodic` (requires client 4.56+ with patch support) or `off` to override (#175).

## 3.31 - 2026-12-26

### Changed
- Crowd-v1.7 gives newly arrived CUDA and ROCm volunteers up to 90 seconds to retain BF16 or FLA when an older pool would immediately downgrade them. A long-waiting fallback pool can yield once to a compatible FLA pair. Set `CROWDGPT_V17_PEER_GRACE_S=0` to restore the previous policy (#162).
- Pool start events count members offering BF16 and FLA together in `bf16FlaCapable` (#162).

### Fixed
- WebGPU desktop-FP32 fallback is now gated behind the `desktop-v2` recipe and `CROWDGPT_WEBGPU_DESKTOP_FALLBACK=1`, keeping legacy browser tabs isolated from desktop FP32 pools (#161).

## 3.30 - 2026-12-26

### Fixed
- Near the end of a round and when seating a rescue partner, the coordinator now plans on 75% of a client's measured speed instead of all of it, and a pool whose slowest member needs longer than usual for its two minimum optimizer steps gets a longer deadline, up to the pool timeout, so fewer pools are dropped for a missing partner (#173).

## 3.29 - 2026-12-26

### Changed
- Refusal counting, country lookup, proposal creation and object, delta and chunk uploads now move their blocking disk, lock, GeoIP and SQLite work off the event loop, so one slow request does not stall the others (#169).

## 3.28 - 2026-12-26

### Changed
- The test suite runs much faster and with far less memory, and CI now compiles every Python file in the repository (#170).

### Fixed
- Adaptive replication can no longer crash a reader while its reference file grows, reads its settings and state under their locks, and resets its reference when the weights are swapped outside a normal round, such as after a rollback or a restore (#168).
- Subnet bans have their own lock, old declaration cache entries are cleaned up, and the Krum stream, receipts and object store check their indexes, inputs and paths (#171).

### Security
- State files are written atomically through their own temporary files, and the public log salt and the object secret are created readable by the server alone (#171).

## 3.27 - 2026-12-26

### Fixed
- Adaptive replication's solo norm envelope now scales expected step norms by linear learning-rate warmup and pool target learning rate, stopping slow GPUs running short tasks under `targetWarmupSteps` from being falsely rejected (#172).

## 3.26 - 2026-12-26

### New
- Operators can offer lossless v1.7 checkpoint patches to returning clients. An optional mode publishes only patches between full uploads and requires clients with patch support. Both modes are off by default (#163).

## 3.25 - 2026-12-25

### New
- An admin can tune adaptive replication while the server runs, for example lowering the spot-check floor a step at a time or putting it straight back to 100%, and the setting is kept across restarts (#166).

### Changed
- Adaptive replication pairs every task by default again, so accounts with a good record are only checked less often once an admin lowers the floor (#166).

## 3.24 - 2026-12-25

### New
- Accounts with a long record of passed cross-checks are paired less often, down to a spot check on 10% of their tasks by default, and their solo tasks get cheap CPU checks. Existing accounts start with credit for the verified work they already did, and anonymous clients are always paired (#160).

### Changed
- A client that switches backend or loses a capability while it holds a task, such as moving from PyTorch CUDA to RS-CUDA, has that task released and is matched again. The coordinator used to keep handing it the same task it could not run (#164).

### Fixed
- The Krum distance sums sparse products in float64, the Engram tail reader checks the file size before it reads, and the solo check rejects non-finite base losses and margins and evaluates each candidate once (#147).

### Security
- Client addresses and delta file names are validated before they are used. Anonymous clients no longer show their address on the leaderboard or in proposals, rejected outliers never count toward the verified leaderboard or vote weight, and creating a proposal needs an account and is rate limited like voting (#159).
- The evaluation service only reads checkpoints inside its allowed directories, checks the window count, and runs an evaluation off the event loop so `/health` keeps answering (#155).

## 3.23 - 2026-12-24

### Changed
- docker-compose.yml caps what Docker keeps of the server's output at 5 files of 50 MB, like the server's own `server.log`. Docker kept all of it before, so a long-running container could fill the disk. It takes effect when the container is next recreated, as on any upgrade.

## 3.22 - 2026-12-24

### Fixed
- The Docker build context now leaves out the server's state and secret files, such as `users.json`, the public log salt and its event logs, the leaderboard and dataset chunks, so `docker build` from a used working copy can't copy them into the image (#154).

## 3.21 - 2026-12-24

### Changed
- The server is now an installable package in `src/crowdgpt_server`, started with the `crowdgpt-server` command. Checkpoints, accounts, logs and the rest of the state go in `CROWDGPT_HOME` when it is set, otherwise in the directory the server starts from, and no longer next to the source files. Docker needs no change. A systemd install has to follow the new upgrade steps in docs/DEPLOYMENT.md once (#108).

## 3.20 - 2026-12-23

### Changed
- A browser that trains Crowd-v1.7 with the desktop client's recipe, which it says with `X-Client-Train-Recipe: desktop`, may pair with an fp32 pool of another backend, such as CPU or MPS, once the fallback wait is over. Browsers are too few to find each other, so one used to wait forever. A bf16 pool is never pulled down to fp32 for it, and browser builds without the header keep pooling only with each other.

## 3.19 - 2026-12-23

### Changed
- The engine name from `X-Client-Engine`, without its version, is now part of the hardware signature. A client that sends one, such as crowdgpt-rs, only pools with clients running the same program, even after the fallback wait, while any two versions of it still pool together. Clients that send no engine, like the Python client and Burn, keep the signature and matching they had. Verification still ignores the header.

## 3.18 - 2026-12-23

### New
- A design note on letting returning clients download only the changes between two verified Hugging Face checkpoints, with an offline tool that measures the savings. Nothing in the server changes (#107).

## 3.17 - 2026-12-23

### Fixed
- A client's ticket is read and issued in one database transaction, so two task requests at the same moment can no longer give it two tickets. A training pool whose members all went silent before sending a delta is dropped instead of kept with nobody in it, and members dropped from a forming pool are also removed in the scheduler's saved state. A stored delta that a pool or the aggregation queue still uses is no longer deleted after five hours. A closed round is saved with the participants it had, where it used to be saved with the new round's empty list, and the old entries of the dense and Engram liar lists are removed under their locks (#146).

## 3.16 - 2026-12-23

### Fixed
- The Crowd-v1.7 parameter layout follows the client's order for configs with an untied lm_head or with mtpWeight at 0, and with embShared at 1.0 the projection is no longer required. A task request reads its pool and builds the task under the pool lock, so a client whose pool changed meanwhile goes back to matching instead of getting a stale task, and task replies carry `X-Pool-Size` (#145).
- The public log also hides IPv6 addresses with a prefix, a zone or an IPv4 tail, and no longer hides times such as 12:30:45. Its files are written through their own temp file each time. An infinite value for the anchor cadence, the outer momentum or the rescue seat settings falls back to the default (#148).

## 3.15 - 2026-12-23

### Changed
- New Crowd-v1.7 pools default to a client peak learning rate of 4e-4 after ten local optimizer steps of warmup. v1.6 and pools lacking rate or warmup support keep 1e-4. Set `CROWDGPT_TARGET_LR=0.0001` to retain the previous peak. A peak change clears the outer momentum buffer on next use.
### Fixed
- A pool's token budget uses the batch size its members were told to train at instead of the hardware batch bucket, so a large card can no longer count up to 16 times its tokens (#137).
- With the loss check on in online mode, a round end runs the held-out loss check and writes its checkpoints again, and a rejected round rolls back the momentum, EMA and cached weights with it. Pools that finish while a round is closing are applied by the round end or right after it (#138).
- Every admin weight swap drops all cached weight snapshots, so a task can no longer get the old weights at the same step. A run reset with pools_and_round also clears queued aggregations, tickets and the saved round and pool state, and a restore from Hugging Face no longer holds two copies of the weights in memory (#139).
- Two retries of the same upload chunk no longer share a temp file, and a chunk that arrives once finalize has started gets 409 instead of replacing a part. Bad X-Client-Oom-Downscales and X-Client-Vram-Gb values are ignored instead of failing the task request (#140).

## 3.14 - 2026-12-23

### New
- Clients can name the program they run in an `X-Client-Engine` header, such as `crowdgpt-rs/0.1.0`. In `/api/stats`, `matchmaking.engines` counts members of forming and training pools per engine, and `pool_start` events list the engines of their members. Matching and verification ignore the header.

## 3.13 - 2026-12-23

### Changed
- Crowd-v1.7 now uploads weights after five new global steps while the latest Hugging Face checkpoint is at step 20 through 999. The default cooldown stays at 25 minutes. The one-step startup rule still applies below step 20. From checkpoint 1,000 onward, the configured threshold applies again (20 by default). Smaller configured thresholds and zero to disable step-triggered uploads still work.

## 3.12 - 2026-12-23

### Changed
- Crowd-v1.7 GPU matching now prefers pairs that retain BF16 and FLA for up to 180 seconds from the older waiter's arrival. Set `CROWDGPT_V17_FAST_WAIT_S=0` to skip this extra wait. The public statistics and pool log show assigned training modes.

### Fixed
- Activating a pool clears both participants' wait timers. Training time can no longer trigger an immediate fallback on the next assignment.

## 3.11 - 2026-12-23

### Fixed
- A pool dissolved for duplicate members or dropped at the end of a round is also removed from the saved state, so a restart no longer brings it back (#133).
- Each request records the client's country once instead of twice, and `/health` no longer records it at all (#134).
- Signed round records and the node record carry the real server version, and a round record's base weights are the weights the round started from (#135).

## 3.10 - 2026-12-23

### Fixed
- The public log keeps fields that only look like an address, such as the clipped count of an aggregation, and names the account in refused and implausible-loss events like every other event does (#127).
- A task ticket can no longer be used twice by two requests that arrive at the same moment (#128).
- Looking up the ticket for a task is now safe while another request changes the ticket list (#129).
- `from orchestrator import LeaderboardService` works (#130).
- The Docker healthcheck probes `/health` instead of `/api/stats`, so a busy round no longer makes the container look unhealthy (#131).

## 3.9 - 2026-12-23

### Fixed
- Two requests for the same upload at the same time can no longer overwrite each other's chunks or finalize it twice, and a repeated submission gets the original record back (#122).
- Reloading, resetting or restoring the weights from the admin tools now waits for a running aggregation instead of racing it, and a full run reset can no longer lock up the server (#123).
- Resetting a Crowd-v1.7 run gives the engram the same starting values as a fresh start (#124).
- Expired task tickets are now cleared from memory instead of piling up (#125).

## 3.8 - 2026-12-22

### New
- `/api/stats` reports submitted and verified training throughput for the last hour separately, and the public log gives the work in each result and passed pool.

### Fixed
- A pool that lost a member keeps its replacement seat across a server restart, and a late first result can still bring in a replacement.

### Removed
- The temporary `[VOCAB-DIAG]` lines printed at startup. A checkpoint of the wrong size is still refused and logged when it is loaded.

## 3.7 - 2026-12-22

### Changed
- The server and Docker Compose now start Crowd-v1.7 when the model setting is missing or blank. Set `CROWDGPT_MODEL_VERSION=v1.6` before upgrading to continue a legacy run. Existing checkpoints stay in their respective directories.

## 3.6 - 2026-12-22

### Changed
- During Crowd-v1.7 startup, one new global step can trigger a weight upload once the configured cooldown has elapsed (25 minutes by default). After Hugging Face reaches step 20, the usual step threshold applies again. Setting `CROWDGPT_HF_UPLOAD_STEPS=0` still disables step-triggered uploads.

## 3.5 - 2026-12-21

### Fixed
- Optional SPK3 uploads preserve small Crowd v1.7 gate and normalisation updates that sparse selection could drop. Enable `CROWDGPT_V17_SPK3=1` after updating clients. The default stays off.

## 3.4 - 2026-12-20

### New
- Dormant Crowd-v1.7 model support behind `CROWDGPT_MODEL_VERSION` (`v1.6` remains the default with no behavioral change): 1.01B looped Gated DeltaNet + Engram architecture, 65k tokenizer, uint16 dataset chunks with periodic Hugging Face chunk discovery, DeltaNet kernel cohorting (`fla` vs `torch`), and v1.7 batch-size header support (#104).

## 3.3 - 2026-12-19

### Security
- Results from the members of a pool are now always compared with each other before they are merged, and are discarded if that can't be done.

## 3.2 - 2026-12-19

### Changed
- Pool step sizing, round-boundary caps, and rescue-seat checks now use each member's measured bf16 or fp32 speed matching the pool's precision, falling back to the legacy throughput header for older clients (#103).

## 3.1 - 2026-12-19

### Security
- The public round status no longer shows details that identify other members.
- Direct uploads are limited in size and number before the server stores anything.

## 3.0 - 2026-12-19

### New
- The server has a version number of its own, shown in `/health` and `/api/stats`, and this changelog. Earlier changes are in the git history (#102).
- `/api/stats` now says, under `poolTimes.missingDeltas`, how many pool members of the last 24 hours never sent their result and why. They stopped answering, gave the task back, the round ended, or they were still training when the pool closed. Pools where every member left before any result now count as `abandoned` in `poolTimes.outcomes` instead of not being counted at all (#101).
- Admins can create a password reset link for an account and pass it on themselves, so password recovery works without a mail server.

### Changed
- The pool hardware breakdown in `/api/stats` groups AMD cards by family, such as RDNA3 or integrated graphics, instead of putting them all under ROCm (#99).
