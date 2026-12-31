# Changelog

Every version of the CrowdGPT client, newest first, as shown on https://www.crowdgpt.net/changelog/.
Notes for the next version go in changes/next/ (see changes/README.md) and are moved here when a
release is signed. The format follows Keep a Changelog 1.1.0, with New in place of Added.

## 4.70 - 2026-12-31

### Changed
- Force CrowdGPT v2 Vulkan to FP32.

## 4.69 - 2026-12-31

### New
- Compare micro-batch sizes locally with `scripts/bench_cohort_vram.py --batches`. On compatible coordinators, choose a local micro-batch size while keeping the same samples per optimiser update, and start a paired task before the second client joins (#566).
- Added client support for experimental canary tracks, including capability headers, dual-revision weight caching, and per-track isolation for carried solo optimiser state and sparse error feedback (#577).

### Changed
- When experimental custom CUDA kernels are opted in on Ampere and newer NVIDIA GPUs, Crowd-v1.7 now prefers the zero-dependency deltanet_cuda v3 BF16 kernel over fla-core inside FLA cohorts as well, improving speed and reducing VRAM use (#546).
- Apple Metal shader sources are now loaded lazily only when an MPS shader compiles, avoiding parsing them at startup on Windows and Linux, while consolidating low-VRAM device state and MLX Steel GEMM kernels (#550).
- Unified the GUI and headless training round loops so retryable cohort memory and kernel aborts, exponential retry backoff, and between-round update checks behave consistently in both modes (#551).
- Unified v1.6 and Crowd-v1.7 VRAM, placement, and batch-size planning onto a single model specification, and ensured optimiser offload and v1.7 model settings are respected when deciding GPU placement for Engram and checkpointing (#552).
- Internal cleanup removing unused helper functions, unreachable icon fallback code, and outdated version notes from the client source (#582).
- Consolidated duplicated CUDA and ROCm device helpers, cross-process file locking, and UI watchdog JavaScript evaluation into shared client helpers (#583).
- Client delta encoders now share a single server-parameter delta iterator and gzip container writer across dense, NGD1, and sparse uploads. This also removes extra float32 scratch copies during SK1 error feedback and handles empty q4 engram tails cleanly (#585).

### Fixed
- A finished task is no longer shown as lost when the connection to the server has a short hiccup while the server is still processing the upload. The client keeps asking for the result (#568).
- Flash mode no longer stops following its training engine on Windows set to Chinese, Korean or Japanese: the engine's output is now always read as UTF-8. On other Windows languages, dashes and dots in the log are no longer garbled (#570).
- Updated the opt-in CrowdGPT v2 Rust engine to `v0.1.8-v17-optin` across all six platforms, fixing 16 GB Windows VRAM spilling and the INT8 activation-compression slowdown by making `act_compress` opt-in, calibrating DeltaNet VRAM budgets and Windows WDDM reserves, adding `B=1` micro-batch splitting on 10–16 GB GPUs, and adding an atomic CUDA PTX disk cache (#575).
- When you stop training with "Stop after current task" and then use the GPU for another program, CrowdGPT no longer logs "Paused: VRAM taken by another app" after the training has already ended, and the Start button always works again. Previously the idle client could keep ignoring every Start click until the app was restarted (#579).
- Downloaded weights are now checked against their SHA-256 before they are cached, so a broken file is not trained on. A rate-limited upload now gives up after the usual 15 minutes instead of blocking later rounds, a lasting refusal no longer makes the task fetch retry forever, and a recent partial download is kept so it can resume (#586).
- On/off settings such as `CROWDGPT_ENGRAM`, `CROWDGPT_NO_UPDATE`, `CROWDGPT_R9700_FLA` and the custom kernel switches now take 1, true, yes or on and 0, false, no or off, so `CROWDGPT_ENGRAM=true` no longer turns engram off. A misspelled `CROWDGPT_LOG_LEVEL` now falls back to INFO instead of stopping the log file (#587).
- With the update policy on "ask", pressing "Update now" during a round now installs only the version the notice showed, and a failed install asks again instead of installing later releases unasked. CROWDGPT_ROCM_AUTOUPDATE=0 on ROCm now also keeps client.py from replacing itself when the package fails to load (#588).
- A task dropped because the trained weights went NaN/Inf, or because the GPU has no matching kernels, is now handed back to the server at once so the pool does not wait for it. Resuming a unit checkpoint no longer rewrites it right away, and a `--gpu` worker now refuses the rs-* and Burn engines with a clear message instead of training on the first GPU (#589).
- On a machine with ROCm cards of different kinds, each card now gets its own attention order and chunk size instead of the first card's. A saved attention pick is checked again when the sequence length or precision changes (#590).
- On a machine with several GPUs, a Blackwell card with an older Triton no longer turns FLA off for the other cards. The Crowd-v1.7 memory plan on CUDA now matches the DeltaNet kernel that really runs (#591).

## 4.68 - 2026-12-29

### Changed
- Updated the opt-in CrowdGPT v2 Rust engine to `v0.1.7-v17-optin` across all six platforms (including macOS arm64), adding INT8 saved-activation compression and BF16-residual 8-bit GPU AdamW for 8–24 GB GPUs. Added `--gpu` and desktop GPU-selector support for `v2-cuda`, `v2-rocm`, and `v2-vulkan` on multi-GPU hosts (#572).
- Release 4.68.

## 4.67 - 2026-12-29

### Changed
- Release 4.67.

### Fixed
- If the coordinator restarts while a finished task is being uploaded, the client starts the upload again straight away instead of retrying for 15 minutes and losing the task (#567).
- CrowdGPT v2 (v0.1.6): automatically replace outdated v2 binaries on client updates, move heartbeat polling off the GPU training loop, enable persistent kernel caching, recover activation caching on 16 GB and 32 GB GPUs, and report pure next-token cross-entropy loss (#569).

## 4.66 - 2026-12-29

### Changed
- Release 4.66.

### Fixed
- CrowdGPT v2 (v0.1.4): use compact 8-bit GPU AdamW on 12-16 GB GPUs to stop periodic optimizer stalls and CPU spikes (with safer 8 GB VRAM budgeting), prune old Hugging Face weight blobs cleanly across multi-GPU setups, and wire live model previews plus task events into the dashboard predictions panel and activity timeline (#564).

## 4.65 - 2026-12-28

### Changed
- Release 4.65.

### Fixed
- When a release signature is refused during an update, the update screen, terminal output, and repair commands now explain the signature failure instead of reporting a network error. If retries run out, the client advises downloading the latest CrowdGPT release rather than saying nothing needs to be repaired (#556).
- Updated the opt-in CrowdGPT v2 Rust engine to `v0.1.2-v17-optin`, fixing HTTP 400 submission refusals on `SPK2` coordinators by negotiating `SPK3` from `controlCodec`, and added verified native Linux AMD ROCm BF16 (`v2-rocm`) downloads and dependency checks (#561).

## 4.64 - 2026-12-28

### New
- Added an opt-in experimental CrowdGPT v2 pure-Rust engine for Crowd-v1.7 in Settings (or via `--backend v2-cuda`, `v2-vulkan`, `v2-metal` or `v2-rocm`) with SHA-256 verified downloads, automatic venv CUDA/cuDNN 9 detection, a dependency checker in Settings and `--doctor`, and `embproj1`/`SPK3` parity for unified pools. It stays off by default (#559).

### Changed
- Release 4.64.

## 4.63 - 2026-12-27

### Changed
- Release 4.63.

### Fixed
- SENECA Lab explains why a GPU check failed and suggests what to try next. It also shows when Async reuses a saved FP32 Adam setting in system memory (#555).

## 4.62 - 2026-12-27

### New
- You can now run SENECA Lab Async training and peer checks in FP32 on compatible older GPUs, Apple Silicon or a CPU. Choose the device in the desktop app or the authenticated Web UI. GPU BF16 remains the default (#554).

### Changed
- Release 4.62.

## 4.61 - 2026-12-27

### New
- SENECA Lab now offers optional peer cross-checks in Async on desktop and in the signed-in web interface. You can see when your GPU checks another block and whether the results agree. The client also accepts Lab updates signed with SENECA's dedicated key. This key can authorise executable Lab packages only (#553).

### Changed
- Release 4.61.

## 4.60 - 2026-12-27

### New
- Added opt-in runtime-compiled CUDA/PTX kernels for Crowd-v1.7 on NVIDIA GPUs (compute capability 6.0+), gated behind CROWDGPT_CUDA_KERNELS=1 and a Settings → Training toggle, with calibrated checkpoint planning and 600-step SPK3 cross-check verification (#545).
- SENECA Lab 4.13 honors the cuDNN setting, shows the attention kernel during tests and hides extra Python windows on Windows. Async downloads use parallel transfers, a verified local cache and a private Hugging Face mirror (#548).

### Changed
- Release 4.60.

### Fixed
- Chunked attention now scales scores by the input head dimension and chunked cross-entropy uses the active vocabulary size instead of v1.6 constants, preventing silent divergence or shape errors on models with different dimensions (#534).
- Fixed MOSAIC head recalibration learning rate, device placement, and local head preservation across slices, honoured the configured chunk size for multi-token prediction loss, and stopped paradigm cross-entropy from dropping the final token in each sequence (#535).
- Isolated overview dashboard endpoint failures so a slow or failing coordinator request no longer blocks the remaining metrics or skips backoff, and indexed local journal lookups to keep dashboard snapshots fast over long histories (#536).
- Streamed large weight tensors in 16 MB slices during sparse delta encoding, cutting the temporary host-RAM spike while keeping uploaded deltas bit-identical (#537).
- On Linux with Wayland, the window now fills the space the desktop gives it. On tiling desktops such as Hyprland the dashboard used to stay at 1040x800 in a corner of a bigger, empty window (#543).
- Pre-Ampere NVIDIA GPUs (compute capability below 8.0, including Pascal and Turing) now default to FP32 instead of software-emulated BF16, avoiding math-SDPA out-of-memory errors and slower emulated DeltaNet kernels (#544).
- The installer no longer offers Flash on systems without a published Rust trainer, so Windows installs stop failing with a 404, and Full stays available on PCs that have an NVIDIA card next to an integrated Radeon (#547).

## 4.59 - 2026-12-26

### New
- Added Settings → Training controls for the experimental attention kernel (`Auto` / `cuDNN` / `Fastest`) and the 32 GB Radeon AI PRO R9700 BF16/FLA profile, disabled automatically on incompatible hardware and overridden by `CROWDGPT_ATTN` / `CROWDGPT_R9700_FLA` when set in the environment (#532).
- SENECA Lab checks for signed updates when you start a test. If an update fails verification or cannot start, the Lab uses a previously verified version and shows which version is running (#542).

### Changed
- Release 4.59.

### Fixed
- SENECA Lab shows download progress, speed and estimated time remaining for model files, training samples and Async updates. A failed Async block now reports the cause when available instead of asking you to repeat GPU tuning (#533).
- SENECA Lab can now retry an Async block with higher precision if an update exceeds the numeric limit. If encoding fails, the Lab keeps your GPU profile and points you to the log (#541).

## 4.58 - 2026-12-26

### New
- On a 32 GB Radeon AI PRO R9700, set `CROWDGPT_R9700_FLA=1` to try the Crowd-v1.7 profile for compiled BF16 training with FLA. It requires a training budget of at least 28.8 GiB and respects the pool's choice of optimiser (#529).
- On NVIDIA GPUs, set `CROWDGPT_ATTN=cudnn` to try cuDNN attention for BF16 or FP16 training. The client checks the kernel before use and falls back if the check fails (#530).

### Changed
- With automatic updates enabled, supported Full and Everything installations can now add missing Triton and FLA packages at start-up. The task log explains why a client uses Torch. Set `CROWDGPT_AUTO_FLA=0` to skip automatic setup (#490).
- SENECA Lab 4.10 lets you choose between a GPU speed test and Async training, with the full benchmark available as an extra option. If you reach a limit, the Lab explains why and shows when you can try again if a time is available (#521).

### Fixed
- Cross-checked cohort tasks now abort and release the slot immediately after a mid-round out-of-memory placement change or non-finite gradient step instead of uploading a diverged delta, and multi-GPU replicas honour the FP32 saved-activation setting (#516).
- The dashboard now records and displays the coordinator's pool discard reason, distinguishing round-end closures, coordinator memory shortages, and solo check failures from cross-check mismatches (#517).
- Fixed cohort precision checks and training error recovery. Tasks whose precision is incompatible with the local GPU are now released before downloading weights, forced 8-bit AdamW pools abort cleanly instead of falling back to FP32, and out-of-memory recovery replays accumulated microbatches and surfaces rebuild failures (#522).
- Fixed CUDA architecture compatibility matching and multi-GPU replica setup. PyTorch wheel checks no longer misclassify newer or architecture-specific SM targets, and secondary GPUs now run attention kernel selection and use accurate replica VRAM and host-RAM budgets (#523).
- Fixed installer stability on Windows and Linux. Log flushing no longer risks a UI deadlock, duplicate concurrent install or uninstall runs are prevented without blocking retries, an existing virtual environment is preserved if promotion fails, Windows ROCm installs optional GPU extras, and repeated WMI GPU queries are cached (#524).
- Reduced GPU memory spikes when encoding Engram deltas and made network retry waits respond promptly to stop requests. Active weight downloads are also protected from cache cleanup while still in progress (#525).
- Fixed desktop preference persistence, SENECA Lab runner shutdown stability, and concurrent optional GPU package staging. Auto-updates and UI watchdog restarts now wait while a SENECA Lab run is active (#526).
- When crowdgpt-rs trains, it keeps its own speed estimate, so going back to the Python engine no longer gets tasks sized for the faster one. It also reports the client's real version to the server (#528).

## 4.57 - 2026-12-26

### New
- Solo sparse training tasks now carry the error-feedback residual across rounds with step-gap decay, while paired cross-checks pause it cleanly so peers stay aligned. Set `CROWDGPT_SOLO_ERROR_FEEDBACK=0` to disable it (#487).
- The app's leaderboard now shows the power-user shield beside the name of every power user, just like the website (#508).
- Persist inner AdamW optimiser state on disk across consecutive solo tasks so warm-started solo runs skip redundant learning-rate warmup while paired cross-check tasks remain cold-started (#519).

### Changed
- Training Crowd-v1.7 on Apple Silicon with `crowdgpt-rs` is now roughly twice as fast, with fused Metal kernels for matrix multiplications, attention, Gated DeltaNet, and the on-GPU AdamW step. Each accumulation window finishes much sooner and uses less unified memory (#509).
- Reused a single persistent worker thread for desktop UI event updates instead of spawning a new thread for each call, while still retiring timed-out workers (#515).
- Reduced token batch preparation time from 38 to 23 microseconds for two sequences of 2,048 tokens in a local CPU benchmark. Direct delta uploads now stream from disk, cutting peak Python memory from 80 MiB to 0.2 MiB and upload time from 199 to 143 milliseconds for an 80 MiB file over localhost. The dashboard redraws the Network panel only while its tab is open (#520).
- Release 4.57.

### Fixed
- Prevented Hugging Face cache pruning from failing if a cached file is removed or locked concurrently (#510).
- Validated SPK2 sparse delta headers before allocating decode buffers and sized them to the exact entry count (#511).
- Made --doctor probe the configured model-data endpoint, avoid inline GPU bitsandbytes probes in the parent process, and restore global device state afterwards (#512).
- Staged Docker entrypoint client updates into temporary files before replacing existing files, committing client.py last so failed copies do not leave a broken installation (#513).
- Made chunked upload retry and rate-limit waits interruptible when stopping the client, and logged the clamped wait duration on HTTP 429 responses (#514).
- Apple Silicon MPS now caps its automatic placement budget against live available memory and refreshes it before each round, so busy Macs checkpoint a few extra blocks instead of thrashing macOS swap (#518).

## 4.56 - 2026-12-26

### New
- Native crashes are now recorded in crash.log alongside client.log, and unhandled Python exceptions from main and background threads are logged with secrets redacted. Desktop window closes and exits are also logged so silent crashes can be distinguished from normal exits (#482).

### Changed
- When a Crowd-v1.7 server offers checkpoint patches, the client can reuse cached weights and verify the reconstructed files before training (#504).
- Docker: move CUDA and CPU images to PyTorch 2.14.1.
- Release 4.56.

### Fixed
- Manual updates now re-check for active training or dependency repairs after waiting for an upload, failed repair thread startups release the repair lock, and stopping training cancels any pending automatic restart (#484).

## 4.55 - 2026-12-25

### Changed
- Fresh installations with NVIDIA GPUs of compute capability 8.0 or newer and driver 580 or newer now use the cu130 PyTorch wheel index on Windows and Linux. Existing installations and older or mixed-GPU setups stay on cu124 (#481).
- Crowd-v1.7's Apple Silicon memory planner now accounts for the activations saved by the Metal Gated DeltaNet and lean SwiGLU kernels. Macs with 24-64 GB of unified memory checkpoint fewer layers automatically, allowing 48 GB and 64 GB machines to train faster without sacrificing memory headroom (#499).

### Fixed
- Fixed `crowdgpt-rs` on Apple Silicon Macs where Metal shader compilation failed at startup and `--check` always rejected the GPU. Crowd-v1.7 RoPE layout and Metal buffer handling were also corrected so `rs-metal` matches PyTorch numerically and runs across long sessions (#506).
- Training with crowdgpt-rs in the Linux window no longer loses VRAM to the dashboard, preventing the Rust trainer from running out of memory after a few steps. The current-task loss chart now restarts after a failed attempt instead of mixing retries (#507).

## 4.54 - 2026-12-25

### Changed
- SENECA Lab now reuses a saved GPU profile or runs one short check before Async. Choose Direct to skip benchmarks or Optimise to compare settings. The lab skips the FP32 test once a BF16 profile works (#497).
- SENECA Lab can now repeat Async sessions with your permission or stop after uploading the current block. It remembers your startup choice, estimates remaining GPU time and shows verification progress as you train (#498).
- SENECA Lab uses simpler labels and removes the centred dots between results and progress details (#500).
- A temporary release signing key is accepted for updates until 1 January 2027 (#503).

### Fixed
- In-flight delta uploads are now drained before headless early-exit aborts and UI watchdog restarts, avoiding lost work when a round has already finished (#483).
- Heartbeat round-status polling now uses orchestrator failover when the primary coordinator is unreachable, and failover loops no longer sleep after the final failed attempt (#485).
- Profiler section stack and fact updates are now synchronised under the profiler lock, and unexpected sampling errors no longer stop the background sampler thread (#486).
- Cohort head pre-degradation is now re-evaluated after optimizer offload is enabled, so CUDA cards that fit the pool batch size with offloaded optimizer state keep the head on GPU and run parallel cohort batches instead of falling back to serial single-row execution (#489).
- The training progress bar keeps its remaining-time label readable when less than a minute is left, including when the bar is narrow (#502).

### Security
- Downloaded model weights are now always checked against their published SHA-256 before they are used (#501).

## 4.53 - 2026-12-25

### New
- SENECA Lab is available in the Web UI when it requires a web token. You can run Speed and Async tests on the host GPU and reconnect to see progress and results (#493).
- You can now include the full 24 and 600 microstep benchmark in SENECA Lab’s Speed test. The client asks before sending results for private comparison (#494).

### Changed
- SENECA Lab tests memory settings locally before three 40-microstep Async blocks and retries with the original plan if a tuned block runs out of memory (#495).

## 4.52 - 2026-12-25

### New
- SENECA Lab offers two optional desktop tests. Speed recommends a local GPU profile. Async submits complete SPK3 and Q4 updates to a separate lab model. A second GPU checks each update before it can be applied. The client checks FLA and Triton and asks before installing separate dependencies (#488).
- The Windows and Linux installer can now download the SENECA test launcher in advance. You can untick the box to download it when you first use the lab. Tests and result sharing remain optional (#492).

## 4.51 - 2026-12-24

### New
- In Flash mode on Linux and on Macs with Apple silicon, the client now downloads crowdgpt-rs with each signed release and trains with it once a short check passes on the GPU, and keeps Burn otherwise. On Linux with an NVIDIA card the installer adds about 600 MB of CUDA libraries for it, and existing Flash installs get them with Repair (#475).

### Changed
- Added custom Metal Gated DeltaNet kernels (`gdn_v6`) on Apple Silicon MPS for Crowd-v1.7, using zero-spill direct-Morton 16 KiB `BV=32` state recurrence and fused causal-QK, negated-`dw`, dual-K `dA`, and dual-output `a_inv` GEMMs to cut activation memory by ~500 MiB/block and speed up DeltaNet layers (~2.9×) with exact fp32 math (`CROWDGPT_GDN_METAL=0` disables) (#426).
- Optimized `mlx_metal` attention on Apple Silicon MPS with register-resident `BK=16, WN=2` forward tiles for `head_dim=96` and a 2-buffer SLC-tiled backward with fused `P`/`dS` GEMM epilogues, upper-triangle early-exit/skips, direct-Morton `64×48` `dQ`/`dK`/`dV` GEMMs, and fused `sdpa_vjp_prep` (`-25.5%` forward, `-37.7%` backward at `T=4096`) (#427).
- Added a contiguous-BMM (`S=16, KS=4096`) + fused Metal CE/Z-loss/MTP vocabulary head on Apple Silicon MPS for Crowd-v1.7, cutting full Main+MTP head time from ~1,923 ms (unfused) / ~1,621 ms (PyTorch fused) to ~1,170 ms at 0.48 GiB peak memory while preserving exact fp32 math (`CROWDGPT_BMM_HEAD_METAL=0` disables) (#428).
- Added an activation-lean fused Metal SwiGLU + Down `custom_op` on Apple Silicon MPS for Crowd-v1.6 and Crowd-v1.7, recomputing `silu(gate) * up` during backward instead of saving it (~3.72 GiB saved under `torch.compile` / ~7.44 GiB eager on v1.7 661M) with zero graph breaks and exact fp32 math (`CROWDGPT_LEAN_SWIGLU_METAL=0` disables) (#429).
- Apple Silicon Macs running Crowd-v1.7 now store large saved activations in bfloat16 when activation checkpointing would otherwise be needed, keeping all compute in FP32 while reducing memory use and checkpoint recomputation. Strict FP32 cross-check cohorts are unaffected, and `CROWDGPT_BF16_SAVED_ACTS=0` disables the behaviour (#431).
- Apple Silicon Macs now use a Metal 8-bit AdamW optimiser matching CUDA's 8-bit AdamW, cutting about 3.7 GiB of memory on Crowd-v1.7 so 16 GB Macs can keep every block on the GPU instead of streaming from RAM. Pools requiring FP32 AdamW still downgrade cleanly, and `CROWDGPT_MPS_ADAMW8BIT=0` disables it (#432).
- Training in fp32 on NVIDIA cards can be noticeably faster. When a model is built the client now times PyTorch's attention against its own and keeps the faster one, which on some cards makes each step about a fifth quicker (#472).

### Fixed
- The standalone installer now resolves the real Python interpreter from the installed virtual environment or uv when running or registering uninstallers, instead of pointing them at the installer executable itself (#461).
- Installing with --no-integrate now points the installed application directory at the repository folder, preventing Flash and Everything installs from failing during finalisation (#462).
- Windows AMD ROCm detection now falls back to built-in WMI matching in standalone builds and recognises discrete Radeon PRO and AI PRO graphics cards alongside Radeon RX models (#463).
- Windows CrowdGPT.pyw launchers and Start Menu or Desktop shortcuts now quote paths safely, fixing installs in folders containing apostrophes or dollar signs (#464).
- Background Hugging Face weight prefetching now skips downloading engram weights when the current task declares zero engram parameters (#467).
- Dashboard polling no longer writes stale account data into the cache after switching accounts and backs off failed endpoint retries exponentially up to the normal cooldown interval (#468).
- Host-RAM budgeting, offload placement planning, and VRAM batch sizing now use actual Crowd-v1.7 model dimensions instead of legacy Crowd-v1.6 estimates (#469).
- Compile warmup now matches Crowd-v1.7 value-residual block signatures, prefers a resident value-residual full-attention block when compiling, and checks for Triton before predicting Inductor compilation on CUDA (#470).
- Crowd-v1.7 row-streaming memory budget failures now raise CohortMemoryAbort and streamed block zero uses activation checkpointing when training (#471).
- The web UI now normalises login redirect paths to local single-slash targets and rejects web tokens containing characters unsafe for HTTP cookie headers (#477).
- The HiveMind evaluation adapter now enforces streaming request-body size limits on /eval and /gate instead of buffering oversized payloads in memory first (#478).

## 4.50 - 2026-12-23

### New
- The client can train with crowdgpt-rs, a separate Rust trainer, when its program is installed. Set `CROWDGPT_RS_BIN` to its path, or put `crowdgpt-rs` next to the client or on the path, then pick a crowdgpt-rs backend in the list or start with `--backend rs-cuda`, `rs-rocm` or `rs-metal` (#459).

### Changed
- MLX Metal attention backward on Apple Silicon now uses 32-wide GEMM tiles for head-dim 96 gradient outputs instead of 64-wide tiles, speeding up attention backward without changing gradients (#344).
- CUDA, ROCm and Docker installs now pin `fla-core` to the 0.6.x release line so a future release cannot pull a hard PyTorch dependency and replace the GPU PyTorch build (#417).
- ROCm setups on PyTorch 2.10 and newer now compile Crowd-v1.7 blocks with `torch.compile` (all resident blocks when using `fla-core`, or attention blocks only with pure-PyTorch DeltaNet) and ensure contiguous grouped-query attention inputs so compiled ROCm training avoids SDPA stride errors (#418).
- Fresh ROCm installer and Docker setups on PyTorch 2.9 with Triton 3.5 now install `fla-core` 0.5.2 (matching the auto-updater) to avoid first-use kernel timeouts seen with 0.6.2 (#421).
- Crowd-v1.7 training now uses a single-pass fused vocabulary head for cross-entropy, z-loss and multi-token prediction, cutting head memory from around 6 GiB to 0.5 GiB while running faster, and checkpoints DeltaNet blocks before attention blocks when memory is tight (#423).
- The CrowdGPT installer now uses `uv` to install PyTorch and other client dependencies (#458).

### Fixed
- Fixed a bug where the stall watchdog could permanently freeze the desktop and web client on macOS (or crash it on Linux) under heavy CPU load. The watchdog now uses a GIL-safe stack sampler by default, while `CROWDGPT_STALL_TRACE=faulthandler` keeps the previous C timer available on demand (#414).
- Crowd-v1.7 tasks on graphics cards without BF16 use about half as much video memory (#422).
- Task upload encoding no longer allocates and retains an unused full-model sparse residual buffer in system memory, saving roughly 1.3 GB of RAM per worker process (#424).
- Fixed activity-based auto-pause on multi-GPU systems so VRAM monitoring tracks the selected training GPU instead of falling back to GPU 0, and resets its baseline cleanly if the active GPU changes (#425).
- Crowd-v1.7 tasks on small graphics cards without BF16 use about 400 MB less video memory (#430).
- Saved sessions, web tokens, appearance settings and hardware probes are now written atomically through private temporary files instead of truncating in place, preventing lost or half-written files after a crash or disk-full error (#433).
- Concurrent multi-GPU workers sharing an installation now synchronise updates to `throughput.json` with a cross-process file lock so measured speeds for different devices and precisions no longer overwrite each other (#434).
- The headless installer now returns a non-zero exit code when an installation fails or is cancelled, so wrapper scripts and automated setups no longer report a failed install as successful (#435).
- The installer no longer fails with a missing `uv` command when falling back to Python 3.11 for PyTorch on systems where `uv` is not already on `PATH` (#436).
- The Windows installer now applies its window icon using the localised window title rather than only matching the English title (#437).
- Clicking Retry in the installer after a failed uninstall now retries the uninstall instead of starting an install, and live installer logs resume reliably on retry (#438).
- Inline task weight downloads now verify payload size against the task's actual model and Engram metadata rather than a fixed default, preventing false truncation errors when Engram is disabled and catching truncated downloads for larger models (#439).
- The overview dashboard now synchronises live training updates safely with background snapshots and shuts down promptly when closing the desktop window or web runner (#446).
- Hugging Face weight downloads now skip Engram weights when task metadata declares zero Engram parameters, matching the inline task download path (#447).
- Fixed a non-monotonic checkpointing cliff in the Crowd-v1.7 VRAM planner on CUDA, ROCm, and XPU where 16 to 24 GiB GPUs could checkpoint more blocks than smaller budgets (#449).
- Aligned the attention kernel probe's gradient check to two MLX backward blocks so mlx_metal verifies its own backward pass instead of falling back to flash_metal (#450).
- Fixed CPU activity auto-pause inflating the client's own CPU share by a factor of 100 and aligned the process and system CPU sampling windows (#451).
- Synchronised multi-GPU replicas immediately after the non-cohort calibration optimiser step so secondary GPUs do not start the first training window with stale weights (#452).
- The hardware probe now retries with Python's isolated mode (`-I`) when a local environment issue prevents it from reporting a result, while still stopping immediately on fatal crashes. It also no longer sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` by default, matching the main client's ROCm allocator setting (#453).
- ROCm capability and memory checks now inspect the selected training GPU instead of always querying device 0. Multi-GPU systems with a different GPU at index 0 now receive the right BF16, chunk-size, and attention defaults for the chosen device (#454).
- Requesting a stop after the current round with the Burn backend now waits for the active round and its delta upload to finish before stopping the worker (#455).
- Uninstalling on Windows from folders containing non-ASCII characters, `%`, or `!` now removes the installation directory cleanly. The graphical uninstaller also reports removal errors instead of closing silently and returns a non-zero exit code when cancelled or unsuccessful (#456).
- CPU activity detection now includes the client's child processes, such as the Burn worker, when measuring its own CPU usage so training is not paused by its own load (#457).
- The Windows install.bat bootstrap now runs any bundled installer.py directly from the temporary folder instead of overwriting the synced repository copy, keeping subsequent runs clean (#465).

## 4.49 - 2026-12-22

### New
- On supported GPU installations, client updates can now add missing Triton and FLA packages automatically. The training log shows which DeltaNet kernel the client offered and which one the coordinator chose (#411).

### Fixed
- The Linux installer no longer fails with "No module named torch" on Blackwell cards with recent drivers, such as the DGX Spark, and no longer deletes the previous install when it switches to Python 3.11 (#412).

## 4.48 - 2026-12-22

### Changed
- CUDA and ROCm setups now install `fla-core` for fused Crowd-v1.7 Gated DeltaNet kernels, keeping GPUs with Triton older than 3.3.0 on the pure-PyTorch fallback. Crowd-v1.7 activation checkpointing now accounts for the extra memory of the pure-PyTorch DeltaNet path and steps up gradually on out-of-memory errors instead of jumping straight to full recomputation (#406).

### Fixed
- With several coordinators listed in `CROWDGPT_ORCHESTRATORS`, a finished task is no longer lost when the first one is down and another accepts the upload (#402).
- Crowd-v1.7 reduces peak GPU memory use and speeds up the PyTorch DeltaNet backward pass. When recovering from an out-of-memory error, the client now repeats the affected part of the optimiser step so earlier gradients are preserved on each GPU (#405).

## 4.47 - 2026-12-22

### Fixed
- Crowd-v1.7 prediction previews now use a built-in vocabulary so they can show readable text offline. Spaces, tabs and line breaks have visible symbols when they are the predicted or expected token (#403).
- Crowd v1.7 now accounts for the extra GPU memory used by Z-loss when deciding whether to recompute the loss during training. This reduces the risk of running out of memory partway through a task (#404).

## 4.46 - 2026-12-22

### New
- Crowd-v1.7 clients now report next-token cross-entropy to the server. The PyTorch client shows it alongside total training loss, which still includes multi-token prediction and z-loss (#401).

### Changed
- Bump client version from 4.45 to 4.46.

## 4.45 - 2026-12-22

### Fixed
- Crowd-v1.7 uses less memory on CUDA cards when a group requests a larger batch than the card can fit. Each sequence keeps its full context (#399).
- If a Crowd-v1.7 download from Hugging Face fails, the Python client returns the task instead of requesting another 2 GB from the coordinator. Tasks assigned directly to the coordinator still use it (#400).

## 4.44 - 2026-12-22

### New
- Burn can now try Crowd v1.7 training in FP32 with `--v17` or `CROWDGPT_BURN_V17=1`. This experimental option is off by default (#395).

### Fixed
- Crowd v1.7 clients now preserve small updates to gates and normalisation weights when the coordinator requests SPK3 (#393).

## 4.43 - 2026-12-22

### Fixed
- Fix installer repair detection for Everything installs.

## 4.42 - 2026-12-21

### Fixed
- Fix Flash installs to launch the normal client with Burn-only backends.

## 4.41 - 2026-12-21

### Fixed
- Flash installs now install the Python requirements from requirements.txt alongside the Burn trainer, instead of only the minimal Burn dependencies (#394).

## 4.40 - 2026-12-20

### Changed
- The installer now downloads Burn binaries from the rolling `burn-latest` prerelease instead of a client release, so new Burn builds can be published without a client release (#387).
- Burn: offload max-layout optimizer moments and show Vulkan GPU readings.
- Bump client to 4.40 and reuse the installed Burn binary.

## 4.39 - 2026-12-20

### New
- Added an experimental Rust Burn training backend with CUDA, ROCm, Vulkan and Metal support, exposed in the experimental GUI and left out of the default installation (#380).
- The installer now offers a Flash install backed by the Rust Burn trainer and a Full PyTorch install, and shows a separate screen to repair, reinstall or uninstall an existing installation. The interface is available in seven languages, error details can be copied, and DirectML is no longer offered (#381).
- The installer also has an install everything link that installs both the PyTorch and Rust Burn trainers for debugging all backends (#383).

### Changed
- With the update policy set to automatic, the client now installs a new version and restarts when it starts and while it sits idle, instead of only offering it. It still waits while a round trains, a result uploads or a repair runs (#372).
- The finish screen now has one Launch CrowdGPT button that opens both the PyTorch and Burn windows when everything is installed (#384).
- The normal client now lists the available Burn backends in its existing backend selector and runs the Rust trainer inside the same window, so Everything installs no longer open a second Burn window (#385).

### Fixed
- A refused update now says why, and Update now tells apart no newer version, a refusal and a failed download. Two updates, or an update and a repair, can no longer run at once and break an install. Without a window, a new version is shown when it appears, and a client too old for the coordinator updates or says how to (#372).
- The install commands now open the latest installer instead of the old one, and a failed Flash or Full install no longer breaks an existing installation's virtual environment (#383).
- Burn (Vulkan) stays selectable in the client backend selector even when CUDA or ROCm is available (#386).

## 4.38 - 2026-12-20

Internal changes only.

## 4.37 - 2026-12-20

### New
- `python client.py --repair` restores any file that differs from the signed release, keeping your copy as a `.bak`. When files on disk differ, the dashboard lists them and offers a Repair button, which stays off while a round trains (#256).
- Added dormant Crowd-v1.7 training support (looped hybrid Gated DeltaNet and GQA architecture, uint16 shards, 512-dim 2/3-gram Engram, and 65k preview tokeniser) gated by the coordinator's model version flag so Crowd-v1.6 runs remain unchanged (#366).

### Changed
- The client is now a small `client.py` plus a folder of modules, which it downloads and checks against the signed release the first time it updates. While it does, a screen shows each step. Updates and installs now come from the `release` branch (#256).

### Fixed
- The logo no longer shows a light line between the blue and the green (#375).

## 4.36 - 2026-12-20

### New
- On Linux there is now an installer in a single file. It downloads the program and sets up everything it needs, without Python or Git.

### Fixed
- The part of the model trained in the computer's memory now comes out the same on Intel and AMD processors, and updating it is faster (#367).

### Security
- Loading the tokenizer can no longer run code from an online repository (#368).

## 4.35 - 2026-12-19

### New
- The Overview page shows the model's loss in a chart, for all time or for the task you are training now.
- Settings has a button that opens the install folder, and an option that brings back the Next model update grid, which no longer shows by default.

### Changed
- The client now reports measured bf16 and fp32 training speeds separately alongside the combined throughput figure (#354).
- When the computer looks short of memory for a task, the program warns and carries on instead of dropping the task.

### Fixed
- The program's window no longer uses more and more memory while it stays open.
- On Windows, the old window closes when the program restarts after an update, instead of staying open next to the new one.

## 4.34 - 2026-12-19

The same program as 4.33 with a new version number. The memory fix announced with it arrived in 4.35.

## 4.33 - 2026-12-18

### New
- On Windows, the installer adds the `crowdgpt` and `crowdgpt-uninstall` commands, so the program can be started from a new terminal, as on Linux and macOS (#340).

### Changed
- On Macs with an M-series Max or Ultra chip, training now uses attention kernels ported from Apple's MLX, about 11% faster on an M1 Max. Other Macs keep the previous kernel and can try the new one with `CROWDGPT_ATTN=mlx_metal` (#336).
- On AMD RDNA1 and RDNA2 cards (`gfx10xx`) under ROCm, training now runs in fp32, because these cards only emulate bf16. On a PRO V620 this made training about five times faster. `CROWDGPT_AUTOCAST=bf16` keeps the previous behaviour (#338).
- On AMD cards with the `gfx1030` chip under ROCm, such as the RX 6800, RX 6900 XT and PRO V620, attention now uses CrowdGPT's chunked kernel instead of PyTorch's slow fallback, about 15% faster on a PRO V620. Other RDNA2 cards can opt in with `CROWDGPT_ROCM_SDPA=0` (#339).
- On Windows with DirectML, the client now reports the name of the graphics card instead of `DIRECTML`, so the network page can group AMD cards by family (#341).

### Fixed
- When the graphics card runs out of memory and the program falls back to the processor, it first checks that the model fits in the computer's memory. A setup that would not fit is refused before training starts (#281).
- Computers with an AMD graphics chip that the installed PyTorch has no code for, such as the Vega graphics in a Ryzen 7 5700G, no longer crash. The program moves on to the next option, usually the processor, and the log says why. `--doctor` shows such a chip as a failed check instead of crashing (#331).
- Uploading a finished task over a slow connection no longer fails halfway. The upload only gives up when nothing has moved for several minutes, so slower home connections can deliver their results again (#332).
- `crowdgpt-uninstall --keep-data` now keeps `logs/` as well as `checkpoints/` and the client state, and on Windows it no longer deletes the whole install folder. The kept `crowdgpt-uninstall` command and Settings entry stay available for a later second run, and uninstalling from the command prompt no longer ends with a batch file error (#351).
- Starting the web interface with `--web-autostart` now shows live graphics card memory in the side bar instead of leaving the backend set to auto (#352).
- On AMD Radeon RX 7900 / PRO W7800 (`gfx1100`) cards under ROCm, CrowdGPT now uses rocBLAS by default to avoid a severe fp32 slowdown in hipBLASLt. Set `CROWDGPT_ROCM_BLAS=default` to keep PyTorch's default (#353).

## 4.31 - 2026-12-16

### New
- On the Overview, the daily and weekly leaderboard shows each person's average tokens a second and a line for everyone, and the network part gives the date the model would reach 100 billion tokens at the pace of the last 7 days (#323).
- The graphics card box in the side bar shows memory on AMD, Intel and Apple too, and the temperature where the system gives it (#321).

### Fixed
- After you press Stop, the Cross-check step finishes instead of waiting for your pool forever (#319).

## 4.30 - 2026-12-14

### Changed
- The window has the new logo and colours (#316).

## 4.29 - 2026-12-14

### New
- If training pauses because free memory is low, the list on the Overview page says why (#314).
- You can press Stop while the program waits for the server (#308).

### Fixed
- On Windows, the window no longer freezes at some starts (#313).
- Training doesn't pause any more when free memory drops for a moment (#315).
- Choosing Update automatically no longer starts training by itself (#298).
- `--no-tokenizer` also works when you start from the window (#312).

## 4.28 - 2026-12-13

### Changed
- The notice about a new version also appears while the window is open and not training (#297).

### Fixed
- Updates now arrive even when the program trains without a break. It waits for the upload in progress, then updates (#293).
- On Windows, a hidden check no longer opens a console window every few seconds (#291).
- The installer copes with a damaged download cache (#296) and no longer shows a needless error on Linux (#294).

## 4.27 - 2026-12-13

### New
- You can choose several graphics cards in the window (#290).
- Your username is at the top of the side menu (#285).

### Fixed
- The Overview page repairs itself when one of its files is missing or old (#288).

## 4.26 - 2026-12-13

### Fixed
- The Overview page fits in smaller windows (#279).

## 4.25 - 2026-12-13

### New
- A new Overview page with the task in progress, your last 12 hours, the network and the leaderboard (#268).
- Stop after current task (#266).
- A mode for NVIDIA cards with 2 GB of memory (#253).

### Changed
- Faster on Apple computers (#245) and when memory is tight (#243).

### Fixed
- A finished task is no longer lost when the server is briefly away (#270, #272, #273).
- AMD cards on Linux receive updates like the others (#257).

### Security
- The model is only accepted from Hugging Face's own address (#275).

## 4.24 - 2026-12-10

This is the oldest version the server still accepts.

### Changed
- Smaller uploads for the lookup table (#261).

## 4.23 - 2026-12-07

### Changed
- The model blocks that stay on the graphics card are compiled on every kind of device, with no setting needed, which makes training faster (#240).
- When the server asks for it, the learning rate rises gradually over the first steps of a task, so a fresh pool starts more steadily (#241, #242).
- Training uses a higher learning rate.

## 4.22 - 2026-12-07

### New
- Laptops with a 2 GB GeForce MX250 can train, with a low-memory mode written for that card. Its extra files arrive with the signed update (#237, #239).

### Changed
- The program follows the learning rate the server sets for each pool (#238).

## 4.21 - 2026-12-06

### Changed
- The program downloads and trains the Crowd-v1.6 model.

## 4.20 - 2026-12-06

### Changed
- The loss head chooses its own memory setting instead of following the model blocks, so the speed-up from 4.18 applies on more computers (#233).

### Fixed
- The engram optimizer no longer reserves more memory than the table has rows, and a resumed task puts its state on the right device (#234).

## 4.19 - 2026-12-06

### New
- The installer adds an uninstaller on Windows, Linux and macOS. It can keep your data with `--keep-data` (#231, #232).

### Changed
- Training needs much less memory. The engram optimizer keeps state only for the rows a task touches, about 2.4 GB less per task, and the 32 torch compile workers are gone.
- Memory the program frees goes back to the system on Windows too, not only on Linux.

## 4.18 - 2026-12-06

### New
- A Stop after current task button, or the x key in the terminal dashboard, stops training once the current task has finished and uploaded. Pressing it again cancels.
- The Docker container keeps its own copy of the program up to date, and a Compose file runs the prebuilt ROCm images (#223).
- Prebuilt ROCm images are published for the RDNA2, RDNA3 and RDNA3.5 families (#228).
- With `--gpus`, one task can use several graphics cards by splitting its micro-batches between them (#230).

### Changed
- Remember me is ticked by default, so a restart no longer shows the sign-in page.
- When there is enough memory, the loss head is no longer recomputed during training, which is much faster on Macs (#225).
- On Macs, the largest step of the loss head runs in slices, which is several times faster (#226).

### Fixed
- The program no longer signs you out by itself. When the server refuses the session it waits and tries again, and only Logout signs you out.
- On Linux, a window that falls back to the sign-in page while you are signed in is noticed within about 12 seconds and the session is put back.

## 4.17 - 2026-12-05

### Fixed
- The startup check, the report to the server and training agree on whether bitsandbytes works.

## 4.16 - 2026-12-05

### Fixed
- Several training bugs that held back model quality are fixed, in the optimizer, in offloading, in gradient accumulation and in the outer momentum (#222).

## 4.15 - 2026-12-05

### Fixed
- Macs no longer crash on the embedding step, which used a number format their graphics chip does not have (#221).

## 4.14 - 2026-12-05

### Changed
- The error feedback of compressed uploads starts again from zero with each task.

## 4.13 - 2026-12-05

### Changed
- Each training step keeps only a tenth of the shift that every row of the embedding table receives, which had been growing the table for little gain. It started about six hours after the release, so everyone could update first, and `CROWDGPT_EMB_SHARED=1` turns it off.

## 4.12 - 2026-12-05

### New
- Docker images for the processor, CUDA and Intel XPU are published on GitHub, along with a signed ROCm image for each AMD family (#212, #219).

### Changed
- The tab icon is the hexagon without a letter (#214).
- A missing client.html is restored only from the signed release (#216).
- A change of graphics card or backend applies from the next round instead of stopping the current one (#217).
- The theme settings say which mode a custom theme applies to (#218).

### Fixed
- After a failed sign-in, the Sign in, Create account and Continue anonymously buttons no longer stay disabled until a restart, and dashboard errors show text instead of a translation key (#214).
- Changes from 4.10 that were lost in a merge are back, such as the cache cleanup that waits for the weights and the per-card cleanup with `--gpu` (#214).

## 4.11 - 2026-12-04

### Fixed
- The desktop window shows its text again. In 4.10 the page had a broken script block and every label was empty.

## 4.10 - 2026-12-04

### New
- The sign-in screen shows which coordinator you are connecting to (#194).
- Diagnostic logs are kept across runs, with a size limit (#200).
- The program tells the server how fast it trains, in tokens a second (#205).
- `--gpu N` runs one headless worker per graphics card from a single install (#210).

### Changed
- Training respects the memory limit of a container (#193).
- The dashboard respects updates that a launcher manages (#195).
- A new task no longer starts in the last minutes of a round, which are kept for uploads (#198).
- The tab icon is the CrowdGPT hexagon (#204).
- A cohort's data slice is read once per pass, sized to the task (#206).
- The memory planner can turn activation checkpointing off again when there is room, and says so in the log (#207).
- The 2-bit uploads use all four codes for the largest values (#208).

### Fixed
- A task's checkpoint is saved again when several optimizers are in use, so a restart can resume it (#181).
- "Downloading weights" is logged only when weights are actually downloaded (#190).
- `--doctor` looks at the saved session for the right coordinator and checks the install without writing to it (#191, #196).
- Upload errors that will not go away are reported instead of retried (#192).
- The cache is cleaned only when the weights are needed, never during an upload (#197).
- Dashboard actions that fail say so (#199).
- Closing the desktop window during an upload lets the upload finish first (#201).
- The theme, custom CSS and tab icon are remembered between runs (#202).
- The program never takes a training step with, or uploads, weights that contain NaN or infinite values (#209).
- On Linux, triton loads before the desktop window opens (#213).

## 4.9 - 2026-12-02

### Fixed
- A round is no longer lost to the upload compression, and the program says why the server refused an upload (#189).
- A round that ends during a download no longer counts as if you had pressed Stop (#189).
- The data slice moves on once it has been covered, instead of after a fixed 500 steps (#189).

## 4.8 - 2026-12-01

### Fixed
- The compression module for uploads comes with the signed update, so installs from before it existed no longer fail when the server asks for compressed uploads (#182).

## 4.7 - 2026-12-01

### New
- Uploads can use SparseLoCo, a 2-bit format that keeps the largest values of each block, which makes them much smaller (#177).

## 4.6 - 2026-12-01

### New
- The web page can be restyled with a pasted theme, and its tab icon can be an emoji or an image that shows training progress as a ring (#165).
- The server can choose the upload format for each task, and a format you set yourself still wins (#176).

### Fixed
- Windows shortcuts have a real icon and group with the program on the taskbar (#163).
- `CROWDGPT_SPARSE_FEEDBACK=0` turns error feedback off for compressed uploads, as it said it did (#172).

## 4.5 - 2026-11-29

### Fixed
- The program no longer signs you out for no reason.

## 4.4 - 2026-11-29

### New
- On first launch the program asks once how to handle updates, never, ask first or automatic, and installs nothing before you answer. `CROWDGPT_UPDATE_POLICY` overrides the choice.
- With `--web`, the program shows its page in a browser behind a token, also inside Docker (#156, #162).
- Optimizer offload keeps the Adam state in system memory on CUDA, so small cards keep more of the model on the graphics card (#161).

## 4.3 - 2026-11-27

### Fixed
- The Windows app no longer shows as not responding.

## 4.2 - 2026-11-27

### Fixed
- Clients on 3.9 can update again, because client.py and client.html are served with the line endings their signed hashes expect (#150).
- Cohort training moves through each data chunk instead of training on its first 10 MiB every time (#152).
- The installer works on Chinese, Japanese and Korean Windows, where it failed to read requirements.txt (#154).

## 4.1 - 2026-11-25

### Fixed
- The Windows app no longer stops responding at startup.
- The app icon shows correctly on Windows.

## 4.0 - 2026-11-25

### Changed
- The program tells the server the batch size you declared, and when running out of memory made it lower (#140).
- The ROCm Docker image picks its base image for your graphics card and builds bitsandbytes from source (#141).
- Uploads carry the program's version, and a missing data chunk is explained in the log (#145).
- The Docker image pins torch when it is built (#148).

### Fixed
- `--paradigm dust` no longer crashes every round, and MOSAIC no longer takes two optimizer steps at once (#143).
- Mac training stays inside the memory the machine really has, instead of making macOS swap or stop the program (#144).
- Two downloads of the same file no longer race each other (#145).
- The Mac installer no longer installs a processor-only setup by accident under Rosetta, and the first-run checks work (#146).
- A computer whose loss head runs on the processor computes the same token embeddings as the rest of its pool (#147).

## 3.9 - 2026-11-22

### Fixed
- Graphics chips that share memory with the processor no longer have their memory budget cut twice (#139).

## 3.8 - 2026-11-22

### New
- The program warms up the graphics card before training and watches for stalls.

### Fixed
- The ROCm Docker setup uses a base image tag that exists (#138).

## 3.7 - 2026-11-21

No notes were kept for this version.

## 3.6 - 2026-11-21

The network moved to the Crowd-v1.5 model with this version.

### Changed
- The program trains the Crowd-v1.5 model, faster and with less graphics memory.
- The program uses the batch size the server sets for the pool, which needed a matching server (#129).

## 3.5 - 2026-11-15

### Changed
- The engram part of an upload holds only the rows that moved most, instead of always a tenth of the table, so uploads are smaller (#120).

### Fixed
- AMD processors with built-in graphics get a capped memory budget and the right attention for their chip, and the ROCm wheel index is fixed (#116).

## 3.4 - 2026-11-15

### New
- Auto-pause stops training when another app, such as a game or a render, starts using the graphics card, the processor or the memory. `CROWDGPT_ACTIVITY_PAUSE=0` turns it off.
- The program can move between several coordinators listed in `CROWDGPT_ORCHESTRATORS` when one does not answer (#108).
- An optional 1-bit upload format, set with `CROWDGPT_DELTA_CODEC` (#112).

### Changed
- ROCm tuning, with batch sizes that respect the memory, a real bitsandbytes self-test and a startup report of what the card can do (#91).

### Fixed
- Stop releases all the graphics memory.

## 3.3 - 2026-11-14

### New
- `--login` saves a session without the desktop app (#89).

### Changed
- Stalled weight downloads give up after two minutes (#77).
- Activation checkpointing is used only when memory is short, which saves about a third of the work on large cards (#80).
- Cohort placement is checked against the memory available before training starts (#85).
- The loss head stays on the graphics card instead of being offloaded when that is faster (#86).
- The weight prefetch waits for an upload to finish instead of competing with it.

### Fixed
- Background uploads survive Pause and Stop instead of throwing away a trained round (#76).
- Running out of memory in the loss no longer resets the optimizer (#78).
- The installers work better on every platform, and the headless installer no longer needs pywebview (#83, #87).
- Registration no longer sends a corrupted e-mail field (#104).
- The Hugging Face weight check no longer crashes after every download.
- The program no longer retrains a task whose result is still uploading.

## 3.2 - 2026-11-08

### Fixed
- The program stops when the coordinator refuses it, instead of retrying (#74).
- Stopping the headless program with a signal works as before again, and loss checks run one at a time (#75).

## 3.1 - 2026-11-08

### New
- Training continues while the previous result uploads, with at most one upload at a time.
- A Docker setup runs the program in a container (#73).

### Fixed
- `--register` works again (#72).

## 3.0 - 2026-11-07

On the server, weight decay was lowered and the learning rate raised with this version.

### New
- The headless program can create an account (#63).
- `--headless` shows a full-screen terminal dashboard (#64).
- `--doctor` checks the computer and the install and reports what is wrong (#65).

### Changed
- Engram training is more stable.
- Coordinator errors are shown instead of being retried in silence, and sign-in is safer (#68).
- Training needs less memory, and long runs hold up better (#69).

### Fixed
- On Windows, the window no longer fails with a recursion error, and the installer window starts (#59).
- The graphics memory estimate counts the activations that are kept, and the program can start without a window (#67).

## 2.9 - 2026-11-01

### Changed
- Weights are cached by their content, so a new upload of the same file is not downloaded again.

### Fixed
- The app icon is sharp at every size, on Windows and on Linux.

## 2.8 - 2026-10-31

### Fixed
- More fixes for the buttons in the window.

## 2.7 - 2026-10-31

### Changed
- The loss the program reports is smoothed.

### Fixed
- Intel graphics cards work again through the XPU backend.
- Random out-of-memory errors are fixed.

## 2.6 - 2026-10-30

### Fixed
- Honest clients are flagged much less often.

## 2.5 - 2026-10-30

### New
- Sign-in and registration have a Remember me box.

### Changed
- Signing in again after an update is clearer.

## 2.4 - 2026-10-29

No notes were kept for this version.

## 2.3 - 2026-10-29

### Fixed
- A missing import is added.

## 2.2 - 2026-10-29

### New
- The same account can train on several devices.

## 2.1 - 2026-10-29

### Fixed
- Bugs in the window's buttons are fixed.

## 2.0 - 2026-10-29

The server also got stricter checks and flags fewer honest clients.

### New
- You can choose which graphics card to train on.
- The program can switch between the 8-bit and the full-precision optimizer when the pool asks for it.

### Fixed
- The fallback that downloads weights from the coordinator retries again (#50).
- The program no longer retries building the model forever when it runs out of memory at batch size 1 (#52).

## 1.9 - 2026-10-28

### Fixed
- The program no longer freezes at startup on some computers.

## 1.8 - 2026-10-28

The server rolled back a broken model weight, seven steps, and its aggregation was fixed.

### Changed
- Engram training is on by default and wired into the model. `CROWDGPT_ENGRAM=0` turns it off.
- The program reports its precision and optimizer, so the server can match it with similar computers.
- On the processor, the batch size is capped at 2.
- checkpoints/ stays next to client.py instead of the folder the program was started from (#34).
- The program trains at the pool's batch size with offload instead of giving up the round (#42).

### Fixed
- The installers install bitsandbytes on NVIDIA, and install.sh installs QtPy with the Qt fallback (#37, #39).
- Training stops when the server says the task is gone, instead of finding out at upload time (#43).

## 1.7 - 2026-10-27

### Changed
- Training restarts by itself after an update.

### Security
- Updates are signed, and the program checks the signature against the keys it carries before it installs one.

## 1.6 - 2026-10-27

### Changed
- The program uses less memory, and the upload is streamed to disk instead of being built in memory (#30).

## 1.5 - 2026-10-27

### Fixed
- The training seed no longer overflows.

## 1.4 - 2026-10-27

### Fixed
- The coordinator fallback no longer crashes with a ValueError.
- A cohort round stops cleanly on a graphics error, so it is not taken for an outlier.

### Security
- Updates are checked against the SHA-256 hashes in version.txt before they are installed.

## 1.3 - 2026-10-27

### Changed
- The program takes part in cohorts, where every member of a pool trains on the same data with the same seed, steps and batch size, so the server can compare them.
- The program tells the server its backend, batch size, graphics memory and card when it asks for a task.

## 1.2 - 2026-10-27

### Changed
- The window lives in its own page, client.html, instead of inside client.py.

## 1.1 - 2026-10-26

### Changed
- Old cached files are removed to keep disk use down.
- ROCm support and memory handling are better, and install.sh detects the distribution's ROCm (#8, #9, #11, #18).

### Fixed
- gfx906 cards work on Linux.
- Bugs in the window are fixed.
- The DirectML requirements install pywebview (#19).

## 1 - 2026-10-12

### Changed
- Training needs less memory.
- The installer is better.

## 0.12 - 2026-10-12

### New
- A backend selector, and the chosen backend is remembered.

### Changed
- The tokenizer comes from Qwen3-0.6B.
- Errors are logged with more detail.

### Fixed
- DirectML fixes.

## 0.5 - 2026-10-04

### New
- The window shows a message of the day and estimates the time left.
- An improved desktop window.

### Changed
- The program talks to the server over HTTPS.
