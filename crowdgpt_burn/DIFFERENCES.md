# crowdgpt-burn and client.py

crowdgpt-burn replaces client.py. It matches client.py wherever results depend on it:
- the training math;
- the order of the text;
- every value the server reads or checks.

This file lists where it differs:
- by design;
- in the last bits of a number;
- because a part is not ported yet.

Names in `code` are client.py's.

## By design

- **fp32 only.** There is no bf16 autocast and no AdamW8bit.
  - A pool task that asks for bf16 (`targetAutocast`) is skipped.
  - One that asks for AdamW8bit stops training, as `CohortAbort` does on a backend without it.
- **Pool tasks only.** A task without complete `crossCheck` targets is skipped.
  - client.py trains such a task in its non-cohort mode, but the server discards a delta from outside a pool.
  - So there is no calibration phase either, and no move to further slices (`ds.advance`).
- **No NGD1.** When the server asks for `ngd1`, the delta is dense. The server refuses NGD1 with a 400.
- **No degrade ladder.** crowdgpt-burn places the model as client.py does before training (`_plan_placement`, `_cohort_predegrade`). On running out of memory during training, client.py then:
  - halves the batch;
  - moves the head to RAM;
  - offloads the optimizer;
  - or falls back to the CPU (`DegradeLadder`).

  In crowdgpt-burn running out of GPU memory is a panic, and a panic during training stops training (exit code 6), as it would come back every round. So `oomDownscales` is always 0.
- **Batch size.** It is always the pool's `targetBatchSize`. With a `targetBatchSize` of 0 (the server's per-client mode), training stops.
- **Backend.** `X-Client-Backend` is `BURN-` and Burn's runtime: `BURN-VULKAN` or `BURN-CPU`. client.py's names are PyTorch's runtimes (`CUDA`, `ROCM`, `MPS`, ...). The coordinator pools only clients with the same backend, so crowdgpt-burn trains alongside other crowdgpt-burn clients on the same runtime.
- **Version.** `X-Client-Version` is 4.24, the client.py release whose protocol crowdgpt-burn speaks.
- **GPU memory** is measured through Vulkan, the API Burn trains through: the device-local heap, and what `VK_EXT_memory_budget` leaves this process of it. client.py asks CUDA or ROCm. The margins and the share of RAM an integrated GPU may take are client.py's, and so is `--vram-gb`, which only lowers the figure.
- **GPU name.** `X-Client-Gpu-Name` is the adapter's name from wgpu, which can differ from torch's. `X-Client-Compute-Cap` is empty, as client.py sends it off CUDA.
- **Own state.** The saved session (`auth_token.json`), the install's id (`device_id.json`) and the measured speed (`throughput.json`) are crowdgpt-burn's own, in `checkpoints/crowdgpt-burn/`. To the coordinator it is another device, and the two clients' speeds don't mix.
- **Delta files** go to `checkpoints/crowdgpt-burn/` too. client.py deletes the `delta-*.gz` files in `checkpoints/` that are older than an hour, even one crowdgpt-burn is still uploading. crowdgpt-burn removes its own the same way.
- **Signing in.** `crowdgpt-burn login` and `crowdgpt-burn register` are commands, not client.py's `--login` and `--register` options; like them they save the session and ask for a password that isn't given. `crowdgpt-burn run` takes `--user` with `--password` (or `CROWDGPT_PASSWORD`), `--token` (or `CROWDGPT_TOKEN`), the saved session, or `--anon`. It never asks for a password.
- **Between rounds** the wait doubles after each failed round, from 10 s to 5 min, as client.html's loop does. `client.py --headless` always waits 10 s.
- **Stopping.** At the first Ctrl+C or SIGTERM every wait and download ends; some of client.py's retries sleep through it. As in client.py, an upload gets 15 s more. The dashboard's s, which stops and starts training, ends them the same way.
- **Upload timeouts.** Every upload request may wait 900 s for the server. client.py waits 60 s for `/fl/submit/init`, 300 s for a chunk, 600 s for a direct upload and 900 s for `/fl/submit/finalize`.
- **State folder.** `checkpoints` is the folder where the installer puts client.py:
  - `~/.local/share/crowdgpt` on Linux;
  - `~/Library/Application Support/CrowdGPT` on macOS;
  - `%LOCALAPPDATA%\CrowdGPT` on Windows.

  A client.py run from a git checkout keeps its own `checkpoints` folder next to it, and then the two clients don't share the weight cache.
- **Server fields** are read only as JSON numbers: the task's and the round status's. client.py's `int()` and `float()` also accept numeric strings. The server sends numbers.
- **Logs** are lines like client.py's (`12:00:00 [INFO] ...`, and `[status]`, `[train]` and `[progress]` without the dashboard), with different wording. Only crowdgpt-burn's own lines show, not its libraries'. A server's reason that is not a string is shown as JSON, not as Python's `str` of it.
- **Terminal dashboard.**
  - It has no "Model predictions" panel, as previews are not ported: Activity takes the whole right column.
  - It opens once the session and the device are ready. An error before that is a plain line.
  - When it closes after a refusal or a task this client can't train, the reason is printed again. client.py prints a fixed message per exit code.
  - The terminal's raw mode makes Ctrl+C a key, which does what the signal does. q counts as the first Ctrl+C: another quits at once. In client.py two more Ctrl+C are needed after q.
- **No `torch.compile`.** client.py compiles the blocks by default (`X-Client-Compiled`). This only changes rounding.

## Same math, other last bits

- **Attention.** Its backward is written by hand, as FlashAttention's is: it recomputes the attention weights a block of query positions at a time (`--attn-chunk`) rather than keeping them, as torch's fused attention does. Its sums run in another order.
- **Loss on the CPU.** On the real weights, torch's fp32 `log_softmax` over 151,669 entries is off by about 7e-5. crowdgpt-burn's value agrees with a 64-bit cross-entropy.
- **SPK2 ties.** When values tie in |value| at a chunk's top-m cut, crowdgpt-burn keeps the lowest offsets. numpy's `argpartition` picks a different way depending on the CPU (with AVX2 or without).
- **Engram rows.** Row masses are summed the way ATen's 8-lane CPU kernel sums them. A torch build with AVX-512 (16 lanes), or a GPU engram, can differ in the last bit, and so pick other rows at the cut.
- **Reported losses.** The loss of a micro-step is the fp32 mean over its tokens. client.py instead multiplies the fp32 `loss / accum` back up in Python floats. `loss`, `lastLoss` and `lossStd` can therefore differ in their last bits. The server only checks that `loss` lies in [1, 20].
- **Header.** serde_json writes it with a different key order and number spelling. The values are the same.

## Not ported yet

- **The head-gradient copies in the VRAM estimate (#274).** client.py's `estimate_vram_bytes` now counts the tied head weight's gradient copies that autograd keeps live in a micro-step's backward (fp32 3 × vocab × dim × 4 bytes, bf16 4 × vocab × dim × 2), plus allocator fragmentation on ROCm. `placement.rs` keeps the previous formula, so its batch sizes can be larger: at a 12 GB budget with fp32 AdamW it picks 2 where client.py picks 1. Whether Burn on Vulkan keeps such copies has not been measured.
- **Interface:**
  - client.html in a webview;
  - signing in and registering there;
  - model previews (`model_preview`, `--no-tokenizer`);
  - self-update (`--no-update`);
  - the activity pause (`CROWDGPT_ACTIVITY_PAUSE*`): training pauses while the machine is busy with its CPU, RAM or VRAM.
- **GPU check before a task** (`_gpu_preflight`): on CUDA and ROCm, client.py waits while another program holds the GPU's memory (`CROWDGPT_MIN_FREE_VRAM_GB`).
- **Environment options.** Each one has client.py's default for now.
  - Training: `CROWDGPT_CLIENT_LR`, `CROWDGPT_CLIENT_ENGRAM_LR`, `CROWDGPT_CLIENT_GRAD_CLIP`, `CROWDGPT_EMB_SHARED`, `CROWDGPT_EMB_SHARED_AT` and `CROWDGPT_ENGRAM`. `bench` has `--no-engram`.
  - Delta: `CROWDGPT_DELTA_CODEC` with crowd_sparse's `CROWDGPT_SPARSE_*` options, `CROWDGPT_SPARSE_CONTAINER` (SK1), `CROWDGPT_ENGRAM_CODEC`, `CROWDGPT_ENGRAM_DELTA_MAX_FRAC` and `CROWDGPT_ENGRAM_DELTA_MASS`. `CROWDGPT_DILOCO_INNER` is only reported.
  - Weights: `CROWDGPT_PREFETCH`.
  - Coordinators: `CROWDGPT_ORCHESTRATORS`, further coordinators to move on to when one can't be reached. crowdgpt-burn already moves on, but knows only `--server`.
  - Mid-task checkpoints: `CROWDGPT_UNIT_CHECKPOINT_EVERY` (`UnitCheckpoint`), off by default.
- **Several GPUs:** `--gpu` workers and `CROWDGPT_GPUS`.
- **Apple GPUs.** client.py trains on MPS. crowdgpt-burn enables Burn's Metal runtime alongside Vulkan, so on macOS it trains on Metal, in bf16 by default (`CROWDGPT_BURN_DTYPE=fp32` to force fp32; master weights and AdamW moments stay fp32), and budgets the unified memory as `0.75 * RAM - 1 GB` (override with `CROWDGPT_UMA_VRAM_SHARE`, as in client.py).
- **AMD GPUs.** `--device rocm` runs Burn's HIP runtime (`BURN-ROCM`) and requires the system ROCm/HIP libraries; it is built alongside the other backends and chosen from the GUI when an AMD card is detected.
- **Other modes of client.py:** `--dry-run`, `--doctor` and `--debug`.
- **The log file** `logs/client.log` and its options (`CROWDGPT_LOG_FILE`, `CROWDGPT_LOG_LEVEL`, `CROWDGPT_LOG_MAX_BYTES`, `CROWDGPT_LOG_BACKUPS`).
- **Weight cache housekeeping:**
  - the old `hf_weights/<revision>/` layout;
  - `*.bak` and `*.new` files next to client.py.

## Not on the roadmap yet

- **Other modes of client.py:** `--web` and the per-round timings (`TimingRecorder`).
- **Experimental paradigms.** `--paradigm` and `CROWDGPT_PARADIGM` select solo, relora, dust or mosaic; crowdgpt-burn always reports `"paradigm": "backprop"`.
