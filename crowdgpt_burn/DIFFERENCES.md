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
- **No degrade ladder.** On running out of memory, client.py:
  - halves the batch;
  - moves the head to RAM;
  - offloads the optimizer;
  - or falls back to the CPU (`DegradeLadder`, `_cohort_predegrade`, `_optim_offload_ok`).

  crowdgpt-burn has a single placement (see model.rs). A panic during training fails the task, and running out of GPU memory is such a panic. So `oomDownscales` is always 0.
- **Batch size.** It is always the pool's `targetBatchSize`.
  - `declaredBatchSize` reports the same value: crowdgpt-burn has no local estimate like `recommend_batch_size`.
  - With a `targetBatchSize` of 0 (the server's per-client mode), training stops.
- **Delta files** go to `checkpoints/crowdgpt-burn/`. client.py deletes the `delta-*.gz` files in `checkpoints/` that are older than an hour, even one still being uploaded.
- **State folder.** `checkpoints` is the folder where the installer puts client.py:
  - `~/.local/share/crowdgpt` on Linux;
  - `~/Library/Application Support/CrowdGPT` on macOS;
  - `%LOCALAPPDATA%\CrowdGPT` on Windows.

  A client.py run from a git checkout keeps its own `checkpoints` folder next to it, and then the two clients don't share the weight cache.
- **Task fields** are read only as JSON numbers. client.py's `int()` and `float()` also accept numeric strings. The server sends numbers.
- **Logs** go to stderr, with different wording. Training progress comes as events (`task::Event`) for the interface.
- **No `torch.compile`.** client.py compiles the blocks by default (`X-Client-Compiled`). This only changes rounding.

## Same math, other last bits

- **Loss on the CPU.** On the real weights, torch's fp32 `log_softmax` over 151,669 entries is off by about 7e-5. crowdgpt-burn's value agrees with a 64-bit cross-entropy.
- **SPK2 ties.** When values tie in |value| at a chunk's top-m cut, crowdgpt-burn keeps the lowest offsets. numpy's `argpartition` picks a different way depending on the CPU (with AVX2 or without).
- **Engram rows.** Row masses are summed the way ATen's 8-lane CPU kernel sums them. A torch build with AVX-512 (16 lanes), or a GPU engram, can differ in the last bit, and so pick other rows at the cut.
- **Reported losses.** The loss of a micro-step is the fp32 mean over its tokens. client.py instead multiplies the fp32 `loss / accum` back up in Python floats. `loss`, `lastLoss` and `lossStd` can therefore differ in their last bits. The server only checks that `loss` lies in [1, 20].
- **Header.** serde_json writes it with a different key order and number spelling. The values are the same.

## Not ported yet

- **Protocol:**
  - login and `/auth/me`;
  - round status;
  - the task request with its `X-Client-*` headers;
  - the heartbeat;
  - weights from the coordinator when Hugging Face has none;
  - the upload, direct or chunked, and its retries;
  - the measured speed (`throughput.json`, `X-Client-Tokens-Per-Sec`);
  - the prefetch after an upload (`prefetch_latest_hf_weights`);
  - removal of stale delta files.
- **Interface:**
  - client.html in a webview;
  - model previews (`model_preview`);
  - download progress;
  - self-update.
- **Environment options.** Each one has client.py's default for now.
  - Training: `CROWDGPT_CLIENT_LR`, `CROWDGPT_CLIENT_ENGRAM_LR`, `CROWDGPT_CLIENT_GRAD_CLIP`, `CROWDGPT_EMB_SHARED`, `CROWDGPT_EMB_SHARED_AT` and `CROWDGPT_ENGRAM`. `bench` has `--no-engram`.
  - Delta: `CROWDGPT_DELTA_CODEC` with crowd_sparse's `CROWDGPT_SPARSE_*` options, `CROWDGPT_SPARSE_CONTAINER` (SK1), `CROWDGPT_ENGRAM_DELTA_MAX_FRAC` and `CROWDGPT_ENGRAM_DELTA_MASS`. `CROWDGPT_DILOCO_INNER` is only reported.
  - Weights: `CROWDGPT_PREFETCH`.
  - Mid-task checkpoints: `CROWDGPT_UNIT_CHECKPOINT_EVERY` (`UnitCheckpoint`), off by default.
- **Several GPUs:** `--gpu` workers and `CROWDGPT_GPUS`.
- **Weight cache housekeeping:**
  - the old `hf_weights/<revision>/` layout;
  - `*.bak` and `*.new` files next to client.py.

## Not on the roadmap yet

- **Activity pause.** It is on by default (`CROWDGPT_ACTIVITY_PAUSE*`): training pauses while the machine is busy with its CPU, RAM or VRAM.
- **Experimental paradigms.** `--paradigm` and `CROWDGPT_PARADIGM` select solo, relora, dust or mosaic; crowdgpt-burn always reports `"paradigm": "backprop"`.
