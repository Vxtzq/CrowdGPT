# Keep training inside a per-device memory budget

**Design proposal for CrowdGPT client · Review before implementation**

**Decision requested.** Start with a verifiable memory limit and correct recovery of interrupted gradient accumulation. Test partial activation checkpointing and task-specific attention selection independently behind opt-in controls. Review the CPU compression change on its own. Keep the coordinator in control of the numerical contract.

This patch contains a design, a [small data extract](training-evidence.json) and an [offline calculator](../scripts/replay_training_plan.py). It changes no running client, dependency, training default, signed release, protocol or server setting.

## What a contributor experienced

On one Windows RTX 4090, a BF16 task could run near 10,000 tokens/s. During a later FP32 assignment, a progress display showed 230 tokens/s at step 12 and 162 at step 13. The card was using roughly 21.6 of 22.5 GiB visible to the process, with heavy PCIe traffic. Those symptoms are consistent with memory pressure and possible paging. No OS residency trace established the cause.

The operator stopped the unfinished attempt. The coordinator reissued the same 207-step assignment. With a verified 18.50 GiB allocator limit and all 24 transformer blocks checkpointed in FP32, the rerun completed and uploaded at **3,713 tokens/s**. The early samples and the completed average cover different intervals. The restart discarded work and multiple settings changed. No speedup factor can be inferred from that comparison.

| Later completed assignment | Steps | Tokens/s | What the client observed |
|---|---:|---:|---|
| FP32 with full-precision AdamW state | 826 | 4,450 | Standard checkpoint plan under the cap |
| FP32 with 8-bit AdamW | 207 | 4,543 | Different chunk, all blocks checkpointed |
| BF16 with 8-bit AdamW | 303 | 9,793 | Activations kept in 21 blocks, last 3 checkpointed |

These are client-side observations under the same local ceiling. Upload success alone cannot establish cross-check acceptance, credit or learning quality. Separate assignments do not isolate the cost of precision. FP32 execution and FP32 optimizer state are independent choices. A limited GPU budget cannot guarantee any particular tokens/s while other applications use the card.

## What the current code does

Source review is pinned to [client revision e32c991](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/training/rounds.py). This review covers the Crowd-v1.6 path after the package split. The archived lab ran the earlier, single-file 4.31 client. The new Crowd-v1.7 path already has separate checkpoint controls and is outside the experiment. The lab client's LF-normalized `client.py` SHA-256 was `fe456437380de6575effa195fdd62c59bc15bcdfb39fadb676f982dc6f12e8bd`. Repeat the hardware tests on the eventual merge base.

| Decision | Existing mechanism | Proposed change |
|---|---|---|
| Task math | [Resolve the coordinator's precision and optimizer before placement](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/training/rounds.py#L106-L155) | Carry that resolved context through probes, placement, execution and diagnostics. Never override it locally. |
| Device memory | [Allocator fraction and free-memory budget](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/device/vram_budget.py#L12-L73) | Reconcile preflight, current availability, user ceiling and allocator ceiling on the actual device before loading a task. |
| Recompute | [Base estimate and two independent checkpoint switches](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/device/memory_estimate.py#L39-L102) | Use bounded partial recomputation only on a validated resident path. Preserve the head decision. |
| Attention | [Device-only cache, search order and probes](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/model/kernel_select.py#L15-L175) and [model construction](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/training/model_build.py#L9-L32) | Probe using the assigned dtype. Key selection and lookup by the execution context. |
| Recovery | [Step-level OOM ladder](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/training/trainstep.py#L11-L54) | Move responsibility for lost gradients to the enclosing accumulation loop before testing tighter limits. |
| Rate report | [Per-precision and legacy throughput headers](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/transfer/client_headers.py#L75-L86) | Show the live assignment rate separately from the scheduler estimate. The client already reports FP32 and BF16 estimates individually. Keep header semantics. |

### Why a modest budget change matters

At batch 2, sequence 2,048 and 8-bit AdamW the pinned estimator gives a base of **7.876317 GiB** and **0.3984375 GiB** of extra working memory per block. The all-or-none block rule skips recomputation only above `base + 1.25 × 23 × 0.3984375 = 19.331395 GiB`. A budget of 19.50 GiB clears that cutoff. A refresh to 18.52 GiB causes all 24 blocks to recompute. This calculation excludes the separate decision to checkpoint the loss head. It is an estimate and can miss transient peaks.

In one live sequence a 19.50 GiB BF16 assignment ran at 10,519 tokens/s. Two later tasks at 18.52 GiB ran at 9,179 and 8,362. The threshold explains the change in plan. Only the paired experiment below measures the performance effect on matched work.

## Measurements and their limits

One Windows desktop, RTX 4090 with 22.49 GiB visible, Ryzen 7 5800X3D, Python 3.11, PyTorch 2.6.0+cu124, eager CUDA. The training comparisons used 8-bit AdamW, CPU Engram, 2 × 2,048 tokens per microbatch, 8 microbatches per update, peak learning rate 0.0001 and 10 warmup updates. Training rates count 32,768 tokens per completed update over timed training, excluding separate holdout evaluations, matchmaking, downloads, encoding and upload.

### A. Paired partial-checkpoint trial

Both sides used `sdpa_expanded` at a planning budget of 18.52 GiB before the later hard-cap change. Each side ran five updates on matching data, then evaluated 65,536 holdout tokens. The candidate saves activations for the first 21 blocks and recomputes the last three. The reference recomputes all blocks.

| Pair | Reference tokens/s | Candidate tokens/s | Reference loss | Candidate loss |
|---|---:|---:|---:|---:|
| 1 | 7,786 | 8,817 | 4.480091 | 4.480279 |
| 2 | 7,855 | 8,763 | 4.466678 | 4.466162 |

Dividing total tokens by combined time gives **7,821 → 8,790 tokens/s (+12.39%)**. The largest absolute final loss difference was 0.000516. Both candidate runs peaked at 15.45 GiB allocated and 17.96 GiB reserved. Two short pairs warrant replication. They do not establish long-run convergence, cross-device agreement or the benefit of the cap itself.

### B. Attention selection and recovery

| Assigned precision | Updates per run | Default SDPA | Expanded SDPA | Peak allocated GiB, default → expanded |
|---|---:|---:|---:|---:|
| BF16 | 12 | 4,290 tokens/s | 11,694 tokens/s | 21.30 → 16.18 |
| FP32 | 4 | 3,499 tokens/s | 5,995 tokens/s | 20.93 → 18.93 |

Both default runs encountered an OOM on the first microbatch and retried with block and loss checkpoints enabled. Neither expanded run did. This measures the combined paths, including recovery. The initial FP32 expanded run peaked above the later 18.50 GiB ceiling. A kernel-only claim would require fixed checkpoint flags and no OOM on either side.

The BF16 holdout loss difference was +0.000285. Dense update cosine was 0.999329, while full decoded SPK2 base-update cosine was 0.968155 and relative L2 was 0.252384, excluding the separately encoded Engram component. Changing math paths can change sparse selections. Compare full submitted updates against repeat-run noise and the server verifier before expanding eligibility. A short loss comparison cannot certify equivalence.

### C. Separate cap smoke tests

With previews on, each four-update lab run processed 131,072 tokens under the verified 18.50 GiB allocator ceiling. FP32 with all blocks checkpointed achieved 3,849 tokens/s with 11.65 GiB peak reserved. BF16 with 21 retained blocks achieved 8,755 with 17.96 GiB peak reserved. Neither logged an OOM. The harness initially requested 19.50 GiB. The recorded read-back after applying the local policy is the effective limit. These two runs exercise different precision modes and lack a matched control at the previous limit.

## Proposed implementation sequence

### 1. Make an accumulation window recoverable

**Prioritize this even if every speed experiment is declined.** On a single-device training path an OOM can clear parameter gradients, including earlier successful microbatches. The inner loop can return a successful retry of just the failing microbatch. The [outer accounting loop](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/training/rounds.py#L281-L346) may still count the earlier samples. A lower allocator ceiling can make that path more frequent.

A controlled one-off error after a partial backward on microbatch 5 of 8 exercised this failure on the lab snapshot. It simulated a successful reduction in memory pressure without changing the math. The relative L2 difference of the **accumulated gradients before the optimizer step**, across 268 tensors including sparse rows, was 0.548360 for a single-microbatch retry. Two clean repeats gave 0.003523 and 0.003528. Replaying the window gave 0.003526. All reported eight batches. The replay experiment did extra backward work and did not test an OOM during optimizer mutation.

1. At window start, keep the original divisor, data cursor or bounded CPU batch references, preview schedule, training flags, RNG state as needed and starting counters. Do not copy the model or optimizer merely to support retries.
2. On a recoverable forward or backward OOM, clear every gradient, reset any partial-retention mask, take one existing downgrade and signal the owner of the window. Preserve the assigned data order and math. Free abandoned graph references before retry.
3. Reconstruct the whole window from its original first sample. Keep elapsed wall time including retries. Publish tokens, losses, effective microsteps, learning-rate progression, update checkpoints and previews once. Preserve the existing partial-final-window scaling.
4. Bound retries by the downgrade ladder and time available. If sample identity cannot be guaranteed, the process was interrupted, or an optimizer may already have mutated state, use the established safe abort path. Never upload an incomplete update as successful. Cover calibration and multi-device paths separately before reusing this code there.

### 2. Plan once per task and verify the allocator ceiling

Keep the existing preflight. After resolving the real device, precision and optimizer, compute a fresh limit on **that device**, before allocating the model or probing a new kernel. Express the calculation in bytes and round down only at the API boundary. For a single discrete CUDA device, the proposed calculation is

```text
available = min(visible_total, driver_free + this_process_reserved) - safety - allocator_reserve
limit     = min(available, auto_budget, existing_hard_limit, optional_user_max, optional_pilot_max)
fraction  = limit / visible_total
```

Omit unset maxima. Preserve explicit smaller user limits and documented option semantics. Reject nonfinite readings and nonpositive budgets. If already-reserved bytes exceed the candidate, release unused task resources at a safe boundary, remeasure once and defer the assignment if still infeasible. A small positive limit still has to pass minimum placement and deadline checks. Do not raise it to fit a model. Use a separate immutable baseline so transient pressure cannot ratchet the next task's profile down indefinitely.

Apply the fraction before placement and read it back where supported. Confirm the active limit within API rounding and feed that same limit to the planner. If a requested hard maximum cannot be verified, report why and avoid starting under an unverified promise. For an unsupported optional speed experiment, stay on the existing supported path. Keep disabled mode identical to the current release.

The [PyTorch fraction API](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.set_per_process_memory_fraction.html) bounds the caching allocator. Driver allocations, libraries, display use and changes by other applications can still affect residency. The reserved term includes this process's cached allocations. Never add allocated bytes on top of reserved. After placement, a conservative second check can instead count only the model's already resident, unique parameter bytes plus current free memory, subtract the same margins once and clamp by the original limit. Count tied storage once. Do not add the reserved term a second time.

**Worked local example.** With 21.00 GiB free, no prior reservations, a 1.00 GiB safety allowance, 0.50 GiB allocator reserve and 18.50 GiB opt-in maximum, the result is 18.50 GiB. With 17.00 GiB free it falls to 15.50 GiB. A user maximum of 12.00 GiB wins over either. The existing user override should remain the maximum even if automatic settings are recomputed. The local launcher used a device-specific ceiling and a verified read-back. A portable implementation must rederive available capacity per device. A universal 18.50 GiB default would be unsafe on smaller cards and waste capacity on larger ones.

Record a local reason at task start and sample memory only at existing safe boundaries. Example fields are assigned precision, optimizer, attention choice, planning budget, verified cap, peak allocated and reserved, checkpointed blocks, head policy, OOM count and completed tokens/s. Keep user and task identifiers out of aggregate reports. Distinguish transient startup from steady state. Sustained slowing plus low headroom can trigger a warning and a safer next plan. A single slow step must never automatically kill, restart or silently resize an assigned cohort.

### 3. Replace the block-level cliff on validated configurations

Use an optional per-model retained-block count. Preserve `None` for today's path, `0` for checkpointing every block and `k` for skipping recomputation on the first `k` eligible blocks. In [`run_blocks`](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/model/block_runner.py#L8-L26), use the absolute block index, honor callers that disable checkpointing, keep streamed blocks unchanged and exclude partial training paradigms. Keep the independent loss-head switch intact.

The measured Crowd-v1.6 profile applies only to a fully resident, single discrete CUDA card, eager execution, host Engram, GPU head, no optimizer offload, native BF16 availability, 8-bit optimizer, expanded SDPA, 24 blocks, 2 × 2,048 and the validated software stack. Exclude hand-tuned placement, a checkpointed loss head, compiled blocks, MTP, alternate training paradigms and previous OOMs from the accelerated path. For this profile the lab used

```text
B = min(verified_limit, post_placement_usable)
P = checkpoint_extra_bytes(batch, length) / (layers - 1)
k = clamp(floor((B - estimated_base) / (1.25 × P)), 0, layers - 3)
```

For assigned BF16, apply only when stock would checkpoint every block and both available budgets reach 18.0 GiB. The formula keeps 21 blocks at 18.43 GiB and 20 at 18.05. Below 18.0 stay with stock. For assigned FP32 on this specific profile, checkpoint every block up front. On an OOM disable the partial plan before any retry. A change in optimizer, batch, length, placement or model invalidates the calculation. For a future generalization, reserve the projected joint peak for the head, optimizer initialization, preview and candidate kernel before assigning spare bytes to blocks. Refit the model after any estimator change.

### 4. Select attention for the workload that will execute

The current build probes the backend's native autocast even when a cohort requires FP32. Automatic selection accepts the first passing candidate. A timed option already exists. Extend the current mechanism in two stages.

- First pass the resolved autocast to the selector and ensure lookup uses the same context. Scope decisions to device and backend, dtype, batch, sequence, head geometry and eager or compiled execution. Keep explicit `CROWDGPT_ATTN` overrides, legacy behavior and backend-specific fallbacks. Avoid globally replacing SDPA. Prefer task-local state over a mutable device-wide winner.
- Separately test bounded automatic timing for eligible candidates. Preserve the existing output check against a reference, add finite gradient checks, warm up and time synchronized forward and backward at representative shapes. Check peak reserved and allocated bytes with the intended head and checkpoint plan. Discard unsafe candidates before comparing median times. Cache only successful measurements. Invalidate on OOM, model or environment changes and limit the search cost. Skip timing when remaining task time or memory is uncertain. Leave the existing order in place for ties.

Measure a complete optimizer window in an offline harness before enabling a winner. Report probe cost, first-step latency and amortized benefit on short tasks. A speed gain at batch one can disappear at the assigned batch.

### 5. Review the single-use SPK2 change independently

The [residual allocation and reset](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/transfer/sparse_delta.py#L16-L48), [base encoder](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/transfer/sparse_delta.py#L129-L169) and [codec](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/transfer/spk2.py#L152-L225) support a narrowly scoped saving when the residual starts at zero, is written once and is discarded. Omit that buffer solely for a proven single-use encoding path. Preserve feedback for iterative callers, SK1, the decoder and every wire field. Revisit this assumption if retries re-encode against prior residuals.

For a fixed trained base delta of 657,787,392 values at density 1/16, three paired CPU encodes had medians of **24.02 → 17.99 seconds**. All six 93,786,120-byte payloads had the same SHA-256. The removed host array used 1,315,574,784 bytes (1.225 GiB). The 25.1% reduction concerns base encoding time alone. It excludes Engram, network transfer and GPU training. This implementation belongs in a separately testable change.

## Fleet coverage and release gates

| Test population | Evidence needed before changing a default |
|---|---|
| Discrete CUDA 4–8 GiB, legacy or FP32-only | Tiny budgets, offload, streamed head and low-VRAM exceptions stay usable. No BF16 assumption, extra probes or increased batch. |
| Discrete CUDA 10–16 GiB | Cover smaller batches, full and 8-bit state, different head placement and concurrent desktop pressure. No partial mask outside a validated profile. |
| Discrete CUDA 20–24 GiB | Replicate on at least one other generation and a different driver. Repeat with both precision assignments and realistic mixed desktop load. |
| Discrete CUDA 32 GiB and up | Preserve a safe all-resident plan. Confirm an opt-in limit can be removed and no 4090-specific ceiling leaks across devices. |
| ROCm discrete and integrated, MPS, XPU, DirectML, CPU | Exercise native selectors and unified-memory policies unchanged. Explicitly distinguish emulated BF16. No CUDA-only allocator calls via a shared device type. |
| Multi-GPU, mixed cards, compiled execution and custom modes | Keep stock paths. Require per-device budgets, synchronized failure handling and their own verification before extending eligibility. |

### Reproduce the arithmetic now

From a trusted checkout with Python 3.11+, run

```sh
python -I -B scripts/replay_training_plan.py
```

The script reads the configuration and extracts the v1.6 estimate functions without importing the training app. It checks budget boundaries and recomputes rates, loss gaps and codec medians from the data extract. It does not generate new training measurements. `training-evidence.json` uses seconds and token counts, binary GiB for peaks, and two checkpoint flags in block-then-head order. In `partial_checkpoint_pairs` the reference is `old` and the candidate is `new`. The peaks describe the candidate. No original weights, sample data or live account records are bundled.

### Verification for a future implementation

1. **Regression tests.** Freeze off-mode outputs. Mock free/reserved changes, invalid measurements, a smaller manual cap, a failed read-back and transitions across FP32, BF16 and FP32 again on one device. Assert correct lookup and no stale mask. Check exactly which block indices execute on the recompute path, including sliced calls and a disabled head checkpoint.
2. **Numerical tests.** Inject faults on the first, middle and final microbatch, in forward and partway through backward, with sparse and dense parameters. Include repeated failures, shortened final windows, cancellation and an optimizer failure. Compare gradients, parameters, moments, LR, data order, counters and full decoded deltas to clean repeats. Refuse a partial upload. Exercise the real verifier with paired submissions in staging.
3. **Performance tests.** Lock weights, data order, optimizer, warmup, attention, batch, precision, preview and placement. Change one variable per comparison. Alternate order, include at least five paired repeats per supported profile, then run full-length assignments under stable and changing pressure. Include failed and restarted work in wall time. Report medians, individual pairs, tail step latency, peak memory, paging evidence, OOMs, loss and accepted tokens per wall-clock hour. Compare a no-OOM fixed-checkpoint kernel trial separately from fallback behavior.
4. **Suggested gates.** First merge diagnostics and recovery with the experiment disabled. Require exact sample accounting, no new verifier failures and byte equality for the single-pass codec. For a speed feature, seek at least 5% median end-to-end improvement on its intended profile with no material increase in aborts or tail latency. Treat this as a proposed review criterion. The current short runs do not meet the fleet evidence requirement.
5. **Rollback.** Disable each policy independently for new tasks. Invalidate experimental selections and return to standard planning on the next safe build. Retain any explicit smaller memory ceiling. Keep in-flight assignments and the data contract intact. Use the project's normal release signing process for runtime changes.

### Coordinate with existing work

Review [#274 on VRAM estimation](https://github.com/Vxtzq/CrowdGPT/pull/274) before redefining the shared estimate and rerun the cutoff example if the base changes. Check [#259 on slow task handling](https://github.com/Vxtzq/CrowdGPT/pull/259) before adding any time-based response. Keep [ROCm BF16 capability](https://github.com/Vxtzq/CrowdGPT/pull/338) and [RDNA2 attention work](https://github.com/Vxtzq/CrowdGPT/pull/339) independent of this CUDA pilot. The server can investigate compatible-pair preference separately. Neither proposal requires a coordinated protocol rollout.
