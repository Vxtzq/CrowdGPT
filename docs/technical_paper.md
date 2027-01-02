# CrowdGPT, a technical description

*Client 4.70 and server 3.50, 31 December 2026, for the Crowd-v1.7 run. Every number in this document can be traced to `client.py` and the `crowdgpt/client/` package, or to `src/crowdgpt_server/` in the server repository, at those versions. Where a value is a server default that an operator can change, the text says so. The figures in Section 10 come from the earlier Crowd-v1.6 run and are rebuilt from public data by the scripts in [`docs/paper/`](paper/).*

CrowdGPT pretrains one language model on graphics cards lent by volunteers. A coordinator splits the work into short tasks, gives most of them to two machines, keeps the result only when the two agree, and folds it into a single shared checkpoint without waiting for the rest of the network. The model now in training is Crowd-v1.7, a network of 661 million parameters that mixes attention with Gated DeltaNet layers and runs its middle section twice, plus a hashed n-gram table of 0.35 billion parameters. This document describes how the system works in the code as it stands, including the parts that are weak, so that anyone can check it against the source. The previous version described Crowd-v1.6, and Section 12 lists what changed.

## 1. What CrowdGPT is

Contributors run a client (`client.py`, with a local web interface in `client.html`) on their own computer. A central coordinator (`src/crowdgpt_server/server.py`, a FastAPI application) hands out tasks, receives the weight changes they produce, checks them, merges them into the global model and publishes the result on Hugging Face. The training text is served from Hugging Face too, as pre-tokenized shards that clients download directly.

The system is federated in the plain sense of the word. It is not peer-to-peer and it is not trustless. Every participant trusts the coordinator to merge honestly, and Section 9 spells out what follows from that. The closest relatives in the literature are DiLoCo [1] and its asynchronous variants [2], from which CrowdGPT takes its outer optimizer, and SparseLoCo [3], from which it takes the way deltas are compressed. Section 13 places it among them.

| Item | Where |
|---|---|
| Client, website and release manifest | [`Vxtzq/CrowdGPT`](https://github.com/Vxtzq/CrowdGPT) |
| Coordinator | [`Vxtzq/CrowdGPT-Server`](https://github.com/Vxtzq/CrowdGPT-Server), running at `server.crowdgpt.net` |
| Model weights | Hugging Face `CrowdGPT/Crowd-v1.7` (`model_bf16.safetensors`, `engram_bf16.safetensors`) |
| Training text | Hugging Face dataset `CrowdGPT/CrowdGPT-v2-600B` |

The server still knows the old model. Setting `CROWDGPT_MODEL_VERSION=v1.6` brings back the Crowd-v1.6 configuration, its weights in `Vxtzq/Crowd-v1.6` and its dataset `Vxtzq/CrowdGPT`. The two runs keep their checkpoints and training state in separate directories.

## 2. The model

The network is the one the code calls CrowdV17 (`crowdgpt/client/model/crowd_v17.py`). The coordinator serves its configuration in every task, from `MODEL_PRESETS["v1.7"]` in `server.py`. It has 20 physical blocks, arranged as 6 entry blocks, 8 core blocks and 6 exit blocks. The core runs twice, so each token passes through 28 blocks while only 20 blocks of weights exist.

| Property | Value |
|---|---|
| Vocabulary | 65,536 byte-level tokens |
| Width $d$ | 1536 |
| Blocks | 6 entry, 8 core run twice, 6 exit, so 28 in effect, pre-norm with RMSNorm |
| Sequence mixing | full attention in every entry and exit block and in every fourth core block, Gated DeltaNet in the other six core blocks |
| Attention | 16 query heads and 4 key/value heads of size 96, RMSNorm on queries and keys, rotary positions with base 50,000 |
| Feed-forward | SwiGLU with hidden size 4352 |
| Context | 4096 tokens (a training sample holds 4097, the input plus the shifted target) |
| Embeddings | tied between input and output |
| Parameters outside the engram table | 661,049,233 |
| Engram table | 683,593 rows of width 512, so 349,999,616 parameters |

Counted over the 28 blocks a token actually goes through, 16 are attention blocks and 12 are DeltaNet blocks. A Gated DeltaNet block keeps a 96 by 96 state per head and updates it with the gated delta rule. Queries and keys are L2-normalised, a per-head decay and a per-head write strength come from small projections of the input, and the output goes through a per-head RMSNorm and a SiLU gate. The client computes it in chunks of 64 tokens, either with the Triton kernel from fla-core or with a plain PyTorch version, and it tells the server which one it runs.

Three smaller pieces tie the blocks together. Every attention block after the first mixes its values with the values of the first block, with a learned weight. Before the second pass through the core, the hidden state is blended with what came out of the entry blocks and normalised, and each pass adds its own learned loop embedding. The core blocks also carry a learned scale per pass on their two norms, so the same weights can act differently on the first and the second pass.

The engram is a hashed table of bigram and trigram rows. For position $t$ the client looks up two rows,

```math
h_2 = \bigl(1\,000\,003\,x_t \oplus 2\,654\,435\,761\,x_{t-1}\bigr) \bmod 683\,593 ,
\qquad
h_3 = \bigl(1\,000\,003\,x_t \oplus 2\,654\,435\,761\,x_{t-1} \oplus 1\,597\,334\,677\,x_{t-2}\bigr) \bmod 683\,593 ,
```

with $\oplus$ the bitwise XOR and two zeros standing in before the first token. The two rows are averaged, normalised, projected from 512 to 1536 and multiplied by $\tanh(g)$, where $g$ is a learned gate that starts at zero, so the table starts switched off. The result is added to the hidden state after the second entry block and nowhere else. The name echoes DeepSeek's Engram [4], a richer design with several hash heads, n-gram orders and a learned gate. Here there is one hash for each of two orders, and the gate is a single number. Only the rows a batch touches receive gradient, so the table is trained with a sparse optimizer and its updates travel separately from the rest (Section 5.4).

The table is a lookup, not computation, and adding it to the parameter count overstates what the model can do. The part that costs FLOPs is the 661 million, and because the core runs twice, each token goes through the compute of 28 blocks, not 20. The 661 million include the multi-token prediction head of Section 5.1, which is only used in training.

## 3. Data

The training text is the pre-tokenized dataset `CrowdGPT/CrowdGPT-v2-600B`, stored on Hugging Face as chunk files of 16-bit token ids, which is enough for a 65,536-token vocabulary. The dataset is still growing, and by default the coordinator re-reads its list of chunks every 30 minutes. Clients fetch a chunk in 10 MB pieces and cut it into samples of 4097 tokens. The coordinator walks through the chunks in a shuffled order and assigns a chunk, a starting window and a seed to each task. Both members of a pool read exactly the same windows in the same order, which is what makes their results comparable at all.

The server can also mix in a second dataset. With `CROWDGPT_AUX_POOL_PROB` above zero, that share of pools is given a chunk from it instead, and every member of the pool receives the same one. With `CROWDGPT_POWER_SOLO_MATHMIX=1`, solo power users (Section 4.4) train on `CrowdGPT/CrowdGPT-v2-MathMix-10B` until a token budget, 10 billion by default, is used up. Both are off by default.

## 4. Tasks and pools

### 4.1 Rounds

Work is grouped into rounds of three hours. A client registers, asks for a task, and is refused with HTTP 426 if it is older than the minimum version the coordinator announces, which makes it update itself (Section 8.2). A task is only handed out when what is left of the round can hold the training plus five minutes for the upload and the merge, and a pool is sized so that it fits.

### 4.2 Matching

A pool has two members. On Crowd-v1.7 the server runs what it calls the unified pool (`CROWDGPT_UNIFIED_POOL`, on by default for v1.7, see `docs/UNIFIED_POOL.md` in the server repository). Every desktop PyTorch client, whether it runs on CUDA, ROCm, Apple MPS, Intel XPU, DirectML or the CPU, can be paired with any other. Each member keeps its own precision, optimizer and DeltaNet kernel, so a bf16 card with the fla-core kernel and 8-bit AdamW can share a pool with an fp32 machine on plain PyTorch. CUDA cards older than Ampere train in fp32. The Rust engine `crowdgpt-v2` is allowed into the same pool by default. Other engines, the Burn backends and the browser trainer are only paired with their own kind.

This is a change from Crowd-v1.6, where a pool needed the same backend, the same GPU generation in bf16 and the same optimizer, and fell back to fp32 when they differed. The reason it works now is measured rather than assumed. The server document reports more than 95 honest pairs across GPU vendors and generations, bf16 against strict fp32, the two DeltaNet kernels, 8-bit against full AdamW, and the Rust engine against PyTorch, and every one of them passed the check of Section 6 with a wide margin. Those runs sent their deltas as SPK3 (Section 5.4).

The two members must still agree on whether the engram is on. Two clients of the same account, or with the same IP address, are never placed in one pool. Within those rules the server prefers partners of similar speed, because the slower member sets the size of the task. Peers within a factor of four of each other pair at once, and the closest ones are tried first. A larger gap in speed, or a GPU next to a CPU, waits up to 90 seconds for a better partner and then pairs anyway, and a client that has waited 10 minutes is matched first, so a slow machine is not left out.

### 4.3 The life of a pool

A task fixes the starting checkpoint $w_k$, the chunk and windows, the seed, the number of micro-steps, the batch size, the accumulation, the learning rate and warm-up, and the delta codec. Precision, optimizer and DeltaNet kernel are set per member, as above. Both members receive the same task and train on their own (Figure 1).

<p align="center"><img src="paper/figures/fig-pool.svg" width="100%" alt="Timeline of one pool across the two clients, the coordinator and Hugging Face"></p>

**Figure 1.** The life of a pool. Both clients start from the same published checkpoint $w_k$ and train on the same windows with the same seed, each at its own speed. The coordinator compares the two deltas when the second one arrives. By then other pools have usually been merged, so the result lands on a newer checkpoint $w_{k+\ell}$ and is scaled down according to how far the model has moved (Section 7.3).

A pool has 75 minutes from the task to its second delta. The number of micro-steps starts from the smaller card's memory, 500 for 8 GB and in proportion for other sizes, between 125 and 1000. It is then shortened when needed, so that the slowest member, at the speed it reported on its last task, spends at most 60% of that time training. The rest is for the weight download, the upload and waiting for the partner. A member that has never reported a speed is assumed to train at 450 tokens per second, or 150 on a CPU, until its first task replaces the guess.

If a member leaves, stops answering or turns out to be too slow, its seat is offered once, with the same task, to another compatible client. This rescue only happens while the round has at least 20 minutes left and while the pool's starting checkpoint is no more than 64 updates old, and never twice for the same pool. The new member gets up to 75 minutes from the moment the seat opens. If the second delta still does not arrive, the pool is dropped and the delta already delivered is thrown away, since a delta from a paired task is never merged alone.

A delta is refused when more than 128 updates have passed since the checkpoint its task started from. Tickets themselves expire after four hours.

### 4.4 Solo tasks

Not every task is done twice any more. The server uses adaptive replication in the style of BOINC (`adaptive_replication.py`, on by default). A logged-in account starts with every task paired. Once it has built a clean run of paired passes, the server begins to give it solo tasks part of the time, while a share of its work always stays paired as a spot check. An anonymous client never trains solo. A solo delta has no partner to compare with, so it goes through statistical checks instead (Section 6). A failed check rejects the delta and sends the account back to fully paired work.

The operator can also mark accounts as power users. When no pool is ready they train solo at once instead of waiting. These are accounts the operator has chosen to trust.

Solo tasks change two things on the client. The AdamW state is kept on disk between consecutive solo tasks, so a warm optimizer can skip the warm-up, and the sparse codec carries its error-feedback residual from one solo task to the next (Section 5.4). Paired tasks do neither, so that both members start from exactly the same state.

## 5. Training on a volunteer's machine

### 5.1 The objective

The loss is the next-token cross-entropy plus two terms,

```math
\mathcal{L} \;=\; \mathrm{CE}(x_{t+1}) \;+\; 10^{-4}\,\overline{\bigl(\log Z_t\bigr)^2} \;+\; 0.2\,\mathrm{CE}_{\text{MTP}}(x_{t+2}) .
```

The second term is a z-loss on the log-partition $\log Z_t$ of the output logits, which keeps them from drifting upwards. The third is multi-token prediction. A small head combines the final hidden state at position $t$ with the embedding of token $t+1$, and the shared output matrix then predicts token $t+2$ from it. The head only exists in training. The loss is computed in slices of 1024 tokens, so the full matrix of logits over the 65,536-token vocabulary is never held at once.

### 5.2 The inner loop and the learning rate

Each paired task starts a fresh AdamW optimizer with $\beta = (0.9, 0.95)$. Weight decay is 0.01 on the matrices and zero on the embedding, the norms, the loop embeddings and per-pass scales, and the DeltaNet decay and write-strength projections. No optimizer state carries over from one paired task to the next or from one client to another. A micro-step is a batch of 2 sequences of 4096 tokens, and gradients are accumulated over 8 micro-steps before each AdamW step, so one step sees 16 sequences or 65,536 tokens. A task of 500 micro-steps is therefore about 62 optimizer steps and 4.1 million tokens. Gradients are clipped to norm 1, an optimizer step whose gradients contain NaN or infinite values is skipped, and after three such steps the task is given up. The engram table has its own sparse Adam with the same learning rate and no weight decay.

The embedding gets one more treatment. In every step, the part of the update that is shared by all rows, the row mean, is kept at only a tenth of its size, and the part that differs from row to row is left alone. This stops the whole embedding table from drifting in one direction, which Adam has no force against. Such deltas are tagged `embproj1`, and the server refuses to pair one with a delta that was not projected.

The learning rate is set by the server per pool. The Crowd-v1.7 default peak is $4\times10^{-4}$ with ten steps of linear warm-up, and it is only used when every member of the pool advertises support for a server-set rate and warm-up. A pool where one member does not falls back to $10^{-4}$.

The server can also run a warmup-stable-decay schedule over the whole run (`token_wsd.py`, described in `docs/V17_WSD.md` in the server repository). It counts the training tokens that were actually merged, and once enabled it keeps the peak until 540 billion tokens, then follows a cosine down to a tenth of the peak at 600 billion, and stays at that floor after. The count runs all the time on Crowd-v1.7, but the schedule itself is off by default (`CROWDGPT_WSD=0`), and while it is off every pool gets the constant peak.

### 5.3 Fitting on small cards

The same loop runs on CUDA, ROCm, Apple MPS, Intel XPU, DirectML and plain CPU. Smaller machines get there by a ladder of memory savings, which keeps the engram table and the output head in system memory, recomputes activations for some blocks (DeltaNet blocks first, since they save the most memory per unit of extra work), offloads the optimizer state, streams blocks to the GPU one at a time and can switch to 8-bit AdamW. On Crowd-v1.6 the last one changed the arithmetic enough that both members had to use the same optimizer. On Crowd-v1.7 the measurements in Section 4.2 showed the difference is well inside what the check allows. A machine with several GPUs splits the 8 micro-batches of each accumulation window across its cards and acts as a single pool member. Blocks are compiled with `torch.compile` where the device supports it.

The client pauses itself when the computer is needed for something else. If another process holds video memory, the CPU stays busy or free memory falls below a floor (2 GB, or 0.5 GB on a Mac) for twenty samples taken six seconds apart, training stops until the user presses Start again. Setting `CROWDGPT_ACTIVITY_PAUSE=0` turns this off.

### 5.4 What is sent back

At the end of a task the client computes the delta $\Delta = w_{\text{end}} - w_k$ over the 661 million parameters outside the engram and compresses it with a codec that follows SparseLoCo [3], the format the code calls SPK2. The flat vector is cut into chunks of 4096 consecutive parameters. In each chunk the client keeps the entries with the largest magnitude and rounds each of them to one of four values,

```math
\hat\Delta_c = Q_2\bigl(\mathrm{TopK}_{\rho}(\Delta_c)\bigr) \qquad \text{for every chunk } c ,
```

where $\rho$ is the share of coordinates sent, 6.25% by default and announced by the server in every task, which makes 256 entries per chunk. The quantizer $Q_2$ gives two levels to the negative entries and two to the positive ones, and each level is the mean of the entries assigned to it. A chunk then takes 584 bytes, made of 256 positions of 16 bits, 256 codes of 2 bits and the four levels in fp16. The 1.3 GB of a dense bf16 delta become about 94 MB, fourteen times less.

SparseLoCo also carries an error-feedback residual from one round to the next, so that what was dropped once is added to the following delta. CrowdGPT only does this between solo tasks, and it lets the residual fade when the gap between tasks grows. A paired task clears it, because the next task starts from another checkpoint and other data, and a leftover that belongs to one client made two honest members of a pool send deltas that no longer agreed. The price is that on paired tasks the other 93.75% of the coordinates of each delta are dropped for good, and the rounding error with them.

Crowd-v1.7 has many small tensors, the gates and norms, whose updates are small but matter, and top-k selection can drop them. The server can ask for a variant called SPK3, which sends those 151,441 coordinates in full fp32 in front of an ordinary SPK2 block for the rest. It is off by default (`CROWDGPT_V17_SPK3=0`) and needs clients that advertise it.

The engram follows the rest of the delta. The client sends the rows that changed most, enough to cover 99.5% of the total change and never more than a tenth of the table, as 4-bit blocks of 128 values with fp16 scales.

The upload goes in chunks of 64 MB on a background thread, so the next task can start training while the previous delta is still on its way, with at most one upload in flight.

## 6. Checking a contribution

Nothing in CrowdGPT asks a volunteer to be honest. The server instead arranges for work to be done twice. If both members of a pool run the code as written, their deltas $\Delta_A$ and $\Delta_B$ should differ only by floating-point noise and by what the sparsification happened to keep.

Comparing two vectors of this size is a memory problem in its own right. The server streams both deltas in blocks, never holding more than 1.5 GiB, and accumulates three numbers, the squared norms $\lVert\Delta_A\rVert^2$ and $\lVert\Delta_B\rVert^2$ and the squared distance $d^2 = \lVert\Delta_A - \Delta_B\rVert^2$. The angle between the deltas follows from the law of cosines,

```math
\cos\theta \;=\; \frac{\lVert\Delta_A\rVert^2 + \lVert\Delta_B\rVert^2 - d^2}{2\,\lVert\Delta_A\rVert\,\lVert\Delta_B\rVert}\,,
```

and the difference in size is measured per optimizer step, because a client that ran four times as many steps legitimately produces a delta about twice as long. With $s_A$ and $s_B$ the step counts each client reports,

```math
\rho_{AB} \;=\; \frac{\max(r_A, r_B)}{\min(r_A, r_B)}\,, \qquad r_i = \frac{\lVert\Delta_i\rVert}{\sqrt{s_i}}\,.
```

The pool passes when $\cos\theta \ge 0.5$ and $\rho_{AB} \le 4$. The two conditions catch different failures. A small cosine means the deltas point in different directions, which is what a client on other data or another model version looks like. A large ratio next to a good cosine usually means one side ran far fewer steps than it reports, or encoded its delta differently. Both thresholds are server settings (`CROWDGPT_N2_MIN_COS` and `CROWDGPT_N2_MAX_NORM_RATIO`). They were set by hand on Crowd-v1.6. On Crowd-v1.7 the honest pairs measured for the unified pool, more than 95 of them on SPK3 deltas, came no lower than 0.848 in cosine and no higher than 1.012 in ratio, far from both limits.

A failed check throws away both deltas. With two members the server cannot tell which one is wrong, so it flags neither and nobody moves closer to a ban. A pair with NaN or infinite values, with deltas in two different formats, or with one projected and one plain embedding update, is dropped the same way. When a pool passes, the deltas are averaged with weights proportional to the tokens each one processed, and both members get one more accepted contribution.

A solo delta from Section 4.4 has no partner, so the server runs statistical checks on it instead. They are weaker evidence than a second machine doing the same work, which is why a share of every account's work always stays paired.

The limit of the paired check is plain. Two clients that agree on the same wrong delta pass, because agreement is all the test measures. The same-account and same-address rule makes this harder, but a person with two machines on two networks can still do it. The code also contains a stricter gate that scores deltas on held-out text. It needs an evaluation service, it is off by default (`CROWDGPT_LOSS_CHECK_MODE=off`), and with it off every pool goes through the tests described above.

## 7. Merging into the shared model

### 7.1 One update per pool

Pools are merged as they pass, not at the end of a round, and each merge advances the global step $k$ by one. When several pools are waiting, up to eight are merged in the same update. Before anything is applied, each delta's stored norm is checked against the norm the server measures, and a delta whose two figures differ by more than the range 0.8 to 1.25 is rejected.

Pool $p$ gets a weight from the tokens it processed and from how far the model has moved since its starting checkpoint,

```math
\alpha_p \;=\; \min\!\Bigl(1,\ \frac{T_p}{7.5\times10^{7}}\Bigr)\, s_p ,
```

where $T_p$ is the number of tokens the pool trained on, counted once rather than per member and capped at what the task assigned, and $s_p$ is the staleness factor of Section 7.3. Seventy-five million tokens count as one full outer step in the DiLoCo sense, so even the largest task, about eight million tokens, is only a ninth of a step. Inside the pool, member $i$ gets the token share $\omega_i$, a correction $c_i$ for the number of optimizer steps it ran (the target count divided by its own, clamped to the range 0.5 to 2), and a clip $r_i$ that only fires if the delta norm exceeds 12,000. The update combines

```math
S_k = \sum_{p}\sum_{i\in p} \alpha_p\,\omega_i\,c_i\,r_i\,\hat\Delta_i , \qquad \delta t = \min\Bigl(1,\ \sum_p \alpha_p\Bigr).
```

### 7.2 The outer step

The server applies $S_k$ with Nesterov momentum, as DiLoCo does, but in fractions of a step. With $\beta = 0.5$ and $b = \beta^{\delta t}$, so that a run of small updates decays the velocity as much as one full step would,

```math
v_k = b\,v_{k-1} - S_k , \qquad w_{k+1} = w_k + \eta(k)\,\bigl(S_k - \delta t\; b\; v_k\bigr).
```

At $\delta t = 1$ this is exactly PyTorch's SGD with Nesterov momentum applied to the pseudo-gradient $-S_k$. The server never builds $S_k$ in memory. It streams every delta into the weights with the right scale (`outer_step.py` derives the coefficients), which keeps a merge within a few gigabytes of RAM. The embedding matrix, the first $65{,}536 \times 1536$ entries of the vector, is updated without momentum. That rule comes from Crowd-v1.6, where the embedding of a large multilingual vocabulary was absorbing almost all of the update energy.

The server learning rate follows a cosine from $\eta_0 = 0.7$ down to a floor of 5% over the first 50,000 updates,

```math
\eta(k) = \eta_0 \Bigl(0.05 + 0.95\cdot\tfrac12\bigl(1 + \cos(\pi \min(k, 50\,000)/50\,000)\bigr)\Bigr).
```

The Crowd-v1.7 run keeps its own step counter, so this schedule started again from $k = 0$ when it began. The value 0.7 is DiLoCo's outer learning rate, chosen there with momentum 0.9, and it has not been tuned for this setting.

After an update the server compares the norm of the weights with the norm before it. If the ratio falls outside 0.70 to 1.50, the update is reverted, the step does not advance and the momentum buffer is cleared. Engram rows are merged separately. Each member's rows are clipped to norm 8 and added with the weights of the rest of its delta, without momentum.

### 7.3 Staleness

Clients do not train on the latest weights. The coordinator writes a checkpoint to disk every 10 updates. On Crowd-v1.7 its periodic push to Hugging Face waits until the published weights are 1 update behind during the first 20 updates, 5 behind until update 1000 and 20 behind after that, and at least 25 minutes since the last upload. After two hours it pushes anyway. A client therefore often starts from weights a few updates old, and the pool's own 75 minutes add to that.

On Crowd-v1.6 the damping counted updates, $s = 1/(1 + \ell/32)$ for a pool $\ell$ updates behind. That penalised small pools twice, since a burst of small pools adds many updates but moves the model little. The server now measures the lag in outer steps instead, as the sum of $\delta t$ over the updates applied since the pool's starting checkpoint, $\lambda_p = \sum \delta t$, and damps by

```math
s_p \;=\; \frac{1}{1 + \lambda_p / 1.5}\,.
```

A pool whose starting checkpoint is one and a half outer steps behind keeps half its weight. The history of $\delta t$ lives in memory, so right after a restart the server falls back to the update count with the old constant of 32 until the history covers the pool. Both constants were set by hand. Whether a different rule would train faster is open, and it cannot be settled without a held-out evaluation.

The server also keeps an average of the weights on disk for evaluation and releases. By default it is a power-function average in the style of EDM2 with $\gamma = 64$, which replaced the earlier fixed decay of 0.95 per outer step. Clients never train on it.

## 8. Trust, limits and signed updates

### 8.1 Accounts and limits

Each account has a trust score,

```math
\text{trust} = \min\bigl(1,\ 0.5 + n_{\text{accepted}}/200\bigr) - \min\bigl(0.5,\ 0.1\, n_{\text{flags}}\bigr),
```

which is shown on profiles and the leaderboard. No merge reads it. Flags come from failed checks, and three flags from the same network (an IPv4 /24 or an IPv6 /64) ban it for 24 hours. Whether an account gets solo tasks depends on its record of paired passes (Section 4.4), not on this score.

Uploads are limited to six processed at once and two direct uploads per sender, and the server stops handing out tasks when it has less than 10 GiB of free disk, or accepting uploads below 4 GiB.

### 8.2 Signed updates

The client updates itself from the public repository, and a compromised repository or CDN must not be able to push code through that path. The file `docs/version.txt` is a manifest with the version and the SHA-256 of `client.py`, `client.html` and every file the client runs from the `crowdgpt/` package (all of `crowdgpt/client/`, plus `crowdgpt/__init__.py` and `crowdgpt/__main__.py`), together with the hashes of the `crowdgpt-rs` binaries. The file `docs/version.txt.sig` is an Ed25519 signature over the manifest bytes. The client carries the public keys, checks the signature, downloads the files and compares each hash against the manifest. Any mismatch rejects the update, and the client keeps running the version it has. The private key is held offline. A leaked key would allow a malicious update, and replacing the key means shipping a client that carries the new public key.

## 9. What is not guaranteed

The coordinator is fully trusted. It chooses the tasks, decides which deltas pass, merges them and publishes the weights, and contributors have no way to check independently that a published checkpoint is the honest merge of what was submitted. The server does write signed per-round records with Merkle roots of the tickets, submissions and deltas of that round, readable at `/audit`, which makes its behaviour auditable after the fact. It does not make it provably correct.

Deltas are computed from public text, so the setup is not privacy-sensitive, and no secure aggregation or differential privacy is used. Contributors run Python code on their own machines. Updates are signed, but the code still has the access the user's account has, and people should read it before running it.

## 10. Measuring progress, and what is missing

The only public measure of progress is the training loss that clients report for the windows they were given, weighted by tokens, served at `/api/loss_history`. It is not measured on text the model has never seen, so it says the optimisation is moving and very little about how well the model generalises. The server can take a held-out loss from an evaluation service and publish it in the same endpoint and in the round records, but that is not on by default.

The figures below were made for the previous version of this document and show the Crowd-v1.6 run up to 19 December 2026, with a context of 2048 tokens, a vocabulary of 151,669 and the update-count damping. They are kept because they are the measurements we have. They do not describe the Crowd-v1.7 run, whose loss is on a different tokenizer and cannot be compared with them.

<p align="center"><img src="paper/figures/fig-outer.svg" width="100%" alt="Server learning rate over global updates, and the staleness damping curve with the measured lags, for the Crowd-v1.6 run"></p>

**Figure 2.** The two scales of the outer step on Crowd-v1.6. (a) The server learning rate $\eta(k)$, with the position on 19 December 2026 marked. The formula is unchanged on Crowd-v1.7, where the step count started again at zero. (b) The damping $1/(1+\ell/32)$ applied to a pool whose starting checkpoint was $\ell$ updates old, which Crowd-v1.7 only uses as a fallback. The ticks are the lags of the pools in the public event log at the time ($n = 39$), and the median of 29 and the 90th percentile of 59 are over the last 108 pools reported by `/api/stats`. The shaded part was past the limit of 64 updates that applied then.

<p align="center"><img src="paper/figures/fig-loss.svg" width="100%" alt="Training loss over global updates, per round and per pool, for the Crowd-v1.6 run"></p>

**Figure 3.** Client-reported training loss on Crowd-v1.6. (a) One point per applied round from 7 to 19 December 2026, the token-weighted mean with the range between the lowest and the highest pool shaded. (b) The last 2000 accepted pools, about 29 hours, with a running median over 151 pools. Data from the public endpoint `/api/loss_history`.

On Crowd-v1.6 the median sat close to 2.9 nats per token over the last two thousand updates, and individual pools formed bands around 2.1, 2.9 and 4.2 that were never traced to shard content. Without a fixed held-out set we could not say whether the plateau was real or an artefact of which shards were drawn, and the same is true of Crowd-v1.7 until such a set is evaluated on every round.

The other gaps follow from the sections above. The thresholds of the paired check were set by hand, although Crowd-v1.7 now has measured honest pairs behind them, and the staleness constants were set by hand. The outer learning rate and momentum come from DiLoCo and have not been ablated in this asynchronous, sparse regime, and the learning rate schedule of Section 5.2 has not been compared with a constant rate on held-out loss. The paired check cannot see collusion between two machines that agree, and the solo checks are statistical. The compression keeps no error feedback across paired tasks, so a coordinate that only ever makes small moves is never sent there, and what that costs in loss has not been measured. The continuous integration runs on CPUs, so GPU numerics are not tested there. And a single coordinator remains a single point of failure and of trust.

## 11. Roadmap (intended, not promised)

The first item is a fixed held-out evaluation of Crowd-v1.7, run by the server on every round and published next to the training loss. It would also allow the stricter gate of Section 6 to be switched on and give a way to judge the settings in Sections 5.2 and 7.

After that come measurements rather than features. A small model trained in the same asynchronous regime would show how the outer learning rate, the momentum, the damping and the number of local steps interact, and whether the decay phase of the schedule pays off. The solo checks should be measured against the paired ones on the same work. Hardware runners for ROCm and the memory-saving paths would replace the CPU-only tests. The user-facing version of this list is on the [roadmap page](https://crowdgpt.net/roadmap/).

## 12. What changed from Crowd-v1.6

The previous version of this document, for client 4.35 and server 3.2, described Crowd-v1.6. That model was a 24-block transformer with LayerNorm, grouped-query attention and SwiGLU, a 151,669-token vocabulary, a context of 2048 tokens and 657,787,392 dense parameters, plus a 227,865 by 1536 bigram table added to the token embedding. Its data was a corpus of 32-bit token ids in `Vxtzq/CrowdGPT`, and its client learning rate was a constant $10^{-4}$.

Crowd-v1.7 replaced the architecture (Section 2), the tokenizer and the dataset (Section 3), and added the z-loss and multi-token prediction terms (Section 5.1). On the coordinator, the client peak rate rose to $4\times10^{-4}$ with an optional token-based schedule, pools stopped being split by hardware (Section 4.2), accounts with a clean record started to receive solo tasks (Section 4.4), one outer step grew from 50 to 75 million tokens, the staleness damping moved from updates to outer steps (Section 7.3), the limit on a delta's age went from 64 to 128 updates, and the weight average switched to a power-function schedule. The paired check, the codec and the outer optimizer are the same as before.

## 13. Related work

Federated averaging [5] established the pattern of local training followed by a weighted average of the results, and later work showed that the server's step can itself use an optimizer such as momentum or Adam [6]. DiLoCo [1] brought this to language model pretraining with AdamW on the workers and Nesterov momentum on the server, and OpenDiLoCo [7] and INTELLECT-1 [8] ran it across continents on machines from several providers. In those systems the providers are known and trusted, every worker runs in lockstep, and the result of a round is an all-reduce.

CrowdGPT differs on all three counts. Its volunteers are anonymous and their hardware varies from data-centre cards to laptops, so it verifies work by replication instead of trusting it, and it merges each pool on arrival instead of waiting for a round. Like volunteer computing projects built on BOINC, it relaxes the replication for accounts with a clean record and keeps random spot checks. Asynchronous local SGD for language models [2] showed that server momentum is exactly what goes wrong when updates arrive stale, and proposed delaying the momentum update. CrowdGPT uses the older remedy of scaling a stale update down, in the spirit of the staleness functions of FedAsync [9], and keeps the momentum. Photon [10] reports that federated pretraining tolerates small client batches with high learning rates, which matches the regime here, where each task is a few dozen AdamW steps on small batches.

On compression, SparseLoCo [3] sends top-k entries with error feedback and 2-bit values, and replaces the outer momentum with the error-feedback accumulator itself. CrowdGPT uses the same chunked top-k and 2-bit values, carries the residual only between solo tasks, and keeps server-side momentum. Earlier volunteer-computing work such as collaborative training in open groups [11] and SWARM parallelism [12] faced the same mix of unreliable peers and slow links, with different answers for splitting the model. Robust aggregation rules such as Krum [13], which an earlier version of the server used for pools of three, defend against a minority of bad deltas, but they need several deltas per task, which pools of two do not have.

## 14. Reproducing and inspecting

Everything above is in the two repositories. On the server, the code lives in `src/crowdgpt_server/`. The useful starting points in `server.py` are `MODEL_PRESETS`, `CROSS_CHECK`, `MATCHMAKING`, `FL_CONFIG` and `HARDEN`, the functions `_server_lr`, `_stale_pool_scale`, `_legacy_cross_check_cohort` and `apply_round_aggregation`, and next to it the modules `outer_step.py`, `adaptive_replication.py`, `token_wsd.py`, `pool_policy.py` and `spk3.py`. The server's `docs/` folder has `UNIFIED_POOL.md`, `V17_WSD.md` and `SPARSE_DELTAS.md`. On the client side the model is `crowdgpt/client/model/crowd_v17.py`, the training loop is in `crowdgpt/client/training/`, and the codec is in `crowdgpt/client/transfer/` (`spk2.py`, `sparse_delta.py`, `engram_delta.py`, `delta_codec.py`). The release manifest is `docs/version.txt`.

The figures are LaTeX sources in `docs/paper/figures/`, drawn with TikZ and pgfplots, and `docs/paper/build.sh` turns them into the SVG files used here. `docs/paper/make_data.py` fetches a fresh snapshot. The data behind Figures 2 and 3 is a snapshot of the Crowd-v1.6 run taken on 19 December 2026 from the public endpoints `/api/loss_history`, `/api/public_log` and `/api/stats`, kept in `docs/paper/data/` so that the figures can be rebuilt exactly. Corrections are welcome as issues or pull requests.

## References

1. A. Douillard, Q. Feng, A. A. Rusu, R. Chhaparia, Y. Donchev, A. Kuncoro, M. Ranzato, A. Szlam, J. Shen. *DiLoCo: Distributed Low-Communication Training of Language Models.* arXiv:2311.08105, 2023.
2. B. Liu, R. Chhaparia, A. Douillard, S. Kale, A. A. Rusu, J. Shen, A. Szlam, M. Ranzato. *Asynchronous Local-SGD Training for Language Modeling.* arXiv:2401.09135, 2024.
3. A. Sarfi, B. Thérien, J. Lidin, E. Belilovsky. *Communication Efficient LLM Pre-training with SparseLoCo.* NeurIPS, 2025. arXiv:2508.15706.
4. DeepSeek-AI. *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models.* arXiv:2601.07372, 2026.
5. H. B. McMahan, E. Moore, D. Ramage, S. Hampson, B. Agüera y Arcas. *Communication-Efficient Learning of Deep Networks from Decentralized Data.* AISTATS, 2017.
6. S. J. Reddi, Z. Charles, M. Zaheer, Z. Garrett, K. Rush, J. Konečný, S. Kumar, H. B. McMahan. *Adaptive Federated Optimization.* ICLR, 2021.
7. S. Jaghouar, J. M. Ong, J. Hagemann. *OpenDiLoCo: An Open-Source Framework for Globally Distributed Low-Communication Training.* arXiv:2407.07852, 2024.
8. S. Jaghouar, J. M. Ong, et al. *INTELLECT-1 Technical Report.* arXiv:2412.01152, 2024.
9. C. Xie, S. Koyejo, I. Gupta. *Asynchronous Federated Optimization.* arXiv:1903.03934, 2019.
10. L. Sani, A. Iacob, et al. *Photon: Federated LLM Pre-Training.* MLSys, 2025.
11. M. Diskin, A. Bukhtiyarov, M. Ryabinin, et al. *Distributed Deep Learning in Open Collaborations.* NeurIPS, 2021.
12. M. Ryabinin, T. Dettmers, M. Diskin, A. Borzunov. *SWARM Parallelism: Training Large Models Can Be Surprisingly Communication-Efficient.* ICML, 2023.
13. P. Blanchard, E. M. El Mhamdi, R. Guerraoui, J. Stainer. *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent.* NeurIPS, 2017.
