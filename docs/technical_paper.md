# CrowdGPT, a technical description

*Client 4.35 and server 3.2, 19 December 2026. Every number in this document can be traced to `client.py` and the `crowdgpt/client/` package (the single-file client of those versions, split into modules), `server.py` or `outer_step.py` at those versions. The figures are rebuilt from public data by the scripts in [`docs/paper/`](paper/).*

CrowdGPT pretrains one language model on graphics cards lent by volunteers. A coordinator splits the work into short tasks, gives each task to two machines with matching hardware, keeps the result only when the two agree, and folds it into a single shared checkpoint without waiting for the rest of the network. The model has about 0.66 billion dense parameters plus a lookup table of 0.35 billion, and by 19 December 2026 it had taken some 11,600 updates. This document describes how the system works in the code as it stands, including the parts that are weak, so that anyone can check it against the source.

## 1. What CrowdGPT is

Contributors run a client (`client.py`, with a local web interface in `client.html`) on their own computer. A central coordinator (`server.py`, a FastAPI application) hands out tasks, receives the weight changes they produce, checks them, merges them into the global model and publishes the result on Hugging Face. The training text is served from Hugging Face too, as pre-tokenized shards that clients download directly.

The system is federated in the plain sense of the word. It is not peer-to-peer and it is not trustless. Every participant trusts the coordinator to merge honestly, and Section 9 spells out what follows from that. The closest relatives in the literature are DiLoCo [1] and its asynchronous variants [2], from which CrowdGPT takes its outer optimizer, and SparseLoCo [3], from which it takes the way deltas are compressed. Section 12 places it among them.

| Item | Where |
|---|---|
| Client, website and release manifest | [`Vxtzq/CrowdGPT`](https://github.com/Vxtzq/CrowdGPT) |
| Coordinator | [`Vxtzq/CrowdGPT-Server`](https://github.com/Vxtzq/CrowdGPT-Server), running at `server.crowdgpt.net` |
| Model weights | Hugging Face `Vxtzq/Crowd-v1.6` (`model_bf16.safetensors`, `engram_bf16.safetensors`) |
| Training text | Hugging Face dataset `Vxtzq/CrowdGPT` |

## 2. The model

The network is a decoder-only transformer that the code calls SotaGPT, with one addition, a hashed bigram table the code calls the engram. Figure 1 shows the whole forward pass.

<p align="center"><img src="paper/figures/fig-model.svg" width="100%" alt="Forward pass: token embedding plus engram row, 24 pre-norm transformer blocks, final norm and the tied output matrix"></p>

**Figure 1.** The forward pass. Each token's embedding is summed with one row of the engram table, chosen by hashing the token together with the one before it. The sum goes through 24 pre-norm blocks of grouped-query attention and a SwiGLU feed-forward layer, then a final LayerNorm and the transposed embedding matrix, which produces the logits.

| Property | Value |
|---|---|
| Vocabulary | 151,669 tokens |
| Width $d$ | 1536 |
| Blocks | 24, pre-norm with LayerNorm |
| Attention | 16 query heads and 4 key/value heads of size 96, rotary positions with base 10,000 |
| Feed-forward | SwiGLU with hidden size 2560 |
| Context | 2048 tokens (a training sample holds 2049, the input plus the shifted target) |
| Embeddings | tied between input and output |
| Dense parameters | 657,787,392 |
| Engram table | 227,865 rows of width 1536, so 350,000,640 parameters |

The engram row for position $t$ is

```math
h(x_{t-1}, x_t) \;=\; \bigl(1\,000\,003\cdot x_{t-1} + x_t\bigr) \bmod 227\,865 ,
```

with $x_0$ standing in as 0 before the first token. The row is added to the token embedding before the first block and nowhere else. The name echoes DeepSeek's Engram [4], a much richer design with several hash heads, n-gram orders and a learned gate. Here there is a single bigram hash and no gate. Only the rows a batch touches receive gradient, so the table is trained with a sparse optimizer and its updates travel separately from the dense ones (Section 5.3).

The table is a lookup, not computation, and calling the model "one billion parameters" overstates what it can do. The part that costs FLOPs is the 0.66 billion dense parameters.

## 3. Data

The training text is one pre-tokenized corpus of about 565 billion tokens, stored on Hugging Face as 5,649 chunk files of 32-bit token ids. Clients fetch a chunk in 10 MB pieces and cut it into samples of 2049 tokens. The coordinator walks through the chunks in a shuffled order and assigns a chunk, a starting window and a seed to each task. Both members of a pool read exactly the same windows in the same order, which is what makes their results comparable at all.

## 4. Tasks and pools

### 4.1 Rounds

Work is grouped into rounds of up to three hours. A client registers, asks for a task, and is refused with HTTP 426 if it is older than the minimum version the coordinator announces (4.24 today), which makes it update itself (Section 8.2). A task is only handed out when what is left of the round can hold the training plus five minutes for the upload and the merge, and a pool is sized so that it fits.

### 4.2 Matching

Clients are grouped into pools of two. Two clients can share a pool only if they run the same backend and the same kind of optimizer, and agree on whether the engram is on and the blocks are compiled. A bf16 pool also needs the same GPU generation and compute capability, while an fp32 pool takes any card on that backend. The point of all this is numerical. Two honest clients should produce nearly the same delta, and that only holds when they run the same kernels at the same precision.

Precision gets special treatment because bf16 matrix products are not identical across GPU generations, and over many steps the small differences grow until honest partners look like they disagree. By default a pool trains in bf16 only when both members have the same GPU generation and compute capability, and falls back to fp32 otherwise. A client that has waited 90 seconds without a partner may be paired with a cross-generation peer in forced fp32, or an 8-bit AdamW client with a full-precision one in forced full-precision AdamW.

Two clients of the same account, or with the same IP address, are never placed in one pool. A pool that does not fill dissolves after 30 minutes (60 for a lone fp32 client, so that a bf16 client has time to join it).

### 4.3 The life of a pool

A task fixes the starting checkpoint $w_k$, the chunk and windows, the seed, the number of micro-steps, the batch size, the accumulation, the learning rate and warm-up, the precision, the optimizer and the delta codec. Both members receive the same task and train on their own (Figure 2).

<p align="center"><img src="paper/figures/fig-pool.svg" width="100%" alt="Timeline of one pool across the two clients, the coordinator and Hugging Face"></p>

**Figure 2.** The life of a pool. Both clients start from the same published checkpoint $w_k$ and train on the same windows with the same seed, each at its own speed. The coordinator compares the two deltas when the second one arrives. By then other pools have usually been merged, so the result lands on a newer checkpoint $w_{k+\ell}$ and is scaled down according to the lag $\ell$ (Section 7.3).

A pool has 75 minutes from the task to its second delta. The number of micro-steps starts from the smaller card's memory, 500 for 8 GB and in proportion for other sizes, between 125 and 2500. It is then shortened when needed, so that the slowest member, at the speed it reported on its last task, spends at most 60% of that time training. The rest is for the weight download, the upload and waiting for the partner. A member that has never reported a speed is assumed to train at 450 tokens per second, or 150 on a CPU, until its first task replaces the guess.

If a member leaves, stops answering or turns out to be too slow, its seat is offered once, with the same task, to another client with a matching signature. This rescue only happens while the round has at least 20 minutes left and while the pool's starting checkpoint is no more than 32 updates old, and never twice for the same pool. The new member gets up to 75 minutes from the moment the seat opens. If the second delta still does not arrive, the pool is dropped and the delta already delivered is thrown away, since a single delta is never merged.

A delta is normally refused when more than 64 updates have passed since its task was handed out. The lag in Section 7.3 runs from the checkpoint to the merge, so it can be larger, and the highest measured was 100. Tickets themselves expire after four hours.

## 5. Training on a volunteer's machine

### 5.1 The inner loop

Each task starts a fresh AdamW optimizer with $\beta = (0.9, 0.95)$, weight decay 0.01 on the matrices and none on the embedding or the norms, and a learning rate of $10^{-4}$ with ten steps of linear warm-up. No optimizer state carries over from one task to the next or from one client to another. A micro-step is a batch of 2 sequences of 2048 tokens, and gradients are accumulated over 8 micro-steps before each AdamW step, so one step sees 16 sequences or 32,768 tokens. A task of 500 micro-steps is therefore about 62 optimizer steps and 2.05 million tokens. Gradients are clipped to norm 1, and an optimizer step whose gradients contain NaN or infinite values is skipped. The engram table has its own sparse Adam with the same learning rate and no weight decay.

### 5.2 Fitting on small cards

The same loop runs on CUDA, ROCm, Apple MPS, Intel XPU, DirectML and plain CPU. Smaller machines get there by a ladder of memory savings, which keeps the engram table in system memory, offloads the optimizer state, streams transformer blocks to the GPU one at a time and, on CUDA and ROCm, can switch to 8-bit AdamW. Only the last one changes the arithmetic, which is why both members of a pool are given the same optimizer (Section 4.2). A machine with several GPUs splits the 8 micro-batches of each accumulation window across its cards and acts as a single pool member. Blocks are compiled with `torch.compile` where the device supports it.

The client pauses itself when the computer is needed for something else. If another process holds video memory, the CPU stays busy or free memory falls below a floor (2 GB, or 0.5 GB on a Mac) for twenty samples taken six seconds apart, training stops until the user presses Start again. Setting `CROWDGPT_ACTIVITY_PAUSE=0` turns this off.

### 5.3 What is sent back

At the end of a task the client computes the delta $\Delta = w_{\text{end}} - w_k$ over the 657.8 million dense parameters and compresses it with a codec that follows SparseLoCo [3]. The flat vector is cut into chunks of 4096 consecutive parameters. In each chunk the client keeps the entries with the largest magnitude and rounds each of them to one of four values,

```math
\hat\Delta_c = Q_2\bigl(\mathrm{TopK}_{\rho}(\Delta_c)\bigr) \qquad \text{for every chunk } c ,
```

where $\rho$ is the share of coordinates sent, 6.25% by default and announced by the server in every task, which makes 256 entries per chunk. The quantizer $Q_2$ gives two levels to the negative entries and two to the positive ones, and each level is the mean of the entries assigned to it. A chunk then takes 584 bytes, made of 256 positions of 16 bits, 256 codes of 2 bits and the four levels in fp16. The 1.3 GB of a dense bf16 delta become about 94 MB, fourteen times less.

SparseLoCo also carries an error-feedback residual from one round to the next, so that what was dropped once is added to the following delta. CrowdGPT does not. The client clears the residual at the start of every task, because the next task starts from another checkpoint and other data, and a leftover that belongs to one client made two honest members of a pool send deltas that no longer agreed. The price is that the other 93.75% of the coordinates of each delta are dropped for good, and the rounding error with them.

The engram follows the dense part. The client sends the rows that changed most, enough to cover 99.5% of the total change and never more than a tenth of the table, as 4-bit blocks of 128 values with fp16 scales.

The upload goes in chunks of 64 MB on a background thread, so the next task can start training while the previous delta is still on its way, with at most one upload in flight.

## 6. Checking a contribution

Nothing in CrowdGPT asks a volunteer to be honest. The server instead arranges for every piece of work to be done twice. If both members of a pool run the code as written, their deltas $\Delta_A$ and $\Delta_B$ should differ only by floating-point noise and by what the sparsification happened to keep.

Comparing two vectors of this size is a memory problem in its own right. The server streams both deltas in blocks, never holding more than 1.5 GiB, and accumulates three numbers, the squared norms $\lVert\Delta_A\rVert^2$ and $\lVert\Delta_B\rVert^2$ and the squared distance $d^2 = \lVert\Delta_A - \Delta_B\rVert^2$. The angle between the deltas follows from the law of cosines,

```math
\cos\theta \;=\; \frac{\lVert\Delta_A\rVert^2 + \lVert\Delta_B\rVert^2 - d^2}{2\,\lVert\Delta_A\rVert\,\lVert\Delta_B\rVert}\,,
```

and the difference in size is measured per optimizer step, because a client that ran four times as many steps legitimately produces a delta about twice as long. With $s_A$ and $s_B$ the step counts each client reports,

```math
\rho_{AB} \;=\; \frac{\max(r_A, r_B)}{\min(r_A, r_B)}\,, \qquad r_i = \frac{\lVert\Delta_i\rVert}{\sqrt{s_i}}\,.
```

The pool passes when $\cos\theta \ge 0.5$ and $\rho_{AB} \le 4$. The two conditions catch different failures. A small cosine means the deltas point in different directions, which is what a client on other data or another model version looks like. A large ratio next to a good cosine usually means one side ran far fewer steps than it reports, or encoded its delta differently. Both thresholds are server settings (`CROWDGPT_N2_MIN_COS` and `CROWDGPT_N2_MAX_NORM_RATIO`). Neither comes from a model of hardware noise, and measuring honest pairs to replace them is listed as open work in Section 10.

A failed check throws away both deltas. With two members the server cannot tell which one is wrong, so it flags neither and nobody moves closer to a ban. A pair with NaN or infinite values, or with deltas in two different formats, is dropped the same way. When a pool passes, the deltas are averaged with weights proportional to the tokens each one processed, and both members get one more accepted contribution.

The limit of this design is plain. Two clients that agree on the same wrong delta pass, because agreement is all the test measures. The same-account and same-address rule makes this harder, but a person with two machines on two networks can still do it. The code also contains a stricter gate that scores each delta on held-out text. It needs an evaluator, the public server does not run one, and so every pool today goes through the geometric test described above.

## 7. Merging into the shared model

### 7.1 One update per pool

Pools are merged as they pass, not at the end of a round, and each merge advances the global step $k$ by one. When several pools are waiting, up to eight are merged in the same update. Before anything is applied, each delta's stored norm is checked against the norm the server measures, and a delta whose two figures differ by more than the range 0.8 to 1.25 is rejected.

Pool $p$ gets a weight from the tokens it processed and from how old its starting checkpoint was,

```math
\alpha_p \;=\; \min\!\Bigl(1,\ \frac{T_p}{5\times10^{7}}\Bigr)\, s(\ell_p), \qquad s(\ell) = \frac{1}{1 + \ell/32}\,,
```

where $T_p$ is the number of tokens the pool trained on, counted once rather than per member and capped at what the task assigned, and $\ell_p$ is the number of updates between the pool's starting checkpoint and the current one. Fifty million tokens count as one full outer step in the DiLoCo sense, so even the largest task, about ten million tokens, is only a fifth of a step. Inside the pool, member $i$ gets the token share $\omega_i$, a correction $c_i$ for the number of optimizer steps it ran (the target count divided by its own, clamped to the range 0.5 to 2), and a clip $r_i$ that only fires if the delta norm exceeds 12,000. The update combines

```math
S_k = \sum_{p}\sum_{i\in p} \alpha_p\,\omega_i\,c_i\,r_i\,\hat\Delta_i , \qquad \delta t = \min\Bigl(1,\ \sum_p \alpha_p\Bigr).
```

### 7.2 The outer step

The server applies $S_k$ with Nesterov momentum, as DiLoCo does, but in fractions of a step. With $\beta = 0.5$ and $b = \beta^{\delta t}$, so that a run of small updates decays the velocity as much as one full step would,

```math
v_k = b\,v_{k-1} - S_k , \qquad w_{k+1} = w_k + \eta(k)\,\bigl(S_k - \delta t\; b\; v_k\bigr).
```

At $\delta t = 1$ this is exactly PyTorch's SGD with Nesterov momentum applied to the pseudo-gradient $-S_k$. The server never builds $S_k$ in memory. It streams every delta into the weights with the right scale (`outer_step.py` derives the coefficients), which keeps a merge within a few gigabytes of RAM. The embedding matrix, the first $151{,}669 \times 1536$ entries of the vector, is updated without momentum, because with a large multilingual vocabulary it was absorbing almost all of the update energy.

The server learning rate follows a cosine from $\eta_0 = 0.7$ down to a floor of 5% over the first 50,000 updates,

```math
\eta(k) = \eta_0 \Bigl(0.05 + 0.95\cdot\tfrac12\bigl(1 + \cos(\pi \min(k, 50\,000)/50\,000)\bigr)\Bigr),
```

which put it at 0.615 on 19 December (Figure 3a). The value 0.7 is DiLoCo's outer learning rate, chosen there with momentum 0.9, and it has not been tuned for this setting.

After an update the server compares the norm of the weights with the norm before it. If the ratio falls outside 0.70 to 1.50, the update is reverted, the step does not advance and the momentum buffer is cleared. Engram rows are merged separately. Each member's rows are clipped to norm 8 and added with the same weights as the rest of its delta, without momentum.

### 7.3 Staleness

Clients do not train on the latest weights. The coordinator writes a checkpoint to disk every 10 updates and pushes one to Hugging Face once it is at least 20 updates behind and 25 minutes have passed since the last upload, so a client often starts from weights that are already a few dozen updates old, and the pool's own 75 minutes add to that. Over the last 108 pools the median lag was 29 updates and the 90th percentile 59 (Figure 3b).

<p align="center"><img src="paper/figures/fig-outer.svg" width="100%" alt="Server learning rate over global updates, and the staleness damping curve with the measured lags"></p>

**Figure 3.** The two scales of the outer step. (a) The server learning rate $\eta(k)$, with the position on 19 December 2026 marked. (b) The damping $s(\ell)$ applied to a pool whose starting checkpoint is $\ell$ updates old. The ticks are the lags of the pools in the public event log at the time of writing ($n = 39$), and the median and 90th percentile are over the last 108 pools reported by `/api/stats`. The shaded part is past the limit of 64 updates, which is checked when a delta is submitted and not when it is merged.

The damping $s(\ell)$ keeps a fresh pool almost whole and halves one that is 32 updates old. Its purpose is to stop stale deltas from compounding into overshoot, and with momentum in the outer step that risk is real [2]. The price is that at today's lags about half of the submitted pool weight is damped away. The constant 32 was set by hand. Whether a different rule would train faster is open, and it cannot be settled without the held-out evaluation the server does not have yet.

The server also keeps an exponential moving average of the weights on disk, with decay 0.95 per full outer step, for evaluation and releases. Clients never train on it.

## 8. Trust, limits and signed updates

### 8.1 Accounts and limits

Each account has a trust score,

```math
\text{trust} = \min\bigl(1,\ 0.5 + n_{\text{accepted}}/200\bigr) - \min\bigl(0.5,\ 0.1\, n_{\text{flags}}\bigr),
```

which is shown on profiles and the leaderboard. No merge reads it. Flags come from the cross-check, and three flags from the same /24 subnet ban it for 24 hours.

Uploads are limited to six processed at once and two direct uploads per sender, and the server stops handing out tasks when it has less than 10 GiB of free disk, or accepting uploads below 4 GiB.

### 8.2 Signed updates

The client updates itself from the public repository, and a compromised repository or CDN must not be able to push code through that path. The file `docs/version.txt` is a manifest with the version and the SHA-256 of `client.py`, `client.html` and every file the client runs from the `crowdgpt/` package (all of `crowdgpt/client/`, with the dashboard, the sparse codec and the helper modules for very small cards among them, plus `crowdgpt/__init__.py` and `crowdgpt/__main__.py`). The file `docs/version.txt.sig` is an Ed25519 signature over the manifest bytes. The client carries the public keys, checks the signature, downloads the files and compares each hash against the manifest. Any mismatch rejects the update, and the client keeps running the version it has. The private key is held offline. A leaked key would allow a malicious update, and replacing the key means shipping a client that carries the new public key.

## 9. What is not guaranteed

The coordinator is fully trusted. It chooses the tasks, decides which deltas pass, merges them and publishes the weights, and contributors have no way to check independently that a published checkpoint is the honest merge of what was submitted. The server does write signed per-round records with Merkle roots of the tickets, submissions and deltas of that round, readable at `/audit`, which makes its behaviour auditable after the fact. It does not make it provably correct.

Deltas are computed from public text, so the setup is not privacy-sensitive, and no secure aggregation or differential privacy is used. Contributors run Python code on their own machines. Updates are signed, but the code still has the access the user's account has, and people should read it before running it.

## 10. Measuring progress, and what is missing

Figure 4 is the only public measure of progress, and it should be read with care. Each point is the training loss that clients report for the windows they were given, weighted by tokens. It is not measured on text the model has never seen, so it says the optimisation is moving and very little about how well the model generalises.

<p align="center"><img src="paper/figures/fig-loss.svg" width="100%" alt="Training loss over global updates, per round and per pool"></p>

**Figure 4.** Client-reported training loss. (a) One point per applied round from 7 to 19 December 2026, the token-weighted mean with the range between the lowest and the highest pool shaded. (b) The last 2000 accepted pools, about 29 hours, with a running median over 151 pools. Data from the public endpoint `/api/loss_history`.

The fast fall over the first thousand updates is what any language model does early on. Over the last two thousand updates the median sits close to 2.9 nats per token. Individual pools form bands around 2.1, 2.9 and 4.2 that have not yet been traced to shard content, and until the server evaluates a fixed held-out set we cannot say whether the plateau is real or an artefact of which shards were drawn.

The other gaps follow from the sections above. The cross-check thresholds and the damping constant were set by hand. The outer learning rate and momentum come from DiLoCo and have not been ablated in this asynchronous, sparse regime. The check cannot see collusion between two machines that agree. The compression has no error feedback across tasks, so a coordinate that only ever makes small moves is never sent, and what that costs in loss has not been measured. The ROCm, Apple and small-card paths have been exercised on few machines, and the continuous integration runs on CPUs, so GPU numerics are not tested there. And a single coordinator remains a single point of failure and of trust.

## 11. Roadmap (intended, not promised)

The first item is a held-out evaluation that runs on the server and is published next to the training loss, tracked as issue #67 on the server repository. It would also enable the stricter gate of Section 6 and give a way to judge the settings in Section 7.

After that come measurements rather than features. Collecting the cosine and norm ratio of honest pairs would let the thresholds be set from data. A small model trained in the same asynchronous regime would show how the outer learning rate, the momentum, the damping and the number of local steps interact. Hardware runners for ROCm and the memory-saving paths would replace the stubs. The user-facing version of this list is on the [roadmap page](https://crowdgpt.net/roadmap/).

## 12. Related work

Federated averaging [5] established the pattern of local training followed by a weighted average of the results, and later work showed that the server's step can itself use an optimizer such as momentum or Adam [6]. DiLoCo [1] brought this to language model pretraining with AdamW on the workers and Nesterov momentum on the server, and OpenDiLoCo [7] and INTELLECT-1 [8] ran it across continents on machines from several providers. In those systems the providers are known and trusted, every worker runs in lockstep, and the result of a round is an all-reduce.

CrowdGPT differs on all three counts. Its volunteers are anonymous and their hardware varies from data-centre cards to laptops, so it verifies work by replication instead of trusting it, and it merges each pool on arrival instead of waiting for a round. Asynchronous local SGD for language models [2] showed that server momentum is exactly what goes wrong when updates arrive stale, and proposed delaying the momentum update. CrowdGPT uses the older remedy of scaling a stale update down, in the spirit of the staleness functions of FedAsync [9], and keeps the momentum. Photon [10] reports that federated pretraining tolerates small client batches with high learning rates, which matches the regime here, where each task is a few dozen AdamW steps on small batches.

On compression, SparseLoCo [3] sends top-k entries with error feedback and 2-bit values, and replaces the outer momentum with the error-feedback accumulator itself. CrowdGPT uses the same chunked top-k and 2-bit values, but carries no residual between tasks and keeps server-side momentum. Earlier volunteer-computing work such as collaborative training in open groups [11] and SWARM parallelism [12] faced the same mix of unreliable peers and slow links, with different answers for splitting the model. Robust aggregation rules such as Krum [13], which an earlier version of the server used for pools of three, defend against a minority of bad deltas, but they need several deltas per task, which pools of two do not have.

## 13. Reproducing and inspecting

Everything above is in the two repositories. The useful starting points in `server.py` are `MODEL_CONFIG`, `CROSS_CHECK`, `MATCHMAKING`, `FL_CONFIG` and `HARDEN`, the functions `_server_lr`, `_stale_pool_scale`, `_legacy_cross_check_cohort` and `apply_round_aggregation`, and the module `outer_step.py`. On the client side they are the training loop in `crowdgpt/client/training/` and the codec in `crowdgpt/client/transfer/` (`sparse_delta.py`, `delta_codec.py`). The release manifest is `docs/version.txt`.

The figures are LaTeX sources in `docs/paper/figures/`, drawn with TikZ and pgfplots, and `docs/paper/build.sh` turns them into the SVG files used here. `docs/paper/make_data.py` fetches a fresh snapshot. The data behind them is a snapshot taken on 19 December 2026 from the public endpoints `/api/loss_history`, `/api/public_log` and `/api/stats`, kept in `docs/paper/data/` so that the figures can be rebuilt exactly. Corrections are welcome as issues or pull requests.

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
