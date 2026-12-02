//! The CrowdGPT model in Burn, with the same shapes as client.py, and its
//! training step.
//!
//! The step fits a 4 GB GPU: the forward keeps only block inputs and the
//! backward recomputes one block at a time; the loss runs in chunks, each with
//! its own backward; the tied embedding/readout lives in vocabulary slices, so
//! no GPU job spans the whole table; AdamW stays in host RAM. No engram yet.

use std::cell::Cell;
use std::time::Instant;

use burn::tensor::activation::silu;
use burn::tensor::module::{attention, embedding, layer_norm, linear};
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Device, Gradients, Int, Tensor, TensorData};

/// As in client.py.
pub const LOSS_CHUNK: usize = 256;
/// Rows per vocabulary slice: 96 MB at fp32.
pub const VOCAB_CHUNK: usize = 16_384;
/// `_chunk_ce`'s `pos_step`.
const POS_STEP: usize = 64;
/// `nn.LayerNorm`'s default.
const LN_EPS: f64 = 1e-5;
const ROPE_BASE: f32 = 10_000.0;

/// The model's shapes; the default is the one the network trains.
#[derive(Clone, Copy)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    pub max_seq_len: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            vocab_size: 151_669,
            dim: 1536,
            n_layers: 24,
            n_heads: 16,
            n_kv_heads: 4,
            head_dim: 96,
            mlp_hidden: 2560,
            max_seq_len: 2048,
        }
    }
}

impl ModelConfig {
    /// A toy model; its sizes leave partial chunks on purpose.
    pub const TINY: Self = Self {
        vocab_size: 1000,
        dim: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 16,
        mlp_hidden: 128,
        max_seq_len: 130,
    };
}

/// Per-stage progress on stderr when `CROWDGPT_BURN_TRACE=1`. Each line first
/// waits for the device, so after a stall the last line is the last stage that
/// finished. Never measure throughput with it on.
pub struct Trace {
    device: Option<Device>,
    start: Instant,
    last: Cell<Instant>,
}

impl Trace {
    fn from_env(device: &Device) -> Self {
        let on = std::env::var("CROWDGPT_BURN_TRACE").is_ok_and(|value| value == "1");
        let now = Instant::now();
        Self { device: on.then(|| device.clone()), start: now, last: Cell::new(now) }
    }

    pub fn enabled(&self) -> bool {
        self.device.is_some()
    }

    pub fn mark(&self, what: impl std::fmt::Display) {
        let Some(device) = &self.device else { return };
        if let Err(error) = device.sync() {
            eprintln!("[trace] device failed while finishing: {what}: {error:?}");
            panic!("device failed: {error:?}");
        }
        let now = Instant::now();
        eprintln!(
            "[trace {:>9.3}s +{:>8.3}s] {what}",
            (now - self.start).as_secs_f64(),
            (now - self.last.get()).as_secs_f64()
        );
        self.last.set(now);
    }
}

/// Host-side generator, so every device gets the same weights and tokens.
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[-bound, bound)`.
    fn uniform(&mut self, bound: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (2.0 * unit - 1.0) * bound
    }

    /// Uniform in `[0, n)`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// As `_build_optimizers` sets it up.
#[derive(Clone, Copy)]
pub struct AdamW {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
}

impl Default for AdamW {
    fn default() -> Self {
        Self { lr: 1e-4, beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.01 }
    }
}

/// Master weights and AdamW moments in host RAM; working copy and this step's
/// gradient on the device.
pub struct Param {
    pub name: String,
    master: Vec<f32>,
    exp_avg: Vec<f32>,
    exp_avg_sq: Vec<f32>,
    value: Tensor<1>,
    grad: Option<Tensor<1>>,
}

impl Param {
    fn new(name: String, master: Vec<f32>, device: &Device) -> Self {
        let n = master.len();
        let value = upload(&master, device);
        Self { name, master, exp_avg: vec![0.0; n], exp_avg_sq: vec![0.0; n], value, grad: None }
    }

    /// `nn.Linear`'s default init.
    fn uniform(name: String, shape: [usize; 2], rng: &mut SplitMix64, device: &Device) -> Self {
        let bound = 1.0 / (shape[1] as f32).sqrt();
        let master = (0..shape[0] * shape[1]).map(|_| rng.uniform(bound)).collect();
        Self::new(name, master, device)
    }

    fn constant(name: String, len: usize, fill: f32, device: &Device) -> Self {
        Self::new(name, vec![fill; len], device)
    }

    pub fn numel(&self) -> usize {
        self.master.len()
    }

    /// Each backward needs a fresh leaf.
    fn leaf(&self) -> Tensor<1> {
        self.value.clone().autodiff().require_grad()
    }

    fn accumulate(&mut self, leaf: &Tensor<1>, grads: &mut Gradients) {
        let Some(grad) = leaf.grad_remove(grads) else { return };
        self.grad = Some(match self.grad.take() {
            Some(total) => total.add(grad),
            None => grad,
        });
    }

    /// AdamW on the host, then re-upload. Like torch, no gradient means no update.
    fn apply(&mut self, opt: &AdamW, step: u32, device: &Device) {
        let Some(grad) = self.grad.take() else { return };
        let data = grad.into_data();
        let grad = data
            .as_slice::<f32>()
            .unwrap_or_else(|e| panic!("{}: gradient is not fp32 ({e:?})", self.name));
        adamw(&mut self.master, grad, &mut self.exp_avg, &mut self.exp_avg_sq, opt, step);
        self.value = upload(&self.master, device);
    }
}

fn upload(values: &[f32], device: &Device) -> Tensor<1> {
    Tensor::from_data(TensorData::new(values.to_vec(), [values.len()]), device)
}

/// torch's single-tensor AdamW, across host threads.
fn adamw(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], opt: &AdamW, step: u32) {
    let bias_correction1 = 1.0 - opt.beta1.powi(step as i32);
    let bias_correction2_sqrt = (1.0 - opt.beta2.powi(step as i32)).sqrt() as f32;
    let step_size = (opt.lr / bias_correction1) as f32;
    let decay = (1.0 - opt.lr * opt.weight_decay) as f32;
    let (beta1, beta2, eps) = (opt.beta1 as f32, opt.beta2 as f32, opt.eps as f32);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let chunk = p.len().div_ceil(threads).max(1 << 16);
    std::thread::scope(|scope| {
        let parts = p.chunks_mut(chunk).zip(g.chunks(chunk)).zip(m.chunks_mut(chunk)).zip(v.chunks_mut(chunk));
        for (((p, g), m), v) in parts {
            scope.spawn(move || {
                for i in 0..p.len() {
                    p[i] *= decay;
                    m[i] = beta1 * m[i] + (1.0 - beta1) * g[i];
                    v[i] = beta2 * v[i] + (1.0 - beta2) * g[i] * g[i];
                    p[i] -= step_size * m[i] / (v[i].sqrt() / bias_correction2_sqrt + eps);
                }
            });
        }
    });
}

/// `precompute_freqs`, shaped `[1, 1, seq, head_dim]` to broadcast.
struct Rope {
    cos: Tensor<4>,
    sin: Tensor<4>,
}

impl Rope {
    fn new(head_dim: usize, seq: usize, device: &Device) -> Self {
        let half = head_dim / 2;
        let (mut cos, mut sin) = (Vec::with_capacity(seq * head_dim), Vec::with_capacity(seq * head_dim));
        for t in 0..seq {
            for i in 0..head_dim {
                let inv = 1.0 / ROPE_BASE.powf((2 * (i % half)) as f32 / head_dim as f32);
                let angle = t as f32 * inv;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        let shape = [1, 1, seq, head_dim];
        Self {
            cos: Tensor::from_data(TensorData::new(cos, shape), device),
            sin: Tensor::from_data(TensorData::new(sin, shape), device),
        }
    }
}

fn rotate_half(x: Tensor<4>) -> Tensor<4> {
    let half = x.dims()[3] / 2;
    let first = x.clone().narrow(3, 0, half);
    let second = x.narrow(3, half, half);
    Tensor::cat(vec![second.neg(), first], 3)
}

/// `F.linear`: weights keep PyTorch's `[out, in]` layout, which is the server's.
fn proj(x: Tensor<3>, w: Tensor<2>) -> Tensor<3> {
    linear(x, w.transpose(), None)
}

/// Each key/value head serves `n_heads / n_kv_heads` query heads, in
/// `_expand_kv`'s order.
fn expand_kv(x: Tensor<4>, n_heads: usize) -> Tensor<4> {
    let [b, kv, t, d] = x.dims();
    x.unsqueeze_dim::<5>(2).repeat_dim(2, n_heads / kv).reshape([b, n_heads, t, d])
}

/// Plain copies for the forward, autodiff leaves for the recompute.
struct BlockTensors {
    ln1_w: Tensor<1>,
    ln1_b: Tensor<1>,
    wq: Tensor<2>,
    wk: Tensor<2>,
    wv: Tensor<2>,
    wo: Tensor<2>,
    ln2_w: Tensor<1>,
    ln2_b: Tensor<1>,
    w1: Tensor<2>,
    w2: Tensor<2>,
    w3: Tensor<2>,
}

impl BlockTensors {
    /// `flat` in `Block.named_parameters()` order.
    fn from_flat(config: &ModelConfig, flat: [Tensor<1>; 11]) -> Self {
        let ModelConfig { dim, n_heads, n_kv_heads, head_dim, mlp_hidden, .. } = *config;
        let [ln1_w, ln1_b, wq, wk, wv, wo, ln2_w, ln2_b, w1, w2, w3] = flat;
        Self {
            ln1_w,
            ln1_b,
            wq: wq.reshape([n_heads * head_dim, dim]),
            wk: wk.reshape([n_kv_heads * head_dim, dim]),
            wv: wv.reshape([n_kv_heads * head_dim, dim]),
            wo: wo.reshape([dim, dim]),
            ln2_w,
            ln2_b,
            w1: w1.reshape([mlp_hidden, dim]),
            w2: w2.reshape([mlp_hidden, dim]),
            w3: w3.reshape([dim, mlp_hidden]),
        }
    }

    /// `Block.forward`.
    fn forward(self, config: &ModelConfig, x: Tensor<3>, rope: &Rope) -> Tensor<3> {
        let ModelConfig { dim, n_heads, n_kv_heads, head_dim, .. } = *config;
        let [b, t, _] = x.dims();
        let h = layer_norm(x.clone(), self.ln1_w, Some(self.ln1_b), LN_EPS);
        let q = proj(h.clone(), self.wq).reshape([b, t, n_heads, head_dim]).swap_dims(1, 2);
        let k = proj(h.clone(), self.wk).reshape([b, t, n_kv_heads, head_dim]).swap_dims(1, 2);
        let v = proj(h, self.wv).reshape([b, t, n_kv_heads, head_dim]).swap_dims(1, 2);
        let cos = rope.cos.clone().narrow(2, 0, t);
        let sin = rope.sin.clone().narrow(2, 0, t);
        let q = q.clone().mul(cos.clone()).add(rotate_half(q).mul(sin.clone()));
        let k = k.clone().mul(cos).add(rotate_half(k).mul(sin));
        let options = AttentionModuleOptions { is_causal: true, ..Default::default() };
        let o = attention(q, expand_kv(k, n_heads), expand_kv(v, n_heads), None, None, options);
        let x = x.add(proj(o.swap_dims(1, 2).reshape([b, t, dim]), self.wo));
        let h = layer_norm(x.clone(), self.ln2_w, Some(self.ln2_b), LN_EPS);
        let gate = silu(proj(h.clone(), self.w1));
        x.add(proj(gate.mul(proj(h, self.w2)), self.w3))
    }
}

/// In `Block.named_parameters()` order, the server's layout.
pub struct BlockParams {
    params: [Param; 11],
}

impl BlockParams {
    fn init(config: &ModelConfig, index: usize, rng: &mut SplitMix64, device: &Device) -> Self {
        let ModelConfig { dim, n_heads, n_kv_heads, head_dim, mlp_hidden, .. } = *config;
        let name = |part: &str| format!("blocks.{index}.{part}");
        Self {
            params: [
                Param::constant(name("ln_1.weight"), dim, 1.0, device),
                Param::constant(name("ln_1.bias"), dim, 0.0, device),
                Param::uniform(name("attn.wq.weight"), [n_heads * head_dim, dim], rng, device),
                Param::uniform(name("attn.wk.weight"), [n_kv_heads * head_dim, dim], rng, device),
                Param::uniform(name("attn.wv.weight"), [n_kv_heads * head_dim, dim], rng, device),
                Param::uniform(name("attn.wo.weight"), [dim, dim], rng, device),
                Param::constant(name("ln_2.weight"), dim, 1.0, device),
                Param::constant(name("ln_2.bias"), dim, 0.0, device),
                Param::uniform(name("mlp.w1.weight"), [mlp_hidden, dim], rng, device),
                Param::uniform(name("mlp.w2.weight"), [mlp_hidden, dim], rng, device),
                Param::uniform(name("mlp.w3.weight"), [dim, mlp_hidden], rng, device),
            ],
        }
    }

    fn values(&self, config: &ModelConfig) -> BlockTensors {
        BlockTensors::from_flat(config, std::array::from_fn(|i| self.params[i].value.clone()))
    }

    fn leaves(&self) -> [Tensor<1>; 11] {
        std::array::from_fn(|i| self.params[i].leaf())
    }

    fn accumulate(&mut self, leaves: &[Tensor<1>; 11], grads: &mut Gradients) {
        for (param, leaf) in self.params.iter_mut().zip(leaves) {
            param.accumulate(leaf, grads);
        }
    }
}

/// `(start, len)` ranges of `chunk` rows; 0 means a single slice.
fn vocab_slices(vocab_size: usize, chunk: usize) -> Vec<(usize, usize)> {
    let chunk = if chunk == 0 { vocab_size } else { chunk.min(vocab_size) };
    (0..vocab_size).step_by(chunk).map(|start| (start, chunk.min(vocab_size - start))).collect()
}

/// Each id's row inside the slice (clamped) and a 0/1 mask of the ids in it.
fn slice_ids<const D: usize>(ids: Tensor<D, Int>, start: usize, len: usize) -> (Tensor<D, Int>, Tensor<D>) {
    let local = ids.sub_scalar(start as i64);
    let inside = local.clone().greater_equal_elem(0).bool_and(local.clone().lower_elem(len as i64)).float();
    (local.clamp(0, len as i64 - 1), inside)
}

/// `F.embedding` over vocabulary slices.
fn embed(table: &[(usize, Tensor<2>)], tokens: &Tensor<2, Int>) -> Tensor<3> {
    let mut out: Option<Tensor<3>> = None;
    for (start, rows) in table {
        let (local, inside) = slice_ids(tokens.clone(), *start, rows.dims()[0]);
        let part = embedding(rows.clone(), local).mul(inside.unsqueeze_dim::<3>(2));
        out = Some(match out {
            Some(total) => total.add(part),
            None => part,
        });
    }
    out.expect("the vocabulary has at least one slice")
}

/// Summed cross-entropy, one vocabulary slice at a time. Exact: the slices'
/// log-sum-exps combine into the full one; the shifts are detached constants.
fn sliced_nll(hidden: Tensor<2>, readout: &[(usize, Tensor<2>)], targets: Tensor<2, Int>) -> Tensor<1> {
    let mut slice_lse = Vec::with_capacity(readout.len());
    let mut target_logit: Option<Tensor<2>> = None;
    for (start, rows) in readout {
        let logits = hidden.clone().matmul(rows.clone().transpose());
        let shift = logits.clone().max_dim(1).detach();
        slice_lse.push(logits.clone().sub(shift.clone()).exp().sum_dim(1).log().add(shift));
        let (local, inside) = slice_ids(targets.clone(), *start, rows.dims()[0]);
        let picked = logits.gather(1, local).mul(inside);
        target_logit = Some(match target_logit {
            Some(total) => total.add(picked),
            None => picked,
        });
    }
    let slice_lse = Tensor::cat(slice_lse, 1);
    let shift = slice_lse.clone().max_dim(1).detach();
    let lse = slice_lse.sub(shift.clone()).exp().sum_dim(1).log().add(shift);
    lse.sub(target_logit.expect("the vocabulary has at least one slice")).sum()
}

/// `(start, [len, dim])` views of flat slices.
fn table(vocab: &[(usize, usize)], flat: &[Tensor<1>], dim: usize) -> Vec<(usize, Tensor<2>)> {
    vocab.iter().zip(flat).map(|(&(start, len), rows)| (start, rows.clone().reshape([len, dim]))).collect()
}

pub struct Model {
    config: ModelConfig,
    /// The tied embedding/readout, as vocabulary slices in row order (the
    /// server's layout).
    wte: Vec<Param>,
    vocab: Vec<(usize, usize)>,
    blocks: Vec<BlockParams>,
    ln_f_w: Param,
    ln_f_b: Param,
    rope: Rope,
    device: Device,
    opt: AdamW,
    step: u32,
    /// Largest reserved device memory seen; sampled between stages, so a lower bound.
    pub peak_reserved: Option<u64>,
    pub trace: Trace,
}

impl Model {
    pub fn init(config: ModelConfig, seq: usize, vocab_chunk: usize, device: &Device, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        // lm_head's init, as in client.py. Rows are drawn in order, so the
        // weights don't depend on the slicing.
        let bound = 1.0 / (config.dim as f32).sqrt();
        let vocab = vocab_slices(config.vocab_size, vocab_chunk);
        let wte = vocab
            .iter()
            .map(|&(start, len)| {
                let master = (0..len * config.dim).map(|_| rng.uniform(bound)).collect();
                Param::new(format!("wte.weight[{start}:{}]", start + len), master, device)
            })
            .collect();
        let blocks = (0..config.n_layers).map(|i| BlockParams::init(&config, i, &mut rng, device)).collect();
        Self {
            config,
            wte,
            vocab,
            blocks,
            ln_f_w: Param::constant("ln_f.weight".into(), config.dim, 1.0, device),
            ln_f_b: Param::constant("ln_f.bias".into(), config.dim, 0.0, device),
            rope: Rope::new(config.head_dim, seq, device),
            device: device.clone(),
            opt: AdamW::default(),
            step: 0,
            peak_reserved: None,
            trace: Trace::from_env(device),
        }
    }

    pub fn num_params(&self) -> usize {
        self.params().map(Param::numel).sum()
    }

    /// `named_parameters()` order, without the engram.
    fn params(&self) -> impl Iterator<Item = &Param> {
        self.wte
            .iter()
            .chain(self.blocks.iter().flat_map(|block| block.params.iter()))
            .chain([&self.ln_f_w, &self.ln_f_b])
    }

    fn params_mut(&mut self) -> impl Iterator<Item = &mut Param> {
        self.wte
            .iter_mut()
            .chain(self.blocks.iter_mut().flat_map(|block| block.params.iter_mut()))
            .chain([&mut self.ln_f_w, &mut self.ln_f_b])
    }

    fn wte_leaves(&self) -> Vec<Tensor<1>> {
        self.wte.iter().map(Param::leaf).collect()
    }

    fn wte_accumulate(&mut self, leaves: &[Tensor<1>], grads: &mut Gradients) {
        for (param, leaf) in self.wte.iter_mut().zip(leaves) {
            param.accumulate(leaf, grads);
        }
    }

    /// One optimizer step with `_fwl`'s loss; returns the loss before the update.
    pub fn train_step(&mut self, tokens: Tensor<2, Int>, targets: Tensor<2, Int>, loss_chunk: usize) -> f32 {
        let [batch, seq] = tokens.dims();
        let config = self.config;
        let dim = config.dim;
        let step_no = self.step + 1;

        // Forward without a graph; block inputs kept for the recompute.
        let wte_values: Vec<Tensor<1>> = self.wte.iter().map(|param| param.value.clone()).collect();
        let mut x = embed(&table(&self.vocab, &wte_values, dim), &tokens);
        let mut inputs = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            inputs.push(x.clone());
            x = block.values(&config).forward(&config, x, &self.rope);
        }
        let hidden = layer_norm(x.clone(), self.ln_f_w.value.clone(), Some(self.ln_f_b.value.clone()), LN_EPS);
        self.trace.mark(format_args!("step {step_no}: forward ({} blocks, final norm)", self.blocks.len()));
        sample_memory(&self.device, &mut self.peak_reserved);

        // Loss per chunk, each with its own backward: logits are never kept or recomputed.
        let positions = (batch * seq) as f32;
        let mut loss_total: Option<Tensor<1>> = None;
        let mut hidden_grads = Vec::new();
        for start in (0..seq).step_by(loss_chunk) {
            let len = loss_chunk.min(seq - start);
            let h = hidden.clone().narrow(1, start, len).autodiff().require_grad();
            let leaves = self.wte_leaves();
            let readout = table(&self.vocab, &leaves, dim);
            let mut nll: Option<Tensor<1>> = None;
            for offset in (0..len).step_by(POS_STEP) {
                let count = POS_STEP.min(len - offset);
                let rows = h.clone().narrow(1, offset, count).reshape([batch * count, dim]);
                let target = targets.clone().narrow(1, start + offset, count).reshape([batch * count, 1]);
                let part = sliced_nll(rows, &readout, target);
                nll = Some(match nll {
                    Some(total) => total.add(part),
                    None => part,
                });
            }
            let loss = nll.expect("a chunk has at least one position").div_scalar(positions);
            let mut grads = loss.backward();
            self.wte_accumulate(&leaves, &mut grads);
            hidden_grads.push(h.grad_remove(&mut grads).expect("gradient of the chunk's hidden states"));
            let value = loss.without_autodiff();
            loss_total = Some(match loss_total {
                Some(total) => total.add(value),
                None => value,
            });
            self.trace.mark(format_args!("step {step_no}: loss chunk, positions {start}..{}", start + len));
            sample_memory(&self.device, &mut self.peak_reserved);
        }
        let mut grad = Tensor::cat(hidden_grads, 1);

        // Final norm, then the blocks in reverse, each recomputed from its input.
        let x_leaf = x.autodiff().require_grad();
        let (norm_w, norm_b) = (self.ln_f_w.leaf(), self.ln_f_b.leaf());
        let out = layer_norm(x_leaf.clone(), norm_w.clone(), Some(norm_b.clone()), LN_EPS);
        let mut grads = out.mul(grad).sum().backward();
        self.ln_f_w.accumulate(&norm_w, &mut grads);
        self.ln_f_b.accumulate(&norm_b, &mut grads);
        grad = x_leaf.grad_remove(&mut grads).expect("gradient of the final norm's input");
        self.trace.mark(format_args!("step {step_no}: final norm backward"));

        for (index, (block, input)) in self.blocks.iter_mut().zip(inputs).enumerate().rev() {
            let x_leaf = input.autodiff().require_grad();
            let leaves = block.leaves();
            let out = BlockTensors::from_flat(&config, leaves.clone()).forward(&config, x_leaf.clone(), &self.rope);
            let mut grads = out.mul(grad).sum().backward();
            block.accumulate(&leaves, &mut grads);
            grad = x_leaf.grad_remove(&mut grads).expect("gradient of the block's input");
            self.trace.mark(format_args!("step {step_no}: block {index} recompute and backward"));
            sample_memory(&self.device, &mut self.peak_reserved);
        }

        // The tied weight's embedding side.
        let leaves = self.wte_leaves();
        let embedded = embed(&table(&self.vocab, &leaves, dim), &tokens);
        let mut grads = embedded.mul(grad).sum().backward();
        self.wte_accumulate(&leaves, &mut grads);
        self.trace.mark(format_args!("step {step_no}: embedding backward"));

        self.step += 1;
        let (opt, step, device) = (self.opt, self.step, self.device.clone());
        for param in self.params_mut() {
            param.apply(&opt, step, &device);
        }
        let loss = loss_total.expect("a step has at least one position").into_scalar::<f32>();
        self.trace.mark(format_args!("step {step_no}: AdamW on the host and upload, loss {loss:.6}"));
        loss
    }
}

fn sample_memory(device: &Device, peak: &mut Option<u64>) {
    if let Some(usage) = device.memory_pool_usage() {
        *peak = Some(peak.map_or(usage.bytes_reserved, |seen| seen.max(usage.bytes_reserved)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY: ModelConfig = ModelConfig::TINY;

    #[test]
    fn untrained_model_guesses_uniformly() {
        let device = Device::flex();
        let mut model = Model::init(TINY, TINY.max_seq_len, 300, &device, 0);
        let mut rng = SplitMix64::new(1);
        let mut draw = || {
            let ids: Vec<i64> = (0..TINY.max_seq_len).map(|_| rng.below(TINY.vocab_size as u64) as i64).collect();
            Tensor::<2, Int>::from_data(TensorData::new(ids, [1, TINY.max_seq_len]), &device)
        };
        let (tokens, targets) = (draw(), draw());
        let loss = model.train_step(tokens, targets, 100);
        assert!((loss - (TINY.vocab_size as f32).ln()).abs() < 0.5, "loss {loss}");
    }
}
