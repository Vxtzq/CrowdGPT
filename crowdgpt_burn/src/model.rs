//! The CrowdGPT model in Burn, with the same shapes as client.py, and its
//! training step.
//!
//! The step fits a 4 GB GPU: the forward keeps only block inputs and the
//! backward recomputes one block at a time; the loss runs in chunks, each with
//! its own backward; the tied embedding/readout, the engram and the optimizers
//! stay in host RAM.

use std::cell::Cell;
use std::time::Instant;

use burn::tensor::activation::{silu, softmax};
use burn::tensor::module::{attention, layer_norm, linear};
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Bool, Device, Gradients, Tensor, TensorData};

use crate::engram::Engram;
use crate::head::Head;

/// How the work is split. It changes speed and memory, not the result.
#[derive(Clone, Copy)]
pub struct Chunks {
    /// Vocabulary rows on the device at once; 0 means all of them.
    pub vocab: usize,
    /// Positions per loss chunk.
    pub loss: usize,
    /// Positions per readout job.
    pub job_rows: usize,
    /// Query positions per attention job; 0 means Burn's own attention.
    pub attn: usize,
}

impl Default for Chunks {
    /// As in client.py, except the vocabulary: 96 MB slices.
    fn default() -> Self {
        Self { vocab: 16_384, loss: 256, job_rows: 64, attn: 64 }
    }
}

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
    /// 0 drops the engram, as `--no-engram` does in client.py.
    pub engram_rows: usize,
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
            engram_rows: 227_865,
        }
    }
}

impl ModelConfig {
    /// A toy model; its sizes leave partial chunks, and token pairs that share an
    /// engram row, on purpose.
    pub const TINY: Self = Self {
        vocab_size: 1000,
        dim: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 16,
        mlp_hidden: 128,
        max_seq_len: 130,
        engram_rows: 200,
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
    pub fn uniform(&mut self, bound: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (2.0 * unit - 1.0) * bound
    }

    /// Box-Muller, mean 0.
    pub fn normal(&mut self, std: f32) -> f32 {
        let mut unit = || ((self.next_u64() >> 40) as f32 + 0.5) / (1u64 << 24) as f32;
        (-2.0 * unit().ln()).sqrt() * (std::f32::consts::TAU * unit()).cos() * std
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

/// fp32 weights and AdamW moments, in host RAM.
pub struct Master {
    name: String,
    pub weights: Vec<f32>,
    exp_avg: Vec<f32>,
    exp_avg_sq: Vec<f32>,
}

impl Master {
    pub fn new(name: String, weights: Vec<f32>) -> Self {
        let n = weights.len();
        Self { name, weights, exp_avg: vec![0.0; n], exp_avg_sq: vec![0.0; n] }
    }

    pub fn apply(&mut self, grad: &[f32], opt: &AdamW, step: u32) {
        assert_eq!(grad.len(), self.weights.len(), "{}", self.name);
        adamw(&mut self.weights, grad, &mut self.exp_avg, &mut self.exp_avg_sq, opt, step);
    }
}

/// A parameter with a working copy and this step's gradient on the device.
pub struct Param {
    master: Master,
    value: Tensor<1>,
    grad: Option<Tensor<1>>,
}

impl Param {
    fn new(name: String, weights: Vec<f32>, device: &Device) -> Self {
        let value = upload(&weights, device);
        Self { master: Master::new(name, weights), value, grad: None }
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
        self.master.weights.len()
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
        self.master.apply(data.as_slice::<f32>().expect("fp32 gradient"), opt, step);
        self.value = upload(&self.master.weights, device);
    }
}

pub fn upload(values: &[f32], device: &Device) -> Tensor<1> {
    Tensor::from_data(TensorData::new(values.to_vec(), [values.len()]), device)
}

/// Elements per host thread, and never so few that threads cost more than they save.
fn thread_chunk(len: usize) -> usize {
    len.div_ceil(std::thread::available_parallelism().map_or(1, |n| n.get())).max(1 << 16)
}

pub fn add_assign(total: &mut [f32], part: &[f32]) {
    assert_eq!(total.len(), part.len());
    let chunk = thread_chunk(total.len());
    std::thread::scope(|scope| {
        for (total, part) in total.chunks_mut(chunk).zip(part.chunks(chunk)) {
            scope.spawn(move || total.iter_mut().zip(part).for_each(|(total, part)| *total += part));
        }
    });
}

/// torch's single-tensor AdamW, across host threads.
fn adamw(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], opt: &AdamW, step: u32) {
    let bias_correction1 = 1.0 - opt.beta1.powi(step as i32);
    let bias_correction2_sqrt = (1.0 - opt.beta2.powi(step as i32)).sqrt() as f32;
    let step_size = (opt.lr / bias_correction1) as f32;
    let decay = (1.0 - opt.lr * opt.weight_decay) as f32;
    let (beta1, beta2, eps) = (opt.beta1 as f32, opt.beta2 as f32, opt.eps as f32);
    let chunk = thread_chunk(p.len());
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

/// What depends only on the positions: RoPE as `[1, 1, seq, head_dim]`, and the
/// causal mask of each attention chunk.
struct Positions {
    cos: Tensor<4>,
    sin: Tensor<4>,
    masks: Vec<Tensor<4, Bool>>,
}

impl Positions {
    fn new(head_dim: usize, seq: usize, attn_chunk: usize, device: &Device) -> Self {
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
        let starts = if attn_chunk == 0 { (0..0).step_by(1) } else { (0..seq).step_by(attn_chunk) };
        let masks = starts.map(|start| causal_mask(start, (start + attn_chunk).min(seq), device)).collect();
        Self {
            cos: Tensor::from_data(TensorData::new(cos, shape), device),
            sin: Tensor::from_data(TensorData::new(sin, shape), device),
            masks,
        }
    }
}

/// True where queries `start..end` must not look at keys `0..end`.
fn causal_mask(start: usize, end: usize, device: &Device) -> Tensor<4, Bool> {
    let future: Vec<bool> = (start..end).flat_map(|row| (0..end).map(move |column| column > row)).collect();
    Tensor::from_data(TensorData::new(future, [1, 1, end - start, end]), device)
}

/// `_chunked_attn`: a chunk of queries only needs the keys up to its end.
fn chunked_attention(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, masks: &[Tensor<4, Bool>]) -> Tensor<4> {
    let scale = (q.dims()[3] as f64).sqrt().recip();
    let mut start = 0;
    let chunks = masks.iter().map(|mask| {
        let [_, _, len, end] = mask.dims();
        let scores = q.clone().narrow(2, start, len).matmul(k.clone().narrow(2, 0, end).swap_dims(2, 3));
        start = end;
        let weights = softmax(scores.mul_scalar(scale).mask_fill(mask.clone(), f32::NEG_INFINITY), 3);
        weights.matmul(v.clone().narrow(2, 0, end))
    });
    Tensor::cat(chunks.collect(), 2)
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
    fn forward(self, config: &ModelConfig, x: Tensor<3>, positions: &Positions) -> Tensor<3> {
        let ModelConfig { dim, n_heads, n_kv_heads, head_dim, .. } = *config;
        let [b, t, _] = x.dims();
        let h = layer_norm(x.clone(), self.ln1_w, Some(self.ln1_b), LN_EPS);
        let q = proj(h.clone(), self.wq).reshape([b, t, n_heads, head_dim]).swap_dims(1, 2);
        let k = proj(h.clone(), self.wk).reshape([b, t, n_kv_heads, head_dim]).swap_dims(1, 2);
        let v = proj(h, self.wv).reshape([b, t, n_kv_heads, head_dim]).swap_dims(1, 2);
        let (cos, sin) = (positions.cos.clone(), positions.sin.clone());
        let q = q.clone().mul(cos.clone()).add(rotate_half(q).mul(sin.clone()));
        let k = k.clone().mul(cos).add(rotate_half(k).mul(sin));
        let (k, v) = (expand_kv(k, n_heads), expand_kv(v, n_heads));
        let o = if positions.masks.is_empty() {
            let options = AttentionModuleOptions { is_causal: true, ..Default::default() };
            attention(q, k, v, None, None, options)
        } else {
            chunked_attention(q, k, v, &positions.masks)
        };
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

pub struct Model {
    config: ModelConfig,
    head: Head,
    engram: Option<Engram>,
    blocks: Vec<BlockParams>,
    ln_f_w: Param,
    ln_f_b: Param,
    positions: Positions,
    chunks: Chunks,
    device: Device,
    opt: AdamW,
    step: u32,
    /// Largest reserved device memory seen; sampled between stages, so a lower bound.
    pub peak_reserved: Option<u64>,
    pub trace: Trace,
}

impl Model {
    pub fn init(config: ModelConfig, seq: usize, chunks: Chunks, device: &Device, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let head = Head::init(config.vocab_size, config.dim, chunks.vocab, &mut rng, device);
        let blocks = (0..config.n_layers).map(|i| BlockParams::init(&config, i, &mut rng, device)).collect();
        // Drawn last, so the other weights don't depend on it.
        let engram = (config.engram_rows > 0).then(|| Engram::init(config.engram_rows, config.dim, &mut rng));
        Self {
            config,
            head,
            engram,
            blocks,
            ln_f_w: Param::constant("ln_f.weight".into(), config.dim, 1.0, device),
            ln_f_b: Param::constant("ln_f.bias".into(), config.dim, 0.0, device),
            positions: Positions::new(config.head_dim, seq, chunks.attn, device),
            chunks,
            device: device.clone(),
            opt: AdamW::default(),
            step: 0,
            peak_reserved: None,
            trace: Trace::from_env(device),
        }
    }

    pub fn num_params(&self) -> usize {
        let engram = self.engram.as_ref().map_or(0, Engram::numel);
        self.head.numel() + engram + self.params().map(Param::numel).sum::<usize>()
    }

    /// `named_parameters()` order after the head and the engram.
    fn params(&self) -> impl Iterator<Item = &Param> {
        self.blocks.iter().flat_map(|block| block.params.iter()).chain([&self.ln_f_w, &self.ln_f_b])
    }

    fn params_mut(&mut self) -> impl Iterator<Item = &mut Param> {
        self.blocks
            .iter_mut()
            .flat_map(|block| block.params.iter_mut())
            .chain([&mut self.ln_f_w, &mut self.ln_f_b])
    }

    /// One optimizer step with `_fwl`'s loss; returns the loss before the update.
    pub fn train_step(&mut self, tokens: &[i64], targets: &[i64], batch: usize) -> f32 {
        let loss = self.backward(tokens, targets, batch);
        self.optimize();
        loss
    }

    /// Accumulates the gradients of one batch; `tokens` is `[batch, seq]`, row-major.
    fn backward(&mut self, tokens: &[i64], targets: &[i64], batch: usize) -> f32 {
        let Chunks { loss: loss_chunk, job_rows, .. } = self.chunks;
        let seq = tokens.len() / batch;
        let config = self.config;
        let dim = config.dim;
        let step_no = self.step + 1;

        // Forward without a graph; block inputs kept for the recompute.
        let mut embedded = self.head.embed(tokens);
        if let Some(engram) = &self.engram {
            engram.add_to(&mut embedded, tokens, seq);
        }
        let mut x = Tensor::from_data(TensorData::new(embedded, [batch, seq, dim]), &self.device);
        let mut inputs = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            inputs.push(x.clone());
            x = block.values(&config).forward(&config, x, &self.positions);
        }
        let hidden = layer_norm(x.clone(), self.ln_f_w.value.clone(), Some(self.ln_f_b.value.clone()), LN_EPS);
        self.trace.mark(format_args!("step {step_no}: forward ({} blocks, final norm)", self.blocks.len()));
        sample_memory(&self.device, &mut self.peak_reserved);

        // Loss per chunk, each with its own backward: logits are never recomputed.
        let scale = 1.0 / tokens.len() as f32;
        let mut loss = 0.0;
        let mut hidden_grads = Vec::new();
        for start in (0..seq).step_by(loss_chunk) {
            let len = loss_chunk.min(seq - start);
            let rows = hidden.clone().narrow(1, start, len).reshape([batch * len, dim]);
            let row_targets: Vec<i64> =
                targets.chunks(seq).flat_map(|sequence| sequence[start..start + len].iter().copied()).collect();
            let (part, grad) = self.head.loss_backward(rows, &row_targets, scale, job_rows);
            loss += part;
            hidden_grads.push(grad.reshape([batch, len, dim]));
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
            let out = BlockTensors::from_flat(&config, leaves.clone()).forward(&config, x_leaf.clone(), &self.positions);
            let mut grads = out.mul(grad).sum().backward();
            block.accumulate(&leaves, &mut grads);
            grad = x_leaf.grad_remove(&mut grads).expect("gradient of the block's input");
            self.trace.mark(format_args!("step {step_no}: block {index} recompute and backward"));
            sample_memory(&self.device, &mut self.peak_reserved);
        }

        let data = grad.into_data();
        let grad = data.as_slice::<f32>().expect("fp32 gradient");
        self.head.embed_backward(tokens, grad);
        if let Some(engram) = &mut self.engram {
            engram.backward(tokens, seq, grad);
        }
        self.trace.mark(format_args!("step {step_no}: embedding backward, loss {loss:.6}"));
        loss
    }

    fn optimize(&mut self) {
        self.step += 1;
        let (opt, step, device) = (self.opt, self.step, self.device.clone());
        self.head.apply(&opt, step);
        if let Some(engram) = &mut self.engram {
            engram.apply(opt.lr, step);
        }
        for param in self.params_mut() {
            param.apply(&opt, step, &device);
        }
        self.trace.mark(format_args!("step {step}: optimizers on the host and upload"));
    }
}

fn sample_memory(device: &Device, peak: &mut Option<u64>) {
    if let Some(usage) = device.memory_pool_usage() {
        *peak = Some(peak.map_or(usage.bytes_reserved, |seen| seen.max(usage.bytes_reserved)));
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Int;
    use burn::tensor::activation::log_softmax;
    use burn::tensor::module::embedding;

    use super::*;

    const TINY: ModelConfig = ModelConfig::TINY;
    const BATCH: usize = 2;

    fn batch() -> (Vec<i64>, Vec<i64>) {
        let mut rng = SplitMix64::new(1);
        let mut draw =
            || (0..BATCH * TINY.max_seq_len).map(|_| rng.below(TINY.vocab_size as u64) as i64).collect::<Vec<_>>();
        (draw(), draw())
    }

    fn ids(values: &[i64], shape: [usize; 2], device: &Device) -> Tensor<2, Int> {
        Tensor::from_data(TensorData::new(values.to_vec(), shape), device)
    }

    /// Written apart from `Engram::rows`, as a check on it.
    fn engram_rows(tokens: &[i64]) -> Vec<i64> {
        (0..tokens.len())
            .map(|i| {
                let previous = if i % TINY.max_seq_len == 0 { 0 } else { tokens[i - 1] };
                (previous * 1_000_003 + tokens[i]) % TINY.engram_rows as i64
            })
            .collect()
    }

    fn floats<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        tensor.into_data().as_slice::<f32>().unwrap().to_vec()
    }

    fn assert_close(what: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{what}");
        let scale = want.iter().fold(0f32, |max, x| max.max(x.abs()));
        let error = got.iter().zip(want).fold(0f32, |max, (a, b)| max.max((a - b).abs()));
        assert!(scale > 0.0 && error <= 1e-4 * scale, "{what}: error {error} against {scale}");
    }

    #[test]
    fn untrained_model_guesses_uniformly() {
        let mut model = Model::init(TINY, TINY.max_seq_len, Chunks::default(), &Device::flex(), 0);
        let (tokens, targets) = batch();
        let loss = model.train_step(&tokens, &targets, BATCH);
        assert!((loss - (TINY.vocab_size as f32).ln()).abs() < 0.5, "loss {loss}");
    }

    #[test]
    fn step_updates_only_touched_engram_rows() {
        let mut model = Model::init(TINY, TINY.max_seq_len, Chunks::default(), &Device::flex(), 0);
        let weights = |model: &Model| model.engram.as_ref().unwrap().weights().to_vec();
        let (tokens, targets) = batch();
        let touched = engram_rows(&tokens);
        let before = weights(&model);
        model.train_step(&tokens, &targets, BATCH);
        let after = weights(&model);
        for (row, (before, after)) in before.chunks(TINY.dim).zip(after.chunks(TINY.dim)).enumerate() {
            assert_eq!(before != after, touched.contains(&(row as i64)), "row {row}");
        }
    }

    /// Whatever the chunks, the staged backward equals autodiff over the whole model.
    #[test]
    fn gradients_match_autodiff() {
        let device = Device::flex();
        let (tokens, targets) = batch();
        let whole = Positions::new(TINY.head_dim, TINY.max_seq_len, 0, &device);
        for chunks in [
            Chunks::default(),
            Chunks { vocab: 0, loss: 256, job_rows: 64, attn: 0 },
            Chunks { vocab: 300, loss: 100, job_rows: 37, attn: 33 },
            Chunks { vocab: 1, loss: 7, job_rows: 1, attn: 1 },
            Chunks { vocab: 1000, loss: 64, job_rows: 1000, attn: 1000 },
        ] {
            let mut model = Model::init(TINY, TINY.max_seq_len, chunks, &device, 0);
            let loss = model.backward(&tokens, &targets, BATCH);

            let shape = [BATCH, TINY.max_seq_len];
            let wte = upload(&model.head.weights(), &device).autodiff().require_grad();
            let table = wte.clone().reshape([TINY.vocab_size, TINY.dim]);
            let leaves: Vec<_> = model.blocks.iter().map(BlockParams::leaves).collect();
            let (norm_w, norm_b) = (model.ln_f_w.leaf(), model.ln_f_b.leaf());
            let engram = model.engram.as_ref().expect("TINY has an engram");
            let engram_w = upload(engram.weights(), &device).autodiff().require_grad();
            let engram_table = engram_w.clone().reshape([TINY.engram_rows, TINY.dim]);
            let memory = embedding(engram_table, ids(&engram_rows(&tokens), shape, &device));
            let mut x = embedding(table.clone(), ids(&tokens, shape, &device)).add(memory);
            for leaves in &leaves {
                x = BlockTensors::from_flat(&TINY, leaves.clone()).forward(&TINY, x, &whole);
            }
            let hidden = layer_norm(x, norm_w.clone(), Some(norm_b.clone()), LN_EPS);
            let logits = hidden.reshape([tokens.len(), TINY.dim]).matmul(table.transpose());
            let target = ids(&targets, [targets.len(), 1], &device);
            let want = log_softmax(logits, 1).gather(1, target).mean().neg();
            let grads = want.backward();

            assert_close("loss", &[loss], &[want.into_scalar::<f32>()]);
            assert_close("wte", &model.head.grad(), &floats(wte.grad(&grads).unwrap()));
            assert_close("engram", &engram.grad(), &floats(engram_w.grad(&grads).unwrap()));
            let want = leaves.iter().flatten().chain([&norm_w, &norm_b]);
            for (param, leaf) in model.params().zip(want) {
                let got = floats(param.grad.clone().expect("a gradient"));
                assert_close(&param.master.name, &got, &floats(leaf.grad(&grads).unwrap()));
            }
        }
    }
}
