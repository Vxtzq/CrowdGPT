//! The CrowdGPT model in Burn, with the same shapes as client.py, and its
//! training step.
//!
//! The step fits a 4 GB GPU: the forward keeps only block inputs and the
//! backward recomputes one block at a time; the loss runs in chunks, each with
//! its own backward; the tied embedding/readout, the engram and the optimizers
//! stay in host RAM.

use std::borrow::Cow;
use std::cell::Cell;
use std::io::{self, Write};
use std::time::Instant;

use burn::tensor::activation::{silu, softmax};
use burn::tensor::module::{layer_norm, linear};
use burn::tensor::{Bool, DType, Device, Gradients, Tensor, TensorData};

use crate::engram::Engram;
use crate::flat::{self, Weights};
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
    /// Query positions per attention job; 0 means the whole sequence at once.
    pub attn: usize,
}

/// Compute dtype: bf16 by default on every non-CPU device that supports it
/// (CUDA and Apple Metal), fp32 otherwise (Vulkan, CPUs).
/// `CROWDGPT_BURN_DTYPE=bf16|fp32` overrides it for tests and benchmarks.
pub fn compute_dtype(device: &Device) -> DType {
    if let Ok(raw) = std::env::var("CROWDGPT_BURN_DTYPE") {
        match raw.to_ascii_lowercase().as_str() {
            "bf16" if device.supports_dtype(DType::BF16) => return DType::BF16,
            "fp32" | "f32" => return DType::F32,
            _ => {}
        }
    }
    if !crate::devices::is_cpu(device) && device.supports_dtype(DType::BF16) {
        return DType::BF16;
    }
    DType::F32
}

/// What the client announces as `X-Client-Autocast`.
pub fn autocast(device: &Device) -> &'static str {
    if compute_dtype(device) == DType::BF16 {
        "bf16"
    } else {
        "fp32"
    }
}

impl Default for Chunks {
    /// As in client.py, except the vocabulary: 96 MB slices.
    fn default() -> Self {
        Self {
            vocab: 16_384,
            loss: 256,
            job_rows: 64,
            attn: 64,
        }
    }
}

/// `nn.LayerNorm`'s default.
const LN_EPS: f64 = 1e-5;
const ROPE_BASE: f32 = 10_000.0;

/// The model's shapes; the default is the one the network trains.
#[derive(Clone, Copy, PartialEq, Eq)]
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
    pub const V17: Self = Self {
        vocab_size: 65_536,
        dim: 1536,
        n_layers: 20,
        n_heads: 16,
        n_kv_heads: 4,
        head_dim: 96,
        mlp_hidden: 4352,
        max_seq_len: 4096,
        engram_rows: 683_593,
    };

    pub fn is_v17(&self) -> bool {
        *self == Self::V17
    }

    pub fn for_training(v17: bool, v16: bool) -> Self {
        let legacy = v16
            || std::env::var("CROWDGPT_BURN_V16").as_deref() == Ok("1")
            || (!v17 && std::env::var("CROWDGPT_BURN_V17").as_deref() == Ok("0"));
        if legacy {
            Self::default()
        } else {
            Self::V17
        }
    }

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

    /// Weights in the server's flat vector: the head, the blocks and the final norm.
    pub fn base_numel(&self) -> usize {
        if self.is_v17() {
            return crate::spk3::BASE;
        }
        let Self {
            vocab_size,
            dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            mlp_hidden,
            ..
        } = *self;
        let attention = (n_heads + 2 * n_kv_heads) * head_dim * dim + dim * dim;
        vocab_size * dim + n_layers * (4 * dim + attention + 3 * mlp_hidden * dim) + 2 * dim
    }

    pub fn engram_numel(&self) -> usize {
        self.engram_rows
            * if self.is_v17() {
                crate::v17::ENGRAM_DIM
            } else {
                self.dim
            }
    }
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
        Self {
            device: on.then(|| device.clone()),
            start: now,
            last: Cell::new(now),
        }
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
        Self {
            lr: 1e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

/// When the optimizers run, and how.
#[derive(Clone, Copy)]
pub struct Schedule {
    /// Micro-steps per update.
    pub accum: usize,
    /// Largest norm of the base gradients; the engram's are never clipped.
    pub clip_norm: Option<f64>,
    /// The server's `targetLr`, for the base model and the engram alike.
    pub lr: f64,
    /// Updates over which the lr rises linearly, the server's `targetWarmupSteps`.
    pub warmup: u32,
    /// Share of the embedding's shared shift each update keeps, `_emb_shared_beta`; 1 is off.
    pub emb_shared: f64,
}

impl Schedule {
    /// client.py's, for a task the server sets nothing on.
    pub const CLIENT: Self = Self {
        accum: 32,
        clip_norm: Some(1.0),
        lr: 1e-4,
        warmup: 0,
        emb_shared: 0.1,
    };
}

/// After this many skipped updates the task is abandoned, as `NONFINITE_STEP_LIMIT`.
pub const NONFINITE_STEP_LIMIT: u32 = 3;

/// `_warmup_lr_scale`; `applied` counts the updates done.
pub(crate) fn warmup_scale(applied: u32, warmup: u32) -> f64 {
    if warmup == 0 {
        1.0
    } else {
        (f64::from(applied + 1) / f64::from(warmup)).min(1.0)
    }
}

/// One AdamW update.
#[derive(Clone, Copy)]
pub struct Update {
    opt: AdamW,
    step: u32,
    /// From clipping.
    grad_scale: f32,
}

impl Update {
    /// One v1.7 FP32 step. Engram rows use separate, unclipped moments.
    pub(crate) fn v17_step(step: u32, lr: f64, norm: f64, engram: bool) -> Self {
        let mut opt = AdamW {
            lr,
            ..AdamW::default()
        };
        if engram {
            opt.beta2 = 0.999;
            opt.weight_decay = 0.0;
        }
        Self {
            opt,
            step,
            grad_scale: if engram { 1.0 } else { clip_scale(norm, 1.0) },
        }
    }
}

/// `clip_grad_norm_`'s factor. `clamp` keeps a NaN, as torch does; `min` would not.
fn clip_scale(norm: f64, max_norm: f64) -> f32 {
    (max_norm / (norm + 1e-6)).clamp(0.0, 1.0) as f32
}

/// fp32 weights and AdamW moments, in host RAM.
pub struct Master {
    name: String,
    /// Only matrices decay: `_build_optimizers` spares norms and the embedding.
    decays: bool,
    pub weights: Vec<f32>,
    pub exp_avg: Vec<f32>,
    exp_avg_sq: Vec<f32>,
}

impl Master {
    pub fn new(name: String, weights: Vec<f32>, decays: bool) -> Self {
        let n = weights.len();
        Self {
            name,
            decays,
            weights,
            exp_avg: vec![0.0; n],
            exp_avg_sq: vec![0.0; n],
        }
    }

    pub fn apply(&mut self, grad: &[f32], update: &Update) {
        assert_eq!(grad.len(), self.weights.len(), "{}", self.name);
        adamw(
            &mut self.weights,
            grad,
            &mut self.exp_avg,
            &mut self.exp_avg_sq,
            &Constants::new(update, self.decays),
        );
    }
}

/// Where a parameter lives. The planner picks `Device` or `Host` as client.py
/// does; `Offloaded` is for the layout that keeps every optimizer in host RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Home {
    /// Weights, gradient and AdamW's moments on the device, where AdamW runs.
    Device,
    /// fp32 weights and moments in host RAM, where AdamW runs, and a copy on the device.
    Offloaded,
    /// Only in host RAM: copied to the device for each use, its gradient brought back.
    Host,
}

enum Store {
    Device {
        name: String,
        decays: bool,
        value: Tensor<1>,
        exp_avg: Tensor<1>,
        exp_avg_sq: Tensor<1>,
    },
    Offloaded {
        master: Master,
        value: Tensor<1>,
    },
    Host {
        master: Master,
    },
}

/// A parameter and this step's gradient, on the device or, for `Home::Host`, in host RAM.
pub struct Param {
    store: Store,
    grad: Option<Tensor<1>>,
    host_grad: Option<Vec<f32>>,
}

impl Param {
    fn new(master: Master, home: Home, device: &Device) -> Self {
        let store = match home {
            Home::Device => {
                let value = upload(&master.weights, device);
                let zeros = value.zeros_like();
                Store::Device {
                    name: master.name,
                    decays: master.decays,
                    value,
                    exp_avg: zeros.clone(),
                    exp_avg_sq: zeros,
                }
            }
            Home::Offloaded => Store::Offloaded {
                value: upload(&master.weights, device),
                master,
            },
            Home::Host => Store::Host { master },
        };
        Self {
            store,
            grad: None,
            host_grad: None,
        }
    }

    /// A matrix with `nn.Linear`'s default init.
    fn uniform(
        name: String,
        shape: [usize; 2],
        weights: &mut Weights,
        home: Home,
        device: &Device,
    ) -> Self {
        let bound = 1.0 / (shape[1] as f32).sqrt();
        let master = Master::new(
            name,
            weights.take(shape[0] * shape[1], |rng| rng.uniform(bound)),
            true,
        );
        Self::new(master, home, device)
    }

    /// A vector: a norm's weight or bias.
    fn constant(
        name: String,
        len: usize,
        fill: f32,
        weights: &mut Weights,
        home: Home,
        device: &Device,
    ) -> Self {
        Self::new(
            Master::new(name, weights.take(len, |_| fill), false),
            home,
            device,
        )
    }

    #[cfg(test)]
    fn name(&self) -> &str {
        match &self.store {
            Store::Device { name, .. } => name,
            Store::Offloaded { master, .. } | Store::Host { master } => &master.name,
        }
    }

    pub fn numel(&self) -> usize {
        match &self.store {
            Store::Device { value, .. } => value.dims()[0],
            Store::Offloaded { master, .. } | Store::Host { master } => master.weights.len(),
        }
    }

    fn home(&self) -> Home {
        match self.store {
            Store::Device { .. } => Home::Device,
            Store::Offloaded { .. } => Home::Offloaded,
            Store::Host { .. } => Home::Host,
        }
    }

    /// The weights on the device; a fresh copy of them for `Home::Host`.
    fn value(&self, device: &Device) -> Tensor<1> {
        match &self.store {
            Store::Device { value, .. } | Store::Offloaded { value, .. } => value.clone(),
            Store::Host { master } => upload(&master.weights, device),
        }
    }

    fn accumulate(&mut self, leaf: &Tensor<1>, grads: &mut Gradients) {
        let Some(grad) = leaf.grad_remove(grads) else {
            return;
        };
        if let Store::Host { .. } = self.store {
            let grad = download(grad);
            match &mut self.host_grad {
                Some(total) => add_assign(total, &grad),
                None => self.host_grad = Some(grad),
            }
        } else {
            let grad = if grad.dtype() == DType::F32 {
                grad
            } else {
                grad.cast(DType::F32)
            };
            self.grad = Some(match self.grad.take() {
                Some(total) => total.add(grad),
                None => grad,
            });
        }
    }

    /// This step's gradient in host RAM, if there is one.
    fn grad_values(&self) -> Option<Vec<f32>> {
        self.grad
            .clone()
            .map(download)
            .or_else(|| self.host_grad.clone())
    }

    /// On the host, in f64: the same on every device.
    fn grad_sum_squares(&self) -> f64 {
        self.grad_values().map_or(0.0, |grad| sum_squares(&grad))
    }

    /// AdamW where the moments are. Like torch, no gradient means no update.
    fn apply(&mut self, update: &Update, device: &Device) {
        match &mut self.store {
            Store::Device {
                name,
                decays,
                value,
                exp_avg,
                exp_avg_sq,
            } => {
                let Some(grad) = self.grad.take() else { return };
                assert_eq!(grad.dims(), value.dims(), "{name}");
                let (p, m, v) = adamw_device(
                    value.clone(),
                    grad,
                    exp_avg.clone(),
                    exp_avg_sq.clone(),
                    update,
                    *decays,
                );
                (*value, *exp_avg, *exp_avg_sq) = (p, m, v);
            }
            Store::Offloaded { master, value } => {
                let Some(grad) = self.grad.take() else { return };
                master.apply(&download(grad), update);
                *value = upload(&master.weights, device);
            }
            Store::Host { master } => {
                let Some(grad) = self.host_grad.take() else {
                    return;
                };
                master.apply(&grad, update);
            }
        }
    }

    fn drop_grad(&mut self) {
        self.grad = None;
        self.host_grad = None;
    }

    /// The weights in host RAM.
    pub fn weights(&self) -> Cow<'_, [f32]> {
        match &self.store {
            Store::Device { value, .. } => Cow::Owned(download(value.clone())),
            Store::Offloaded { master, .. } | Store::Host { master } => {
                Cow::Borrowed(&master.weights)
            }
        }
    }

    #[cfg(test)]
    fn exp_avg(&self) -> Vec<f32> {
        match &self.store {
            Store::Device { exp_avg, .. } => download(exp_avg.clone()),
            Store::Offloaded { master, .. } | Store::Host { master } => master.exp_avg.clone(),
        }
    }
}

pub fn upload(values: &[f32], device: &Device) -> Tensor<1> {
    Tensor::from_data(TensorData::new(values.to_vec(), [values.len()]), device)
}

pub fn download<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    let tensor = if tensor.dtype() == DType::F32 {
        tensor
    } else {
        tensor.cast(DType::F32)
    };
    tensor
        .into_data()
        .try_into_vec::<f32>()
        .expect("fp32 values")
}

/// Elements per host thread, and never so few that threads cost more than they save.
fn thread_chunk(len: usize) -> usize {
    len.div_ceil(std::thread::available_parallelism().map_or(1, |n| n.get()))
        .max(1 << 16)
}

pub fn add_assign(total: &mut [f32], part: &[f32]) {
    assert_eq!(total.len(), part.len());
    let chunk = thread_chunk(total.len());
    std::thread::scope(|scope| {
        for (total, part) in total.chunks_mut(chunk).zip(part.chunks(chunk)) {
            scope.spawn(move || {
                total
                    .iter_mut()
                    .zip(part)
                    .for_each(|(total, part)| *total += part)
            });
        }
    });
}

pub fn sum_squares(values: &[f32]) -> f64 {
    let chunk = thread_chunk(values.len());
    std::thread::scope(|scope| {
        let parts: Vec<_> = values
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || part.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>())
            })
            .collect();
        parts
            .into_iter()
            .map(|part| part.join().expect("a sum"))
            .sum()
    })
}

/// AdamW's numbers for one update, as torch's single-tensor AdamW computes them.
struct Constants {
    grad_scale: f32,
    decay: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    step_size: f32,
    bias_correction2_sqrt: f32,
}

impl Constants {
    fn new(update: &Update, decays: bool) -> Self {
        let Update {
            opt,
            step,
            grad_scale,
        } = *update;
        let weight_decay = if decays { opt.weight_decay } else { 0.0 };
        Self {
            grad_scale,
            decay: (1.0 - opt.lr * weight_decay) as f32,
            beta1: opt.beta1 as f32,
            beta2: opt.beta2 as f32,
            eps: opt.eps as f32,
            step_size: (opt.lr / (1.0 - opt.beta1.powi(step as i32))) as f32,
            bias_correction2_sqrt: (1.0 - opt.beta2.powi(step as i32)).sqrt() as f32,
        }
    }
}

/// torch's single-tensor AdamW, across host threads.
fn adamw(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], c: &Constants) {
    let Constants {
        grad_scale,
        decay,
        beta1,
        beta2,
        eps,
        step_size,
        bias_correction2_sqrt,
    } = *c;
    let chunk = thread_chunk(p.len());
    std::thread::scope(|scope| {
        let parts = p
            .chunks_mut(chunk)
            .zip(g.chunks(chunk))
            .zip(m.chunks_mut(chunk))
            .zip(v.chunks_mut(chunk));
        for (((p, g), m), v) in parts {
            scope.spawn(move || {
                for i in 0..p.len() {
                    let g = g[i] * grad_scale;
                    p[i] *= decay;
                    m[i] = beta1 * m[i] + (1.0 - beta1) * g;
                    v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
                    p[i] -= step_size * m[i] / (v[i].sqrt() / bias_correction2_sqrt + eps);
                }
            });
        }
    });
}

/// `adamw` on the device, operation for operation; returns the weights and moments.
pub fn adamw_device(
    p: Tensor<1>,
    g: Tensor<1>,
    m: Tensor<1>,
    v: Tensor<1>,
    update: &Update,
    decays: bool,
) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    let Constants {
        grad_scale,
        decay,
        beta1,
        beta2,
        eps,
        step_size,
        bias_correction2_sqrt,
    } = Constants::new(update, decays);
    let g = g.mul_scalar(grad_scale);
    let p = p.mul_scalar(decay);
    let m = m.mul_scalar(beta1).add(g.clone().mul_scalar(1.0 - beta1));
    let v = v
        .mul_scalar(beta2)
        .add(g.clone().mul_scalar(1.0 - beta2).mul(g));
    let denominator = v
        .clone()
        .sqrt()
        .div_scalar(bias_correction2_sqrt)
        .add_scalar(eps);
    let p = p.sub(m.clone().mul_scalar(step_size).div(denominator));
    (p, m, v)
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
        let (mut cos, mut sin) = (
            Vec::with_capacity(seq * head_dim),
            Vec::with_capacity(seq * head_dim),
        );
        for t in 0..seq {
            for i in 0..head_dim {
                let inv = 1.0 / ROPE_BASE.powf((2 * (i % half)) as f32 / head_dim as f32);
                let angle = t as f32 * inv;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        let shape = [1, 1, seq, head_dim];
        let chunk = if attn_chunk == 0 { seq } else { attn_chunk };
        let masks = (0..seq)
            .step_by(chunk)
            .map(|start| causal_mask(start, (start + chunk).min(seq), device))
            .collect();
        Self {
            cos: Tensor::from_data(TensorData::new(cos, shape), device),
            sin: Tensor::from_data(TensorData::new(sin, shape), device),
            masks,
        }
    }
}

/// True where queries `start..end` must not look at keys `0..end`.
fn causal_mask(start: usize, end: usize, device: &Device) -> Tensor<4, Bool> {
    let future: Vec<bool> = (start..end)
        .flat_map(|row| (0..end).map(move |column| column > row))
        .collect();
    Tensor::from_data(TensorData::new(future, [1, 1, end - start, end]), device)
}

/// Causal attention, a chunk of queries at a time: a chunk only needs the keys up
/// to its end, as in `_chunked_attn`. Only one chunk's softmax weights exist at
/// once, and nothing keeps them; `attention_backward` recomputes them.
fn attention(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, masks: &[Tensor<4, Bool>]) -> Tensor<4> {
    let mut start = 0;
    let chunks = masks.iter().map(|mask| {
        let [_, _, len, end] = mask.dims();
        let weights = attention_weights(
            q.clone().narrow(2, start, len),
            k.clone().narrow(2, 0, end),
            mask,
        );
        start = end;
        weights.matmul(v.clone().narrow(2, 0, end))
    });
    Tensor::cat(chunks.collect(), 2)
}

/// One chunk's softmax weights, `[batch, heads, len, end]`.
fn attention_weights(q: Tensor<4>, k: Tensor<4>, mask: &Tensor<4, Bool>) -> Tensor<4> {
    let scale = (q.dims()[3] as f64).sqrt().recip();
    let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale);
    softmax(scores.mask_fill(mask.clone(), f32::NEG_INFINITY), 3)
}

/// The gradients of `attention`'s inputs, given its output's. Each chunk's
/// weights are recomputed, used and dropped, as SDPA's memory-efficient
/// backward does in torch; the formulas are those autodiff applies to
/// `attention`'s operations.
fn attention_backward(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    grad: Tensor<4>,
    masks: &[Tensor<4, Bool>],
) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
    let scale = (q.dims()[3] as f64).sqrt().recip();
    let (mut grad_k, mut grad_v) = (k.zeros_like(), v.zeros_like());
    let mut grad_q = Vec::with_capacity(masks.len());
    let mut start = 0;
    for mask in masks {
        let [_, _, len, end] = mask.dims();
        let (q, k, v) = (
            q.clone().narrow(2, start, len),
            k.clone().narrow(2, 0, end),
            v.clone().narrow(2, 0, end),
        );
        let grad = grad.clone().narrow(2, start, len);
        let weights = attention_weights(q.clone(), k.clone(), mask);
        grad_v = add_rows(grad_v, weights.clone().swap_dims(2, 3).matmul(grad.clone()));
        // Softmax's backward, then the scale's; masked weights are 0, so their scores get none.
        let grad_weights = grad.matmul(v.swap_dims(2, 3));
        let shared = grad_weights.clone().mul(weights.clone()).sum_dim(3);
        let grad_scores = weights.mul(grad_weights.sub(shared)).mul_scalar(scale);
        grad_q.push(grad_scores.clone().matmul(k));
        grad_k = add_rows(grad_k, grad_scores.swap_dims(2, 3).matmul(q));
        start = end;
    }
    (Tensor::cat(grad_q, 2), grad_k, grad_v)
}

/// `total` with `part` added to its first positions.
fn add_rows(total: Tensor<4>, part: Tensor<4>) -> Tensor<4> {
    let [b, h, rows, d] = part.dims();
    let range = [0..b, 0..h, 0..rows, 0..d];
    total
        .clone()
        .slice_assign(range.clone(), total.slice(range).add(part))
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
    x.unsqueeze_dim::<5>(2)
        .repeat_dim(2, n_heads / kv)
        .reshape([b, n_heads, t, d])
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
        let ModelConfig {
            dim,
            n_heads,
            n_kv_heads,
            head_dim,
            mlp_hidden,
            ..
        } = *config;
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
    #[cfg(test)]
    fn forward(&self, config: &ModelConfig, x: Tensor<3>, positions: &Positions) -> Tensor<3> {
        let (q, k, v) = self.qkv(config, x.clone(), positions);
        self.finish(config, x, attention(q, k, v, &positions.masks))
    }

    /// `keep`'s output, recording nothing; the block's tensors must be autodiff
    /// tensors. Burn's autodiff runs some operations (layer norm, softmax) with
    /// other kernels than the plain backend, and the recompute must see the
    /// forward's very values, as with torch's checkpointing.
    fn output(&self, config: &ModelConfig, x: Tensor<3>, positions: &Positions) -> Tensor<3> {
        let x = x.autodiff();
        let (q, k, v) = self.qkv(config, x.clone(), positions);
        let o = attention(plain(&q), plain(&k), plain(&v), &positions.masks).autodiff();
        plain(&self.finish(config, x, o))
    }

    /// Up to the attention: queries, and keys and values repeated for every query head.
    fn qkv(
        &self,
        config: &ModelConfig,
        x: Tensor<3>,
        positions: &Positions,
    ) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
        let ModelConfig {
            n_heads,
            n_kv_heads,
            head_dim,
            ..
        } = *config;
        let [b, t, _] = x.dims();
        let dtype = x.dtype();
        let h = layer_norm(x, self.ln1_w.clone(), Some(self.ln1_b.clone()), LN_EPS);
        let q = proj(h.clone(), self.wq.clone())
            .reshape([b, t, n_heads, head_dim])
            .swap_dims(1, 2);
        let k = proj(h.clone(), self.wk.clone())
            .reshape([b, t, n_kv_heads, head_dim])
            .swap_dims(1, 2);
        let v = proj(h, self.wv.clone())
            .reshape([b, t, n_kv_heads, head_dim])
            .swap_dims(1, 2);
        let (cos, sin) = (
            positions.cos.clone().cast(dtype),
            positions.sin.clone().cast(dtype),
        );
        let q = q
            .clone()
            .mul(cos.clone())
            .add(rotate_half(q).mul(sin.clone()));
        let k = k.clone().mul(cos).add(rotate_half(k).mul(sin));
        (q, expand_kv(k, n_heads), expand_kv(v, n_heads))
    }

    /// From the attention's output `o` on.
    fn finish(&self, config: &ModelConfig, x: Tensor<3>, o: Tensor<4>) -> Tensor<3> {
        let [b, t, dim] = x.dims();
        debug_assert_eq!(dim, config.dim);
        let x = x.add(proj(
            o.swap_dims(1, 2).reshape([b, t, dim]),
            self.wo.clone(),
        ));
        let h = layer_norm(
            x.clone(),
            self.ln2_w.clone(),
            Some(self.ln2_b.clone()),
            LN_EPS,
        );
        let gate = silu(proj(h.clone(), self.w1.clone()));
        x.add(proj(gate.mul(proj(h, self.w2.clone())), self.w3.clone()))
    }

    /// The forward with what the backward needs. Autodiff records the block
    /// before and after the attention, whose own backward is `attention_backward`:
    /// the attention's inputs and output are kept, its weights never. The block's
    /// tensors must be autodiff leaves.
    fn keep(&self, config: &ModelConfig, x: Tensor<3>, positions: &Positions) -> Kept {
        let before = x.clone().autodiff().require_grad();
        let (q, k, v) = self.qkv(config, before.clone(), positions);
        let o = attention(plain(&q), plain(&k), plain(&v), &positions.masks)
            .autodiff()
            .require_grad();
        let after = x.autodiff().require_grad();
        let out = self.finish(config, after.clone(), o.clone());
        Kept {
            before,
            q,
            k,
            v,
            o,
            after,
            out,
        }
    }
}

fn plain<const D: usize>(tensor: &Tensor<D>) -> Tensor<D> {
    tensor.clone().inner()
}

/// A block's forward, kept for its backward.
struct Kept {
    before: Tensor<3>,
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    o: Tensor<4>,
    after: Tensor<3>,
    out: Tensor<3>,
}

impl Kept {
    fn output(&self) -> Tensor<3> {
        plain(&self.out)
    }

    /// The gradient of the block's input, given its output's; the weights'
    /// gradients are in the two returned sets.
    fn backward(self, grad: Tensor<3>, positions: &Positions) -> (Tensor<3>, [Gradients; 2]) {
        let Self {
            before,
            q,
            k,
            v,
            o,
            after,
            out,
        } = self;
        let mut late = out.mul(grad).sum().backward();
        let grad_o = o
            .grad_remove(&mut late)
            .expect("gradient of the attention's output");
        let (grad_q, grad_k, grad_v) =
            attention_backward(plain(&q), plain(&k), plain(&v), grad_o, &positions.masks);
        let mut early = q
            .mul(grad_q)
            .add(k.mul(grad_k))
            .add(v.mul(grad_v))
            .sum()
            .backward();
        let residual = after
            .grad_remove(&mut late)
            .expect("gradient of the residual");
        let grad = residual.add(
            before
                .grad_remove(&mut early)
                .expect("gradient of the block's input"),
        );
        (grad, [early, late])
    }
}

/// In `Block.named_parameters()` order, the server's layout.
pub struct BlockParams {
    params: [Param; 11],
}

impl BlockParams {
    fn new(
        config: &ModelConfig,
        index: usize,
        home: Home,
        weights: &mut Weights,
        device: &Device,
    ) -> Self {
        let ModelConfig {
            dim,
            n_heads,
            n_kv_heads,
            head_dim,
            mlp_hidden,
            ..
        } = *config;
        let name = |part: &str| format!("blocks.{index}.{part}");
        let matrix = |part, shape, weights: &mut Weights| {
            Param::uniform(name(part), shape, weights, home, device)
        };
        let vector = |part, fill, weights: &mut Weights| {
            Param::constant(name(part), dim, fill, weights, home, device)
        };
        Self {
            params: [
                vector("ln_1.weight", 1.0, weights),
                vector("ln_1.bias", 0.0, weights),
                matrix("attn.wq.weight", [n_heads * head_dim, dim], weights),
                matrix("attn.wk.weight", [n_kv_heads * head_dim, dim], weights),
                matrix("attn.wv.weight", [n_kv_heads * head_dim, dim], weights),
                matrix("attn.wo.weight", [dim, dim], weights),
                vector("ln_2.weight", 1.0, weights),
                vector("ln_2.bias", 0.0, weights),
                matrix("mlp.w1.weight", [mlp_hidden, dim], weights),
                matrix("mlp.w2.weight", [mlp_hidden, dim], weights),
                matrix("mlp.w3.weight", [dim, mlp_hidden], weights),
            ],
        }
    }

    fn home(&self) -> Home {
        self.params[0].home()
    }

    /// The weights on the device; copies of them for a block in host RAM.
    fn values(&self, device: &Device, dtype: DType) -> [Tensor<1>; 11] {
        std::array::from_fn(|i| {
            let value = self.params[i].value(device);
            if value.dtype() == dtype {
                value
            } else {
                value.cast(dtype)
            }
        })
    }

    fn accumulate(&mut self, leaves: &[Tensor<1>; 11], grads: &mut Gradients) {
        for (param, leaf) in self.params.iter_mut().zip(leaves) {
            param.accumulate(leaf, grads);
        }
    }
}

/// Each backward needs fresh leaves.
fn leaves(values: &[Tensor<1>; 11]) -> [Tensor<1>; 11] {
    std::array::from_fn(|i| values[i].clone().autodiff().require_grad())
}

/// For `BlockTensors::output`.
fn untracked(values: &[Tensor<1>; 11]) -> [Tensor<1>; 11] {
    std::array::from_fn(|i| values[i].clone().autodiff())
}

/// Where the model's pieces live, and whether the backward recomputes blocks:
/// `placement::layout` from client.py's planner, or `Layout::OFFLOAD`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// The head on the device; otherwise in host RAM, a slice at a time on the device.
    pub head_on_device: bool,
    /// Blocks `0..blocks_on_device` live on the device, the others in host RAM.
    pub blocks_on_device: usize,
    /// The blocks and final norm on the device keep their fp32 weights and AdamW in host RAM.
    pub offload: bool,
    /// How many of the first on-device blocks keep their optimizer moments in host RAM.
    pub offloaded_blocks: usize,
    /// The backward recomputes each block from its input rather than keeping its activations.
    pub recompute: bool,
    /// A streamed block's device copy from the forward serves its recompute.
    pub cache_streamed: bool,
}

impl Layout {
    /// The whole model on the device, recomputing blocks; client.py's on the CPU.
    pub const DEVICE: Self = Self {
        head_on_device: true,
        blocks_on_device: usize::MAX,
        offload: false,
        offloaded_blocks: 0,
        recompute: true,
        cache_streamed: false,
    };

    /// The head and every optimizer in host RAM, every block's weights on the
    /// device: the layout built for 4 GB cards before the planner.
    pub const OFFLOAD: Self = Self {
        head_on_device: false,
        offload: true,
        ..Self::DEVICE
    };

    fn block_home(&self, index: usize) -> Home {
        let offload = self.offload || index < self.offloaded_blocks;
        match (index < self.blocks_on_device, offload) {
            (true, false) => Home::Device,
            (true, true) => Home::Offloaded,
            (false, _) => Home::Host,
        }
    }
}

/// One live prediction for the dashboard's Model predictions panel.
#[derive(Clone, Debug)]
pub struct PreviewCard {
    pub context_ids: Vec<u32>,
    pub target_id: u32,
    pub pred_id: u32,
    pub prob: f32,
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
    layout: Layout,
    schedule: Schedule,
    device: Device,
    dtype: DType,
    /// Updates done.
    step: u32,
    /// Updates skipped for non-finite gradients.
    skipped: u32,
    micro_step: usize,
    /// Micro-steps since the last update.
    pending: usize,
    /// Largest reserved device memory seen; sampled between stages, so a lower bound.
    pub peak_reserved: Option<u64>,
    pub trace: Trace,
}

impl Model {
    /// `weights` is read in the server's order, the engram last.
    pub fn new(
        config: ModelConfig,
        seq: usize,
        chunks: Chunks,
        layout: Layout,
        schedule: Schedule,
        device: &Device,
        weights: &mut Weights,
    ) -> Self {
        let dim = config.dim;
        let head = Head::new(
            config.vocab_size,
            dim,
            chunks.vocab,
            layout.head_on_device,
            weights,
            device,
        );
        let blocks = (0..config.n_layers)
            .map(|i| BlockParams::new(&config, i, layout.block_home(i), weights, device))
            .collect();
        let norm_home = if layout.offload {
            Home::Offloaded
        } else {
            Home::Device
        };
        let ln_f_w = Param::constant("ln_f.weight".into(), dim, 1.0, weights, norm_home, device);
        let ln_f_b = Param::constant("ln_f.bias".into(), dim, 0.0, weights, norm_home, device);
        let engram =
            (config.engram_rows > 0).then(|| Engram::new(config.engram_rows, dim, weights));
        Self {
            config,
            head,
            engram,
            blocks,
            ln_f_w,
            ln_f_b,
            positions: Positions::new(config.head_dim, seq, chunks.attn, device),
            chunks,
            layout,
            schedule,
            device: device.clone(),
            dtype: compute_dtype(device),
            step: 0,
            skipped: 0,
            micro_step: 0,
            pending: 0,
            peak_reserved: None,
            trace: Trace::from_env(device),
        }
    }

    #[cfg(test)]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn set_dtype(&mut self, dtype: DType) {
        self.dtype = dtype;
    }

    pub fn num_params(&self) -> usize {
        let engram = self.engram.as_ref().map_or(0, Engram::numel);
        self.head.numel() + engram + self.params().map(Param::numel).sum::<usize>()
    }

    /// `named_parameters()` order after the head and the engram.
    fn params(&self) -> impl Iterator<Item = &Param> {
        self.blocks
            .iter()
            .flat_map(|block| block.params.iter())
            .chain([&self.ln_f_w, &self.ln_f_b])
    }

    fn params_mut(&mut self) -> impl Iterator<Item = &mut Param> {
        self.blocks
            .iter_mut()
            .flat_map(|block| block.params.iter_mut())
            .chain([&mut self.ln_f_w, &mut self.ln_f_b])
    }

    /// One micro-step with `_fwl`'s loss, and the update when it is due; see `abandoned`.
    pub fn train_step(&mut self, tokens: &[i64], targets: &[i64], batch: usize) -> f32 {
        let loss = self.backward(tokens, targets, batch);
        if self.update_due() {
            self.optimize();
        }
        loss
    }

    pub fn update_due(&self) -> bool {
        self.pending == self.schedule.accum
    }

    /// The update of a last window shorter than `accum`.
    pub fn finish(&mut self) {
        if self.pending > 0 {
            self.optimize();
        }
    }

    /// Too many skipped updates: client.py gives the task up.
    pub fn abandoned(&self) -> bool {
        self.skipped >= NONFINITE_STEP_LIMIT
    }

    /// Updates done, `optimizerSteps` in the submission.
    pub fn updates(&self) -> u32 {
        self.step
    }

    /// Updates skipped for non-finite gradients.
    pub fn skipped(&self) -> u32 {
        self.skipped
    }

    /// Accumulates the gradients of one batch; `tokens` is `[batch, seq]`, row-major.
    pub fn backward(&mut self, tokens: &[i64], targets: &[i64], batch: usize) -> f32 {
        self.backward_with_preview(tokens, targets, batch, false).0
    }

    /// Like `backward`, also returning the live prediction cards when asked.
    pub fn backward_with_preview(
        &mut self,
        tokens: &[i64],
        targets: &[i64],
        batch: usize,
        preview: bool,
    ) -> (f32, Vec<PreviewCard>) {
        let Chunks {
            loss: loss_chunk,
            job_rows,
            ..
        } = self.chunks;
        let seq = tokens.len() / batch;
        let config = self.config;
        let dim = config.dim;
        let dtype = self.dtype;
        self.micro_step += 1;
        self.pending += 1;
        let step_no = self.micro_step;

        let mut embedded = self.head.embed(tokens, dtype);
        if let Some(engram) = &self.engram {
            let mut memory = vec![0.0; tokens.len() * dim];
            engram.add_to(&mut memory, tokens, seq);
            let memory = upload(&memory, &self.device).reshape([tokens.len(), dim]);
            let memory = if memory.dtype() == dtype {
                memory
            } else {
                memory.cast(dtype)
            };
            embedded = embedded.add(memory);
        }
        let mut x = embedded.reshape([batch, seq, dim]);

        // Without recompute each block keeps its forward; with it, only its input
        // (and a streamed block, when there is room, its device copy).
        let recompute = self.layout.recompute;
        let (mut inputs, mut copies, mut kept) = (Vec::new(), Vec::new(), Vec::new());
        for block in &self.blocks {
            let values = block.values(&self.device, dtype);
            if recompute {
                inputs.push(x.clone());
                x = BlockTensors::from_flat(&config, untracked(&values)).output(
                    &config,
                    x,
                    &self.positions,
                );
                copies.push(
                    (self.layout.cache_streamed && block.home() == Home::Host).then_some(values),
                );
            } else {
                let leaves = leaves(&values);
                let state = BlockTensors::from_flat(&config, leaves.clone()).keep(
                    &config,
                    x,
                    &self.positions,
                );
                x = state.output();
                kept.push((state, leaves));
            }
        }
        // The final norm keeps its forward for its backward.
        let x_leaf = x.autodiff().require_grad();
        let (norm_w, norm_b) = (
            self.ln_f_w.value(&self.device),
            self.ln_f_b.value(&self.device),
        );
        let (norm_w, norm_b) = (
            if norm_w.dtype() == dtype {
                norm_w
            } else {
                norm_w.cast(dtype)
            },
            if norm_b.dtype() == dtype {
                norm_b
            } else {
                norm_b.cast(dtype)
            },
        );
        let (norm_w, norm_b) = (
            norm_w.autodiff().require_grad(),
            norm_b.autodiff().require_grad(),
        );
        let normed = layer_norm(x_leaf.clone(), norm_w.clone(), Some(norm_b.clone()), LN_EPS);
        let hidden = plain(&normed);
        self.trace.mark(format_args!(
            "step {step_no}: forward ({} blocks, final norm)",
            self.blocks.len()
        ));
        sample_memory(&self.device, &mut self.peak_reserved);
        let cards = if preview {
            self.preview_cards(&hidden, tokens, targets, batch, seq)
        } else {
            Vec::new()
        };

        // Loss per chunk, each with its own backward: logits are never recomputed.
        let scale = 1.0 / (tokens.len() * self.schedule.accum) as f32;
        let mut loss = 0.0;
        let mut hidden_grads = Vec::new();
        for start in (0..seq).step_by(loss_chunk) {
            let len = loss_chunk.min(seq - start);
            let rows = hidden
                .clone()
                .narrow(1, start, len)
                .reshape([batch * len, dim]);
            let row_targets: Vec<i64> = targets
                .chunks(seq)
                .flat_map(|sequence| sequence[start..start + len].iter().copied())
                .collect();
            let (part, grad) = self.head.loss_backward(rows, &row_targets, scale, job_rows);
            loss += part;
            hidden_grads.push(grad.reshape([batch, len, dim]));
            self.trace.mark(format_args!(
                "step {step_no}: loss chunk, positions {start}..{}",
                start + len
            ));
            sample_memory(&self.device, &mut self.peak_reserved);
        }
        let mut grad = Tensor::cat(hidden_grads, 1);

        // Final norm, then the blocks in reverse.
        let mut grads = normed.mul(grad).sum().backward();
        self.ln_f_w.accumulate(&norm_w, &mut grads);
        self.ln_f_b.accumulate(&norm_b, &mut grads);
        grad = x_leaf
            .grad_remove(&mut grads)
            .expect("gradient of the final norm's input");
        self.trace
            .mark(format_args!("step {step_no}: final norm backward"));

        let (device, positions) = (&self.device, &self.positions);
        if recompute {
            let blocks = self
                .blocks
                .iter_mut()
                .zip(inputs)
                .zip(copies)
                .enumerate()
                .rev();
            for (index, ((block, input), copy)) in blocks {
                let leaves = leaves(&copy.unwrap_or_else(|| block.values(device, dtype)));
                let state = BlockTensors::from_flat(&config, leaves.clone())
                    .keep(&config, input, positions);
                let (input_grad, sets) = state.backward(grad, positions);
                for mut grads in sets {
                    block.accumulate(&leaves, &mut grads);
                }
                grad = input_grad;
                self.trace.mark(format_args!(
                    "step {step_no}: block {index} recompute and backward"
                ));
                sample_memory(device, &mut self.peak_reserved);
            }
        } else {
            for (index, (block, (state, leaves))) in
                self.blocks.iter_mut().zip(kept).enumerate().rev()
            {
                let (input_grad, sets) = state.backward(grad, positions);
                for mut grads in sets {
                    block.accumulate(&leaves, &mut grads);
                }
                grad = input_grad;
                self.trace
                    .mark(format_args!("step {step_no}: block {index} backward"));
                sample_memory(device, &mut self.peak_reserved);
            }
        }

        let grad = grad.reshape([tokens.len(), dim]);
        let host = download(grad.clone());
        loss *= self.schedule.accum as f32;
        self.head.embed_backward(tokens, grad, &host);
        if let Some(engram) = &mut self.engram {
            engram.backward(tokens, seq, &host);
        }
        self.trace.mark(format_args!(
            "step {step_no}: embedding backward, loss {loss:.6}"
        ));
        (loss, cards)
    }

    /// Picks the same positions as client.py's `_fwl` preview and reads their top-1 token.
    fn preview_cards(
        &self,
        hidden: &Tensor<3>,
        tokens: &[i64],
        targets: &[i64],
        batch: usize,
        seq: usize,
    ) -> Vec<PreviewCard> {
        let mut items: Vec<(usize, usize)> = Vec::new();
        for b in 0..batch.min(3) {
            if seq > 0 {
                items.push((b, seq - 1));
            }
        }
        for offset in [24usize, 48, 72] {
            if let Some(p) = seq.checked_sub(offset + 1) {
                if p >= 9 {
                    items.push((0, p));
                }
            }
        }
        items.truncate(6);
        if items.is_empty() {
            return Vec::new();
        }
        let dim = self.config.dim;
        let rows: Vec<Tensor<2>> = items
            .iter()
            .map(|&(b, p)| {
                let row = hidden
                    .clone()
                    .narrow(1, p, 1)
                    .narrow(0, b, 1)
                    .reshape([1, dim]);
                if row.dtype() == DType::F32 {
                    row
                } else {
                    row.cast(DType::F32)
                }
            })
            .collect();
        let logits = download(self.head.logits(Tensor::cat(rows, 0)));
        let vocab = self.config.vocab_size;
        let mut cards = Vec::with_capacity(items.len());
        for (i, &(b, p)) in items.iter().enumerate() {
            let row = &logits[i * vocab..(i + 1) * vocab];
            let (mut pred, mut top) = (0usize, f32::NEG_INFINITY);
            for (j, &value) in row.iter().enumerate() {
                if value > top {
                    top = value;
                    pred = j;
                }
            }
            let sum: f32 = row.iter().map(|&value| (value - top).exp()).sum();
            let prob = if sum.is_finite() && sum > 0.0 {
                1.0 / sum
            } else {
                0.0
            };
            let start = p.saturating_sub(9);
            let base = b * seq;
            let context_ids = tokens[base + start..=base + p]
                .iter()
                .map(|&id| id.clamp(0, i64::from(u32::MAX)) as u32)
                .collect();
            let target_id = targets[base + p].clamp(0, i64::from(u32::MAX)) as u32;
            cards.push(PreviewCard {
                context_ids,
                target_id,
                pred_id: pred as u32,
                prob,
            });
        }
        cards
    }

    /// Of the base model, without the engram.
    fn grad_norm(&self) -> f64 {
        (self.head.grad_sum_squares() + self.params().map(Param::grad_sum_squares).sum::<f64>())
            .sqrt()
    }

    /// `_rescale_partial_grads`, then `_NonFiniteGuard.step`. False when non-finite
    /// gradients made it skip the update: they are dropped and the moments kept.
    pub fn optimize(&mut self) -> bool {
        // Gradients are divided by `accum`: a short window is brought to its mean.
        let window = std::mem::take(&mut self.pending);
        let Schedule {
            accum,
            clip_norm,
            lr,
            warmup,
            emb_shared,
        } = self.schedule;
        let mean_scale = if (1..accum).contains(&window) {
            accum as f64 / window as f64
        } else {
            1.0
        };
        let norm = self.grad_norm() * mean_scale;
        if !norm.is_finite() || !self.engram.as_ref().is_none_or(Engram::grads_finite) {
            self.skipped += 1;
            self.drop_grads();
            self.trace.mark(format_args!(
                "update skipped: non-finite gradients ({})",
                self.skipped
            ));
            return false;
        }
        let clip = clip_norm.map_or(1.0, |max| clip_scale(norm, max));
        let lr = lr * warmup_scale(self.step, warmup);
        self.step += 1;
        let opt = AdamW {
            lr,
            ..AdamW::default()
        };
        let update = Update {
            opt,
            step: self.step,
            grad_scale: mean_scale as f32 * clip,
        };
        let device = self.device.clone();
        let mean_before = (emb_shared < 1.0).then(|| self.head.row_mean());
        self.head.apply(&update);
        if let Some(mean_before) = mean_before {
            self.head.keep_shared_shift(&mean_before, emb_shared);
        }
        if let Some(engram) = &mut self.engram {
            engram.apply(lr, update.step, mean_scale as f32);
        }
        for param in self.params_mut() {
            param.apply(&update, &device);
        }
        self.trace
            .mark(format_args!("update {}: optimizers", update.step));
        true
    }

    fn drop_grads(&mut self) {
        self.head.zero_grad();
        if let Some(engram) = &mut self.engram {
            engram.zero_grad();
        }
        for param in self.params_mut() {
            param.drop_grad();
        }
    }

    pub fn engram(&self) -> Option<&Engram> {
        self.engram.as_ref()
    }

    /// The server's flat vector, in pieces: everything but the engram.
    pub fn base_weights(&self) -> Vec<Cow<'_, [f32]>> {
        let mut pieces = self.head.weights();
        pieces.extend(self.params().map(Param::weights));
        pieces
    }

    pub fn write_weights(&self, out: &mut impl Write) -> io::Result<()> {
        self.base_weights()
            .iter()
            .try_for_each(|piece| flat::write(out, piece))?;
        self.engram
            .iter()
            .try_for_each(|engram| engram.write_weights(out))
    }

    /// Laid out like the weights.
    pub fn write_grads(&self, out: &mut impl Write) -> io::Result<()> {
        self.head.write_grads(out)?;
        for param in self.params() {
            flat::write(out, &param.grad_values().expect("a gradient"))?;
        }
        self.engram
            .iter()
            .try_for_each(|engram| engram.write_grads(out))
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
    use burn::tensor::module::{attention as burn_attention, embedding};
    use burn::tensor::ops::AttentionModuleOptions;

    use super::*;

    const TINY: ModelConfig = ModelConfig::TINY;
    const BATCH: usize = 2;
    const EVERY_STEP: Schedule = Schedule {
        accum: 1,
        clip_norm: None,
        emb_shared: 1.0,
        ..Schedule::CLIENT
    };

    fn batch() -> (Vec<i64>, Vec<i64>) {
        batch_from(1)
    }

    fn batch_from(seed: u64) -> (Vec<i64>, Vec<i64>) {
        let mut rng = SplitMix64::new(seed);
        let mut draw = || {
            (0..BATCH * TINY.max_seq_len)
                .map(|_| rng.below(TINY.vocab_size as u64) as i64)
                .collect::<Vec<_>>()
        };
        (draw(), draw())
    }

    fn model(schedule: Schedule) -> Model {
        model_in(Layout::DEVICE, Chunks::default(), schedule)
    }

    fn model_in(layout: Layout, chunks: Chunks, schedule: Schedule) -> Model {
        Model::new(
            TINY,
            TINY.max_seq_len,
            chunks,
            layout,
            schedule,
            &Device::flex(),
            &mut Weights::random(0),
        )
    }

    /// Every base gradient, head first.
    fn base_grads(model: &Model) -> Vec<f32> {
        let params = model
            .params()
            .flat_map(|param| param.grad_values().expect("a gradient"));
        model.head.grad().into_iter().chain(params).collect()
    }

    /// After one update, AdamW's first moment is a tenth of what it was given.
    fn seen_by_adamw(model: &Model) -> Vec<f32> {
        let params = model.params().flat_map(Param::exp_avg);
        model
            .head
            .exp_avg()
            .into_iter()
            .chain(params)
            .map(|m| m * 10.0)
            .collect()
    }

    fn norm(values: &[f32]) -> f64 {
        sum_squares(values).sqrt()
    }

    fn ids(values: &[i64], shape: [usize; 2], device: &Device) -> Tensor<2, Int> {
        Tensor::from_data(TensorData::new(values.to_vec(), shape), device)
    }

    /// Written apart from `Engram::rows`, as a check on it.
    fn engram_rows(tokens: &[i64]) -> Vec<i64> {
        (0..tokens.len())
            .map(|i| {
                let previous = if i % TINY.max_seq_len == 0 {
                    0
                } else {
                    tokens[i - 1]
                };
                (previous * 1_000_003 + tokens[i]) % TINY.engram_rows as i64
            })
            .collect()
    }

    fn floats<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        tensor.into_data().as_slice::<f32>().unwrap().to_vec()
    }

    fn assert_close(what: &str, got: &[f32], want: &[f32]) {
        assert_within(what, got, want, 1e-4);
    }

    /// The largest error, at most `share` of the largest value wanted.
    fn assert_within(what: &str, got: &[f32], want: &[f32], share: f32) {
        assert_eq!(got.len(), want.len(), "{what}");
        let scale = want.iter().fold(0f32, |max, x| max.max(x.abs()));
        let error = got
            .iter()
            .zip(want)
            .fold(0f32, |max, (a, b)| max.max((a - b).abs()));
        assert!(
            scale > 0.0 && error <= share * scale,
            "{what}: error {error} against {scale}"
        );
    }

    /// Output and gradients as autodiff gives them through Burn's own attention,
    /// whatever the chunks; only the order of the sums differs.
    #[test]
    fn attention_matches_autodiff() {
        let device = Device::flex();
        let (b, h, t, d) = (2, 3, 37, 8);
        let mut rng = SplitMix64::new(7);
        let mut draw = || {
            let values: Vec<f32> = (0..b * h * t * d).map(|_| rng.normal(1.0)).collect();
            upload(&values, &device).reshape([b, h, t, d])
        };
        let (q, k, v, grad) = (draw(), draw(), draw(), draw());
        let leaves = [&q, &k, &v].map(|x| x.clone().autodiff().require_grad());
        let options = AttentionModuleOptions {
            is_causal: true,
            ..Default::default()
        };
        let [lq, lk, lv] = leaves.clone();
        let want = burn_attention(lq, lk, lv, None, None, options);
        let grads = want.clone().mul(grad.clone()).sum().backward();
        let want_grads = leaves.map(|leaf| floats(leaf.grad(&grads).expect("a gradient")));
        let want = floats(want.inner());
        for chunk in [0, 1, 5, 16, 36, 37, 64] {
            let masks = Positions::new(d, t, chunk, &device).masks;
            let got = attention(q.clone(), k.clone(), v.clone(), &masks);
            assert_within(&format!("output, chunk {chunk}"), &floats(got), &want, 1e-6);
            let (gq, gk, gv) =
                attention_backward(q.clone(), k.clone(), v.clone(), grad.clone(), &masks);
            for (name, got, want) in [
                ("q", gq, &want_grads[0]),
                ("k", gk, &want_grads[1]),
                ("v", gv, &want_grads[2]),
            ] {
                assert_within(&format!("{name}, chunk {chunk}"), &floats(got), want, 1e-6);
            }
        }
    }

    #[test]
    fn sizes_match_model_and_client() {
        let engram = model(EVERY_STEP).engram.as_ref().map_or(0, Engram::numel);
        assert_eq!(engram, TINY.engram_numel());
        assert_eq!(
            model(EVERY_STEP).num_params(),
            TINY.base_numel() + TINY.engram_numel()
        );
        // client.py's EXPECTED_MODEL_SIZE and EXPECTED_ENGRAM_SIZE.
        assert_eq!(ModelConfig::default().base_numel(), 657_787_392);
        assert_eq!(ModelConfig::default().engram_numel(), 350_000_640);
    }

    #[test]
    fn untrained_model_guesses_uniformly() {
        let mut model = model(EVERY_STEP);
        let (tokens, targets) = batch();
        let loss = model.train_step(&tokens, &targets, BATCH);
        assert!(
            (loss - (TINY.vocab_size as f32).ln()).abs() < 0.5,
            "loss {loss}"
        );
    }

    #[test]
    fn step_updates_only_touched_engram_rows() {
        let mut model = model(EVERY_STEP);
        let weights = |model: &Model| model.engram.as_ref().unwrap().weights().to_vec();
        let (tokens, targets) = batch();
        let touched = engram_rows(&tokens);
        let before = weights(&model);
        model.train_step(&tokens, &targets, BATCH);
        let after = weights(&model);
        for (row, (before, after)) in before
            .chunks(TINY.dim)
            .zip(after.chunks(TINY.dim))
            .enumerate()
        {
            assert_eq!(
                before != after,
                touched.contains(&(row as i64)),
                "row {row}"
            );
        }
    }

    /// Two accumulated batches are one batch twice as large.
    #[test]
    fn accumulation_matches_a_larger_batch() {
        let (first, second) = (batch_from(1), batch_from(2));
        let mut split = model(Schedule {
            accum: 2,
            ..EVERY_STEP
        });
        let losses =
            [&first, &second].map(|(tokens, targets)| split.backward(tokens, targets, BATCH));
        let mut whole = model(EVERY_STEP);
        let want = whole.backward(
            &[first.0, second.0].concat(),
            &[first.1, second.1].concat(),
            2 * BATCH,
        );
        assert_close("loss", &[(losses[0] + losses[1]) / 2.0], &[want]);
        assert_close("base", &base_grads(&split), &base_grads(&whole));
        let engram = |model: &Model| model.engram.as_ref().unwrap().grad();
        assert_close("engram", &engram(&split), &engram(&whole));
    }

    #[test]
    fn updates_come_every_accum_steps_and_at_the_end() {
        let mut model = model(Schedule {
            accum: 3,
            ..EVERY_STEP
        });
        let (tokens, targets) = batch();
        let updates = (0..4).map(|_| {
            model.train_step(&tokens, &targets, BATCH);
            model.step
        });
        assert_eq!(updates.collect::<Vec<_>>(), [0, 0, 1, 1]);
        model.finish();
        assert_eq!(model.step, 2);
        model.finish();
        assert_eq!(model.step, 2);
    }

    /// Clipping and both optimizers see the window's mean, not its sum over `accum`.
    #[test]
    fn a_short_last_window_is_brought_to_its_mean() {
        let (tokens, targets) = batch();
        let [short, whole] = [4, 1].map(|accum| {
            let mut model = model(Schedule {
                accum,
                clip_norm: Some(1e-3),
                ..EVERY_STEP
            });
            model.backward(&tokens, &targets, BATCH);
            model.finish();
            model
        });
        assert_close("base", &seen_by_adamw(&short), &seen_by_adamw(&whole));
        let engram = |model: &Model| model.engram.as_ref().unwrap().exp_avg().to_vec();
        assert_close("engram", &engram(&short), &engram(&whole));
    }

    #[test]
    fn clipping_rescales_the_base_gradients_only() {
        let (tokens, targets) = batch();
        for max_norm in [1e-3, 1e6] {
            let mut model = model(Schedule {
                clip_norm: Some(max_norm),
                ..EVERY_STEP
            });
            model.backward(&tokens, &targets, BATCH);
            let (base, engram) = (base_grads(&model), model.engram.as_ref().unwrap().grad());
            model.optimize();
            let scale = (max_norm / norm(&base)).min(1.0) as f32;
            let want: Vec<f32> = base.iter().map(|grad| grad * scale).collect();
            assert_close("base", &seen_by_adamw(&model), &want);
            let seen: Vec<f32> = model
                .engram
                .as_ref()
                .unwrap()
                .exp_avg()
                .iter()
                .map(|m| m * 10.0)
                .collect();
            assert_close("engram", &seen, &engram);
        }
    }

    /// Expected values from `torch.nn.utils.clip_grad_norm_`.
    #[test]
    fn clip_scale_matches_torch() {
        assert_eq!(clip_scale(0.5, 1.0), 1.0);
        assert_eq!(clip_scale(5.0, 1.0), 0.199_999_96);
        assert!(clip_scale(f64::NAN, 1.0).is_nan());
    }

    /// Zero gradients leave AdamW only its weight decay, `1 - lr * 0.01`.
    fn decay_only_update(model: &mut Model) -> bool {
        let device = model.device.clone();
        for param in model.params_mut() {
            param.grad = Some(Tensor::zeros([param.numel()], &device));
        }
        model.optimize()
    }

    fn is_matrix(name: &str) -> bool {
        name.contains(".attn.") || name.contains(".mlp.")
    }

    #[test]
    fn only_matrices_decay() {
        let mut model = model(EVERY_STEP);
        let wte = model.head.weights().concat();
        let before: Vec<Vec<f32>> = model
            .params()
            .map(|param| param.weights().to_vec())
            .collect();
        assert!(decay_only_update(&mut model));
        assert_eq!(model.head.weights().concat(), wte);
        let decay = (1.0 - 1e-4 * 0.01) as f32;
        for (param, before) in model.params().zip(before) {
            let name = param.name();
            let want: Vec<f32> = before
                .iter()
                .map(|w| if is_matrix(name) { w * decay } else { *w })
                .collect();
            assert_eq!(*param.weights(), want, "{name}");
        }
    }

    /// Expected values from `_warmup_lr_scale`.
    #[test]
    fn warmup_scale_matches_client() {
        let cases = [(0, 0), (5, 0), (0, 4), (1, 4), (3, 4), (9, 4)];
        let got = cases.map(|(applied, warmup)| warmup_scale(applied, warmup));
        assert_eq!(got, [1.0, 1.0, 0.25, 0.5, 1.0, 1.0]);
    }

    /// A skipped update does not move the warmup on.
    #[test]
    fn warmup_counts_applied_updates() {
        let mut model = model(Schedule {
            warmup: 4,
            ..EVERY_STEP
        });
        let matrix = |model: &Model| {
            model
                .params()
                .find(|p| is_matrix(p.name()))
                .unwrap()
                .weights()
                .to_vec()
        };
        let mut want = matrix(&model);
        for scale in [0.25, 0.5] {
            let decay = (1.0 - 1e-4 * scale * 0.01) as f32;
            want.iter_mut().for_each(|w| *w *= decay);
            assert!(decay_only_update(&mut model));
            let (tokens, targets) = batch();
            model.backward(&tokens, &targets, BATCH);
            model.ln_f_w.grad = Some(Tensor::full([TINY.dim], f32::NAN, &model.device));
            assert!(!model.optimize());
        }
        assert_eq!(matrix(&model), want);
    }

    /// Odd attempts break the base gradients, even ones the engram's.
    #[test]
    fn non_finite_gradients_skip_the_update() {
        let mut model = model(EVERY_STEP);
        let (tokens, targets) = batch();
        let weights = |model: &Model| {
            let mut out = Vec::new();
            model.write_weights(&mut out).unwrap();
            out
        };
        let before = weights(&model);
        for skipped in 1..=NONFINITE_STEP_LIMIT {
            assert!(!model.abandoned());
            model.backward(&tokens, &targets, BATCH);
            if skipped % 2 == 0 {
                let nan = vec![f32::NAN; TINY.max_seq_len * TINY.dim];
                model.engram.as_mut().unwrap().backward(
                    &tokens[..TINY.max_seq_len],
                    TINY.max_seq_len,
                    &nan,
                );
            } else {
                model.ln_f_b.grad = Some(Tensor::full([TINY.dim], f32::INFINITY, &model.device));
            }
            assert!(!model.optimize());
            assert_eq!((model.step, model.skipped), (0, skipped));
            assert!(model.params().all(|param| param.grad_values().is_none()));
            assert!(model.head.grad().iter().all(|g| *g == 0.0));
            assert!(
                model
                    .engram
                    .as_ref()
                    .unwrap()
                    .grad()
                    .iter()
                    .all(|g| *g == 0.0)
            );
        }
        assert!(model.abandoned());
        assert_eq!(weights(&model), before);
        assert!(
            model
                .params()
                .all(|param| param.exp_avg().iter().all(|m| *m == 0.0))
        );
    }

    /// Of the update's shift shared by every row, `emb_shared` stays; the rest of the update is kept.
    #[test]
    fn the_embedding_keeps_a_share_of_its_shared_shift() {
        let (tokens, targets) = batch();
        let mut models = [1.0, 0.1].map(|emb_shared| {
            model(Schedule {
                emb_shared,
                ..EVERY_STEP
            })
        });
        let before = models[0].head.weights().concat();
        let [plain, projected] = models.each_mut().map(|model| {
            model.backward(&tokens, &targets, BATCH);
            assert!(model.optimize());
            model.head.weights().concat()
        });
        let rows = before.len() / TINY.dim;
        let column_mean = |a: &[f32], b: &[f32]| -> Vec<f32> {
            let mut mean = vec![0.0f64; TINY.dim];
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                mean[i % TINY.dim] += f64::from(a - b) / rows as f64;
            }
            mean.into_iter().map(|m| m as f32).collect()
        };
        // Subtracting one shift from weights of a similar size rounds the same way
        // each time, so the means keep up to an ulp of the largest weight.
        let ulp = f32::EPSILON * before.iter().fold(0f32, |max, w| max.max(w.abs()));
        let assert_within = |what: &str, got: &[f32], want: &[f32]| {
            let error = got
                .iter()
                .zip(want)
                .fold(0f32, |max, (a, b)| max.max((a - b).abs()));
            assert!(error <= ulp, "{what}: error {error} against {ulp}");
        };
        let shared = column_mean(&plain, &before);
        let kept: Vec<f32> = shared.iter().map(|s| s * 0.1).collect();
        assert!(
            kept.iter().any(|s| s.abs() > 100.0 * ulp),
            "too small a shift to test"
        );
        assert_within("kept shift", &column_mean(&projected, &before), &kept);
        let removed = column_mean(&projected, &plain);
        for (row, (projected, plain)) in projected
            .chunks(TINY.dim)
            .zip(plain.chunks(TINY.dim))
            .enumerate()
        {
            let diff: Vec<f32> = projected.iter().zip(plain).map(|(a, b)| a - b).collect();
            assert_within(&format!("row {row}"), &diff, &removed);
        }
    }

    /// Expected values from `clip_grad_norm_` (to 1) and `torch.optim.AdamW`.
    #[test]
    fn clipped_updates_match_torch() {
        let mut master = Master::new("test".into(), vec![0.5, -2.0, 1e-3], true);
        for (step, grad) in (1..).zip([[3.0, 4.0, 0.0], [0.01, -0.02, 0.03], [-5.0, 12.0, 1.0]]) {
            let grad_scale = clip_scale(norm(&grad), 1.0);
            master.apply(
                &grad,
                &Update {
                    opt: AdamW::default(),
                    step,
                    grad_scale,
                },
            );
        }
        for (got, want) in master
            .weights
            .iter()
            .zip([0.499_819_28, -2.000_240_6, 0.000_847_766_99])
        {
            assert!(
                (got - want).abs() < 3e-7 * want.abs(),
                "{got} instead of {want}"
            );
        }
    }

    #[test]
    fn preview_cards_cover_batch_and_offsets() {
        let mut model = model(EVERY_STEP);
        let (tokens, targets) = batch();
        let (loss, cards) = model.backward_with_preview(&tokens, &targets, BATCH, true);
        assert!(loss.is_finite());
        assert_eq!(cards.len(), 5);
        for card in &cards {
            assert_eq!(card.context_ids.len(), 10);
            assert!((card.target_id as usize) < TINY.vocab_size);
            assert!((card.pred_id as usize) < TINY.vocab_size);
            assert!(card.prob > 0.0 && card.prob <= 1.0);
        }
        let (loss, none) = model.backward_with_preview(&tokens, &targets, BATCH, false);
        assert!(loss.is_finite());
        assert!(none.is_empty());
    }

    /// Whatever the chunks, the staged backward equals autodiff over the whole model.
    #[test]
    fn gradients_match_autodiff() {
        let device = Device::flex();
        let (tokens, targets) = batch();
        let whole = Positions::new(TINY.head_dim, TINY.max_seq_len, 0, &device);
        for chunks in [
            Chunks::default(),
            Chunks {
                vocab: 0,
                loss: 256,
                job_rows: 64,
                attn: 0,
            },
            Chunks {
                vocab: 300,
                loss: 100,
                job_rows: 37,
                attn: 33,
            },
            Chunks {
                vocab: 1,
                loss: 7,
                job_rows: 1,
                attn: 1,
            },
            Chunks {
                vocab: 1000,
                loss: 64,
                job_rows: 1000,
                attn: 1000,
            },
        ] {
            let mut model = model_in(Layout::DEVICE, chunks, EVERY_STEP);
            let loss = model.backward(&tokens, &targets, BATCH);

            let shape = [BATCH, TINY.max_seq_len];
            let wte = upload(&model.head.weights().concat(), &device)
                .autodiff()
                .require_grad();
            let table = wte.clone().reshape([TINY.vocab_size, TINY.dim]);
            let leaves: Vec<_> = model
                .blocks
                .iter()
                .map(|block| leaves(&block.values(&device, model.dtype())))
                .collect();
            let leaf = |param: &Param| param.value(&device).autodiff().require_grad();
            let (norm_w, norm_b) = (leaf(&model.ln_f_w), leaf(&model.ln_f_b));
            let engram = model.engram.as_ref().expect("TINY has an engram");
            let engram_w = upload(engram.weights(), &device).autodiff().require_grad();
            let engram_table = engram_w.clone().reshape([TINY.engram_rows, TINY.dim]);
            let memory = embedding(engram_table, ids(&engram_rows(&tokens), shape, &device));
            let mut x = embedding(table.clone(), ids(&tokens, shape, &device)).add(memory);
            for leaves in &leaves {
                x = BlockTensors::from_flat(&TINY, leaves.clone()).forward(&TINY, x, &whole);
            }
            let hidden = layer_norm(x, norm_w.clone(), Some(norm_b.clone()), LN_EPS);
            let logits = hidden
                .reshape([tokens.len(), TINY.dim])
                .matmul(table.transpose());
            let target = ids(&targets, [targets.len(), 1], &device);
            let want = log_softmax(logits, 1).gather(1, target).mean().neg();
            let grads = want.backward();

            assert_close("loss", &[loss], &[want.into_scalar::<f32>()]);
            assert_close(
                "wte",
                &model.head.grad(),
                &floats(wte.grad(&grads).unwrap()),
            );
            assert_close(
                "engram",
                &engram.grad(),
                &floats(engram_w.grad(&grads).unwrap()),
            );
            let want = leaves.iter().flatten().chain([&norm_w, &norm_b]);
            for (param, leaf) in model.params().zip(want) {
                let got = param.grad_values().expect("a gradient");
                assert_close(param.name(), &got, &floats(leaf.grad(&grads).unwrap()));
            }
        }
    }

    /// Wherever the pieces live and whether blocks are recomputed, training
    /// computes the same numbers: two updates of two micro-steps, clipped, with
    /// the embedding's shared shift, the head in several slices.
    #[test]
    fn every_layout_trains_alike() {
        let schedule = Schedule {
            accum: 2,
            clip_norm: Some(1.0),
            emb_shared: 0.5,
            ..Schedule::CLIENT
        };
        let chunks = Chunks {
            vocab: 300,
            loss: 100,
            job_rows: 37,
            attn: 33,
        };
        let streamed = Layout {
            head_on_device: false,
            blocks_on_device: 0,
            ..Layout::DEVICE
        };
        let layouts = [
            Layout::DEVICE,
            Layout::OFFLOAD,
            Layout {
                recompute: false,
                ..Layout::DEVICE
            },
            streamed,
            Layout {
                cache_streamed: true,
                ..streamed
            },
            Layout {
                blocks_on_device: 1,
                ..Layout::DEVICE
            },
            Layout {
                blocks_on_device: 1,
                head_on_device: false,
                recompute: false,
                ..Layout::DEVICE
            },
        ];
        let run = |layout: Layout| {
            let mut model = model_in(layout, chunks, schedule);
            let (mut losses, mut grads) = (Vec::new(), Vec::new());
            for seed in 1..=4 {
                let (tokens, targets) = batch_from(seed);
                losses.push(model.backward(&tokens, &targets, BATCH));
                if model.update_due() {
                    model.write_grads(&mut grads).unwrap();
                    assert!(model.optimize());
                }
            }
            let mut weights = Vec::new();
            model.write_weights(&mut weights).unwrap();
            let moments = seen_by_adamw(&model);
            (losses, grads, weights, moments)
        };
        let want = run(Layout::DEVICE);
        for layout in layouts {
            let got = run(layout);
            assert_eq!(got.0, want.0, "losses, {layout:?}");
            assert!(got.1 == want.1, "gradients, {layout:?}");
            assert!(got.2 == want.2, "weights, {layout:?}");
            assert!(got.3 == want.3, "moments, {layout:?}");
        }
    }
}
