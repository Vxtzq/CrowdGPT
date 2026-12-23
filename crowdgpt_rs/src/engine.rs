//! CrowdGPT training engine (Crowd-v1.6), backend-agnostic.
//!
//! Two numerical modes share one implementation:
//!
//! * [`Precision::Fp32`] — plain IEEE fp32 math, matching the official fp32 path.
//! * [`Precision::Bf16`] — bit-compatible with PyTorch bf16 autocast: linear
//!   projections round inputs, weights and outputs to bf16 (round-to-nearest-
//!   even) while accumulating in fp32; LayerNorm, softmax and cross-entropy stay
//!   fp32; SwiGLU rounds its intermediate and output; attention uses fp32 math
//!   on bf16-rounded operands; every micro-batch gradient contribution is
//!   rounded to bf16 before being added to the fp32 master gradient.
//!
//! All buffers stay fp32, so both modes work identically on NVIDIA (CUDA), AMD
//! (ROCm) and Apple (Metal) GPUs, including cards without native bf16 tensor
//! cores.

use anyhow::{Result, bail};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

use crate::backend::{Arg, Buf, Device, Precision};
use crate::params::*;

pub const EMB_SHARED: f32 = 0.1;
/// Rows of the vocabulary weight rounded per slice in bf16 mode. 8192 x 1536
/// f32 = 48 MiB of scratch, independent of the sequence length.
pub const HEAD_VOCAB_CHUNK: usize = 8192;

fn grid_for(n: usize) -> u32 {
    let blocks = n.div_ceil(256).max(1);
    blocks.min(4096) as u32
}

fn elemwise(dev: &Device, name: &str, x: &Buf, n: usize) -> Result<()> {
    dev.launch(
        name,
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(x), Arg::I64(n as i64)],
    )
}

fn k_zero(dev: &Device, x: &Buf, n: usize) -> Result<()> {
    elemwise(dev, "k_zero", x, n)
}

fn k_round(dev: &Device, x: &Buf, n: usize) -> Result<()> {
    elemwise(dev, "k_bf16_round", x, n)
}

fn k_copy(dev: &Device, dst: &Buf, src: &Buf, n: usize) -> Result<()> {
    dev.launch(
        "k_copy",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(dst), Arg::buf(src), Arg::I64(n as i64)],
    )
}

fn k_copy_round(dev: &Device, dst: &Buf, src: &Buf, n: usize) -> Result<()> {
    dev.launch(
        "k_copy_round_bf16",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(dst), Arg::buf(src), Arg::I64(n as i64)],
    )
}

fn k_scale(dev: &Device, x: &Buf, n: usize, s: f32) -> Result<()> {
    dev.launch(
        "k_scale",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(x), Arg::I64(n as i64), Arg::F32(s)],
    )
}

fn k_add_inplace(dev: &Device, a: &Buf, b: &Buf, n: usize) -> Result<()> {
    dev.launch(
        "k_add_inplace",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(a), Arg::buf(b), Arg::I64(n as i64)],
    )
}
fn k_add_round_bf16(dev: &Device, dst: &Buf, src: &Buf, n: usize) -> Result<()> {
    dev.launch(
        "k_add_round_bf16",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(dst), Arg::buf(src), Arg::I64(n as i64)],
    )
}

fn op_swiglu_fwd(dev: &Device, out: &Buf, w1: &Buf, w2: &Buf, n: usize, bf16: bool) -> Result<()> {
    dev.launch(
        "k_swiglu_fwd",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(w1),
            Arg::buf(w2),
            Arg::I64(n as i64),
            Arg::I32(bf16 as i32),
        ],
    )
}

fn op_swiglu_bwd(dev: &Device, w1: &Buf, w2: &Buf, da: &Buf, n: usize, bf16: bool) -> Result<()> {
    dev.launch(
        "k_swiglu_bwd",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(w1),
            Arg::buf(w2),
            Arg::buf(da),
            Arg::I64(n as i64),
            Arg::I32(bf16 as i32),
        ],
    )
}

fn op_ln_fwd(
    dev: &Device,
    out: &Buf,
    mean: &Buf,
    rstd: &Buf,
    x: &Buf,
    gamma: &Buf,
    beta: &Buf,
    rows: usize,
    bf16: bool,
) -> Result<()> {
    dev.launch(
        "k_ln_fwd",
        (rows as u32, 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(mean),
            Arg::buf(rstd),
            Arg::buf(x),
            Arg::buf(gamma),
            Arg::buf(beta),
            Arg::I32(rows as i32),
            Arg::I32(DIM as i32),
            Arg::F32(LN_EPS),
            Arg::I32(bf16 as i32),
        ],
    )
}

fn op_ln_bwd_dx(
    dev: &Device,
    dx: &Buf,
    dout: &Buf,
    x: &Buf,
    mean: &Buf,
    rstd: &Buf,
    gamma: &Buf,
    rows: usize,
    accum: i32,
) -> Result<()> {
    dev.launch(
        "k_ln_bwd_dx",
        (rows as u32, 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(dx),
            Arg::buf(dout),
            Arg::buf(x),
            Arg::buf(mean),
            Arg::buf(rstd),
            Arg::buf(gamma),
            Arg::I32(rows as i32),
            Arg::I32(DIM as i32),
            Arg::I32(accum),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
fn op_ln_bwd_params(
    dev: &Device,
    g: &Buf,
    p_gamma: P,
    p_beta: P,
    dout: &Buf,
    x: &Buf,
    mean: &Buf,
    rstd: &Buf,
    rows: usize,
) -> Result<()> {
    let gv = g.slice(p_gamma.off..p_beta.off + p_beta.len);
    dev.launch(
        "k_ln_bwd_params",
        (DIM.div_ceil(32) as u32, 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(&gv),
            Arg::I32((p_beta.off - p_gamma.off) as i32),
            Arg::buf(dout),
            Arg::buf(x),
            Arg::buf(mean),
            Arg::buf(rstd),
            Arg::I32(rows as i32),
            Arg::I32(DIM as i32),
        ],
    )
}

pub struct Scratch {
    pub ckpt: Vec<Buf>,
    pub ln_a: Buf,
    pub mean1: Buf,
    pub rstd1: Buf,
    pub q_rot: Buf,
    pub k_rot: Buf,
    pub k_exp: Buf,
    pub v_exp: Buf,
    pub o: Buf,
    pub o_flat: Buf,
    pub x1: Buf,
    pub ln_b: Buf,
    pub mean2: Buf,
    pub rstd2: Buf,
    pub u1: Buf,
    pub u2: Buf,
    pub z: Buf,
    pub scores: Buf,
    pub dp: Buf,
    pub dq_rot: Buf,
    pub dk_exp: Buf,
    pub dv_exp: Buf,
    pub dq_flat: Buf,
    pub dk_flat: Buf,
    pub dv_flat: Buf,
    pub t1: Buf,
    pub t2: Buf,
    pub t3: Buf,
    pub mean_f: Buf,
    pub rstd_f: Buf,
    pub x_ids: Buf,
    pub logits: Buf,
    pub x_chunk: Buf,
    pub dx_chunk: Buf,
    pub y_chunk: Buf,
    pub loss_val: Buf,
    pub norm_val: Buf,
    pub cos: Buf,
    pub sin: Buf,
    /// Reusable bf16-rounded gradient / activation scratch (nt*MLP_HIDDEN).
    pub tmp_g: Buf,
    /// Reusable rounded-input / dx scratch (nt*MLP_HIDDEN).
    pub tmp_x: Buf,
    /// Reusable bf16-rounded weight / weight-gradient scratch.
    pub tmp_w: Buf,
    /// Cached bf16-rounded wte table (optional, bf16 mode), reused across
    /// head chunks and micro-steps until the next optimizer step.
    pub wte_bf16: Option<Buf>,
    pub wte_bf16_valid: bool,
}

impl Scratch {
    fn new(dev: &Device, b: usize, t: usize) -> Result<Self> {
        let nt = b * t;
        let bh = b * N_HEADS;
        let mut ckpt = Vec::with_capacity(N_LAYERS + 1);
        for _ in 0..=N_LAYERS {
            ckpt.push(dev.alloc(nt * DIM)?);
        }
        let max_head_rows = b * LOSS_CHUNK.min(t);
        let cos = dev.clone_htod(&precompute_cos())?;
        let sin = dev.clone_htod(&precompute_sin())?;
        let tmp_w_len = (HEAD_VOCAB_CHUNK * DIM).max(MLP_HIDDEN * DIM);
        Ok(Self {
            ckpt,
            ln_a: dev.alloc(nt * DIM)?,
            mean1: dev.alloc(nt)?,
            rstd1: dev.alloc(nt)?,
            q_rot: dev.alloc(nt * DIM)?,
            k_rot: dev.alloc(nt * KV_DIM)?,
            k_exp: dev.alloc(nt * DIM)?,
            v_exp: dev.alloc(nt * DIM)?,
            o: dev.alloc(nt * DIM)?,
            o_flat: dev.alloc(nt * DIM)?,
            x1: dev.alloc(nt * DIM)?,
            ln_b: dev.alloc(nt * DIM)?,
            mean2: dev.alloc(nt)?,
            rstd2: dev.alloc(nt)?,
            u1: dev.alloc(nt * MLP_HIDDEN)?,
            u2: dev.alloc(nt * MLP_HIDDEN)?,
            z: dev.alloc(nt * MLP_HIDDEN)?,
            scores: dev.alloc(bh * ATTN_QS * t)?,
            dp: dev.alloc(bh * ATTN_QS * t)?,
            dq_rot: dev.alloc(nt * DIM)?,
            dk_exp: dev.alloc(nt * DIM)?,
            dv_exp: dev.alloc(nt * DIM)?,
            dq_flat: dev.alloc(nt * DIM)?,
            dk_flat: dev.alloc(nt * KV_DIM)?,
            dv_flat: dev.alloc(nt * KV_DIM)?,
            t1: dev.alloc(nt * DIM)?,
            t2: dev.alloc(nt * DIM)?,
            t3: dev.alloc(nt * DIM)?,
            mean_f: dev.alloc(nt)?,
            rstd_f: dev.alloc(nt)?,
            x_ids: dev.alloc(nt)?,
            logits: dev.alloc(max_head_rows * VOCAB)?,
            x_chunk: dev.alloc(max_head_rows * DIM)?,
            dx_chunk: dev.alloc(max_head_rows * DIM)?,
            y_chunk: dev.alloc(max_head_rows)?,
            loss_val: dev.alloc(1)?,
            norm_val: dev.alloc(1)?,
            cos,
            sin,
            tmp_g: dev.alloc(nt * MLP_HIDDEN)?,
            tmp_x: dev.alloc(nt * MLP_HIDDEN)?,
            tmp_w: dev.alloc(tmp_w_len)?,
            wte_bf16: None,
            wte_bf16_valid: false,
        })
    }
}

fn precompute_cos() -> Vec<f32> {
    let mut out = vec![0f32; MAX_SEQ * HEAD_DIM];
    for t in 0..MAX_SEQ {
        for j in 0..(HEAD_DIM / 2) {
            let inv = 1.0f32 / 10000f32.powf((2 * j) as f32 / HEAD_DIM as f32);
            let e = t as f32 * inv;
            let c = e.cos();
            out[t * HEAD_DIM + j] = c;
            out[t * HEAD_DIM + j + HEAD_DIM / 2] = c;
        }
    }
    out
}

fn precompute_sin() -> Vec<f32> {
    let mut out = vec![0f32; MAX_SEQ * HEAD_DIM];
    for t in 0..MAX_SEQ {
        for j in 0..(HEAD_DIM / 2) {
            let inv = 1.0f32 / 10000f32.powf((2 * j) as f32 / HEAD_DIM as f32);
            let e = t as f32 * inv;
            let s = e.sin();
            out[t * HEAD_DIM + j] = s;
            out[t * HEAD_DIM + j + HEAD_DIM / 2] = s;
        }
    }
    out
}

pub struct Params {
    pub w: Buf,
    pub g: Buf,
    pub offs: ModelOffsets,
}

pub struct Engine {
    pub gpu: Device,
    pub params: Params,
    pub scratch: Scratch,
    pub grad_a: Buf,
    pub grad_b: Buf,
    pub engram_table: Vec<f32>,
    pub engram_grads: HashMap<u32, Vec<f32>>,
    pub engram_slot: Vec<i32>,
    pub engram_m: Vec<Vec<f32>>,
    pub engram_v: Vec<Vec<f32>>,
    pub engram_t: u64,
    pub w_host: Vec<f32>,
    /// Host copy of the dense gradients, reused every optimizer step so the
    /// multi-GB buffer is not allocated and page-faulted in each window.
    pub g_host: Vec<f32>,
    pub m_host: Option<Vec<f32>>,
    pub v_host: Option<Vec<f32>>,
    pub opt_t: u64,
    pub lr: f32,
    pub eng_lr: f32,
    pub warmup_steps: u64,
    pub emb_beta: f32,
    pub eng_buf: Vec<f32>,
    pub batch: usize,
    pub seq: usize,
    pub nt: usize,
    pub rng: u64,
    pub use_engram: bool,
    pub precision: Precision,
}

impl Engine {
    pub fn new(
        dev: Device,
        model_path: &Path,
        engram_path: &Path,
        batch: usize,
        seq: usize,
        seed: u64,
        precision: Precision,
    ) -> Result<Self> {
        Self::check_dims(batch, seq)?;
        let (w, w_host) = load_model_safetensors(&dev, model_path)?;
        let engram_table = load_engram_safetensors(engram_path)?;
        Self::from_loaded(
            dev,
            w,
            w_host,
            engram_table,
            true,
            batch,
            seq,
            seed,
            precision,
        )
    }

    pub fn new_no_engram(
        dev: Device,
        model_path: &Path,
        batch: usize,
        seq: usize,
        seed: u64,
        precision: Precision,
    ) -> Result<Self> {
        Self::check_dims(batch, seq)?;
        let (w, w_host) = load_model_safetensors(&dev, model_path)?;
        Self::from_loaded(
            dev,
            w,
            w_host,
            Vec::new(),
            false,
            batch,
            seq,
            seed,
            precision,
        )
    }

    /// Build the engine from in-memory base tensors (Hugging Face blobs or the
    /// coordinator's inline bf16 stream).
    #[allow(clippy::too_many_arguments)]
    pub fn from_flat(
        dev: Device,
        model_base: &FlatSafetensors,
        engram_base: Option<&FlatSafetensors>,
        batch: usize,
        seq: usize,
        seed: u64,
        precision: Precision,
    ) -> Result<Self> {
        Self::check_dims(batch, seq)?;
        let n = model_base.numel();
        if n != EXPECTED_MODEL_NUMEL {
            bail!("model size mismatch: got {n}, expected {EXPECTED_MODEL_NUMEL}");
        }
        let mut w_host = vec![0f32; n];
        const CH: usize = 8 * 1024 * 1024;
        let mut off = 0usize;
        while off < n {
            let c = CH.min(n - off);
            model_base.read_f32(off, &mut w_host[off..off + c])?;
            off += c;
        }
        let w = upload_model(&dev, &w_host)?;
        let (engram_table, use_engram) = match engram_base {
            Some(b) => {
                if b.numel() != EXPECTED_ENGRAM_NUMEL {
                    bail!(
                        "engram size mismatch: got {}, expected {EXPECTED_ENGRAM_NUMEL}",
                        b.numel()
                    );
                }
                let mut t = vec![0f32; b.numel()];
                let mut o = 0usize;
                while o < t.len() {
                    let c = CH.min(t.len() - o);
                    b.read_f32(o, &mut t[o..o + c])?;
                    o += c;
                }
                (t, true)
            }
            None => (Vec::new(), false),
        };
        Self::from_loaded(
            dev,
            w,
            w_host,
            engram_table,
            use_engram,
            batch,
            seq,
            seed,
            precision,
        )
    }

    fn check_dims(batch: usize, seq: usize) -> Result<()> {
        if seq == 0 || seq > MAX_SEQ {
            bail!("seq must be in 1..={MAX_SEQ}");
        }
        if batch == 0 {
            bail!("batch must be >= 1");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn from_loaded(
        dev: Device,
        w: Buf,
        w_host: Vec<f32>,
        engram_table: Vec<f32>,
        use_engram: bool,
        batch: usize,
        seq: usize,
        seed: u64,
        precision: Precision,
    ) -> Result<Self> {
        let offs = ModelOffsets::new();
        let g = dev.alloc(offs.total)?;
        let mut scratch = Scratch::new(&dev, batch, seq)?;
        let nt = batch * seq;
        let grad_a = dev.alloc(nt * DIM)?;
        let grad_b = dev.alloc(nt * DIM)?;
        let eng_buf = vec![0f32; nt * DIM];
        dev.sync()?;
        if precision == Precision::Bf16 {
            // Reuse a single bf16-rounded copy of wte across head chunks and
            // micro-steps when there is comfortable VRAM headroom.
            let need_gb = (VOCAB * DIM * 4) as f64 / 1024.0f64.powi(3);
            let (free_gb, _) = dev.mem_info_gb();
            if free_gb > need_gb + 0.75
                && let Ok(b) = dev.alloc(VOCAB * DIM)
            {
                scratch.wte_bf16 = Some(b);
            }
        }
        Ok(Self {
            gpu: dev,
            params: Params { w, g, offs },
            scratch,
            grad_a,
            grad_b,
            engram_table,
            engram_grads: HashMap::new(),
            engram_slot: vec![-1; ENGRAM_BUCKETS],
            engram_m: Vec::new(),
            engram_v: Vec::new(),
            engram_t: 0,
            w_host,
            g_host: Vec::new(),
            m_host: None,
            v_host: None,
            opt_t: 0,
            lr: BASE_LR,
            eng_lr: ENG_LR,
            warmup_steps: 0,
            emb_beta: EMB_SHARED,
            eng_buf,
            batch,
            seq,
            nt,
            rng: seed.max(1),
            use_engram,
            precision,
        })
    }

    /// Configure separate base and engram learning rates.
    pub fn configure_lr(&mut self, lr: f32, eng_lr: f32, warmup_steps: u64, emb_beta: f32) {
        self.lr = lr;
        self.eng_lr = eng_lr;
        self.warmup_steps = warmup_steps;
        self.emb_beta = emb_beta;
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        x
    }

    pub fn fill_random(&mut self, out: &mut [i32]) {
        for v in out.iter_mut() {
            let r = self.next_u64();
            *v = (r % VOCAB as u64) as i32;
        }
    }

    pub fn zero_grads(&mut self) -> Result<()> {
        k_zero(&self.gpu, &self.params.g, self.params.offs.total)?;
        self.engram_grads.clear();
        Ok(())
    }

    pub fn micro_step(&mut self, x: &[i32], y: &[i32], ls: f32) -> Result<f32> {
        let nt = self.nt;
        if x.len() != nt || y.len() != nt {
            bail!("x/y length {} {} != {}", x.len(), y.len(), nt);
        }
        let b = self.batch;
        let t = self.seq;
        let dev = self.gpu.clone();
        let bf16 = self.precision == Precision::Bf16;

        // ---- Engram forward on host + build hash rows ----
        let mut hi_rows = vec![0u32; nt];
        if self.use_engram {
            for bi in 0..b {
                for ti in 0..t {
                    let idx = bi * t + ti;
                    let prev = if ti == 0 { 0u64 } else { x[idx - 1] as u64 };
                    let tok = x[idx] as u64;
                    hi_rows[idx] = ((prev * 1_000_003u64 + tok) % ENGRAM_BUCKETS as u64) as u32;
                }
            }
            let table = &self.engram_table;
            self.eng_buf
                .par_chunks_mut(DIM)
                .enumerate()
                .for_each(|(i, dst)| {
                    let r = hi_rows[i] as usize;
                    dst.copy_from_slice(&table[r * DIM..(r + 1) * DIM]);
                });
        } else {
            self.eng_buf
                .par_chunks_mut(DIM)
                .for_each(|dst| dst.fill(0.0));
        }

        let Engine {
            params,
            scratch,
            grad_a,
            grad_b,
            engram_grads,
            eng_buf,
            ..
        } = self;
        let w = &params.w;
        let g = &params.g;
        let offs = &params.offs;

        // Upload token ids and engram contribution into ckpt[0].
        let x_ids_v = scratch.x_ids.slice(0..nt);
        dev.memcpy_htod_i32(x, &x_ids_v)?;
        dev.memcpy_htod(&eng_buf[..], &scratch.ckpt[0].slice(0..nt * DIM))?;
        dev.launch(
            "k_embed_add",
            (nt as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(&scratch.ckpt[0]),
                Arg::buf(&w.slice(0..VOCAB * DIM)),
                Arg::buf(&scratch.x_ids),
                Arg::I32(nt as i32),
                Arg::I32(DIM as i32),
            ],
        )?;

        // ---- Forward blocks ----
        for l in 0..N_LAYERS {
            block_forward(&dev, w, offs, scratch, l, b, t, bf16)?;
        }

        // ---- Final LayerNorm + fused head (computes dxe and dWte) ----
        op_ln_fwd(
            &dev,
            &scratch.ln_b,
            &scratch.mean_f,
            &scratch.rstd_f,
            &scratch.ckpt[N_LAYERS],
            &offs.lnf_w.slice(w),
            &offs.lnf_b.slice(w),
            nt,
            bf16,
        )?;
        head_forward(&dev, w, g, offs, scratch, y, b, t, ls, grad_a, bf16)?;

        // ---- Final LayerNorm backward ----
        op_ln_bwd_params(
            &dev,
            g,
            offs.lnf_w,
            offs.lnf_b,
            grad_a,
            &scratch.ckpt[N_LAYERS],
            &scratch.mean_f,
            &scratch.rstd_f,
            nt,
        )?;
        op_ln_bwd_dx(
            &dev,
            grad_b,
            grad_a,
            &scratch.ckpt[N_LAYERS],
            &scratch.mean_f,
            &scratch.rstd_f,
            &offs.lnf_w.slice(w),
            nt,
            0,
        )?;

        // ---- Backward blocks ----
        let mut cur_b = true;
        for l in (0..N_LAYERS).rev() {
            if cur_b {
                block_backward(&dev, w, g, offs, scratch, l, grad_b, grad_a, b, t, bf16)?;
            } else {
                block_backward(&dev, w, g, offs, scratch, l, grad_a, grad_b, b, t, bf16)?;
            }
            cur_b = !cur_b;
        }
        let embed_grad: &Buf = if cur_b { grad_b } else { grad_a };

        // ---- Embedding backward (scatter into global wte grad) ----
        {
            let gwte = g.slice(0..VOCAB * DIM);
            dev.launch(
                "k_embed_bwd",
                (nt as u32, 1, 1),
                (256, 1, 1),
                &[
                    Arg::buf(embed_grad),
                    Arg::buf(&gwte),
                    Arg::buf(&scratch.x_ids),
                    Arg::I32(nt as i32),
                    Arg::I32(DIM as i32),
                ],
            )?;
        }

        // ---- Engram backward on host ----
        if self.use_engram {
            let dx_host = dev.clone_dtoh(embed_grad)?;
            for i in 0..nt {
                let row = hi_rows[i];
                let src = &dx_host[i * DIM..(i + 1) * DIM];
                let dst = engram_grads.entry(row).or_insert_with(|| vec![0f32; DIM]);
                for d in 0..DIM {
                    dst[d] += src[d];
                }
            }
        }

        let loss_vec = dev.clone_dtoh(&scratch.loss_val.slice(0..1))?;
        let loss_ls = loss_vec[0];
        Ok(loss_ls / ls)
    }

    /// Bytes this client has allocated on the GPU (weights, grads and workspace).
    pub fn reserved_bytes(&self) -> usize {
        let b = self.batch;
        let t = self.seq;
        let nt = self.nt;
        let bh = b * N_HEADS;
        let max_head_rows = b * LOSS_CHUNK.min(t);
        let f = 4usize;
        let mut n = 0usize;
        n += 2 * self.params.offs.total * f;
        n += 2 * nt * DIM * f;
        n += (N_LAYERS + 1) * nt * DIM * f;
        n += 2 * MAX_SEQ * HEAD_DIM * f;
        n += nt * 4 + max_head_rows * 4;
        n += 15 * nt * DIM * f;
        n += 3 * nt * KV_DIM * f;
        n += 6 * nt * f;
        n += 3 * nt * MLP_HIDDEN * f;
        n += 2 * bh * ATTN_QS * t * f;
        n += max_head_rows * VOCAB * f;
        n += 2 * max_head_rows * DIM * f;
        n += 2 * f;
        let tmp_w_len = (HEAD_VOCAB_CHUNK * DIM).max(MLP_HIDDEN * DIM);
        n += (tmp_w_len + 2 * nt * MLP_HIDDEN) * f;
        n
    }

    /// Per-parameter L2 norms of the dense gradient buffer (debug/verification only).
    pub fn grad_norms(&self) -> Result<Vec<(String, f64)>> {
        let g = self.gpu.clone_dtoh(&self.params.g)?;
        let offs = &self.params.offs;
        let mut out: Vec<(String, f64)> = Vec::new();
        let mut add = |name: String, p: P| {
            let s = &g[p.off..p.off + p.len];
            let acc: f64 = s
                .par_iter()
                .with_min_len(4096)
                .map(|&v| (v as f64) * (v as f64))
                .sum();
            out.push((name, acc.sqrt()));
        };
        add("wte.weight".into(), offs.wte);
        for (l, b) in offs.blocks.iter().enumerate() {
            for (k, p) in [
                ("ln_1.weight", b.ln1_w),
                ("ln_1.bias", b.ln1_b),
                ("attn.wq.weight", b.wq),
                ("attn.wk.weight", b.wk),
                ("attn.wv.weight", b.wv),
                ("attn.wo.weight", b.wo),
                ("ln_2.weight", b.ln2_w),
                ("ln_2.bias", b.ln2_b),
                ("mlp.w1.weight", b.w1),
                ("mlp.w2.weight", b.w2),
                ("mlp.w3.weight", b.w3),
            ] {
                add(format!("blocks.{l}.{k}"), p);
            }
        }
        add("ln_f.weight".into(), offs.lnf_w);
        add("ln_f.bias".into(), offs.lnf_b);
        Ok(out)
    }

    pub fn window_end(&mut self) -> Result<(f64, f32, bool)> {
        self.window_end_scaled(0, 0)
    }

    pub fn window_end_scaled(
        &mut self,
        accum_count: usize,
        accum_target: usize,
    ) -> Result<(f64, f32, bool)> {
        let start = std::time::Instant::now();
        let dev = self.gpu.clone();
        let total = self.params.offs.total;
        let factor = if accum_count > 0 && accum_count < accum_target {
            accum_target as f32 / accum_count as f32
        } else {
            1.0
        };
        if factor != 1.0 {
            k_scale(&dev, &self.params.g, total, factor)?;
            for gv in self.engram_grads.values_mut() {
                for v in gv.iter_mut() {
                    *v *= factor;
                }
            }
        }
        k_zero(&dev, &self.scratch.norm_val, 1)?;
        dev.launch(
            "k_sumsq",
            (grid_for(total), 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(&self.params.g),
                Arg::I64(total as i64),
                Arg::buf(&self.scratch.norm_val),
            ],
        )?;
        let norm_vec = dev.clone_dtoh(&self.scratch.norm_val.slice(0..1))?;
        let norm = norm_vec[0].max(0.0).sqrt();
        let mut finite = norm.is_finite();
        if finite {
            'outer: for gv in self.engram_grads.values() {
                for &v in gv {
                    if !v.is_finite() {
                        finite = false;
                        break 'outer;
                    }
                }
            }
        }
        if finite {
            let coef = (1.0f32 / (norm + 1e-6)).min(1.0);
            if coef < 1.0 {
                k_scale(&dev, &self.params.g, total, coef)?;
            }
            if self.g_host.len() != total {
                self.g_host = vec![0f32; total];
            }
            dev.copy_dtoh(&self.params.g, &mut self.g_host)?;
            let t = self.opt_t + 1;
            if self.m_host.is_none() {
                self.m_host = Some(vec![0f32; total]);
                self.v_host = Some(vec![0f32; total]);
            }
            let warm_scale = if self.warmup_steps > 0 {
                ((self.opt_t + 1) as f64 / self.warmup_steps as f64).min(1.0) as f32
            } else {
                1.0
            };
            let lr = self.lr * warm_scale;
            let eng_lr = self.eng_lr * warm_scale;
            let emb_beta = self.emb_beta;
            {
                let w_host = &mut self.w_host;
                let m_host = self.m_host.as_mut().unwrap();
                let v_host = self.v_host.as_mut().unwrap();
                let wte_len = VOCAB * DIM;
                let m0 = if emb_beta < 1.0 {
                    Some(wte_row_mean(&w_host[..wte_len]))
                } else {
                    None
                };
                dense_adamw_step(
                    w_host,
                    &self.g_host,
                    m_host,
                    v_host,
                    &self.params.offs,
                    t,
                    lr,
                );
                if let Some(m0) = m0 {
                    wte_project_step(&mut w_host[..wte_len], &m0, emb_beta);
                }
            }
            {
                let wv = self.params.w.slice(0..total);
                dev.memcpy_htod(&self.w_host[..], &wv)?;
                self.scratch.wte_bf16_valid = false;
            }
            let et = self.engram_t + 1;
            engram_step(
                &mut self.engram_table,
                &mut self.engram_grads,
                &mut self.engram_slot,
                &mut self.engram_m,
                &mut self.engram_v,
                et,
                eng_lr,
            );
            self.engram_t = et;
            self.opt_t = t;
        }
        self.engram_grads.clear();
        k_zero(&dev, &self.params.g, total)?;
        dev.sync()?;
        Ok((start.elapsed().as_secs_f64(), norm, finite))
    }
}

fn upload_model(dev: &Device, w_host: &[f32]) -> Result<Buf> {
    let n = w_host.len();
    let w_gpu = dev.alloc(n)?;
    let chunk_elems = 8 * 1024 * 1024usize;
    let mut start = 0usize;
    while start < n {
        let count = chunk_elems.min(n - start);
        let dst = w_gpu.slice(start..start + count);
        dev.memcpy_htod(&w_host[start..start + count], &dst)?;
        start += count;
    }
    Ok(w_gpu)
}

fn wte_row_mean(wte: &[f32]) -> Vec<f64> {
    let partial = wte
        .par_chunks(DIM * 256)
        .map(|rows| {
            let mut acc = vec![0f64; DIM];
            for r in rows.chunks_exact(DIM) {
                for d in 0..DIM {
                    acc[d] += r[d] as f64;
                }
            }
            acc
        })
        .reduce(
            || vec![0f64; DIM],
            |mut a, b| {
                for d in 0..DIM {
                    a[d] += b[d];
                }
                a
            },
        );
    let inv = 1.0 / VOCAB as f64;
    partial.into_iter().map(|v| v * inv).collect()
}

fn wte_project_step(wte: &mut [f32], m0: &[f64], beta: f32) {
    let m1 = wte_row_mean(wte);
    let f = (1.0 - beta) as f64;
    let dm: Vec<f32> = (0..DIM).map(|d| ((m1[d] - m0[d]) * f) as f32).collect();
    wte.par_chunks_mut(DIM).for_each(|row| {
        for d in 0..DIM {
            row[d] -= dm[d];
        }
    });
}

fn dense_adamw_step(
    w: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    offs: &ModelOffsets,
    t: u64,
    lr: f32,
) {
    let b1 = BASE_BETA1;
    let b2 = BASE_BETA2;
    let bc1 = 1.0 - b1.powf(t as f32);
    let bc2 = 1.0 - b2.powf(t as f32);
    let step_size = lr / bc1;
    let inv_bc2_sqrt = 1.0 / bc2.sqrt();
    let eps = BASE_EPS;
    let omb1 = 1.0 - b1;
    let omb2 = 1.0 - b2;
    for &(p, wd) in &offs.all {
        let end = p.off + p.len;
        let ws = &mut w[p.off..end];
        let ms = &mut m[p.off..end];
        let vs = &mut v[p.off..end];
        let gs = &g[p.off..end];
        let decay = 1.0 - lr * if wd { BASE_WD } else { 0.0 };
        let update = |ws: &mut [f32], ms: &mut [f32], vs: &mut [f32], gs: &[f32]| {
            for i in 0..ws.len() {
                let gv = gs[i];
                let mv = b1 * ms[i] + omb1 * gv;
                let vv = b2 * vs[i] + omb2 * gv * gv;
                ms[i] = mv;
                vs[i] = vv;
                let denom = vv.sqrt() * inv_bc2_sqrt + eps;
                ws[i] = ws[i] * decay - step_size * (mv / denom);
            }
        };
        const CH: usize = 16384;
        if ws.len() >= CH * 2 {
            ws.par_chunks_mut(CH)
                .zip(ms.par_chunks_mut(CH))
                .zip(vs.par_chunks_mut(CH))
                .zip(gs.par_chunks(CH))
                .for_each(|(((wc, mc), vc), gc)| update(wc, mc, vc, gc));
        } else {
            update(ws, ms, vs, gs);
        }
    }
}

/// (row, slot, gradient then step, first moment, second moment)
type EngramWork = (usize, usize, Vec<f32>, Vec<f32>, Vec<f32>);

/// Sparse Adam over the engram rows that received gradients. Slots for new
/// rows are assigned in order first; the per-row updates are independent, so
/// they run in parallel with the same per-element arithmetic as a serial loop.
fn engram_step(
    table: &mut [f32],
    grads: &mut HashMap<u32, Vec<f32>>,
    slot_of_row: &mut [i32],
    m_rows: &mut Vec<Vec<f32>>,
    v_rows: &mut Vec<Vec<f32>>,
    t: u64,
    lr_in: f32,
) {
    let bc1 = 1.0 - ENG_BETA1.powf(t as f32);
    let bc2 = 1.0 - ENG_BETA2.powf(t as f32);
    let lr = lr_in / bc1;
    let omb1 = 1.0 - ENG_BETA1;
    let omb2 = 1.0 - ENG_BETA2;

    // Each work item owns its row's gradient and Adam moments while the
    // update runs; the moments go back to their slots afterwards.
    let mut work: Vec<EngramWork> = grads
        .drain()
        .map(|(row_u, g)| {
            let r = row_u as usize;
            let slot = if slot_of_row[r] < 0 {
                let s = m_rows.len();
                slot_of_row[r] = s as i32;
                m_rows.push(vec![0f32; DIM]);
                v_rows.push(vec![0f32; DIM]);
                s
            } else {
                slot_of_row[r] as usize
            };
            let m = std::mem::take(&mut m_rows[slot]);
            let v = std::mem::take(&mut v_rows[slot]);
            (r, slot, g, m, v)
        })
        .collect();

    // Update the moments and turn each gradient vector into the row's step.
    work.par_iter_mut().for_each(|(_, _, g, m, v)| {
        for d in 0..DIM {
            let gv = g[d];
            let mv = ENG_BETA1 * m[d] + omb1 * gv;
            let vv = ENG_BETA2 * v[d] + omb2 * gv * gv;
            m[d] = mv;
            v[d] = vv;
            let denom = (vv / bc2).sqrt() + ENG_EPS;
            g[d] = (mv / denom) * lr;
        }
    });

    // Apply the steps to the table rows in parallel (each row appears once).
    let mut item_of_row = vec![u32::MAX; table.len() / DIM];
    for (i, (r, ..)) in work.iter().enumerate() {
        item_of_row[*r] = i as u32;
    }
    table
        .par_chunks_mut(DIM)
        .zip(item_of_row.par_iter())
        .filter(|(_, i)| **i != u32::MAX)
        .for_each(|(p, &i)| {
            let step = &work[i as usize].2;
            for d in 0..DIM {
                p[d] -= step[d];
            }
        });

    for (_, slot, _, m, v) in work {
        m_rows[slot] = m;
        v_rows[slot] = v;
    }
}

/// Row-major linear forward: `y = x @ w^T` (m x k by n x k). `x` is rounded to
/// bf16 into `tmp_g` first when needed; `w` is rounded into `tmp_w`. The output
/// `y` has row stride `ldy`; it is rounded to bf16 in bf16 mode.
#[allow(clippy::too_many_arguments)]
fn linear_fwd(
    dev: &Device,
    x: &Buf,
    m: usize,
    k: usize,
    w: &Buf,
    n: usize,
    y: &Buf,
    ldy: usize,
    tmp_g: &Buf,
    tmp_w: &Buf,
    bf16: bool,
    x_bf16: bool,
    round_y: bool,
) -> Result<()> {
    if bf16 && dev.native_bf16_gemm() {
        // Tensor-core bf16 GEMM: the operands are rounded while being packed.
        let _ = (tmp_g, tmp_w, x_bf16);
        dev.gemm_bf16_ld(false, true, m, n, k, 1.0, x, k, w, k, 0.0, y, ldy)?;
        if round_y {
            if ldy == n {
                k_round(dev, y, m * n)?;
            } else {
                for r in 0..m {
                    let seg = y.slice(r * ldy..r * ldy + n);
                    k_round(dev, &seg, n)?;
                }
            }
        }
        Ok(())
    } else if bf16 {
        // x_bf16: x already holds bf16-rounded values (LayerNorm output,
        // SwiGLU output, or attention output), so casting it is a no-op.
        let xr_tmp = tmp_g.slice(0..m * k);
        let xr: &Buf = if x_bf16 {
            x
        } else {
            k_copy_round(dev, &xr_tmp, x, m * k)?;
            &xr_tmp
        };
        let wr = tmp_w.slice(0..n * k);
        k_copy_round(dev, &wr, w, n * k)?;
        dev.gemm_ld(false, true, m, n, k, 1.0, xr, k, &wr, k, 0.0, y, ldy)?;
        // round_y=false: the consumer kernel fuses the bf16 output round.
        if round_y {
            if ldy == n {
                k_round(dev, y, m * n)?;
            } else {
                for r in 0..m {
                    let seg = y.slice(r * ldy..r * ldy + n);
                    k_round(dev, &seg, n)?;
                }
            }
        }
        Ok(())
    } else {
        dev.gemm_ld(false, true, m, n, k, 1.0, x, 0, w, 0, 0.0, y, ldy)
    }
}

/// Linear backward: given `grad_y` (m x n) computes `dx` (m x k, written to
/// `dx_buf`, rounded to bf16 in bf16 mode) and accumulates `dw` into `grad_w`
/// (n x k). `x` is the forward input. In bf16 mode inputs, weights and
/// gradients are rounded exactly like PyTorch autocast.
#[allow(clippy::too_many_arguments)]
fn linear_bwd(
    dev: &Device,
    grad_y: &Buf,
    m: usize,
    x: &Buf,
    k: usize,
    w: &Buf,
    n: usize,
    grad_w: &Buf,
    dx_buf: &Buf,
    dx_accumulate: bool,
    tmp_g: &Buf,
    tmp_x: &Buf,
    tmp_w: &Buf,
    bf16: bool,
    grad_y_bf16: bool,
    x_bf16: bool,
) -> Result<()> {
    if bf16 && dev.native_bf16_gemm() {
        let _ = (tmp_g, grad_y_bf16, x_bf16);
        let dw = tmp_w.slice(n * k..2 * n * k);
        dev.gemm_bf16_ld(true, false, n, k, m, 1.0, grad_y, n, x, k, 0.0, &dw, k)?;
        k_add_round_bf16(dev, grad_w, &dw, n * k)?;
        let dxc = tmp_x.slice(0..m * k);
        dev.gemm_bf16_ld(false, false, m, k, n, 1.0, grad_y, n, w, k, 0.0, &dxc, k)?;
        if dx_accumulate {
            k_add_round_bf16(dev, dx_buf, &dxc, m * k)?;
        } else {
            k_copy_round(dev, dx_buf, &dxc, m * k)?;
        }
    } else if bf16 {
        // grad_y_bf16 / x_bf16: the operand already holds bf16-rounded values
        // (SwiGLU backward output, SwiGLU forward output or attention output),
        // so the autocast cast is the identity and can be skipped.
        let gy_tmp = tmp_g.slice(0..m * n);
        let gy: &Buf = if grad_y_bf16 {
            grad_y
        } else {
            k_copy_round(dev, &gy_tmp, grad_y, m * n)?;
            &gy_tmp
        };
        let xr_tmp = tmp_x.slice(0..m * k);
        let xr: &Buf = if x_bf16 {
            x
        } else {
            k_copy_round(dev, &xr_tmp, x, m * k)?;
            &xr_tmp
        };
        let wr = tmp_w.slice(0..n * k);
        k_copy_round(dev, &wr, w, n * k)?;
        let dw = tmp_w.slice(n * k..2 * n * k);
        dev.gemm_ld(true, false, n, k, m, 1.0, gy, 0, xr, 0, 0.0, &dw, k)?;
        // round(dw) then add into grad_w, fused into one pass.
        k_add_round_bf16(dev, grad_w, &dw, n * k)?;
        // dX contribution is rounded to bf16 before being added to any
        // accumulated dx, matching autocast's per-op gradient rounding.
        let dxc = tmp_x.slice(0..m * k);
        dev.gemm_ld(false, false, m, k, n, 1.0, gy, 0, &wr, 0, 0.0, &dxc, k)?;
        if dx_accumulate {
            k_add_round_bf16(dev, dx_buf, &dxc, m * k)?;
        } else {
            k_copy_round(dev, dx_buf, &dxc, m * k)?;
        }
    } else {
        dev.gemm_ld(true, false, n, k, m, 1.0, grad_y, 0, x, 0, 1.0, grad_w, k)?;
        let beta = if dx_accumulate { 1.0 } else { 0.0 };
        dev.gemm_ld(false, false, m, k, n, 1.0, grad_y, 0, w, 0, beta, dx_buf, k)?;
    }
    Ok(())
}

fn shader_arg_i32(v: i32) -> Arg {
    Arg::I32(v)
}

#[allow(clippy::too_many_arguments)]
fn block_forward(
    dev: &Device,
    w: &Buf,
    offs: &ModelOffsets,
    scratch: &mut Scratch,
    l: usize,
    b: usize,
    t: usize,
    bf16: bool,
) -> Result<()> {
    let nt = b * t;
    let bo = &offs.blocks[l];
    let Scratch {
        ckpt,
        ln_a,
        mean1,
        rstd1,
        q_rot,
        k_rot,
        k_exp,
        v_exp,
        o,
        o_flat,
        x1,
        ln_b,
        mean2,
        rstd2,
        u1,
        u2,
        z,
        scores,
        t1,
        cos,
        sin,
        tmp_g,
        tmp_w,
        ..
    } = scratch;
    let (left, right) = ckpt.split_at(l + 1);
    let h_in = left[l].slice(0..nt * DIM);
    let h_out = right[0].slice(0..nt * DIM);

    op_ln_fwd(
        dev,
        ln_a,
        mean1,
        rstd1,
        &h_in,
        &bo.ln1_w.slice(w),
        &bo.ln1_b.slice(w),
        nt,
        bf16,
    )?;

    // q = rope(wq ln_a)
    linear_fwd(
        dev,
        &ln_a.slice(0..nt * DIM),
        nt,
        DIM,
        &bo.wq.slice(w),
        DIM,
        &t1.slice(0..nt * DIM),
        DIM,
        tmp_g,
        tmp_w,
        bf16,
        true,
        false,
    )?;
    rope_fwd(
        dev,
        &q_rot.slice(0..nt * DIM),
        &t1.slice(0..nt * DIM),
        cos,
        sin,
        b,
        t,
        N_HEADS,
        bf16,
    )?;

    // k = expand(rope(wk ln_a))
    linear_fwd(
        dev,
        &ln_a.slice(0..nt * DIM),
        nt,
        DIM,
        &bo.wk.slice(w),
        KV_DIM,
        &t1.slice(0..nt * KV_DIM),
        KV_DIM,
        tmp_g,
        tmp_w,
        bf16,
        true,
        false,
    )?;
    rope_fwd(
        dev,
        &k_rot.slice(0..nt * KV_DIM),
        &t1.slice(0..nt * KV_DIM),
        cos,
        sin,
        b,
        t,
        N_KV_HEADS,
        bf16,
    )?;
    expand_heads(
        dev,
        &k_exp.slice(0..nt * DIM),
        &k_rot.slice(0..nt * KV_DIM),
        b,
        t,
        false,
    )?;

    // v = expand(wv ln_a)
    linear_fwd(
        dev,
        &ln_a.slice(0..nt * DIM),
        nt,
        DIM,
        &bo.wv.slice(w),
        KV_DIM,
        &t1.slice(0..nt * KV_DIM),
        KV_DIM,
        tmp_g,
        tmp_w,
        bf16,
        true,
        true,
    )?;
    expand_heads(
        dev,
        &v_exp.slice(0..nt * DIM),
        &t1.slice(0..nt * KV_DIM),
        b,
        t,
        true,
    )?;

    attention_forward(
        dev,
        &q_rot.slice(0..nt * DIM),
        &k_exp.slice(0..nt * DIM),
        &v_exp.slice(0..nt * DIM),
        &o.slice(0..nt * DIM),
        &scores.slice(0..b * N_HEADS * ATTN_QS * t),
        b,
        t,
        bf16,
    )?;
    dev.launch(
        "k_oh_to_flat",
        (nt as u32, 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(&o_flat.slice(0..nt * DIM)),
            Arg::buf(&o.slice(0..nt * DIM)),
            shader_arg_i32(b as i32),
            shader_arg_i32(t as i32),
            shader_arg_i32(N_HEADS as i32),
            shader_arg_i32(HEAD_DIM as i32),
            shader_arg_i32(bf16 as i32),
        ],
    )?;

    // x1 = h_in + wo o_flat
    linear_fwd(
        dev,
        &o_flat.slice(0..nt * DIM),
        nt,
        DIM,
        &bo.wo.slice(w),
        DIM,
        &x1.slice(0..nt * DIM),
        DIM,
        tmp_g,
        tmp_w,
        bf16,
        true,
        true,
    )?;
    k_add_inplace(dev, &x1.slice(0..nt * DIM), &h_in, nt * DIM)?;

    // MLP
    op_ln_fwd(
        dev,
        ln_b,
        mean2,
        rstd2,
        &x1.slice(0..nt * DIM),
        &bo.ln2_w.slice(w),
        &bo.ln2_b.slice(w),
        nt,
        bf16,
    )?;
    linear_fwd(
        dev,
        &ln_b.slice(0..nt * DIM),
        nt,
        DIM,
        &bo.w1.slice(w),
        MLP_HIDDEN,
        &u1.slice(0..nt * MLP_HIDDEN),
        MLP_HIDDEN,
        tmp_g,
        tmp_w,
        bf16,
        true,
        true,
    )?;
    linear_fwd(
        dev,
        &ln_b.slice(0..nt * DIM),
        nt,
        DIM,
        &bo.w2.slice(w),
        MLP_HIDDEN,
        &u2.slice(0..nt * MLP_HIDDEN),
        MLP_HIDDEN,
        tmp_g,
        tmp_w,
        bf16,
        true,
        true,
    )?;
    op_swiglu_fwd(
        dev,
        &z.slice(0..nt * MLP_HIDDEN),
        &u1.slice(0..nt * MLP_HIDDEN),
        &u2.slice(0..nt * MLP_HIDDEN),
        nt * MLP_HIDDEN,
        bf16,
    )?;
    linear_fwd(
        dev,
        &z.slice(0..nt * MLP_HIDDEN),
        nt,
        MLP_HIDDEN,
        &bo.w3.slice(w),
        DIM,
        &h_out,
        DIM,
        tmp_g,
        tmp_w,
        bf16,
        true,
        true,
    )?;
    k_add_inplace(dev, &h_out, &x1.slice(0..nt * DIM), nt * DIM)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn rope_fwd(
    dev: &Device,
    out: &Buf,
    inp: &Buf,
    cos: &Buf,
    sin: &Buf,
    b: usize,
    t: usize,
    heads: usize,
    rnd: bool,
) -> Result<()> {
    dev.launch(
        "k_rope_fwd",
        ((b * t * heads) as u32, 1, 1),
        (128, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(inp),
            Arg::buf(cos),
            Arg::buf(sin),
            shader_arg_i32(b as i32),
            shader_arg_i32(t as i32),
            shader_arg_i32(heads as i32),
            shader_arg_i32(HEAD_DIM as i32),
            shader_arg_i32(rnd as i32),
        ],
    )
}

fn expand_heads(
    dev: &Device,
    out: &Buf,
    input: &Buf,
    b: usize,
    t: usize,
    flat: bool,
) -> Result<()> {
    let nt = b * t;
    let name = if flat { "k_expand_flat" } else { "k_kv_expand" };
    dev.launch(
        name,
        ((nt * N_HEADS) as u32, 1, 1),
        (128, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(input),
            shader_arg_i32(b as i32),
            shader_arg_i32(t as i32),
            shader_arg_i32(N_KV_HEADS as i32),
            shader_arg_i32(N_HEADS as i32),
            shader_arg_i32(HEAD_DIM as i32),
            shader_arg_i32(N_REP as i32),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
fn attention_forward(
    dev: &Device,
    q: &Buf,
    k: &Buf,
    v: &Buf,
    o: &Buf,
    s: &Buf,
    b: usize,
    t: usize,
    _bf16: bool,
) -> Result<()> {
    let bh = b * N_HEADS;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let mut i0 = 0usize;
    while i0 < t {
        let qs = ATTN_QS.min(t - i0);
        let e = (i0 + ATTN_QS).min(t);
        let sz = bh * qs * e;
        let q_len = (bh - 1) * t * HEAD_DIM + qs * HEAD_DIM;
        let kv_len = (bh - 1) * t * HEAD_DIM + e * HEAD_DIM;
        let q_chunk = q.slice(i0 * HEAD_DIM..i0 * HEAD_DIM + q_len);
        let k_pref = k.slice(0..kv_len);
        let v_pref = v.slice(0..kv_len);
        {
            let sv = s.slice(0..sz);
            dev.bgemm_nt(
                bh,
                qs,
                e,
                HEAD_DIM,
                scale,
                &q_chunk,
                t * HEAD_DIM,
                &k_pref,
                t * HEAD_DIM,
                0.0,
                &sv,
                qs * e,
            )?;
            dev.launch(
                "k_softmax_causal",
                ((bh * qs) as u32, 1, 1),
                (256, 1, 1),
                &[
                    Arg::buf(&sv),
                    shader_arg_i32(bh as i32),
                    shader_arg_i32(qs as i32),
                    shader_arg_i32(e as i32),
                    shader_arg_i32(i0 as i32),
                ],
            )?;
        }
        {
            let p = s.slice(0..sz);
            let ov = o.slice(i0 * HEAD_DIM..i0 * HEAD_DIM + q_len);
            dev.bgemm_nn(
                bh,
                qs,
                HEAD_DIM,
                e,
                1.0,
                &p,
                qs * e,
                &v_pref,
                t * HEAD_DIM,
                0.0,
                &ov,
                t * HEAD_DIM,
            )?;
        }
        i0 += ATTN_QS;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn attention_backward(
    dev: &Device,
    q: &Buf,
    k: &Buf,
    v: &Buf,
    do_: &Buf,
    dq: &Buf,
    dk: &Buf,
    dv: &Buf,
    s: &Buf,
    dp: &Buf,
    b: usize,
    t: usize,
    _bf16: bool,
) -> Result<()> {
    let bh = b * N_HEADS;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let nt = b * t;
    k_zero(dev, &dq.slice(0..nt * DIM), nt * DIM)?;
    k_zero(dev, &dk.slice(0..nt * DIM), nt * DIM)?;
    k_zero(dev, &dv.slice(0..nt * DIM), nt * DIM)?;
    let mut i0 = 0usize;
    while i0 < t {
        let qs = ATTN_QS.min(t - i0);
        let e = (i0 + ATTN_QS).min(t);
        let sz = bh * qs * e;
        let q_len = (bh - 1) * t * HEAD_DIM + qs * HEAD_DIM;
        let kv_len = (bh - 1) * t * HEAD_DIM + e * HEAD_DIM;
        let q_chunk = q.slice(i0 * HEAD_DIM..i0 * HEAD_DIM + q_len);
        let k_pref = k.slice(0..kv_len);
        let v_pref = v.slice(0..kv_len);
        let do_chunk = do_.slice(i0 * HEAD_DIM..i0 * HEAD_DIM + q_len);

        {
            let sv = s.slice(0..sz);
            dev.bgemm_nt(
                bh,
                qs,
                e,
                HEAD_DIM,
                scale,
                &q_chunk,
                t * HEAD_DIM,
                &k_pref,
                t * HEAD_DIM,
                0.0,
                &sv,
                qs * e,
            )?;
            dev.launch(
                "k_softmax_causal",
                ((bh * qs) as u32, 1, 1),
                (256, 1, 1),
                &[
                    Arg::buf(&sv),
                    shader_arg_i32(bh as i32),
                    shader_arg_i32(qs as i32),
                    shader_arg_i32(e as i32),
                    shader_arg_i32(i0 as i32),
                ],
            )?;
        }
        let p = s.slice(0..sz);

        {
            let dpv = dp.slice(0..sz);
            dev.bgemm_nt(
                bh,
                qs,
                e,
                HEAD_DIM,
                1.0,
                &do_chunk,
                t * HEAD_DIM,
                &v_pref,
                t * HEAD_DIM,
                0.0,
                &dpv,
                qs * e,
            )?;
            dev.launch(
                "k_softmax_causal_bwd",
                ((bh * qs) as u32, 1, 1),
                (256, 1, 1),
                &[
                    Arg::buf(&dpv),
                    Arg::buf(&p),
                    shader_arg_i32(bh as i32),
                    shader_arg_i32(qs as i32),
                    shader_arg_i32(e as i32),
                    shader_arg_i32(i0 as i32),
                    Arg::F32(scale),
                ],
            )?;
        }
        let ds = dp.slice(0..sz);

        {
            let dqv = dq.slice(i0 * HEAD_DIM..i0 * HEAD_DIM + q_len);
            dev.bgemm_nn(
                bh,
                qs,
                HEAD_DIM,
                e,
                1.0,
                &ds,
                qs * e,
                &k_pref,
                t * HEAD_DIM,
                0.0,
                &dqv,
                t * HEAD_DIM,
            )?;
        }
        {
            let dkv = dk.slice(0..kv_len);
            dev.bgemm_tn(
                bh,
                e,
                HEAD_DIM,
                qs,
                1.0,
                &ds,
                qs * e,
                &q_chunk,
                t * HEAD_DIM,
                1.0,
                &dkv,
                t * HEAD_DIM,
            )?;
        }
        {
            let dvv = dv.slice(0..kv_len);
            dev.bgemm_tn(
                bh,
                e,
                HEAD_DIM,
                qs,
                1.0,
                &p,
                qs * e,
                &do_chunk,
                t * HEAD_DIM,
                1.0,
                &dvv,
                t * HEAD_DIM,
            )?;
        }
        i0 += ATTN_QS;
    }
    // In [B,H,T,D] layout the strides above are head-major; the buffers are
    // sized nt*DIM and store dq in that same head-major layout. The bf16
    // rounding of these gradients is fused into the reduce kernels below.
    Ok(())
}

/// Fused head: loss, dX and dWte with exact bf16 autocast rounding and vocab
/// slicing to bound scratch memory.
#[allow(clippy::too_many_arguments)]
fn head_forward(
    dev: &Device,
    w: &Buf,
    g: &Buf,
    offs: &ModelOffsets,
    scratch: &mut Scratch,
    y_host: &[i32],
    b: usize,
    t: usize,
    ls: f32,
    dxe: &Buf,
    bf16: bool,
) -> Result<()> {
    let Scratch {
        ln_b,
        logits,
        x_chunk,
        dx_chunk,
        y_chunk,
        loss_val,
        tmp_w,
        wte_bf16,
        wte_bf16_valid,
        ..
    } = scratch;
    let xe = ln_b;
    k_zero(dev, loss_val, 1)?;
    let wte = offs.wte.slice(w);
    let gwte = g.slice(0..VOCAB * DIM);
    // Native bf16 GEMM: operands are rounded while being packed, so wte is
    // passed as is and the rounded copies are skipped.
    let native = bf16 && dev.native_bf16_gemm();
    let use_wte_cache = if bf16 && !native && wte_bf16.is_some() {
        if !*wte_bf16_valid {
            let cache = wte_bf16.as_ref().unwrap();
            k_copy_round(dev, cache, &wte, VOCAB * DIM)?;
            *wte_bf16_valid = true;
        }
        true
    } else {
        false
    };
    let nc = t.div_ceil(LOSS_CHUNK);
    let max_rows = b * LOSS_CHUNK.min(t);
    let mut y_host_chunk = vec![0i32; max_rows];
    let mut t0 = 0usize;
    while t0 < t {
        let len = LOSS_CHUNK.min(t - t0);
        let rows = b * len;
        let scale = ls / ((rows * nc) as f32);
        dev.launch(
            "k_pack_rows",
            (rows as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(&x_chunk.slice(0..rows * DIM)),
                Arg::buf(&xe.slice(0..b * t * DIM)),
                shader_arg_i32(b as i32),
                shader_arg_i32(t as i32),
                shader_arg_i32(DIM as i32),
                shader_arg_i32(t0 as i32),
                shader_arg_i32(len as i32),
            ],
        )?;
        for bi in 0..b {
            for i in 0..len {
                y_host_chunk[bi * len + i] = y_host[bi * t + t0 + i];
            }
        }
        {
            let yv = y_chunk.slice(0..rows);
            dev.memcpy_htod_i32(&y_host_chunk[..rows], &yv)?;
        }
        let xv = x_chunk.slice(0..rows * DIM);
        let logv_full = logits.slice(0..rows * VOCAB);
        // logits = x @ wte^T, vocab-sliced with row stride VOCAB.
        let mut v0 = 0usize;
        while v0 < VOCAB {
            let vlen = HEAD_VOCAB_CHUNK.min(VOCAB - v0);
            let wr = if use_wte_cache {
                wte_bf16
                    .as_ref()
                    .unwrap()
                    .slice(v0 * DIM..(v0 + vlen) * DIM)
            } else if bf16 && !native {
                let wr = tmp_w.slice(0..vlen * DIM);
                k_copy_round(
                    dev,
                    &wr,
                    &wte.slice(v0 * DIM..(v0 + vlen) * DIM),
                    vlen * DIM,
                )?;
                wr
            } else {
                wte.slice(v0 * DIM..(v0 + vlen) * DIM)
            };
            let c_slice = logits.slice(v0..(rows - 1) * VOCAB + v0 + vlen);
            dev.gemm_ld_as(
                native, false, true, rows, vlen, DIM, 1.0, &xv, DIM, &wr, DIM, 0.0, &c_slice, VOCAB,
            )?;
            v0 += vlen;
        }
        dev.launch(
            "k_ce_grad",
            (rows as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(&logv_full),
                Arg::buf(y_chunk),
                shader_arg_i32(rows as i32),
                shader_arg_i32(VOCAB as i32),
                Arg::F32(scale),
                Arg::buf(loss_val),
                shader_arg_i32(bf16 as i32),
            ],
        )?;
        // dX = grad @ wte (accumulate over vocab slices in fp32, round once).
        let dxv = dx_chunk.slice(0..rows * DIM);
        k_zero(dev, &dxv, rows * DIM)?;
        let mut v0 = 0usize;
        while v0 < VOCAB {
            let vlen = HEAD_VOCAB_CHUNK.min(VOCAB - v0);
            let wr = if use_wte_cache {
                wte_bf16
                    .as_ref()
                    .unwrap()
                    .slice(v0 * DIM..(v0 + vlen) * DIM)
            } else if bf16 && !native {
                let wr = tmp_w.slice(0..vlen * DIM);
                k_copy_round(
                    dev,
                    &wr,
                    &wte.slice(v0 * DIM..(v0 + vlen) * DIM),
                    vlen * DIM,
                )?;
                wr
            } else {
                wte.slice(v0 * DIM..(v0 + vlen) * DIM)
            };
            let g_slice = logits.slice(v0..(rows - 1) * VOCAB + v0 + vlen);
            dev.gemm_ld_as(
                native, false, false, rows, DIM, vlen, 1.0, &g_slice, VOCAB, &wr, DIM, 1.0, &dxv,
                DIM,
            )?;
            v0 += vlen;
        }
        if bf16 {
            k_round(dev, &dxv, rows * DIM)?;
        }
        // dWte slice = grad^T @ x, rounded to bf16 and added to fp32 grads.
        let mut v0 = 0usize;
        while v0 < VOCAB {
            let vlen = HEAD_VOCAB_CHUNK.min(VOCAB - v0);
            let g_slice = logits.slice(v0..(rows - 1) * VOCAB + v0 + vlen);
            let dw = tmp_w.slice(0..vlen * DIM);
            dev.gemm_ld_as(
                native, true, false, vlen, DIM, rows, 1.0, &g_slice, VOCAB, &xv, DIM, 0.0, &dw, DIM,
            )?;
            if bf16 {
                k_add_round_bf16(
                    dev,
                    &gwte.slice(v0 * DIM..(v0 + vlen) * DIM),
                    &dw,
                    vlen * DIM,
                )?;
            } else {
                k_add_inplace(
                    dev,
                    &gwte.slice(v0 * DIM..(v0 + vlen) * DIM),
                    &dw,
                    vlen * DIM,
                )?;
            }
            v0 += vlen;
        }
        dev.launch(
            "k_unpack_rows",
            (rows as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(&dxe.slice(0..b * t * DIM)),
                Arg::buf(&dxv),
                shader_arg_i32(b as i32),
                shader_arg_i32(t as i32),
                shader_arg_i32(DIM as i32),
                shader_arg_i32(t0 as i32),
                shader_arg_i32(len as i32),
            ],
        )?;
        t0 += LOSS_CHUNK;
    }
    Ok(())
}

/// Write `dx` into `dst` and (if `accum`) add to it, matching linear_bwd's
/// contract. Convenience wrapper for the head of the backward pass.
#[allow(clippy::too_many_arguments)]
fn block_backward(
    dev: &Device,
    w: &Buf,
    g: &Buf,
    offs: &ModelOffsets,
    scratch: &mut Scratch,
    l: usize,
    grad_in: &Buf,
    grad_out: &Buf,
    b: usize,
    t: usize,
    bf16: bool,
) -> Result<()> {
    let nt = b * t;
    let bo = &offs.blocks[l];
    // Recompute the block forward to repopulate all intermediates.
    block_forward(dev, w, offs, scratch, l, b, t, bf16)?;

    let Scratch {
        ckpt,
        ln_a,
        mean1,
        rstd1,
        q_rot,
        k_exp,
        v_exp,
        o,
        o_flat,
        x1,
        ln_b,
        mean2,
        rstd2,
        u1,
        u2,
        z,
        scores,
        dp,
        dq_rot,
        dk_exp,
        dv_exp,
        dq_flat,
        dk_flat,
        dv_flat,
        t1,
        t2,
        t3,
        cos,
        sin,
        tmp_g,
        tmp_x,
        tmp_w,
        ..
    } = scratch;
    let h_in = ckpt[l].slice(0..nt * DIM);

    // ---- MLP backward ----
    // dW3 and dZ from grad_in (rounded once in bf16 mode).
    linear_bwd(
        dev,
        grad_in,
        nt,
        &z.slice(0..nt * MLP_HIDDEN),
        MLP_HIDDEN,
        &bo.w3.slice(w),
        DIM,
        &bo.w3.slice(g),
        &z.slice(0..nt * MLP_HIDDEN),
        false,
        tmp_g,
        tmp_x,
        tmp_w,
        bf16,
        false,
        true,
    )?;
    // NOTE: linear_bwd overwrote z with dZ (it is also the input x for dW3,
    // which is read first inside linear_bwd). Because x is consumed before
    // dx is written, the in-place z destination is safe.
    op_swiglu_bwd(
        dev,
        &u1.slice(0..nt * MLP_HIDDEN),
        &u2.slice(0..nt * MLP_HIDDEN),
        &z.slice(0..nt * MLP_HIDDEN),
        nt * MLP_HIDDEN,
        bf16,
    )?;

    // w1 and w2 share the ln_b input; accumulate both dx into t1.
    linear_bwd(
        dev,
        &u1.slice(0..nt * MLP_HIDDEN),
        nt,
        &ln_b.slice(0..nt * DIM),
        DIM,
        &bo.w1.slice(w),
        MLP_HIDDEN,
        &bo.w1.slice(g),
        &t1.slice(0..nt * DIM),
        false,
        tmp_g,
        tmp_x,
        tmp_w,
        bf16,
        true,
        true,
    )?;
    linear_bwd(
        dev,
        &u2.slice(0..nt * MLP_HIDDEN),
        nt,
        &ln_b.slice(0..nt * DIM),
        DIM,
        &bo.w2.slice(w),
        MLP_HIDDEN,
        &bo.w2.slice(g),
        &t1.slice(0..nt * DIM),
        true,
        tmp_g,
        tmp_x,
        tmp_w,
        bf16,
        true,
        true,
    )?;

    // LN2 backward: dgamma/dbeta, dx2 -> t2, then add residual grad_in.
    op_ln_bwd_params(
        dev,
        g,
        bo.ln2_w,
        bo.ln2_b,
        &t1.slice(0..nt * DIM),
        &x1.slice(0..nt * DIM),
        mean2,
        rstd2,
        nt,
    )?;
    op_ln_bwd_dx(
        dev,
        &t2.slice(0..nt * DIM),
        &t1.slice(0..nt * DIM),
        &x1.slice(0..nt * DIM),
        mean2,
        rstd2,
        &bo.ln2_w.slice(w),
        nt,
        0,
    )?;
    k_add_inplace(dev, &t2.slice(0..nt * DIM), grad_in, nt * DIM)?;

    // ---- wo backward ----
    linear_bwd(
        dev,
        &t2.slice(0..nt * DIM),
        nt,
        &o_flat.slice(0..nt * DIM),
        DIM,
        &bo.wo.slice(w),
        DIM,
        &bo.wo.slice(g),
        &ln_b.slice(0..nt * DIM),
        false,
        tmp_g,
        tmp_x,
        tmp_w,
        bf16,
        false,
        true,
    )?;
    // Attention backward: expects dO in [B,H,T,D] head-major layout.
    dev.launch(
        "k_flat_to_oh",
        (nt as u32, 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(&o.slice(0..nt * DIM)),
            Arg::buf(&ln_b.slice(0..nt * DIM)),
            shader_arg_i32(b as i32),
            shader_arg_i32(t as i32),
            shader_arg_i32(N_HEADS as i32),
            shader_arg_i32(HEAD_DIM as i32),
        ],
    )?;

    attention_backward(
        dev,
        &q_rot.slice(0..nt * DIM),
        &k_exp.slice(0..nt * DIM),
        &v_exp.slice(0..nt * DIM),
        &o.slice(0..nt * DIM),
        &dq_rot.slice(0..nt * DIM),
        &dk_exp.slice(0..nt * DIM),
        &dv_exp.slice(0..nt * DIM),
        &scores.slice(0..b * N_HEADS * ATTN_QS * t),
        &dp.slice(0..b * N_HEADS * ATTN_QS * t),
        b,
        t,
        bf16,
    )?;

    // rope backward (dq) and GQA reductions (dk, dv) -> flat projection grads.
    dev.launch(
        "k_rope_bwd_flat",
        ((nt * N_HEADS) as u32, 1, 1),
        (128, 1, 1),
        &[
            Arg::buf(&dq_flat.slice(0..nt * DIM)),
            Arg::buf(&dq_rot.slice(0..nt * DIM)),
            Arg::buf(cos),
            Arg::buf(sin),
            shader_arg_i32(b as i32),
            shader_arg_i32(t as i32),
            shader_arg_i32(N_HEADS as i32),
            shader_arg_i32(HEAD_DIM as i32),
            shader_arg_i32(bf16 as i32),
        ],
    )?;
    dev.launch(
        "k_k_reduce_rope_bwd_flat",
        ((nt * N_KV_HEADS) as u32, 1, 1),
        (128, 1, 1),
        &[
            Arg::buf(&dk_flat.slice(0..nt * KV_DIM)),
            Arg::buf(&dk_exp.slice(0..nt * DIM)),
            Arg::buf(cos),
            Arg::buf(sin),
            shader_arg_i32(b as i32),
            shader_arg_i32(t as i32),
            shader_arg_i32(N_KV_HEADS as i32),
            shader_arg_i32(N_HEADS as i32),
            shader_arg_i32(HEAD_DIM as i32),
            shader_arg_i32(N_REP as i32),
            shader_arg_i32(bf16 as i32),
        ],
    )?;
    dev.launch(
        "k_v_reduce_flat",
        ((nt * N_KV_HEADS) as u32, 1, 1),
        (128, 1, 1),
        &[
            Arg::buf(&dv_flat.slice(0..nt * KV_DIM)),
            Arg::buf(&dv_exp.slice(0..nt * DIM)),
            shader_arg_i32(b as i32),
            shader_arg_i32(t as i32),
            shader_arg_i32(N_KV_HEADS as i32),
            shader_arg_i32(N_HEADS as i32),
            shader_arg_i32(HEAD_DIM as i32),
            shader_arg_i32(N_REP as i32),
            shader_arg_i32(bf16 as i32),
        ],
    )?;

    // q/k/v projection backward; accumulate d(ln1) into t3.
    k_zero(dev, &t3.slice(0..nt * DIM), nt * DIM)?;
    linear_bwd(
        dev,
        &dq_flat.slice(0..nt * DIM),
        nt,
        &ln_a.slice(0..nt * DIM),
        DIM,
        &bo.wq.slice(w),
        DIM,
        &bo.wq.slice(g),
        &t3.slice(0..nt * DIM),
        true,
        tmp_g,
        tmp_x,
        tmp_w,
        bf16,
        false,
        true,
    )?;
    linear_bwd(
        dev,
        &dk_flat.slice(0..nt * KV_DIM),
        nt,
        &ln_a.slice(0..nt * DIM),
        DIM,
        &bo.wk.slice(w),
        KV_DIM,
        &bo.wk.slice(g),
        &t3.slice(0..nt * DIM),
        true,
        tmp_g,
        tmp_x,
        tmp_w,
        bf16,
        false,
        true,
    )?;
    linear_bwd(
        dev,
        &dv_flat.slice(0..nt * KV_DIM),
        nt,
        &ln_a.slice(0..nt * DIM),
        DIM,
        &bo.wv.slice(w),
        KV_DIM,
        &bo.wv.slice(g),
        &t3.slice(0..nt * DIM),
        true,
        tmp_g,
        tmp_x,
        tmp_w,
        bf16,
        false,
        true,
    )?;

    // LN1 backward params and dx: grad_out = grad x1 + ln1 backward.
    op_ln_bwd_params(
        dev,
        g,
        bo.ln1_w,
        bo.ln1_b,
        &t3.slice(0..nt * DIM),
        &h_in,
        mean1,
        rstd1,
        nt,
    )?;
    k_copy(
        dev,
        &grad_out.slice(0..nt * DIM),
        &t2.slice(0..nt * DIM),
        nt * DIM,
    )?;
    op_ln_bwd_dx(
        dev,
        &grad_out.slice(0..nt * DIM),
        &t3.slice(0..nt * DIM),
        &h_in,
        mean1,
        rstd1,
        &bo.ln1_w.slice(w),
        nt,
        1,
    )?;
    // tmp_g / tmp_w are reused scratch; silence unused warnings.
    let _ = (tmp_g, tmp_w);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The serial engram Adam this crate used before the parallel version.
    fn engram_step_serial(
        table: &mut [f32],
        grads: &mut HashMap<u32, Vec<f32>>,
        slot_of_row: &mut [i32],
        m_rows: &mut Vec<Vec<f32>>,
        v_rows: &mut Vec<Vec<f32>>,
        t: u64,
        lr_in: f32,
    ) {
        let bc1 = 1.0 - ENG_BETA1.powf(t as f32);
        let bc2 = 1.0 - ENG_BETA2.powf(t as f32);
        let lr = lr_in / bc1;
        let omb1 = 1.0 - ENG_BETA1;
        let omb2 = 1.0 - ENG_BETA2;
        for (row_u, gvec) in grads.drain() {
            let r = row_u as usize;
            let slot = if slot_of_row[r] < 0 {
                let s = m_rows.len() as i32;
                slot_of_row[r] = s;
                m_rows.push(vec![0f32; DIM]);
                v_rows.push(vec![0f32; DIM]);
                s
            } else {
                slot_of_row[r]
            } as usize;
            let m = &mut m_rows[slot];
            let v = &mut v_rows[slot];
            let p = &mut table[r * DIM..(r + 1) * DIM];
            for d in 0..DIM {
                let gv = gvec[d];
                let mv = ENG_BETA1 * m[d] + omb1 * gv;
                let vv = ENG_BETA2 * v[d] + omb2 * gv * gv;
                m[d] = mv;
                v[d] = vv;
                let denom = (vv / bc2).sqrt() + ENG_EPS;
                p[d] -= (mv / denom) * lr;
            }
        }
    }

    struct Lcg(u64);
    impl Lcg {
        fn f(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn row(&mut self, n: usize) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) % n as u64) as u32
        }
    }

    #[test]
    fn parallel_engram_step_is_bit_identical_to_serial() {
        let rows = 512;
        let mut rng = Lcg(7);
        let table0: Vec<f32> = (0..rows * DIM).map(|_| rng.f() * 0.02).collect();
        let (mut ta, mut tb) = (table0.clone(), table0);
        let (mut sa, mut sb) = (vec![-1i32; rows], vec![-1i32; rows]);
        let (mut ma, mut va, mut mb, mut vb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for t in 1..=3u64 {
            let mut g = HashMap::new();
            for _ in 0..200 {
                let r = rng.row(rows);
                let v: Vec<f32> = (0..DIM).map(|_| rng.f() * 1e-3).collect();
                g.insert(r, v);
            }
            let mut g2 = g.clone();
            engram_step_serial(&mut ta, &mut g, &mut sa, &mut ma, &mut va, t, 1e-3);
            engram_step(&mut tb, &mut g2, &mut sb, &mut mb, &mut vb, t, 1e-3);
            assert!(g.is_empty() && g2.is_empty());
            let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&ta), bits(&tb), "table differs at step {t}");
            // Slot numbering may follow a different drain order; compare moments by row.
            for r in 0..rows {
                assert_eq!(sa[r] < 0, sb[r] < 0);
                if sa[r] >= 0 {
                    assert_eq!(bits(&ma[sa[r] as usize]), bits(&mb[sb[r] as usize]));
                    assert_eq!(bits(&va[sa[r] as usize]), bits(&vb[sb[r] as usize]));
                }
            }
        }
    }
}
