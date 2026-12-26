//! Crowd-v1.7 training engine (CrowdV17: 6 entry + 8 core x2 loops + 6 exit,
//! Gated DeltaNet, GQA with qk-norm/value-residual, 2/3-gram Engram, MTP, z-loss).
//!
//! All buffers are fp32. In fp32 mode math is plain IEEE fp32, matching the
//! official client's fp32 path. In bf16 mode linear matmuls round operands and
//! outputs with round-to-nearest-even like PyTorch autocast.

use anyhow::{Result, bail};
use std::collections::HashMap;

use crate::backend::{Arg, Bf16Copy, Buf, Device, Precision};
use crate::params::{FlatSafetensors, P};
use crate::v17::*;

/// Threads per block of a one-block-per-row kernel: 256 leave most threads
/// idle on a 96-wide head row, and fewer threads per block let more rows run
/// at once. 64 is a multiple of every warp/wave size (32 or 64).
pub(crate) fn row_block(d: usize) -> u32 {
    if d <= 128 { 64 } else { 256 }
}

pub(crate) fn grid_for(n: usize) -> u32 {
    n.div_ceil(256).clamp(1, 4096) as u32
}

pub(crate) fn i32a(v: i32) -> Arg {
    Arg::I32(v)
}

pub(crate) fn k_zero(dev: &Device, x: &Buf, n: usize) -> Result<()> {
    dev.launch(
        "k_zero",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(x), Arg::I64(n as i64)],
    )
}

pub(crate) fn k_copy(dev: &Device, dst: &Buf, src: &Buf, n: usize) -> Result<()> {
    dev.launch(
        "k_copy",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(dst), Arg::buf(src), Arg::I64(n as i64)],
    )
}

pub(crate) fn k_round(dev: &Device, x: &Buf, n: usize) -> Result<()> {
    dev.launch(
        "k_bf16_round",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(x), Arg::I64(n as i64)],
    )
}

pub(crate) fn k_copy_round(dev: &Device, dst: &Buf, src: &Buf, n: usize) -> Result<()> {
    dev.launch(
        "k_copy_round_bf16",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(dst), Arg::buf(src), Arg::I64(n as i64)],
    )
}

pub(crate) fn k_add_round(dev: &Device, dst: &Buf, src: &Buf, n: usize) -> Result<()> {
    dev.launch(
        "k_add_round_bf16",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(dst), Arg::buf(src), Arg::I64(n as i64)],
    )
}

pub(crate) fn k_add_inplace(dev: &Device, a: &Buf, b: &Buf, n: usize) -> Result<()> {
    dev.launch(
        "k_add_inplace",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(a), Arg::buf(b), Arg::I64(n as i64)],
    )
}

pub(crate) fn k_scale(dev: &Device, x: &Buf, n: usize, s: f32) -> Result<()> {
    dev.launch(
        "k_scale",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(x), Arg::I64(n as i64), Arg::F32(s)],
    )
}

pub(crate) fn k_lincomb(
    dev: &Device,
    out: &Buf,
    a: &Buf,
    b: &Buf,
    sa: f32,
    sb: f32,
    n: usize,
) -> Result<()> {
    dev.launch(
        "k_lincomb",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(a),
            Arg::buf(b),
            Arg::F32(sa),
            Arg::F32(sb),
            Arg::I64(n as i64),
        ],
    )
}

pub(crate) fn k_mul_out(dev: &Device, out: &Buf, a: &Buf, b: &Buf, n: usize) -> Result<()> {
    dev.launch(
        "k_mul_out",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(out), Arg::buf(a), Arg::buf(b), Arg::I64(n as i64)],
    )
}

pub(crate) fn k_silu_fwd(dev: &Device, out: &Buf, x: &Buf, n: usize, rnd: bool) -> Result<()> {
    dev.launch(
        "k_silu_fwd",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(x),
            Arg::I64(n as i64),
            i32a(rnd as i32),
        ],
    )
}

pub(crate) fn k_sigmoid_fwd(dev: &Device, out: &Buf, x: &Buf, n: usize, rnd: bool) -> Result<()> {
    dev.launch(
        "k_sigmoid_fwd",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(x),
            Arg::I64(n as i64),
            i32a(rnd as i32),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn k_rmsnorm_fwd(
    dev: &Device,
    out: &Buf,
    rstd: &Buf,
    x: &Buf,
    w: &Buf,
    mod_: Option<&Buf>,
    rows: usize,
    d: usize,
    eps: f32,
    rmode: i32,
) -> Result<()> {
    let dummy = w;
    let modb = mod_.unwrap_or(dummy);
    let wr = d <= 128 && dev.has_kernel("k_rmsnorm_fwd_wr");
    dev.launch(
        if wr {
            "k_rmsnorm_fwd_wr"
        } else {
            "k_rmsnorm_fwd"
        },
        (if wr { rows.div_ceil(8) } else { rows } as u32, 1, 1),
        (if wr { 256 } else { row_block(d) }, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(rstd),
            Arg::buf(x),
            Arg::buf(w),
            Arg::buf(modb),
            i32a(mod_.is_some() as i32),
            i32a(rows as i32),
            i32a(d as i32),
            Arg::F32(eps),
            i32a(rmode),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn k_rmsnorm_bwd_dx(
    dev: &Device,
    dx: &Buf,
    dout: &Buf,
    x: &Buf,
    rstd: &Buf,
    w: &Buf,
    mod_: Option<&Buf>,
    rows: usize,
    d: usize,
    accum: bool,
    rnd: bool,
) -> Result<()> {
    let dummy = w;
    let modb = mod_.unwrap_or(dummy);
    let wr = d <= 128 && dev.has_kernel("k_rmsnorm_bwd_dx_wr");
    dev.launch(
        if wr {
            "k_rmsnorm_bwd_dx_wr"
        } else {
            "k_rmsnorm_bwd_dx"
        },
        (if wr { rows.div_ceil(8) } else { rows } as u32, 1, 1),
        (if wr { 256 } else { row_block(d) }, 1, 1),
        &[
            Arg::buf(dx),
            Arg::buf(dout),
            Arg::buf(x),
            Arg::buf(rstd),
            Arg::buf(w),
            Arg::buf(modb),
            i32a(mod_.is_some() as i32),
            i32a(rows as i32),
            i32a(d as i32),
            i32a(accum as i32),
            i32a(rnd as i32),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn k_rmsnorm_bwd_w(
    dev: &Device,
    dw: &Buf,
    dmod: Option<&Buf>,
    dout: &Buf,
    x: &Buf,
    rstd: &Buf,
    w: &Buf,
    mod_: Option<&Buf>,
    rows: usize,
    d: usize,
) -> Result<()> {
    let dummy = w;
    let modb = mod_.unwrap_or(dummy);
    let dm = dmod.unwrap_or(dummy);
    // Split the rows so the grid fills the GPU: ~128 rows per block.
    let splits = rows.div_ceil(128).min(256);
    if splits > 1 && dev.has_kernel("k_rmsnorm_bwd_w_part") {
        let rps = rows.div_ceil(splits);
        let splits = rows.div_ceil(rps);
        let part = dev.alloc_uninit(splits * d)?;
        dev.launch(
            "k_rmsnorm_bwd_w_part",
            (d.div_ceil(32) as u32, splits as u32, 1),
            (256, 1, 1),
            &[
                Arg::buf(&part),
                Arg::buf(dout),
                Arg::buf(x),
                Arg::buf(rstd),
                i32a(rows as i32),
                i32a(d as i32),
                i32a(rps as i32),
            ],
        )?;
        return dev.launch(
            "k_rmsnorm_bwd_w_fin",
            (d.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(dw),
                Arg::buf(dm),
                Arg::buf(&part),
                Arg::buf(w),
                Arg::buf(modb),
                i32a(mod_.is_some() as i32),
                i32a(splits as i32),
                i32a(d as i32),
            ],
        );
    }
    dev.launch(
        "k_rmsnorm_bwd_w",
        ((d.div_ceil(32)) as u32, 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(dw),
            Arg::buf(dm),
            Arg::buf(dout),
            Arg::buf(x),
            Arg::buf(rstd),
            Arg::buf(w),
            Arg::buf(modb),
            i32a(mod_.is_some() as i32),
            i32a(rows as i32),
            i32a(d as i32),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn k_l2norm_fwd(
    dev: &Device,
    out: &Buf,
    norm: &Buf,
    x: &Buf,
    rows: usize,
    d: usize,
) -> Result<()> {
    let wr = d <= 128 && dev.has_kernel("k_l2norm_fwd_wr");
    dev.launch(
        if wr {
            "k_l2norm_fwd_wr"
        } else {
            "k_l2norm_fwd"
        },
        (if wr { rows.div_ceil(8) } else { rows } as u32, 1, 1),
        (if wr { 256 } else { row_block(d) }, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(norm),
            Arg::buf(x),
            i32a(rows as i32),
            i32a(d as i32),
            Arg::F32(1e-6),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn k_l2norm_bwd_dx(
    dev: &Device,
    dx: &Buf,
    dout: &Buf,
    x: &Buf,
    norm: &Buf,
    rows: usize,
    d: usize,
    accum: bool,
) -> Result<()> {
    let wr = d <= 128 && dev.has_kernel("k_l2norm_bwd_dx_wr");
    dev.launch(
        if wr {
            "k_l2norm_bwd_dx_wr"
        } else {
            "k_l2norm_bwd_dx"
        },
        (if wr { rows.div_ceil(8) } else { rows } as u32, 1, 1),
        (if wr { 256 } else { row_block(d) }, 1, 1),
        &[
            Arg::buf(dx),
            Arg::buf(dout),
            Arg::buf(x),
            Arg::buf(norm),
            i32a(rows as i32),
            i32a(d as i32),
            i32a(accum as i32),
            Arg::F32(1e-6),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn k_rope_fwd(
    dev: &Device,
    out: &Buf,
    inp: &Buf,
    cos: &Buf,
    sin: &Buf,
    b: usize,
    t: usize,
    heads: usize,
    dh: usize,
    rnd: bool,
) -> Result<()> {
    dev.launch(
        "k_rope_interleaved_fwd",
        ((b * t * heads) as u32, 1, 1),
        (128, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(inp),
            Arg::buf(cos),
            Arg::buf(sin),
            i32a(b as i32),
            i32a(t as i32),
            i32a(heads as i32),
            i32a(dh as i32),
            i32a(rnd as i32),
        ],
    )
}

/// `CROWDGPT_FUSED_PREP=0` keeps the q/k/v preparation of the GQA and
/// DeltaNet layers in one kernel per step (the path of backends without the
/// fused kernels).
pub(crate) fn fused_prep_allowed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("CROWDGPT_FUSED_PREP").is_none() || crate::env_flag("CROWDGPT_FUSED_PREP")
    })
}

/// Whether the GQA q/k/v preparation runs fused ([`gqa_qk_prep`],
/// [`gqa_v_prep`]): CUDA and ROCm, head dim up to 128 and even.
pub(crate) fn gqa_prep_fused(dev: &Device, hd: usize) -> bool {
    fused_prep_allowed()
        && hd <= 128
        && hd.is_multiple_of(2)
        && dev.has_kernel("k_gqa_qk_prep")
        && dev.has_kernel("k_gqa_v_prep")
}

fn opt_buf(b: Option<&Buf>) -> Arg {
    b.map_or(Arg::Ptr(0), Arg::buf)
}

/// One pass of `k_gqa_qk_prep`: the projection `src` (flat `[B*T, H*hd]` if
/// `src_flat`, else head-major) is copied raw to `pre`, normalized with
/// `norm_w` (rstd into `rstd`), rotated, and written head-major to `out`
/// and, expanded `nrep` times, to `out_exp`. Same results as
/// [`flat_to_heads`], [`k_rmsnorm_fwd`], [`k_rope_fwd`] and [`expand_kv_hm`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn gqa_qk_prep(
    dev: &Device,
    out: &Buf,
    out_exp: Option<&Buf>,
    pre: Option<&Buf>,
    rstd: &Buf,
    src: &Buf,
    src_flat: bool,
    norm_w: Option<&Buf>,
    eps: f32,
    rmode: i32,
    cos: &Buf,
    sin: &Buf,
    rope_rnd: bool,
    (b, t, heads, hd, nrep): (usize, usize, usize, usize, usize),
) -> Result<()> {
    let rows = b * heads * t;
    dev.launch(
        "k_gqa_qk_prep",
        (rows.div_ceil(8) as u32, 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(out),
            opt_buf(out_exp),
            opt_buf(pre),
            Arg::buf(rstd),
            Arg::buf(src),
            i32a(src_flat as i32),
            Arg::buf(norm_w.unwrap_or(src)),
            i32a(norm_w.is_some() as i32),
            Arg::F32(eps),
            i32a(rmode),
            Arg::buf(cos),
            Arg::buf(sin),
            i32a(rope_rnd as i32),
            i32a(b as i32),
            i32a(t as i32),
            i32a(heads as i32),
            i32a(hd as i32),
            i32a(nrep as i32),
        ],
    )
}

/// One pass of `k_gqa_v_prep`: the projection `src` is written head-major to
/// `raw` (and `pre`, `v0_out`), mixed with `v0` (value residual, weight
/// `lam`) into `mix` and expanded `nrep` times into `v_exp`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gqa_v_prep(
    dev: &Device,
    raw: &Buf,
    mix: &Buf,
    v_exp: Option<&Buf>,
    pre: Option<&Buf>,
    v0_out: Option<&Buf>,
    src: &Buf,
    src_flat: bool,
    v0: Option<&Buf>,
    lam: f32,
    rnd: bool,
    (b, t, nkv, hd, nrep): (usize, usize, usize, usize, usize),
) -> Result<()> {
    let n = b * nkv * t * hd;
    dev.launch(
        "k_gqa_v_prep",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(raw),
            Arg::buf(mix),
            opt_buf(v_exp),
            opt_buf(pre),
            opt_buf(v0_out),
            Arg::buf(src),
            i32a(src_flat as i32),
            Arg::buf(v0.unwrap_or(src)),
            Arg::F32(lam),
            i32a(v0.is_some() as i32),
            i32a(rnd as i32),
            i32a(b as i32),
            i32a(t as i32),
            i32a(nkv as i32),
            i32a(hd as i32),
            i32a(nrep as i32),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn k_rope_bwd(
    dev: &Device,
    out: &Buf,
    grad_in: &Buf,
    cos: &Buf,
    sin: &Buf,
    b: usize,
    t: usize,
    heads: usize,
    dh: usize,
    rnd: bool,
) -> Result<()> {
    dev.launch(
        "k_rope_interleaved_bwd_flat",
        ((b * t * heads) as u32, 1, 1),
        (128, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(grad_in),
            Arg::buf(cos),
            Arg::buf(sin),
            i32a(b as i32),
            i32a(t as i32),
            i32a(heads as i32),
            i32a(dh as i32),
            i32a(rnd as i32),
        ],
    )
}

pub(crate) fn k_unit_lower_inv(
    dev: &Device,
    out: &Buf,
    a: &Buf,
    nbatch: usize,
    n: usize,
) -> Result<()> {
    dev.launch(
        "k_unit_lower_inv",
        (nbatch as u32, 1, 1),
        (64, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(a),
            i32a(nbatch as i32),
            i32a(n as i32),
        ],
    )
}

pub struct V17Scratch {
    pub ln_a: Buf,
    pub ln_b: Buf,
    pub rstd_a: Buf,
    pub rstd_b: Buf,
    pub q: Buf, // head-major q
    pub k: Buf, // head-major k
    pub v: Buf, // head-major v (raw)
    pub k_exp: Buf,
    pub v_exp: Buf,
    pub o: Buf,
    pub o_flat: Buf,
    pub lse: Buf,
    pub x1: Buf,
    pub u1: Buf,
    pub u2: Buf,
    pub z: Buf,
    pub scores: Buf,
    pub dp: Buf,
    pub dq: Buf,
    pub dk_exp: Buf,
    pub t1: Buf,
    pub t2: Buf,
    pub t3: Buf,
    pub cos: Buf,
    pub sin: Buf,
    pub tmp_g: Buf,
    pub tmp_x: Buf,
    pub tmp_w: Buf,
    pub x_ids: Buf,
    pub logits: Buf,
    pub x_chunk: Buf,
    pub dx_chunk: Buf,
    pub y_chunk: Buf,
    /// [0] = scaled loss (CE + z), [1] = scaled next-token CE alone.
    pub loss_val: Buf,
    /// Unscaled mean next-token CE of the last `head_forward_backward` call.
    pub last_ce: f32,
    pub norm_val: Buf,
    pub qk_rstd: Buf,
    pub dx: Buf, // [nt, d] general grad scratch
    pub dx2: Buf,
    pub dv_mix: Buf, // [nt, kv_dim]
}

impl V17Scratch {
    /// `bf16`: the bf16 GEMM paths need the tmp_g / tmp_x / tmp_w staging
    /// buffers (195 MiB at batch 2 x 2048); fp32 never touches them.
    pub fn new(dev: &Device, cfg: &V17Config, b: usize, t: usize, bf16: bool) -> Result<Self> {
        let nt = b * t;
        let d = cfg.dim;
        let mlp = cfg.mlp_hidden;
        let nh = cfg.n_heads;
        let hd = cfg.head_dim;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let bh = b * nh;
        let max_head_rows = (b * cfg.chunked_ce_tokens.min(t).max(1)).max(1);
        let cos = dev.clone_htod(&precompute_cos_v17(t, hd, cfg.rope_theta))?;
        let sin = dev.clone_htod(&precompute_sin_v17(t, hd, cfg.rope_theta))?;
        // bf16 linear_bwd keeps the rounded weight and its dW side by side: 2 * n * k.
        let tmp_w_len = (cfg.vocab.clamp(1, 8192) * d).max(2 * mlp * d);
        let staging = |n: usize| dev.alloc(if bf16 { n } else { 1 });
        let flash = dev.has_flash_attn_gqa(hd, t, bf16);
        let non_flash = |n: usize| dev.alloc(if flash { 1 } else { n });
        Ok(Self {
            ln_a: dev.alloc(nt * d)?,
            ln_b: dev.alloc(nt * d)?,
            rstd_a: dev.alloc(nt)?,
            rstd_b: dev.alloc(nt)?,
            q: dev.alloc(nt * qd)?,
            k: dev.alloc(nt * kvd)?,
            v: dev.alloc(nt * kvd)?,
            k_exp: non_flash(nt * qd)?,
            v_exp: non_flash(nt * qd)?,
            o: non_flash(nt * qd)?,
            o_flat: dev.alloc(nt * qd)?,
            lse: dev.alloc(if flash { bh * t } else { 1 })?,
            x1: dev.alloc(nt * d)?,
            u1: dev.alloc(nt * mlp)?,
            u2: dev.alloc(nt * mlp)?,
            z: dev.alloc(nt * mlp)?,
            scores: non_flash(bh * 256 * t)?,
            dp: non_flash(bh * 256 * t)?,
            dq: dev.alloc(nt * qd)?,
            dk_exp: dev.alloc(nt * qd)?,
            t1: dev.alloc(nt * qd)?,
            t2: dev.alloc(nt * d)?,
            t3: dev.alloc(nt * d)?,
            cos,
            sin,
            tmp_g: staging(nt * mlp)?,
            tmp_x: staging(nt * mlp)?,
            tmp_w: staging(tmp_w_len)?,
            x_ids: dev.alloc(nt)?,
            logits: dev.alloc(max_head_rows * cfg.vocab)?,
            x_chunk: dev.alloc(max_head_rows * d)?,
            dx_chunk: dev.alloc(max_head_rows * d)?,
            y_chunk: dev.alloc(max_head_rows)?,
            loss_val: dev.alloc(2)?,
            last_ce: f32::NAN,
            norm_val: dev.alloc(1)?,
            qk_rstd: dev.alloc(b * nh * t + b * cfg.n_kv_heads * t)?,
            dx: dev.alloc(nt * qd)?,
            dx2: dev.alloc(nt * d)?,
            dv_mix: dev.alloc(nt * kvd)?,
        })
    }
}

pub fn precompute_cos_v17(tmax: usize, hd: usize, base: f32) -> Vec<f32> {
    let half = hd / 2;
    let mut out = vec![0f32; tmax * half];
    for t in 0..tmax {
        for j in 0..half {
            let inv = 1.0f32 / base.powf((2 * j) as f32 / hd as f32);
            out[t * half + j] = (t as f32 * inv).cos();
        }
    }
    out
}

pub fn precompute_sin_v17(tmax: usize, hd: usize, base: f32) -> Vec<f32> {
    let half = hd / 2;
    let mut out = vec![0f32; tmax * half];
    for t in 0..tmax {
        for j in 0..half {
            let inv = 1.0f32 / base.powf((2 * j) as f32 / hd as f32);
            out[t * half + j] = (t as f32 * inv).sin();
        }
    }
    out
}

/// A bf16 copy of `x[..len]` that the next native bf16 GEMMs read, for an
/// operand several GEMMs share: one conversion instead of one per GEMM.
/// `x` must not be written while the copy lives. None when the GEMMs are
/// not native bf16.
fn bf16_operand(dev: &Device, bf16: bool, x: &Buf, len: usize) -> Result<Option<Bf16Copy>> {
    if bf16 && dev.native_bf16_gemm() {
        dev.bf16_copy(x, len, true)
    } else {
        Ok(None)
    }
}

/// Activations a block's forward keeps for its backward, which then skips
/// the GEMMs of its recompute and replays only the cheap steps around them
/// (norms, RoPE, value mix, SwiGLU, the DeltaNet recurrence). The values are
/// those the recompute would produce. See `V17Engine::plan_act_keep`.
pub(crate) struct ActKeep {
    /// GQA: the raw q, k, v heads (head-major, before qk-norm and RoPE).
    /// DeltaNet: the q, k, v, g projections (flat), then alpha and beta.
    proj: Vec<Buf>,
    /// x1 = x_in + the attention (or DeltaNet) output projection.
    x1: Buf,
    /// The MLP gate and up projections. The backward overwrites them with
    /// their gradients; the next forward writes them again.
    u1: Buf,
    u2: Buf,
}

impl ActKeep {
    /// Element counts of the kept buffers of a block: proj..., x1, u1, u2.
    fn lens(cfg: &V17Config, deltanet: bool, nt: usize) -> Vec<usize> {
        let mut v = if deltanet {
            vec![
                nt * cfg.q_dim(),
                nt * cfg.q_dim(),
                nt * cfg.q_dim(),
                nt * cfg.q_dim(),
                nt * cfg.n_heads,
                nt * cfg.n_heads,
            ]
        } else {
            vec![nt * cfg.q_dim(), nt * cfg.kv_dim(), nt * cfg.kv_dim()]
        };
        v.extend([nt * cfg.dim, nt * cfg.mlp_hidden, nt * cfg.mlp_hidden]);
        v
    }

    fn alloc(dev: &Device, lens: &[usize]) -> Result<Self> {
        let mut bufs = lens
            .iter()
            .map(|&n| dev.alloc_uninit(n))
            .collect::<Result<Vec<_>>>()?;
        let u2 = bufs.pop().unwrap();
        let u1 = bufs.pop().unwrap();
        let x1 = bufs.pop().unwrap();
        Ok(Self {
            proj: bufs,
            x1,
            u1,
            u2,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_fwd(
    dev: &Device,
    x: &Buf,
    m: usize,
    k: usize,
    w: &Buf,
    n: usize,
    y: &Buf,
    tmp_g: &Buf,
    tmp_w: &Buf,
    bf16: bool,
    x_bf16: bool,
    round_y: bool,
) -> Result<()> {
    if bf16 && dev.native_bf16_gemm() {
        // Tensor-core bf16 GEMM: the operands are rounded while being packed.
        let _ = (tmp_g, tmp_w, x_bf16);
        dev.gemm_bf16_ld(false, true, m, n, k, 1.0, x, k, w, k, 0.0, y, n)?;
        if round_y {
            k_round(dev, y, m * n)?;
        }
    } else if bf16 {
        let xr_tmp = tmp_g.slice(0..m * k);
        let xr: &Buf = if x_bf16 {
            x
        } else {
            k_copy_round(dev, &xr_tmp, x, m * k)?;
            &xr_tmp
        };
        let wr = tmp_w.slice(0..n * k);
        k_copy_round(dev, &wr, w, n * k)?;
        dev.gemm_ld(false, true, m, n, k, 1.0, xr, k, &wr, k, 0.0, y, n)?;
        if round_y {
            k_round(dev, y, m * n)?;
        }
    } else {
        dev.gemm_ld(false, true, m, n, k, 1.0, x, k, w, k, 0.0, y, n)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_bwd(
    dev: &Device,
    grad_y: &Buf,
    m: usize,
    x: &Buf,
    k: usize,
    w: &Buf,
    n: usize,
    grad_w: &Buf,
    dx_buf: &Buf,
    dx_accum: bool,
    tmp_g: &Buf,
    tmp_x: &Buf,
    tmp_w: &Buf,
    bf16: bool,
    grad_y_bf16: bool,
    x_bf16: bool,
) -> Result<()> {
    if bf16 && dev.native_bf16_gemm() {
        let _ = (tmp_g, grad_y_bf16, x_bf16);
        // dY feeds both GEMMs: convert it once.
        let gy_copy = bf16_operand(dev, bf16, grad_y, m * n)?;
        let dw = tmp_w.slice(n * k..2 * n * k);
        dev.gemm_bf16_ld(true, false, n, k, m, 1.0, grad_y, n, x, k, 0.0, &dw, k)?;
        k_add_round(dev, grad_w, &dw, n * k)?;
        let dxc = tmp_x.slice(0..m * k);
        dev.gemm_bf16_ld(false, false, m, k, n, 1.0, grad_y, n, w, k, 0.0, &dxc, k)?;
        drop(gy_copy);
        if dx_accum {
            k_add_round(dev, dx_buf, &dxc, m * k)?;
        } else {
            k_copy_round(dev, dx_buf, &dxc, m * k)?;
        }
    } else if bf16 {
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
        dev.gemm_ld(true, false, n, k, m, 1.0, gy, n, xr, k, 0.0, &dw, k)?;
        k_add_round(dev, grad_w, &dw, n * k)?;
        let dxc = tmp_x.slice(0..m * k);
        dev.gemm_ld(false, false, m, k, n, 1.0, gy, n, &wr, k, 0.0, &dxc, k)?;
        if dx_accum {
            k_add_round(dev, dx_buf, &dxc, m * k)?;
        } else {
            k_copy_round(dev, dx_buf, &dxc, m * k)?;
        }
    } else {
        dev.gemm_ld(true, false, n, k, m, 1.0, grad_y, n, x, k, 1.0, grad_w, k)?;
        let beta = if dx_accum { 1.0 } else { 0.0 };
        dev.gemm_ld(false, false, m, k, n, 1.0, grad_y, n, w, k, beta, dx_buf, k)?;
    }
    Ok(())
}

/// `[B*T, H*Dh]` -> `[B, H, T, Dh]` (flat layout, elementwise copy).
pub(crate) fn flat_to_heads(
    dev: &Device,
    out: &Buf,
    inp: &Buf,
    b: usize,
    t: usize,
    h: usize,
    dh: usize,
) -> Result<()> {
    dev.launch(
        "k_flat_to_oh",
        ((b * t) as u32, 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(inp),
            i32a(b as i32),
            i32a(t as i32),
            i32a(h as i32),
            i32a(dh as i32),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn heads_to_flat(
    dev: &Device,
    out: &Buf,
    inp: &Buf,
    b: usize,
    t: usize,
    h: usize,
    dh: usize,
    rnd: bool,
) -> Result<()> {
    dev.launch(
        "k_oh_to_flat",
        ((b * t) as u32, 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(inp),
            i32a(b as i32),
            i32a(t as i32),
            i32a(h as i32),
            i32a(dh as i32),
            i32a(rnd as i32),
        ],
    )
}

pub(crate) fn expand_kv_hm(
    dev: &Device,
    out: &Buf,
    inp: &Buf,
    b: usize,
    t: usize,
    nkv: usize,
    nh: usize,
    dh: usize,
    nrep: usize,
) -> Result<()> {
    // out/inp are head-major [B,H,T,Dh]; k_expand_flat expects flat; use a simple
    // copy kernel k_kv_expand on head-major layouts.
    dev.launch(
        "k_kv_expand",
        ((b * t * nh) as u32, 1, 1),
        (128, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(inp),
            i32a(b as i32),
            i32a(t as i32),
            i32a(nkv as i32),
            i32a(nh as i32),
            i32a(dh as i32),
            i32a(nrep as i32),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_forward(
    dev: &Device,
    q: &Buf,
    k: &Buf,
    v: &Buf,
    o: &Buf,
    s: &Buf,
    b: usize,
    t: usize,
    nh: usize,
    dh: usize,
    bf16: bool,
) -> Result<()> {
    let bh = b * nh;
    let fast = bf16 && dev.native_bf16_attention();
    // Keep head-major inputs packed across all causal tiles. Scores are mutable.
    let _q = bf16_operand(dev, fast, q, bh * t * dh)?;
    let _k = bf16_operand(dev, fast, k, bh * t * dh)?;
    let _v = bf16_operand(dev, fast, v, bh * t * dh)?;
    let scale = 1.0f32 / (dh as f32).sqrt();
    let qs_max = 256usize;
    let mut i0 = 0usize;
    while i0 < t {
        let qs = qs_max.min(t - i0);
        let e = (i0 + qs_max).min(t);
        let sz = bh * qs * e;
        let q_len = (bh - 1) * t * dh + qs * dh;
        let kv_len = (bh - 1) * t * dh + e * dh;
        let q_chunk = q.slice(i0 * dh..i0 * dh + q_len);
        let k_pref = k.slice(0..kv_len);
        let v_pref = v.slice(0..kv_len);
        {
            let sv = s.slice(0..sz);
            dev.attention_gemm(
                fast,
                bh,
                false,
                true,
                qs,
                e,
                dh,
                scale,
                &q_chunk,
                t * dh,
                &k_pref,
                t * dh,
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
                    i32a(bh as i32),
                    i32a(qs as i32),
                    i32a(e as i32),
                    i32a(i0 as i32),
                ],
            )?;
        }
        {
            let p = s.slice(0..sz);
            let ov = o.slice(i0 * dh..i0 * dh + q_len);
            dev.attention_gemm(
                fast,
                bh,
                false,
                false,
                qs,
                dh,
                e,
                1.0,
                &p,
                qs * e,
                &v_pref,
                t * dh,
                0.0,
                &ov,
                t * dh,
            )?;
        }
        i0 += qs_max;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_backward(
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
    nh: usize,
    dh: usize,
    bf16: bool,
) -> Result<()> {
    let bh = b * nh;
    let fast = bf16 && dev.native_bf16_attention();
    // Keep head-major inputs packed across all causal tiles. Scores are mutable.
    let _q = bf16_operand(dev, fast, q, bh * t * dh)?;
    let _k = bf16_operand(dev, fast, k, bh * t * dh)?;
    let _v = bf16_operand(dev, fast, v, bh * t * dh)?;
    let _do = bf16_operand(dev, fast, do_, bh * t * dh)?;
    let nt = b * t;
    let scale = 1.0f32 / (dh as f32).sqrt();
    let qs_max = 256usize;
    let qd = nh * dh;
    k_zero(dev, &dq.slice(0..nt * qd), nt * qd)?;
    k_zero(dev, &dk.slice(0..nt * qd), nt * qd)?;
    k_zero(dev, &dv.slice(0..nt * qd), nt * qd)?;
    let mut i0 = 0usize;
    while i0 < t {
        let qs = qs_max.min(t - i0);
        let e = (i0 + qs_max).min(t);
        let sz = bh * qs * e;
        let q_len = (bh - 1) * t * dh + qs * dh;
        let kv_len = (bh - 1) * t * dh + e * dh;
        let q_chunk = q.slice(i0 * dh..i0 * dh + q_len);
        let k_pref = k.slice(0..kv_len);
        let v_pref = v.slice(0..kv_len);
        let do_chunk = do_.slice(i0 * dh..i0 * dh + q_len);
        {
            let sv = s.slice(0..sz);
            dev.attention_gemm(
                fast,
                bh,
                false,
                true,
                qs,
                e,
                dh,
                scale,
                &q_chunk,
                t * dh,
                &k_pref,
                t * dh,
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
                    i32a(bh as i32),
                    i32a(qs as i32),
                    i32a(e as i32),
                    i32a(i0 as i32),
                ],
            )?;
        }
        let p = s.slice(0..sz);
        {
            let dpv = dp.slice(0..sz);
            dev.attention_gemm(
                fast,
                bh,
                false,
                true,
                qs,
                e,
                dh,
                1.0,
                &do_chunk,
                t * dh,
                &v_pref,
                t * dh,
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
                    i32a(bh as i32),
                    i32a(qs as i32),
                    i32a(e as i32),
                    i32a(i0 as i32),
                    Arg::F32(scale),
                ],
            )?;
        }
        let ds = dp.slice(0..sz);
        {
            let dqv = dq.slice(i0 * dh..i0 * dh + q_len);
            dev.attention_gemm(
                fast,
                bh,
                false,
                false,
                qs,
                dh,
                e,
                1.0,
                &ds,
                qs * e,
                &k_pref,
                t * dh,
                0.0,
                &dqv,
                t * dh,
            )?;
        }
        {
            let dkv = dk.slice(0..kv_len);
            dev.attention_gemm(
                fast,
                bh,
                true,
                false,
                e,
                dh,
                qs,
                1.0,
                &ds,
                qs * e,
                &q_chunk,
                t * dh,
                1.0,
                &dkv,
                t * dh,
            )?;
        }
        {
            let dvv = dv.slice(0..kv_len);
            dev.attention_gemm(
                fast,
                bh,
                true,
                false,
                e,
                dh,
                qs,
                1.0,
                &p,
                qs * e,
                &do_chunk,
                t * dh,
                1.0,
                &dvv,
                t * dh,
            )?;
        }
        i0 += qs_max;
    }
    Ok(())
}

pub(crate) fn k_reduce_heads_hm(
    dev: &Device,
    out: &Buf,
    grad_in: &Buf,
    b: usize,
    t: usize,
    nkv: usize,
    nh: usize,
    dh: usize,
    nrep: usize,
    rnd: bool,
) -> Result<()> {
    dev.launch(
        "k_reduce_heads_hm",
        ((b * t * nkv) as u32, 1, 1),
        (128, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(grad_in),
            i32a(b as i32),
            i32a(t as i32),
            i32a(nkv as i32),
            i32a(nh as i32),
            i32a(dh as i32),
            i32a(nrep as i32),
            i32a(rnd as i32),
        ],
    )
}

/// Attention output (and logsumexp for FlashAttention) kept by a GQA block's
/// forward so its backward skips recomputing attention.
pub(crate) struct AttnKeep {
    pub(crate) o_flat: Buf,
    pub(crate) lse: Option<Buf>,
}

/// Forward of one GQA block. Returns v_raw if `return_v` (stored in `v0_out`),
/// otherwise writes into scratch. Leaves the post-MLP output in `x_out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gqa_block_forward(
    dev: &Device,
    cfg: &V17Config,
    bo: &V17BlockOffsets,
    w: &Buf,
    sc: &mut V17Scratch,
    x_in: &Buf,
    x_out: &Buf,
    b: usize,
    t: usize,
    bf16: bool,
    film_a: Option<&Buf>,
    film_m: Option<&Buf>,
    v0_in: Option<&Buf>,
    v0_out: Option<&Buf>,
    o_keep: Option<&AttnKeep>,
    act: Option<&ActKeep>,
) -> Result<()> {
    let fr = fused_round(dev, bf16);
    let flash = dev.has_flash_attn_gqa(cfg.head_dim, t, bf16);
    let nt = b * t;
    let d = cfg.dim;
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    // Q/K have BF16 inputs and weights. The residual stream, including FiLM, stays FP32.
    let rmode = if bf16 { 2 } else { 0 };

    k_rmsnorm_fwd(
        dev,
        &sc.ln_a,
        &sc.rstd_a,
        x_in,
        &bo.norm1_w.slice(w),
        film_a,
        nt,
        d,
        cfg.rms_eps,
        if bf16 { 1 } else { 0 },
    )?;
    // ln_a feeds several projections: convert it once.
    let ln_a_copy = bf16_operand(dev, bf16, &sc.ln_a, nt * d)?;
    // q/k/v layout, qk-norm, RoPE, value residual and kv expansion: one
    // kernel per projection, else one kernel per step.
    let fused = gqa_prep_fused(dev, hd);
    let rows = b * nh * t;
    let rows_k = b * nkv * t;
    let rstd_q = sc.qk_rstd.slice(0..rows);
    let rstd_k = sc.qk_rstd.slice(rows..rows + rows_k);
    let q_norm = bo.q_norm.filter(|_| bo.has_qk_norm).map(|o| o.slice(w));
    let k_norm = bo.k_norm.filter(|_| bo.has_qk_norm).map(|o| o.slice(w));
    let has_vres = bo.accept_value_residual && v0_in.is_some();
    let lam = if has_vres {
        let a = dev.clone_dtoh(&bo.v_res_alpha.unwrap().slice(w))?;
        1.0f32 / (1.0f32 + (-a[0]).exp())
    } else {
        0.0
    };
    // The FP32 residual is normalized and scaled before the BF16 linear cast.
    linear_fwd(
        dev,
        &sc.ln_a,
        nt,
        d,
        &bo.q_w.unwrap().slice(w),
        qd,
        &sc.t1,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        bf16,
        true,
    )?;
    if fused {
        gqa_qk_prep(
            dev,
            &sc.q,
            None,
            act.map(|a| &a.proj[0]),
            &rstd_q,
            &sc.t1,
            true,
            q_norm.as_ref(),
            cfg.rms_eps,
            rmode,
            &sc.cos,
            &sc.sin,
            bf16,
            (b, t, nh, hd, 1),
        )?;
    } else {
        flat_to_heads(dev, &sc.q, &sc.t1, b, t, nh, hd)?;
        if let Some(a) = act {
            k_copy(dev, &a.proj[0], &sc.q, nt * qd)?;
        }
    }
    linear_fwd(
        dev,
        &sc.ln_a,
        nt,
        d,
        &bo.k_w.unwrap().slice(w),
        kvd,
        &sc.t1,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        bf16,
        true,
    )?;
    if fused {
        gqa_qk_prep(
            dev,
            &sc.k,
            (!flash).then_some(&sc.k_exp),
            act.map(|a| &a.proj[1]),
            &rstd_k,
            &sc.t1,
            true,
            k_norm.as_ref(),
            cfg.rms_eps,
            rmode,
            &sc.cos,
            &sc.sin,
            bf16,
            (b, t, nkv, hd, cfg.n_rep()),
        )?;
    } else {
        flat_to_heads(dev, &sc.k, &sc.t1, b, t, nkv, hd)?;
        if let Some(a) = act {
            k_copy(dev, &a.proj[1], &sc.k, nt * kvd)?;
        }
    }
    linear_fwd(
        dev,
        &sc.ln_a,
        nt,
        d,
        &bo.v_w.unwrap().slice(w),
        kvd,
        &sc.t1,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        bf16,
        true,
    )?;
    if fused {
        gqa_v_prep(
            dev,
            &sc.v,
            &sc.dv_mix,
            (!flash).then_some(&sc.v_exp),
            act.map(|a| &a.proj[2]),
            v0_out,
            &sc.t1,
            true,
            v0_in.filter(|_| has_vres),
            lam,
            bf16,
            (b, t, nkv, hd, cfg.n_rep()),
        )?;
    } else {
        flat_to_heads(dev, &sc.v, &sc.t1, b, t, nkv, hd)?;
        if let Some(a) = act {
            k_copy(dev, &a.proj[2], &sc.v, nt * kvd)?;
        }
    }
    drop(ln_a_copy);
    if !fused {
        if bo.has_qk_norm {
            k_rmsnorm_fwd(
                dev,
                &sc.q,
                &rstd_q,
                &sc.q,
                &bo.q_norm.unwrap().slice(w),
                None,
                rows,
                hd,
                cfg.rms_eps,
                rmode,
            )?;
            k_rmsnorm_fwd(
                dev,
                &sc.k,
                &rstd_k,
                &sc.k,
                &bo.k_norm.unwrap().slice(w),
                None,
                rows_k,
                hd,
                cfg.rms_eps,
                rmode,
            )?;
        }
        k_rope_fwd(dev, &sc.dq, &sc.q, &sc.cos, &sc.sin, b, t, nh, hd, bf16)?;
        k_copy(dev, &sc.q, &sc.dq, nt * qd)?;
        k_rope_fwd(
            dev, &sc.dk_exp, &sc.k, &sc.cos, &sc.sin, b, t, nkv, hd, bf16,
        )?;
        k_copy(dev, &sc.k, &sc.dk_exp, nt * kvd)?;
        if let Some(v0o) = v0_out {
            k_copy(dev, v0o, &sc.v, nt * kvd)?;
        }
        if has_vres {
            k_vres_mix_fwd_kernel(
                dev,
                &sc.dv_mix,
                &sc.v,
                v0_in.unwrap(),
                lam,
                true,
                bf16,
                nt * kvd,
            )?;
        } else {
            k_copy(dev, &sc.dv_mix, &sc.v, nt * kvd)?;
        }
        if !flash {
            expand_kv_hm(dev, &sc.k_exp, &sc.k, b, t, nkv, nh, hd, cfg.n_rep())?;
            expand_kv_hm(dev, &sc.v_exp, &sc.dv_mix, b, t, nkv, nh, hd, cfg.n_rep())?;
        }
    }
    // With `o_keep` the attention output (and lse for FlashAttention) stays for
    // this block's backward, which then skips recomputing the attention.
    let o_flat = o_keep.map_or_else(|| sc.o_flat.clone(), |k| k.o_flat.clone());
    if flash {
        let lse = o_keep.and_then(|k| k.lse.as_ref()).unwrap_or(&sc.lse);
        dev.flash_attn_gqa_fwd(&sc.q, &sc.k, &sc.dv_mix, &o_flat, lse, b, t, nh, nkv, hd)?;
    } else {
        attention_forward(
            dev, &sc.q, &sc.k_exp, &sc.v_exp, &sc.o, &sc.scores, b, t, nh, hd, bf16,
        )?;
        heads_to_flat(dev, &o_flat, &sc.o, b, t, nh, hd, bf16)?;
    }
    // With kept activations x1 and the MLP projections are written where
    // the backward reads them.
    let x1 = act.map_or_else(|| sc.x1.clone(), |a| a.x1.clone());
    let u1 = act.map_or_else(|| sc.u1.clone(), |a| a.u1.clone());
    let u2 = act.map_or_else(|| sc.u2.clone(), |a| a.u2.clone());
    linear_fwd(
        dev,
        &o_flat,
        nt,
        qd,
        &bo.o_w.unwrap().slice(w),
        d,
        &x1,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        true,
        !fr,
    )?;
    residual_add(dev, &x1, x_in, nt * d, fr)?;
    k_rmsnorm_fwd(
        dev,
        &sc.ln_b,
        &sc.rstd_b,
        &x1,
        &bo.norm2_w.slice(w),
        film_m,
        nt,
        d,
        cfg.rms_eps,
        if bf16 { 1 } else { 0 },
    )?;
    // ln_b feeds several projections: convert it once.
    let ln_b_copy = bf16_operand(dev, bf16, &sc.ln_b, nt * d)?;
    linear_fwd(
        dev,
        &sc.ln_b,
        nt,
        d,
        &bo.gate_w.slice(w),
        cfg.mlp_hidden,
        &u1,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        bf16,
        !fr,
    )?;
    linear_fwd(
        dev,
        &sc.ln_b,
        nt,
        d,
        &bo.up_w.slice(w),
        cfg.mlp_hidden,
        &u2,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        bf16,
        !fr,
    )?;
    drop(ln_b_copy);
    swiglu_fwd(dev, &sc.z, &u1, &u2, nt * cfg.mlp_hidden, bf16, fr)?;
    linear_fwd(
        dev,
        &sc.z,
        nt,
        cfg.mlp_hidden,
        &bo.down_w.slice(w),
        d,
        x_out,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        true,
        !fr,
    )?;
    residual_add(dev, x_out, &x1, nt * d, fr)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn k_vres_mix_fwd_kernel(
    dev: &Device,
    out: &Buf,
    raw: &Buf,
    v0: &Buf,
    lam: f32,
    has_v0: bool,
    rnd: bool,
    n: usize,
) -> Result<()> {
    // out and raw may alias; kernel reads raw[j] before writing out[j] per element.
    dev.launch(
        "k_vres_mix_fwd",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(raw),
            Arg::buf(v0),
            Arg::F32(lam),
            i32a(has_v0 as i32),
            i32a(rnd as i32),
            Arg::I64(n as i64),
        ],
    )
}

/// `out = silu(w1) * w2`. `rnd`: bf16 autocast rounding; `rin`: `w1` and
/// `w2` are unrounded outputs of bf16 GEMMs, rounded here on read (see
/// [`fused_round`]).
pub(crate) fn swiglu_fwd(
    dev: &Device,
    out: &Buf,
    w1: &Buf,
    w2: &Buf,
    n: usize,
    rnd: bool,
    rin: bool,
) -> Result<()> {
    dev.launch(
        "k_swiglu_fwd",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(w1),
            Arg::buf(w2),
            Arg::I64(n as i64),
            i32a(rnd as i32 | (rin as i32) << 1),
        ],
    )
}

/// SwiGLU backward, in place: `w1` and `w2` become their gradients. `rin`
/// as in [`swiglu_fwd`]; `rda`: `da` is unrounded and rounded on read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn swiglu_bwd(
    dev: &Device,
    w1: &Buf,
    w2: &Buf,
    da: &Buf,
    n: usize,
    rnd: bool,
    rin: bool,
    rda: bool,
) -> Result<()> {
    dev.launch(
        "k_swiglu_bwd",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(w1),
            Arg::buf(w2),
            Arg::buf(da),
            Arg::I64(n as i64),
            i32a(rnd as i32 | (rin as i32) << 1 | (rda as i32) << 2),
        ],
    )
}

/// bf16: whether the MLP gate/up outputs and the two residual projections of
/// a block (attention or DeltaNet output, MLP down) stay unrounded in memory
/// and are rounded where they are read (SwiGLU, the residual add), instead
/// of in a separate pass. The values are the same. Only the CUDA and ROCm
/// kernels do this (they have `k_round_add_bf16`).
pub(crate) fn fused_round(dev: &Device, bf16: bool) -> bool {
    bf16 && dev.has_kernel("k_round_add_bf16")
}

/// Residual add `x += r`. With `fused` (see [`fused_round`]), `x` holds the
/// unrounded output of a bf16 GEMM and becomes `bf16(x) + r`.
pub(crate) fn residual_add(dev: &Device, x: &Buf, r: &Buf, n: usize, fused: bool) -> Result<()> {
    if !fused {
        return k_add_inplace(dev, x, r, n);
    }
    dev.launch(
        "k_round_add_bf16",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(x), Arg::buf(r), Arg::I64(n as i64)],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn bgemm_nt(
    dev: &Device,
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &Buf,
    sa: usize,
    b: &Buf,
    sb: usize,
    beta: f32,
    c: &Buf,
    sc: usize,
) -> Result<()> {
    dev.bgemm(
        batch, false, true, m, n, k, alpha, a, sa, b, sb, beta, c, sc,
    )
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn bgemm_nn(
    dev: &Device,
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &Buf,
    sa: usize,
    b: &Buf,
    sb: usize,
    beta: f32,
    c: &Buf,
    sc: usize,
) -> Result<()> {
    dev.bgemm(
        batch, false, false, m, n, k, alpha, a, sa, b, sb, beta, c, sc,
    )
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn bgemm_tn(
    dev: &Device,
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &Buf,
    sa: usize,
    b: &Buf,
    sb: usize,
    beta: f32,
    c: &Buf,
    sc: usize,
) -> Result<()> {
    dev.bgemm(
        batch, true, false, m, n, k, alpha, a, sa, b, sb, beta, c, sc,
    )
}

// ---------------------------------------------------------------------------
// High-level v1.7 engine
// ---------------------------------------------------------------------------

pub struct V17Engine {
    pub gpu: Device,
    pub cfg: V17Config,
    pub offs: V17Offsets,
    pub w_gpu: Buf,
    pub w_host: Vec<f32>,
    /// True when `w_gpu` was updated by the GPU optimizer and `w_host` has not
    /// been copied back yet (see [`V17Engine::sync_w_host`]).
    w_host_dirty: bool,
    pub g_gpu: Buf,
    pub g_host: Vec<f32>,
    pub m_host: Option<Vec<f32>>,
    pub v_host: Option<Vec<f32>>,
    pub m_gpu: Option<Buf>,
    pub v_gpu: Option<Buf>,
    pub opt_t: u64,
    pub lr: f32,
    pub eng_lr: f32,
    pub warmup_steps: u64,
    pub emb_beta: f32,
    pub engram_table: Vec<f32>,
    pub engram_grads: HashMap<u32, Vec<f32>>,
    pub engram_slot: Vec<i32>,
    pub engram_m: Vec<Vec<f32>>,
    pub engram_v: Vec<Vec<f32>>,
    pub engram_t: u64,
    pub use_engram: bool,
    pub precision: Precision,
    pub batch: usize,
    pub seq: usize,
    pub nt: usize,
    pub sc: V17Scratch,
    pub dn: crate::dn::DnScratch,
    /// Saved input to every effective block invocation (entry + core loops + exit).
    pub ckpt: Vec<Buf>,
    /// Final normed hidden `xe` [nt, D].
    pub h_final: Buf,
    pub h_final_rstd: Buf,
    /// Saved `v0` (raw v of entry block 0) and its running gradient.
    pub v0: Buf,
    pub dv0: Buf,
    /// Saved loop-conditioner boundary tensors.
    pub x_entry: Buf,
    pub x_before_loop1: Buf,
    /// Saved engram gathered embedding values (fp32, [nt, engram_dim]).
    pub eng_e: Buf,
    pub eng_e_rstd: Buf,
    /// Saved engram projection output ([nt, D]).
    pub eng_out: Buf,
    /// Seed / random.
    pub rng: u64,
    /// Buffers for gradient flows.
    pub grad_a: Buf,
    pub grad_b: Buf,
    /// Per loop `lp >= 1`: the previous loop's output, the pre-norm mix
    /// `alpha * prev + (1 - alpha) * x_entry`, and the loop-norm rstd.
    pub loop_prev: Vec<Buf>,
    pub loop_mix: Vec<Buf>,
    pub loop_rstd: Vec<Buf>,
    /// Engram: normalized gathered rows `[nt, engram_dim]` and the hash rows
    /// (2-gram, 3-gram) of every token from the last forward.
    pub eng_en: Buf,
    pub eng_rows: Vec<(u32, u32)>,
    /// Token ids of the last forward (host copy).
    pub x_last: Vec<i32>,
    /// MTP buffers `[B*(T-1), D]` and shifted token ids.
    pub mtp_h: Buf,
    pub mtp_e: Buf,
    pub mtp_hidden: Buf,
    pub mtp_dh: Buf,
    pub mtp_de: Buf,
    pub mtp_ids: Buf,
    /// Cached loop alphas and engram gate from the last forward.
    pub loop_alpha_host: Vec<f32>,
    pub engram_gate_tanh: f32,
    /// Debug: L2 norm of d(block input) per effective block from the last backward.
    pub grad_in_norms: Vec<f64>,
    /// Mean next-token CE (no z-loss, no MTP) of the last micro-step: what the round reports.
    pub last_ce: f32,
    /// Accumulated phase times (`CROWDGPT_V17_PROF`).
    pub prof: V17Prof,
    /// Per effective layer: the attention output its forward keeps for its
    /// backward (GQA layers, as many as free memory allows; see
    /// `plan_attn_keep`). None: the backward recomputes the attention.
    attn_keep: Vec<Option<AttnKeep>>,
    attn_keep_planned: bool,
    /// How far the first micro-step took the allocator's live bytes above
    /// what it held at the end (its scratch at the peak), when the backend
    /// tracks live bytes; set when the keeps are planned.
    step_scratch: Option<u64>,
    /// bf16 copies of the weight matrices for native bf16 GEMMs, made again
    /// after each optimizer step, so the GEMMs of a window do not convert the
    /// weights each time (see `plan_bf16_weights`).
    w_bf16: Vec<Bf16Copy>,
    /// Per effective layer: activations its forward keeps so that its
    /// backward skips the GEMMs of the recompute (see `plan_act_keep`).
    act_keep: Vec<Option<ActKeep>>,
    /// Device bytes this engine may hold (`--vram-gb`), if capped.
    mem_cap: Option<u64>,
}

fn k_embed_bwd_kernel(
    dev: &Device,
    dx: &Buf,
    gwte: &Buf,
    idx: &Buf,
    nt: usize,
    d: usize,
) -> Result<()> {
    dev.launch(
        "k_embed_bwd",
        (nt as u32, 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(dx),
            Arg::buf(gwte),
            Arg::buf(idx),
            i32a(nt as i32),
            i32a(d as i32),
        ],
    )
}

fn k_embed_gather_kernel(
    dev: &Device,
    out: &Buf,
    wte: &Buf,
    idx: &Buf,
    nt: usize,
    d: usize,
) -> Result<()> {
    dev.launch(
        "k_emb_gather",
        (nt as u32, 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(out),
            Arg::buf(wte),
            Arg::buf(idx),
            i32a(nt as i32),
            i32a(d as i32),
        ],
    )
}

fn k_add_rows_bias_round(
    dev: &Device,
    y: &Buf,
    bias: &Buf,
    rows: usize,
    n: usize,
    rnd: bool,
) -> Result<()> {
    dev.launch(
        "k_bias_add_round",
        (rows as u32, 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(y),
            Arg::buf(bias),
            i32a(rows as i32),
            i32a(n as i32),
            i32a(rnd as i32),
        ],
    )
}

fn k_sum_rows_kernel(dev: &Device, db: &Buf, dy: &Buf, rows: usize, n: usize) -> Result<()> {
    dev.launch(
        "k_sum_rows",
        (n.div_ceil(32) as u32, 1, 1),
        (256, 1, 1),
        &[
            Arg::buf(db),
            Arg::buf(dy),
            i32a(rows as i32),
            i32a(n as i32),
        ],
    )
}

fn linear_fwd_bias(
    dev: &Device,
    x: &Buf,
    m: usize,
    k: usize,
    w: &Buf,
    b: &Buf,
    n: usize,
    y: &Buf,
    tmp_g: &Buf,
    tmp_w: &Buf,
    bf16: bool,
    x_bf16: bool,
) -> Result<()> {
    if bf16 {
        // Accumulate in fp32, add bias, then round once to bf16 (autocast F.linear).
        linear_fwd(dev, x, m, k, w, n, y, tmp_g, tmp_w, bf16, x_bf16, false)?;
        k_add_rows_bias_round(dev, y, b, m, n, true)?;
        Ok(())
    } else {
        linear_fwd(dev, x, m, k, w, n, y, tmp_g, tmp_w, false, x_bf16, false)?;
        k_add_rows_bias_round(dev, y, b, m, n, false)?;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_bwd_bias(
    dev: &Device,
    grad_y: &Buf,
    m: usize,
    x: &Buf,
    k: usize,
    w: &Buf,
    n: usize,
    grad_w: &Buf,
    grad_b: &Buf,
    dx_buf: &Buf,
    dx_accum: bool,
    tmp_g: &Buf,
    tmp_x: &Buf,
    tmp_w: &Buf,
    bf16: bool,
    x_bf16: bool,
) -> Result<()> {
    // grad_b accumulates sum over rows of grad_y (bf16-rounded in bf16 mode? PyTorch
    // linear bias grad is sum of grad_output, which in bf16 autocast is bf16; sum in
    // fp32 then cast back). Approximate by rounding each row's contribution via bf16.
    if bf16 {
        let gy_tmp = tmp_g.slice(0..m * n);
        k_copy_round(dev, &gy_tmp, grad_y, m * n)?;
        k_sum_rows_kernel(dev, grad_b, &gy_tmp, m, n)?;
        linear_bwd(
            dev, grad_y, m, x, k, w, n, grad_w, dx_buf, dx_accum, tmp_g, tmp_x, tmp_w, bf16, false,
            x_bf16,
        )
    } else {
        k_sum_rows_kernel(dev, grad_b, grad_y, m, n)?;
        linear_bwd(
            dev, grad_y, m, x, k, w, n, grad_w, dx_buf, dx_accum, tmp_g, tmp_x, tmp_w, bf16, false,
            x_bf16,
        )
    }
}

impl V17Engine {
    pub fn new(
        dev: Device,
        cfg: V17Config,
        model_base: &FlatSafetensors,
        engram_base: Option<&FlatSafetensors>,
        batch: usize,
        seq: usize,
        seed: u64,
        precision: Precision,
    ) -> Result<Self> {
        let offs = V17Offsets::new(cfg.clone());
        if offs.total != V17_MODEL_NUMEL {
            bail!("unsupported v1.7 config: layout has {} params", offs.total);
        }
        if seq == 0 || seq > cfg.max_seq {
            bail!("seq must be in 1..={}", cfg.max_seq);
        }
        if batch == 0 {
            bail!("batch must be >= 1");
        }
        let n = model_base.numel();
        if n != offs.total {
            bail!("v1.7 model size mismatch: got {n}, expected {}", offs.total);
        }
        let mut w_host = vec![0f32; n];
        let ch = 8 * 1024 * 1024;
        let mut off = 0usize;
        while off < n {
            let c = ch.min(n - off);
            model_base.read_f32(off, &mut w_host[off..off + c])?;
            off += c;
        }
        let (engram_table, use_engram) = match engram_base {
            Some(b) => {
                if b.numel() != cfg.engram_numel() {
                    bail!(
                        "v1.7 engram size mismatch: got {}, expected {}",
                        b.numel(),
                        cfg.engram_numel()
                    );
                }
                let mut t = vec![0f32; b.numel()];
                let mut o = 0usize;
                while o < t.len() {
                    let c = ch.min(t.len() - o);
                    b.read_f32(o, &mut t[o..o + c])?;
                    o += c;
                }
                (t, true)
            }
            None => (Vec::new(), false),
        };
        Self::from_loaded(
            dev,
            cfg,
            offs,
            w_host,
            engram_table,
            use_engram,
            batch,
            seq,
            seed,
            precision,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_loaded(
        dev: Device,
        cfg: V17Config,
        offs: V17Offsets,
        w_host: Vec<f32>,
        engram_table: Vec<f32>,
        use_engram: bool,
        batch: usize,
        seq: usize,
        seed: u64,
        precision: Precision,
    ) -> Result<Self> {
        let total = offs.total;
        let w_gpu = upload_f32(&dev, &w_host)?;
        let g_gpu = dev.alloc(total)?;
        let nt = batch * seq;
        let d = cfg.dim;
        let sc = V17Scratch::new(&dev, &cfg, batch, seq, precision == Precision::Bf16)?;
        let dn = crate::dn::DnScratch::new(&dev, &cfg, batch, seq, precision == Precision::Bf16)?;
        let n_eff = cfg.effective_layers();
        let mut ckpt = Vec::with_capacity(n_eff + 1);
        for _ in 0..=n_eff {
            ckpt.push(dev.alloc(nt * d)?);
        }
        let h_final = dev.alloc(nt * d)?;
        let h_final_rstd = dev.alloc(nt)?;
        let v0 = dev.alloc(nt * cfg.kv_dim())?;
        let dv0 = dev.alloc(nt * cfg.kv_dim())?;
        let x_entry = dev.alloc(nt * d)?;
        let x_before_loop1 = dev.alloc(nt * d)?;
        let eng_dim = cfg.engram_dim;
        let eng_e = dev.alloc(nt * eng_dim.max(1))?;
        let eng_e_rstd = dev.alloc(nt)?;
        let eng_out = dev.alloc(nt * d)?;
        let grad_a = dev.alloc(nt * d)?;
        let grad_b = dev.alloc(nt * d)?;
        let mut loop_prev = Vec::new();
        let mut loop_mix = Vec::new();
        let mut loop_rstd = Vec::new();
        for _ in 0..cfg.num_loops {
            loop_prev.push(dev.alloc(nt * d)?);
            loop_mix.push(dev.alloc(nt * d)?);
            loop_rstd.push(dev.alloc(nt)?);
        }
        let eng_en = dev.alloc(nt * eng_dim.max(1))?;
        let mtp_rows = (batch * seq.saturating_sub(1)).max(1);
        let mtp_h = dev.alloc(mtp_rows * d)?;
        let mtp_e = dev.alloc(mtp_rows * d)?;
        let mtp_hidden = dev.alloc(mtp_rows * d)?;
        let mtp_dh = dev.alloc(mtp_rows * d)?;
        let mtp_de = dev.alloc(mtp_rows * d)?;
        let mtp_ids = dev.alloc(mtp_rows)?;
        let engram_slot = if use_engram {
            vec![-1i32; cfg.engram_buckets]
        } else {
            Vec::new()
        };
        dev.sync()?;
        Ok(Self {
            gpu: dev,
            cfg,
            offs,
            w_gpu,
            w_host,
            w_host_dirty: false,
            g_gpu,
            g_host: Vec::new(),
            m_host: None,
            v_host: None,
            m_gpu: None,
            v_gpu: None,
            opt_t: 0,
            lr: 1e-4,
            eng_lr: 1e-4,
            warmup_steps: 0,
            emb_beta: 0.1,
            engram_table,
            engram_grads: HashMap::new(),
            engram_slot,
            engram_m: Vec::new(),
            engram_v: Vec::new(),
            engram_t: 0,
            use_engram,
            precision,
            batch,
            seq,
            nt,
            sc,
            dn,
            ckpt,
            h_final,
            h_final_rstd,
            v0,
            dv0,
            x_entry,
            x_before_loop1,
            eng_e,
            eng_e_rstd,
            eng_out,
            rng: seed.max(1),
            grad_a,
            grad_b,
            loop_prev,
            loop_mix,
            loop_rstd,
            eng_en,
            eng_rows: Vec::new(),
            x_last: Vec::new(),
            mtp_h,
            mtp_e,
            mtp_hidden,
            mtp_dh,
            mtp_de,
            mtp_ids,
            loop_alpha_host: Vec::new(),
            engram_gate_tanh: 0.0,
            grad_in_norms: Vec::new(),
            last_ce: f32::NAN,
            prof: V17Prof::new(crate::env_flag("CROWDGPT_V17_PROF")),
            attn_keep: Vec::new(),
            attn_keep_planned: false,
            step_scratch: None,
            w_bf16: Vec::new(),
            act_keep: Vec::new(),
            mem_cap: None,
        })
    }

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
            *v = (r % self.cfg.vocab as u64) as i32;
        }
    }
}

impl V17Config {}

pub fn upload_f32(dev: &Device, w_host: &[f32]) -> Result<Buf> {
    let n = w_host.len();
    let w_gpu = dev.alloc(n)?;
    let chunk = 8 * 1024 * 1024usize;
    let mut start = 0usize;
    while start < n {
        let c = chunk.min(n - start);
        let dst = w_gpu.slice(start..start + c);
        dev.memcpy_htod(&w_host[start..start + c], &dst)?;
        start += c;
    }
    Ok(w_gpu)
}

// ---------------------------------------------------------------------------
// Forward: entry -> Engram -> loops (core x num_loops) -> exit -> norm -> head
// ---------------------------------------------------------------------------

impl V17Engine {
    /// Forward through all blocks. Saves activations needed by backward.
    pub fn forward_features(&mut self, x: &[i32], x_ids: &Buf) -> Result<()> {
        let dev = self.gpu.clone();
        let cfg = self.cfg.clone();
        let offs = self.offs.clone();
        let b = self.batch;
        let t = self.seq;
        let nt = self.nt;
        let d = cfg.dim;
        let bf16 = self.precision == Precision::Bf16;
        let w = self.w_gpu.clone();
        let mut eff_idx = 0usize;

        // x_cur[0] = embed(x)
        let xin0 = self.ckpt[0].slice(0..nt * d);
        k_embed_gather_kernel(&dev, &xin0, &offs.embed.slice(&w), x_ids, nt, d)?;
        self.x_last.clear();
        self.x_last.extend_from_slice(x);

        let eng_layer_idx = cfg.engram_layer_idx();
        let has_engram = self.use_engram && cfg.engram_buckets > 0;

        // Entry blocks.
        for i in 0..cfg.num_entry {
            let bo = &offs.entry[i];
            let xin = self.ckpt[eff_idx].slice(0..nt * d);
            let xout = self.ckpt[eff_idx + 1].slice(0..nt * d);
            let return_v = i == 0 && cfg.use_value_residual;
            let has_v0_in = i > 0 && cfg.use_value_residual;
            let v0_buf = self.v0.slice(0..nt * cfg.kv_dim());
            let v0_in = if has_v0_in { Some(&v0_buf) } else { None };
            let v0_out = if return_v { Some(&v0_buf) } else { None };
            let sc = &mut self.sc;
            let keep = self.attn_keep.get(eff_idx).and_then(|o| o.as_ref());
            let act = self.act_keep.get(eff_idx).and_then(|o| o.as_ref());
            gqa_block_forward(
                &dev, &cfg, bo, &w, sc, &xin, &xout, b, t, bf16, None, None, v0_in, v0_out, keep,
                act,
            )?;
            eff_idx += 1;
            if i == eng_layer_idx && has_engram {
                let e_buf = self.eng_e.slice(0..nt * cfg.engram_dim);
                let en_buf = self.eng_en.slice(0..nt * cfg.engram_dim);
                let e_rstd = self.eng_e_rstd.slice(0..nt);
                let proj_out = self.eng_out.slice(0..nt * d);
                self.eng_rows = engram_gather(&dev, &cfg, &self.engram_table, &e_buf, x, b, t)?;
                k_rmsnorm_fwd(
                    &dev,
                    &en_buf,
                    &e_rstd,
                    &e_buf,
                    &offs.engram_norm.unwrap().slice(&w),
                    None,
                    nt,
                    cfg.engram_dim,
                    cfg.rms_eps,
                    if bf16 { 1 } else { 0 },
                )?;
                linear_fwd(
                    &dev,
                    &en_buf,
                    nt,
                    cfg.engram_dim,
                    &offs.engram_proj.unwrap().slice(&w),
                    d,
                    &proj_out,
                    &sc_tmp_g(&self.sc),
                    &sc_tmp_w(&self.sc),
                    bf16,
                    bf16,
                    true,
                )?;
                let gate = offs.engram_gate.unwrap().slice(&w);
                let gv = dev.clone_dtoh(&gate)?;
                let tg = gv[0].tanh();
                self.engram_gate_tanh = tg;
                // x += tanh(gate) * P, keeping P for the backward.
                k_lincomb(&dev, &xout, &xout, &proj_out, 1.0, tg, nt * d)?;
            }
            if i == cfg.num_entry - 1 {
                k_copy(&dev, &self.x_entry, &xout, nt * d)?;
            }
        }
        // Core loops.
        let mut lp_x = self.ckpt[eff_idx].slice(0..nt * d);
        let la_host = dev.clone_dtoh(&offs.loop_alpha.slice(&w))?;
        self.loop_alpha_host = la_host.clone();
        for lp in 0..cfg.num_loops {
            let alpha_raw = la_host[lp.min(la_host.len() - 1)];
            let alpha = 1.0f32 / (1.0f32 + (-alpha_raw).exp());
            if lp > 0 {
                // lp_x is ckpt[eff_idx]: the last core block's output, which
                // becomes this loop's input slot. Keep the original value.
                let prev = self.loop_prev[lp].slice(0..nt * d);
                k_copy(&dev, &prev, &lp_x, nt * d)?;
                let mixed = self.loop_mix[lp].slice(0..nt * d);
                let x_entry_v = self.x_entry.slice(0..nt * d);
                k_lincomb(&dev, &mixed, &prev, &x_entry_v, alpha, 1.0 - alpha, nt * d)?;
                let rstd = self.loop_rstd[lp].slice(0..nt);
                k_rmsnorm_fwd(
                    &dev,
                    &lp_x,
                    &rstd,
                    &mixed,
                    &offs.loop_norm_w.slice(&w),
                    None,
                    nt,
                    d,
                    cfg.rms_eps,
                    0,
                )?;
            }
            // x += loop_emb[lp]
            let le = offs.loop_emb.off + lp * d;
            let le_buf = w.slice(le..le + d);
            dev.launch(
                "k_add_row_broadcast",
                (nt as u32, 1, 1),
                (256, 1, 1),
                &[
                    Arg::buf(&lp_x),
                    Arg::buf(&le_buf),
                    i32a(nt as i32),
                    i32a(d as i32),
                ],
            )?;
            for ci in 0..cfg.num_core {
                let bo = &offs.core[ci];
                let xin = self.ckpt[eff_idx].slice(0..nt * d);
                if ci == 0 {
                    k_copy(&dev, &xin, &lp_x, nt * d)?;
                }
                let xout = self.ckpt[eff_idx + 1].slice(0..nt * d);
                if bo.use_deltanet {
                    let sc = &mut self.sc;
                    let dn = &mut self.dn;
                    let act = self.act_keep.get(eff_idx).and_then(|o| o.as_ref());
                    deltanet_block_forward(
                        &dev, &cfg, bo, &w, sc, dn, &xin, &xout, b, t, bf16, lp as i32, act,
                    )?;
                } else {
                    let v0_buf = self.v0.slice(0..nt * cfg.kv_dim());
                    let v0_in = if cfg.use_value_residual {
                        Some(&v0_buf)
                    } else {
                        None
                    };
                    let fa = loop_film(&offs, bo, &w, lp);
                    let fm = loop_film_mlp(&offs, bo, &w, lp);
                    let sc = &mut self.sc;
                    let keep = self.attn_keep.get(eff_idx).and_then(|o| o.as_ref());
                    let act = self.act_keep.get(eff_idx).and_then(|o| o.as_ref());
                    gqa_block_forward(
                        &dev,
                        &cfg,
                        bo,
                        &w,
                        sc,
                        &xin,
                        &xout,
                        b,
                        t,
                        bf16,
                        fa.as_ref(),
                        fm.as_ref(),
                        v0_in,
                        None,
                        keep,
                        act,
                    )?;
                }
                eff_idx += 1;
                lp_x = xout;
            }
        }
        // Exit blocks.
        for ei in 0..cfg.num_exit {
            let bo = &offs.exit[ei];
            let xin = self.ckpt[eff_idx].slice(0..nt * d);
            let xout = self.ckpt[eff_idx + 1].slice(0..nt * d);
            let v0_buf = self.v0.slice(0..nt * cfg.kv_dim());
            let v0_in = if cfg.use_value_residual {
                Some(&v0_buf)
            } else {
                None
            };
            let sc = &mut self.sc;
            let keep = self.attn_keep.get(eff_idx).and_then(|o| o.as_ref());
            let act = self.act_keep.get(eff_idx).and_then(|o| o.as_ref());
            gqa_block_forward(
                &dev, &cfg, bo, &w, sc, &xin, &xout, b, t, bf16, None, None, v0_in, None, keep, act,
            )?;
            eff_idx += 1;
        }
        // Final norm.
        let x_last = self.ckpt[eff_idx].slice(0..nt * d);
        k_rmsnorm_fwd(
            &dev,
            &self.h_final,
            &self.h_final_rstd,
            &x_last,
            &offs.norm_w.slice(&w),
            None,
            nt,
            d,
            cfg.rms_eps,
            0, // h_final also feeds the FP32 MTP residual. The LM head casts its own input.
        )?;
        Ok(())
    }
}

fn sc_tmp_g(sc: &V17Scratch) -> Buf {
    sc.tmp_g.clone()
}
fn sc_tmp_w(sc: &V17Scratch) -> Buf {
    sc.tmp_w.clone()
}

/// 2/3-gram bucket rows of every token (the Python client's hash, with the
/// two leading positions padded with token 0).
pub(crate) fn engram_rows(ids: &[i32], b: usize, t: usize, buckets: usize) -> Vec<(u32, u32)> {
    let mut rows = Vec::with_capacity(b * t);
    for bi in 0..b {
        for ti in 0..t {
            let idx = bi * t + ti;
            let id = ids[idx] as i64;
            let p1 = if ti >= 1 { ids[idx - 1] as i64 } else { 0 };
            let p2 = if ti >= 2 { ids[idx - 2] as i64 } else { 0 };
            let h2 = ((id * 1_000_003) ^ (p1 * 2_654_435_761)).rem_euclid(buckets as i64) as u32;
            let h3 = ((id * 1_000_003) ^ (p1 * 2_654_435_761) ^ (p2 * 1_597_334_677))
                .rem_euclid(buckets as i64) as u32;
            rows.push((h2, h3));
        }
    }
    rows
}

fn engram_gather(
    dev: &Device,
    cfg: &V17Config,
    table: &[f32],
    out: &Buf,
    ids: &[i32],
    b: usize,
    t: usize,
) -> Result<Vec<(u32, u32)>> {
    use rayon::prelude::*;
    let nt = b * t;
    let de = cfg.engram_dim;
    let rows = engram_rows(ids, b, t, cfg.engram_buckets);
    let mut vals = vec![0f32; nt * de];
    vals.par_chunks_mut(de)
        .zip(rows.par_iter())
        .for_each(|(d, &(h2, h3))| {
            let t2 = &table[h2 as usize * de..(h2 as usize + 1) * de];
            let t3 = &table[h3 as usize * de..(h3 as usize + 1) * de];
            for j in 0..de {
                d[j] = 0.5f32 * (t2[j] + t3[j]);
            }
        });
    dev.memcpy_htod(&vals, out)?;
    Ok(rows)
}

fn loop_film<'a>(
    offs: &'a V17Offsets,
    bo: &'a V17BlockOffsets,
    w: &'a Buf,
    lp: usize,
) -> Option<Buf> {
    let p = bo.loop_film_attn?;
    let d = p.len / offs.cfg.max_loops.max(1);
    Some(w.slice(p.off + lp * d..p.off + (lp + 1) * d))
}

fn loop_film_mlp<'a>(
    offs: &'a V17Offsets,
    bo: &'a V17BlockOffsets,
    w: &'a Buf,
    lp: usize,
) -> Option<Buf> {
    let p = bo.loop_film_mlp?;
    let d = p.len / offs.cfg.max_loops.max(1);
    Some(w.slice(p.off + lp * d..p.off + (lp + 1) * d))
}

// ---------------------------------------------------------------------------
// DeltaNet block forward: norm1(FiLM) -> q,k,v,g,alpha,beta -> DeltaNet ->
// proj -> residual -> norm2(FiLM) -> SwiGLU -> residual.
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn deltanet_block_forward(
    dev: &Device,
    cfg: &V17Config,
    bo: &V17BlockOffsets,
    w: &Buf,
    sc: &mut V17Scratch,
    dn: &mut crate::dn::DnScratch,
    x_in: &Buf,
    x_out: &Buf,
    b: usize,
    t: usize,
    bf16: bool,
    loop_idx: i32,
    act: Option<&ActKeep>,
) -> Result<()> {
    let fr = fused_round(dev, bf16);
    let nt = b * t;
    let d = cfg.dim;
    let qd = cfg.q_dim();
    let nh = cfg.n_heads;
    let _hd = cfg.head_dim;
    let film_a = if loop_idx >= 0 && bo.has_film {
        let p = bo.loop_film_attn.unwrap();
        let dd = p.len / cfg.max_loops.max(1);
        Some(w.slice(p.off + (loop_idx as usize) * dd..p.off + ((loop_idx as usize) + 1) * dd))
    } else {
        None
    };
    k_rmsnorm_fwd(
        dev,
        &sc.ln_a,
        &sc.rstd_a,
        x_in,
        &bo.norm1_w.slice(w),
        film_a.as_ref(),
        nt,
        d,
        cfg.rms_eps,
        if bf16 { 1 } else { 0 },
    )?;
    // With kept activations the projections, x1 and the MLP projections
    // are written where the backward reads them.
    let kept = |i: usize| act.map(|a| a.proj[i].clone());
    let q_out = kept(0).unwrap_or_else(|| sc.t1.clone());
    let k_out = kept(1).unwrap_or_else(|| sc.x1.clone());
    // ln_a feeds several projections: convert it once.
    let ln_a_copy = bf16_operand(dev, bf16, &sc.ln_a, nt * d)?;
    // q,k,v,g projections into t1,t2,t3,tmp? Use separate temp buffers.
    // We need q_flat,k_flat,v_flat,g_flat as [nt, qd].
    linear_fwd(
        dev,
        &sc.ln_a,
        nt,
        d,
        &bo.dn_q.unwrap().slice(w),
        qd,
        &q_out,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        true,
        true,
    )?;
    // k -> x1 (reuse x1, note x1 is [nt,d] but we need nt*qd; x1 allocated nt*d = nt*qd since qd=d)
    // qd == d for the default config (16*96=1536). Guard.
    if qd != d {
        bail!("DeltaNet inner dim != dim not supported");
    }
    linear_fwd(
        dev,
        &sc.ln_a,
        nt,
        d,
        &bo.dn_k.unwrap().slice(w),
        qd,
        &k_out,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        true,
        true,
    )?;
    // v -> sc.u1? u1 is nt*mlp; use first qd cols? no clean shape. Allocate a dedicated buffer.
    let v_flat = match kept(2) {
        Some(b) => b,
        None => dev.alloc_uninit(nt * qd)?,
    };
    linear_fwd(
        dev,
        &sc.ln_a,
        nt,
        d,
        &bo.dn_v.unwrap().slice(w),
        qd,
        &v_flat,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        true,
        true,
    )?;
    let g_flat = match kept(3) {
        Some(b) => b,
        None => dev.alloc_uninit(nt * qd)?,
    };
    linear_fwd(
        dev,
        &sc.ln_a,
        nt,
        d,
        &bo.dn_g.unwrap().slice(w),
        qd,
        &g_flat,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        true,
        true,
    )?;
    let alpha_flat = match kept(4) {
        Some(b) => b,
        None => dev.alloc(nt * nh)?,
    };
    linear_fwd_bias(
        dev,
        &sc.ln_a,
        nt,
        d,
        &bo.dn_alpha_w.unwrap().slice(w),
        &bo.dn_alpha_b.unwrap().slice(w),
        nh,
        &alpha_flat,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        true,
    )?;
    let beta_flat = match kept(5) {
        Some(b) => b,
        None => dev.alloc(nt * nh)?,
    };
    linear_fwd_bias(
        dev,
        &sc.ln_a,
        nt,
        d,
        &bo.dn_beta_w.unwrap().slice(w),
        &bo.dn_beta_b.unwrap().slice(w),
        nh,
        &beta_flat,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        true,
    )?;
    drop(ln_a_copy);
    // DeltaNet forward -> out_flat [nt*qd]
    let out_flat = dev.alloc_uninit(nt * qd)?;
    let tmp_hm = dev.alloc_uninit(nt * qd)?;
    crate::dn::dn_forward(
        dev,
        dn,
        cfg,
        &q_out,
        &k_out,
        &v_flat,
        &g_flat,
        &alpha_flat,
        &beta_flat,
        &bo.dn_o_norm.unwrap().slice(w),
        &out_flat,
        &tmp_hm,
        bf16,
    )?;
    // proj -> x_out (residual + x_in)
    let proj_out = match act {
        Some(a) => a.x1.clone(),
        None => dev.alloc_uninit(nt * d)?,
    };
    linear_fwd(
        dev,
        &out_flat,
        nt,
        qd,
        &bo.dn_proj.unwrap().slice(w),
        d,
        &proj_out,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        true,
        !fr,
    )?;
    residual_add(dev, &proj_out, x_in, nt * d, fr)?;
    // MLP: norm2(FiLM) -> swiglu -> residual
    let film_m = if loop_idx >= 0 && bo.has_film {
        let p = bo.loop_film_mlp.unwrap();
        let dd = p.len / cfg.max_loops.max(1);
        Some(w.slice(p.off + (loop_idx as usize) * dd..p.off + ((loop_idx as usize) + 1) * dd))
    } else {
        None
    };
    k_rmsnorm_fwd(
        dev,
        &sc.ln_b,
        &sc.rstd_b,
        &proj_out,
        &bo.norm2_w.slice(w),
        film_m.as_ref(),
        nt,
        d,
        cfg.rms_eps,
        if bf16 { 1 } else { 0 },
    )?;
    let u1 = act.map_or_else(|| sc.u1.clone(), |a| a.u1.clone());
    let u2 = act.map_or_else(|| sc.u2.clone(), |a| a.u2.clone());
    // ln_b feeds several projections: convert it once.
    let ln_b_copy = bf16_operand(dev, bf16, &sc.ln_b, nt * d)?;
    linear_fwd(
        dev,
        &sc.ln_b,
        nt,
        d,
        &bo.gate_w.slice(w),
        cfg.mlp_hidden,
        &u1,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        true,
        !fr,
    )?;
    linear_fwd(
        dev,
        &sc.ln_b,
        nt,
        d,
        &bo.up_w.slice(w),
        cfg.mlp_hidden,
        &u2,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        true,
        !fr,
    )?;
    drop(ln_b_copy);
    swiglu_fwd(dev, &sc.z, &u1, &u2, nt * cfg.mlp_hidden, bf16, fr)?;
    linear_fwd(
        dev,
        &sc.z,
        nt,
        cfg.mlp_hidden,
        &bo.down_w.slice(w),
        d,
        x_out,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        true,
        !fr,
    )?;
    residual_add(dev, x_out, &proj_out, nt * d, fr)?;
    // The block output must also be stored for backward recompute; the forward
    // intermediates (alpha_flat, beta_flat, v_flat, g_flat, tmp_hm) are recomputed
    // in backward, so save `out_flat`? It's recomputed too. Nothing else to keep.
    let _ = (tmp_hm, &proj_out);
    Ok(())
}

// ---------------------------------------------------------------------------
// GQA block backward. Recomputes forward into scratch, then writes grad wrt
// the block input into `dx_out` (and accumulates dW into `g`). Returns the
// gradient wrt raw v0 if this block used value residual (`dv0_add` optional).
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn gqa_block_backward(
    dev: &Device,
    cfg: &V17Config,
    bo: &V17BlockOffsets,
    w: &Buf,
    g: &Buf,
    sc: &mut V17Scratch,
    x_in: &Buf,
    dy: &Buf,
    dx_out: &Buf,
    b: usize,
    t: usize,
    bf16: bool,
    film_a: Option<&Buf>,
    film_m: Option<&Buf>,
    film_a_g: Option<&Buf>,
    film_m_g: Option<&Buf>,
    v0_in: Option<&Buf>,
    dv0_add: Option<&Buf>,
    d_vres_alpha_accum: Option<&Buf>,
    dv_raw_extra: Option<&Buf>,
    o_keep: Option<&AttnKeep>,
    act: Option<&ActKeep>,
) -> Result<()> {
    let fr = fused_round(dev, bf16);
    let flash = dev.has_flash_attn_gqa(cfg.head_dim, t, bf16);
    let nt = b * t;
    let d = cfg.dim;
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let rmode = if bf16 { 2 } else { 0 };

    // ---- recompute forward up to needed intermediates ----
    k_rmsnorm_fwd(
        dev,
        &sc.ln_a,
        &sc.rstd_a,
        x_in,
        &bo.norm1_w.slice(w),
        film_a,
        nt,
        d,
        cfg.rms_eps,
        if bf16 { 1 } else { 0 },
    )?;
    // With kept activations the projections are copied, not recomputed.
    // ln_a feeds several projections: convert it once.
    let ln_a_copy = if act.is_none() {
        bf16_operand(dev, bf16, &sc.ln_a, nt * d)?
    } else {
        None
    };
    let fused = gqa_prep_fused(dev, hd);
    let rows = b * nh * t;
    let rows_k = b * nkv * t;
    let rstd_q = sc.qk_rstd.slice(0..rows);
    let rstd_k = sc.qk_rstd.slice(rows..rows + rows_k);
    let q_norm = bo.q_norm.filter(|_| bo.has_qk_norm).map(|o| o.slice(w));
    let k_norm = bo.k_norm.filter(|_| bo.has_qk_norm).map(|o| o.slice(w));
    // RMSNorm backward needs the pre-norm input: keep the raw q/k heads.
    let q_pre_rope = dev.alloc_uninit(nt * qd)?;
    let k_pre_rope = dev.alloc_uninit(nt * kvd)?;
    let has_vres = bo.accept_value_residual && v0_in.is_some();
    let lam = if has_vres {
        let a = dev.clone_dtoh(&bo.v_res_alpha.unwrap().slice(w))?;
        1.0f32 / (1.0f32 + (-a[0]).exp())
    } else {
        0.0
    };
    if fused {
        // Each projection is prepared before the next one reuses t1.
        let q_src = match act {
            Some(a) => a.proj[0].clone(),
            None => {
                linear_fwd(
                    dev,
                    &sc.ln_a,
                    nt,
                    d,
                    &bo.q_w.unwrap().slice(w),
                    qd,
                    &sc.t1,
                    &sc.tmp_g,
                    &sc.tmp_w,
                    bf16,
                    bf16,
                    true,
                )?;
                sc.t1.clone()
            }
        };
        gqa_qk_prep(
            dev,
            &sc.q,
            None,
            Some(&q_pre_rope),
            &rstd_q,
            &q_src,
            act.is_none(),
            q_norm.as_ref(),
            cfg.rms_eps,
            rmode,
            &sc.cos,
            &sc.sin,
            bf16,
            (b, t, nh, hd, 1),
        )?;
        let k_src = match act {
            Some(a) => a.proj[1].clone(),
            None => {
                linear_fwd(
                    dev,
                    &sc.ln_a,
                    nt,
                    d,
                    &bo.k_w.unwrap().slice(w),
                    kvd,
                    &sc.t1,
                    &sc.tmp_g,
                    &sc.tmp_w,
                    bf16,
                    bf16,
                    true,
                )?;
                sc.t1.clone()
            }
        };
        gqa_qk_prep(
            dev,
            &sc.k,
            (!flash).then_some(&sc.k_exp),
            Some(&k_pre_rope),
            &rstd_k,
            &k_src,
            act.is_none(),
            k_norm.as_ref(),
            cfg.rms_eps,
            rmode,
            &sc.cos,
            &sc.sin,
            bf16,
            (b, t, nkv, hd, cfg.n_rep()),
        )?;
        let v_src = match act {
            Some(a) => a.proj[2].clone(),
            None => {
                linear_fwd(
                    dev,
                    &sc.ln_a,
                    nt,
                    d,
                    &bo.v_w.unwrap().slice(w),
                    kvd,
                    &sc.t1,
                    &sc.tmp_g,
                    &sc.tmp_w,
                    bf16,
                    bf16,
                    true,
                )?;
                sc.t1.clone()
            }
        };
        drop(ln_a_copy);
        gqa_v_prep(
            dev,
            &sc.v,
            &sc.dv_mix,
            (!flash).then_some(&sc.v_exp),
            None,
            None,
            &v_src,
            act.is_none(),
            v0_in.filter(|_| has_vres),
            lam,
            bf16,
            (b, t, nkv, hd, cfg.n_rep()),
        )?;
    } else {
        if let Some(a) = act {
            k_copy(dev, &sc.q, &a.proj[0], nt * qd)?;
        } else {
            linear_fwd(
                dev,
                &sc.ln_a,
                nt,
                d,
                &bo.q_w.unwrap().slice(w),
                qd,
                &sc.t1,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                bf16,
                true,
            )?;
            flat_to_heads(dev, &sc.q, &sc.t1, b, t, nh, hd)?;
        }
        k_copy(dev, &q_pre_rope, &sc.q, nt * qd)?;
        if bo.has_qk_norm {
            k_rmsnorm_fwd(
                dev,
                &sc.q,
                &rstd_q,
                &sc.q,
                &bo.q_norm.unwrap().slice(w),
                None,
                rows,
                hd,
                cfg.rms_eps,
                rmode,
            )?;
        }
        k_rope_fwd(dev, &sc.dq, &sc.q, &sc.cos, &sc.sin, b, t, nh, hd, bf16)?;
        k_copy(dev, &sc.q, &sc.dq, nt * qd)?;
        if let Some(a) = act {
            k_copy(dev, &sc.k, &a.proj[1], nt * kvd)?;
        } else {
            linear_fwd(
                dev,
                &sc.ln_a,
                nt,
                d,
                &bo.k_w.unwrap().slice(w),
                kvd,
                &sc.t1,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                bf16,
                true,
            )?;
            flat_to_heads(dev, &sc.k, &sc.t1, b, t, nkv, hd)?;
        }
        k_copy(dev, &k_pre_rope, &sc.k, nt * kvd)?;
        if bo.has_qk_norm {
            k_rmsnorm_fwd(
                dev,
                &sc.k,
                &rstd_k,
                &sc.k,
                &bo.k_norm.unwrap().slice(w),
                None,
                rows_k,
                hd,
                cfg.rms_eps,
                rmode,
            )?;
        }
        k_rope_fwd(
            dev, &sc.dk_exp, &sc.k, &sc.cos, &sc.sin, b, t, nkv, hd, bf16,
        )?;
        k_copy(dev, &sc.k, &sc.dk_exp, nt * kvd)?; // sc.k now post-rope
        if let Some(a) = act {
            k_copy(dev, &sc.v, &a.proj[2], nt * kvd)?;
        } else {
            linear_fwd(
                dev,
                &sc.ln_a,
                nt,
                d,
                &bo.v_w.unwrap().slice(w),
                kvd,
                &sc.t1,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                bf16,
                true,
            )?;
            flat_to_heads(dev, &sc.v, &sc.t1, b, t, nkv, hd)?; // raw v (pre-mix)
        }
        drop(ln_a_copy);
        if has_vres {
            k_vres_mix_fwd_kernel(
                dev,
                &sc.dv_mix,
                &sc.v,
                v0_in.unwrap(),
                lam,
                true,
                bf16,
                nt * kvd,
            )?;
        } else {
            k_copy(dev, &sc.dv_mix, &sc.v, nt * kvd)?;
        }
        if !flash {
            expand_kv_hm(dev, &sc.k_exp, &sc.k, b, t, nkv, nh, hd, cfg.n_rep())?;
            expand_kv_hm(dev, &sc.v_exp, &sc.dv_mix, b, t, nkv, nh, hd, cfg.n_rep())?;
        }
    }
    // The attention output (and lse for FlashAttention), kept by the forward or recomputed.
    let (o_flat, lse_buf) = if flash {
        match o_keep {
            Some(AttnKeep {
                o_flat,
                lse: Some(lse),
            }) => (o_flat.clone(), Some(lse.clone())),
            _ => {
                dev.flash_attn_gqa_fwd(
                    &sc.q, &sc.k, &sc.dv_mix, &sc.o_flat, &sc.lse, b, t, nh, nkv, hd,
                )?;
                (sc.o_flat.clone(), Some(sc.lse.clone()))
            }
        }
    } else {
        let o_flat = match o_keep {
            Some(k) => k.o_flat.clone(),
            None => {
                attention_forward(
                    dev, &sc.q, &sc.k_exp, &sc.v_exp, &sc.o, &sc.scores, b, t, nh, hd, bf16,
                )?;
                heads_to_flat(dev, &sc.o_flat, &sc.o, b, t, nh, hd, bf16)?;
                sc.o_flat.clone()
            }
        };
        (o_flat, None)
    };

    // ---- MLP backward ----
    let x1 = match act {
        Some(a) => a.x1.clone(),
        None => {
            // recompute x1 = x_in + o_proj(attn)
            linear_fwd(
                dev,
                &o_flat,
                nt,
                qd,
                &bo.o_w.unwrap().slice(w),
                d,
                &sc.x1,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                true,
                !fr,
            )?;
            residual_add(dev, &sc.x1, x_in, nt * d, fr)?;
            sc.x1.clone()
        }
    };
    k_rmsnorm_fwd(
        dev,
        &sc.ln_b,
        &sc.rstd_b,
        &x1,
        &bo.norm2_w.slice(w),
        film_m,
        nt,
        d,
        cfg.rms_eps,
        if bf16 { 1 } else { 0 },
    )?;
    let (u1, u2) = match act {
        Some(a) => (a.u1.clone(), a.u2.clone()),
        None => {
            // ln_b feeds several projections: convert it once.
            let ln_b_copy = bf16_operand(dev, bf16, &sc.ln_b, nt * d)?;
            linear_fwd(
                dev,
                &sc.ln_b,
                nt,
                d,
                &bo.gate_w.slice(w),
                cfg.mlp_hidden,
                &sc.u1,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                bf16,
                !fr,
            )?;
            linear_fwd(
                dev,
                &sc.ln_b,
                nt,
                d,
                &bo.up_w.slice(w),
                cfg.mlp_hidden,
                &sc.u2,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                bf16,
                !fr,
            )?;
            drop(ln_b_copy);
            (sc.u1.clone(), sc.u2.clone())
        }
    };
    swiglu_fwd(dev, &sc.z, &u1, &u2, nt * cfg.mlp_hidden, bf16, fr)?;
    // dW_down and dZ
    // dZ overwrites z in place: linear_bwd reads x for dW before writing dx.
    linear_bwd(
        dev,
        dy,
        nt,
        &sc.z,
        cfg.mlp_hidden,
        &bo.down_w.slice(w),
        d,
        &bo.down_w.slice(g),
        &sc.z,
        false,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        true,
        true,
    )?;
    swiglu_bwd(dev, &u1, &u2, &sc.z, nt * cfg.mlp_hidden, bf16, fr, false)?;
    // gate/up backward accumulate dx into sc.dx2
    k_zero(dev, &sc.dx2, nt * d)?;
    let ln_b_copy = bf16_operand(dev, bf16, &sc.ln_b, nt * d)?;
    linear_bwd(
        dev,
        &u1,
        nt,
        &sc.ln_b,
        d,
        &bo.gate_w.slice(w),
        cfg.mlp_hidden,
        &bo.gate_w.slice(g),
        &sc.dx2,
        true,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        true,
        true,
    )?;
    linear_bwd(
        dev,
        &u2,
        nt,
        &sc.ln_b,
        d,
        &bo.up_w.slice(w),
        cfg.mlp_hidden,
        &bo.up_w.slice(g),
        &sc.dx2,
        true,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        true,
        true,
    )?;
    drop(ln_b_copy);
    // norm2 backward params + dx -> add dy to form grad wrt x1. It is built
    // in dx_out, which this block writes only at the end, by accumulating
    // the norm1 gradient onto it.
    k_rmsnorm_bwd_dx(
        dev,
        dx_out,
        &sc.dx2,
        &x1,
        &sc.rstd_b,
        &bo.norm2_w.slice(w),
        film_m,
        nt,
        d,
        false,
        false,
    )?;
    // norm2 weight + film grad
    let d_fm = if film_m.is_some() {
        Some(dev.alloc(d)?)
    } else {
        None
    };
    k_rmsnorm_bwd_w(
        dev,
        &bo.norm2_w.slice(g),
        d_fm.as_ref(),
        &sc.dx2,
        &x1,
        &sc.rstd_b,
        &bo.norm2_w.slice(w),
        film_m,
        nt,
        d,
    )?;
    if let (Some(dfm), Some(gm)) = (d_fm.as_ref(), film_m_g) {
        k_add_inplace(dev, gm, dfm, d)?;
    }
    // grad wrt x1 = dx1 + dy, in fp32 (dy is already bf16-valued in bf16 mode).
    let grad_x1 = dx_out.clone();
    k_add_inplace(dev, &grad_x1, dy, nt * d)?;

    // ---- o_proj backward ----
    let d_o_flat = dev.alloc_uninit(nt * qd)?;
    linear_bwd(
        dev,
        &grad_x1,
        nt,
        &o_flat,
        qd,
        &bo.o_w.unwrap().slice(w),
        d,
        &bo.o_w.unwrap().slice(g),
        &d_o_flat,
        false,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        false,
        true,
    )?;
    // ---- attention backward ----
    let dq_out = dev.alloc_uninit(nt * qd)?;
    let dk_red = dev.alloc_uninit(nt * kvd)?;
    let dv_red = dev.alloc_uninit(nt * kvd)?;
    if flash {
        dev.flash_attn_gqa_bwd(
            &sc.q,
            &sc.k,
            &sc.dv_mix,
            &o_flat,
            lse_buf.as_ref().unwrap(),
            &d_o_flat,
            &dq_out,
            &dk_red,
            &dv_red,
            b,
            t,
            nh,
            nkv,
            hd,
        )?;
    } else {
        // convert d_o_flat [nt, nh*hd] -> head-major o gradient
        let d_o = dev.alloc_uninit(nt * qd)?;
        flat_to_heads(dev, &d_o, &d_o_flat, b, t, nh, hd)?;
        let dk_exp = dev.alloc_uninit(nt * qd)?;
        let dv_exp = dev.alloc_uninit(nt * qd)?;
        attention_backward(
            dev, &sc.q, &sc.k_exp, &sc.v_exp, &d_o, &dq_out, &dk_exp, &dv_exp, &sc.scores, &sc.dp,
            b, t, nh, hd, bf16,
        )?;
        // dk_exp/dv_exp are [B, nh*T, hd] head-major for all query heads; reduce to kv heads.
        k_reduce_heads_hm(dev, &dk_red, &dk_exp, b, t, nkv, nh, hd, cfg.n_rep(), bf16)?;
        k_reduce_heads_hm(dev, &dv_red, &dv_exp, b, t, nkv, nh, hd, cfg.n_rep(), bf16)?;
    }

    // ---- q: inverse RoPE -> qk-norm backward -> q_proj ----
    let dq_hm = dev.alloc_uninit(nt * qd)?;
    // k_rope_interleaved_bwd_flat expects [B,H,T,Dh] layout; our buffers are head-major [B,H,T,Dh]
    // in row index (b*H+h)*T+t. Same memory layout! Use directly.
    k_rope_bwd(dev, &dq_hm, &dq_out, &sc.cos, &sc.sin, b, t, nh, hd, bf16)?;
    let dq_pre = dev.alloc_uninit(nt * qd)?;
    if bo.has_qk_norm {
        k_rmsnorm_bwd_dx(
            dev,
            &dq_pre,
            &dq_hm,
            &q_pre_rope,
            &rstd_q,
            &bo.q_norm.unwrap().slice(w),
            None,
            rows,
            hd,
            false,
            false,
        )?;
        k_rmsnorm_bwd_w(
            dev,
            &bo.q_norm.unwrap().slice(g),
            None,
            &dq_hm,
            &q_pre_rope,
            &rstd_q,
            &bo.q_norm.unwrap().slice(w),
            None,
            rows,
            hd,
        )?;
    } else {
        k_copy(dev, &dq_pre, &dq_hm, nt * qd)?;
    }
    // ---- k: inverse RoPE -> k-norm backward -> k_proj ----
    let dk_hm = dev.alloc_uninit(nt * kvd)?;
    k_rope_bwd(dev, &dk_hm, &dk_red, &sc.cos, &sc.sin, b, t, nkv, hd, bf16)?;
    let dk_pre = dev.alloc_uninit(nt * kvd)?;
    if bo.has_qk_norm {
        k_rmsnorm_bwd_dx(
            dev,
            &dk_pre,
            &dk_hm,
            &k_pre_rope,
            &rstd_k,
            &bo.k_norm.unwrap().slice(w),
            None,
            rows_k,
            hd,
            false,
            false,
        )?;
        k_rmsnorm_bwd_w(
            dev,
            &bo.k_norm.unwrap().slice(g),
            None,
            &dk_hm,
            &k_pre_rope,
            &rstd_k,
            &bo.k_norm.unwrap().slice(w),
            None,
            rows_k,
            hd,
        )?;
    } else {
        k_copy(dev, &dk_pre, &dk_hm, nt * kvd)?;
    }
    // ---- v: from dv_mix -> value residual -> raw v ----
    // dv_red is grad wrt mixed v (head-major [B,nkv,T,hd]).
    let dv_mix_grad = dv_red; // already [B,nkv,T,hd]
    let (dv_raw, dv0_out_opt) = if has_vres {
        let dvr = dev.alloc(nt * kvd)?;
        let dv0l = dev.alloc(nt * kvd)?;
        k_zero(dev, &dv0l, nt * kvd)?;
        let dalpha = if let Some(a) = d_vres_alpha_accum {
            a
        } else {
            &sc.norm_val
        };
        if d_vres_alpha_accum.is_none() {
            k_zero(dev, &sc.norm_val, 1)?;
        }
        // Draw = (1-lam)*g ; Dv0 = lam*g ; dalpha_accum += sig*(1-sig)*sum(g*(v0 - v_raw))
        // Need v_raw = sc.v (raw) and v0_in.
        dev.launch(
            "k_vres_mix_bwd",
            (grid_for(nt * kvd), 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(&dvr),
                Arg::buf(&dv0l),
                Arg::buf(dalpha),
                Arg::buf(&dv_mix_grad),
                Arg::buf(&sc.v),
                Arg::buf(v0_in.unwrap()),
                Arg::F32(lam),
                i32a(1),
                i32a(bf16 as i32),
                Arg::I64((nt * kvd) as i64),
            ],
        )?;
        if let Some(dv0a) = dv0_add {
            k_add_inplace(dev, dv0a, &dv0l, nt * kvd)?;
        }
        if d_vres_alpha_accum.is_none() {
            // need to store dalpha somewhere when not supplied: ignore (shouldn't happen)
            let _ = &sc.norm_val;
        }
        (dvr, Some(dv0l))
    } else {
        (dv_mix_grad.clone(), None)
    };
    let _ = dv0_out_opt;
    // Entry block 0 produces v0 (its raw v): every consumer's dv0 lands here.
    if let Some(extra) = dv_raw_extra {
        k_add_inplace(dev, &dv_raw, extra, nt * kvd)?;
    }

    // ---- q/k/v projections backward from pre-norm head-major gradients ----
    // Convert dq_pre [B,nh,T,hd] -> flat [nt, qd]
    let dq_buf = dev.alloc_uninit(nt * qd)?;
    let dk_buf = dev.alloc(nt * kvd)?;
    let dv_buf = dev.alloc(nt * kvd)?;
    heads_to_flat(dev, &dq_buf, &dq_pre, b, t, nh, hd, false)?;
    heads_to_flat(dev, &dk_buf, &dk_pre, b, t, nkv, hd, false)?;
    heads_to_flat(dev, &dv_buf, &dv_raw, b, t, nkv, hd, false)?;
    // accumulate d(ln_a) over three projections into sc.dx (nt, d)
    k_zero(dev, &sc.dx, nt * d)?;
    let ln_a_copy = bf16_operand(dev, bf16, &sc.ln_a, nt * d)?;
    linear_bwd(
        dev,
        &dq_buf,
        nt,
        &sc.ln_a,
        d,
        &bo.q_w.unwrap().slice(w),
        qd,
        &bo.q_w.unwrap().slice(g),
        &sc.dx,
        true,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        false,
        true,
    )?;
    linear_bwd(
        dev,
        &dk_buf,
        nt,
        &sc.ln_a,
        d,
        &bo.k_w.unwrap().slice(w),
        kvd,
        &bo.k_w.unwrap().slice(g),
        &sc.dx,
        true,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        false,
        true,
    )?;
    linear_bwd(
        dev,
        &dv_buf,
        nt,
        &sc.ln_a,
        d,
        &bo.v_w.unwrap().slice(w),
        kvd,
        &bo.v_w.unwrap().slice(g),
        &sc.dx,
        true,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        false,
        true,
    )?;
    drop(ln_a_copy);
    // norm1 backward params and dx, then add grad_x1 (residual)
    let d_fa = if film_a.is_some() {
        Some(dev.alloc(d)?)
    } else {
        None
    };
    k_rmsnorm_bwd_w(
        dev,
        &bo.norm1_w.slice(g),
        d_fa.as_ref(),
        &sc.dx,
        x_in,
        &sc.rstd_a,
        &bo.norm1_w.slice(w),
        film_a,
        nt,
        d,
    )?;
    if let (Some(dfa), Some(ga)) = (d_fa.as_ref(), film_a_g) {
        k_add_inplace(dev, ga, dfa, d)?;
    }
    // dx_out holds grad_x1: add the norm1 gradient onto it.
    k_rmsnorm_bwd_dx(
        dev,
        dx_out,
        &sc.dx,
        x_in,
        &sc.rstd_a,
        &bo.norm1_w.slice(w),
        film_a,
        nt,
        d,
        true,
        false,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// DeltaNet block backward
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn deltanet_block_backward(
    dev: &Device,
    cfg: &V17Config,
    bo: &V17BlockOffsets,
    w: &Buf,
    g: &Buf,
    sc: &mut V17Scratch,
    dn: &mut crate::dn::DnScratch,
    x_in: &Buf,
    dy: &Buf,
    dx_out: &Buf,
    b: usize,
    t: usize,
    bf16: bool,
    _loop_idx: i32,
    film_a: Option<&Buf>,
    film_m: Option<&Buf>,
    film_a_g: Option<&Buf>,
    film_m_g: Option<&Buf>,
    act: Option<&ActKeep>,
) -> Result<()> {
    let fr = fused_round(dev, bf16);
    let nt = b * t;
    let d = cfg.dim;
    let qd = cfg.q_dim();
    let nh = cfg.n_heads;
    let mlp = cfg.mlp_hidden;
    let rmode = if bf16 { 1 } else { 0 };
    if qd != d {
        bail!("DeltaNet inner dim != dim not supported");
    }

    // ---- recompute forward ----
    k_rmsnorm_fwd(
        dev,
        &sc.ln_a,
        &sc.rstd_a,
        x_in,
        &bo.norm1_w.slice(w),
        film_a,
        nt,
        d,
        cfg.rms_eps,
        rmode,
    )?;
    // With kept activations the projections are not recomputed.
    let (q_flat, k_flat, v_flat, g_flat, alpha_flat, beta_flat) = match act {
        Some(a) => (
            a.proj[0].clone(),
            a.proj[1].clone(),
            a.proj[2].clone(),
            a.proj[3].clone(),
            a.proj[4].clone(),
            a.proj[5].clone(),
        ),
        None => {
            // ln_a feeds several projections: convert it once.
            let ln_a_copy = bf16_operand(dev, bf16, &sc.ln_a, nt * d)?;
            let q_flat = dev.alloc_uninit(nt * qd)?;
            let k_flat = dev.alloc_uninit(nt * qd)?;
            let v_flat = dev.alloc_uninit(nt * qd)?;
            let g_flat = dev.alloc_uninit(nt * qd)?;
            let alpha_flat = dev.alloc(nt * nh)?;
            let beta_flat = dev.alloc(nt * nh)?;
            linear_fwd(
                dev,
                &sc.ln_a,
                nt,
                d,
                &bo.dn_q.unwrap().slice(w),
                qd,
                &q_flat,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                bf16,
                true,
            )?;
            linear_fwd(
                dev,
                &sc.ln_a,
                nt,
                d,
                &bo.dn_k.unwrap().slice(w),
                qd,
                &k_flat,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                bf16,
                true,
            )?;
            linear_fwd(
                dev,
                &sc.ln_a,
                nt,
                d,
                &bo.dn_v.unwrap().slice(w),
                qd,
                &v_flat,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                bf16,
                true,
            )?;
            linear_fwd(
                dev,
                &sc.ln_a,
                nt,
                d,
                &bo.dn_g.unwrap().slice(w),
                qd,
                &g_flat,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                bf16,
                true,
            )?;
            linear_fwd_bias(
                dev,
                &sc.ln_a,
                nt,
                d,
                &bo.dn_alpha_w.unwrap().slice(w),
                &bo.dn_alpha_b.unwrap().slice(w),
                nh,
                &alpha_flat,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                bf16,
            )?;
            linear_fwd_bias(
                dev,
                &sc.ln_a,
                nt,
                d,
                &bo.dn_beta_w.unwrap().slice(w),
                &bo.dn_beta_b.unwrap().slice(w),
                nh,
                &beta_flat,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                bf16,
            )?;
            drop(ln_a_copy);
            (q_flat, k_flat, v_flat, g_flat, alpha_flat, beta_flat)
        }
    };
    let out_flat = dev.alloc_uninit(nt * qd)?;
    let tmp_hm = dev.alloc_uninit(nt * qd)?;
    crate::dn::dn_forward(
        dev,
        dn,
        cfg,
        &q_flat,
        &k_flat,
        &v_flat,
        &g_flat,
        &alpha_flat,
        &beta_flat,
        &bo.dn_o_norm.unwrap().slice(w),
        &out_flat,
        &tmp_hm,
        bf16,
    )?;
    let proj_out = match act {
        Some(a) => a.x1.clone(),
        None => {
            // recompute proj residual and x1 = x_in + proj(out_flat)
            let proj_out = dev.alloc_uninit(nt * d)?;
            linear_fwd(
                dev,
                &out_flat,
                nt,
                qd,
                &bo.dn_proj.unwrap().slice(w),
                d,
                &proj_out,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                true,
                !fr,
            )?;
            residual_add(dev, &proj_out, x_in, nt * d, fr)?; // proj_out now x1
            proj_out
        }
    };

    // ---- MLP backward ----
    k_rmsnorm_fwd(
        dev,
        &sc.ln_b,
        &sc.rstd_b,
        &proj_out,
        &bo.norm2_w.slice(w),
        film_m,
        nt,
        d,
        cfg.rms_eps,
        rmode,
    )?;
    let (u1, u2) = match act {
        Some(a) => (a.u1.clone(), a.u2.clone()),
        None => {
            // ln_b feeds several projections: convert it once.
            let ln_b_copy = bf16_operand(dev, bf16, &sc.ln_b, nt * d)?;
            linear_fwd(
                dev,
                &sc.ln_b,
                nt,
                d,
                &bo.gate_w.slice(w),
                mlp,
                &sc.u1,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                bf16,
                !fr,
            )?;
            linear_fwd(
                dev,
                &sc.ln_b,
                nt,
                d,
                &bo.up_w.slice(w),
                mlp,
                &sc.u2,
                &sc.tmp_g,
                &sc.tmp_w,
                bf16,
                bf16,
                !fr,
            )?;
            drop(ln_b_copy);
            (sc.u1.clone(), sc.u2.clone())
        }
    };
    swiglu_fwd(dev, &sc.z, &u1, &u2, nt * mlp, bf16, fr)?;
    // dZ overwrites z in place: linear_bwd reads x for dW before writing dx.
    linear_bwd(
        dev,
        dy,
        nt,
        &sc.z,
        mlp,
        &bo.down_w.slice(w),
        d,
        &bo.down_w.slice(g),
        &sc.z,
        false,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        true,
        true,
    )?;
    swiglu_bwd(dev, &u1, &u2, &sc.z, nt * mlp, bf16, fr, false)?;
    k_zero(dev, &sc.dx2, nt * d)?;
    let ln_b_copy = bf16_operand(dev, bf16, &sc.ln_b, nt * d)?;
    linear_bwd(
        dev,
        &u1,
        nt,
        &sc.ln_b,
        d,
        &bo.gate_w.slice(w),
        mlp,
        &bo.gate_w.slice(g),
        &sc.dx2,
        true,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        true,
        true,
    )?;
    linear_bwd(
        dev,
        &u2,
        nt,
        &sc.ln_b,
        d,
        &bo.up_w.slice(w),
        mlp,
        &bo.up_w.slice(g),
        &sc.dx2,
        true,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        true,
        true,
    )?;
    drop(ln_b_copy);
    // grad wrt x1 is built in dx_out, as in the GQA block.
    k_rmsnorm_bwd_dx(
        dev,
        dx_out,
        &sc.dx2,
        &proj_out,
        &sc.rstd_b,
        &bo.norm2_w.slice(w),
        film_m,
        nt,
        d,
        false,
        false,
    )?;
    let d_fm = if film_m.is_some() {
        Some(dev.alloc(d)?)
    } else {
        None
    };
    k_rmsnorm_bwd_w(
        dev,
        &bo.norm2_w.slice(g),
        d_fm.as_ref(),
        &sc.dx2,
        &proj_out,
        &sc.rstd_b,
        &bo.norm2_w.slice(w),
        film_m,
        nt,
        d,
    )?;
    if let (Some(dfm), Some(gm)) = (d_fm.as_ref(), film_m_g) {
        k_add_inplace(dev, gm, dfm, d)?;
    }
    let grad_x1 = dx_out.clone();
    k_add_inplace(dev, &grad_x1, dy, nt * d)?;

    // ---- DeltaNet proj backward ----
    let d_out_flat = dev.alloc_uninit(nt * qd)?;
    linear_bwd(
        dev,
        &grad_x1,
        nt,
        &out_flat,
        qd,
        &bo.dn_proj.unwrap().slice(w),
        d,
        &bo.dn_proj.unwrap().slice(g),
        &d_out_flat,
        false,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        false,
        true,
    )?;
    // ---- DeltaNet internals backward ----
    let dq_flat = dev.alloc_uninit(nt * qd)?;
    let dk_flat = dev.alloc_uninit(nt * qd)?;
    let dv_flat = dev.alloc_uninit(nt * qd)?;
    let dg_flat = dev.alloc_uninit(nt * qd)?;
    let dalpha = dev.alloc(nt * nh)?;
    let dbeta = dev.alloc(nt * nh)?;
    let d_onorm = dev.alloc(cfg.head_dim)?;
    k_zero(dev, &d_onorm, cfg.head_dim)?;
    crate::dn::dn_backward(
        dev,
        dn,
        cfg,
        &d_out_flat,
        &bo.dn_o_norm.unwrap().slice(w),
        &dq_flat,
        &dk_flat,
        &dv_flat,
        &dg_flat,
        &dalpha,
        &dbeta,
        &d_onorm,
        bf16,
    )?;
    k_add_inplace(dev, &bo.dn_o_norm.unwrap().slice(g), &d_onorm, cfg.head_dim)?;

    // ---- projection linears backward accumulate into sc.dx (d ln_a) ----
    k_zero(dev, &sc.dx, nt * d)?;
    let ln_a_copy = bf16_operand(dev, bf16, &sc.ln_a, nt * d)?;
    linear_bwd(
        dev,
        &dq_flat,
        nt,
        &sc.ln_a,
        d,
        &bo.dn_q.unwrap().slice(w),
        qd,
        &bo.dn_q.unwrap().slice(g),
        &sc.dx,
        true,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        false,
        true,
    )?;
    linear_bwd(
        dev,
        &dk_flat,
        nt,
        &sc.ln_a,
        d,
        &bo.dn_k.unwrap().slice(w),
        qd,
        &bo.dn_k.unwrap().slice(g),
        &sc.dx,
        true,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        false,
        true,
    )?;
    linear_bwd(
        dev,
        &dv_flat,
        nt,
        &sc.ln_a,
        d,
        &bo.dn_v.unwrap().slice(w),
        qd,
        &bo.dn_v.unwrap().slice(g),
        &sc.dx,
        true,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        false,
        true,
    )?;
    linear_bwd(
        dev,
        &dg_flat,
        nt,
        &sc.ln_a,
        d,
        &bo.dn_g.unwrap().slice(w),
        qd,
        &bo.dn_g.unwrap().slice(g),
        &sc.dx,
        true,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        false,
        true,
    )?;
    linear_bwd_bias(
        dev,
        &dalpha,
        nt,
        &sc.ln_a,
        d,
        &bo.dn_alpha_w.unwrap().slice(w),
        nh,
        &bo.dn_alpha_w.unwrap().slice(g),
        &bo.dn_alpha_b.unwrap().slice(g),
        &sc.dx,
        true,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        true,
    )?;
    linear_bwd_bias(
        dev,
        &dbeta,
        nt,
        &sc.ln_a,
        d,
        &bo.dn_beta_w.unwrap().slice(w),
        nh,
        &bo.dn_beta_w.unwrap().slice(g),
        &bo.dn_beta_b.unwrap().slice(g),
        &sc.dx,
        true,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        true,
    )?;
    drop(ln_a_copy);
    // norm1 backward params + dx, plus residual grad_x1
    let d_fa = if film_a.is_some() {
        Some(dev.alloc(d)?)
    } else {
        None
    };
    k_rmsnorm_bwd_w(
        dev,
        &bo.norm1_w.slice(g),
        d_fa.as_ref(),
        &sc.dx,
        x_in,
        &sc.rstd_a,
        &bo.norm1_w.slice(w),
        film_a,
        nt,
        d,
    )?;
    if let (Some(dfa), Some(ga)) = (d_fa.as_ref(), film_a_g) {
        k_add_inplace(dev, ga, dfa, d)?;
    }
    // dx_out holds grad_x1: add the norm1 gradient onto it.
    k_rmsnorm_bwd_dx(
        dev,
        dx_out,
        &sc.dx,
        x_in,
        &sc.rstd_a,
        &bo.norm1_w.slice(w),
        film_a,
        nt,
        d,
        true,
        false,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Head loss (CE + z-loss) and MTP head, forward + backward
// ---------------------------------------------------------------------------

/// Chunked cross-entropy + z-loss over `h` ([nt, D], fp32) against `y` (length
/// nt, `-100` or negative = pad). Computes loss scaled by `scale_global`
/// (= ls / valid_count for main; = mtp_weight * ls / valid_count for MTP),
/// accumulates `dWte` into `g_wte`, and writes `dh` into `dxe` (rounded per
/// chunk in bf16 mode before accumulation). Returns weighted loss.
#[allow(clippy::too_many_arguments)]
fn head_forward_backward(
    dev: &Device,
    cfg: &V17Config,
    wte: &Buf,
    g_wte: &Buf,
    sc: &mut V17Scratch,
    h: &Buf,
    y_host: &[i32],
    nt: usize,
    ls_scale: f32,
    z_weight: f32,
    dxe: &Buf,
    dxe_accum: bool,
    bf16: bool,
) -> Result<f32> {
    let d = cfg.dim;
    let vocab = cfg.vocab;
    let valid_count: usize = y_host.iter().filter(|&&v| v >= 0).count();
    if valid_count == 0 {
        return Ok(0.0);
    }
    let scale = ls_scale / valid_count as f32;
    let chunk_tok = cfg.chunked_ce_tokens.max(32);
    let wte_is_embed = cfg.weight_tying;
    let _ = wte_is_embed;
    k_zero(dev, &sc.loss_val, 2)?;
    let max_rows = chunk_tok.min(nt);
    let nc = nt.div_ceil(chunk_tok);
    let mut y_chunk_host = vec![0i32; max_rows];
    // Contiguous chunked-K BMM + fused online-softmax CE/Z-loss head (Metal fp32):
    // stores logits as [S, rows, KS] (KS=4096) instead of strided [rows, V] so
    // dX and dW read contiguous 4096-col slices with one batched GEMM each.
    const BMM_KS: usize = 4096;
    let use_bmm_head = !bf16
        && vocab >= BMM_KS
        && vocab.is_multiple_of(BMM_KS)
        && dev.has_kernel("k_bmm_ce_z_grad")
        && dev.has_kernel("k_sum_batch_f4");
    let bmm_s = vocab / BMM_KS;
    let dx_part_buf = if use_bmm_head {
        Some(dev.alloc_uninit(bmm_s * max_rows * d)?)
    } else {
        None
    };
    for ci in 0..nc {
        let start = ci * chunk_tok;
        let rows = chunk_tok.min(nt - start);
        // pack hidden rows into x_chunk
        let xv = sc.x_chunk.slice(0..rows * d);
        dev.launch(
            "k_pack_rows",
            (rows as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(&xv),
                Arg::buf(h),
                i32a(1),
                i32a(nt as i32),
                i32a(d as i32),
                i32a(start as i32),
                i32a(rows as i32),
            ],
        )?;
        y_chunk_host[..rows].copy_from_slice(&y_host[start..start + rows]);
        let yv = sc.y_chunk.slice(0..rows);
        dev.memcpy_htod_i32(&y_chunk_host[..rows], &yv)?;
        let logv_full = sc.logits.slice(0..rows * vocab);
        if use_bmm_head {
            // logits3[S, rows, KS] = xv[rows, D] @ wte[S, KS, D]^T
            dev.bgemm_ld(
                bmm_s,
                false,
                true,
                rows,
                BMM_KS,
                d,
                1.0,
                &xv,
                d,
                0,
                wte,
                d,
                BMM_KS * d,
                0.0,
                &logv_full,
                BMM_KS,
                rows * BMM_KS,
            )?;
            dev.launch(
                "k_bmm_ce_z_grad",
                (rows as u32, 1, 1),
                (256, 1, 1),
                &[
                    Arg::buf(&logv_full),
                    Arg::buf(&yv),
                    i32a(rows as i32),
                    i32a(bmm_s as i32),
                    i32a(BMM_KS as i32),
                    Arg::F32(scale),
                    Arg::F32(z_weight),
                    Arg::buf(&sc.loss_val.slice(0..1)),
                    Arg::buf(&sc.loss_val.slice(1..2)),
                ],
            )?;
            let dxv = sc.dx_chunk.slice(0..rows * d);
            let dxp = dx_part_buf.as_ref().unwrap().slice(0..bmm_s * rows * d);
            // dx_part[S, rows, D] = grad3[S, rows, KS] @ wte[S, KS, D]
            dev.bgemm_ld(
                bmm_s,
                false,
                false,
                rows,
                d,
                BMM_KS,
                1.0,
                &logv_full,
                BMM_KS,
                rows * BMM_KS,
                wte,
                d,
                BMM_KS * d,
                0.0,
                &dxp,
                d,
                rows * d,
            )?;
            let rd = rows * d;
            dev.launch(
                "k_sum_batch_f4",
                (grid_for(rd.div_ceil(4)), 1, 1),
                (256, 1, 1),
                &[
                    Arg::buf(&dxv),
                    Arg::buf(&dxp),
                    i32a(bmm_s as i32),
                    Arg::I64(rd as i64),
                ],
            )?;
            dev.launch(
                "k_unpack_rows",
                (rows as u32, 1, 1),
                (256, 1, 1),
                &[
                    Arg::buf(dxe),
                    Arg::buf(&dxv),
                    i32a(1),
                    i32a(nt as i32),
                    i32a(d as i32),
                    i32a(start as i32),
                    i32a(rows as i32),
                ],
            )?;
            // g_wte[S, KS, D] += grad3[S, rows, KS]^T @ xv[rows, D]
            dev.bgemm_ld(
                bmm_s,
                true,
                false,
                BMM_KS,
                d,
                rows,
                1.0,
                &logv_full,
                BMM_KS,
                rows * BMM_KS,
                &xv,
                d,
                0,
                1.0,
                g_wte,
                d,
                BMM_KS * d,
            )?;
            continue;
        }
        // Native bf16 GEMM: operands are rounded while being packed.
        let native = bf16 && dev.native_bf16_gemm();
        // The chunk's hidden rows feed 2 GEMMs per vocab slice: convert once.
        let _x_copy = bf16_operand(dev, bf16, &xv, rows * d)?;
        let xr = if bf16 && !native {
            let xr = sc.tmp_x.slice(0..rows * d);
            k_copy_round(dev, &xr, &xv, rows * d)?;
            xr
        } else {
            xv.clone()
        };
        // logits = x @ wte^T, vocab chunked
        let vch = 8192usize.min(vocab);
        let mut v0 = 0usize;
        while v0 < vocab {
            let vlen = vch.min(vocab - v0);
            let wr = if bf16 && !native {
                let wr = sc.tmp_w.slice(0..vlen * d);
                k_copy_round(dev, &wr, &wte.slice(v0 * d..(v0 + vlen) * d), vlen * d)?;
                wr
            } else {
                wte.slice(v0 * d..(v0 + vlen) * d)
            };
            let c_slice = sc.logits.slice(v0..(rows - 1) * vocab + v0 + vlen);
            dev.gemm_ld_as(
                native, false, true, rows, vlen, d, 1.0, &xr, d, &wr, d, 0.0, &c_slice, vocab,
            )?;
            v0 += vlen;
        }
        dev.launch(
            "k_ce_z_grad",
            (rows as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(&logv_full),
                Arg::buf(&yv),
                i32a(rows as i32),
                i32a(vocab as i32),
                Arg::F32(scale),
                Arg::F32(z_weight),
                Arg::buf(&sc.loss_val.slice(0..1)),
                Arg::buf(&sc.loss_val.slice(1..2)),
                i32a(bf16 as i32),
            ],
        )?;
        // The logits gradient feeds 2 GEMMs per vocab slice, each reading a
        // strided slice of it: convert the whole of it once.
        let _g_copy = bf16_operand(dev, bf16, &logv_full, rows * vocab)?;
        // dX = grad @ wte (fp32 accumulate over vocab slices), rounded once before adding to dxe
        let dxv = sc.dx_chunk.slice(0..rows * d);
        k_zero(dev, &dxv, rows * d)?;
        let mut v0 = 0usize;
        while v0 < vocab {
            let vlen = vch.min(vocab - v0);
            let wr = if bf16 && !native {
                let wr = sc.tmp_w.slice(0..vlen * d);
                k_copy_round(dev, &wr, &wte.slice(v0 * d..(v0 + vlen) * d), vlen * d)?;
                wr
            } else {
                wte.slice(v0 * d..(v0 + vlen) * d)
            };
            let g_slice = sc.logits.slice(v0..(rows - 1) * vocab + v0 + vlen);
            dev.gemm_ld_as(
                native, false, false, rows, d, vlen, 1.0, &g_slice, vocab, &wr, d, 1.0, &dxv, d,
            )?;
            v0 += vlen;
        }
        if bf16 {
            k_round(dev, &dxv, rows * d)?;
        }
        // scatter dX into dxe rows [start..start+rows] (accumulate? chunk rows unique, so copy/add)
        dev.launch(
            "k_unpack_rows",
            (rows as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(dxe),
                Arg::buf(&dxv),
                i32a(1),
                i32a(nt as i32),
                i32a(d as i32),
                i32a(start as i32),
                i32a(rows as i32),
            ],
        )?;
        if dxe_accum {
            // unpack_rows overwrote rows; but since each chunk has distinct rows,
            // overwrite is equivalent to accumulate into a zero buffer.
        }
        // dWte chunked: chunk grads [vlen, d] = grad^T @ x -> add rounded to g_wte
        let mut v0 = 0usize;
        while v0 < vocab {
            let vlen = vch.min(vocab - v0);
            let g_slice = sc.logits.slice(v0..(rows - 1) * vocab + v0 + vlen);
            let gw_s = g_wte.slice(v0 * d..(v0 + vlen) * d);
            if bf16 {
                let dw = sc.tmp_w.slice(0..vlen * d);
                dev.gemm_ld_as(
                    native, true, false, vlen, d, rows, 1.0, &g_slice, vocab, &xr, d, 0.0, &dw, d,
                )?;
                k_add_round(dev, &gw_s, &dw, vlen * d)?;
            } else {
                // fp32: accumulate in the GEMM (beta = 1), the same fp32 sum
                // as a separate add.
                dev.gemm_ld(
                    true, false, vlen, d, rows, 1.0, &g_slice, vocab, &xr, d, 1.0, &gw_s, d,
                )?;
            }
            v0 += vlen;
        }
    }
    let lv = dev.clone_dtoh(&sc.loss_val.slice(0..2))?;
    sc.last_ce = if ls_scale != 0.0 {
        lv[1] / ls_scale
    } else {
        f32::NAN
    };
    Ok(lv[0])
}

/// MTP head forward: `h_pack` = `[B*(T-1), D]` (xe[:, :-1]), `next_emb` =
/// `[B*(T-1), D]` (embed(x[:, 1:])). Writes `mtp_hidden` `[B*(T-1), D]`.
#[allow(clippy::too_many_arguments)]
fn mtp_forward(
    dev: &Device,
    cfg: &V17Config,
    offs: &V17Offsets,
    w: &Buf,
    sc: &mut V17Scratch,
    h_pack: &Buf,
    next_emb: &Buf,
    mtp_hidden: &Buf,
    rows: usize,
    bf16: bool,
) -> Result<()> {
    let d = cfg.dim;
    let rmode = if bf16 { 1 } else { 0 };
    // norm_h(h) -> nh ; norm_e(next_emb) -> ne ; concat -> fused [rows, 2D]
    let nh = dev.alloc(rows * d)?;
    let ne = dev.alloc(rows * d)?;
    let rstd = dev.alloc(rows)?;
    let rstd2 = dev.alloc(rows)?;
    k_rmsnorm_fwd(
        dev,
        &nh,
        &rstd,
        h_pack,
        &offs.mtp_norm_h.unwrap().slice(w),
        None,
        rows,
        d,
        cfg.rms_eps,
        rmode,
    )?;
    k_rmsnorm_fwd(
        dev,
        &ne,
        &rstd2,
        next_emb,
        &offs.mtp_norm_e.unwrap().slice(w),
        None,
        rows,
        d,
        cfg.rms_eps,
        rmode,
    )?;
    // fused = cat(norm_h(h), norm_e(e)) [rows, 2D]; proj_out = fused @ W^T (W is [D, 2D]).
    let fused = dev.alloc(rows * 2 * d)?;
    concat_halves(dev, &fused, &nh, &ne, rows, d)?;
    let proj_out = dev.alloc(rows * d)?;
    linear_fwd(
        dev,
        &fused,
        rows,
        2 * d,
        &offs.mtp_proj.unwrap().slice(w),
        d,
        &proj_out,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        bf16,
        true,
    )?;
    // sum = h_pack + proj_out (fp32), out_norm(sum)
    let sum = dev.alloc(rows * d)?;
    k_add_out_impl(dev, &sum, h_pack, &proj_out, rows * d)?;
    let rstd3 = dev.alloc(rows)?;
    k_rmsnorm_fwd(
        dev,
        mtp_hidden,
        &rstd3,
        &sum,
        &offs.mtp_out_norm.unwrap().slice(w),
        None,
        rows,
        d,
        cfg.rms_eps,
        rmode,
    )?;
    Ok(())
}

/// MTP head backward given d(mtp_hidden) [rows, D]. Writes grad wrt h_pack into
/// `dh_pack` (accumulate if `accum`), grad wrt next_emb into `dnext_emb`, and
/// accumulates param grads into `g`.
#[allow(clippy::too_many_arguments)]
fn mtp_backward(
    dev: &Device,
    cfg: &V17Config,
    offs: &V17Offsets,
    w: &Buf,
    g: &Buf,
    sc: &mut V17Scratch,
    h_pack: &Buf,
    next_emb: &Buf,
    mtp_hidden_grad: &Buf,
    dh_pack: &Buf,
    dnext_emb: &Buf,
    rows: usize,
    bf16: bool,
    accum_h: bool,
) -> Result<()> {
    let d = cfg.dim;
    let rmode = if bf16 { 1 } else { 0 };
    let nh = dev.alloc(rows * d)?;
    let ne = dev.alloc(rows * d)?;
    let rstd = dev.alloc(rows)?;
    let rstd2 = dev.alloc(rows)?;
    k_rmsnorm_fwd(
        dev,
        &nh,
        &rstd,
        h_pack,
        &offs.mtp_norm_h.unwrap().slice(w),
        None,
        rows,
        d,
        cfg.rms_eps,
        rmode,
    )?;
    k_rmsnorm_fwd(
        dev,
        &ne,
        &rstd2,
        next_emb,
        &offs.mtp_norm_e.unwrap().slice(w),
        None,
        rows,
        d,
        cfg.rms_eps,
        rmode,
    )?;
    // recompute fused, proj and sum
    let fused = dev.alloc(rows * 2 * d)?;
    concat_halves(dev, &fused, &nh, &ne, rows, d)?;
    let proj_out = dev.alloc(rows * d)?;
    linear_fwd(
        dev,
        &fused,
        rows,
        2 * d,
        &offs.mtp_proj.unwrap().slice(w),
        d,
        &proj_out,
        &sc.tmp_g,
        &sc.tmp_w,
        bf16,
        bf16,
        true,
    )?;
    let sum = dev.alloc(rows * d)?;
    k_add_out_impl(dev, &sum, h_pack, &proj_out, rows * d)?;
    let rstd3 = dev.alloc(rows)?;
    k_rmsnorm_fwd(
        dev,
        &sc.t3.slice(0..rows * d),
        &rstd3,
        &sum,
        &offs.mtp_out_norm.unwrap().slice(w),
        None,
        rows,
        d,
        cfg.rms_eps,
        rmode,
    )?;
    // d sum = out_norm_bwd(d mtp_hidden) (the grad is rounded to bf16 in bf16 mode)
    let dsum = dev.alloc(rows * d)?;
    let dy = if bf16 {
        let t = dev.alloc(rows * d)?;
        k_copy_round(dev, &t, mtp_hidden_grad, rows * d)?;
        t
    } else {
        mtp_hidden_grad.clone()
    };
    k_rmsnorm_bwd_dx(
        dev,
        &dsum,
        &dy,
        &sum,
        &rstd3,
        &offs.mtp_out_norm.unwrap().slice(w),
        None,
        rows,
        d,
        false,
        false,
    )?;
    k_rmsnorm_bwd_w(
        dev,
        &offs.mtp_out_norm.unwrap().slice(g),
        None,
        &dy,
        &sum,
        &rstd3,
        &offs.mtp_out_norm.unwrap().slice(w),
        None,
        rows,
        d,
    )?;
    // grad wrt h_pack residual = dsum (+ dh_pack)
    if accum_h {
        k_add_inplace(dev, dh_pack, &dsum, rows * d)?;
    } else {
        k_copy(dev, dh_pack, &dsum, rows * d)?;
    }
    // proj backward: dW += dsum^T @ fused ; dfused = dsum @ W, split into (dnh, dne)
    let dfused = dev.alloc(rows * 2 * d)?;
    linear_bwd(
        dev,
        &dsum,
        rows,
        &fused,
        2 * d,
        &offs.mtp_proj.unwrap().slice(w),
        d,
        &offs.mtp_proj.unwrap().slice(g),
        &dfused,
        false,
        &sc.tmp_g,
        &sc.tmp_x,
        &sc.tmp_w,
        bf16,
        false,
        bf16,
    )?;
    let dnh = dev.alloc(rows * d)?;
    let dne = dev.alloc(rows * d)?;
    split_halves(dev, &dnh, &dne, &dfused, rows, d)?;
    // norm_h bwd -> dh_pack += ; norm_e bwd -> dnext_emb
    let dnh_input = dev.alloc(rows * d)?;
    k_rmsnorm_bwd_dx(
        dev,
        &dnh_input,
        &dnh,
        h_pack,
        &rstd,
        &offs.mtp_norm_h.unwrap().slice(w),
        None,
        rows,
        d,
        false,
        false,
    )?;
    k_rmsnorm_bwd_w(
        dev,
        &offs.mtp_norm_h.unwrap().slice(g),
        None,
        &dnh,
        h_pack,
        &rstd,
        &offs.mtp_norm_h.unwrap().slice(w),
        None,
        rows,
        d,
    )?;
    k_add_inplace(dev, dh_pack, &dnh_input, rows * d)?;
    k_rmsnorm_bwd_dx(
        dev,
        dnext_emb,
        &dne,
        next_emb,
        &rstd2,
        &offs.mtp_norm_e.unwrap().slice(w),
        None,
        rows,
        d,
        false,
        false,
    )?;
    k_rmsnorm_bwd_w(
        dev,
        &offs.mtp_norm_e.unwrap().slice(g),
        None,
        &dne,
        next_emb,
        &rstd2,
        &offs.mtp_norm_e.unwrap().slice(w),
        None,
        rows,
        d,
    )?;
    Ok(())
}

/// `out[r] = [a[r] | b[r]]` for `[rows, D]` inputs into `[rows, 2D]`.
fn concat_halves(dev: &Device, out: &Buf, a: &Buf, b: &Buf, rows: usize, d: usize) -> Result<()> {
    for (half, src) in [(0i32, a), (1i32, b)] {
        dev.launch(
            "k_unpack_rows",
            (rows as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(out),
                Arg::buf(src),
                i32a(rows as i32),
                i32a(2),
                i32a(d as i32),
                i32a(half),
                i32a(1),
            ],
        )?;
    }
    Ok(())
}

/// Inverse of `concat_halves`.
fn split_halves(dev: &Device, a: &Buf, b: &Buf, inp: &Buf, rows: usize, d: usize) -> Result<()> {
    for (half, dst) in [(0i32, a), (1i32, b)] {
        dev.launch(
            "k_pack_rows",
            (rows as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(dst),
                Arg::buf(inp),
                i32a(rows as i32),
                i32a(2),
                i32a(d as i32),
                i32a(half),
                i32a(1),
            ],
        )?;
    }
    Ok(())
}

fn k_add_out_impl(dev: &Device, out: &Buf, a: &Buf, b: &Buf, n: usize) -> Result<()> {
    dev.launch(
        "k_add_out",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(out), Arg::buf(a), Arg::buf(b), Arg::I64(n as i64)],
    )
}

// ---------------------------------------------------------------------------
// Training step: forward, CE + z-loss + MTP, full backward, optimizer
// ---------------------------------------------------------------------------

fn film_slice(cfg: &V17Config, p: Option<P>, buf: &Buf, lp: usize) -> Option<Buf> {
    let p = p?;
    let d = p.len / cfg.max_loops.max(1);
    Some(buf.slice(p.off + lp * d..p.off + (lp + 1) * d))
}

/// `buf[p.off + i] += delta` for one scalar parameter (host round trip).
fn add_scalar_grad(dev: &Device, g: &Buf, off: usize, delta: f32) -> Result<()> {
    let s = g.slice(off..off + 1);
    let mut v = dev.clone_dtoh(&s)?;
    v[0] += delta;
    dev.memcpy_htod(&v, &s)
}

fn dot_dev(dev: &Device, acc: &Buf, a: &Buf, b: &Buf, n: usize) -> Result<f32> {
    k_zero(dev, acc, 1)?;
    dev.launch(
        "k_dot",
        (grid_for(n), 1, 1),
        (256, 1, 1),
        &[Arg::buf(a), Arg::buf(b), Arg::I64(n as i64), Arg::buf(acc)],
    )?;
    Ok(dev.clone_dtoh(&acc.slice(0..1))?[0])
}

/// Phase timer for `CROWDGPT_V17_PROF`: syncs the device at each mark and
/// accumulates wall time per phase name (off: every call is a no-op).
pub struct V17Prof {
    on: bool,
    last: std::time::Instant,
    pub acc: Vec<(&'static str, f64)>,
    /// With CROWDGPT_KPROF as well: kernel timings per phase,
    /// ("phase", "kernel") -> (calls, ms).
    pub kacc: std::collections::HashMap<(&'static str, String), (u64, f64)>,
}

impl V17Prof {
    fn new(on: bool) -> Self {
        V17Prof {
            on,
            last: std::time::Instant::now(),
            acc: Vec::new(),
            kacc: Default::default(),
        }
    }
    fn start(&mut self, dev: &Device) -> Result<()> {
        if self.on {
            dev.sync()?;
            let _ = dev.kprof_drain();
            self.last = std::time::Instant::now();
        }
        Ok(())
    }
    fn mark(&mut self, dev: &Device, name: &'static str) -> Result<()> {
        if !self.on {
            return Ok(());
        }
        dev.sync()?;
        let now = std::time::Instant::now();
        let dt = (now - self.last).as_secs_f64();
        self.last = now;
        match self.acc.iter_mut().find(|(n, _)| *n == name) {
            Some(e) => e.1 += dt,
            None => self.acc.push((name, dt)),
        }
        for (k, n, ms) in dev.kprof_drain().unwrap_or_default() {
            let e = self.kacc.entry((name, k)).or_default();
            e.0 += n;
            e.1 += ms;
        }
        Ok(())
    }
}

fn debug_on() -> bool {
    crate::env_flag("CROWDGPT_V17_DEBUG")
}

fn buf_norm(dev: &Device, b: &Buf) -> Result<f64> {
    Ok(dev
        .clone_dtoh(b)?
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt())
}

impl V17Engine {
    pub fn zero_grads(&mut self) -> Result<()> {
        k_zero(&self.gpu, &self.g_gpu, self.offs.total)?;
        self.engram_grads.clear();
        Ok(())
    }

    /// One micro-step: forward, loss (CE + z-loss + MTP) scaled by `ls`, and
    /// the backward that accumulates into the gradient buffers. Returns the
    /// unscaled objective.
    pub fn micro_step(&mut self, x: &[i32], y: &[i32], ls: f32) -> Result<f32> {
        let nt = self.nt;
        if x.len() != nt || y.len() != nt {
            bail!("x/y length {} {} != {}", x.len(), y.len(), nt);
        }
        let dev = self.gpu.clone();
        let cfg = self.cfg.clone();
        let offs = self.offs.clone();
        let (b, t, d) = (self.batch, self.seq, cfg.dim);
        let bf16 = self.precision == Precision::Bf16;
        let w = self.w_gpu.clone();
        let g = self.g_gpu.clone();
        let kvd = cfg.kv_dim();
        let use_vres = cfg.use_value_residual;

        let mut prof = std::mem::replace(&mut self.prof, V17Prof::new(false));
        prof.start(&dev)?;
        if !self.attn_keep_planned {
            // Measure this step's scratch from what the engine holds now, not
            // from an earlier engine on the same device.
            dev.reset_peak_live();
        }
        let x_ids = self.sc.x_ids.slice(0..nt);
        dev.memcpy_htod_i32(x, &x_ids)?;
        self.forward_features(x, &x_ids)?;
        prof.mark(&dev, "forward")?;

        // ---- head: CE + z-loss on the final hidden ----
        let wte = offs.embed.slice(&w);
        let g_wte = offs.embed.slice(&g);
        let dxe = self.grad_a.slice(0..nt * d);
        let mut total = head_forward_backward(
            &dev,
            &cfg,
            &wte,
            &g_wte,
            &mut self.sc,
            &self.h_final,
            y,
            nt,
            ls,
            cfg.z_loss_weight,
            &dxe,
            false,
            bf16,
        )?;
        self.last_ce = self.sc.last_ce;
        prof.mark(&dev, "head CE fwd+bwd")?;

        // ---- MTP (t+2): mtp_head(xe[:, :-1], embed(x[:, 1:])) vs y[:, 1:] ----
        if offs.mtp_proj.is_some() && cfg.mtp_weight > 0.0 && t > 1 {
            let tm = t - 1;
            let rows = b * tm;
            let mut ids_next = Vec::with_capacity(rows);
            let mut y_next = Vec::with_capacity(rows);
            for bi in 0..b {
                for ti in 0..tm {
                    ids_next.push(x[bi * t + ti + 1]);
                    y_next.push(y[bi * t + ti + 1]);
                }
            }
            let mtp_ids = self.mtp_ids.slice(0..rows);
            dev.memcpy_htod_i32(&ids_next, &mtp_ids)?;
            let h_pack = self.mtp_h.slice(0..rows * d);
            let e_pack = self.mtp_e.slice(0..rows * d);
            let hid = self.mtp_hidden.slice(0..rows * d);
            let dhid = self.mtp_dh.slice(0..rows * d);
            let de = self.mtp_de.slice(0..rows * d);
            dev.launch(
                "k_pack_mtp_rows",
                (rows as u32, 1, 1),
                (256, 1, 1),
                &[
                    Arg::buf(&h_pack),
                    Arg::buf(&self.h_final),
                    i32a(b as i32),
                    i32a(t as i32),
                    i32a(d as i32),
                ],
            )?;
            k_embed_gather_kernel(&dev, &e_pack, &wte, &mtp_ids, rows, d)?;
            mtp_forward(
                &dev,
                &cfg,
                &offs,
                &w,
                &mut self.sc,
                &h_pack,
                &e_pack,
                &hid,
                rows,
                bf16,
            )?;
            let mtp_l = head_forward_backward(
                &dev,
                &cfg,
                &wte,
                &g_wte,
                &mut self.sc,
                &hid,
                &y_next,
                rows,
                ls * cfg.mtp_weight,
                0.0,
                &dhid,
                false,
                bf16,
            )?;
            if crate::env_flag("CROWDGPT_V17_DEBUG") {
                let hn: f64 = dev
                    .clone_dtoh(&hid)?
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    .sqrt();
                eprintln!(
                    "[v17] main {:.8} mtp {:.8} mtp_hidden_norm {hn:.6e}",
                    total / ls,
                    mtp_l / (ls * cfg.mtp_weight)
                );
            }
            total += mtp_l;
            // hid is free now: reuse it for d(h_pack).
            mtp_backward(
                &dev,
                &cfg,
                &offs,
                &w,
                &g,
                &mut self.sc,
                &h_pack,
                &e_pack,
                &dhid,
                &hid,
                &de,
                rows,
                bf16,
                false,
            )?;
            dev.launch(
                "k_unpack_mtp_add",
                (rows as u32, 1, 1),
                (256, 1, 1),
                &[
                    Arg::buf(&dxe),
                    Arg::buf(&hid),
                    i32a(b as i32),
                    i32a(t as i32),
                    i32a(d as i32),
                ],
            )?;
            k_embed_bwd_kernel(&dev, &de, &g_wte, &mtp_ids, rows, d)?;
        }

        prof.mark(&dev, "MTP fwd+bwd")?;
        // ---- final norm backward ----
        let n_eff = cfg.effective_layers();
        let mut cur = self.grad_b.slice(0..nt * d);
        let mut other = self.grad_a.slice(0..nt * d);
        {
            let x_last = self.ckpt[n_eff].slice(0..nt * d);
            k_rmsnorm_bwd_dx(
                &dev,
                &cur,
                &dxe,
                &x_last,
                &self.h_final_rstd,
                &offs.norm_w.slice(&w),
                None,
                nt,
                d,
                false,
                false,
            )?;
            k_rmsnorm_bwd_w(
                &dev,
                &offs.norm_w.slice(&g),
                None,
                &dxe,
                &x_last,
                &self.h_final_rstd,
                &offs.norm_w.slice(&w),
                None,
                nt,
                d,
            )?;
        }

        let v0 = self.v0.slice(0..nt * kvd);
        let dv0 = self.dv0.slice(0..nt * kvd);
        k_zero(&dev, &dv0, nt * kvd)?;
        let dx_entry = self.x_before_loop1.slice(0..nt * d);
        k_zero(&dev, &dx_entry, nt * d)?;

        let dbg = debug_on();
        if dbg {
            self.grad_in_norms = vec![f64::NAN; n_eff];
        }
        prof.mark(&dev, "final norm bwd")?;
        // ---- exit blocks ----
        let core_base = cfg.num_entry;
        let exit_base = cfg.num_entry + cfg.num_core * cfg.num_loops;
        for ei in (0..cfg.num_exit).rev() {
            let bo = &offs.exit[ei];
            let xin = self.ckpt[exit_base + ei].slice(0..nt * d);
            let dal = bo.v_res_alpha.map(|p| p.slice(&g));
            gqa_block_backward(
                &dev,
                &cfg,
                bo,
                &w,
                &g,
                &mut self.sc,
                &xin,
                &cur,
                &other,
                b,
                t,
                bf16,
                None,
                None,
                None,
                None,
                if use_vres { Some(&v0) } else { None },
                Some(&dv0),
                dal.as_ref(),
                None,
                self.attn_keep.get(exit_base + ei).and_then(|o| o.as_ref()),
                self.act_keep.get(exit_base + ei).and_then(|o| o.as_ref()),
            )?;
            prof.mark(&dev, "bwd GQA block")?;
            std::mem::swap(&mut cur, &mut other);
            if dbg {
                self.grad_in_norms[exit_base + ei] = buf_norm(&dev, &cur)?;
            }
        }

        // ---- core loops (reverse) ----
        for lp in (0..cfg.num_loops).rev() {
            for ci in (0..cfg.num_core).rev() {
                let bo = &offs.core[ci];
                let xin = self.ckpt[core_base + lp * cfg.num_core + ci].slice(0..nt * d);
                let fa = film_slice(&cfg, bo.loop_film_attn, &w, lp);
                let fm = film_slice(&cfg, bo.loop_film_mlp, &w, lp);
                let fag = film_slice(&cfg, bo.loop_film_attn, &g, lp);
                let fmg = film_slice(&cfg, bo.loop_film_mlp, &g, lp);
                if bo.use_deltanet {
                    deltanet_block_backward(
                        &dev,
                        &cfg,
                        bo,
                        &w,
                        &g,
                        &mut self.sc,
                        &mut self.dn,
                        &xin,
                        &cur,
                        &other,
                        b,
                        t,
                        bf16,
                        lp as i32,
                        fa.as_ref(),
                        fm.as_ref(),
                        fag.as_ref(),
                        fmg.as_ref(),
                        self.act_keep
                            .get(core_base + lp * cfg.num_core + ci)
                            .and_then(|o| o.as_ref()),
                    )?;
                    prof.mark(&dev, "bwd DeltaNet block")?;
                } else {
                    let dal = bo.v_res_alpha.map(|p| p.slice(&g));
                    gqa_block_backward(
                        &dev,
                        &cfg,
                        bo,
                        &w,
                        &g,
                        &mut self.sc,
                        &xin,
                        &cur,
                        &other,
                        b,
                        t,
                        bf16,
                        fa.as_ref(),
                        fm.as_ref(),
                        fag.as_ref(),
                        fmg.as_ref(),
                        if use_vres { Some(&v0) } else { None },
                        Some(&dv0),
                        dal.as_ref(),
                        None,
                        self.attn_keep
                            .get(core_base + lp * cfg.num_core + ci)
                            .and_then(|o| o.as_ref()),
                        self.act_keep
                            .get(core_base + lp * cfg.num_core + ci)
                            .and_then(|o| o.as_ref()),
                    )?;
                    prof.mark(&dev, "bwd GQA block")?;
                }
                std::mem::swap(&mut cur, &mut other);
                if dbg {
                    self.grad_in_norms[core_base + lp * cfg.num_core + ci] = buf_norm(&dev, &cur)?;
                }
            }
            // cur = d(loop input) = d(norm_out + loop_emb[lp]) (or d(x_entry + loop_emb[0]))
            let le = offs.loop_emb.off + lp * d;
            k_sum_rows_kernel(&dev, &g.slice(le..le + d), &cur, nt, d)?;
            if lp > 0 {
                let a_raw = self.loop_alpha_host[lp.min(self.loop_alpha_host.len() - 1)];
                let a = 1.0f32 / (1.0f32 + (-a_raw).exp());
                let mixed = self.loop_mix[lp].slice(0..nt * d);
                let rstd = self.loop_rstd[lp].slice(0..nt);
                let prev = self.loop_prev[lp].slice(0..nt * d);
                // other = d mixed
                k_rmsnorm_bwd_dx(
                    &dev,
                    &other,
                    &cur,
                    &mixed,
                    &rstd,
                    &offs.loop_norm_w.slice(&w),
                    None,
                    nt,
                    d,
                    false,
                    false,
                )?;
                k_rmsnorm_bwd_w(
                    &dev,
                    &offs.loop_norm_w.slice(&g),
                    None,
                    &cur,
                    &mixed,
                    &rstd,
                    &offs.loop_norm_w.slice(&w),
                    None,
                    nt,
                    d,
                )?;
                // d alpha_raw = sigmoid' * sum(d mixed * (prev - x_entry))
                let diff = self.sc.t2.slice(0..nt * d);
                k_lincomb(
                    &dev,
                    &diff,
                    &prev,
                    &self.x_entry.slice(0..nt * d),
                    1.0,
                    -1.0,
                    nt * d,
                )?;
                let s = dot_dev(&dev, &self.sc.norm_val, &other, &diff, nt * d)?;
                add_scalar_grad(&dev, &g, offs.loop_alpha.off + lp, s * a * (1.0 - a))?;
                k_lincomb(&dev, &dx_entry, &dx_entry, &other, 1.0, 1.0 - a, nt * d)?;
                k_scale(&dev, &other, nt * d, a)?;
                std::mem::swap(&mut cur, &mut other);
            } else {
                k_add_inplace(&dev, &dx_entry, &cur, nt * d)?;
                k_copy(&dev, &cur, &dx_entry, nt * d)?;
            }
            prof.mark(&dev, "loop conditioner bwd")?;
        }

        // ---- entry blocks (reverse), engram after block engram_layer-1 ----
        let eng_idx = cfg.engram_layer_idx();
        let has_engram = self.use_engram && cfg.engram_buckets > 0;
        for i in (0..cfg.num_entry).rev() {
            if i == eng_idx && has_engram {
                self.engram_backward(&cur)?;
                prof.mark(&dev, "engram bwd")?;
            }
            let bo = &offs.entry[i];
            let xin = self.ckpt[i].slice(0..nt * d);
            let dal = bo.v_res_alpha.map(|p| p.slice(&g));
            let consumer = i > 0 && use_vres;
            let producer = i == 0 && use_vres;
            gqa_block_backward(
                &dev,
                &cfg,
                bo,
                &w,
                &g,
                &mut self.sc,
                &xin,
                &cur,
                &other,
                b,
                t,
                bf16,
                None,
                None,
                None,
                None,
                if consumer { Some(&v0) } else { None },
                if consumer { Some(&dv0) } else { None },
                dal.as_ref(),
                if producer { Some(&dv0) } else { None },
                self.attn_keep.get(i).and_then(|o| o.as_ref()),
                self.act_keep.get(i).and_then(|o| o.as_ref()),
            )?;
            prof.mark(&dev, "bwd GQA block")?;
            std::mem::swap(&mut cur, &mut other);
            if dbg {
                self.grad_in_norms[i] = buf_norm(&dev, &cur)?;
            }
        }

        // ---- token embedding ----
        k_embed_bwd_kernel(&dev, &cur, &g_wte, &x_ids, nt, d)?;
        prof.mark(&dev, "embed bwd")?;
        self.prof = prof;
        if !self.attn_keep_planned {
            self.attn_keep_planned = true;
            self.step_scratch = dev
                .live_bytes()
                .map(|(live, peak)| peak.saturating_sub(live));
            self.plan_attn_keep()?;
            self.plan_bf16_weights()?;
            self.plan_act_keep()?;
        }
        Ok(total / ls)
    }

    /// Cap the device memory this engine holds: the buffers planned after
    /// the first micro-step stay within it (see [`V17Engine::plan_budget`]).
    pub fn set_mem_cap(&mut self, bytes: u64) {
        self.mem_cap = Some(bytes);
    }

    /// Bytes the planners after the first micro-step may still allocate: the
    /// driver's free memory less `CROWDGPT_ATTN_KEEP_MARGIN_MB` (default
    /// 256). With memory shared with the host, less the optimizer state the
    /// first window end has yet to allocate there; within the memory cap.
    fn plan_budget(&self) -> u64 {
        let margin_mb: u64 = std::env::var("CROWDGPT_ATTN_KEEP_MARGIN_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(256);
        let (free, total) = self.gpu.mem_info_driver();
        // With live bytes tracked, what this process can still use is the
        // driver's free memory plus the cached blocks, less the scratch the
        // step needs at its peak. Otherwise the cached blocks are taken to
        // be that scratch.
        let mut budget = match self.step_scratch {
            Some(scratch) => self.gpu.mem_info().0.saturating_sub(scratch),
            None => free,
        }
        .saturating_sub(margin_mb << 20);
        let n = self.w_host.len() as u64 * 4;
        let gpu_adam = self.gpu.unified_memory()
            && self.gpu.has_kernel("k_adamw_f32")
            && self.gpu.has_kernel("k_emb_row_mean")
            && self.gpu.has_kernel("k_emb_center")
            && !crate::env_flag("CROWDGPT_CPU_ADAMW");
        let pending_gpu = if gpu_adam {
            (usize::from(self.m_gpu.is_none()) + usize::from(self.v_gpu.is_none())) as u64 * n
        } else {
            0
        };
        if self.gpu.unified_memory() {
            let pending = if gpu_adam {
                pending_gpu
            } else {
                (usize::from(self.g_host.is_empty())
                    + usize::from(self.m_host.is_none())
                    + usize::from(self.v_host.is_none())) as u64
                    * n
            };
            budget = budget.saturating_sub(pending);
        }
        if let Some(cap) = self.mem_cap {
            // What this process holds: the allocator's high-water mark, or
            // else everything in use on the device, plus any GPU optimizer
            // state the first window end has yet to allocate.
            let used = self
                .gpu
                .peak_reserved_bytes()
                .unwrap_or(total.saturating_sub(free))
                .saturating_add(pending_gpu);
            budget = budget.min(cap.saturating_sub(used));
        }
        budget
    }

    /// After the first micro-step, when the allocator's cache holds the
    /// step's whole working set, keep the attention output of as many GQA
    /// layers as the free memory allows (24 MiB per layer at batch 2 x 2048),
    /// leaving `CROWDGPT_ATTN_KEEP_MARGIN_MB` (default 256) free beyond the
    /// step's peak scratch (see `plan_budget`). Their backward then skips
    /// recomputing the attention. CROWDGPT_ATTN_KEEP=0
    /// turns this off, =all keeps every layer regardless of memory.
    fn plan_attn_keep(&mut self) -> Result<()> {
        let mode = std::env::var("CROWDGPT_ATTN_KEEP").unwrap_or_default();
        let mode = mode.trim().to_ascii_lowercase();
        if matches!(mode.as_str(), "0" | "off" | "false" | "no") {
            return Ok(());
        }
        let cfg = &self.cfg;
        let n_eff = cfg.effective_layers();
        let mut gqa: Vec<usize> = (0..cfg.num_entry).collect();
        for lp in 0..cfg.num_loops {
            for (ci, bo) in self.offs.core.iter().enumerate() {
                if !bo.use_deltanet {
                    gqa.push(cfg.num_entry + lp * cfg.num_core + ci);
                }
            }
        }
        let exit_base = cfg.num_entry + cfg.num_core * cfg.num_loops;
        gqa.extend(exit_base..exit_base + cfg.num_exit);
        let flash =
            self.gpu
                .has_flash_attn_gqa(cfg.head_dim, self.seq, self.precision == Precision::Bf16);
        let len = self.nt * cfg.q_dim();
        let lse_len = if flash {
            self.batch * cfg.n_heads * self.seq
        } else {
            0
        };
        let per = ((len + lse_len) * 4) as u64;
        let n = if mode == "all" {
            gqa.len()
        } else {
            (self.plan_budget() / per).min(gqa.len() as u64) as usize
        };
        self.attn_keep = (0..n_eff).map(|_| None).collect();
        let mut kept = 0usize;
        for &li in gqa.iter().take(n) {
            let o_buf = match self.gpu.alloc_uninit(len) {
                Ok(buf) => buf,
                Err(_) => break,
            };
            let lse_buf = if flash {
                match self.gpu.alloc_uninit(lse_len) {
                    Ok(buf) => Some(buf),
                    Err(_) => break,
                }
            } else {
                None
            };
            self.attn_keep[li] = Some(AttnKeep {
                o_flat: o_buf,
                lse: lse_buf,
            });
            kept += 1;
        }
        if crate::env_flag("CROWDGPT_ATTN_KEEP_LOG") {
            eprintln!(
                "attention kept for {kept} of {} GQA layers ({:.0} MiB)",
                gqa.len(),
                (kept as u64 * per) as f64 / 1048576.0
            );
        }
        Ok(())
    }

    /// After the first micro-step, keep the activations of as many blocks as
    /// the free memory allows (about 205 MiB per GQA and 270 MiB per DeltaNet
    /// block at batch 2 x 2048): their backward then skips the GEMMs of the
    /// forward recompute, a quarter of the dense GEMM work. Runs after the
    /// attention keep and the bf16 weight copies, which save more per byte.
    /// `CROWDGPT_ACT_KEEP=0` turns it off, `=all` keeps every block.
    fn plan_act_keep(&mut self) -> Result<()> {
        let mode = std::env::var("CROWDGPT_ACT_KEEP").unwrap_or_default();
        let mode = mode.trim().to_ascii_lowercase();
        if matches!(mode.as_str(), "0" | "off" | "false" | "no") {
            return Ok(());
        }
        let cfg = &self.cfg;
        let n_eff = cfg.effective_layers();
        // DeltaNet or not, per effective layer.
        let mut kinds: Vec<bool> = vec![false; cfg.num_entry];
        for _ in 0..cfg.num_loops {
            kinds.extend(self.offs.core.iter().map(|bo| bo.use_deltanet));
        }
        kinds.extend(std::iter::repeat_n(false, cfg.num_exit));
        debug_assert_eq!(kinds.len(), n_eff);
        let mut budget = if mode == "all" {
            u64::MAX
        } else {
            self.plan_budget()
        };
        self.act_keep = (0..n_eff).map(|_| None).collect();
        let (mut kept, mut bytes) = (0usize, 0u64);
        for (li, &deltanet) in kinds.iter().enumerate() {
            let lens = ActKeep::lens(cfg, deltanet, self.nt);
            let need: u64 = lens
                .iter()
                .map(|&n| (n * 4).div_ceil(512) as u64 * 512)
                .sum();
            if need > budget {
                break;
            }
            match ActKeep::alloc(&self.gpu, &lens) {
                Ok(a) => {
                    self.act_keep[li] = Some(a);
                    budget -= need;
                    bytes += need;
                    kept += 1;
                }
                Err(_) => break,
            }
        }
        if crate::env_flag("CROWDGPT_ATTN_KEEP_LOG") {
            eprintln!(
                "activations kept for {kept} of {n_eff} blocks ({:.0} MiB)",
                bytes as f64 / 1048576.0
            );
        }
        Ok(())
    }

    /// With native bf16 GEMMs, keep bf16 copies of the weight matrices when
    /// they fit in the memory left after the first micro-step (2 bytes per
    /// parameter). GEMMs then read the weights from them rather than
    /// converting them every time; each copy is made again at its first use
    /// after an optimizer step. The result is the same: every GEMM rounded
    /// the same f32 weights to bf16 before. Each matrix gets its own copy:
    /// in `w_gpu` the parameters are packed, and a 1-element one leaves the
    /// matrices after it misaligned for the tensor-core GEMMs.
    /// `CROWDGPT_BF16_WEIGHT_COPY=0` turns it off.
    fn plan_bf16_weights(&mut self) -> Result<()> {
        if self.precision != Precision::Bf16 || !self.gpu.native_bf16_gemm() {
            return Ok(());
        }
        let mode = std::env::var("CROWDGPT_BF16_WEIGHT_COPY").unwrap_or_default();
        if matches!(
            mode.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        ) {
            return Ok(());
        }
        // Matrices only: vectors (norm weights, biases, gates) are no GEMM operands.
        const MIN_LEN: usize = 16384;
        let params: Vec<P> = self
            .offs
            .all
            .iter()
            .map(|&(p, _)| p)
            .filter(|p| p.len >= MIN_LEN)
            .collect();
        let need: u64 = params
            .iter()
            .map(|p| ((p.len * 2).div_ceil(512) * 512) as u64)
            .sum();
        if self.plan_budget() >= need {
            for p in &params {
                match self.gpu.bf16_copy(&p.slice(&self.w_gpu), p.len, false)? {
                    Some(c) => self.w_bf16.push(c),
                    None => break,
                }
            }
        }
        if crate::env_flag("CROWDGPT_ATTN_KEEP_LOG") {
            eprintln!(
                "bf16 weight copies: {} of {} matrices ({:.0} MiB)",
                self.w_bf16.len(),
                params.len(),
                need as f64 / 1048576.0
            );
        }
        Ok(())
    }

    /// Backward of `x += tanh(gate) * proj(norm(e))` given `dy` = d(x after add).
    fn engram_backward(&mut self, dy: &Buf) -> Result<()> {
        use rayon::prelude::*;
        let dev = self.gpu.clone();
        let cfg = &self.cfg;
        let offs = &self.offs;
        let (nt, d, de) = (self.nt, cfg.dim, cfg.engram_dim);
        let bf16 = self.precision == Precision::Bf16;
        let w = &self.w_gpu;
        let g = &self.g_gpu;
        let tg = self.engram_gate_tanh;
        let p = self.eng_out.slice(0..nt * d);
        let en = self.eng_en.slice(0..nt * de);
        let e = self.eng_e.slice(0..nt * de);
        let rstd = self.eng_e_rstd.slice(0..nt);
        // d gate
        let s = dot_dev(&dev, &self.sc.norm_val, dy, &p, nt * d)?;
        add_scalar_grad(&dev, g, offs.engram_gate.unwrap().off, s * (1.0 - tg * tg))?;
        // dP = tanh(gate) * dy
        let dp = self.sc.t2.slice(0..nt * d);
        k_copy(&dev, &dp, dy, nt * d)?;
        k_scale(&dev, &dp, nt * d, tg)?;
        let d_en = self.sc.dx2.slice(0..nt * de);
        linear_bwd(
            &dev,
            &dp,
            nt,
            &en,
            de,
            &offs.engram_proj.unwrap().slice(w),
            d,
            &offs.engram_proj.unwrap().slice(g),
            &d_en,
            false,
            &self.sc.tmp_g,
            &self.sc.tmp_x,
            &self.sc.tmp_w,
            bf16,
            false,
            bf16,
        )?;
        let d_e = self.sc.dx.slice(0..nt * de);
        let nw = offs.engram_norm.unwrap();
        k_rmsnorm_bwd_dx(
            &dev,
            &d_e,
            &d_en,
            &e,
            &rstd,
            &nw.slice(w),
            None,
            nt,
            de,
            false,
            false,
        )?;
        k_rmsnorm_bwd_w(
            &dev,
            &nw.slice(g),
            None,
            &d_en,
            &e,
            &rstd,
            &nw.slice(w),
            None,
            nt,
            de,
        )?;
        // e = 0.5 * (table[h2] + table[h3]) -> each row gets 0.5 * d_e
        let host = dev.clone_dtoh(&d_e)?;
        let mut grads = std::mem::take(&mut self.engram_grads);
        // Accumulate per row in token order (deterministic), then in parallel per row.
        let mut order: HashMap<u32, Vec<u32>> = HashMap::new();
        for (ti, &(h2, h3)) in self.eng_rows.iter().enumerate() {
            order.entry(h2).or_default().push(ti as u32);
            order.entry(h3).or_default().push(ti as u32);
        }
        let mut rows: Vec<(u32, Vec<u32>)> = order.into_iter().collect();
        rows.sort_unstable_by_key(|r| r.0);
        let sums: Vec<(u32, Vec<f32>)> = rows
            .par_iter()
            .map(|(row, toks)| {
                let mut acc = vec![0f32; de];
                for &ti in toks {
                    let src = &host[ti as usize * de..(ti as usize + 1) * de];
                    for j in 0..de {
                        acc[j] += 0.5 * src[j];
                    }
                }
                (*row, acc)
            })
            .collect();
        for (row, acc) in sums {
            let dst = grads.entry(row).or_insert_with(|| vec![0f32; de]);
            for j in 0..de {
                dst[j] += acc[j];
            }
        }
        self.engram_grads = grads;
        Ok(())
    }

    /// Per-parameter L2 norms of the dense gradient, in layout order.
    pub fn grad_norms(&self) -> Result<Vec<f64>> {
        use rayon::prelude::*;
        let gh = self.gpu.clone_dtoh(&self.g_gpu)?;
        Ok(self
            .offs
            .all
            .iter()
            .map(|(p, _)| {
                gh[p.off..p.off + p.len]
                    .par_iter()
                    .with_min_len(4096)
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect())
    }

    /// L2 norm of the accumulated engram table gradient.
    pub fn engram_grad_norm(&self) -> f64 {
        self.engram_grads
            .values()
            .flat_map(|v| v.iter())
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt()
    }

    /// Debug: recompute entry block 0 and dump its intermediates to `dir`.
    pub fn dump_block0(&mut self, dir: &std::path::Path) -> Result<()> {
        let dev = self.gpu.clone();
        let cfg = self.cfg.clone();
        let (b, t, nt, d) = (self.batch, self.seq, self.nt, cfg.dim);
        let out = dev.alloc(nt * d)?;
        let xin = self.ckpt[0].slice(0..nt * d);
        let bo = self.offs.entry[0].clone();
        gqa_block_forward(
            &dev,
            &cfg,
            &bo,
            &self.w_gpu,
            &mut self.sc,
            &xin,
            &out,
            b,
            t,
            false,
            None,
            None,
            None,
            None,
            None,
            None,
        )?;
        let sc = &self.sc;
        for (name, buf, len) in [
            ("ln_a", &sc.ln_a, nt * d),
            ("q", &sc.q, nt * cfg.q_dim()),
            ("k", &sc.k, nt * cfg.kv_dim()),
            ("v", &sc.dv_mix, nt * cfg.kv_dim()),
            (
                "o",
                if sc.o.len() == nt * cfg.q_dim() {
                    &sc.o
                } else {
                    &sc.o_flat
                },
                nt * cfg.q_dim(),
            ),
            ("x1", &sc.x1, nt * d),
            ("out", &out, nt * d),
        ] {
            let h = dev.clone_dtoh(&buf.slice(0..len))?;
            let bytes: Vec<u8> = h.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(dir.join(format!("{name}.bin")), bytes)?;
        }
        Ok(())
    }

    /// L2 norms of every saved block input and of the final hidden (debug).
    pub fn activation_norms(&self) -> Result<(Vec<f64>, f64)> {
        let nt_d = self.nt * self.cfg.dim;
        let norm = |b: &Buf| -> Result<f64> {
            let h = self.gpu.clone_dtoh(&b.slice(0..nt_d))?;
            Ok(h.iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt())
        };
        let n_eff = self.cfg.effective_layers();
        let mut v = Vec::with_capacity(n_eff);
        for k in 0..n_eff {
            v.push(norm(&self.ckpt[k])?);
        }
        Ok((v, norm(&self.h_final)?))
    }

    /// Dense gradient values at the given flat indices (debug).
    pub fn grad_at(&self, idx: &[usize]) -> Result<Vec<f32>> {
        let gh = self.gpu.clone_dtoh(&self.g_gpu)?;
        Ok(idx.iter().map(|&i| gh[i]).collect())
    }
}

// ---------------------------------------------------------------------------
// Optimizer: clip (base params only), AdamW on the host, emb_shared projection,
// sparse Adam on the touched engram rows.
// ---------------------------------------------------------------------------

impl V17Engine {
    /// Ensure `self.w_host` reflects the latest GPU weights (needed before delta
    /// export or host inspection when the GPU AdamW path is active).
    pub fn sync_w_host(&mut self) -> Result<()> {
        if self.w_host_dirty {
            self.gpu.copy_dtoh(&self.w_gpu, &mut self.w_host)?;
            self.w_host_dirty = false;
        }
        Ok(())
    }

    /// Ends an accumulation window. `accum_count < accum_target` rescales the
    /// partial window to a full-window mean first. Returns
    /// `(seconds, pre-clip grad norm, finite)`; a non-finite window is skipped.
    pub fn window_end_scaled(
        &mut self,
        accum_count: usize,
        accum_target: usize,
    ) -> Result<(f64, f32, bool)> {
        use crate::params::{BASE_BETA1, BASE_BETA2, BASE_EPS, BASE_WD};
        use rayon::prelude::*;
        let start = std::time::Instant::now();
        let dev = self.gpu.clone();
        let total = self.offs.total;
        let factor = if accum_count > 0 && accum_count < accum_target {
            accum_target as f32 / accum_count as f32
        } else {
            1.0
        };
        if factor != 1.0 {
            k_scale(&dev, &self.g_gpu, total, factor)?;
            for gv in self.engram_grads.values_mut() {
                for v in gv.iter_mut() {
                    *v *= factor;
                }
            }
        }
        k_zero(&dev, &self.sc.norm_val, 1)?;
        dev.launch(
            "k_sumsq",
            (grid_for(total), 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(&self.g_gpu),
                Arg::I64(total as i64),
                Arg::buf(&self.sc.norm_val),
            ],
        )?;
        let norm = dev.clone_dtoh(&self.sc.norm_val.slice(0..1))?[0]
            .max(0.0)
            .sqrt();
        let finite = norm.is_finite()
            && self
                .engram_grads
                .values()
                .all(|g| g.iter().all(|v| v.is_finite()));
        let gpu_adam = dev.unified_memory()
            && dev.has_kernel("k_adamw_f32")
            && dev.has_kernel("k_emb_row_mean")
            && dev.has_kernel("k_emb_center")
            && !crate::env_flag("CROWDGPT_CPU_ADAMW");
        let mut grads_zeroed = false;
        if finite {
            let coef = (1.0f32 / (norm + 1e-6)).min(1.0);
            let t = self.opt_t + 1;
            let warm = if self.warmup_steps > 0 {
                ((self.opt_t + 1) as f64 / self.warmup_steps as f64).min(1.0) as f32
            } else {
                1.0
            };
            let lr = self.lr * warm;
            let eng_lr = self.eng_lr * warm;
            let d = self.cfg.dim;
            let emb = self.offs.embed;
            let (b1, b2) = (BASE_BETA1, BASE_BETA2);
            let bc1 = 1.0 - b1.powf(t as f32);
            let bc2 = 1.0 - b2.powf(t as f32);
            let step_size = lr / bc1;
            let inv_bc2_sqrt = 1.0 / bc2.sqrt();

            if gpu_adam {
                if self.m_gpu.is_none() {
                    self.m_gpu = Some(dev.alloc(total)?);
                    self.v_gpu = Some(dev.alloc(total)?);
                }
                let emb_rows = emb.len / d;
                let emb_m0 = if self.emb_beta < 1.0 {
                    let m0 = dev.alloc_uninit(d)?;
                    let wte = self.w_gpu.slice(emb.off..emb.off + emb.len);
                    dev.launch(
                        "k_emb_row_mean",
                        (d as u32, 1, 1),
                        (256, 1, 1),
                        &[
                            Arg::buf(&m0),
                            Arg::buf(&wte),
                            i32a(emb_rows as i32),
                            i32a(d as i32),
                        ],
                    )?;
                    Some(m0)
                } else {
                    None
                };

                // Merge contiguous same-wd spans from `offs.all` so AdamW runs in ~80 launches.
                let m_gpu = self.m_gpu.as_ref().unwrap();
                let v_gpu = self.v_gpu.as_ref().unwrap();
                let mut i = 0usize;
                let all = &self.offs.all;
                let mut covered = 0usize;
                while i < all.len() {
                    let start_off = all[i].0.off;
                    let wd = all[i].1;
                    let mut end_off = start_off + all[i].0.len;
                    i += 1;
                    while i < all.len() && all[i].1 == wd && all[i].0.off == end_off {
                        end_off += all[i].0.len;
                        i += 1;
                    }
                    let span_len = end_off - start_off;
                    covered += span_len;
                    let decay = 1.0 - lr * if wd { BASE_WD } else { 0.0 };
                    let ws = self.w_gpu.slice(start_off..end_off);
                    let ms = m_gpu.slice(start_off..end_off);
                    let vs = v_gpu.slice(start_off..end_off);
                    let gs = self.g_gpu.slice(start_off..end_off);
                    dev.launch(
                        "k_adamw_f32",
                        (grid_for(span_len), 1, 1),
                        (256, 1, 1),
                        &[
                            Arg::buf(&ws),
                            Arg::buf(&ms),
                            Arg::buf(&vs),
                            Arg::buf(&gs),
                            Arg::I64(span_len as i64),
                            Arg::F32(coef),
                            Arg::F32(b1),
                            Arg::F32(1.0 - b1),
                            Arg::F32(b2),
                            Arg::F32(1.0 - b2),
                            Arg::F32(decay),
                            Arg::F32(step_size),
                            Arg::F32(inv_bc2_sqrt),
                            Arg::F32(BASE_EPS),
                        ],
                    )?;
                }
                grads_zeroed = covered == total;

                if let Some(m0) = emb_m0 {
                    let m1 = dev.alloc_uninit(d)?;
                    let wte = self.w_gpu.slice(emb.off..emb.off + emb.len);
                    dev.launch(
                        "k_emb_row_mean",
                        (d as u32, 1, 1),
                        (256, 1, 1),
                        &[
                            Arg::buf(&m1),
                            Arg::buf(&wte),
                            i32a(emb_rows as i32),
                            i32a(d as i32),
                        ],
                    )?;
                    dev.launch(
                        "k_emb_center",
                        (grid_for(emb.len), 1, 1),
                        (256, 1, 1),
                        &[
                            Arg::buf(&wte),
                            Arg::buf(&m0),
                            Arg::buf(&m1),
                            i32a(emb_rows as i32),
                            i32a(d as i32),
                            Arg::F32(1.0 - self.emb_beta),
                        ],
                    )?;
                }
                self.w_host_dirty = true;
            } else {
                if coef < 1.0 {
                    k_scale(&dev, &self.g_gpu, total, coef)?;
                }
                if self.g_host.len() != total {
                    self.g_host = vec![0f32; total];
                }
                dev.copy_dtoh(&self.g_gpu, &mut self.g_host)?;
                if self.m_host.is_none() {
                    self.m_host = Some(vec![0f32; total]);
                    self.v_host = Some(vec![0f32; total]);
                }
                let m0 = if self.emb_beta < 1.0 {
                    Some(row_mean(&self.w_host[emb.off..emb.off + emb.len], d))
                } else {
                    None
                };
                {
                    let w = &mut self.w_host;
                    let m = self.m_host.as_mut().unwrap();
                    let v = self.v_host.as_mut().unwrap();
                    let g = &self.g_host;
                    for &(p, wd) in &self.offs.all {
                        let r = p.off..p.off + p.len;
                        let decay = 1.0 - lr * if wd { BASE_WD } else { 0.0 };
                        let upd = |ws: &mut [f32], ms: &mut [f32], vs: &mut [f32], gs: &[f32]| {
                            for i in 0..ws.len() {
                                let gv = gs[i];
                                let mv = b1 * ms[i] + (1.0 - b1) * gv;
                                let vv = b2 * vs[i] + (1.0 - b2) * gv * gv;
                                ms[i] = mv;
                                vs[i] = vv;
                                let denom = vv.sqrt() * inv_bc2_sqrt + BASE_EPS;
                                ws[i] = ws[i] * decay - step_size * (mv / denom);
                            }
                        };
                        const CH: usize = 16384;
                        let (ws, ms, vs, gs) = (
                            &mut w[r.clone()],
                            &mut m[r.clone()],
                            &mut v[r.clone()],
                            &g[r],
                        );
                        if ws.len() >= 2 * CH {
                            ws.par_chunks_mut(CH)
                                .zip(ms.par_chunks_mut(CH))
                                .zip(vs.par_chunks_mut(CH))
                                .zip(gs.par_chunks(CH))
                                .for_each(|(((a, b), c), e)| upd(a, b, c, e));
                        } else {
                            upd(ws, ms, vs, gs);
                        }
                    }
                }
                if let Some(m0) = m0 {
                    let wte = &mut self.w_host[emb.off..emb.off + emb.len];
                    let m1 = row_mean(wte, d);
                    let f = (1.0 - self.emb_beta) as f64;
                    let dm: Vec<f32> = (0..d).map(|j| ((m1[j] - m0[j]) * f) as f32).collect();
                    wte.par_chunks_mut(d).for_each(|row| {
                        for j in 0..d {
                            row[j] -= dm[j];
                        }
                    });
                }
                let wv = self.w_gpu.slice(0..total);
                dev.memcpy_htod(&self.w_host[..], &wv)?;
                self.w_host_dirty = false;
            }
            for c in &self.w_bf16 {
                c.stale();
            }
            if self.use_engram {
                let et = self.engram_t + 1;
                sparse_adam_rows(
                    &mut self.engram_table,
                    &mut self.engram_grads,
                    &mut self.engram_slot,
                    &mut self.engram_m,
                    &mut self.engram_v,
                    self.cfg.engram_dim,
                    et,
                    eng_lr,
                );
                self.engram_t = et;
            }
            self.opt_t = t;
        }
        self.engram_grads.clear();
        if !grads_zeroed {
            k_zero(&dev, &self.g_gpu, total)?;
        }
        dev.sync()?;
        Ok((start.elapsed().as_secs_f64(), norm, finite))
    }

    /// Bytes this engine holds on the GPU (weights, grads, activations, scratch).
    pub fn reserved_bytes(&self) -> usize {
        let (nt, d) = (self.nt, self.cfg.dim);
        let mlp = self.cfg.mlp_hidden;
        let n_eff = self.cfg.effective_layers();
        let f = 4usize;
        2 * self.offs.total * f
            + (n_eff + 1) * nt * d * f
            + 30 * nt * d * f
            + 5 * nt * mlp * f
            + self.batch * self.cfg.chunked_ce_tokens.min(self.seq) * self.cfg.vocab * f
    }
}

fn row_mean(rows: &[f32], d: usize) -> Vec<f64> {
    use rayon::prelude::*;
    let n = rows.len() / d;
    let acc = rows
        .par_chunks(d * 256)
        .map(|blk| {
            let mut a = vec![0f64; d];
            for r in blk.chunks_exact(d) {
                for j in 0..d {
                    a[j] += r[j] as f64;
                }
            }
            a
        })
        .reduce(
            || vec![0f64; d],
            |mut a, b| {
                for j in 0..d {
                    a[j] += b[j];
                }
                a
            },
        );
    acc.into_iter().map(|v| v / n as f64).collect()
}

/// Sparse Adam (the Python client's `_EngramAdam`) over the rows with gradients.
#[allow(clippy::too_many_arguments)]
fn sparse_adam_rows(
    table: &mut [f32],
    grads: &mut HashMap<u32, Vec<f32>>,
    slot_of_row: &mut [i32],
    m_rows: &mut Vec<Vec<f32>>,
    v_rows: &mut Vec<Vec<f32>>,
    dim: usize,
    t: u64,
    lr_in: f32,
) {
    use crate::params::{ENG_BETA1, ENG_BETA2, ENG_EPS};
    use rayon::prelude::*;
    let bc1 = 1.0 - ENG_BETA1.powf(t as f32);
    let bc2 = 1.0 - ENG_BETA2.powf(t as f32);
    let lr = lr_in / bc1;
    let mut work: Vec<(usize, usize, Vec<f32>, Vec<f32>, Vec<f32>)> = grads
        .drain()
        .map(|(row, g)| {
            let r = row as usize;
            let slot = if slot_of_row[r] < 0 {
                let s = m_rows.len();
                slot_of_row[r] = s as i32;
                m_rows.push(vec![0f32; dim]);
                v_rows.push(vec![0f32; dim]);
                s
            } else {
                slot_of_row[r] as usize
            };
            let m = std::mem::take(&mut m_rows[slot]);
            let v = std::mem::take(&mut v_rows[slot]);
            (r, slot, g, m, v)
        })
        .collect();
    work.par_iter_mut().for_each(|(_, _, g, m, v)| {
        for j in 0..dim {
            let gv = g[j];
            let mv = ENG_BETA1 * m[j] + (1.0 - ENG_BETA1) * gv;
            let vv = ENG_BETA2 * v[j] + (1.0 - ENG_BETA2) * gv * gv;
            m[j] = mv;
            v[j] = vv;
            g[j] = (mv / ((vv / bc2).sqrt() + ENG_EPS)) * lr;
        }
    });
    for (r, _, step, _, _) in &work {
        let row = &mut table[r * dim..(r + 1) * dim];
        for j in 0..dim {
            row[j] -= step[j];
        }
    }
    for (_, slot, _, m, v) in work {
        m_rows[slot] = m;
        v_rows[slot] = v;
    }
}
