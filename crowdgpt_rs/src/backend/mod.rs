//! Cross-platform GPU backend for the CrowdGPT training step.
//!
//! The engine talks only to [`Device`], [`Buf`] and [`Arg`]. Concrete backends
//! live in `cuda`, `rocm` and `metal` and implement the small [`Backend`] trait
//! below. Everything the training loop needs is intentionally narrow:
//!
//! * flat `f32` device buffers and views,
//! * host/device copies and memset,
//! * SGEMM / strided-batched SGEMM,
//! * kernel launches by name with pointer + scalar arguments.
//!
//! Numerical format support is expressed at the engine level as
//! [`Precision::Fp32`] or [`Precision::Bf16`].  In bf16 mode the engine keeps
//! the same f32 buffers and performs explicit round-to-nearest-even to bf16 at
//! the exact points where PyTorch autocast inserts a bf16 cast.  This is
//! numerically identical to autocast matmuls (bf16 inputs, f32 accumulate, bf16
//! output) on every backend and, on GPUs without bf16 tensor cores (e.g.
//! Pascal), also the fastest path. Where the backend has a native bf16 GEMM
//! ([`Backend::native_bf16_gemm`], CUDA or supported ROCm devices) the
//! linear layers and the LM head pass f32 operands to
//! [`Backend::gemm_bf16_ld`], which rounds them to packed bf16 and runs the
//! product on the tensor cores with f32 accumulation.

use anyhow::{Result, anyhow};
use std::any::Any;
use std::fmt;
use std::sync::Arc;

#[cfg(target_os = "linux")]
pub mod cuda;
#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(target_os = "linux")]
pub mod rocm;

pub const KERNEL_NAMES: &[&str] = &[
    "k_zero",
    "k_copy",
    "k_scale",
    "k_add_inplace",
    "k_add_out",
    "k_add_scaled",
    "k_embed_add",
    "k_embed_bwd",
    "k_rope_fwd",
    "k_rope_bwd_flat",
    "k_kv_expand",
    "k_expand_flat",
    "k_k_reduce_rope_bwd_flat",
    "k_v_reduce_flat",
    "k_oh_to_flat",
    "k_flat_to_oh",
    "k_ln_fwd",
    "k_ln_bwd_dx",
    "k_ln_bwd_params",
    "k_softmax_causal",
    "k_softmax_causal_bwd",
    "k_swiglu_fwd",
    "k_swiglu_bwd",
    "k_ce_grad",
    "k_sumsq",
    "k_pack_rows",
    "k_unpack_rows",
    "k_bf16_round",
    "k_copy_round_bf16",
    "k_add_round_bf16",
    "k_mul_out",
    "k_mul_inplace",
    "k_exp_vec",
    "k_rmsnorm_fwd",
    "k_rmsnorm_bwd_dx",
    "k_rmsnorm_bwd_w",
    "k_rope_interleaved_fwd",
    "k_rope_interleaved_bwd_flat",
    "k_l2norm_fwd",
    "k_l2norm_bwd_dx",
    "k_unit_lower_inv",
    "k_silu_fwd",
    "k_silu_bwd",
    "k_sigmoid_fwd",
    "k_lincomb",
    "k_vres_mix_fwd",
    "k_vres_mix_bwd",
    "k_bias_add_round",
    "k_sum_rows",
    "k_tanh1",
    "k_scale_vec",
    "k_dot",
    "k_gate_bwd",
    "k_emb_gather",
    "k_scale_flat_scalar",
    "k_engram_grad_scatter",
    "k_dn_pack_hd",
    "k_dn_pack_s",
    "k_dn_unpack_hd",
    "k_dn_cumsum",
    "k_dn_decay",
    "k_dn_build_a",
    "k_dn_rhs",
    "k_dn_mul_decay_mat",
    "k_dn_scale_rows",
    "k_dn_kdecay",
    "k_dn_sub",
    "k_logsigmoid_clamp8",
    "k_logsigmoid_clamp8_bwd",
    "k_bt_to_bht",
    "k_bht_to_bt",
    "k_reduce_heads_hm",
    "k_make_rope_tables",
    "k_dn_scatter_add_hd",
    "k_dn_pack_chunk_hd",
    "k_dn_pack_chunk_s",
    "k_dn_scatter_chunk_hd_add",
    "k_dn_scatter_chunk_s_add",
    "k_dn_revcumsum",
    "k_sigmoid_bwd",
    "k_add_row_broadcast",
    "k_pack_mtp_rows",
    "k_unpack_mtp_add",
    "k_ce_z_grad",
    "k_dn_gdiff_grad",
    "k_dn_decay_from_da",
    "k_dn_beta_from_da",
    "k_neg",
    "k_dn_mul",
    "k_dn_qscaled_grad",
    "k_dn_kdecay_grad_plain",
    "k_dn_gdiff_nonstrict_grad",
    "k_dn_gend_grad",
    "k_dn_cdec_dot",
    "k_dn_add_last",
    "k_dn_a_decay_grad",
    "k_dn_mask_mat",
    "k_neg_copy",
    "k_dn_unpack_s_add",
    "k_zero_chunk_tail",
    "k_dn_rhs_bwd",
    "k_dn_kd_ef",
    "k_dn_kd_add_dk",
    "k_dn_chunk_decay",
    "k_dn_kdec_grad_final",
    "k_dn_unpack_chunk_hd",
    "k_dn_state_update",
    "k_dn_state_update_strided",
];

/// Faster kernels from kernels.cu that the CUDA and ROCm backends load when
/// present. Metal does not have them: callers ask [`Device::has_kernel`] and
/// fall back to a kernel of [`KERNEL_NAMES`].
pub const EXTRA_KERNEL_NAMES: &[&str] = &[
    "k_rmsnorm_bwd_w_part",
    "k_rmsnorm_bwd_w_fin",
    "k_rmsnorm_fwd_wr",
    "k_rmsnorm_bwd_dx_wr",
    "k_l2norm_fwd_wr",
    "k_l2norm_bwd_dx_wr",
    "k_round_add_bf16",
    "k_dn_recur_fwd",
    "k_dn_recur_bwd",
    "k_gqa_qk_prep",
    "k_gqa_v_prep",
    "k_dn_l2_prep",
    "k_dn_g_prep",
    "k_dn_out",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum BackendKind {
    Cuda,
    Rocm,
    Metal,
}

impl BackendKind {
    /// Value sent in `X-Client-Backend` (matches official client.py).
    pub fn header_name(self) -> &'static str {
        match self {
            BackendKind::Cuda => "CUDA",
            BackendKind::Rocm => "ROCM",
            BackendKind::Metal => "MPS",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            BackendKind::Cuda => "CUDA",
            BackendKind::Rocm => "ROCm",
            BackendKind::Metal => "Metal",
        }
    }
}

/// Training numeric mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Fp32,
    Bf16,
}

impl Precision {
    pub fn label(self) -> &'static str {
        match self {
            Precision::Fp32 => "fp32",
            Precision::Bf16 => "bf16",
        }
    }
}

/// Kernel argument understood by all backends.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub enum Arg {
    /// Device pointer (absolute address, already offset for views).
    Ptr(u64),
    I32(i32),
    U32(u32),
    I64(i64),
    F32(f32),
}

impl Arg {
    pub fn buf(b: &Buf) -> Arg {
        Arg::Ptr(b.ptr())
    }
}

/// Backing storage shared by a buffer and all its views.
pub(crate) struct Alloc {
    /// Backend-specific token base (CUDA/ROCm device pointer, Metal buffer token).
    pub(crate) base: u64,
    pub(crate) dev: Device,
    #[allow(dead_code)]
    pub(crate) bytes: usize,
    #[allow(dead_code)]
    pub(crate) native: Box<dyn Any + Send + Sync>,
}

impl Alloc {
    fn token(&self, byte_offset: usize) -> u64 {
        self.dev.inner.make_ptr(self.base, byte_offset)
    }
}

impl Drop for Alloc {
    fn drop(&mut self) {
        if let Err(e) = self.dev.inner.free_raw(self.base) {
            eprintln!("[backend] free {:#x} failed: {e}", self.base);
        }
    }
}

/// A contiguous device buffer, or a contiguous view into one.
#[derive(Clone)]
pub struct Buf {
    alloc: Arc<Alloc>,
    offset: usize, // in bytes
    len: usize,    // in f32 elements
}

impl fmt::Debug for Buf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Buf(len={}, off={})", self.len, self.offset)
    }
}

#[allow(dead_code)]
impl Buf {
    pub fn alloc(dev: &Device, len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(4)
            .ok_or_else(|| anyhow!("buffer size overflow: {len} f32"))?;
        dev.inner.alloc(dev, bytes)
    }

    #[doc(hidden)]
    pub fn from_parts(
        dev: Device,
        base: u64,
        bytes: usize,
        offset: usize,
        len: usize,
        native: Box<dyn Any + Send + Sync>,
    ) -> Self {
        Buf {
            alloc: Arc::new(Alloc {
                base,
                dev,
                bytes,
                native,
            }),
            offset,
            len,
        }
    }

    /// Number of f32 elements.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Backend-specific address token for element 0 of this view.
    pub fn ptr(&self) -> u64 {
        self.alloc.token(self.offset)
    }

    pub fn base_ptr(&self) -> u64 {
        self.alloc.base
    }

    pub(crate) fn byte_offset(&self) -> usize {
        self.offset
    }

    pub(crate) fn bytes(&self) -> usize {
        self.len * 4
    }

    pub fn slice(&self, range: std::ops::Range<usize>) -> Buf {
        assert!(range.start <= range.end && range.end <= self.len);
        Buf {
            alloc: self.alloc.clone(),
            offset: self.offset + range.start * 4,
            len: range.end - range.start,
        }
    }

    pub fn slice_mut(&mut self, range: std::ops::Range<usize>) -> Buf {
        self.slice(range)
    }

    pub fn split_at(&self, mid: usize) -> (Buf, Buf) {
        (self.slice(0..mid), self.slice(mid..self.len))
    }

    pub fn split_at_mut(&mut self, mid: usize) -> (Buf, Buf) {
        (self.slice(0..mid), self.slice(mid..self.len))
    }
}

/// Persistent per-layer saved buffers for fused Metal Gated DeltaNet (`gdn_v6`,
/// `cs=64, hd=96, fp32`), populated by forward and consumed by backward.
#[allow(dead_code)]
pub(crate) struct MetalDnState {
    pub q_n: Buf,
    pub k_n: Buf,
    pub v_c: Buf,
    pub g_c: Buf,
    pub a_c: Buf,
    pub q_inv: Buf,
    pub k_inv: Buf,
    pub g_cum: Buf,
    pub bt: Buf,
    pub dec: Buf,
    pub q_sc: Buf,
    pub k_end: Buf,
    pub kk: Buf,
    pub a_inv: Buf,
    pub w_all: Buf,
    pub u_all: Buf,
    pub u_adj: Buf,
    pub s_hist: Buf,
    pub o_sum: Buf,
    pub o_rstd: Buf,
}

impl MetalDnState {
    pub(crate) fn new(dev: &Device, b: usize, nh: usize, t: usize) -> Result<Self> {
        const CS: usize = 64;
        const HD: usize = 96;
        let n = t / CS;
        let bh = b * nh;
        let bhn = bh * n;
        let cd = bhn * CS * HD;
        let cc = bhn * CS * CS;
        let rows = bhn * CS;
        Ok(Self {
            q_n: dev.alloc_uninit(cd)?,
            k_n: dev.alloc_uninit(cd)?,
            v_c: dev.alloc_uninit(cd)?,
            g_c: dev.alloc_uninit(cd)?,
            a_c: dev.alloc_uninit(rows)?,
            q_inv: dev.alloc_uninit(rows)?,
            k_inv: dev.alloc_uninit(rows)?,
            g_cum: dev.alloc_uninit(rows)?,
            bt: dev.alloc_uninit(rows)?,
            dec: dev.alloc_uninit(bhn)?,
            q_sc: dev.alloc_uninit(cd)?,
            k_end: dev.alloc_uninit(cd)?,
            kk: dev.alloc_uninit(cc)?,
            a_inv: dev.alloc_uninit(cc)?,
            w_all: dev.alloc_uninit(cd)?,
            u_all: dev.alloc_uninit(cd)?,
            u_adj: dev.alloc_uninit(cd)?,
            s_hist: dev.alloc_uninit(bhn * HD * HD)?,
            o_sum: dev.alloc_uninit(cd)?,
            o_rstd: dev.alloc_uninit(rows)?,
        })
    }
}

/// Ephemeral workspace buffers for `Backend::metal_deltanet_fwd`.
#[allow(dead_code)]
pub(crate) struct MetalDnFwdScratch {
    pub rhs_w: Buf,
    pub rhs_u: Buf,
    pub o_state: Buf,
    pub qk: Buf,
    pub o_local: Buf,
}

/// Ephemeral workspace buffers for `Backend::metal_deltanet_bwd`.
#[allow(dead_code)]
pub(crate) struct MetalDnBwdScratch {
    pub do_c: Buf,
    pub dw_part: Buf,
    pub dq_sc: Buf,
    pub ds_from_o: Buf,
    pub dm_qk: Buf,
    pub qk_raw: Buf,
    pub m_qk: Buf,
    pub dqk_raw: Buf,
    pub dg_qk: Buf,
    pub du_from_o: Buf,
    pub dq_in: Buf,
    pub dk_in: Buf,
    pub ds_hist: Buf,
    pub du_adj: Buf,
    pub dk_end: Buf,
    pub d_dec: Buf,
    pub dw: Buf,
    pub drhs_w: Buf,
    pub drhs_u: Buf,
    pub dbt_a: Buf,
    pub dg_a: Buf,
}

/// Implemented by each concrete backend.
#[allow(dead_code)]
pub trait Backend: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn name(&self) -> String;
    fn compute_cap(&self) -> Option<(i32, i32)>;
    fn supports_bf16(&self) -> bool;
    /// Whether `name` (one of [`EXTRA_KERNEL_NAMES`]) can be launched.
    fn has_kernel(&self, _name: &str) -> bool {
        false
    }
    /// Version string for benchmark JSON (`"12.4"`, `"7.0"`, `"metal"`...).
    fn version(&self) -> String;

    /// Allocate `bytes` (rounded up to at least 4) on the device and return a
    /// zero-length buffer token owning the allocation.
    fn alloc(&self, dev: &Device, bytes: usize) -> Result<Buf>;
    /// Translate `(base, byte_offset)` into a launch argument token.
    fn make_ptr(&self, base: u64, offset: usize) -> u64;
    /// Release an allocation made by [`Backend::alloc`].
    fn free_raw(&self, base: u64) -> Result<()>;
    fn copy_htod(&self, buf: &Buf, src: &[f32]) -> Result<()>;
    fn copy_raw_htod(&self, buf: &Buf, bytes: &[u8]) -> Result<()>;
    fn copy_dtoh(&self, buf: &Buf, dst: &mut [f32]) -> Result<()>;
    fn copy_dtod(&self, dst: &Buf, src: &Buf) -> Result<()>;
    fn memset_zero(&self, buf: &Buf) -> Result<()>;
    fn sync(&self) -> Result<()>;
    /// (free bytes, total bytes)
    fn mem_info(&self) -> (u64, u64);
    /// (free bytes, total bytes) as the driver reports them, without the
    /// allocator's cached blocks that [`Backend::mem_info`] counts as free.
    fn mem_info_driver(&self) -> (u64, u64) {
        self.mem_info()
    }
    /// Return cached free blocks to the driver (backends with a block cache).
    fn trim_cache(&self) {}
    /// High-water mark of device memory held by this process's allocator
    /// (live plus cached blocks), when the backend tracks it.
    fn peak_reserved_bytes(&self) -> Option<u64> {
        None
    }
    /// Restart the high-water mark from the current reservation.
    fn reset_peak_reserved(&self) {}
    /// (bytes in live blocks, their high-water mark since the last
    /// [`Backend::reset_peak_live`]), when the backend has a block cache.
    fn live_bytes(&self) -> Option<(u64, u64)> {
        None
    }
    /// Restart the live high-water mark from the bytes live now.
    fn reset_peak_live(&self) {}
    /// `CROWDGPT_KPROF`: per-key (calls, total GPU ms) since the last call,
    /// slowest first; `None` when profiling is off or unsupported.
    fn kprof_take(&self) -> Option<Vec<(String, u64, f64)>> {
        None
    }

    fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[Arg],
    ) -> Result<()>;

    /// Row-major GEMM: C[m,n] = alpha * op(A) * op(B) + beta * C.
    /// `op_a=false`: A is [m,k]; `op_a=true`: A is [k,m].
    /// `op_b=false`: B is [k,n]; `op_b=true`: B is [n,k].
    /// Leading dimensions (`lda`, `ldb`, `ldc`) are row strides in elements.
    #[allow(clippy::too_many_arguments)]
    fn gemm_ld(
        &self,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        lda: usize,
        b: &Buf,
        ldb: usize,
        beta: f32,
        c: &Buf,
        ldc: usize,
    ) -> Result<()>;

    /// Row-major GEMM with tightly packed matrices.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        b: &Buf,
        beta: f32,
        c: &Buf,
    ) -> Result<()> {
        self.gemm_ld(
            op_a,
            op_b,
            m,
            n,
            k,
            alpha,
            a,
            if op_a { m } else { k },
            b,
            if op_b { k } else { n },
            beta,
            c,
            n,
        )
    }

    /// True when [`Backend::gemm_bf16_ld`] runs on the GPU's bf16 GEMM path
    /// (tensor cores). When false, callers keep the f32 SGEMM emulation.
    fn native_bf16_gemm(&self) -> bool {
        false
    }

    /// True when the GPU says it shares the host's memory (an integrated GPU,
    /// Apple silicon). See [`Device::unified_memory`].
    fn integrated(&self) -> bool {
        false
    }

    /// Native bf16 GEMMs only: keep a bf16 copy of the `len` f32 values at
    /// `ptr`. A GEMM operand that lies inside it is read from the copy rather
    /// than converted again. With `now` the copy is made at once, otherwise
    /// at its first use, and again at the first use after
    /// [`Backend::bf16_copy_stale`]. The f32 values must not change while the
    /// copy is in use and not stale. `None`: no copy (bf16 GEMMs are not
    /// native, or there is no memory for it); GEMMs then convert as before.
    fn bf16_copy_add(&self, _ptr: u64, _len: usize, _now: bool) -> Result<Option<u64>> {
        Ok(None)
    }

    /// The f32 values of copy `id` changed: make the copy again at its next use.
    fn bf16_copy_stale(&self, _id: u64) {}

    /// Drop copy `id`.
    fn bf16_copy_remove(&self, _id: u64) {}

    /// Row-major C = alpha * op(bf16(A)) * op(bf16(B)) + beta * C: A and B are
    /// f32 buffers rounded to bf16 (round-to-nearest-even) on the way in, the
    /// products accumulate in f32 and C stays f32. That is an autocast matmul
    /// before its output cast. Only called when `native_bf16_gemm()` is true.
    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_ld(
        &self,
        _op_a: bool,
        _op_b: bool,
        _m: usize,
        _n: usize,
        _k: usize,
        _alpha: f32,
        _a: &Buf,
        _lda: usize,
        _b: &Buf,
        _ldb: usize,
        _beta: f32,
        _c: &Buf,
        _ldc: usize,
    ) -> Result<()> {
        Err(anyhow!("bf16 GEMM is not available on this backend"))
    }

    /// Optional fused causal GQA FlashAttention (fp32, unexpanded KV, flat O).
    fn has_flash_attn_gqa(&self, _hd: usize, _t: usize, _bf16: bool) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_attn_gqa_fwd(
        &self,
        _q: &Buf,
        _k: &Buf,
        _v: &Buf,
        _o_flat: &Buf,
        _lse: &Buf,
        _b: usize,
        _t: usize,
        _nh: usize,
        _nkv: usize,
        _dh: usize,
    ) -> Result<()> {
        Err(anyhow!(
            "flash_attn_gqa_fwd is not available on this backend"
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_attn_gqa_bwd(
        &self,
        _q: &Buf,
        _k: &Buf,
        _v: &Buf,
        _o_flat: &Buf,
        _lse: &Buf,
        _do_flat: &Buf,
        _dq: &Buf,
        _dk: &Buf,
        _dv: &Buf,
        _g_hm: &Buf,
        _delta: &Buf,
        _s_buf: &Buf,
        _dp_buf: &Buf,
        _dk_t: &Buf,
        _dv_t: &Buf,
        _b: usize,
        _t: usize,
        _nh: usize,
        _nkv: usize,
        _dh: usize,
        _bl: usize,
        _grp: usize,
    ) -> Result<()> {
        Err(anyhow!(
            "flash_attn_gqa_bwd is not available on this backend"
        ))
    }

    /// Optional fused Metal Gated DeltaNet (`gdn_v6`, fp32, cs=64, hd=96).
    fn has_metal_deltanet(
        &self,
        _cs: usize,
        _hd: usize,
        _t: usize,
        _rms_eps: f32,
        _bf16: bool,
    ) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn metal_deltanet_fwd(
        &self,
        _q_flat: &Buf,
        _k_flat: &Buf,
        _v_flat: &Buf,
        _g_flat: &Buf,
        _alpha_flat: &Buf,
        _beta_flat: &Buf,
        _o_norm_w: &Buf,
        _out_flat: &Buf,
        _st: &MetalDnState,
        _tmp: &MetalDnFwdScratch,
        _b: usize,
        _t: usize,
        _nh: usize,
    ) -> Result<()> {
        Err(anyhow!(
            "metal_deltanet_fwd is not available on this backend"
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn metal_deltanet_bwd(
        &self,
        _d_out_flat: &Buf,
        _o_norm_w: &Buf,
        _dq_flat: &Buf,
        _dk_flat: &Buf,
        _dv_flat: &Buf,
        _dg_flat: &Buf,
        _d_alpha_flat: &Buf,
        _d_beta_flat: &Buf,
        _d_onorm_w: &Buf,
        _st: &MetalDnState,
        _tmp: &MetalDnBwdScratch,
        _b: usize,
        _t: usize,
        _nh: usize,
    ) -> Result<()> {
        Err(anyhow!(
            "metal_deltanet_bwd is not available on this backend"
        ))
    }

    /// Optional BF16 accelerated attention with packed FP32 result buffers.
    fn native_bf16_attention(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn bgemm_bf16(
        &self,
        batch: usize,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        stride_a: usize,
        b: &Buf,
        stride_b: usize,
        beta: f32,
        c: &Buf,
        stride_c: usize,
    ) -> Result<()> {
        self.bgemm(
            batch, op_a, op_b, m, n, k, alpha, a, stride_a, b, stride_b, beta, c, stride_c,
        )
    }

    /// Strided-batched GEMM with explicit leading dimensions; strides and
    /// leading dimensions are in elements.
    #[allow(clippy::too_many_arguments)]
    fn bgemm_ld(
        &self,
        batch: usize,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        lda: usize,
        stride_a: usize,
        b: &Buf,
        ldb: usize,
        stride_b: usize,
        beta: f32,
        c: &Buf,
        ldc: usize,
        stride_c: usize,
    ) -> Result<()>;

    /// Strided-batched GEMM with tightly packed matrices.
    #[allow(clippy::too_many_arguments)]
    fn bgemm(
        &self,
        batch: usize,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        stride_a: usize,
        b: &Buf,
        stride_b: usize,
        beta: f32,
        c: &Buf,
        stride_c: usize,
    ) -> Result<()> {
        self.bgemm_ld(
            batch,
            op_a,
            op_b,
            m,
            n,
            k,
            alpha,
            a,
            if op_a { m } else { k },
            stride_a,
            b,
            if op_b { k } else { n },
            stride_b,
            beta,
            c,
            n,
            stride_c,
        )
    }
}

/// Handle to the selected accelerator.
#[derive(Clone)]
pub struct Device {
    pub(crate) inner: Arc<dyn Backend>,
}

/// A bf16 copy of device memory that native bf16 GEMMs read (see
/// [`Device::bf16_copy`]). Dropping it frees the copy.
pub struct Bf16Copy {
    // Keep lazy conversion sources alive until their registration is removed.
    _source: Buf,
    dev: Device,
    id: u64,
}

impl Bf16Copy {
    /// The f32 values changed: the copy is made again at its next use.
    pub fn stale(&self) {
        self.dev.inner.bf16_copy_stale(self.id);
    }
}

impl Drop for Bf16Copy {
    fn drop(&mut self) {
        self.dev.inner.bf16_copy_remove(self.id);
    }
}

#[allow(dead_code)]
impl Device {
    /// Open the best available backend. `CROWDGPT_BACKEND` may force
    /// `cuda`, `rocm` or `metal`.
    pub fn new() -> Result<Self> {
        let req = std::env::var("CROWDGPT_BACKEND")
            .unwrap_or_else(|_| "auto".into())
            .trim()
            .to_ascii_lowercase();
        match req.as_str() {
            "cuda" => Self::cuda(),
            "rocm" | "hip" => Self::rocm(),
            "metal" | "mps" => Self::metal(),
            "" | "auto" => {
                #[cfg(target_os = "macos")]
                {
                    return Self::metal();
                }
                #[cfg(target_os = "linux")]
                {
                    match Self::cuda() {
                        Ok(d) => return Ok(d),
                        Err(e) => {
                            if let Ok(d) = Self::rocm() {
                                return Ok(d);
                            }
                            return Err(e.context("no CUDA or ROCm device available"));
                        }
                    }
                }
                #[allow(unreachable_code)]
                Err(anyhow!("no supported GPU backend on this platform"))
            }
            other => Err(anyhow!(
                "unknown CROWDGPT_BACKEND={other:?} (expected auto|cuda|rocm|metal)"
            )),
        }
    }

    #[cfg(target_os = "linux")]
    pub fn cuda() -> Result<Self> {
        Ok(Self {
            inner: Arc::new(cuda::CudaBackend::new()?),
        })
    }

    #[cfg(not(target_os = "linux"))]
    pub fn cuda() -> Result<Self> {
        Err(anyhow!("CUDA backend is only built on Linux"))
    }

    #[cfg(target_os = "linux")]
    pub fn rocm() -> Result<Self> {
        rocm::RocmBackend::device()
    }

    #[cfg(not(target_os = "linux"))]
    pub fn rocm() -> Result<Self> {
        Err(anyhow!("ROCm backend is only built on Linux"))
    }

    #[cfg(target_os = "macos")]
    pub fn metal() -> Result<Self> {
        Ok(Self {
            inner: Arc::new(metal::MetalBackend::new()?),
        })
    }

    #[cfg(not(target_os = "macos"))]
    pub fn metal() -> Result<Self> {
        Err(anyhow!("Metal backend is only built on macOS"))
    }

    pub fn kind(&self) -> BackendKind {
        self.inner.kind()
    }

    pub fn name(&self) -> String {
        self.inner.name()
    }

    pub fn compute_capability(&self) -> Option<(i32, i32)> {
        self.inner.compute_cap()
    }

    pub fn supports_bf16(&self) -> bool {
        self.inner.supports_bf16()
    }

    pub fn has_kernel(&self, name: &str) -> bool {
        self.inner.has_kernel(name)
    }

    pub fn backend_version(&self) -> String {
        self.inner.version()
    }

    #[track_caller]
    pub fn alloc(&self, len: usize) -> Result<Buf> {
        ALLOC_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(len as u64 * 4, std::sync::atomic::Ordering::Relaxed);
        if crate::env_flag("CROWDGPT_TRACE_ALLOC_ALL") {
            let loc = std::panic::Location::caller();
            eprintln!("[alloc-all] {} {}:{}", len, loc.file(), loc.line());
        }
        if crate::env_flag("CROWDGPT_TRACE_ALLOC") && len >= (1 << 20) {
            let loc = std::panic::Location::caller();
            eprintln!(
                "[alloc] {:>9.1} MiB {}:{}",
                len as f64 * 4.0 / 1048576.0,
                loc.file(),
                loc.line()
            );
        }
        let mut b = Buf::alloc(self, len)?;
        self.memset_zero(&b)?;
        let _ = &mut b;
        Ok(b)
    }

    pub fn alloc_zeros(&self, len: usize) -> Result<Buf> {
        self.alloc(len)
    }

    /// Allocate without zeroing, for a buffer every element of which is
    /// written before it is read. CROWDGPT_POISON_ALLOC=1 fills it with NaN
    /// instead, so a read before the write shows up as a NaN loss or gradient.
    #[track_caller]
    pub fn alloc_uninit(&self, len: usize) -> Result<Buf> {
        static POISON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *POISON.get_or_init(|| crate::env_flag("CROWDGPT_POISON_ALLOC")) {
            let b = self.alloc(len)?;
            self.launch(
                "k_scale",
                (len.div_ceil(256).clamp(1, 4096) as u32, 1, 1),
                (256, 1, 1),
                &[Arg::buf(&b), Arg::I64(len as i64), Arg::F32(f32::NAN)],
            )?;
            return Ok(b);
        }
        ALLOC_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(len as u64 * 4, std::sync::atomic::Ordering::Relaxed);
        Buf::alloc(self, len)
    }

    pub fn copy_htod(&self, buf: &Buf, src: &[f32]) -> Result<()> {
        assert!(src.len() <= buf.len(), "copy_htod: dst too small");
        self.inner.copy_htod(buf, src)
    }

    pub fn copy_dtoh(&self, buf: &Buf, dst: &mut [f32]) -> Result<()> {
        assert!(dst.len() <= buf.len(), "copy_dtoh: src too small");
        self.inner.copy_dtoh(buf, dst)
    }

    pub fn clone_htod(&self, src: &[f32]) -> Result<Buf> {
        let b = self.alloc(src.len())?;
        self.copy_htod(&b, src)?;
        Ok(b)
    }

    pub fn clone_dtoh(&self, buf: &Buf) -> Result<Vec<f32>> {
        let mut v = vec![0f32; buf.len()];
        self.copy_dtoh(buf, &mut v)?;
        Ok(v)
    }

    pub fn memcpy_htod(&self, src: &[f32], dst: &Buf) -> Result<()> {
        self.copy_htod(dst, src)
    }

    /// Copy 32-bit integer host data into a device buffer. The backend treats
    /// buffers as untyped byte storage; the f32 copy path is byte-identical.
    pub fn memcpy_htod_i32(&self, src: &[i32], dst: &Buf) -> Result<()> {
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
        self.inner.copy_raw_htod(dst, bytes)
    }

    pub fn memcpy_dtoh(&self, src: &Buf, dst: &mut [f32]) -> Result<()> {
        self.copy_dtoh(src, dst)
    }

    pub fn copy_dtod(&self, dst: &Buf, src: &Buf) -> Result<()> {
        self.inner.copy_dtod(dst, src)
    }

    pub fn memset_zero(&self, buf: &Buf) -> Result<()> {
        self.inner.memset_zero(buf)
    }

    pub fn sync(&self) -> Result<()> {
        self.inner.sync()
    }

    /// Release the allocator's cached free blocks, e.g. after a round's engine
    /// is dropped, so the next model build sees all free memory.
    pub fn trim_cache(&self) {
        self.inner.trim_cache()
    }

    /// See [`Backend::peak_reserved_bytes`].
    pub fn peak_reserved_bytes(&self) -> Option<u64> {
        self.inner.peak_reserved_bytes()
    }

    /// See [`Backend::reset_peak_reserved`].
    pub fn reset_peak_reserved(&self) {
        self.inner.reset_peak_reserved()
    }

    /// See [`Backend::live_bytes`].
    pub fn live_bytes(&self) -> Option<(u64, u64)> {
        self.inner.live_bytes()
    }

    /// See [`Backend::reset_peak_live`].
    pub fn reset_peak_live(&self) {
        self.inner.reset_peak_live()
    }

    /// Drop the kernel timings gathered so far (`CROWDGPT_KPROF`).
    /// Take the kernel timings gathered since the last reset or drain.
    pub fn kprof_drain(&self) -> Option<Vec<(String, u64, f64)>> {
        self.inner.kprof_take()
    }

    pub fn kprof_reset(&self) {
        let _ = self.inner.kprof_take();
    }

    /// Print the kernel timings gathered since the last reset, divided by
    /// `per` (e.g. the number of timed micro-steps), to stderr.
    pub fn kprof_report(&self, title: &str, per: usize, wall_s: f64) {
        let Some(rows) = self.inner.kprof_take() else {
            return;
        };
        let per = per.max(1) as f64;
        let total: f64 = rows.iter().map(|r| r.2).sum();
        eprintln!(
            "kernel profile: {title} (per step: GPU busy {:.1} ms of {:.1} ms wall)",
            total / per,
            wall_s * 1e3 / per
        );
        eprintln!(
            "  {:>9} {:>6} {:>8} {:>9}  kernel",
            "ms/step", "%", "calls", "us/call"
        );
        let mut by_kind: std::collections::BTreeMap<String, f64> = Default::default();
        for (k, n, ms) in &rows {
            let kind = k.split_whitespace().next().unwrap_or("").to_string();
            *by_kind
                .entry(if kind.starts_with("sgemm") || kind.starts_with("gemm") {
                    kind
                } else {
                    "other kernels".into()
                })
                .or_default() += ms;
            if *ms / total < 0.002 {
                continue;
            }
            eprintln!(
                "  {:9.2} {:5.1}% {:8.0} {:9.1}  {k}",
                ms / per,
                ms / total * 100.0,
                *n as f64 / per,
                ms * 1e3 / *n as f64
            );
        }
        for (k, ms) in by_kind {
            eprintln!(
                "  total {k}: {:.1} ms/step ({:.1}%)",
                ms / per,
                ms / total * 100.0
            );
        }
    }

    /// Driver-reported (free bytes, total bytes), excluding cached blocks.
    pub fn mem_info_driver(&self) -> (u64, u64) {
        self.inner.mem_info_driver()
    }

    /// (free bytes, total bytes), counting the allocator's cached blocks as free.
    pub fn mem_info(&self) -> (u64, u64) {
        self.inner.mem_info()
    }

    /// (free GiB, total GiB)
    pub fn mem_info_gb(&self) -> (f64, f64) {
        let (free, total) = self.inner.mem_info();
        (
            free as f64 / 1024.0f64.powi(3),
            total as f64 / 1024.0f64.powi(3),
        )
    }

    pub fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[Arg],
    ) -> Result<()> {
        self.inner.launch(name, grid, block, args)
    }

    pub fn info(&self) -> String {
        let (free, _) = self.mem_info_gb();
        format!("{} (free {:.0} MiB)", self.name(), free * 1024.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        b: &Buf,
        beta: f32,
        c: &Buf,
    ) -> Result<()> {
        self.inner.gemm(op_a, op_b, m, n, k, alpha, a, b, beta, c)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_ld(
        &self,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        lda: usize,
        b: &Buf,
        ldb: usize,
        beta: f32,
        c: &Buf,
        ldc: usize,
    ) -> Result<()> {
        let lda = if lda == 0 {
            if op_a { m } else { k }
        } else {
            lda
        };
        let ldb = if ldb == 0 {
            if op_b { k } else { n }
        } else {
            ldb
        };
        let ldc = if ldc == 0 { n } else { ldc };
        self.inner
            .gemm_ld(op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
    }

    /// See [`Backend::native_bf16_gemm`].
    pub fn native_bf16_gemm(&self) -> bool {
        self.inner.native_bf16_gemm()
    }

    /// Whether device memory is host memory, so that host allocations take
    /// from what [`Device::mem_info_driver`] reports free: an integrated GPU,
    /// or one whose memory is at least 80% of the RAM (ROCm APUs expose most
    /// of it as VRAM).
    pub fn unified_memory(&self) -> bool {
        if self.inner.integrated() {
            return true;
        }
        let (_, total) = self.inner.mem_info_driver();
        ram_total_bytes().is_some_and(|ram| total as f64 >= 0.8 * ram as f64)
    }

    /// A bf16 copy of the first `len` values of `buf` for native bf16 GEMMs
    /// (see [`Backend::bf16_copy_add`]); it is dropped with the guard.
    pub fn bf16_copy(&self, buf: &Buf, len: usize, now: bool) -> Result<Option<Bf16Copy>> {
        assert!(len <= buf.len(), "bf16 copy longer than its buffer");
        Ok(self
            .inner
            .bf16_copy_add(buf.ptr(), len, now)?
            .map(|id| Bf16Copy {
                _source: buf.clone(),
                dev: self.clone(),
                id,
            }))
    }

    /// See [`Backend::gemm_bf16_ld`]; leading dimension 0 means tightly packed.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_ld(
        &self,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        lda: usize,
        b: &Buf,
        ldb: usize,
        beta: f32,
        c: &Buf,
        ldc: usize,
    ) -> Result<()> {
        let lda = if lda == 0 {
            if op_a { m } else { k }
        } else {
            lda
        };
        let ldb = if ldb == 0 {
            if op_b { k } else { n }
        } else {
            ldb
        };
        let ldc = if ldc == 0 { n } else { ldc };
        self.inner
            .gemm_bf16_ld(op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
    }

    /// [`Device::gemm_bf16_ld`] when `bf16` is set, else [`Device::gemm_ld`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_ld_as(
        &self,
        bf16: bool,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        lda: usize,
        b: &Buf,
        ldb: usize,
        beta: f32,
        c: &Buf,
        ldc: usize,
    ) -> Result<()> {
        if bf16 {
            self.gemm_bf16_ld(op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
        } else {
            self.gemm_ld(op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nn(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        b: &Buf,
        beta: f32,
        c: &Buf,
    ) -> Result<()> {
        self.gemm(false, false, m, n, k, alpha, a, b, beta, c)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        b: &Buf,
        beta: f32,
        c: &Buf,
    ) -> Result<()> {
        self.gemm(false, true, m, n, k, alpha, a, b, beta, c)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tn(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        b: &Buf,
        beta: f32,
        c: &Buf,
    ) -> Result<()> {
        self.gemm(true, false, m, n, k, alpha, a, b, beta, c)
    }

    pub(crate) fn has_flash_attn_gqa(&self, hd: usize, t: usize, bf16: bool) -> bool {
        self.inner.has_flash_attn_gqa(hd, t, bf16)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flash_attn_gqa_fwd(
        &self,
        q: &Buf,
        k: &Buf,
        v: &Buf,
        o_flat: &Buf,
        lse: &Buf,
        b: usize,
        t: usize,
        nh: usize,
        nkv: usize,
        dh: usize,
    ) -> Result<()> {
        self.inner
            .flash_attn_gqa_fwd(q, k, v, o_flat, lse, b, t, nh, nkv, dh)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flash_attn_gqa_bwd(
        &self,
        q: &Buf,
        k: &Buf,
        v: &Buf,
        o_flat: &Buf,
        lse: &Buf,
        do_flat: &Buf,
        dq: &Buf,
        dk: &Buf,
        dv: &Buf,
        b: usize,
        t: usize,
        nh: usize,
        nkv: usize,
        dh: usize,
    ) -> Result<()> {
        let bl = 512usize.min(t);
        let g_rep = nh / nkv;
        let bkvh = b * nkv;
        let n_grp = if b * nh >= 32 && bl >= 512 && bkvh.is_multiple_of(2) {
            2
        } else {
            1
        };
        let grp = bkvh / n_grp;
        let bh_g = grp * g_rep;
        let g_hm = self.alloc_uninit(b * nh * t * dh)?;
        let delta = self.alloc_uninit(b * nh * t)?;
        let s_buf = self.alloc_uninit(bh_g * bl * bl)?;
        let dp_buf = self.alloc_uninit(bh_g * bl * bl)?;
        let dk_t = self.alloc_uninit(bh_g * bl * dh)?;
        let dv_t = self.alloc_uninit(bh_g * bl * dh)?;
        self.inner.flash_attn_gqa_bwd(
            q, k, v, o_flat, lse, do_flat, dq, dk, dv, &g_hm, &delta, &s_buf, &dp_buf, &dk_t,
            &dv_t, b, t, nh, nkv, dh, bl, grp,
        )
    }

    pub(crate) fn has_metal_deltanet(
        &self,
        cs: usize,
        hd: usize,
        t: usize,
        rms_eps: f32,
        bf16: bool,
    ) -> bool {
        self.inner.has_metal_deltanet(cs, hd, t, rms_eps, bf16)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn metal_deltanet_fwd(
        &self,
        q_flat: &Buf,
        k_flat: &Buf,
        v_flat: &Buf,
        g_flat: &Buf,
        alpha_flat: &Buf,
        beta_flat: &Buf,
        o_norm_w: &Buf,
        out_flat: &Buf,
        st: &MetalDnState,
        b: usize,
        t: usize,
        nh: usize,
    ) -> Result<()> {
        let bhn = b * nh * (t / 64);
        let tmp = MetalDnFwdScratch {
            rhs_w: self.alloc_uninit(bhn * 64 * 96)?,
            rhs_u: self.alloc_uninit(bhn * 64 * 96)?,
            o_state: self.alloc_uninit(bhn * 64 * 96)?,
            qk: self.alloc_uninit(bhn * 64 * 64)?,
            o_local: self.alloc_uninit(bhn * 64 * 96)?,
        };
        self.inner.metal_deltanet_fwd(
            q_flat, k_flat, v_flat, g_flat, alpha_flat, beta_flat, o_norm_w, out_flat, st, &tmp, b,
            t, nh,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn metal_deltanet_bwd(
        &self,
        d_out_flat: &Buf,
        o_norm_w: &Buf,
        dq_flat: &Buf,
        dk_flat: &Buf,
        dv_flat: &Buf,
        dg_flat: &Buf,
        d_alpha_flat: &Buf,
        d_beta_flat: &Buf,
        d_onorm_w: &Buf,
        st: &MetalDnState,
        b: usize,
        t: usize,
        nh: usize,
    ) -> Result<()> {
        let bhn = b * nh * (t / 64);
        let cd = bhn * 64 * 96;
        let cc = bhn * 64 * 64;
        let dd = bhn * 96 * 96;
        let rows = bhn * 64;
        let tmp = MetalDnBwdScratch {
            do_c: self.alloc_uninit(cd)?,
            dw_part: self.alloc_uninit(bhn * 96)?,
            dq_sc: self.alloc_uninit(cd)?,
            ds_from_o: self.alloc_uninit(dd)?,
            dm_qk: self.alloc_uninit(cc)?,
            qk_raw: self.alloc_uninit(cc)?,
            m_qk: self.alloc_uninit(cc)?,
            dqk_raw: self.alloc_uninit(cc)?,
            dg_qk: self.alloc_uninit(rows)?,
            du_from_o: self.alloc_uninit(cd)?,
            dq_in: self.alloc_uninit(cd)?,
            dk_in: self.alloc_uninit(cd)?,
            ds_hist: self.alloc_uninit(dd)?,
            du_adj: self.alloc_uninit(cd)?,
            dk_end: self.alloc_uninit(cd)?,
            d_dec: self.alloc_uninit(bhn)?,
            dw: self.alloc_uninit(cd)?,
            drhs_w: self.alloc_uninit(cd)?,
            drhs_u: self.alloc_uninit(cd)?,
            dbt_a: self.alloc_uninit(rows)?,
            dg_a: self.alloc_uninit(rows)?,
        };
        self.inner.metal_deltanet_bwd(
            d_out_flat,
            o_norm_w,
            dq_flat,
            dk_flat,
            dv_flat,
            dg_flat,
            d_alpha_flat,
            d_beta_flat,
            d_onorm_w,
            st,
            &tmp,
            b,
            t,
            nh,
        )
    }

    pub(crate) fn native_bf16_attention(&self) -> bool {
        self.inner.native_bf16_attention()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_gemm(
        &self,
        bf16: bool,
        batch: usize,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        stride_a: usize,
        b: &Buf,
        stride_b: usize,
        beta: f32,
        c: &Buf,
        stride_c: usize,
    ) -> Result<()> {
        if bf16 {
            self.inner.bgemm_bf16(
                batch, op_a, op_b, m, n, k, alpha, a, stride_a, b, stride_b, beta, c, stride_c,
            )
        } else {
            self.bgemm(
                batch, op_a, op_b, m, n, k, alpha, a, stride_a, b, stride_b, beta, c, stride_c,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bgemm(
        &self,
        batch: usize,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        stride_a: usize,
        b: &Buf,
        stride_b: usize,
        beta: f32,
        c: &Buf,
        stride_c: usize,
    ) -> Result<()> {
        self.inner.bgemm(
            batch, op_a, op_b, m, n, k, alpha, a, stride_a, b, stride_b, beta, c, stride_c,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bgemm_ld(
        &self,
        batch: usize,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        lda: usize,
        stride_a: usize,
        b: &Buf,
        ldb: usize,
        stride_b: usize,
        beta: f32,
        c: &Buf,
        ldc: usize,
        stride_c: usize,
    ) -> Result<()> {
        let lda = if lda == 0 {
            if op_a { m } else { k }
        } else {
            lda
        };
        let ldb = if ldb == 0 {
            if op_b { k } else { n }
        } else {
            ldb
        };
        let ldc = if ldc == 0 { n } else { ldc };
        self.inner.bgemm_ld(
            batch, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc,
            stride_c,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bgemm_nn(
        &self,
        batch: usize,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        stride_a: usize,
        b: &Buf,
        stride_b: usize,
        beta: f32,
        c: &Buf,
        stride_c: usize,
    ) -> Result<()> {
        self.bgemm(
            batch, false, false, m, n, k, alpha, a, stride_a, b, stride_b, beta, c, stride_c,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bgemm_nt(
        &self,
        batch: usize,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        stride_a: usize,
        b: &Buf,
        stride_b: usize,
        beta: f32,
        c: &Buf,
        stride_c: usize,
    ) -> Result<()> {
        self.bgemm(
            batch, false, true, m, n, k, alpha, a, stride_a, b, stride_b, beta, c, stride_c,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bgemm_tn(
        &self,
        batch: usize,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &Buf,
        stride_a: usize,
        b: &Buf,
        stride_b: usize,
        beta: f32,
        c: &Buf,
        stride_c: usize,
    ) -> Result<()> {
        self.bgemm(
            batch, true, false, m, n, k, alpha, a, stride_a, b, stride_b, beta, c, stride_c,
        )
    }
}

/// Physical RAM from `/proc/meminfo` (Linux), if known.
pub fn ram_total_bytes() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()?
        .lines()
        .find(|l| l.starts_with("MemTotal:"))?
        .split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()
        .map(|kb| kb * 1024)
}

/// Number and total bytes of `Device::alloc` calls since start (profiling).
pub static ALLOC_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ALLOC_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Blocks a backend's allocator cache took from and gave back to the driver
/// since start (profiling): what its cache missed.
pub static DRIVER_ALLOCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static DRIVER_FREES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
mod bf16_copy_tests {
    use super::Device;

    fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// GEMMs that read bf16 copies give the bits of GEMMs that convert their
    /// operands, and a stale copy is made again. Needs a CUDA GPU:
    /// `cargo test --release bf16_copies -- --ignored` (forces cuBLAS bf16
    /// GEMMs, also on cards older than Ampere).
    #[test]
    #[ignore]
    fn bf16_copies_match_converted_operands() {
        // SAFETY: set before the device opens; no other test reads it.
        unsafe { std::env::set_var("CROWDGPT_BF16_GEMM", "native") };
        let Ok(dev) = Device::new() else {
            eprintln!("no GPU: skipped");
            return;
        };
        if !dev.native_bf16_gemm() {
            eprintln!("no native bf16 GEMM: skipped");
            return;
        }
        let (m, n, k) = (192usize, 320usize, 256usize);
        let up = |v: &[f32]| {
            let b = dev.alloc(v.len()).unwrap();
            dev.memcpy_htod(v, &b).unwrap();
            b
        };
        let a = up(&rand_vec(m * k, 1));
        let w_host = rand_vec(4 * n * k, 2);
        let w = up(&w_host);
        let c = dev.alloc(m * n).unwrap();
        // y = a @ w[n0..n0+n]^T, w sliced like a vocab chunk of the embedding.
        let gemm = |a: &super::Buf, wb: &super::Buf| {
            dev.gemm_bf16_ld(false, true, m, n, k, 1.0, a, k, wb, k, 0.0, &c, n)
                .unwrap();
            dev.clone_dtoh(&c).unwrap()
        };
        let w1 = w.slice(n * k..2 * n * k);
        let want = gemm(&a, &w1);

        // Copy of a made now, copy of w made at first use; w used through a slice.
        let ca = dev.bf16_copy(&a, m * k, true).unwrap().unwrap();
        let cw = dev.bf16_copy(&w, 4 * n * k, false).unwrap().unwrap();
        assert_eq!(gemm(&a, &w1), want, "GEMM through bf16 copies");

        // The copy is what the GEMM reads: changing w without marking it
        // stale keeps the old result; after stale() the new values count.
        let w_new = rand_vec(4 * n * k, 3);
        dev.memcpy_htod(&w_new, &w).unwrap();
        assert_eq!(gemm(&a, &w1), want, "the GEMM read the copy");
        cw.stale();
        let got_new = gemm(&a, &w1);
        drop(cw);
        let want_new = gemm(&a, &w1);
        assert_eq!(got_new, want_new, "stale copy made again");
        assert_ne!(want_new, want);
        drop(ca);

        // A strided slice of a copied matrix, as the head reads the logits
        // gradient: g[rows, vocab], GEMM over columns v0..v0+n.
        let vocab = 4 * n;
        let g = up(&rand_vec(m * vocab, 4));
        let v0 = 2 * n;
        let gs = g.slice(v0..(m - 1) * vocab + v0 + n);
        let x = up(&rand_vec(m * k, 5));
        let dw = dev.alloc(n * k).unwrap();
        let tn = || {
            dev.gemm_bf16_ld(true, false, n, k, m, 1.0, &gs, vocab, &x, k, 0.0, &dw, k)
                .unwrap();
            dev.clone_dtoh(&dw).unwrap()
        };
        let want = tn();
        let cg = dev.bf16_copy(&g, m * vocab, true).unwrap().unwrap();
        assert_eq!(tn(), want, "strided slice of a copy");
        drop(cg);
        assert_eq!(tn(), want, "after the copy is dropped");
    }
}
