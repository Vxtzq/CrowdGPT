//! Apple Metal backend.
//!
//! Buffers use unified `StorageModeShared` memory, so host/device copies are
//! `memcpy` calls and the GPU sees the same address space. Compute kernels come
//! from `kernels.metal`, compiled at startup with `newLibraryWithSource`.
//! Dense and strided-batched fp32 GEMMs run through MLX Steel `simdgroup_matrix`
//! compute shaders (`metal_steel_gemm.metal`), allowing GEMMs and elementwise
//! kernels to share one batched `MTLComputeCommandEncoder` without MPS encoder
//! transitions.

use anyhow::{Result, anyhow};
use metal::objc::rc::autoreleasepool;
use metal::*;
use objc::runtime::{Object, Sel};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

#[inline]
unsafe fn objc_msg0<T: objc::Message, R: 'static>(obj: *const T, sel: &str) -> R {
    unsafe { objc::__send_message(obj, Sel::register(sel), ()).expect("objc message send failed") }
}

use super::{Arg, Backend, BackendKind, Buf, MetalDnBwdScratch, MetalDnFwdScratch, MetalDnState};

// Pack a buffer allocation id in the high 24 bits (up to ~16.7M live buffers)
// and a byte offset in the low 40 bits (up to 1 TiB per buffer). Freed ids are
// recycled so long training runs cannot wrap the id space.
const OFFSET_BITS: u32 = 40;
const OFFSET_MASK: u64 = (1u64 << OFFSET_BITS) - 1;
const MAX_BUFFER_ID: u64 = (1u64 << (64 - OFFSET_BITS)) - 1;

/// Commit the active command buffer after this many weighted operations so the
/// GPU starts executing promptly while keeping command-buffer overhead low.
const CB_MAX_OPS: usize = 16;

/// Metal-only fast kernels compiled from `kernels.metal` and queried via `has_kernel`.
const METAL_EXTRA_KERNEL_NAMES: &[&str] = &[
    "k_bmm_ce_z_grad",
    "k_sum_batch_f4",
    "k_adamw_f32",
    "k_emb_row_mean",
    "k_emb_center",
];

const FAST_GEMM_NAMES: [&str; 3] = [
    "fast_gemm_64x64_nn",
    "fast_gemm_64x64_nt",
    "fast_gemm_64x64_tn",
];

const STEEL_GEMM_NAMES: [[&str; 4]; 2] = [
    [
        "steel_gemm_64x64_nn",
        "steel_gemm_64x64_nt",
        "steel_gemm_64x64_tn",
        "steel_gemm_64x64_tt",
    ],
    [
        "steel_gemm_64x32_nn",
        "steel_gemm_64x32_nt",
        "steel_gemm_64x32_tn",
        "steel_gemm_64x32_tt",
    ],
];

#[repr(C)]
#[derive(Clone, Copy)]
struct SteelGemmParams {
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    ldd: i32,
    tiles_n: i32,
    tiles_m: i32,
    swizzle_log: i32,
    use_c: i32,
    alpha: f32,
    beta: f32,
    batch_stride_a: i64,
    batch_stride_b: i64,
    batch_stride_d: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FlashAttnParams {
    b: i32,
    h: i32,
    d: i32,
    ql: i32,
    kl: i32,
    gqa_factor: i32,
    scale: f32,
    nq: i32,
    nk: i32,
    nq_aligned: i32,
    nk_aligned: i32,
    ql_rem: i32,
    kl_rem: i32,
    ql_off: i32,
    q_strides: [i64; 3],
    k_strides: [i64; 3],
    v_strides: [i64; 3],
    o_strides: [i64; 3],
}
const _: () = assert!(std::mem::size_of::<FlashAttnParams>() == 152);

#[repr(C)]
#[derive(Clone, Copy)]
struct VjpPrepParams {
    h: u32,
    t: u32,
}
const _: () = assert!(std::mem::size_of::<VjpPrepParams>() == 8);

#[repr(C)]
#[derive(Clone, Copy)]
struct BwdV4Params {
    bl: u32,
    t_len: u32,
    g_rep: u32,
    i0: u32,
    j0: u32,
    g0_kv: u32,
    is_diag: u32,
    add_out: u32,
    scale: f32,
    _pad: u32,
}
const _: () = assert!(std::mem::size_of::<BwdV4Params>() == 40);

struct FlashAttnPipelines {
    fwd_d96: ComputePipelineState,
    vjp_prep: ComputePipelineState,
    bwd_p: ComputePipelineState,
    bwd_ds: ComputePipelineState,
    bwd_nn: ComputePipelineState,
    bwd_tn: ComputePipelineState,
    vjp_reduce_set: ComputePipelineState,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnParams {
    n: u32,
    h: u32,
    b: u32,
    bhn: u32,
}
const _: () = assert!(std::mem::size_of::<GdnParams>() == 16);

struct DeltaNetPipelines {
    in_prep: ComputePipelineState,
    wy_inv_fast: ComputePipelineState,
    dual_out_nn: ComputePipelineState,
    dual_out_tn: ComputePipelineState,
    state_fwd: ComputePipelineState,
    state_bwd: ComputePipelineState,
    qk_causal_fused: ComputePipelineState,
    out_fuse: ComputePipelineState,
    out_bwd: ComputePipelineState,
    sum_rows_d96: ComputePipelineState,
    bwd_qk_elem: ComputePipelineState,
    ddec_dot: ComputePipelineState,
    neg_nt_64x48: ComputePipelineState,
    da_dual_k: ComputePipelineState,
    bwd_wy_elem: ComputePipelineState,
    in_bwd: ComputePipelineState,
}

/// Size-bucketed `MTLBuffer` reuse pool and 24-bit handle table.
///
/// Mirrors CUDA's `BlockCache`: freed buffers stay in a size-keyed free list
/// and allocations reuse the smallest cached block at most 1/8 larger. Every
/// GPU op runs serially on the single `MTLCommandQueue`, so handing a freed
/// buffer to subsequent GPU work is hazard-free, while CPU copies synchronize
/// the queue before touching `contents()`.
struct BufferPool<T = Buffer> {
    live: HashMap<u64, (T, usize)>,
    free: BTreeMap<usize, Vec<T>>,
    free_ids: Vec<u64>,
    next_id: u64,
    live_bytes: usize,
    cached_bytes: usize,
    peak_live: usize,
    peak_reserved: usize,
    disabled: bool,
}

impl<T> BufferPool<T> {
    fn new(disabled: bool) -> Self {
        Self {
            live: HashMap::new(),
            free: BTreeMap::new(),
            free_ids: Vec::new(),
            next_id: 1,
            live_bytes: 0,
            cached_bytes: 0,
            peak_live: 0,
            peak_reserved: 0,
            disabled,
        }
    }

    fn alloc_id(&mut self) -> Result<u64> {
        if let Some(id) = self.free_ids.pop() {
            return Ok(id);
        }
        if self.next_id > MAX_BUFFER_ID {
            return Err(anyhow!("Metal buffer id space exhausted"));
        }
        let id = self.next_id;
        self.next_id += 1;
        Ok(id)
    }

    fn take(&mut self, size: usize) -> Option<T> {
        let v = self.free.get_mut(&size)?;
        let buf = v.pop()?;
        if v.is_empty() {
            self.free.remove(&size);
        }
        self.cached_bytes -= size;
        Some(buf)
    }

    fn take_fit(&mut self, bytes: usize, max: usize) -> Option<(T, usize)> {
        let size = *self.free.range(bytes..=max).next()?.0;
        self.take(size).map(|buf| (buf, size))
    }

    fn insert_live(&mut self, buf: T, size: usize) -> Result<u64> {
        let id = self.alloc_id()?;
        self.live.insert(id, (buf, size));
        self.live_bytes += size;
        self.peak_live = self.peak_live.max(self.live_bytes);
        self.peak_reserved = self.peak_reserved.max(self.live_bytes + self.cached_bytes);
        Ok(id)
    }

    /// Remove a live handle and return either `None` (stashed in the free list)
    /// or `Some(buf)` when the cache is disabled and the caller should drop it.
    fn release_live(&mut self, id: u64) -> Option<T> {
        let (buf, size) = self.live.remove(&id)?;
        self.free_ids.push(id);
        self.live_bytes -= size;
        if self.disabled {
            Some(buf)
        } else {
            self.free.entry(size).or_default().push(buf);
            self.cached_bytes += size;
            None
        }
    }

    /// Evict cached blocks (smallest `>= bytes` first, then largest) until
    /// `stop` returns true or the cache is empty. Returns the number of evicted
    /// buffers.
    fn evict_until(&mut self, bytes: usize, mut stop: impl FnMut(&Self) -> bool) -> usize {
        let mut sizes: Vec<usize> = self.free.keys().rev().copied().collect();
        if let Some(i) = sizes.iter().rposition(|&s| s >= bytes) {
            let s = sizes.remove(i);
            sizes.insert(0, s);
        }
        let mut freed = 0usize;
        for s in sizes {
            while let Some(buf) = self.take(s) {
                drop(buf);
                freed += 1;
                if stop(self) {
                    return freed;
                }
            }
        }
        freed
    }

    fn release_all(&mut self) -> usize {
        let mut freed = 0usize;
        for (_, bufs) in std::mem::take(&mut self.free) {
            freed += bufs.len();
            drop(bufs);
        }
        self.cached_bytes = 0;
        freed
    }
}

fn pack_ptr(base: u64, offset: usize) -> u64 {
    (base << OFFSET_BITS) | ((offset as u64) & OFFSET_MASK)
}

fn unpack_ptr(token: u64) -> (u64, u64) {
    (token >> OFFSET_BITS, token & OFFSET_MASK)
}

/// Serialized command-buffer and compute-encoder batching state.
struct StreamState {
    cb: Option<CommandBuffer>,
    compute: Option<ComputeCommandEncoder>,
    last_pipe: usize,
    ops_in_cb: usize,
    pending: Vec<CommandBuffer>,
}

impl StreamState {
    fn new() -> Self {
        Self {
            cb: None,
            compute: None,
            last_pipe: 0,
            ops_in_cb: 0,
            pending: Vec::new(),
        }
    }

    fn end_compute(&mut self) {
        if let Some(enc) = self.compute.take() {
            enc.end_encoding();
        }
        self.last_pipe = 0;
    }

    fn commit_current(&mut self) {
        self.end_compute();
        if let Some(cb) = self.cb.take() {
            cb.commit();
            self.pending
                .retain(|c| c.status() != MTLCommandBufferStatus::Completed);
            self.pending.push(cb);
            self.ops_in_cb = 0;
        }
    }

    fn ensure_cb(&mut self, queue: &CommandQueue) -> &CommandBufferRef {
        if self.cb.is_none() {
            self.cb = Some(queue.new_command_buffer().to_owned());
        }
        self.cb.as_deref().unwrap()
    }

    fn ensure_compute(&mut self, queue: &CommandQueue) -> &ComputeCommandEncoderRef {
        if self.cb.is_none() {
            self.cb = Some(queue.new_command_buffer().to_owned());
        }
        if self.compute.is_none() {
            let enc = self
                .cb
                .as_deref()
                .unwrap()
                .new_compute_command_encoder()
                .to_owned();
            self.compute = Some(enc);
            self.last_pipe = 0;
        }
        self.compute.as_deref().unwrap()
    }

    fn bump_ops(&mut self, weight: usize) {
        self.ops_in_cb += weight;
        if self.ops_in_cb >= CB_MAX_OPS {
            self.commit_current();
        }
    }

    fn wait_all(&mut self) {
        self.commit_current();
        let cbs = std::mem::take(&mut self.pending);
        for cb in cbs {
            cb.wait_until_completed();
            if cb.status() == MTLCommandBufferStatus::Error {
                let desc = unsafe {
                    let err: *mut Object = objc_msg0(&*cb, "error");
                    if err.is_null() {
                        "unknown Metal error".to_string()
                    } else {
                        let s: *mut Object = objc_msg0(err, "localizedDescription");
                        if s.is_null() {
                            "Metal error".to_string()
                        } else {
                            let cstr: *const std::ffi::c_char = objc_msg0(s, "UTF8String");
                            std::ffi::CStr::from_ptr(cstr)
                                .to_string_lossy()
                                .into_owned()
                        }
                    }
                };
                eprintln!("[metal] command buffer error: {desc}");
            }
        }
    }
}

impl Drop for StreamState {
    fn drop(&mut self) {
        self.end_compute();
        if let Some(cb) = self.cb.take() {
            cb.commit();
            cb.wait_until_completed();
        }
        for cb in self.pending.drain(..) {
            cb.wait_until_completed();
        }
    }
}

/// `CROWDGPT_KPROF`: per-op GPU timing via `MTLCommandBuffer` `GPUStartTime` /
/// `GPUEndTime`. Only active when `CROWDGPT_KPROF` is set; normal runs keep full
/// command-buffer and compute-encoder batching.
#[derive(Default)]
struct KProf {
    pending: Vec<(String, CommandBuffer)>,
    acc: HashMap<String, (u64, f64)>,
}

impl KProf {
    fn push(&mut self, key: String, cb: CommandBuffer) {
        self.pending.push((key, cb));
        if self.pending.len() >= 2048 {
            self.resolve();
        }
    }

    fn resolve(&mut self) {
        let pending = std::mem::take(&mut self.pending);
        if let Some((_, last)) = pending.last() {
            last.wait_until_completed();
        }
        for (key, cb) in pending {
            cb.wait_until_completed();
            let (start, end): (f64, f64) = unsafe {
                let s: f64 = objc_msg0(&*cb, "GPUStartTime");
                let e: f64 = objc_msg0(&*cb, "GPUEndTime");
                (s, e)
            };
            let ms = if end > start {
                (end - start) * 1e3
            } else {
                0.0
            };
            let ent = self.acc.entry(key).or_insert((0, 0.0));
            ent.0 += 1;
            ent.1 += ms;
        }
    }
}

fn gemm_kprof_key(
    kind: &str,
    batch: usize,
    op_a: bool,
    op_b: bool,
    m: usize,
    n: usize,
    k: usize,
) -> String {
    let ta = if op_a { 'T' } else { 'N' };
    let tb = if op_b { 'T' } else { 'N' };
    if batch > 1 {
        format!("{kind} {ta}{tb} {batch}x{m}x{n}x{k}")
    } else {
        format!("{kind} {ta}{tb} {m}x{n}x{k}")
    }
}

pub struct MetalBackend {
    device: Device,
    queue: CommandQueue,
    pipelines: HashMap<&'static str, ComputePipelineState>,
    /// Precompiled MLX Steel fp32 GEMM pipelines: `[0=64x64, 1=64x32][op_a*2 + op_b]`.
    steel_gemm: [[ComputePipelineState; 4]; 2],
    /// Direct-Morton aligned 64x64x16 fp32 GEMM pipelines: `[0=NN, 1=NT, 2=TN]`.
    fast_gemm: [ComputePipelineState; 3],
    /// Precompiled FlashAttention (MLX Steel forward + bwd_v4 fused backward, D=96).
    flash_attn: FlashAttnPipelines,
    /// Precompiled Gated DeltaNet (`gdn_v6`, cs=64, hd=96, fp32).
    deltanet: DeltaNetPipelines,
    /// Tiny dummy buffer bound in place of `Arg::Ptr(0)` so Metal API validation
    /// never sees a nil buffer slot on kernels with optional output pointers.
    null_buf: Buffer,
    buffers: Mutex<BufferPool>,
    stream: Mutex<StreamState>,
    kprof: Option<Mutex<KProf>>,
    kprof_shapes: bool,
    name: String,
}

impl MetalBackend {
    pub fn new() -> Result<Self> {
        let device = Device::system_default().ok_or_else(|| anyhow!("no Metal device"))?;
        let queue = device.new_command_queue();
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);

        let src = include_str!("../kernels.metal");
        let library = device
            .new_library_with_source(src, &opts)
            .map_err(|e| anyhow!("Metal shader compile failed: {e}"))?;
        let mut pipelines = HashMap::new();
        for &name in super::KERNEL_NAMES {
            let func = library
                .get_function(name, None)
                .map_err(|e| anyhow!("Metal function {name}: {e}"))?;
            let pipe = device
                .new_compute_pipeline_state_with_function(&func)
                .map_err(|e| anyhow!("Metal pipeline {name}: {e}"))?;
            pipelines.insert(name, pipe);
        }
        for &name in super::EXTRA_KERNEL_NAMES
            .iter()
            .chain(METAL_EXTRA_KERNEL_NAMES.iter())
        {
            if let Ok(func) = library.get_function(name, None) {
                let pipe = device
                    .new_compute_pipeline_state_with_function(&func)
                    .map_err(|e| anyhow!("Metal pipeline {name}: {e}"))?;
                pipelines.insert(name, pipe);
            }
        }

        let gemm_src = include_str!("metal_steel_gemm.metal");
        let gemm_lib = device
            .new_library_with_source(gemm_src, &opts)
            .map_err(|e| anyhow!("Metal Steel GEMM compile failed: {e}"))?;
        let build_tile = |names: [&str; 4]| -> Result<[ComputePipelineState; 4]> {
            let mut v = Vec::with_capacity(4);
            for name in names {
                let func = gemm_lib
                    .get_function(name, None)
                    .map_err(|e| anyhow!("Metal Steel GEMM function {name}: {e}"))?;
                let pipe = device
                    .new_compute_pipeline_state_with_function(&func)
                    .map_err(|e| anyhow!("Metal Steel GEMM pipeline {name}: {e}"))?;
                v.push(pipe);
            }
            Ok(v.try_into().unwrap())
        };
        let steel_gemm = [
            build_tile(STEEL_GEMM_NAMES[0])?,
            build_tile(STEEL_GEMM_NAMES[1])?,
        ];
        let fast_gemm: [ComputePipelineState; 3] = {
            let mut v = Vec::with_capacity(3);
            for name in FAST_GEMM_NAMES {
                let func = gemm_lib
                    .get_function(name, None)
                    .map_err(|e| anyhow!("Metal fast GEMM function {name}: {e}"))?;
                let pipe = device
                    .new_compute_pipeline_state_with_function(&func)
                    .map_err(|e| anyhow!("Metal fast GEMM pipeline {name}: {e}"))?;
                v.push(pipe);
            }
            v.try_into().unwrap()
        };

        let fa_src = include_str!("metal_flash_attn.metal");
        let fa_lib = device
            .new_library_with_source(fa_src, &opts)
            .map_err(|e| anyhow!("Metal FlashAttention compile failed: {e}"))?;
        let fa_pipe = |name: &str| -> Result<ComputePipelineState> {
            let func = fa_lib
                .get_function(name, None)
                .map_err(|e| anyhow!("Metal FlashAttention function {name}: {e}"))?;
            device
                .new_compute_pipeline_state_with_function(&func)
                .map_err(|e| anyhow!("Metal FlashAttention pipeline {name}: {e}"))
        };
        let flash_attn = FlashAttnPipelines {
            fwd_d96: fa_pipe("mlx_flash_attn_fwd_d96")?,
            vjp_prep: fa_pipe("sdpa_vjp_prep_d96")?,
            bwd_p: fa_pipe("bwd_fused_p_64x64")?,
            bwd_ds: fa_pipe("bwd_fused_ds_64x64")?,
            bwd_nn: fa_pipe("bwd_nn_64x48")?,
            bwd_tn: fa_pipe("bwd_tn_64x48")?,
            vjp_reduce_set: fa_pipe("sdpa_vjp_reduce_set_d96")?,
        };

        let dn_src = include_str!("metal_deltanet.metal");
        let dn_lib = device
            .new_library_with_source(dn_src, &opts)
            .map_err(|e| anyhow!("Metal DeltaNet compile failed: {e}"))?;
        let dn_pipe = |name: &str| -> Result<ComputePipelineState> {
            let func = dn_lib
                .get_function(name, None)
                .map_err(|e| anyhow!("Metal DeltaNet function {name}: {e}"))?;
            device
                .new_compute_pipeline_state_with_function(&func)
                .map_err(|e| anyhow!("Metal DeltaNet pipeline {name}: {e}"))
        };
        let deltanet = DeltaNetPipelines {
            in_prep: dn_pipe("gdn_in_prep")?,
            wy_inv_fast: dn_pipe("gdn_wy_inv_fast")?,
            dual_out_nn: dn_pipe("gdn_dual_out_nn")?,
            dual_out_tn: dn_pipe("gdn_dual_out_tn")?,
            state_fwd: dn_pipe("gdn_state_fwd")?,
            state_bwd: dn_pipe("gdn_state_bwd")?,
            qk_causal_fused: dn_pipe("gdn_qk_causal_fused")?,
            out_fuse: dn_pipe("gdn_out_fuse")?,
            out_bwd: dn_pipe("gdn_out_bwd")?,
            sum_rows_d96: dn_pipe("gdn_sum_rows_d96")?,
            bwd_qk_elem: dn_pipe("gdn_bwd_qk_elem")?,
            ddec_dot: dn_pipe("gdn_ddec_dot")?,
            neg_nt_64x48: dn_pipe("gdn_neg_nt_64x48")?,
            da_dual_k: dn_pipe("gdn_da_dual_k")?,
            bwd_wy_elem: dn_pipe("gdn_bwd_wy_elem")?,
            in_bwd: dn_pipe("gdn_in_bwd")?,
        };

        let name = device.name().to_string();
        let null_buf = device.new_buffer(16, MTLResourceOptions::StorageModeShared);
        let kprof_on = crate::env_flag("CROWDGPT_KPROF");
        let kprof_shapes = std::env::var("CROWDGPT_KPROF").is_ok_and(|v| v.trim() == "2");
        Ok(Self {
            device,
            queue,
            pipelines,
            steel_gemm,
            fast_gemm,
            flash_attn,
            deltanet,
            null_buf,
            buffers: Mutex::new(BufferPool::new(crate::env_flag("CROWDGPT_NO_ALLOC_CACHE"))),
            stream: Mutex::new(StreamState::new()),
            kprof: kprof_on.then(|| Mutex::new(KProf::default())),
            kprof_shapes,
            name,
        })
    }

    fn wait_pending(&self) {
        self.stream.lock().unwrap().wait_all();
    }

    fn buffer(&self, id: u64) -> Result<Buffer> {
        self.buffers
            .lock()
            .unwrap()
            .live
            .get(&id)
            .map(|(b, _)| b.clone())
            .ok_or_else(|| anyhow!("unknown Metal buffer {id}"))
    }

    fn record_kprof(&self, key: impl FnOnce() -> String, cb: Option<CommandBuffer>) {
        if let (Some(cb), Some(kp)) = (cb, self.kprof.as_ref()) {
            kp.lock().unwrap().push(key(), cb);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn steel_gemm_launch(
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
        strided: bool,
    ) -> Result<()> {
        if m == 0 || n == 0 || (strided && batch == 0) {
            return Ok(());
        }
        let batch = if strided { batch } else { 1 };
        let (ba, bb, bc) = {
            let pool = self.buffers.lock().unwrap();
            let get = |id: u64| -> Result<Buffer> {
                pool.live
                    .get(&id)
                    .map(|(buf, _)| buf.clone())
                    .ok_or_else(|| anyhow!("unknown Metal buffer {id}"))
            };
            (get(a.base_ptr())?, get(b.base_ptr())?, get(c.base_ptr())?)
        };

        // Pick BN=32 when N is narrow or a multiple of 32 but not 64 (e.g. head_dim=96).
        let narrow =
            n <= 32 || (!n.is_multiple_of(64) && n.is_multiple_of(32)) || (m <= 32 && n <= 1536);
        let op_idx = (usize::from(op_a) << 1) | usize::from(op_b);
        let aligned_fast = !narrow
            && op_idx < 3
            && m >= 64
            && n >= 64
            && k >= 16
            && m.is_multiple_of(64)
            && n.is_multiple_of(64)
            && k.is_multiple_of(16)
            && lda.is_multiple_of(4)
            && ldb.is_multiple_of(4)
            && ldc.is_multiple_of(2)
            && (a.offset & 15) == 0
            && (b.offset & 15) == 0
            && (c.offset & 7) == 0
            && (!strided
                || (stride_a.is_multiple_of(4)
                    && stride_b.is_multiple_of(4)
                    && stride_c.is_multiple_of(2)))
            && alpha == 1.0
            && (beta == 0.0 || beta == 1.0);
        let bm = 64usize;
        let bn = if narrow { 32usize } else { 64usize };
        let tiles_m = m.div_ceil(bm);
        let tiles_n = n.div_ceil(bn);
        let swizzle_log: usize = if batch == 1 && tiles_m >= 8 && tiles_n >= 8 && aligned_fast {
            2
        } else if (batch == 1 && tiles_m >= 4 && tiles_n >= 4)
            || (batch > 1 && tiles_m >= 8 && tiles_n >= 8 && aligned_fast)
        {
            1
        } else {
            0
        };
        let grid_x = (tiles_n << swizzle_log) as u64;
        let grid_y = tiles_m.div_ceil(1 << swizzle_log) as u64;
        let grid_z = batch as u64;

        let params = SteelGemmParams {
            m: m as i32,
            n: n as i32,
            k: k as i32,
            lda: lda as i32,
            ldb: ldb as i32,
            ldd: ldc as i32,
            tiles_n: tiles_n as i32,
            tiles_m: tiles_m as i32,
            swizzle_log: swizzle_log as i32,
            use_c: i32::from(beta != 0.0),
            alpha,
            beta,
            batch_stride_a: if strided { stride_a as i64 } else { 0 },
            batch_stride_b: if strided { stride_b as i64 } else { 0 },
            batch_stride_d: if strided { stride_c as i64 } else { 0 },
        };

        let pipe = if aligned_fast {
            &self.fast_gemm[op_idx]
        } else {
            &self.steel_gemm[usize::from(narrow)][op_idx]
        };
        let grid_size = MTLSize {
            width: grid_x,
            height: grid_y,
            depth: grid_z,
        };
        let block_size = if aligned_fast {
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            }
        } else {
            MTLSize {
                width: 32,
                height: 2,
                depth: 2,
            }
        };

        let encode = |enc: &ComputeCommandEncoderRef, set_pipe: bool| {
            if set_pipe {
                enc.set_compute_pipeline_state(pipe);
            }
            enc.set_buffer(0, Some(&ba), a.offset as u64);
            enc.set_buffer(1, Some(&bb), b.offset as u64);
            enc.set_buffer(2, Some(&bc), c.offset as u64);
            enc.set_bytes(
                3,
                std::mem::size_of::<SteelGemmParams>() as u64,
                &params as *const SteelGemmParams as *const c_void,
            );
            enc.dispatch_thread_groups(grid_size, block_size);
        };

        let profiling = self.kprof.is_some();
        // Large GEMMs (>= ~32 MFLOP) run in their own command buffer so Apple
        // Silicon's scheduler can overlap independent GEMMs (q/k/v/g, gate/up,
        // dX/dW) instead of serializing them behind MTLDispatchTypeSerial.
        let isolate_big_gemm = (batch as u64) * (m as u64) * (n as u64) * (k as u64) >= 16_000_000;
        let kp_cb = autoreleasepool(|| {
            let mut stream = self.stream.lock().unwrap();
            if profiling {
                stream.commit_current();
                let cb = self.queue.new_command_buffer().to_owned();
                let enc = cb.new_compute_command_encoder();
                encode(enc, true);
                enc.end_encoding();
                cb.commit();
                stream
                    .pending
                    .retain(|c| c.status() != MTLCommandBufferStatus::Completed);
                stream.pending.push(cb.clone());
                Some(cb)
            } else if isolate_big_gemm {
                stream.commit_current();
                let cb = self.queue.new_command_buffer().to_owned();
                let enc = cb.new_compute_command_encoder();
                encode(enc, true);
                enc.end_encoding();
                cb.commit();
                stream
                    .pending
                    .retain(|c| c.status() != MTLCommandBufferStatus::Completed);
                stream.pending.push(cb);
                None
            } else {
                let pipe_ptr = (&**pipe as *const ComputePipelineStateRef) as usize;
                let need_pipe = stream.compute.is_none() || stream.last_pipe != pipe_ptr;
                let enc = stream.ensure_compute(&self.queue);
                encode(enc, need_pipe);
                stream.last_pipe = pipe_ptr;
                stream.bump_ops(4);
                None
            }
        });

        self.record_kprof(
            || {
                let kind = if strided { "sgemm_batched" } else { "sgemm" };
                gemm_kprof_key(kind, batch, op_a, op_b, m, n, k)
            },
            kp_cb,
        );
        Ok(())
    }

    fn dispatch_isolated(
        &self,
        kprof_name: &'static str,
        pipe: &ComputePipelineState,
        grid: MTLSize,
        block: MTLSize,
        bind: impl FnOnce(&ComputeCommandEncoderRef),
    ) {
        let profiling = self.kprof.is_some();
        let kp_cb = autoreleasepool(|| {
            let mut stream = self.stream.lock().unwrap();
            stream.commit_current();
            let cb = self.queue.new_command_buffer().to_owned();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(pipe);
            bind(enc);
            enc.dispatch_thread_groups(grid, block);
            enc.end_encoding();
            cb.commit();
            stream
                .pending
                .retain(|c| c.status() != MTLCommandBufferStatus::Completed);
            stream.pending.push(cb.clone());
            profiling.then_some(cb)
        });
        self.record_kprof(|| kprof_name.to_string(), kp_cb);
    }
}

impl Backend for MetalBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Metal
    }

    fn name(&self) -> String {
        self.name.clone()
    }

    fn compute_cap(&self) -> Option<(i32, i32)> {
        None
    }

    fn has_kernel(&self, name: &str) -> bool {
        self.pipelines.contains_key(name)
    }

    fn supports_bf16(&self) -> bool {
        true
    }

    fn has_flash_attn_gqa(&self, hd: usize, t: usize, bf16: bool) -> bool {
        !bf16
            && hd == 96
            && t >= 64
            && t.is_multiple_of(64)
            && !crate::env_flag("CROWDGPT_NO_FLASH_ATTN")
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_attn_gqa_fwd(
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
        debug_assert_eq!(dh, 96);
        debug_assert!(t >= 64 && t.is_multiple_of(64) && nh.is_multiple_of(nkv));
        let (bq, bk, bv, bo, blse) = {
            let pool = self.buffers.lock().unwrap();
            let get = |id: u64| -> Result<Buffer> {
                pool.live
                    .get(&id)
                    .map(|(buf, _)| buf.clone())
                    .ok_or_else(|| anyhow!("unknown Metal buffer {id}"))
            };
            (
                get(q.base_ptr())?,
                get(k.base_ptr())?,
                get(v.base_ptr())?,
                get(o_flat.base_ptr())?,
                get(lse.base_ptr())?,
            )
        };
        let d64 = dh as i64;
        let t64 = t as i64;
        let h64 = nh as i64;
        let kvh64 = nkv as i64;
        let params = FlashAttnParams {
            b: b as i32,
            h: nh as i32,
            d: dh as i32,
            ql: t as i32,
            kl: t as i32,
            gqa_factor: (nh / nkv) as i32,
            scale: 1.0f32 / (dh as f32).sqrt(),
            nq: (t / 32) as i32,
            nk: (t / 16) as i32,
            nq_aligned: (t / 32) as i32,
            nk_aligned: (t / 16) as i32,
            ql_rem: 0,
            kl_rem: 0,
            ql_off: 0,
            q_strides: [h64 * t64 * d64, t64 * d64, d64],
            k_strides: [kvh64 * t64 * d64, t64 * d64, d64],
            v_strides: [kvh64 * t64 * d64, t64 * d64, d64],
            o_strides: [t64 * h64 * d64, d64, h64 * d64],
        };
        let grid = MTLSize {
            width: (t / 32) as u64,
            height: nh as u64,
            depth: b as u64,
        };
        let block = MTLSize {
            width: 32,
            height: 8,
            depth: 1,
        };
        self.dispatch_isolated(
            "flash_attn_fwd",
            &self.flash_attn.fwd_d96,
            grid,
            block,
            |enc| {
                enc.set_buffer(0, Some(&bq), q.offset as u64);
                enc.set_buffer(1, Some(&bk), k.offset as u64);
                enc.set_buffer(2, Some(&bv), v.offset as u64);
                enc.set_buffer(3, Some(&bo), o_flat.offset as u64);
                enc.set_buffer(4, Some(&blse), lse.offset as u64);
                enc.set_bytes(
                    5,
                    std::mem::size_of::<FlashAttnParams>() as u64,
                    &params as *const FlashAttnParams as *const c_void,
                );
            },
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_attn_gqa_bwd(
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
        g_hm: &Buf,
        delta: &Buf,
        s_buf: &Buf,
        dp_buf: &Buf,
        dk_t: &Buf,
        dv_t: &Buf,
        b: usize,
        t: usize,
        nh: usize,
        nkv: usize,
        dh: usize,
        bl: usize,
        grp: usize,
    ) -> Result<()> {
        debug_assert_eq!(dh, 96);
        debug_assert!(bl >= 64 && bl.is_multiple_of(64) && t.is_multiple_of(bl));
        let (bq, bk, bv, bo, blse, bdo, bdq, bdk, bdv, bg, bdel, bs, bdp, bdkt, bdvt) = {
            let pool = self.buffers.lock().unwrap();
            let get = |id: u64| -> Result<Buffer> {
                pool.live
                    .get(&id)
                    .map(|(buf, _)| buf.clone())
                    .ok_or_else(|| anyhow!("unknown Metal buffer {id}"))
            };
            (
                get(q.base_ptr())?,
                get(k.base_ptr())?,
                get(v.base_ptr())?,
                get(o_flat.base_ptr())?,
                get(lse.base_ptr())?,
                get(do_flat.base_ptr())?,
                get(dq.base_ptr())?,
                get(dk.base_ptr())?,
                get(dv.base_ptr())?,
                get(g_hm.base_ptr())?,
                get(delta.base_ptr())?,
                get(s_buf.base_ptr())?,
                get(dp_buf.base_ptr())?,
                get(dk_t.base_ptr())?,
                get(dv_t.base_ptr())?,
            )
        };

        let prep_params = VjpPrepParams {
            h: nh as u32,
            t: t as u32,
        };
        self.dispatch_isolated(
            "sdpa_vjp_prep",
            &self.flash_attn.vjp_prep,
            MTLSize {
                width: t.div_ceil(8) as u64,
                height: nh as u64,
                depth: b as u64,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
            |enc| {
                enc.set_buffer(0, Some(&bo), o_flat.offset as u64);
                enc.set_buffer(1, Some(&bdo), do_flat.offset as u64);
                enc.set_buffer(2, Some(&bg), g_hm.offset as u64);
                enc.set_buffer(3, Some(&bdel), delta.offset as u64);
                enc.set_bytes(
                    4,
                    std::mem::size_of::<VjpPrepParams>() as u64,
                    &prep_params as *const VjpPrepParams as *const c_void,
                );
            },
        );

        let g_rep = nh / nkv;
        let bkvh = b * nkv;
        let bh_g = (grp * g_rep) as u64;
        let nb = (bl / 64) as u64;
        let scale = 1.0f32 / (dh as f32).sqrt();
        let blk128 = MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        };
        let grid_64x64 = MTLSize {
            width: nb,
            height: nb,
            depth: bh_g,
        };
        let grid_64x48 = MTLSize {
            width: 2,
            height: nb,
            depth: bh_g,
        };
        let grid_red = MTLSize {
            width: dh.div_ceil(32) as u64,
            height: bl.div_ceil(8) as u64,
            depth: grp as u64,
        };
        let blk_red = MTLSize {
            width: 32,
            height: 8,
            depth: 1,
        };

        for g0 in (0..bkvh).step_by(grp) {
            for j0 in (0..t).step_by(bl) {
                for i0 in (j0..t).step_by(bl) {
                    let is_diag = u32::from(i0 == j0);
                    let p_meta = BwdV4Params {
                        bl: bl as u32,
                        t_len: t as u32,
                        g_rep: g_rep as u32,
                        i0: i0 as u32,
                        j0: j0 as u32,
                        g0_kv: g0 as u32,
                        is_diag,
                        add_out: 0,
                        scale,
                        _pad: 0,
                    };
                    self.dispatch_isolated(
                        "bwd_fused_p_64x64",
                        &self.flash_attn.bwd_p,
                        grid_64x64,
                        blk128,
                        |enc| {
                            enc.set_buffer(0, Some(&bq), q.offset as u64);
                            enc.set_buffer(1, Some(&bk), k.offset as u64);
                            enc.set_buffer(2, Some(&blse), lse.offset as u64);
                            enc.set_buffer(3, Some(&bs), s_buf.offset as u64);
                            enc.set_bytes(
                                4,
                                std::mem::size_of::<BwdV4Params>() as u64,
                                &p_meta as *const BwdV4Params as *const c_void,
                            );
                        },
                    );
                    self.dispatch_isolated(
                        "bwd_fused_ds_64x64",
                        &self.flash_attn.bwd_ds,
                        grid_64x64,
                        blk128,
                        |enc| {
                            enc.set_buffer(0, Some(&bg), g_hm.offset as u64);
                            enc.set_buffer(1, Some(&bv), v.offset as u64);
                            enc.set_buffer(2, Some(&bs), s_buf.offset as u64);
                            enc.set_buffer(3, Some(&bdel), delta.offset as u64);
                            enc.set_buffer(4, Some(&bdp), dp_buf.offset as u64);
                            enc.set_bytes(
                                5,
                                std::mem::size_of::<BwdV4Params>() as u64,
                                &p_meta as *const BwdV4Params as *const c_void,
                            );
                        },
                    );
                    let mut p_dq = p_meta;
                    p_dq.add_out = u32::from(j0 != 0);
                    self.dispatch_isolated(
                        "bwd_nn_64x48",
                        &self.flash_attn.bwd_nn,
                        grid_64x48,
                        blk128,
                        |enc| {
                            enc.set_buffer(0, Some(&bdp), dp_buf.offset as u64);
                            enc.set_buffer(1, Some(&bk), k.offset as u64);
                            enc.set_buffer(2, Some(&bdq), dq.offset as u64);
                            enc.set_bytes(
                                3,
                                std::mem::size_of::<BwdV4Params>() as u64,
                                &p_dq as *const BwdV4Params as *const c_void,
                            );
                        },
                    );
                    let mut p_dkv = p_meta;
                    p_dkv.add_out = u32::from(i0 != j0);
                    self.dispatch_isolated(
                        "bwd_tn_64x48",
                        &self.flash_attn.bwd_tn,
                        grid_64x48,
                        blk128,
                        |enc| {
                            enc.set_buffer(0, Some(&bdp), dp_buf.offset as u64);
                            enc.set_buffer(1, Some(&bq), q.offset as u64);
                            enc.set_buffer(2, Some(&bdkt), dk_t.offset as u64);
                            enc.set_bytes(
                                3,
                                std::mem::size_of::<BwdV4Params>() as u64,
                                &p_dkv as *const BwdV4Params as *const c_void,
                            );
                        },
                    );
                    self.dispatch_isolated(
                        "bwd_tn_64x48",
                        &self.flash_attn.bwd_tn,
                        grid_64x48,
                        blk128,
                        |enc| {
                            enc.set_buffer(0, Some(&bs), s_buf.offset as u64);
                            enc.set_buffer(1, Some(&bg), g_hm.offset as u64);
                            enc.set_buffer(2, Some(&bdvt), dv_t.offset as u64);
                            enc.set_bytes(
                                3,
                                std::mem::size_of::<BwdV4Params>() as u64,
                                &p_dkv as *const BwdV4Params as *const c_void,
                            );
                        },
                    );
                }
                let p_red = BwdV4Params {
                    bl: bl as u32,
                    t_len: t as u32,
                    g_rep: g_rep as u32,
                    i0: 0,
                    j0: j0 as u32,
                    g0_kv: g0 as u32,
                    is_diag: 0,
                    add_out: 0,
                    scale,
                    _pad: 0,
                };
                self.dispatch_isolated(
                    "sdpa_vjp_reduce_set",
                    &self.flash_attn.vjp_reduce_set,
                    grid_red,
                    blk_red,
                    |enc| {
                        enc.set_buffer(0, Some(&bdkt), dk_t.offset as u64);
                        enc.set_buffer(1, Some(&bdk), dk.offset as u64);
                        enc.set_bytes(
                            2,
                            std::mem::size_of::<BwdV4Params>() as u64,
                            &p_red as *const BwdV4Params as *const c_void,
                        );
                    },
                );
                self.dispatch_isolated(
                    "sdpa_vjp_reduce_set",
                    &self.flash_attn.vjp_reduce_set,
                    grid_red,
                    blk_red,
                    |enc| {
                        enc.set_buffer(0, Some(&bdvt), dv_t.offset as u64);
                        enc.set_buffer(1, Some(&bdv), dv.offset as u64);
                        enc.set_bytes(
                            2,
                            std::mem::size_of::<BwdV4Params>() as u64,
                            &p_red as *const BwdV4Params as *const c_void,
                        );
                    },
                );
            }
        }
        Ok(())
    }

    fn has_metal_deltanet(&self, cs: usize, hd: usize, t: usize, rms_eps: f32, bf16: bool) -> bool {
        !bf16
            && cs == 64
            && hd == 96
            && (rms_eps - 1e-6).abs() < 1e-12
            && t >= 64
            && t.is_multiple_of(64)
            && !crate::env_flag("CROWDGPT_NO_METAL_DN")
    }

    #[allow(clippy::too_many_arguments)]
    fn metal_deltanet_fwd(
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
        tmp: &MetalDnFwdScratch,
        b: usize,
        t: usize,
        nh: usize,
    ) -> Result<()> {
        let n = t / 64;
        let bh = b * nh;
        let bhn = bh * n;
        let params = GdnParams {
            n: n as u32,
            h: nh as u32,
            b: b as u32,
            bhn: bhn as u32,
        };
        let resolve = |bufs: &[&Buf]| -> Result<Vec<(Buffer, u64)>> {
            let pool = self.buffers.lock().unwrap();
            let mut out = Vec::with_capacity(bufs.len());
            for bf in bufs {
                let h = pool
                    .live
                    .get(&bf.base_ptr())
                    .map(|(b, _)| b.clone())
                    .ok_or_else(|| anyhow!("unknown Metal buffer {}", bf.base_ptr()))?;
                out.push((h, bf.offset as u64));
            }
            Ok(out)
        };
        let bind_all = |enc: &ComputeCommandEncoderRef, handles: &[(Buffer, u64)]| {
            for (i, (h, off)) in handles.iter().enumerate() {
                enc.set_buffer(i as u64, Some(h), *off);
            }
        };
        let g_bhn = MTLSize {
            width: bhn as u64,
            height: 1,
            depth: 1,
        };
        let g_dual = MTLSize {
            width: 2,
            height: bhn as u64,
            depth: 1,
        };
        let g_state = MTLSize {
            width: (bh * 3) as u64,
            height: 1,
            depth: 1,
        };
        let blk256 = MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        let blk128 = MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        };
        let (cd_str, cc_str, dd_str) = (64 * 96, 64 * 64, 96 * 96);

        let h_prep = resolve(&[
            q_flat, k_flat, v_flat, g_flat, alpha_flat, beta_flat, &st.q_n, &st.k_n, &st.v_c,
            &st.g_c, &st.a_c, &tmp.rhs_w, &tmp.rhs_u, &st.k_end, &st.q_sc, &st.g_cum, &st.bt,
            &st.dec, &st.q_inv, &st.k_inv,
        ])?;
        self.dispatch_isolated(
            "gdn_in_prep",
            &self.deltanet.in_prep,
            g_bhn,
            blk256,
            |enc| {
                bind_all(enc, &h_prep);
                enc.set_bytes(
                    20,
                    std::mem::size_of::<GdnParams>() as u64,
                    &params as *const GdnParams as *const c_void,
                );
            },
        );

        self.steel_gemm_launch(
            bhn, false, true, 64, 64, 96, 1.0, &st.k_n, 96, cd_str, &st.k_n, 96, cd_str, 0.0,
            &st.kk, 64, cc_str, true,
        )?;

        let h_wy = resolve(&[&st.kk, &st.g_cum, &st.bt, &st.a_inv])?;
        self.dispatch_isolated(
            "gdn_wy_inv_fast",
            &self.deltanet.wy_inv_fast,
            g_bhn,
            blk256,
            |enc| bind_all(enc, &h_wy),
        );

        let h_dual = resolve(&[&st.a_inv, &tmp.rhs_w, &tmp.rhs_u, &st.w_all, &st.u_all])?;
        self.dispatch_isolated(
            "gdn_dual_out_nn",
            &self.deltanet.dual_out_nn,
            g_dual,
            blk128,
            |enc| bind_all(enc, &h_dual),
        );

        let h_st = resolve(&[
            &st.w_all, &st.u_all, &st.k_end, &st.dec, &st.s_hist, &st.u_adj,
        ])?;
        self.dispatch_isolated(
            "gdn_state_fwd",
            &self.deltanet.state_fwd,
            g_state,
            blk256,
            |enc| {
                bind_all(enc, &h_st);
                enc.set_bytes(
                    6,
                    std::mem::size_of::<GdnParams>() as u64,
                    &params as *const GdnParams as *const c_void,
                );
            },
        );

        self.steel_gemm_launch(
            bhn,
            false,
            false,
            64,
            96,
            96,
            1.0,
            &st.q_sc,
            96,
            cd_str,
            &st.s_hist,
            96,
            dd_str,
            0.0,
            &tmp.o_state,
            96,
            cd_str,
            true,
        )?;

        let h_qk = resolve(&[&st.q_n, &st.k_n, &st.g_cum, &tmp.qk])?;
        self.dispatch_isolated(
            "gdn_qk_causal_fused",
            &self.deltanet.qk_causal_fused,
            g_bhn,
            blk128,
            |enc| bind_all(enc, &h_qk),
        );

        self.steel_gemm_launch(
            bhn,
            false,
            false,
            64,
            96,
            64,
            1.0,
            &tmp.qk,
            64,
            cc_str,
            &st.u_adj,
            96,
            cd_str,
            0.0,
            &tmp.o_local,
            96,
            cd_str,
            true,
        )?;

        let h_out = resolve(&[
            &tmp.o_state,
            &tmp.o_local,
            &st.g_c,
            o_norm_w,
            &st.o_sum,
            &st.o_rstd,
            out_flat,
        ])?;
        self.dispatch_isolated(
            "gdn_out_fuse",
            &self.deltanet.out_fuse,
            g_bhn,
            blk256,
            |enc| {
                bind_all(enc, &h_out);
                enc.set_bytes(
                    7,
                    std::mem::size_of::<GdnParams>() as u64,
                    &params as *const GdnParams as *const c_void,
                );
            },
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn metal_deltanet_bwd(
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
        tmp: &MetalDnBwdScratch,
        b: usize,
        t: usize,
        nh: usize,
    ) -> Result<()> {
        let n = t / 64;
        let bh = b * nh;
        let bhn = bh * n;
        let params = GdnParams {
            n: n as u32,
            h: nh as u32,
            b: b as u32,
            bhn: bhn as u32,
        };
        let resolve = |bufs: &[&Buf]| -> Result<Vec<(Buffer, u64)>> {
            let pool = self.buffers.lock().unwrap();
            let mut out = Vec::with_capacity(bufs.len());
            for bf in bufs {
                let h = pool
                    .live
                    .get(&bf.base_ptr())
                    .map(|(b, _)| b.clone())
                    .ok_or_else(|| anyhow!("unknown Metal buffer {}", bf.base_ptr()))?;
                out.push((h, bf.offset as u64));
            }
            Ok(out)
        };
        let bind_all = |enc: &ComputeCommandEncoderRef, handles: &[(Buffer, u64)]| {
            for (i, (h, off)) in handles.iter().enumerate() {
                enc.set_buffer(i as u64, Some(h), *off);
            }
        };
        let g_bhn = MTLSize {
            width: bhn as u64,
            height: 1,
            depth: 1,
        };
        let g_dual = MTLSize {
            width: 2,
            height: bhn as u64,
            depth: 1,
        };
        let g_state = MTLSize {
            width: (bh * 3) as u64,
            height: 1,
            depth: 1,
        };
        let g_d96 = MTLSize {
            width: 96,
            height: 1,
            depth: 1,
        };
        let blk256 = MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        let blk128 = MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        };
        let (cd_str, cc_str, dd_str) = (64 * 96, 64 * 64, 96 * 96);

        let h_ob = resolve(&[
            d_out_flat,
            &st.o_sum,
            &st.o_rstd,
            &st.g_c,
            o_norm_w,
            &tmp.do_c,
            dg_flat,
            &tmp.dw_part,
        ])?;
        self.dispatch_isolated(
            "gdn_out_bwd",
            &self.deltanet.out_bwd,
            g_bhn,
            blk256,
            |enc| {
                bind_all(enc, &h_ob);
                enc.set_bytes(
                    8,
                    std::mem::size_of::<GdnParams>() as u64,
                    &params as *const GdnParams as *const c_void,
                );
            },
        );

        let h_sum = resolve(&[&tmp.dw_part, d_onorm_w])?;
        self.dispatch_isolated(
            "gdn_sum_rows_d96",
            &self.deltanet.sum_rows_d96,
            g_d96,
            blk256,
            |enc| {
                bind_all(enc, &h_sum);
                enc.set_bytes(
                    2,
                    std::mem::size_of::<GdnParams>() as u64,
                    &params as *const GdnParams as *const c_void,
                );
            },
        );

        self.steel_gemm_launch(
            bhn, false, true, 64, 96, 96, 1.0, &tmp.do_c, 96, cd_str, &st.s_hist, 96, dd_str, 0.0,
            &tmp.dq_sc, 96, cd_str, true,
        )?;
        self.steel_gemm_launch(
            bhn,
            true,
            false,
            96,
            96,
            64,
            1.0,
            &st.q_sc,
            96,
            cd_str,
            &tmp.do_c,
            96,
            cd_str,
            0.0,
            &tmp.ds_from_o,
            96,
            dd_str,
            true,
        )?;
        self.steel_gemm_launch(
            bhn, false, true, 64, 64, 96, 1.0, &tmp.do_c, 96, cd_str, &st.u_adj, 96, cd_str, 0.0,
            &tmp.dm_qk, 64, cc_str, true,
        )?;
        self.steel_gemm_launch(
            bhn,
            false,
            true,
            64,
            64,
            96,
            1.0,
            &st.q_n,
            96,
            cd_str,
            &st.k_n,
            96,
            cd_str,
            0.0,
            &tmp.qk_raw,
            64,
            cc_str,
            true,
        )?;

        let h_qke = resolve(&[
            &tmp.qk_raw,
            &tmp.dm_qk,
            &st.g_cum,
            &tmp.m_qk,
            &tmp.dqk_raw,
            &tmp.dg_qk,
        ])?;
        self.dispatch_isolated(
            "gdn_bwd_qk_elem",
            &self.deltanet.bwd_qk_elem,
            g_bhn,
            blk256,
            |enc| bind_all(enc, &h_qke),
        );

        self.steel_gemm_launch(
            bhn,
            true,
            false,
            64,
            96,
            64,
            1.0,
            &tmp.m_qk,
            64,
            cc_str,
            &tmp.do_c,
            96,
            cd_str,
            0.0,
            &tmp.du_from_o,
            96,
            cd_str,
            true,
        )?;
        self.steel_gemm_launch(
            bhn,
            false,
            false,
            64,
            96,
            64,
            1.0,
            &tmp.dqk_raw,
            64,
            cc_str,
            &st.k_n,
            96,
            cd_str,
            0.0,
            &tmp.dq_in,
            96,
            cd_str,
            true,
        )?;
        self.steel_gemm_launch(
            bhn,
            true,
            false,
            64,
            96,
            64,
            1.0,
            &tmp.dqk_raw,
            64,
            cc_str,
            &st.q_n,
            96,
            cd_str,
            0.0,
            &tmp.dk_in,
            96,
            cd_str,
            true,
        )?;

        let h_sb = resolve(&[
            &st.w_all,
            &st.k_end,
            &st.dec,
            &tmp.ds_from_o,
            &tmp.du_from_o,
            &tmp.ds_hist,
            &tmp.du_adj,
        ])?;
        self.dispatch_isolated(
            "gdn_state_bwd",
            &self.deltanet.state_bwd,
            g_state,
            blk256,
            |enc| {
                bind_all(enc, &h_sb);
                enc.set_bytes(
                    7,
                    std::mem::size_of::<GdnParams>() as u64,
                    &params as *const GdnParams as *const c_void,
                );
            },
        );

        self.steel_gemm_launch(
            bhn,
            false,
            true,
            64,
            96,
            96,
            1.0,
            &st.u_adj,
            96,
            cd_str,
            &tmp.ds_hist,
            96,
            dd_str,
            0.0,
            &tmp.dk_end,
            96,
            cd_str,
            true,
        )?;

        let h_dd = resolve(&[&tmp.ds_hist, &st.s_hist, &tmp.d_dec])?;
        self.dispatch_isolated(
            "gdn_ddec_dot",
            &self.deltanet.ddec_dot,
            g_bhn,
            blk256,
            |enc| {
                bind_all(enc, &h_dd);
            },
        );

        let h_neg = resolve(&[&tmp.du_adj, &st.s_hist, &tmp.dw])?;
        self.dispatch_isolated(
            "gdn_neg_nt_64x48",
            &self.deltanet.neg_nt_64x48,
            g_dual,
            blk128,
            |enc| bind_all(enc, &h_neg),
        );

        let h_dtn = resolve(&[&st.a_inv, &tmp.dw, &tmp.du_adj, &tmp.drhs_w, &tmp.drhs_u])?;
        self.dispatch_isolated(
            "gdn_dual_out_tn",
            &self.deltanet.dual_out_tn,
            g_dual,
            blk128,
            |enc| bind_all(enc, &h_dtn),
        );

        // Reuse dm_qk (dead after gdn_bwd_qk_elem) as dA_raw, qk_raw as dkk_sym.
        let da_raw = &tmp.dm_qk;
        let dkk_sym = &tmp.qk_raw;
        let h_da = resolve(&[&tmp.drhs_w, &st.w_all, &tmp.drhs_u, &st.u_all, da_raw])?;
        self.dispatch_isolated(
            "gdn_da_dual_k",
            &self.deltanet.da_dual_k,
            g_bhn,
            blk128,
            |enc| bind_all(enc, &h_da),
        );

        let h_wye = resolve(&[
            da_raw, &st.kk, &st.g_cum, &st.bt, dkk_sym, &tmp.dbt_a, &tmp.dg_a,
        ])?;
        self.dispatch_isolated(
            "gdn_bwd_wy_elem",
            &self.deltanet.bwd_wy_elem,
            g_bhn,
            blk256,
            |enc| bind_all(enc, &h_wye),
        );

        self.steel_gemm_launch(
            bhn, false, false, 64, 96, 64, 1.0, dkk_sym, 64, cc_str, &st.k_n, 96, cd_str, 1.0,
            &tmp.dk_in, 96, cd_str, true,
        )?;

        let h_ib = resolve(&[
            &tmp.dq_in,
            &tmp.dk_in,
            &tmp.drhs_w,
            &tmp.drhs_u,
            &tmp.dk_end,
            &tmp.dq_sc,
            &st.q_n,
            &st.k_n,
            &st.v_c,
            &st.q_inv,
            &st.k_inv,
            &st.g_cum,
            &st.bt,
            &st.a_c,
            &tmp.dg_qk,
            &tmp.dg_a,
            &tmp.dbt_a,
            &tmp.d_dec,
            dq_flat,
            dk_flat,
            dv_flat,
            d_alpha_flat,
            d_beta_flat,
        ])?;
        self.dispatch_isolated("gdn_in_bwd", &self.deltanet.in_bwd, g_bhn, blk256, |enc| {
            bind_all(enc, &h_ib);
            enc.set_bytes(
                23,
                std::mem::size_of::<GdnParams>() as u64,
                &params as *const GdnParams as *const c_void,
            );
        });
        Ok(())
    }

    fn integrated(&self) -> bool {
        self.device.has_unified_memory()
    }

    fn version(&self) -> String {
        "metal".into()
    }

    fn alloc(&self, dev: &super::Device, bytes: usize) -> Result<Buf> {
        let want = bytes.max(4);
        let alloc_bytes = want.div_ceil(512) * 512;
        if (alloc_bytes as u64) > OFFSET_MASK {
            return Err(anyhow!(
                "Metal allocation exceeds offset limit ({alloc_bytes} bytes)"
            ));
        }

        let mut pool = self.buffers.lock().unwrap();
        let (buf, size) = if !pool.disabled
            && let Some(hit) = pool.take_fit(alloc_bytes, alloc_bytes + alloc_bytes / 8)
        {
            hit
        } else {
            let max_ws = self.device.recommended_max_working_set_size() as usize;
            if !pool.disabled
                && max_ws > 0
                && pool.live_bytes + pool.cached_bytes + alloc_bytes > max_ws
                && pool.cached_bytes > 0
            {
                if let Some(hit) = pool.take_fit(alloc_bytes, 2 * alloc_bytes) {
                    hit
                } else {
                    let evicted = pool.evict_until(alloc_bytes, |p| {
                        p.live_bytes + p.cached_bytes + alloc_bytes <= max_ws
                    });
                    super::DRIVER_FREES.fetch_add(evicted as u64, Ordering::Relaxed);
                    let mut buf = self
                        .device
                        .new_buffer(alloc_bytes as u64, MTLResourceOptions::StorageModeShared);
                    if buf.length() < alloc_bytes as u64 && pool.cached_bytes > 0 {
                        let extra = pool.evict_until(alloc_bytes, |_| {
                            buf = self.device.new_buffer(
                                alloc_bytes as u64,
                                MTLResourceOptions::StorageModeShared,
                            );
                            buf.length() >= alloc_bytes as u64
                        });
                        super::DRIVER_FREES.fetch_add(extra as u64, Ordering::Relaxed);
                    }
                    if buf.length() < alloc_bytes as u64 {
                        return Err(anyhow!("Metal allocation failed ({alloc_bytes} bytes)"));
                    }
                    super::DRIVER_ALLOCS.fetch_add(1, Ordering::Relaxed);
                    (buf, alloc_bytes)
                }
            } else {
                let mut buf = self
                    .device
                    .new_buffer(alloc_bytes as u64, MTLResourceOptions::StorageModeShared);
                if buf.length() < alloc_bytes as u64 && pool.cached_bytes > 0 {
                    if let Some(hit) = pool.take_fit(alloc_bytes, 2 * alloc_bytes) {
                        hit
                    } else {
                        let extra = pool.evict_until(alloc_bytes, |_| {
                            buf = self.device.new_buffer(
                                alloc_bytes as u64,
                                MTLResourceOptions::StorageModeShared,
                            );
                            buf.length() >= alloc_bytes as u64
                        });
                        super::DRIVER_FREES.fetch_add(extra as u64, Ordering::Relaxed);
                        if buf.length() < alloc_bytes as u64 {
                            return Err(anyhow!("Metal allocation failed ({alloc_bytes} bytes)"));
                        }
                        super::DRIVER_ALLOCS.fetch_add(1, Ordering::Relaxed);
                        (buf, alloc_bytes)
                    }
                } else {
                    if buf.length() < alloc_bytes as u64 {
                        return Err(anyhow!("Metal allocation failed ({alloc_bytes} bytes)"));
                    }
                    super::DRIVER_ALLOCS.fetch_add(1, Ordering::Relaxed);
                    (buf, alloc_bytes)
                }
            }
        };

        let id = pool.insert_live(buf, size)?;
        Ok(Buf::from_parts(
            dev.clone(),
            id,
            size,
            0,
            want / 4,
            Box::new(()),
        ))
    }

    fn make_ptr(&self, base: u64, offset: usize) -> u64 {
        pack_ptr(base, offset)
    }

    fn free_raw(&self, id: u64) -> Result<()> {
        let dropped = self.buffers.lock().unwrap().release_live(id);
        if let Some(buf) = dropped {
            drop(buf);
            super::DRIVER_FREES.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    fn trim_cache(&self) {
        let freed = self.buffers.lock().unwrap().release_all();
        if freed > 0 {
            super::DRIVER_FREES.fetch_add(freed as u64, Ordering::Relaxed);
        }
    }

    fn peak_reserved_bytes(&self) -> Option<u64> {
        self.buffers.lock().ok().map(|p| p.peak_reserved as u64)
    }

    fn reset_peak_reserved(&self) {
        if let Ok(mut p) = self.buffers.lock() {
            p.peak_reserved = p.live_bytes + p.cached_bytes;
        }
    }

    fn live_bytes(&self) -> Option<(u64, u64)> {
        let p = self.buffers.lock().ok()?;
        (!p.disabled).then_some((p.live_bytes as u64, p.peak_live as u64))
    }

    fn reset_peak_live(&self) {
        if let Ok(mut p) = self.buffers.lock() {
            p.peak_live = p.live_bytes;
        }
    }

    fn copy_htod(&self, buf: &Buf, src: &[f32]) -> Result<()> {
        self.wait_pending();
        let b = self.buffer(buf.base_ptr())?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr() as *const c_void,
                b.contents().cast::<u8>().add(buf.byte_offset()) as *mut c_void,
                src.len() * 4,
            );
        }
        Ok(())
    }

    fn copy_raw_htod(&self, buf: &Buf, bytes: &[u8]) -> Result<()> {
        self.wait_pending();
        let b = self.buffer(buf.base_ptr())?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                b.contents().cast::<u8>().add(buf.byte_offset()),
                bytes.len(),
            );
        }
        Ok(())
    }

    fn copy_dtoh(&self, buf: &Buf, dst: &mut [f32]) -> Result<()> {
        self.wait_pending();
        let b = self.buffer(buf.base_ptr())?;
        unsafe {
            let p = b.contents().cast::<u8>().add(buf.byte_offset());
            std::ptr::copy_nonoverlapping(p as *const f32, dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }

    fn copy_dtod(&self, dst: &Buf, src: &Buf) -> Result<()> {
        let n = dst.bytes().min(src.bytes());
        if n == 0 {
            return Ok(());
        }
        let src_off = src.byte_offset();
        let dst_off = dst.byte_offset();
        // Overlapping copy within the same buffer is undefined for Metal blit;
        // fall back to synchronized CPU memmove.
        if src.base_ptr() == dst.base_ptr() && src_off < dst_off + n && dst_off < src_off + n {
            if src_off == dst_off {
                return Ok(());
            }
            self.wait_pending();
            let b = self.buffer(src.base_ptr())?;
            unsafe {
                std::ptr::copy(
                    b.contents().cast::<u8>().add(src_off),
                    b.contents().cast::<u8>().add(dst_off),
                    n,
                );
            }
            return Ok(());
        }

        let (sb, db) = {
            let pool = self.buffers.lock().unwrap();
            let sb = pool
                .live
                .get(&src.base_ptr())
                .map(|(b, _)| b.clone())
                .ok_or_else(|| anyhow!("unknown Metal buffer {}", src.base_ptr()))?;
            let db = pool
                .live
                .get(&dst.base_ptr())
                .map(|(b, _)| b.clone())
                .ok_or_else(|| anyhow!("unknown Metal buffer {}", dst.base_ptr()))?;
            (sb, db)
        };

        let profiling = self.kprof.is_some();
        let kp_cb = autoreleasepool(|| {
            let mut stream = self.stream.lock().unwrap();
            if profiling {
                stream.commit_current();
                let cb = self.queue.new_command_buffer().to_owned();
                let blit = cb.new_blit_command_encoder();
                blit.copy_from_buffer(&sb, src_off as u64, &db, dst_off as u64, n as u64);
                blit.end_encoding();
                cb.commit();
                stream
                    .pending
                    .retain(|c| c.status() != MTLCommandBufferStatus::Completed);
                stream.pending.push(cb.clone());
                Some(cb)
            } else {
                stream.end_compute();
                let cb = stream.ensure_cb(&self.queue);
                let blit = cb.new_blit_command_encoder();
                blit.copy_from_buffer(&sb, src_off as u64, &db, dst_off as u64, n as u64);
                blit.end_encoding();
                stream.bump_ops(1);
                None
            }
        });
        self.record_kprof(|| "memcpy DtoD".into(), kp_cb);
        Ok(())
    }

    fn memset_zero(&self, buf: &Buf) -> Result<()> {
        let n = buf.bytes();
        if n == 0 {
            return Ok(());
        }
        let b = self.buffer(buf.base_ptr())?;
        let off = buf.byte_offset();
        let profiling = self.kprof.is_some();
        let kp_cb = autoreleasepool(|| {
            let mut stream = self.stream.lock().unwrap();
            if profiling {
                stream.commit_current();
                let cb = self.queue.new_command_buffer().to_owned();
                let blit = cb.new_blit_command_encoder();
                blit.fill_buffer(&b, NSRange::new(off as u64, n as u64), 0);
                blit.end_encoding();
                cb.commit();
                stream
                    .pending
                    .retain(|c| c.status() != MTLCommandBufferStatus::Completed);
                stream.pending.push(cb.clone());
                Some(cb)
            } else {
                stream.end_compute();
                let cb = stream.ensure_cb(&self.queue);
                let blit = cb.new_blit_command_encoder();
                blit.fill_buffer(&b, NSRange::new(off as u64, n as u64), 0);
                blit.end_encoding();
                stream.bump_ops(1);
                None
            }
        });
        self.record_kprof(|| "memset".into(), kp_cb);
        Ok(())
    }

    fn sync(&self) -> Result<()> {
        self.wait_pending();
        Ok(())
    }

    fn kprof_take(&self) -> Option<Vec<(String, u64, f64)>> {
        let kp = self.kprof.as_ref()?;
        let mut kp = kp.lock().unwrap();
        kp.resolve();
        let mut v: Vec<(String, u64, f64)> =
            kp.acc.drain().map(|(k, (n, ms))| (k, n, ms)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        Some(v)
    }

    fn mem_info_driver(&self) -> (u64, u64) {
        let total = self.device.recommended_max_working_set_size();
        let current = self.device.current_allocated_size();
        (total.saturating_sub(current), total)
    }

    fn mem_info(&self) -> (u64, u64) {
        let (free, total) = self.mem_info_driver();
        let cached = self
            .buffers
            .lock()
            .map(|p| p.cached_bytes as u64)
            .unwrap_or(0);
        (free.saturating_add(cached).min(total), total)
    }

    fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[Arg],
    ) -> Result<()> {
        let pipe = self
            .pipelines
            .get(name)
            .ok_or_else(|| anyhow!("missing Metal kernel {name}"))?;

        // Resolve all buffer handles under a single lock before locking the stream.
        // Arg::Ptr(0) encodes an optional null pointer (e.g. k_gqa_qk_prep).
        let mut ptr_bufs: Vec<Option<(Buffer, u64)>> = Vec::with_capacity(args.len());
        {
            let pool = self.buffers.lock().unwrap();
            for a in args {
                if let Arg::Ptr(token) = *a {
                    if token == 0 {
                        ptr_bufs.push(None);
                    } else {
                        let (id, offset) = unpack_ptr(token);
                        let b =
                            pool.live
                                .get(&id)
                                .map(|(buf, _)| buf.clone())
                                .ok_or_else(|| {
                                    anyhow!("Metal kernel {name}: unknown buffer id {id}")
                                })?;
                        ptr_bufs.push(Some((b, offset)));
                    }
                } else {
                    ptr_bufs.push(None);
                }
            }
        }

        let grid_size = MTLSize {
            width: grid.0 as u64,
            height: grid.1 as u64,
            depth: grid.2 as u64,
        };
        let block_size = MTLSize {
            width: block.0 as u64,
            height: block.1 as u64,
            depth: block.2 as u64,
        };

        let encode_dispatch = |enc: &ComputeCommandEncoderRef, set_pipe: bool| {
            if set_pipe {
                enc.set_compute_pipeline_state(pipe);
            }
            let mut null_mask: u32 = 0;
            for (i, (a, resolved)) in args.iter().zip(ptr_bufs.iter()).enumerate() {
                let idx = i as u64;
                match *a {
                    Arg::Ptr(_) => {
                        if let Some((b, offset)) = resolved.as_ref() {
                            enc.set_buffer(idx, Some(b), *offset);
                        } else {
                            null_mask |= 1u32 << i;
                            enc.set_buffer(idx, Some(&self.null_buf), 0);
                        }
                    }
                    Arg::I32(v) => enc.set_bytes(idx, 4, &v as *const i32 as *const c_void),
                    Arg::U32(v) => enc.set_bytes(idx, 4, &v as *const u32 as *const c_void),
                    Arg::I64(v) => enc.set_bytes(idx, 8, &v as *const i64 as *const c_void),
                    Arg::F32(v) => enc.set_bytes(idx, 4, &v as *const f32 as *const c_void),
                }
            }
            if matches!(name, "k_gqa_qk_prep" | "k_gqa_v_prep") {
                enc.set_bytes(30, 4, &null_mask as *const u32 as *const c_void);
            }
            enc.dispatch_thread_groups(grid_size, block_size);
        };

        let profiling = self.kprof.is_some();
        let kp_cb = autoreleasepool(|| {
            let mut stream = self.stream.lock().unwrap();
            if profiling {
                stream.commit_current();
                let cb = self.queue.new_command_buffer().to_owned();
                let enc = cb.new_compute_command_encoder();
                encode_dispatch(enc, true);
                enc.end_encoding();
                cb.commit();
                stream
                    .pending
                    .retain(|c| c.status() != MTLCommandBufferStatus::Completed);
                stream.pending.push(cb.clone());
                Some(cb)
            } else {
                let pipe_ptr = (&**pipe as *const ComputePipelineStateRef) as usize;
                let need_pipe = stream.compute.is_none() || stream.last_pipe != pipe_ptr;
                let enc = stream.ensure_compute(&self.queue);
                encode_dispatch(enc, need_pipe);
                stream.last_pipe = pipe_ptr;
                stream.bump_ops(1);
                None
            }
        });

        self.record_kprof(
            || {
                if self.kprof_shapes {
                    format!(
                        "{name} <{}x{}x{},{}x{}x{}>",
                        grid.0, grid.1, grid.2, block.0, block.1, block.2
                    )
                } else {
                    name.to_string()
                }
            },
            kp_cb,
        );
        Ok(())
    }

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
    ) -> Result<()> {
        self.steel_gemm_launch(
            1, op_a, op_b, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, false,
        )
    }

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
    ) -> Result<()> {
        self.steel_gemm_launch(
            batch, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc,
            stride_c, true,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_pool_recycles_ids_and_reuses_cached_blocks() {
        let mut pool = BufferPool::<usize>::new(false);
        let mut last_id = 0;
        for i in 0..70_000usize {
            let (val, sz) = pool.take_fit(4096, 4096 + 512).unwrap_or((i, 4096));
            let id = pool.insert_live(val, sz).unwrap();
            let offset = (i % 1024) * 4;
            let (got_id, got_off) = unpack_ptr(pack_ptr(id, offset));
            assert_eq!(got_id, id);
            assert_eq!(got_off, offset as u64);
            assert!(id > 0 && id <= MAX_BUFFER_ID);
            assert!(pool.release_live(id).is_none());
            last_id = id;
        }
        assert_eq!(last_id, 1);
        assert!(pool.live.is_empty());
        assert_eq!(pool.cached_bytes, 4096);
        assert_eq!(pool.peak_reserved, 4096);
        assert_eq!(pool.release_all(), 1);
        assert_eq!(pool.cached_bytes, 0);
    }

    #[test]
    #[ignore = "requires Metal GPU"]
    fn metal_backend_reports_all_compiled_kernels() {
        let dev = MetalBackend::new().expect("MetalBackend::new");
        for &name in super::super::KERNEL_NAMES {
            assert!(dev.has_kernel(name), "missing kernel {name}");
        }
        for &name in super::super::EXTRA_KERNEL_NAMES {
            assert!(dev.has_kernel(name), "missing extra kernel {name}");
        }
    }

    #[test]
    #[ignore = "requires Metal GPU"]
    fn steel_gemm_matches_cpu_reference() {
        let dev = super::super::Device::metal().expect("Device::metal");
        let rand_vec = |n: usize, seed: u64| -> Vec<f32> {
            let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (0..n)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
                })
                .collect()
        };
        let cases = [
            // (batch, op_a, op_b, m, n, k, alpha, beta)
            (1, false, false, 70, 100, 35, 1.0, 0.0),
            (1, false, true, 64, 96, 64, 0.25, 0.0),
            (1, true, false, 96, 96, 64, 1.0, 1.0),
            (1, true, true, 33, 19, 17, -0.5, 0.75),
            (32, true, false, 96, 96, 64, 1.0, 0.0), // DeltaNet strided TN shape
            (32, false, false, 64, 96, 96, -1.0, 1.0),
            // Aligned direct-Morton 64x64x16 fast paths (NN, NT, TN, beta=0 & beta=1)
            (1, false, false, 512, 512, 64, 1.0, 0.0),
            (1, false, false, 512, 512, 64, 1.0, 1.0),
            (1, false, true, 512, 512, 64, 1.0, 0.0),
            (1, false, true, 512, 512, 64, 1.0, 1.0),
            (1, true, false, 512, 512, 64, 1.0, 0.0),
            (1, true, false, 512, 512, 64, 1.0, 1.0),
            (4, false, false, 128, 128, 64, 1.0, 0.0),
            (4, true, false, 128, 128, 64, 1.0, 1.0),
        ];
        for (idx, &(batch, op_a, op_b, m, n, k, alpha, beta)) in cases.iter().enumerate() {
            let (ar, ac) = if op_a { (k, m) } else { (m, k) };
            let (br, bc) = if op_b { (n, k) } else { (k, n) };
            let (sa, sb, sc) = (ar * ac + 16, br * bc + 16, m * n + 16);
            let a_h = rand_vec(batch * sa, 10 + idx as u64);
            let b_h = rand_vec(batch * sb, 20 + idx as u64);
            let c0_h = rand_vec(batch * sc, 30 + idx as u64);
            let a_d = dev.clone_htod(&a_h).unwrap();
            let b_d = dev.clone_htod(&b_h).unwrap();
            let c_d = dev.clone_htod(&c0_h).unwrap();
            if batch == 1 {
                dev.gemm_ld(
                    op_a, op_b, m, n, k, alpha, &a_d, ac, &b_d, bc, beta, &c_d, n,
                )
                .unwrap();
            } else {
                dev.bgemm_ld(
                    batch, op_a, op_b, m, n, k, alpha, &a_d, ac, sa, &b_d, bc, sb, beta, &c_d, n,
                    sc,
                )
                .unwrap();
            }
            let got = dev.clone_dtoh(&c_d).unwrap();
            let mut max_err = 0.0f32;
            for bi in 0..batch {
                for r in 0..m {
                    for col in 0..n {
                        let mut acc = 0.0f64;
                        for kk in 0..k {
                            let av = if op_a {
                                a_h[bi * sa + kk * ac + r]
                            } else {
                                a_h[bi * sa + r * ac + kk]
                            };
                            let bv = if op_b {
                                b_h[bi * sb + col * bc + kk]
                            } else {
                                b_h[bi * sb + kk * bc + col]
                            };
                            acc += av as f64 * bv as f64;
                        }
                        let want = (alpha as f64 * acc
                            + if beta == 0.0 {
                                0.0
                            } else {
                                beta as f64 * c0_h[bi * sc + r * n + col] as f64
                            }) as f32;
                        let g = got[bi * sc + r * n + col];
                        assert!(g.is_finite(), "case {idx} produced non-finite {g}");
                        max_err = max_err.max((g - want).abs());
                    }
                }
            }
            assert!(max_err < 1e-4, "case {idx} max_err={max_err}");
        }
    }

    #[test]
    #[ignore = "requires Metal GPU"]
    fn flash_attn_gqa_matches_cpu_reference() {
        let dev = super::super::Device::metal().expect("Device::metal");
        let (b, t, nh, nkv, dh) = (2usize, 128usize, 8usize, 2usize, 96usize);
        assert!(dev.has_flash_attn_gqa(dh, t, false));
        let g_rep = nh / nkv;
        let rand_vec = |n: usize, seed: u64| -> Vec<f32> {
            let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (0..n)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * 0.5
                })
                .collect()
        };
        let q_h = rand_vec(b * nh * t * dh, 101);
        let k_h = rand_vec(b * nkv * t * dh, 102);
        let v_h = rand_vec(b * nkv * t * dh, 103);
        let do_h = rand_vec(b * t * nh * dh, 104); // [B, T, H, D]

        let q_d = dev.clone_htod(&q_h).unwrap();
        let k_d = dev.clone_htod(&k_h).unwrap();
        let v_d = dev.clone_htod(&v_h).unwrap();
        let do_d = dev.clone_htod(&do_h).unwrap();
        let o_d = dev.alloc_uninit(b * t * nh * dh).unwrap();
        let lse_d = dev.alloc_uninit(b * nh * t).unwrap();
        let dq_d = dev.alloc_uninit(b * nh * t * dh).unwrap();
        let dk_d = dev.alloc_uninit(b * nkv * t * dh).unwrap();
        let dv_d = dev.alloc_uninit(b * nkv * t * dh).unwrap();

        dev.flash_attn_gqa_fwd(&q_d, &k_d, &v_d, &o_d, &lse_d, b, t, nh, nkv, dh)
            .unwrap();
        dev.flash_attn_gqa_bwd(
            &q_d, &k_d, &v_d, &o_d, &lse_d, &do_d, &dq_d, &dk_d, &dv_d, b, t, nh, nkv, dh,
        )
        .unwrap();

        let o_got = dev.clone_dtoh(&o_d).unwrap();
        let dq_got = dev.clone_dtoh(&dq_d).unwrap();
        let dk_got = dev.clone_dtoh(&dk_d).unwrap();
        let dv_got = dev.clone_dtoh(&dv_d).unwrap();

        // Exact f64 CPU reference for causal GQA forward & backward.
        let scale = 1.0f64 / (dh as f64).sqrt();
        let mut o_ref = vec![0.0f64; b * t * nh * dh];
        let mut dq_ref = vec![0.0f64; b * nh * t * dh];
        let mut dk_ref = vec![0.0f64; b * nkv * t * dh];
        let mut dv_ref = vec![0.0f64; b * nkv * t * dh];

        for bi in 0..b {
            for hi in 0..nh {
                let kvi = hi / g_rep;
                let mut p = vec![0.0f64; t * t];
                for i in 0..t {
                    let mut mx = f64::NEG_INFINITY;
                    let mut s_row = vec![0.0f64; i + 1];
                    for j in 0..=i {
                        let mut dot = 0.0f64;
                        for dd in 0..dh {
                            dot += q_h[((bi * nh + hi) * t + i) * dh + dd] as f64
                                * k_h[((bi * nkv + kvi) * t + j) * dh + dd] as f64;
                        }
                        let v = dot * scale;
                        s_row[j] = v;
                        mx = mx.max(v);
                    }
                    let mut sum = 0.0f64;
                    for j in 0..=i {
                        let e = (s_row[j] - mx).exp();
                        p[i * t + j] = e;
                        sum += e;
                    }
                    for j in 0..=i {
                        p[i * t + j] /= sum;
                        for dd in 0..dh {
                            o_ref[((bi * t + i) * nh + hi) * dh + dd] +=
                                p[i * t + j] * v_h[((bi * nkv + kvi) * t + j) * dh + dd] as f64;
                        }
                    }
                }
                for i in 0..t {
                    let mut delta = 0.0f64;
                    for dd in 0..dh {
                        let off = ((bi * t + i) * nh + hi) * dh + dd;
                        delta += do_h[off] as f64 * o_ref[off];
                    }
                    for j in 0..=i {
                        let mut dp = 0.0f64;
                        for dd in 0..dh {
                            dp += do_h[((bi * t + i) * nh + hi) * dh + dd] as f64
                                * v_h[((bi * nkv + kvi) * t + j) * dh + dd] as f64;
                        }
                        let ds = p[i * t + j] * (dp - delta) * scale;
                        for dd in 0..dh {
                            dq_ref[((bi * nh + hi) * t + i) * dh + dd] +=
                                ds * k_h[((bi * nkv + kvi) * t + j) * dh + dd] as f64;
                            dk_ref[((bi * nkv + kvi) * t + j) * dh + dd] +=
                                ds * q_h[((bi * nh + hi) * t + i) * dh + dd] as f64;
                            dv_ref[((bi * nkv + kvi) * t + j) * dh + dd] +=
                                p[i * t + j] * do_h[((bi * t + i) * nh + hi) * dh + dd] as f64;
                        }
                    }
                }
            }
        }
        let max_diff = |got: &[f32], want: &[f64]| -> f64 {
            got.iter()
                .zip(want)
                .map(|(&g, &w)| {
                    assert!(g.is_finite(), "non-finite output {g}");
                    (g as f64 - w).abs()
                })
                .fold(0.0f64, f64::max)
        };
        let eo = max_diff(&o_got, &o_ref);
        let edq = max_diff(&dq_got, &dq_ref);
        let edk = max_diff(&dk_got, &dk_ref);
        let edv = max_diff(&dv_got, &dv_ref);
        assert!(eo < 2e-5, "flash attn O max_err={eo}");
        assert!(edq < 2e-5, "flash attn dQ max_err={edq}");
        assert!(edk < 2e-5, "flash attn dK max_err={edk}");
        assert!(edv < 2e-5, "flash attn dV max_err={edv}");
    }

    #[test]
    #[ignore = "requires Metal GPU"]
    fn gpu_adamw_matches_cpu_reference() {
        let dev = super::super::Device::metal().expect("Device::metal");
        assert!(dev.has_kernel("k_adamw_f32"));
        assert!(dev.has_kernel("k_emb_row_mean"));
        assert!(dev.has_kernel("k_emb_center"));

        let rand_vec = |n: usize, seed: u64| -> Vec<f32> {
            let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (0..n)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * 0.5
                })
                .collect()
        };

        // Test both 16-byte-aligned and unaligned/tail slices (including non-multiple-of-4 lengths).
        let (rows, cols) = (131usize, 64usize);
        let emb_len = rows * cols;
        let total = emb_len + 1027;
        let mut w_ref = rand_vec(total, 201);
        let mut m_ref = rand_vec(total, 202);
        let mut v_ref: Vec<f32> = rand_vec(total, 203)
            .into_iter()
            .map(|x| x.abs() * 0.1)
            .collect();
        let g_init = rand_vec(total, 204);

        let w_d = dev.clone_htod(&w_ref).unwrap();
        let m_d = dev.clone_htod(&m_ref).unwrap();
        let v_d = dev.clone_htod(&v_ref).unwrap();
        let g_d = dev.clone_htod(&g_init).unwrap();

        let (coef, b1, b2, eps, lr, emb_beta) =
            (0.73f32, 0.9f32, 0.95f32, 1e-8f32, 3e-4f32, 0.1f32);
        let step_size = lr / (1.0 - b1);
        let inv_bc2_sqrt = 1.0 / (1.0 - b2).sqrt();

        // Pre-step embedding column mean.
        let m0_d = dev.alloc_uninit(cols).unwrap();
        let wte_d = w_d.slice(0..emb_len);
        dev.launch(
            "k_emb_row_mean",
            (cols as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(&m0_d),
                Arg::buf(&wte_d),
                Arg::I32(rows as i32),
                Arg::I32(cols as i32),
            ],
        )
        .unwrap();

        let spans = [
            (0usize, emb_len, false),
            (emb_len, emb_len + 3, false),
            (emb_len + 3, emb_len + 515, true),
            (emb_len + 515, total, false),
        ];
        for &(s, e, wd) in &spans {
            let n = e - s;
            let decay = 1.0 - lr * if wd { 0.1 } else { 0.0 };
            let ws = w_d.slice(s..e);
            let ms = m_d.slice(s..e);
            let vs = v_d.slice(s..e);
            let gs = g_d.slice(s..e);
            dev.launch(
                "k_adamw_f32",
                (n.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                &[
                    Arg::buf(&ws),
                    Arg::buf(&ms),
                    Arg::buf(&vs),
                    Arg::buf(&gs),
                    Arg::I64(n as i64),
                    Arg::F32(coef),
                    Arg::F32(b1),
                    Arg::F32(1.0 - b1),
                    Arg::F32(b2),
                    Arg::F32(1.0 - b2),
                    Arg::F32(decay),
                    Arg::F32(step_size),
                    Arg::F32(inv_bc2_sqrt),
                    Arg::F32(eps),
                ],
            )
            .unwrap();
        }

        let m1_d = dev.alloc_uninit(cols).unwrap();
        dev.launch(
            "k_emb_row_mean",
            (cols as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(&m1_d),
                Arg::buf(&wte_d),
                Arg::I32(rows as i32),
                Arg::I32(cols as i32),
            ],
        )
        .unwrap();
        dev.launch(
            "k_emb_center",
            (emb_len.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            &[
                Arg::buf(&wte_d),
                Arg::buf(&m0_d),
                Arg::buf(&m1_d),
                Arg::I32(rows as i32),
                Arg::I32(cols as i32),
                Arg::F32(1.0 - emb_beta),
            ],
        )
        .unwrap();

        // CPU reference.
        let col_mean = |w: &[f32]| -> Vec<f64> {
            let mut m = vec![0.0f64; cols];
            for r in 0..rows {
                for c in 0..cols {
                    m[c] += w[r * cols + c] as f64;
                }
            }
            for x in &mut m {
                *x /= rows as f64;
            }
            m
        };
        let m0_ref = col_mean(&w_ref[..emb_len]);
        for &(s, e, wd) in &spans {
            let decay = 1.0 - lr * if wd { 0.1 } else { 0.0 };
            for i in s..e {
                let gv = g_init[i] * coef;
                m_ref[i] = b1 * m_ref[i] + (1.0 - b1) * gv;
                v_ref[i] = b2 * v_ref[i] + (1.0 - b2) * gv * gv;
                let denom = v_ref[i].sqrt() * inv_bc2_sqrt + eps;
                w_ref[i] = w_ref[i] * decay - step_size * (m_ref[i] / denom);
            }
        }
        let m1_ref = col_mean(&w_ref[..emb_len]);
        let shift: Vec<f64> = (0..cols)
            .map(|c| (1.0 - emb_beta as f64) * (m1_ref[c] - m0_ref[c]))
            .collect();
        for r in 0..rows {
            for c in 0..cols {
                w_ref[r * cols + c] -= shift[c] as f32;
            }
        }

        let w_got = dev.clone_dtoh(&w_d).unwrap();
        let m_got = dev.clone_dtoh(&m_d).unwrap();
        let v_got = dev.clone_dtoh(&v_d).unwrap();
        let g_got = dev.clone_dtoh(&g_d).unwrap();
        let max_err = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(
            max_err(&w_got, &w_ref) < 1e-6,
            "w max_err={}",
            max_err(&w_got, &w_ref)
        );
        assert!(
            max_err(&m_got, &m_ref) < 1e-6,
            "m max_err={}",
            max_err(&m_got, &m_ref)
        );
        assert!(
            max_err(&v_got, &v_ref) < 1e-6,
            "v max_err={}",
            max_err(&v_got, &v_ref)
        );
        assert!(
            g_got.iter().all(|&x| x == 0.0),
            "k_adamw_f32 must zero gradients"
        );
    }
}
