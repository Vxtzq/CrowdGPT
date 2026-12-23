//! NVIDIA CUDA backend (driver API + cuBLAS + NVRTC).
//!
//! The library is loaded dynamically by `cudarc` (`dynamic-loading`), so the
//! binary has no link-time dependency on CUDA. Kernels are compiled at first
//! startup by NVRTC for the compute capability of the card in use.

use anyhow::{Result, anyhow};
use cudarc::cublas::CudaBlas;
use cudarc::cublas::sys as blas_sys;
use cudarc::driver::sys as cu_sys;
use cudarc::driver::{CudaContext, CudaFunction};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use super::{Arg, Backend, BackendKind, Buf};

pub struct CudaBackend {
    ctx: Arc<CudaContext>,
    stream: Arc<cudarc::driver::CudaStream>,
    blas: Arc<CudaBlas>,
    funcs: Arc<HashMap<&'static str, CudaFunction>>,
    name: String,
    cc: (i32, i32),
    pool: Arc<Mutex<BlockCache>>,
    /// `k_f32_to_bf16_bits` when bf16 GEMMs run on cuBLAS bf16 (tensor cores
    /// on compute capability >= 8.0); `None` keeps the f32 SGEMM emulation.
    bf16_cvt: Option<CudaFunction>,
    /// Per-kernel GPU timing (`CROWDGPT_KPROF`).
    kprof: Option<Mutex<KProf>>,
    /// CROWDGPT_KPROF=2: profiler keys of kernels include grid and block.
    kprof_shapes: bool,
    /// `k_transpose_f32`, used by the GEMM autotuner.
    transpose_fn: Option<CudaFunction>,
    /// GEMM autotuner: chosen plan per shape (`CROWDGPT_GEMM_TUNE=0` turns it off).
    gemm_tune: bool,
    gemm_tune_log: bool,
    gemm_plans: Mutex<HashMap<GemmKey, TuneState>>,
    /// bf16 copies that native bf16 GEMMs read in place of converting an
    /// operand (see `Backend::bf16_copy_add`). `CROWDGPT_BF16_COPIES=0`
    /// turns them off: every GEMM converts its operands.
    bf16_copies: Mutex<Bf16Copies>,
    bf16_copies_off: bool,
}

/// f32 memory with a bf16 copy for native bf16 GEMMs.
struct Bf16Region {
    id: u64,
    /// The f32 values: device address and length in elements.
    base: u64,
    len: usize,
    /// The bf16 copy, `len` packed values in the same layout.
    copy: u64,
    /// The f32 values changed since the copy was made.
    stale: bool,
}

#[derive(Default)]
struct Bf16Copies {
    next_id: u64,
    regions: Vec<Bf16Region>,
}

/// Autotuner state of one GEMM shape. Candidates measured back to back can
/// rank differently from the same GEMM inside the training step (one shape
/// here ran 2.3x slower in place), so after a quick back-to-back screen the
/// best few candidates are timed on the shape's real calls, which still
/// compute the right result, and the fastest in place wins.
enum TuneState {
    Exploring {
        cands: Vec<GemmPlan>,
        /// (candidate index, start event, end event) of each real call so far.
        trials: Vec<(usize, usize, usize)>,
        screen: Vec<(GemmPlan, f32)>,
    },
    Done(GemmPlan),
}

/// An f32 GEMM as the engine requests it, in the row-major view used by
/// `gemm_ld` / `bgemm_ld` (strides are 0 for an unbatched GEMM).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GemmKey {
    batch: usize,
    op_a: bool,
    op_b: bool,
    m: usize,
    n: usize,
    k: usize,
    lda: usize,
    ldb: usize,
    ldc: usize,
    sa: usize,
    sb: usize,
    sc: usize,
}

/// How to run a GEMM: optionally transpose A and/or B into packed scratch
/// first (which flips that operand's op), then call cuBLAS. `algo` None means
/// `cublasSgemm*` with its own heuristic, `Some(a)` `cublasGemmEx` with
/// algorithm `a` (-1 = default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GemmPlan {
    flip_a: bool,
    flip_b: bool,
    algo: Option<i32>,
}

const PLAN_DEFAULT: GemmPlan = GemmPlan {
    flip_a: false,
    flip_b: false,
    algo: None,
};

/// GEMMs below this many flops run with the default plan: tuning them costs
/// more than it can save.
const GEMM_TUNE_MIN_FLOPS: f64 = 1e8;

/// In-place timings per candidate before a shape's plan is fixed.
const GEMM_TUNE_TRIALS: usize = 2;

/// `CROWDGPT_KPROF`: a pair of CUDA events around every kernel launch, GEMM,
/// copy and memset, summed by kernel name or GEMM shape. Events are resolved in
/// batches, so the CPU keeps running ahead of the GPU between batches.
#[derive(Default)]
struct KProf {
    /// (key, start event, end event); events stored as integers so the struct is Send.
    pending: Vec<(String, usize, usize)>,
    spare: Vec<usize>,
    /// key -> (calls, total ms)
    acc: HashMap<String, (u64, f64)>,
}

/// Caching allocator. `cuMemFree` synchronizes the whole device, so freeing the
/// per-call scratch of every backward stalls the CPU behind the GPU hundreds of
/// times per step. Freed blocks go back to a free list keyed by size, and an
/// allocation reuses the smallest free block at most 1/8 larger than it (the
/// step allocates many sizes a few percent apart). Every kernel and copy runs
/// on the one stream, so a block freed after its last use was enqueued is safe
/// to hand to the next work enqueued on that stream. When `cuMemAlloc` fails,
/// a cached block up to twice the size is used as it is, or else cached
/// blocks are freed until the allocation fits, so peak usage never exceeds
/// what the driver could give without the cache.
#[derive(Default)]
struct BlockCache {
    /// Live blocks: device pointer -> size in bytes.
    live: HashMap<u64, usize>,
    /// Free blocks by size (no empty lists).
    free: BTreeMap<usize, Vec<u64>>,
    cached_bytes: usize,
    /// Sum of live block sizes, and the high-water mark of live + cached
    /// (what PyTorch reports as reserved memory).
    live_bytes: usize,
    peak_reserved: usize,
    /// High-water mark of `live_bytes` since the last reset.
    peak_live: usize,
    disabled: bool,
}

impl BlockCache {
    /// Free cached blocks until `alloc` succeeds: first the smallest one that
    /// alone is large enough for `bytes`, then the largest ones. Freeing only
    /// what the allocation needs keeps the rest of the cache: releasing all of
    /// it made every later allocation of the step miss, so that with memory
    /// planned up to a small margin each micro-step released it again (each
    /// `cuMemFree` also synchronizes the device). Returns whether `alloc`
    /// succeeded.
    fn release_for(&mut self, bytes: usize, mut alloc: impl FnMut() -> bool) -> bool {
        // Largest first, with the smallest one >= bytes moved to the front.
        let mut sizes: Vec<usize> = self.free.keys().rev().copied().collect();
        if let Some(i) = sizes.iter().rposition(|&s| s >= bytes) {
            let s = sizes.remove(i);
            sizes.insert(0, s);
        }
        for s in sizes {
            while let Some(p) = self.take(s) {
                unsafe {
                    let _ = cu_sys::cuMemFree_v2(p as cu_sys::CUdeviceptr);
                }
                super::DRIVER_FREES.fetch_add(1, Ordering::Relaxed);
                if alloc() {
                    return true;
                }
            }
        }
        false
    }

    /// Take a free block of exactly `size` bytes out of the cache.
    fn take(&mut self, size: usize) -> Option<u64> {
        let v = self.free.get_mut(&size)?;
        let p = v.pop()?;
        if v.is_empty() {
            self.free.remove(&size);
        }
        self.cached_bytes -= size;
        Some(p)
    }

    /// Take the smallest free block of `bytes` up to `max` bytes, with its
    /// size.
    fn take_fit(&mut self, bytes: usize, max: usize) -> Option<(u64, usize)> {
        let size = *self.free.range(bytes..=max).next()?.0;
        self.take(size).map(|p| (p, size))
    }

    fn release_all(&mut self) {
        for (_, ptrs) in std::mem::take(&mut self.free) {
            for p in ptrs {
                unsafe {
                    let _ = cu_sys::cuMemFree_v2(p as cu_sys::CUdeviceptr);
                }
                super::DRIVER_FREES.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.cached_bytes = 0;
    }
}

/// Virtual architecture to compile the kernels for on a device of compute
/// capability `cc` (e.g. 121): the highest one this NVRTC supports that is not
/// above `cc`. PTX runs on any newer GPU (the driver compiles it), so an NVRTC
/// older than the GPU (CUDA 12.8 on a GB10, sm_121) still works.
fn nvrtc_arch(cc: i32) -> Result<i32> {
    use cudarc::nvrtc::sys;
    let mut n: std::ffi::c_int = 0;
    let ok = unsafe { sys::nvrtcGetNumSupportedArchs(&mut n) } == sys::nvrtcResult::NVRTC_SUCCESS;
    if !ok || n <= 0 {
        return Ok(cc);
    }
    let mut archs = vec![0 as std::ffi::c_int; n as usize];
    if unsafe { sys::nvrtcGetSupportedArchs(archs.as_mut_ptr()) } != sys::nvrtcResult::NVRTC_SUCCESS
    {
        return Ok(cc);
    }
    match pick_arch(cc, &archs) {
        Some(a) => Ok(a),
        None => {
            let (mut maj, mut min) = (0, 0);
            unsafe {
                sys::nvrtcVersion(&mut maj, &mut min);
            }
            Err(anyhow!(
                "NVRTC {maj}.{min} cannot compile for compute capability {}.{} (lowest \
                 supported: compute_{}); use a CUDA toolkit that still supports this GPU, \
                 e.g. the CUDA 12 NVRTC of the CrowdGPT Python venv",
                cc / 10,
                cc % 10,
                archs.iter().min().unwrap_or(&0)
            ))
        }
    }
}

/// `cc` itself if supported, else the highest supported architecture below it.
fn pick_arch(cc: i32, supported: &[i32]) -> Option<i32> {
    supported.iter().copied().filter(|&a| a <= cc).max()
}

impl CudaBackend {
    pub fn new() -> Result<Self> {
        if !nvidia_driver_present() {
            return Err(anyhow!("libcuda.so.1 not found"));
        }
        let ctx = CudaContext::new(0).map_err(|e| anyhow!("CudaContext::new: {e:?}"))?;
        let stream = ctx.default_stream();
        let (major, minor) = ctx
            .compute_capability()
            .map_err(|e| anyhow!("compute_capability: {e:?}"))?;
        let src = include_str!("../kernels.cu");
        let arch_num = nvrtc_arch(major * 10 + minor)?;
        let arch: &'static str = Box::leak(format!("compute_{arch_num}").into_boxed_str());
        let opts = CompileOptions {
            arch: Some(arch),
            // Match PyTorch's default math (no fast-math, no flush-to-zero).
            ftz: Some(false),
            prec_div: Some(true),
            prec_sqrt: Some(true),
            fmad: Some(true),
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(src, opts)
            .map_err(|e| anyhow!("NVRTC compile for {arch}: {e}"))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| anyhow!("load_module: {e:?}"))?;
        let mut funcs = HashMap::new();
        for &kname in super::KERNEL_NAMES {
            let f = module
                .load_function(kname)
                .map_err(|e| anyhow!("load_function {kname}: {e:?}"))?;
            funcs.insert(kname, f);
        }
        for &kname in super::EXTRA_KERNEL_NAMES {
            if let Ok(f) = module.load_function(kname) {
                funcs.insert(kname, f);
            }
        }
        let blas =
            Arc::new(CudaBlas::new(stream.clone()).map_err(|e| anyhow!("CudaBlas::new: {e:?}"))?);
        let name = ctx.name().unwrap_or_else(|_| "CUDA GPU".into());
        let bf16_cvt = module.load_function("k_f32_to_bf16_bits").ok();
        let mut me = Self {
            ctx,
            stream,
            blas,
            funcs: Arc::new(funcs),
            name,
            cc: (major, minor),
            pool: Arc::new(Mutex::new(BlockCache {
                disabled: crate::env_flag("CROWDGPT_NO_ALLOC_CACHE"),
                ..Default::default()
            })),
            bf16_cvt: None,
            bf16_copies: Mutex::new(Bf16Copies::default()),
            bf16_copies_off: matches!(
                std::env::var("CROWDGPT_BF16_COPIES")
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase()
                    .as_str(),
                "0" | "false" | "no" | "off"
            ),
            kprof: crate::env_flag("CROWDGPT_KPROF").then(|| Mutex::new(KProf::default())),
            kprof_shapes: std::env::var("CROWDGPT_KPROF").is_ok_and(|v| v.trim() == "2"),
            transpose_fn: module.load_function("k_transpose_f32").ok(),
            gemm_tune: !matches!(
                std::env::var("CROWDGPT_GEMM_TUNE")
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase()
                    .as_str(),
                "0" | "false" | "no" | "off"
            ),
            gemm_tune_log: crate::env_flag("CROWDGPT_GEMM_TUNE_LOG"),
            gemm_plans: Mutex::new(HashMap::new()),
        };
        // CROWDGPT_BF16_GEMM=native forces cuBLAS bf16 GEMMs (e.g. to check them
        // on a pre-Ampere card, where cuBLAS runs them without tensor cores);
        // =emulate keeps the f32 SGEMM path. Like the boolean switches, the
        // usual on/off words are accepted. Default: native on cc >= 8.0.
        let want_native = match std::env::var("CROWDGPT_BF16_GEMM")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "native" | "1" | "true" | "yes" | "on" => true,
            "emulate" | "emulated" | "0" | "false" | "no" | "off" => false,
            _ => major >= 8,
        };
        if want_native {
            me.bf16_cvt = bf16_cvt;
            match me.probe_bf16_gemm() {
                Ok(()) => {}
                Err(e) => {
                    eprintln!(
                        "bf16 GEMM via cuBLAS unavailable ({e}); emulating bf16 with f32 SGEMM"
                    );
                    me.bf16_cvt = None;
                }
            }
        }
        Ok(me)
    }

    /// Start a timed region when `CROWDGPT_KPROF` is on.
    fn kp_begin(&self) -> Option<usize> {
        let kp = self.kprof.as_ref()?;
        let mut kp = kp.lock().unwrap();
        let ev = Self::kp_event(&mut kp)?;
        unsafe {
            cu_sys::cuEventRecord(ev as cu_sys::CUevent, self.stream.cu_stream());
        }
        Some(ev)
    }

    /// End the region started by `kp_begin` and file it under `key()`.
    fn kp_end(&self, start: Option<usize>, key: impl FnOnce() -> String) {
        let (Some(start), Some(kp)) = (start, self.kprof.as_ref()) else {
            return;
        };
        let mut kp = kp.lock().unwrap();
        let Some(end) = Self::kp_event(&mut kp) else {
            return;
        };
        unsafe {
            cu_sys::cuEventRecord(end as cu_sys::CUevent, self.stream.cu_stream());
        }
        kp.pending.push((key(), start, end));
        if kp.pending.len() >= 4096 {
            Self::kp_resolve(&mut kp);
        }
    }

    fn kp_event(kp: &mut KProf) -> Option<usize> {
        if let Some(e) = kp.spare.pop() {
            return Some(e);
        }
        let mut ev: cu_sys::CUevent = std::ptr::null_mut();
        let r = unsafe { cu_sys::cuEventCreate(&mut ev, 0) };
        (r == cu_sys::CUresult::CUDA_SUCCESS).then_some(ev as usize)
    }

    fn kp_resolve(kp: &mut KProf) {
        let pending = std::mem::take(&mut kp.pending);
        for (key, s, e) in pending {
            let mut ms = 0f32;
            unsafe {
                cu_sys::cuEventSynchronize(e as cu_sys::CUevent);
                cu_sys::cuEventElapsedTime(&mut ms, s as cu_sys::CUevent, e as cu_sys::CUevent);
            }
            let ent = kp.acc.entry(key).or_insert((0, 0.0));
            ent.0 += 1;
            ent.1 += ms as f64;
            kp.spare.push(s);
            kp.spare.push(e);
        }
    }

    /// Allocate a raw device block through the block cache.
    fn raw_alloc(&self, bytes: usize) -> Result<u64> {
        let bytes = bytes.max(4).div_ceil(512) * 512;
        let mut pool = self.pool.lock().unwrap();
        let (dptr, bytes) = match pool.take_fit(bytes, bytes + bytes / 8) {
            Some(hit) => hit,
            None => 'miss: {
                self.ctx.bind_to_thread().ok();
                let mut dptr: cu_sys::CUdeviceptr = 0;
                let mut r = unsafe { cu_sys::cuMemAlloc_v2(&mut dptr, bytes) };
                if r != cu_sys::CUresult::CUDA_SUCCESS && pool.cached_bytes > 0 {
                    // Out of memory: a cached block up to twice the size is
                    // used as it is rather than freed for a smaller one, so
                    // that two sizes needed at different times stop trading
                    // places in the cache (each cuMemFree syncs the device).
                    if let Some(hit) = pool.take_fit(bytes, 2 * bytes) {
                        break 'miss hit;
                    }
                    pool.release_for(bytes, || {
                        r = unsafe { cu_sys::cuMemAlloc_v2(&mut dptr, bytes) };
                        r == cu_sys::CUresult::CUDA_SUCCESS
                    });
                }
                if r != cu_sys::CUresult::CUDA_SUCCESS {
                    return Err(anyhow!("cuMemAlloc_v2({bytes}): {r:?}"));
                }
                super::DRIVER_ALLOCS.fetch_add(1, Ordering::Relaxed);
                (dptr as u64, bytes)
            }
        };
        pool.live.insert(dptr, bytes);
        pool.live_bytes += bytes;
        pool.peak_live = pool.peak_live.max(pool.live_bytes);
        pool.peak_reserved = pool.peak_reserved.max(pool.live_bytes + pool.cached_bytes);
        Ok(dptr)
    }

    /// Write `n` f32 values at `src` as packed bf16 bits at `dst` (RNE).
    fn to_bf16_bits(&self, f: &CudaFunction, dst: u64, src: u64, n: usize) -> Result<()> {
        let mut a_dst = dst;
        let mut a_src = src;
        let mut a_n = n as i64;
        let mut ptrs: [*mut c_void; 3] = [
            &mut a_dst as *mut u64 as *mut c_void,
            &mut a_src as *mut u64 as *mut c_void,
            &mut a_n as *mut i64 as *mut c_void,
        ];
        let grid = n.div_ceil(4 * 256).clamp(1, 4096) as u32;
        unsafe {
            cu_sys::cuLaunchKernel(
                f.cu_function(),
                grid,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream.cu_stream(),
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
            .result()
            .map_err(|e| anyhow!("cuLaunchKernel k_f32_to_bf16_bits: {e:?}"))
        }
    }

    /// Row-major C = alpha * op(bf16(A)) * op(bf16(B)) + beta * C with f32
    /// accumulation and f32 C, through cuBLAS bf16 GEMM.
    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_raw(
        &self,
        op_a: bool,
        op_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: u64,
        lda: usize,
        b: u64,
        ldb: usize,
        beta: f32,
        c: u64,
        ldc: usize,
    ) -> Result<()> {
        let f = self
            .bf16_cvt
            .as_ref()
            .ok_or_else(|| anyhow!("bf16 GEMM is not enabled on this device"))?;
        if m == 0 || n == 0 {
            return Ok(());
        }
        // Elements spanned by each operand: rows * ld, minus the tail of the last row.
        let (a_rows, a_cols) = if op_a { (k, m) } else { (m, k) };
        let (b_rows, b_cols) = if op_b { (n, k) } else { (k, n) };
        let a_n = if a_rows == 0 {
            0
        } else {
            (a_rows - 1) * lda + a_cols
        };
        let b_n = if b_rows == 0 {
            0
        } else {
            (b_rows - 1) * ldb + b_cols
        };
        // An operand with a bf16 copy is read from it; the others are
        // converted into scratch.
        let a_copy = self.bf16_copy_of(f, a, a_n)?;
        let b_copy = self.bf16_copy_of(f, b, b_n)?;
        let a_bytes = if a_copy.is_some() {
            0
        } else {
            (a_n * 2).div_ceil(256) * 256
        };
        let b_bytes = if b_copy.is_some() { 0 } else { b_n * 2 };
        let scratch = if a_bytes + b_bytes > 0 {
            Some(self.raw_alloc(a_bytes + b_bytes)?)
        } else {
            None
        };
        let a16 = a_copy.unwrap_or_else(|| scratch.unwrap_or(0));
        let b16 = b_copy.unwrap_or_else(|| scratch.unwrap_or(0) + a_bytes as u64);
        let res = (|| -> Result<()> {
            self.ctx.bind_to_thread().ok();
            if scratch.is_some() {
                let t = self.kp_begin();
                if a_copy.is_none() && a_n > 0 {
                    self.to_bf16_bits(f, a16, a, a_n)?;
                }
                if b_copy.is_none() && b_n > 0 {
                    self.to_bf16_bits(f, b16, b, b_n)?;
                }
                self.kp_end(t, || "k_f32_to_bf16_bits (gemm operands)".into());
            }
            let t = self.kp_begin();
            let transa = if op_b {
                blas_sys::cublasOperation_t::CUBLAS_OP_T
            } else {
                blas_sys::cublasOperation_t::CUBLAS_OP_N
            };
            let transb = if op_a {
                blas_sys::cublasOperation_t::CUBLAS_OP_T
            } else {
                blas_sys::cublasOperation_t::CUBLAS_OP_N
            };
            let st = unsafe {
                blas_sys::cublasGemmEx(
                    *self.blas.handle(),
                    transa,
                    transb,
                    n as i32,
                    m as i32,
                    k as i32,
                    &alpha as *const f32 as *const c_void,
                    b16 as *const c_void,
                    blas_sys::cudaDataType_t::CUDA_R_16BF,
                    ldb as i32,
                    a16 as *const c_void,
                    blas_sys::cudaDataType_t::CUDA_R_16BF,
                    lda as i32,
                    &beta as *const f32 as *const c_void,
                    c as *mut c_void,
                    blas_sys::cudaDataType_t::CUDA_R_32F,
                    ldc as i32,
                    blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
            };
            self.kp_end(t, || gemm_key("gemm_bf16", 1, op_a, op_b, m, n, k));
            self.check(st)
        })();
        // The block goes back to the cache; work enqueued later on the one
        // stream runs after this GEMM, so reusing it is safe.
        if let Some(scratch) = scratch {
            self.free_raw(scratch)?;
        }
        res
    }

    /// The bf16 copy of the `n` f32 values at `ptr`, when a registered copy
    /// holds all of them; a stale copy is made again first.
    fn bf16_copy_of(&self, f: &CudaFunction, ptr: u64, n: usize) -> Result<Option<u64>> {
        if n == 0 {
            return Ok(None);
        }
        let mut copies = self.bf16_copies.lock().unwrap();
        let end = ptr + (n * 4) as u64;
        let Some(r) = copies
            .regions
            .iter_mut()
            .find(|r| r.base <= ptr && end <= r.base + (r.len * 4) as u64)
        else {
            return Ok(None);
        };
        if r.stale {
            self.ctx.bind_to_thread().ok();
            let t = self.kp_begin();
            self.to_bf16_bits(f, r.copy, r.base, r.len)?;
            self.kp_end(t, || "k_f32_to_bf16_bits (bf16 copies)".into());
            r.stale = false;
        }
        Ok(Some(r.copy + (ptr - r.base) / 2))
    }

    /// One small bf16 GEMM checked against the exact result.
    fn probe_bf16_gemm(&self) -> Result<()> {
        let (m, n, k) = (8usize, 8usize, 16usize);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32 - 3.0) * 0.5).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
        let mut want = vec![0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                want[r * n + c] = (0..k).map(|i| a[r * k + i] * b[i * n + c]).sum();
            }
        }
        let bytes = (m * k + k * n + m * n) * 4;
        let base = self.raw_alloc(bytes)?;
        let (pa, pb, pc) = (
            base,
            base + (m * k * 4) as u64,
            base + ((m * k + k * n) * 4) as u64,
        );
        let mut got = vec![0f32; m * n];
        let res = (|| -> Result<()> {
            self.ctx.bind_to_thread().ok();
            unsafe {
                cu_sys::cuMemcpyHtoD_v2(pa, a.as_ptr() as *const c_void, m * k * 4)
                    .result()
                    .map_err(|e| anyhow!("{e:?}"))?;
                cu_sys::cuMemcpyHtoD_v2(pb, b.as_ptr() as *const c_void, k * n * 4)
                    .result()
                    .map_err(|e| anyhow!("{e:?}"))?;
            }
            self.gemm_bf16_raw(false, false, m, n, k, 1.0, pa, k, pb, n, 0.0, pc, n)?;
            self.sync()?;
            unsafe {
                cu_sys::cuMemcpyDtoH_v2(got.as_mut_ptr() as *mut c_void, pc, m * n * 4)
                    .result()
                    .map_err(|e| anyhow!("{e:?}"))?;
            }
            Ok(())
        })();
        self.free_raw(base)?;
        res?;
        if got != want {
            return Err(anyhow!("probe result mismatch"));
        }
        Ok(())
    }

    fn check(&self, status: blas_sys::cublasStatus_t) -> Result<()> {
        if status == blas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(anyhow!("cuBLAS error {status:?}"))
        }
    }
}

impl CudaBackend {
    /// An f32 GEMM through the plan the autotuner chose for its shape.
    fn f32_gemm(
        &self,
        key: &GemmKey,
        alpha: f32,
        a: u64,
        b: u64,
        beta: f32,
        c: u64,
    ) -> Result<GemmPlan> {
        if key.m == 0 || key.n == 0 || key.batch == 0 {
            return Ok(PLAN_DEFAULT);
        }
        let flops = 2.0 * key.batch as f64 * key.m as f64 * key.n as f64 * key.k as f64;
        if !(self.gemm_tune && self.transpose_fn.is_some() && flops >= GEMM_TUNE_MIN_FLOPS) {
            return self
                .gemm_run(key, PLAN_DEFAULT, alpha, a, b, beta, c)
                .map(|_| PLAN_DEFAULT);
        }
        let mut plans = self.gemm_plans.lock().unwrap();
        if !plans.contains_key(key) {
            let screen = self.gemm_screen(key, a, b);
            // Keep the default, the layout flips and the best screened algorithms.
            let mut cands = vec![PLAN_DEFAULT];
            for (fa, fb) in [(false, true), (true, false), (true, true)] {
                cands.push(GemmPlan {
                    flip_a: fa,
                    flip_b: fb,
                    algo: None,
                });
            }
            for (p, _) in screen.iter().take(4) {
                if !cands.contains(p) {
                    cands.push(*p);
                }
            }
            // Drop candidates that failed the screen (unsupported or out of memory).
            cands.retain(|p| screen.iter().any(|(q, _)| q == p));
            if cands.is_empty() {
                cands.push(PLAN_DEFAULT);
            }
            plans.insert(
                *key,
                TuneState::Exploring {
                    cands,
                    trials: Vec::new(),
                    screen,
                },
            );
        }
        let state = plans.get_mut(key).unwrap();
        let (plan, trial) = match state {
            TuneState::Done(p) => (*p, None),
            TuneState::Exploring { cands, trials, .. } => {
                let idx = trials.len() % cands.len();
                (cands[idx], Some(idx))
            }
        };
        drop(plans);
        let ev0 = trial.and_then(|_| self.tune_event());
        if let Some(e) = ev0 {
            unsafe {
                cu_sys::cuEventRecord(e as cu_sys::CUevent, self.stream.cu_stream());
            }
        }
        let r = match self.gemm_run(key, plan, alpha, a, b, beta, c) {
            Err(_) if plan != PLAN_DEFAULT => {
                // e.g. no memory for a transposed operand: the plain call needs none.
                self.gemm_run(key, PLAN_DEFAULT, alpha, a, b, beta, c)
                    .map(|_| PLAN_DEFAULT)
            }
            r => r.map(|_| plan),
        };
        if let (Some(idx), Some(e0)) = (trial, ev0)
            && let Some(e1) = self.tune_event()
        {
            unsafe {
                cu_sys::cuEventRecord(e1 as cu_sys::CUevent, self.stream.cu_stream());
            }
            let mut plans = self.gemm_plans.lock().unwrap();
            if let Some(TuneState::Exploring {
                cands,
                trials,
                screen,
            }) = plans.get_mut(key)
            {
                trials.push((idx, e0, e1));
                if trials.len() >= cands.len() * GEMM_TUNE_TRIALS {
                    let chosen = self.tune_decide(key, cands, trials, screen);
                    plans.insert(*key, TuneState::Done(chosen));
                }
            }
        }
        r
    }

    fn tune_event(&self) -> Option<usize> {
        let mut ev: cu_sys::CUevent = std::ptr::null_mut();
        let r = unsafe { cu_sys::cuEventCreate(&mut ev, 0) };
        (r == cu_sys::CUresult::CUDA_SUCCESS).then_some(ev as usize)
    }

    /// Pick the candidate with the lowest mean in-place time. The default must
    /// be beaten by 3%, so near-ties keep cuBLAS's own choice.
    fn tune_decide(
        &self,
        key: &GemmKey,
        cands: &[GemmPlan],
        trials: &[(usize, usize, usize)],
        screen: &[(GemmPlan, f32)],
    ) -> GemmPlan {
        let mut sum = vec![0f64; cands.len()];
        let mut cnt = vec![0usize; cands.len()];
        for &(i, e0, e1) in trials {
            let mut ms = 0f32;
            unsafe {
                cu_sys::cuEventSynchronize(e1 as cu_sys::CUevent);
                cu_sys::cuEventElapsedTime(&mut ms, e0 as cu_sys::CUevent, e1 as cu_sys::CUevent);
                cu_sys::cuEventDestroy_v2(e0 as cu_sys::CUevent);
                cu_sys::cuEventDestroy_v2(e1 as cu_sys::CUevent);
            }
            sum[i] += ms as f64;
            cnt[i] += 1;
        }
        let mean: Vec<f64> = (0..cands.len())
            .map(|i| {
                if cnt[i] > 0 {
                    sum[i] / cnt[i] as f64
                } else {
                    f64::INFINITY
                }
            })
            .collect();
        let base = cands
            .iter()
            .position(|p| *p == PLAN_DEFAULT)
            .map(|i| mean[i])
            .unwrap_or(f64::INFINITY);
        let (bi, best) = mean
            .iter()
            .copied()
            .enumerate()
            .min_by(|x, y| x.1.total_cmp(&y.1))
            .unwrap_or((0, base));
        let plan = if best < base * 0.97 {
            cands[bi]
        } else {
            PLAN_DEFAULT
        };
        if self.gemm_tune_log {
            let scr: Vec<String> = screen
                .iter()
                .take(4)
                .map(|(p, ms)| {
                    format!(
                        "{}{}={ms:.3}",
                        if *p == PLAN_DEFAULT { "default" } else { "" },
                        plan_tag(*p)
                    )
                })
                .collect();
            let inplace: Vec<String> = cands
                .iter()
                .zip(&mean)
                .map(|(p, ms)| {
                    format!(
                        "{}{}={ms:.3}",
                        if *p == PLAN_DEFAULT { "default" } else { "" },
                        plan_tag(*p)
                    )
                })
                .collect();
            eprintln!(
                "gemm tune {}: screen [{}] in place [{}] -> {}",
                gemm_key("", key.batch, key.op_a, key.op_b, key.m, key.n, key.k).trim(),
                scr.join(", "),
                inplace.join(", "),
                if plan == PLAN_DEFAULT {
                    "default".to_string()
                } else {
                    plan_tag(plan)
                }
            );
        }
        plan
    }

    /// Run `key` with `plan`: transpose the flipped operands into packed
    /// scratch, then call cuBLAS.
    #[allow(clippy::too_many_arguments)]
    fn gemm_run(
        &self,
        key: &GemmKey,
        plan: GemmPlan,
        alpha: f32,
        a: u64,
        b: u64,
        beta: f32,
        c: u64,
    ) -> Result<()> {
        let mut k2 = *key;
        let (mut a2, mut b2) = (a, b);
        let mut scratch: Vec<u64> = Vec::new();
        let res = (|| -> Result<()> {
            if plan.flip_a {
                // Stored A: [k, m] when op_a, else [m, k], row stride lda.
                let (r, cc) = if key.op_a {
                    (key.k, key.m)
                } else {
                    (key.m, key.k)
                };
                let (p, stride) = self.transposed_copy(a, r, cc, key.lda, key.sa, key.batch)?;
                scratch.push(p);
                a2 = p;
                k2.op_a = !key.op_a;
                k2.lda = r;
                k2.sa = stride;
            }
            if plan.flip_b {
                // Stored B: [n, k] when op_b, else [k, n], row stride ldb.
                let (r, cc) = if key.op_b {
                    (key.n, key.k)
                } else {
                    (key.k, key.n)
                };
                let (p, stride) = self.transposed_copy(b, r, cc, key.ldb, key.sb, key.batch)?;
                scratch.push(p);
                b2 = p;
                k2.op_b = !key.op_b;
                k2.ldb = r;
                k2.sb = stride;
            }
            self.cublas_f32(&k2, plan.algo, alpha, a2, b2, beta, c)
        })();
        for p in scratch {
            self.free_raw(p)?;
        }
        res
    }

    /// Transpose `batch` matrices of `rows x cols` (row stride `ld`, batch
    /// stride `stride`, 0 = shared) into packed scratch; returns the scratch
    /// pointer and its batch stride.
    fn transposed_copy(
        &self,
        src: u64,
        rows: usize,
        cols: usize,
        ld: usize,
        stride: usize,
        batch: usize,
    ) -> Result<(u64, usize)> {
        let f = self
            .transpose_fn
            .as_ref()
            .ok_or_else(|| anyhow!("k_transpose_f32 missing"))?;
        let nb = if stride == 0 { 1 } else { batch };
        let out_stride = if stride == 0 { 0 } else { rows * cols };
        let dst = self.raw_alloc(rows * cols * nb * 4)?;
        let mut a_dst = dst;
        let mut a_src = src;
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_ld = ld as i64;
        let mut a_si = stride as i64;
        let mut a_so = (rows * cols) as i64;
        let mut ptrs: [*mut c_void; 7] = [
            &mut a_dst as *mut u64 as *mut c_void,
            &mut a_src as *mut u64 as *mut c_void,
            &mut a_rows as *mut i32 as *mut c_void,
            &mut a_cols as *mut i32 as *mut c_void,
            &mut a_ld as *mut i64 as *mut c_void,
            &mut a_si as *mut i64 as *mut c_void,
            &mut a_so as *mut i64 as *mut c_void,
        ];
        let r = unsafe {
            cu_sys::cuLaunchKernel(
                f.cu_function(),
                cols.div_ceil(32) as u32,
                rows.div_ceil(32) as u32,
                nb as u32,
                32,
                8,
                1,
                0,
                self.stream.cu_stream(),
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
            .result()
        };
        if let Err(e) = r {
            self.free_raw(dst)?;
            return Err(anyhow!("cuLaunchKernel k_transpose_f32: {e:?}"));
        }
        Ok((dst, out_stride))
    }

    /// One cuBLAS f32 GEMM call for a row-major `key` (viewed column-major as
    /// C^T = op(B)^T op(A)^T).
    #[allow(clippy::too_many_arguments)]
    fn cublas_f32(
        &self,
        k: &GemmKey,
        algo: Option<i32>,
        alpha: f32,
        a: u64,
        b: u64,
        beta: f32,
        c: u64,
    ) -> Result<()> {
        let op = |t: bool| {
            if t {
                blas_sys::cublasOperation_t::CUBLAS_OP_T
            } else {
                blas_sys::cublasOperation_t::CUBLAS_OP_N
            }
        };
        let (transa, transb) = (op(k.op_b), op(k.op_a));
        let h = *self.blas.handle();
        let f32t = blas_sys::cudaDataType_t::CUDA_R_32F;
        let ap = &alpha as *const f32;
        let bp = &beta as *const f32;
        let st = unsafe {
            match (k.batch > 1, algo) {
                (false, None) => blas_sys::cublasSgemm_v2(
                    h,
                    transa,
                    transb,
                    k.n as i32,
                    k.m as i32,
                    k.k as i32,
                    ap,
                    b as *const f32,
                    k.ldb as i32,
                    a as *const f32,
                    k.lda as i32,
                    bp,
                    c as *mut f32,
                    k.ldc as i32,
                ),
                (true, None) => blas_sys::cublasSgemmStridedBatched(
                    h,
                    transa,
                    transb,
                    k.n as i32,
                    k.m as i32,
                    k.k as i32,
                    ap,
                    b as *const f32,
                    k.ldb as i32,
                    k.sb as i64,
                    a as *const f32,
                    k.lda as i32,
                    k.sa as i64,
                    bp,
                    c as *mut f32,
                    k.ldc as i32,
                    k.sc as i64,
                    k.batch as i32,
                ),
                (false, Some(al)) => blas_sys::cublasGemmEx(
                    h,
                    transa,
                    transb,
                    k.n as i32,
                    k.m as i32,
                    k.k as i32,
                    ap as *const c_void,
                    b as *const c_void,
                    f32t,
                    k.ldb as i32,
                    a as *const c_void,
                    f32t,
                    k.lda as i32,
                    bp as *const c_void,
                    c as *mut c_void,
                    f32t,
                    k.ldc as i32,
                    blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    gemm_algo(al),
                ),
                (true, Some(al)) => blas_sys::cublasGemmStridedBatchedEx(
                    h,
                    transa,
                    transb,
                    k.n as i32,
                    k.m as i32,
                    k.k as i32,
                    ap as *const c_void,
                    b as *const c_void,
                    f32t,
                    k.ldb as i32,
                    k.sb as i64,
                    a as *const c_void,
                    f32t,
                    k.lda as i32,
                    k.sa as i64,
                    bp as *const c_void,
                    c as *mut c_void,
                    f32t,
                    k.ldc as i32,
                    k.sc as i64,
                    k.batch as i32,
                    blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    gemm_algo(al),
                ),
            }
        };
        self.check(st)
    }

    /// Quick back-to-back screen: time every candidate plan once on the real
    /// operands (writing a scratch C). Returns the plans that ran, fastest first.
    fn gemm_screen(&self, key: &GemmKey, a: u64, b: u64) -> Vec<(GemmPlan, f32)> {
        let mut cands = vec![PLAN_DEFAULT];
        for (fa, fb) in [(false, true), (true, false), (true, true)] {
            cands.push(GemmPlan {
                flip_a: fa,
                flip_b: fb,
                algo: None,
            });
        }
        for al in -1..24 {
            cands.push(GemmPlan {
                flip_a: false,
                flip_b: false,
                algo: Some(al),
            });
        }
        let c_elems = if key.batch > 1 {
            (key.batch - 1) * key.sc + (key.m - 1) * key.ldc + key.n
        } else {
            (key.m - 1) * key.ldc + key.n
        };
        let Ok(ctmp) = self.raw_alloc(c_elems * 4) else {
            return vec![(PLAN_DEFAULT, 0.0)];
        };
        let mut ev: [cu_sys::CUevent; 2] = [std::ptr::null_mut(); 2];
        unsafe {
            cu_sys::cuEventCreate(&mut ev[0], 0);
            cu_sys::cuEventCreate(&mut ev[1], 0);
        }
        let mut timed: Vec<(GemmPlan, f32)> = Vec::new();
        for &p in &cands {
            // Warm-up run (and a check that cuBLAS accepts the algorithm).
            if self.gemm_run(key, p, 1.0, a, b, 0.0, ctmp).is_err() {
                continue;
            }
            let mut ms = 0f32;
            let ok;
            unsafe {
                cu_sys::cuEventRecord(ev[0], self.stream.cu_stream());
                ok = self.gemm_run(key, p, 1.0, a, b, 0.0, ctmp).is_ok();
                cu_sys::cuEventRecord(ev[1], self.stream.cu_stream());
                cu_sys::cuEventSynchronize(ev[1]);
                cu_sys::cuEventElapsedTime(&mut ms, ev[0], ev[1]);
            }
            if ok {
                timed.push((p, ms));
            }
        }
        unsafe {
            cu_sys::cuEventDestroy_v2(ev[0]);
            cu_sys::cuEventDestroy_v2(ev[1]);
        }
        let _ = self.free_raw(ctmp);
        timed.sort_by(|x, y| x.1.total_cmp(&y.1));
        timed
    }
}

/// Profiler suffix naming a non-default GEMM plan.
fn plan_tag(p: GemmPlan) -> String {
    if p == PLAN_DEFAULT {
        return String::new();
    }
    let mut t = String::from(" [");
    if p.flip_a {
        t += "flipA ";
    }
    if p.flip_b {
        t += "flipB ";
    }
    if let Some(a) = p.algo {
        t += &format!("algo{a}");
    }
    t.trim_end().to_string() + "]"
}

/// `cublasGemmAlgo_t` for -1 (default) and 0..=23.
fn gemm_algo(i: i32) -> blas_sys::cublasGemmAlgo_t {
    use blas_sys::cublasGemmAlgo_t::*;
    match i {
        0 => CUBLAS_GEMM_ALGO0,
        1 => CUBLAS_GEMM_ALGO1,
        2 => CUBLAS_GEMM_ALGO2,
        3 => CUBLAS_GEMM_ALGO3,
        4 => CUBLAS_GEMM_ALGO4,
        5 => CUBLAS_GEMM_ALGO5,
        6 => CUBLAS_GEMM_ALGO6,
        7 => CUBLAS_GEMM_ALGO7,
        8 => CUBLAS_GEMM_ALGO8,
        9 => CUBLAS_GEMM_ALGO9,
        10 => CUBLAS_GEMM_ALGO10,
        11 => CUBLAS_GEMM_ALGO11,
        12 => CUBLAS_GEMM_ALGO12,
        13 => CUBLAS_GEMM_ALGO13,
        14 => CUBLAS_GEMM_ALGO14,
        15 => CUBLAS_GEMM_ALGO15,
        16 => CUBLAS_GEMM_ALGO16,
        17 => CUBLAS_GEMM_ALGO17,
        18 => CUBLAS_GEMM_ALGO18,
        19 => CUBLAS_GEMM_ALGO19,
        20 => CUBLAS_GEMM_ALGO20,
        21 => CUBLAS_GEMM_ALGO21,
        22 => CUBLAS_GEMM_ALGO22,
        23 => CUBLAS_GEMM_ALGO23,
        _ => CUBLAS_GEMM_DFALT,
    }
}

/// Profiler key of a GEMM: kind, batch, transposes (row-major view) and shape.
fn gemm_key(
    kind: &str,
    batch: usize,
    op_a: bool,
    op_b: bool,
    m: usize,
    n: usize,
    k: usize,
) -> String {
    let t = |b: bool| if b { 'T' } else { 'N' };
    if batch > 1 {
        format!("{kind} {}{} {batch}x[{m}x{n}x{k}]", t(op_a), t(op_b))
    } else {
        format!("{kind} {}{} {m}x{n}x{k}", t(op_a), t(op_b))
    }
}

fn nvidia_driver_present() -> bool {
    unsafe {
        // cudarc already loads the driver dynamically; a cheap probe via dlopen.
        let name = std::ffi::CString::new("libcuda.so.1").unwrap();
        !libc::dlopen(name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD).is_null() || {
            let h = libc::dlopen(name.as_ptr(), libc::RTLD_LAZY);
            if h.is_null() {
                false
            } else {
                libc::dlclose(h);
                true
            }
        }
    }
}

impl Backend for CudaBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cuda
    }

    fn name(&self) -> String {
        self.name.clone()
    }

    fn compute_cap(&self) -> Option<(i32, i32)> {
        Some(self.cc)
    }

    fn has_kernel(&self, name: &str) -> bool {
        self.funcs.contains_key(name)
    }

    fn supports_bf16(&self) -> bool {
        // PyTorch's is_bf16_supported(including_emulation=True): True on
        // compute capability >= 8 or where the bf16 tensor path is emulated.
        // We emulate bf16 exactly on every CUDA card, so report support.
        true
    }

    fn native_bf16_gemm(&self) -> bool {
        self.bf16_cvt.is_some()
    }

    fn integrated(&self) -> bool {
        self.ctx
            .attribute(cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED)
            .is_ok_and(|v| v != 0)
    }

    fn bf16_copy_add(&self, ptr: u64, len: usize, now: bool) -> Result<Option<u64>> {
        let Some(f) = self.bf16_cvt.as_ref() else {
            return Ok(None);
        };
        if len == 0 || self.bf16_copies_off {
            return Ok(None);
        }
        // Without memory for the copy, GEMMs keep converting the operand.
        let Ok(copy) = self.raw_alloc(len * 2) else {
            return Ok(None);
        };
        if now {
            self.ctx.bind_to_thread().ok();
            let t = self.kp_begin();
            let r = self.to_bf16_bits(f, copy, ptr, len);
            self.kp_end(t, || "k_f32_to_bf16_bits (bf16 copies)".into());
            if let Err(e) = r {
                self.free_raw(copy).ok();
                return Err(e);
            }
        }
        let mut copies = self.bf16_copies.lock().unwrap();
        copies.next_id += 1;
        let id = copies.next_id;
        copies.regions.push(Bf16Region {
            id,
            base: ptr,
            len,
            copy,
            stale: !now,
        });
        Ok(Some(id))
    }

    fn bf16_copy_stale(&self, id: u64) {
        let mut copies = self.bf16_copies.lock().unwrap();
        if let Some(r) = copies.regions.iter_mut().find(|r| r.id == id) {
            r.stale = true;
        }
    }

    fn bf16_copy_remove(&self, id: u64) {
        let mut copies = self.bf16_copies.lock().unwrap();
        if let Some(i) = copies.regions.iter().position(|r| r.id == id) {
            let r = copies.regions.swap_remove(i);
            drop(copies);
            // Like GEMM scratch: later work on the one stream runs after the
            // GEMMs that read the copy.
            self.free_raw(r.copy).ok();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_ld(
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
        self.gemm_bf16_raw(
            op_a,
            op_b,
            m,
            n,
            k,
            alpha,
            a.ptr(),
            lda,
            b.ptr(),
            ldb,
            beta,
            c.ptr(),
            ldc,
        )
    }

    fn version(&self) -> String {
        // The cuBLAS library actually loaded (user-space CUDA, like
        // torch.version.cuda), e.g. 120903 -> "12.9".
        let mut v: i32 = 0;
        let st = unsafe { blas_sys::cublasGetVersion_v2(*self.blas.handle(), &mut v) };
        if st == blas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && v > 0 {
            format!("{}.{}", v / 10000, (v % 10000) / 100)
        } else {
            "unknown".into()
        }
    }

    fn alloc(&self, dev: &super::Device, bytes: usize) -> Result<Buf> {
        // The block is rounded to 512 bytes (alignment, and near-equal sizes share
        // blocks); the buffer itself keeps the requested length.
        let want = bytes.max(4);
        let dptr = self.raw_alloc(want)?;
        let bytes = want.div_ceil(512) * 512;
        Ok(Buf::from_parts(
            dev.clone(),
            dptr,
            bytes,
            0,
            want / 4,
            Box::new(()),
        ))
    }

    fn make_ptr(&self, base: u64, offset: usize) -> u64 {
        base + offset as u64
    }

    fn free_raw(&self, ptr: u64) -> Result<()> {
        let mut pool = self.pool.lock().unwrap();
        let bytes = pool.live.remove(&ptr);
        if let Some(b) = bytes {
            pool.live_bytes -= b;
        }
        if let (Some(bytes), false) = (bytes, pool.disabled) {
            pool.free.entry(bytes).or_default().push(ptr);
            pool.cached_bytes += bytes;
            return Ok(());
        }
        drop(pool);
        unsafe {
            let r = cu_sys::cuMemFree_v2(ptr as cu_sys::CUdeviceptr);
            if r != cu_sys::CUresult::CUDA_SUCCESS {
                return Err(anyhow!("cuMemFree_v2: {r:?}"));
            }
            super::DRIVER_FREES.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    fn peak_reserved_bytes(&self) -> Option<u64> {
        self.pool.lock().ok().map(|p| p.peak_reserved as u64)
    }

    fn reset_peak_reserved(&self) {
        if let Ok(mut p) = self.pool.lock() {
            p.peak_reserved = p.live_bytes + p.cached_bytes;
        }
    }

    fn live_bytes(&self) -> Option<(u64, u64)> {
        let p = self.pool.lock().ok()?;
        (!p.disabled).then_some((p.live_bytes as u64, p.peak_live as u64))
    }

    fn reset_peak_live(&self) {
        if let Ok(mut p) = self.pool.lock() {
            p.peak_live = p.live_bytes;
        }
    }

    fn trim_cache(&self) {
        self.ctx.bind_to_thread().ok();
        self.pool.lock().unwrap().release_all();
    }

    fn copy_htod(&self, buf: &Buf, src: &[f32]) -> Result<()> {
        self.ctx.bind_to_thread().ok();
        unsafe {
            cu_sys::cuMemcpyHtoDAsync_v2(
                buf.ptr() as cu_sys::CUdeviceptr,
                src.as_ptr() as *const c_void,
                src.len() * 4,
                self.stream.cu_stream(),
            )
            .result()
            .map_err(|e| anyhow!("H2D copy: {e:?}"))
        }
    }

    fn copy_raw_htod(&self, buf: &Buf, bytes: &[u8]) -> Result<()> {
        self.ctx.bind_to_thread().ok();
        unsafe {
            cu_sys::cuMemcpyHtoDAsync_v2(
                buf.ptr() as cu_sys::CUdeviceptr,
                bytes.as_ptr() as *const c_void,
                bytes.len(),
                self.stream.cu_stream(),
            )
            .result()
            .map_err(|e| anyhow!("H2D raw copy: {e:?}"))
        }
    }

    fn copy_dtoh(&self, buf: &Buf, dst: &mut [f32]) -> Result<()> {
        self.ctx.bind_to_thread().ok();
        unsafe {
            cu_sys::cuMemcpyDtoHAsync_v2(
                dst.as_mut_ptr() as *mut c_void,
                buf.ptr() as cu_sys::CUdeviceptr,
                dst.len() * 4,
                self.stream.cu_stream(),
            )
            .result()
            .map_err(|e| anyhow!("D2H copy: {e:?}"))
        }
    }

    fn copy_dtod(&self, dst: &Buf, src: &Buf) -> Result<()> {
        self.ctx.bind_to_thread().ok();
        let t = self.kp_begin();
        let r = unsafe {
            cu_sys::cuMemcpyDtoDAsync_v2(
                dst.ptr() as cu_sys::CUdeviceptr,
                src.ptr() as cu_sys::CUdeviceptr,
                dst.bytes().min(src.bytes()),
                self.stream.cu_stream(),
            )
            .result()
            .map_err(|e| anyhow!("D2D copy: {e:?}"))
        };
        self.kp_end(t, || "memcpy DtoD".into());
        r
    }

    fn memset_zero(&self, buf: &Buf) -> Result<()> {
        self.ctx.bind_to_thread().ok();
        let t = self.kp_begin();
        let r = unsafe {
            cu_sys::cuMemsetD8Async(
                buf.ptr() as cu_sys::CUdeviceptr,
                0,
                buf.bytes(),
                self.stream.cu_stream(),
            )
            .result()
            .map_err(|e| anyhow!("memset: {e:?}"))
        };
        self.kp_end(t, || "memset".into());
        r
    }

    fn sync(&self) -> Result<()> {
        self.stream
            .synchronize()
            .map_err(|e| anyhow!("stream synchronize: {e:?}"))
    }

    fn kprof_take(&self) -> Option<Vec<(String, u64, f64)>> {
        let kp = self.kprof.as_ref()?;
        let mut kp = kp.lock().unwrap();
        Self::kp_resolve(&mut kp);
        let mut v: Vec<(String, u64, f64)> =
            kp.acc.drain().map(|(k, (n, ms))| (k, n, ms)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        Some(v)
    }

    fn mem_info_driver(&self) -> (u64, u64) {
        let (free, total) = self.ctx.mem_get_info().unwrap_or((0, 0));
        (free as u64, total as u64)
    }

    fn mem_info(&self) -> (u64, u64) {
        let (free, total) = self.ctx.mem_get_info().unwrap_or((0, 0));
        // Cached free blocks are available to this process.
        let cached = self.pool.lock().map(|p| p.cached_bytes).unwrap_or(0);
        ((free + cached) as u64, total as u64)
    }

    fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[Arg],
    ) -> Result<()> {
        let func = self
            .funcs
            .get(name)
            .ok_or_else(|| anyhow!("missing CUDA kernel {name}"))?;
        self.ctx.bind_to_thread().ok();
        // Each kernel argument occupies an 8-byte slot (scalars are promoted
        // to 8-byte ABI slots; CUDA reads only the leading bytes it needs).
        let mut slots: Vec<u64> = vec![0u64; args.len()];
        let mut ptrs: Vec<*mut c_void> = Vec::with_capacity(args.len());
        for (i, a) in args.iter().enumerate() {
            match *a {
                Arg::Ptr(p) => slots[i] = p,
                Arg::I32(v) => slots[i] = v as u32 as u64,
                Arg::U32(v) => slots[i] = v as u64,
                Arg::I64(v) => slots[i] = v as u64,
                Arg::F32(v) => {
                    let bits = v.to_bits() as u64;
                    slots[i] = bits;
                }
            }
            ptrs.push(&mut slots[i] as *mut u64 as *mut c_void);
        }
        let t = self.kp_begin();
        let r = unsafe {
            cu_sys::cuLaunchKernel(
                func.cu_function(),
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                self.stream.cu_stream(),
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
            .result()
            .map_err(|e| anyhow!("cuLaunchKernel {name}: {e:?}"))
        };
        self.kp_end(t, || {
            if self.kprof_shapes {
                format!(
                    "{name} <{}x{}x{},{}x{}x{}>",
                    grid.0, grid.1, grid.2, block.0, block.1, block.2
                )
            } else {
                name.to_string()
            }
        });
        r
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
        let key = GemmKey {
            batch: 1,
            op_a,
            op_b,
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            sa: 0,
            sb: 0,
            sc: 0,
        };
        let t = self.kp_begin();
        let r = self.f32_gemm(&key, alpha, a.ptr(), b.ptr(), beta, c.ptr());
        let plan = *r.as_ref().unwrap_or(&PLAN_DEFAULT);
        self.kp_end(t, || {
            gemm_key("sgemm", 1, op_a, op_b, m, n, k) + &plan_tag(plan)
        });
        r.map(|_| ())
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
        let key = GemmKey {
            batch,
            op_a,
            op_b,
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            sa: stride_a,
            sb: stride_b,
            sc: stride_c,
        };
        let t = self.kp_begin();
        let r = self.f32_gemm(&key, alpha, a.ptr(), b.ptr(), beta, c.ptr());
        let plan = *r.as_ref().unwrap_or(&PLAN_DEFAULT);
        self.kp_end(t, || {
            gemm_key("sgemm_batched", batch, op_a, op_b, m, n, k) + &plan_tag(plan)
        });
        r.map(|_| ())
    }
}

#[cfg(test)]
mod arch_tests {
    use super::pick_arch;

    #[test]
    fn picks_device_or_highest_older_arch() {
        // CUDA 12.8 NVRTC on a GB10 (sm_121): compute_120.
        let cu128 = [
            50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90, 100, 101, 120,
        ];
        assert_eq!(pick_arch(121, &cu128), Some(120));
        assert_eq!(pick_arch(61, &cu128), Some(61));
        assert_eq!(pick_arch(103, &cu128), Some(101));
        // CUDA 13 NVRTC dropped Pascal: no architecture for sm_61.
        let cu13 = [75, 80, 86, 87, 88, 89, 90, 100, 103, 110, 120, 121];
        assert_eq!(pick_arch(61, &cu13), None);
        assert_eq!(pick_arch(121, &cu13), Some(121));
    }
}
