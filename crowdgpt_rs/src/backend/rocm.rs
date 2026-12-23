//! AMD ROCm/HIP backend.
//!
//! Mirrors the CUDA backend but talks to the HIP runtime, hipRTC and hipBLAS
//! through `libloading` (no link-time ROCm dependency). All HIP entry points are
//! resolved lazily, so the same binary runs on NVIDIA and AMD machines.

use anyhow::{Result, anyhow};
use libloading::Library;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use super::{Arg, Backend, BackendKind, Buf};

mod bf16;

// HIP ABI types.
type HipError = c_int;
type HipStream = *mut c_void;
type HipModule = *mut c_void;
type HipFunction = *mut c_void;
type HipDevice = c_int;

const HIP_SUCCESS: HipError = 0;
const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

// hipBLAS enums.
type HipblasHandle = *mut c_void;
const HIPBLAS_OP_N: c_int = 111;
const HIPBLAS_OP_T: c_int = 112;
const HIPBLAS_STATUS_SUCCESS: c_int = 0;

// hipRTC status.
const HIPRTC_SUCCESS: c_int = 0;

/// Layout-compatible subset of `hipDeviceProp_t`; we only read `name` and
/// `totalGlobalMem` plus query attributes through the API.
#[repr(C)]
struct HipDeviceProp {
    name: [c_char; 256],
    uuid: [u8; 16],
    luid: [u8; 8],
    luid_device_node_mask: u32,
    total_global_mem: usize,
    // The rest of the struct is not needed; over-allocate with a tail.
    _rest: [u8; 16384],
}

impl Default for HipDeviceProp {
    fn default() -> Self {
        Self {
            name: [0; 256],
            uuid: [0; 16],
            luid: [0; 8],
            luid_device_node_mask: 0,
            total_global_mem: 0,
            _rest: [0; 16384],
        }
    }
}

fn find_rocm_lib(names: &[&str]) -> Result<(Arc<Library>, PathBuf)> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    for var in ["ROCM_PATH", "HIP_PATH"] {
        if let Ok(p) = std::env::var(var) {
            dirs.push(PathBuf::from(&p).join("lib"));
            dirs.push(PathBuf::from(&p).join("lib64"));
        }
    }
    for d in [
        "/opt/rocm/lib",
        "/opt/rocm/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
    ] {
        dirs.push(PathBuf::from(d));
    }
    let mut last = String::new();
    for d in &dirs {
        for n in names {
            let path = d.join(n);
            if path.exists() {
                match unsafe { Library::new(&path) } {
                    Ok(lib) => return Ok((Arc::new(lib), path)),
                    Err(e) => last = format!("{}: {e}", path.display()),
                }
            }
        }
    }
    Err(anyhow!("ROCm library not found ({last})"))
}

type FnRtcCreate = unsafe extern "C" fn(
    *mut *mut c_void,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
type FnRtcCompile = unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int;
type FnRtcGetCodeSize = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
type FnRtcGetCode = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;
type FnRtcGetLogSize = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
type FnRtcGetLog = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;
type FnRtcDestroy = unsafe extern "C" fn(*mut *mut c_void) -> c_int;

struct HipApi {
    _hip: Arc<Library>,
    _hipblas: Arc<Library>,
    _hiprtc: Arc<Library>,
    device_get_count: unsafe extern "C" fn(*mut c_int) -> HipError,
    device_get_properties: unsafe extern "C" fn(*mut HipDeviceProp, HipDevice) -> HipError,
    device_synchronize: unsafe extern "C" fn() -> HipError,
    mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> HipError,
    malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError,
    free: unsafe extern "C" fn(*mut c_void) -> HipError,
    memcpy_h2d: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> HipError,
    memcpy_d2h: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> HipError,
    memset: unsafe extern "C" fn(*mut c_void, c_int, usize) -> HipError,
    module_load_data: unsafe extern "C" fn(*mut HipModule, *const c_void) -> HipError,
    module_get_function:
        unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> HipError,
    module_launch_kernel: unsafe extern "C" fn(
        HipFunction,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        HipStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> HipError,
    rtc_create: FnRtcCreate,
    rtc_compile: FnRtcCompile,
    rtc_get_code_size: FnRtcGetCodeSize,
    rtc_get_code: FnRtcGetCode,
    rtc_get_log_size: FnRtcGetLogSize,
    rtc_get_log: FnRtcGetLog,
    rtc_destroy: FnRtcDestroy,
    blas_create: unsafe extern "C" fn(*mut HipblasHandle) -> c_int,
    blas_destroy: unsafe extern "C" fn(HipblasHandle) -> c_int,
    blas_gemm_ex: Option<bf16::GemmEx>,
    blas_gemm_batch: Option<bf16::GemmBatchEx>,
    blas_sgemm: unsafe extern "C" fn(
        HipblasHandle,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const f32,
        *const f32,
        c_int,
        *const f32,
        c_int,
        *const f32,
        *mut f32,
        c_int,
    ) -> c_int,
    blas_sgemm_strided_batched: unsafe extern "C" fn(
        HipblasHandle,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const f32,
        *const f32,
        c_int,
        i64,
        *const f32,
        c_int,
        i64,
        *const f32,
        *mut f32,
        c_int,
        i64,
        c_int,
    ) -> c_int,
}

fn sym<T: Copy>(lib: &Library, name: &str) -> Result<T> {
    let cname = CString::new(name)?;
    let s =
        unsafe { lib.get::<T>(cname.as_bytes()) }.map_err(|e| anyhow!("resolve {name}: {e}"))?;
    Ok(*s)
}

impl HipApi {
    fn load() -> Result<Self> {
        let (hip, _) = find_rocm_lib(&[
            "libamdhip64.so",
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            "libamdhip64.so.5",
        ])?;
        let (blas, blas_path) = find_rocm_lib(&[
            "libhipblas.so",
            "libhipblas.so.3",
            "libhipblas.so.2",
            "libhipblas.so.1",
        ])?;
        let (rtc, _) = find_rocm_lib(&[
            "libhiprtc.so",
            "libhiprtc.so.7",
            "libhiprtc.so.6",
            "libhiprtc.so.5",
        ])?;
        Ok({
            Self {
                device_get_count: sym(&hip, "hipGetDeviceCount")?,
                device_get_properties: sym(&hip, "hipGetDevicePropertiesR0600")
                    .or_else(|_| sym(&hip, "hipGetDeviceProperties"))?,
                device_synchronize: sym(&hip, "hipDeviceSynchronize")?,
                mem_get_info: sym(&hip, "hipMemGetInfo")?,
                malloc: sym(&hip, "hipMalloc")?,
                free: sym(&hip, "hipFree")?,
                memcpy_h2d: sym(&hip, "hipMemcpy")?,
                memcpy_d2h: sym(&hip, "hipMemcpy")?,
                memset: sym(&hip, "hipMemset")?,
                module_load_data: sym(&hip, "hipModuleLoadData")?,
                module_get_function: sym(&hip, "hipModuleGetFunction")?,
                module_launch_kernel: sym(&hip, "hipModuleLaunchKernel")?,
                rtc_create: sym(&rtc, "hiprtcCreateProgram")?,
                rtc_compile: sym(&rtc, "hiprtcCompileProgram")?,
                rtc_get_code_size: sym(&rtc, "hiprtcGetCodeSize")?,
                rtc_get_code: sym(&rtc, "hiprtcGetCode")?,
                rtc_get_log_size: sym(&rtc, "hiprtcGetProgramLogSize")?,
                rtc_get_log: sym(&rtc, "hiprtcGetProgramLog")?,
                rtc_destroy: sym(&rtc, "hiprtcDestroyProgram")?,
                blas_create: sym(&blas, "hipblasCreate")?,
                blas_destroy: sym(&blas, "hipblasDestroy")?,
                // Older hipBLAS exposes the same symbol with different datatype
                // and compute enums. Only call the v3 ABI when verified.
                blas_gemm_ex: if bf16::is_v3(&blas_path) {
                    sym(&blas, "hipblasGemmEx").ok()
                } else {
                    None
                },
                blas_gemm_batch: if bf16::is_v3(&blas_path) {
                    sym(&blas, "hipblasGemmStridedBatchedEx").ok()
                } else {
                    None
                },
                blas_sgemm: sym(&blas, "hipblasSgemm")?,
                blas_sgemm_strided_batched: sym(&blas, "hipblasSgemmStridedBatched")?,
                _hip: hip,
                _hipblas: blas,
                _hiprtc: rtc,
            }
        })
    }
}

struct HipInner {
    #[allow(dead_code)]
    api: Arc<HipApi>,
    #[allow(dead_code)]
    module: HipModule,
    funcs: HashMap<&'static str, HipFunction>,
}

unsafe impl Send for HipInner {}
unsafe impl Sync for HipInner {}

impl Drop for HipInner {
    fn drop(&mut self) {
        // Modules are process-scoped; leave them for exit.
    }
}

unsafe impl Send for RocmBackend {}
unsafe impl Sync for RocmBackend {}

pub struct RocmBackend {
    api: Arc<HipApi>,
    inner: Arc<HipInner>,
    blas: HipblasHandle,
    name: String,
    cc: (i32, i32),
    gfx: String,
    native: bool,
    fast_attention: bool,
    bf16: Mutex<bf16::State>,
}

impl RocmBackend {
    fn new() -> Result<Self> {
        let api = Arc::new(HipApi::load()?);
        unsafe {
            let mut count: c_int = 0;
            let r = (api.device_get_count)(&mut count);
            if r != HIP_SUCCESS || count <= 0 {
                return Err(anyhow!("hipGetDeviceCount: status {r}, count {count}"));
            }
            let mut props = Box::<HipDeviceProp>::default();
            let r = (api.device_get_properties)(&mut *props, 0);
            if r != HIP_SUCCESS {
                return Err(anyhow!("hipGetDeviceProperties: status {r}"));
            }
            let name = CStr::from_ptr(props.name.as_ptr())
                .to_string_lossy()
                .to_string();
            let total = props.total_global_mem;
            // gfx arch string lives near the end of hipDeviceProp_t; query it
            // through the runtime once more via the raw bytes of the struct.
            let mut gfx = extract_gfx(&props);
            if gfx.is_empty() {
                gfx = "gfx".into();
            }
            let _ = total;
            let arch = format!("--gpu-architecture={gfx}");
            let src = CString::new(include_str!("../kernels.cu"))?;
            let cs_path = CString::new("kernels.cu")?;
            let mut prog: *mut c_void = std::ptr::null_mut();
            let r = (api.rtc_create)(
                &mut prog,
                src.as_ptr(),
                cs_path.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            );
            if r != HIPRTC_SUCCESS {
                return Err(anyhow!("hiprtcCreateProgram: status {r}"));
            }
            let opts = [CString::new(arch.as_str())?, CString::new("-O3")?];
            let opt_ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
            let r = (api.rtc_compile)(prog, opt_ptrs.len() as c_int, opt_ptrs.as_ptr());
            if r != HIPRTC_SUCCESS {
                let mut log_size: usize = 0;
                (api.rtc_get_log_size)(prog, &mut log_size);
                let mut log = vec![0u8; log_size.max(1)];
                (api.rtc_get_log)(prog, log.as_mut_ptr() as *mut c_char);
                let text = String::from_utf8_lossy(&log[..log_size.saturating_sub(1)]).into_owned();
                (api.rtc_destroy)(&mut prog);
                return Err(anyhow!("hipRTC compile failed ({arch}): {text}"));
            }
            let mut code_size: usize = 0;
            (api.rtc_get_code_size)(prog, &mut code_size);
            let mut code = vec![0u8; code_size];
            (api.rtc_get_code)(prog, code.as_mut_ptr() as *mut c_char);
            (api.rtc_destroy)(&mut prog);

            let mut module: HipModule = std::ptr::null_mut();
            let r = (api.module_load_data)(&mut module, code.as_ptr() as *const c_void);
            if r != HIP_SUCCESS {
                return Err(anyhow!("hipModuleLoadData: status {r}"));
            }
            let mut funcs = HashMap::new();
            let mut loaded: Vec<(&'static str, HipFunction)> = Vec::new();
            for &kname in super::KERNEL_NAMES
                .iter()
                .chain(super::EXTRA_KERNEL_NAMES)
                .chain(&["k_f32_to_bf16_bits"])
            {
                let ck = CString::new(kname)?;
                let mut f: HipFunction = std::ptr::null_mut();
                let r = (api.module_get_function)(&mut f, module, ck.as_ptr());
                if r == HIP_SUCCESS && !f.is_null() {
                    loaded.push((kname, f));
                }
            }
            for (k, f) in loaded {
                funcs.insert(k, f);
            }
            let mut handle: HipblasHandle = std::ptr::null_mut();
            let r = (api.blas_create)(&mut handle);
            if r != HIPBLAS_STATUS_SUCCESS {
                return Err(anyhow!("hipblasCreate: status {r}"));
            }
            // ROCm reports CC via the gfx arch; report a synthetic (major, minor)
            // matching gfxXY so headers keep a stable value.
            let cc = gfx_cc(&gfx);
            Ok(Self {
                inner: Arc::new(HipInner {
                    api: api.clone(),
                    module,
                    funcs,
                }),
                api,
                blas: handle,
                name,
                cc,
                gfx,
                native: false,
                fast_attention: std::env::var("CROWDGPT_BF16_ATTN").as_deref() == Ok("1"),
                bf16: Mutex::new(bf16::State::default()),
            })
        }
    }
}

fn extract_gfx(props: &HipDeviceProp) -> String {
    // gcnArchName is a 256-byte field after the CUDA-compatible prefix. To
    // avoid depending on the exact struct layout, scan for the first
    // "gfx" string inside the padded tail.
    let bytes = &props._rest;
    if let Some(pos) = bytes.windows(3).position(|w| w == b"gfx") {
        let end = bytes[pos..]
            .iter()
            .position(|&b| b == 0)
            .map(|n| pos + n)
            .unwrap_or(bytes.len());
        return String::from_utf8_lossy(&bytes[pos..end]).into_owned();
    }
    String::new()
}

fn gfx_cc(gfx: &str) -> (i32, i32) {
    let digits: String = gfx
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if digits.len() >= 2 {
        let (a, b) = digits.split_at(2);
        (
            a.parse().unwrap_or(0),
            b.chars().next().and_then(|c| c.to_digit(10)).unwrap_or(0) as i32,
        )
    } else {
        (0, 0)
    }
}

impl Drop for RocmBackend {
    fn drop(&mut self) {
        unsafe {
            if !self.blas.is_null() {
                (self.api.blas_destroy)(self.blas);
            }
        }
    }
}

impl Backend for RocmBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Rocm
    }

    fn name(&self) -> String {
        self.name.clone()
    }

    fn compute_cap(&self) -> Option<(i32, i32)> {
        Some(self.cc)
    }

    fn has_kernel(&self, name: &str) -> bool {
        self.inner.funcs.contains_key(name)
    }

    fn supports_bf16(&self) -> bool {
        true
    }

    fn native_bf16_gemm(&self) -> bool {
        self.native
    }

    fn native_bf16_attention(&self) -> bool {
        self.native && self.api.blas_gemm_batch.is_some() && self.fast_attention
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
        self.bf16.lock().unwrap().batch(
            self, batch, op_a, op_b, m, n, k, alpha, a, stride_a, b, stride_b, beta, c, stride_c,
        )
    }

    fn bf16_copy_add(&self, ptr: u64, len: usize, now: bool) -> Result<Option<u64>> {
        if !self.native || len == 0 {
            return Ok(None);
        }
        self.bf16.lock().unwrap().add(self, ptr, len, now)
    }

    fn bf16_copy_stale(&self, id: u64) {
        self.bf16.lock().unwrap().stale(id);
    }

    fn bf16_copy_remove(&self, id: u64) {
        self.bf16.lock().unwrap().remove(id);
    }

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
        self.bf16.lock().unwrap().gemm(
            self, op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
        )
    }

    fn version(&self) -> String {
        self.gfx.clone()
    }

    fn alloc(&self, dev: &super::Device, bytes: usize) -> Result<Buf> {
        let bytes = bytes.max(4);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let r = unsafe { (self.api.malloc)(&mut ptr, bytes) };
        if r != HIP_SUCCESS {
            return Err(anyhow!("hipMalloc({bytes}): status {r}"));
        }
        Ok(Buf::from_parts(
            dev.clone(),
            ptr as u64,
            bytes,
            0,
            bytes / 4,
            Box::new(()),
        ))
    }

    fn make_ptr(&self, base: u64, offset: usize) -> u64 {
        base + offset as u64
    }

    fn free_raw(&self, base: u64) -> Result<()> {
        let r = unsafe { (self.api.free)(base as *mut c_void) };
        if r != HIP_SUCCESS {
            return Err(anyhow!("hipFree: status {r}"));
        }
        Ok(())
    }

    fn copy_htod(&self, buf: &Buf, src: &[f32]) -> Result<()> {
        let r = unsafe {
            (self.api.memcpy_h2d)(
                buf.ptr() as *mut c_void,
                src.as_ptr() as *const c_void,
                src.len() * 4,
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if r != HIP_SUCCESS {
            return Err(anyhow!("hipMemcpy H2D: status {r}"));
        }
        Ok(())
    }

    fn copy_raw_htod(&self, buf: &Buf, bytes: &[u8]) -> Result<()> {
        let r = unsafe {
            (self.api.memcpy_h2d)(
                buf.ptr() as *mut c_void,
                bytes.as_ptr() as *const c_void,
                bytes.len(),
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if r != HIP_SUCCESS {
            return Err(anyhow!("hipMemcpy raw H2D: status {r}"));
        }
        Ok(())
    }

    fn copy_dtoh(&self, buf: &Buf, dst: &mut [f32]) -> Result<()> {
        let r = unsafe {
            (self.api.memcpy_d2h)(
                dst.as_mut_ptr() as *mut c_void,
                buf.ptr() as *const c_void,
                dst.len() * 4,
                HIP_MEMCPY_DEVICE_TO_HOST,
            )
        };
        if r != HIP_SUCCESS {
            return Err(anyhow!("hipMemcpy D2H: status {r}"));
        }
        Ok(())
    }

    fn copy_dtod(&self, dst: &Buf, src: &Buf) -> Result<()> {
        let n = dst.bytes().min(src.bytes());
        let r = unsafe {
            (self.api.memcpy_h2d)(
                dst.ptr() as *mut c_void,
                src.ptr() as *const c_void,
                n,
                HIP_MEMCPY_DEVICE_TO_DEVICE,
            )
        };
        if r != HIP_SUCCESS {
            return Err(anyhow!("hipMemcpy D2D: status {r}"));
        }
        Ok(())
    }

    fn memset_zero(&self, buf: &Buf) -> Result<()> {
        let r = unsafe { (self.api.memset)(buf.ptr() as *mut c_void, 0, buf.bytes()) };
        if r != HIP_SUCCESS {
            return Err(anyhow!("hipMemset: status {r}"));
        }
        Ok(())
    }

    fn sync(&self) -> Result<()> {
        let r = unsafe { (self.api.device_synchronize)() };
        if r != HIP_SUCCESS {
            return Err(anyhow!("hipDeviceSynchronize: status {r}"));
        }
        Ok(())
    }

    fn mem_info(&self) -> (u64, u64) {
        let mut free: usize = 0;
        let mut total: usize = 0;
        let r = unsafe { (self.api.mem_get_info)(&mut free, &mut total) };
        if r != HIP_SUCCESS {
            return (0, 0);
        }
        (free as u64, total as u64)
    }

    fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[Arg],
    ) -> Result<()> {
        let func = *self
            .inner
            .funcs
            .get(name)
            .ok_or_else(|| anyhow!("missing ROCm kernel {name}"))?;
        let mut slots: Vec<u64> = vec![0u64; args.len()];
        let mut ptrs: Vec<*mut c_void> = Vec::with_capacity(args.len());
        for (i, a) in args.iter().enumerate() {
            match *a {
                Arg::Ptr(p) => slots[i] = p,
                Arg::I32(v) => slots[i] = v as u32 as u64,
                Arg::U32(v) => slots[i] = v as u64,
                Arg::I64(v) => slots[i] = v as u64,
                Arg::F32(v) => slots[i] = v.to_bits() as u64,
            }
            ptrs.push(&mut slots[i] as *mut u64 as *mut c_void);
        }
        let r = unsafe {
            (self.api.module_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                std::ptr::null_mut(),
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if r != HIP_SUCCESS {
            return Err(anyhow!("hipModuleLaunchKernel {name}: status {r}"));
        }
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
        let transa = if op_b { HIPBLAS_OP_T } else { HIPBLAS_OP_N };
        let transb = if op_a { HIPBLAS_OP_T } else { HIPBLAS_OP_N };
        let st = unsafe {
            (self.api.blas_sgemm)(
                self.blas,
                transa,
                transb,
                n as c_int,
                m as c_int,
                k as c_int,
                &alpha,
                b.ptr() as *const f32,
                ldb as c_int,
                a.ptr() as *const f32,
                lda as c_int,
                &beta,
                c.ptr() as *mut f32,
                ldc as c_int,
            )
        };
        if st != HIPBLAS_STATUS_SUCCESS {
            return Err(anyhow!("hipblasSgemm failed: status {st}"));
        }
        Ok(())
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
        let transa = if op_b { HIPBLAS_OP_T } else { HIPBLAS_OP_N };
        let transb = if op_a { HIPBLAS_OP_T } else { HIPBLAS_OP_N };
        let st = unsafe {
            (self.api.blas_sgemm_strided_batched)(
                self.blas,
                transa,
                transb,
                n as c_int,
                m as c_int,
                k as c_int,
                &alpha,
                b.ptr() as *const f32,
                ldb as c_int,
                stride_b as i64,
                a.ptr() as *const f32,
                lda as c_int,
                stride_a as i64,
                &beta,
                c.ptr() as *mut f32,
                ldc as c_int,
                stride_c as i64,
                batch as c_int,
            )
        };
        if st != HIPBLAS_STATUS_SUCCESS {
            return Err(anyhow!("hipblasSgemmStridedBatched failed: status {st}"));
        }
        Ok(())
    }
}
