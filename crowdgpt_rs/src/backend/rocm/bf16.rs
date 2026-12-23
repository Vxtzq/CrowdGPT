//! hipBLAS 3.x BF16 inputs, FP32 accumulator and output. All conversions
//! and BLAS calls use the same HIP default stream. One lock covers lookup,
//! conversion, submission and recycling, including on concurrent callers.

use super::*;
use crate::backend::Device;
use anyhow::ensure;
use std::path::Path;

const HIP_R_16BF: c_int = 14;
const HIP_R_32F: c_int = 0;
const HIPBLAS_COMPUTE_32F: c_int = 2;
const HIPBLAS_GEMM_DEFAULT: c_int = 160;

pub(super) type GemmEx = unsafe extern "C" fn(
    HipblasHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    c_int,
    c_int,
    *const c_void,
    c_int,
    c_int,
    *const c_void,
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
) -> c_int;

pub(super) type GemmBatchEx = unsafe extern "C" fn(
    HipblasHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    c_int,
    c_int,
    i64,
    *const c_void,
    c_int,
    c_int,
    i64,
    *const c_void,
    *mut c_void,
    c_int,
    c_int,
    i64,
    c_int,
    c_int,
    c_int,
) -> c_int;

pub(super) fn is_v3(path: &Path) -> bool {
    path.canonicalize().ok().is_some_and(|p| {
        p.file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s == "libhipblas.so.3" || s.starts_with("libhipblas.so.3."))
    })
}

impl RocmBackend {
    pub(crate) fn device() -> Result<Device> {
        let mut backend = Self::new()?;
        let mode = std::env::var("CROWDGPT_BF16_GEMM").unwrap_or_default();
        let wanted = match mode.trim().to_ascii_lowercase().as_str() {
            "native" | "1" | "true" | "yes" | "on" => true,
            "emulate" | "emulated" | "0" | "off" | "no" | "false" => false,
            _ => backend.gfx.split(':').next() == Some("gfx1201"),
        };
        backend.native = wanted;
        let mut backend = Arc::new(backend);
        if wanted {
            let result = probe(&Device {
                inner: backend.clone(),
            });
            if let Err(e) = result {
                eprintln!("ROCm native bf16 GEMM unavailable ({e}), falling back to emulation");
                Arc::get_mut(&mut backend)
                    .ok_or_else(|| anyhow!("probe retained a device handle"))?
                    .native = false;
            }
        }
        if backend.fast_attention {
            let dev = Device {
                inner: backend.clone(),
            };
            let check = probe_attention(&dev);
            drop(dev);
            if let Err(e) = check {
                eprintln!("ROCm BF16 attention unavailable ({e}), retaining SGEMM");
                Arc::get_mut(&mut backend)
                    .ok_or_else(|| anyhow!("probe retained a device handle"))?
                    .fast_attention = false;
            } else {
                eprintln!("ROCm BF16 attention: hipblasGemmStridedBatchedEx (FP32 accumulate)");
            }
        }
        eprintln!(
            "ROCm bf16 GEMM: {}",
            if backend.native {
                "hipblasGemmEx (FP32 accumulate)"
            } else {
                "emulated (SGEMM)"
            }
        );
        Ok(Device { inner: backend })
    }

    fn pack(&self, dst: u64, src: u64, len: usize) -> Result<()> {
        self.launch(
            "k_f32_to_bf16_bits",
            (len.div_ceil(1024).clamp(1, 4096) as u32, 1, 1),
            (256, 1, 1),
            &[Arg::Ptr(dst), Arg::Ptr(src), Arg::I64(len as i64)],
        )
    }
}

// Probe the whole path, including rounding, row-major translation and FP32 C.
fn probe(dev: &Device) -> Result<()> {
    let (m, n, k) = (16, 32, 16);
    let a = dev.clone_htod(&vec![1.001; m * k])?;
    let b = dev.clone_htod(
        &(0..n * k)
            .map(|i| (i / k) as f32 - 15.0)
            .collect::<Vec<_>>(),
    )?;
    let c = dev.clone_htod(&vec![0.125; m * n])?;
    dev.gemm_bf16_ld(false, true, m, n, k, 1.0, &a, k, &b, k, 0.5, &c, n)?;
    for (i, v) in dev.clone_dtoh(&c)?.into_iter().enumerate() {
        ensure!(
            v == ((i % n) as f32 - 15.0) * k as f32 + 0.0625,
            "invalid BF16 probe result {v} at {i}"
        );
    }
    Ok(())
}

fn probe_attention(dev: &Device) -> Result<()> {
    ensure!(
        dev.native_bf16_attention(),
        "native hipBLAS 3.x BF16 batched GEMM required"
    );
    let (batch, m, n, k) = (2, 16, 32, 16);
    let a = dev.clone_htod(&vec![1.001; batch * m * k])?;
    let b = dev.clone_htod(
        &(0..batch * n * k)
            .map(|i| (i / k) as f32 - 15.0)
            .collect::<Vec<_>>(),
    )?;
    let c = dev.clone_htod(&vec![0.125; batch * m * n])?;
    dev.attention_gemm(
        true,
        batch,
        false,
        true,
        m,
        n,
        k,
        1.0,
        &a,
        m * k,
        &b,
        n * k,
        0.5,
        &c,
        m * n,
    )?;
    for (i, v) in dev.clone_dtoh(&c)?.into_iter().enumerate() {
        let col = i / (m * n) * n + i % n;
        ensure!(
            v == (col as f32 - 15.0) * k as f32 + 0.0625,
            "invalid BF16 batched result {v} at {i}"
        );
    }
    Ok(())
}

// Own raw storage without keeping a Device -> Buf -> Device cycle.
struct Packed {
    api: Arc<HipApi>,
    ptr: u64,
    len: usize,
}

impl Packed {
    fn new(gpu: &RocmBackend, len: usize) -> Result<Option<Self>> {
        let mut ptr = std::ptr::null_mut();
        let bytes = len
            .checked_mul(2)
            .ok_or_else(|| anyhow!("BF16 allocation overflow"))?;
        let r = unsafe { (gpu.api.malloc)(&mut ptr, bytes) };
        if r == 2 {
            return Ok(None);
        } // hipErrorOutOfMemory
        ensure!(
            r == HIP_SUCCESS,
            "hipMalloc({bytes} BF16 bytes): status {r}"
        );
        Ok(Some(Self {
            api: gpu.api.clone(),
            ptr: ptr as u64,
            len,
        }))
    }
}

impl Drop for Packed {
    fn drop(&mut self) {
        unsafe {
            (self.api.free)(self.ptr as *mut c_void);
        }
    }
}

struct CopyRegion {
    base: u64,
    len: usize,
    stale: bool,
    storage: Packed,
}

pub(super) struct State {
    copies: bool,
    regions: Vec<CopyRegion>,
    // Reuse a high-water buffer per GEMM operand and one transient copy.
    // hipFree on the hot path would synchronize the whole device.
    scratch: [Option<Packed>; 2],
    spare: Option<Packed>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            copies: !matches!(
                std::env::var("CROWDGPT_BF16_COPIES")
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase()
                    .as_str(),
                "0" | "off" | "false" | "no"
            ),
            regions: Vec::new(),
            scratch: [None, None],
            spare: None,
        }
    }
}

fn span(rows: usize, cols: usize, ld: usize, len: usize) -> Result<usize> {
    ensure!(
        ld >= cols && ld <= c_int::MAX as usize,
        "invalid BF16 stride {ld} for {cols} columns"
    );
    if rows == 0 || cols == 0 {
        return Ok(0);
    }
    let n = (rows - 1)
        .checked_mul(ld)
        .and_then(|x| x.checked_add(cols))
        .ok_or_else(|| anyhow!("BF16 operand span overflow"))?;
    ensure!(
        n <= len,
        "BF16 operand needs {n} elements, buffer has {len}"
    );
    Ok(n)
}

fn batch_span(batch: usize, rows: usize, cols: usize, stride: usize, len: usize) -> Result<usize> {
    if batch == 0 {
        return Ok(0);
    }
    let area = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow!("BF16 matrix size overflow"))?;
    ensure!(
        stride <= i64::MAX as usize && (batch <= 1 || stride >= area),
        "invalid BF16 batch stride"
    );
    let count = (batch - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(area))
        .ok_or_else(|| anyhow!("BF16 batch span overflow"))?;
    ensure!(
        count <= len,
        "BF16 batch needs {count} elements, buffer has {len}"
    );
    Ok(count)
}

impl State {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn batch(
        &mut self,
        gpu: &RocmBackend,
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
        ensure!(gpu.native_bf16_attention(), "BF16 attention unavailable");
        let call = gpu
            .api
            .blas_gemm_batch
            .ok_or_else(|| anyhow!("hipBLAS 3.x batched GEMM unavailable"))?;
        if batch == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        ensure!(
            k > 0 && batch.max(m).max(n).max(k) <= c_int::MAX as usize,
            "invalid BF16 batch dimensions"
        );
        let na = batch_span(batch, m, k, stride_a, a.len())?;
        let nb = batch_span(batch, n, k, stride_b, b.len())?;
        batch_span(batch, m, n, stride_c, c.len())?;
        let pa = self.operand(gpu, 0, a.ptr(), na)?;
        let pb = self.operand(gpu, 1, b.ptr(), nb)?;
        // Row-major matrices become transposes in hipBLAS. Strides are in elements.
        let status = unsafe {
            call(
                gpu.blas,
                if op_b { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                if op_a { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                n as c_int,
                m as c_int,
                k as c_int,
                (&raw const alpha).cast(),
                pb as *const c_void,
                HIP_R_16BF,
                (if op_b { k } else { n }) as c_int,
                stride_b as i64,
                pa as *const c_void,
                HIP_R_16BF,
                (if op_a { m } else { k }) as c_int,
                stride_a as i64,
                (&raw const beta).cast(),
                c.ptr() as *mut c_void,
                HIP_R_32F,
                n as c_int,
                stride_c as i64,
                batch as c_int,
                HIPBLAS_COMPUTE_32F,
                HIPBLAS_GEMM_DEFAULT,
            )
        };
        ensure!(
            status == HIPBLAS_STATUS_SUCCESS,
            "hipblasGemmStridedBatchedEx BF16 {batch}x{m}x{n}x{k} failed: {status}"
        );
        Ok(())
    }

    pub(super) fn add(
        &mut self,
        gpu: &RocmBackend,
        base: u64,
        len: usize,
        now: bool,
    ) -> Result<Option<u64>> {
        if !self.copies {
            return Ok(None);
        }
        let storage = match self.spare.take() {
            Some(s) if s.len >= len => s,
            old => {
                drop(old);
                let Some(s) = Packed::new(gpu, len)? else {
                    return Ok(None);
                };
                s
            }
        };
        let id = storage.ptr;
        if now {
            gpu.pack(id, base, len)?;
        }
        self.regions.push(CopyRegion {
            base,
            len,
            stale: !now,
            storage,
        });
        Ok(Some(id))
    }

    pub(super) fn stale(&mut self, id: u64) {
        if let Some(r) = self.regions.iter_mut().find(|r| r.storage.ptr == id) {
            r.stale = true;
        }
    }

    pub(super) fn remove(&mut self, id: u64) {
        if let Some(i) = self.regions.iter().position(|r| r.storage.ptr == id) {
            let r = self.regions.swap_remove(i);
            if r.storage.len <= 32 * 1024 * 1024
                && self.spare.as_ref().is_none_or(|s| s.len < r.storage.len)
            {
                self.spare = Some(r.storage);
            }
        }
    }

    fn operand(&mut self, gpu: &RocmBackend, slot: usize, src: u64, len: usize) -> Result<u64> {
        for r in self.regions.iter_mut().rev() {
            let Some(delta) = src.checked_sub(r.base) else {
                continue;
            };
            let offset = (delta / 4) as usize;
            if offset > r.len || len > r.len - offset {
                continue;
            }
            if r.stale {
                gpu.pack(r.storage.ptr, r.base, r.len)?;
                r.stale = false;
            }
            return Ok(r.storage.ptr + delta / 2);
        }
        let buf = &mut self.scratch[slot];
        if buf.as_ref().is_none_or(|s| s.len < len) {
            *buf = None;
            *buf = Packed::new(gpu, len)?;
            if buf.is_none() && self.spare.take().is_some() {
                *buf = Packed::new(gpu, len)?;
            }
        }
        let dst = buf
            .as_ref()
            .ok_or_else(|| anyhow!("out of memory for {len} BF16 elements"))?
            .ptr;
        gpu.pack(dst, src, len)?;
        Ok(dst)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm(
        &mut self,
        gpu: &RocmBackend,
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
        ensure!(gpu.native, "ROCm native BF16 disabled");
        let call = gpu
            .api
            .blas_gemm_ex
            .ok_or_else(|| anyhow!("hipBLAS 3.x hipblasGemmEx required"))?;
        if m == 0 || n == 0 {
            return Ok(());
        }
        ensure!(
            m.max(n).max(k) <= c_int::MAX as usize,
            "BF16 matrix dimension overflow"
        );
        let (ar, ac) = if op_a { (k, m) } else { (m, k) };
        let (br, bc) = if op_b { (n, k) } else { (k, n) };
        let an = span(ar, ac, lda, a.len())?;
        let bn = span(br, bc, ldb, b.len())?;
        span(m, n, ldc, c.len())?;
        if k == 0 {
            return gpu.gemm_ld(op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        }
        let a16 = self.operand(gpu, 0, a.ptr(), an)?;
        let b16 = self.operand(gpu, 1, b.ptr(), bn)?;
        // C^T = op(B)^T * op(A)^T. hipBLAS uses column-major storage.
        let status = unsafe {
            call(
                gpu.blas,
                if op_b { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                if op_a { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                n as c_int,
                m as c_int,
                k as c_int,
                (&raw const alpha).cast(),
                b16 as *const c_void,
                HIP_R_16BF,
                ldb as c_int,
                a16 as *const c_void,
                HIP_R_16BF,
                lda as c_int,
                (&raw const beta).cast(),
                c.ptr() as *mut c_void,
                HIP_R_32F,
                ldc as c_int,
                HIPBLAS_COMPUTE_32F,
                HIPBLAS_GEMM_DEFAULT,
            )
        };
        ensure!(
            status == HIPBLAS_STATUS_SUCCESS,
            "hipblasGemmEx BF16 {m}x{n}x{k} failed: status {status}"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_attention_strides_cover_only_the_last_matrix() {
        assert_eq!(batch_span(3, 5, 8, 48, 136).unwrap(), 136);
        assert!(batch_span(3, 5, 8, 48, 135).is_err());
        assert!(batch_span(3, 5, 8, 39, 136).is_err());
        assert!(batch_span(3, usize::MAX, 8, 48, 136).is_err());
        assert!(batch_span(usize::MAX, 5, 8, 48, usize::MAX).is_err());
        assert_eq!(batch_span(0, 5, 8, 48, 0).unwrap(), 0);
    }

    #[test]
    #[ignore = "requires ROCm native BF16 and CROWDGPT_BF16_ATTN=1"]
    fn rocm_native_bf16_attention_tiles() -> Result<()> {
        let dev = Device::rocm()?;
        ensure!(
            dev.native_bf16_attention(),
            "fallback cannot pass this test"
        );
        let (batch, m, n, k) = (3, 16, 32, 48);
        let (sa, sb, sc) = (m * k + 80, n * k + 32, m * n + 16);
        let round = |x| half::bf16::from_f32(x).to_f32();
        let data = |size: usize| {
            (0..size)
                .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.125 + 0.001)
                .collect::<Vec<_>>()
        };
        let a = data(batch * sa);
        let b = data(batch * sb);
        let da = dev.clone_htod(&a)?;
        let db = dev.clone_htod(&b)?;
        let _packed_a = dev.bf16_copy(&da, a.len(), true)?;
        // A nonzero query offset, shared K/V prefixes, and a padded output stride.
        let a_view = da.slice(64..(batch - 1) * sa + 64 + m * k);
        let b_view = db.slice(0..(batch - 1) * sb + n * k);
        for (ta, tb, beta) in [(false, true, 0.0), (false, false, 0.0), (true, false, 1.0)] {
            let mut want = vec![0.125; batch * sc];
            let dc = dev.clone_htod(&want)?;
            dev.attention_gemm(
                true, batch, ta, tb, m, n, k, 0.5, &a_view, sa, &b_view, sb, beta, &dc, sc,
            )?;
            for h in 0..batch {
                for i in 0..m {
                    for j in 0..n {
                        let mut dot = 0.0;
                        for p in 0..k {
                            let ai = h * sa + 64 + if ta { p * m + i } else { i * k + p };
                            let bi = h * sb + if tb { j * k + p } else { p * n + j };
                            dot += round(a[ai]) * round(b[bi]);
                        }
                        let idx = h * sc + i * n + j;
                        want[idx] = 0.5 * dot + beta * want[idx];
                    }
                }
            }
            for (i, (x, y)) in dev.clone_dtoh(&dc)?.into_iter().zip(want).enumerate() {
                ensure!(
                    (x - y).abs() < 2e-5,
                    "batched A^T={ta} B^T={tb} at {i}: got {x} expected {y}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires ROCm"]
    fn rocm_v17_bf16_rounding_boundaries() -> Result<()> {
        use crate::v17_engine::{k_rmsnorm_fwd, k_rope_bwd, k_rope_fwd};
        let dev = Device::rocm()?;
        let round = |x| half::bf16::from_f32(x).to_f32();
        for d in [96, 1536] {
            let x = (0..d)
                .map(|i| round((i % 19 + 1) as f32 * 0.0625))
                .collect::<Vec<_>>();
            let w = (0..d)
                .map(|i| 0.872 + (i % 13) as f32 * 0.018)
                .collect::<Vec<_>>();
            let dx = dev.clone_htod(&x)?;
            let dw = dev.clone_htod(&w)?;
            let out = dev.alloc(d)?;
            let rs = dev.alloc(1)?;
            for mode in [0, 1, 2] {
                k_rmsnorm_fwd(&dev, &out, &rs, &dx, &dw, None, 1, d, 1e-6, mode)?;
                let inv = dev.clone_dtoh(&rs)?[0];
                ensure!(
                    (inv - (x.iter().map(|z| z * z).sum::<f32>() / (d as f32) + 1e-6)
                        .sqrt()
                        .recip())
                    .abs()
                        < 1e-5
                );
                let mut distinguishes_double_rounding = false;
                for (i, a) in dev.clone_dtoh(&out)?.into_iter().enumerate() {
                    let weight = if mode == 2 { round(w[i]) } else { w[i] };
                    let y = x[i] * inv * weight;
                    let want = if mode == 0 { y } else { round(y) };
                    distinguishes_double_rounding |= round(round(x[i] * inv) * weight) != want;
                    ensure!(
                        (a - want).abs() < 1e-6,
                        "RMSNorm d={d} mode={mode} i={i}, got {a} expected {want}"
                    );
                }
                assert!(distinguishes_double_rounding);
            }
        }
        let x = (0..96)
            .map(|i| (i as f32 - 45.0) / 29.0)
            .collect::<Vec<_>>();
        let dx = dev.clone_htod(&x)?;
        let out = dev.alloc(96)?;
        let c = dev.clone_htod(&[0.754; 48])?;
        let s = dev.clone_htod(&[0.657; 48])?;
        for backward in [false, true] {
            let kernel = if backward { k_rope_bwd } else { k_rope_fwd };
            kernel(&dev, &out, &dx, &c, &s, 1, 1, 1, 96, true)?;
            let got = dev.clone_dtoh(&out)?;
            for i in (0..96).step_by(2) {
                let a = round(x[i]);
                let b = round(x[i + 1]);
                let cc = round(0.754);
                let ss = if backward {
                    -round(0.657)
                } else {
                    round(0.657)
                };
                assert_eq!(got[i], round(round(a * cc) - round(b * ss)));
                assert_eq!(got[i + 1], round(round(a * ss) + round(b * cc)));
            }
        }
        Ok(())
    }

    #[test]
    fn operand_span_excludes_trailing_padding() {
        assert_eq!(span(3, 5, 8, 21).unwrap(), 21);
        assert!(span(3, 5, 8, 20).is_err());
        assert!(span(3, 5, 4, 21).is_err());
        assert!(span(usize::MAX, 5, 8, usize::MAX).is_err());
        assert_eq!(span(0, 5, 8, 0).unwrap(), 0);
    }

    #[test]
    #[ignore = "requires ROCm and CROWDGPT_BF16_GEMM=native"]
    fn rocm_native_bf16_strides_and_transposes() -> Result<()> {
        let dev = Device::rocm()?;
        ensure!(dev.native_bf16_gemm(), "emulation cannot pass this test");
        let (m, n, k) = (16, 32, 48);
        let round = |x| half::bf16::from_f32(x).to_f32();
        for ta in [false, true] {
            for tb in [false, true] {
                let (ar, ac) = if ta { (k, m) } else { (m, k) };
                let (br, bc) = if tb { (n, k) } else { (k, n) };
                let (lda, ldb, ldc) = (ac + 8, bc + 16, n + 8);
                let make = |rows: usize, ld: usize, cols: usize| {
                    (0..(rows - 1) * ld + cols)
                        .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.125 + 0.001)
                        .collect::<Vec<_>>()
                };
                let a = make(ar, lda, ac);
                let b = make(br, ldb, bc);
                let mut want = vec![0.125; m * ldc];
                let da = dev.clone_htod(&a)?;
                let db = dev.clone_htod(&b)?;
                let dc = dev.clone_htod(&want)?;
                dev.gemm_bf16_ld(ta, tb, m, n, k, 0.5, &da, lda, &db, ldb, -0.25, &dc, ldc)?;
                for i in 0..m {
                    for j in 0..n {
                        let mut dot = 0.0;
                        for l in 0..k {
                            dot += round(a[if ta { l * lda + i } else { i * lda + l }])
                                * round(b[if tb { j * ldb + l } else { l * ldb + j }]);
                        }
                        want[i * ldc + j] = 0.5 * dot - 0.25 * want[i * ldc + j];
                    }
                }
                let got = dev.clone_dtoh(&dc)?;
                for (i, (x, y)) in got.iter().zip(want).enumerate() {
                    ensure!(
                        (x - y).abs() < 2e-5,
                        "op_a={ta} op_b={tb} at {i}: got {x} expected {y}"
                    );
                }
            }
        }
        Ok(())
    }
}
