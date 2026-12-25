//! Apple Metal (MPS) backend.
//!
//! Buffers use unified `StorageModeShared` memory, so host/device copies are
//! `memcpy` calls and the GPU sees the same address space. Compute kernels come
//! from `kernels.metal`, compiled at startup with `newLibraryWithSource`.
//! Dense GEMMs and strided-batched GEMMs use MPSMatrixMultiplication in fp32
//! (the same precision as the CUDA/ROCm SGEMM paths).

use anyhow::{Result, anyhow};
use metal::foreign_types::ForeignType;
use metal::objc::class;
use metal::objc::rc::autoreleasepool;
use metal::*;
use objc::{msg_send, sel, sel_impl};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

use super::{Arg, Backend, BackendKind, Buf};

const DATA_TYPE_F32: isize = 0x10000000 | 32;
// Pack a buffer allocation id in the high 24 bits (up to ~16.7M live buffers)
// and a byte offset in the low 40 bits (up to 1 TiB per buffer). Freed ids are
// recycled so long training runs cannot wrap the id space.
const OFFSET_BITS: u32 = 40;
const OFFSET_MASK: u64 = (1u64 << OFFSET_BITS) - 1;
const MAX_BUFFER_ID: u64 = (1u64 << (64 - OFFSET_BITS)) - 1;

struct BufferTable<T = Buffer> {
    live: HashMap<u64, T>,
    free_ids: Vec<u64>,
    next_id: u64,
}

impl<T> BufferTable<T> {
    fn new() -> Self {
        Self {
            live: HashMap::new(),
            free_ids: Vec::new(),
            next_id: 1,
        }
    }

    fn insert(&mut self, buf: T) -> Result<u64> {
        let id = if let Some(id) = self.free_ids.pop() {
            id
        } else {
            if self.next_id > MAX_BUFFER_ID {
                return Err(anyhow!("Metal buffer id space exhausted"));
            }
            let id = self.next_id;
            self.next_id += 1;
            id
        };
        self.live.insert(id, buf);
        Ok(id)
    }

    fn remove(&mut self, id: u64) {
        if self.live.remove(&id).is_some() {
            self.free_ids.push(id);
        }
    }
}

fn pack_ptr(base: u64, offset: usize) -> u64 {
    (base << OFFSET_BITS) | ((offset as u64) & OFFSET_MASK)
}

fn unpack_ptr(token: u64) -> (u64, u64) {
    (token >> OFFSET_BITS, token & OFFSET_MASK)
}

pub struct MetalBackend {
    device: Device,
    queue: CommandQueue,
    pipelines: HashMap<&'static str, ComputePipelineState>,
    buffers: Mutex<BufferTable>,
    pending: Mutex<Vec<CommandBuffer>>,
    name: String,
}

impl MetalBackend {
    pub fn new() -> Result<Self> {
        let device = Device::system_default().ok_or_else(|| anyhow!("no Metal device"))?;
        let queue = device.new_command_queue();
        let src = include_str!("../kernels.metal");
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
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
        let name = device.name().to_string();
        Ok(Self {
            device,
            queue,
            pipelines,
            buffers: Mutex::new(BufferTable::new()),
            pending: Mutex::new(Vec::new()),
            name,
        })
    }

    fn wait_pending(&self) {
        let cbs: Vec<CommandBuffer> = {
            let mut g = self.pending.lock().unwrap();
            std::mem::take(&mut *g)
        };
        for cb in cbs {
            cb.wait_until_completed();
        }
    }

    fn enqueue(&self, cb: CommandBuffer) {
        let mut g = self.pending.lock().unwrap();
        // Drop already-finished buffers to bound the queue.
        g.retain(|c| c.status() != MTLCommandBufferStatus::Completed);
        g.push(cb);
    }

    fn buffer(&self, id: u64) -> Result<Buffer> {
        self.buffers
            .lock()
            .unwrap()
            .live
            .get(&id)
            .cloned()
            .ok_or_else(|| anyhow!("unknown Metal buffer {id}"))
    }

    fn mps_gemm(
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
        autoreleasepool(|| {
            let ba = self.buffer(a.base_ptr())?;
            let bb = self.buffer(b.base_ptr())?;
            let bc = self.buffer(c.base_ptr())?;

            let (a_rows, a_cols) = if op_a { (k, m) } else { (m, k) };
            let (b_rows, b_cols) = if op_b { (n, k) } else { (k, n) };
            let c_rows = m;
            let c_cols = n;
            let a_rb = lda * 4;
            let b_rb = ldb * 4;
            let c_rb = ldc * 4;

            let a_matrix_bytes = stride_a.max(lda * a_rows) * 4;
            let b_matrix_bytes = stride_b.max(ldb * b_rows) * 4;
            let c_matrix_bytes = stride_c.max(ldc * c_rows) * 4;

            unsafe {
                let desc_cls = class!(MPSMatrixDescriptor);
                let make_desc = |rows: usize,
                                 cols: usize,
                                 rb: usize,
                                 mb: usize|
                 -> *mut metal::objc::runtime::Object {
                    if strided {
                        msg_send![desc_cls,
                            matrixDescriptorWithRows: rows as u64
                            columns: cols as u64
                            matrices: batch as u64
                            rowBytes: rb as u64
                            matrixBytes: mb as u64
                            dataType: DATA_TYPE_F32 as u64]
                    } else {
                        msg_send![desc_cls,
                            matrixDescriptorWithRows: rows as u64
                            columns: cols as u64
                            rowBytes: rb as u64
                            dataType: DATA_TYPE_F32 as u64]
                    }
                };
                let da = make_desc(a_rows, a_cols, a_rb, a_matrix_bytes);
                let db = make_desc(b_rows, b_cols, b_rb, b_matrix_bytes);
                let dc = make_desc(c_rows, c_cols, c_rb, c_matrix_bytes);

                let matrix_cls = class!(MPSMatrix);
                let ma: *mut metal::objc::runtime::Object = msg_send![matrix_cls, alloc];
                let ma: *mut metal::objc::runtime::Object = msg_send![
                    ma,
                    initWithBuffer: &*ba
                    offset: a.offset as u64
                    descriptor: da
                ];
                let mb: *mut metal::objc::runtime::Object = msg_send![matrix_cls, alloc];
                let mb: *mut metal::objc::runtime::Object = msg_send![
                    mb,
                    initWithBuffer: &*bb
                    offset: b.offset as u64
                    descriptor: db
                ];
                let mc: *mut metal::objc::runtime::Object = msg_send![matrix_cls, alloc];
                let mc: *mut metal::objc::runtime::Object = msg_send![
                    mc,
                    initWithBuffer: &*bc
                    offset: c.offset as u64
                    descriptor: dc
                ];

                let mm_cls = class!(MPSMatrixMultiplication);
                let mm: *mut metal::objc::runtime::Object = msg_send![mm_cls, alloc];
                let mm: *mut metal::objc::runtime::Object = msg_send![
                    mm,
                    initWithDevice: &*self.device
                    transposeLeft: op_a as bool
                    transposeRight: op_b as bool
                    resultRows: m as u64
                    resultColumns: n as u64
                    interiorColumns: k as u64
                    alpha: alpha as f64
                    beta: beta as f64
                ];
                if strided {
                    let _: () = msg_send![mm, setBatchStart: 0u64];
                    let _: () = msg_send![mm, setBatchSize: batch as u64];
                }
                let cb = self.queue.new_command_buffer();
                let _: () = msg_send![
                    mm,
                    encodeToCommandBuffer: cb
                    leftMatrix: ma
                    rightMatrix: mb
                    resultMatrix: mc
                ];
                let _: () = msg_send![ma, release];
                let _: () = msg_send![mb, release];
                let _: () = msg_send![mc, release];
                let _: () = msg_send![mm, release];
                cb.commit();
                let raw = cb as *const CommandBufferRef as *mut metal::objc::runtime::Object;
                let _: *mut metal::objc::runtime::Object = msg_send![raw, retain];
                let owned = CommandBuffer::from_ptr(raw.cast());
                self.enqueue(owned);
            }
            Ok(())
        })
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

    fn integrated(&self) -> bool {
        self.device.has_unified_memory()
    }

    fn version(&self) -> String {
        "metal".into()
    }

    fn alloc(&self, dev: &super::Device, bytes: usize) -> Result<Buf> {
        let bytes = bytes.max(4) as u64;
        if bytes > OFFSET_MASK {
            return Err(anyhow!(
                "Metal allocation exceeds offset limit ({bytes} bytes)"
            ));
        }
        let buf = self
            .device
            .new_buffer(bytes, MTLResourceOptions::StorageModeShared);
        if buf.length() < bytes {
            return Err(anyhow!("Metal allocation failed ({bytes} bytes)"));
        }
        let id = self.buffers.lock().unwrap().insert(buf)?;
        Ok(Buf::from_parts(
            dev.clone(),
            id,
            bytes as usize,
            0,
            (bytes as usize) / 4,
            Box::new(()),
        ))
    }

    fn make_ptr(&self, base: u64, offset: usize) -> u64 {
        pack_ptr(base, offset)
    }

    fn free_raw(&self, id: u64) -> Result<()> {
        self.buffers.lock().unwrap().remove(id);
        Ok(())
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
        self.wait_pending();
        let n = dst.bytes().min(src.bytes());
        let sb = self.buffer(src.base_ptr())?;
        let db = self.buffer(dst.base_ptr())?;
        unsafe {
            std::ptr::copy(
                sb.contents().cast::<u8>().add(src.byte_offset()),
                db.contents().cast::<u8>().add(dst.byte_offset()),
                n,
            );
        }
        Ok(())
    }

    fn memset_zero(&self, buf: &Buf) -> Result<()> {
        let words = buf.bytes() / 4;
        if words == 0 {
            return Ok(());
        }
        let grid = ((words as u64).div_ceil(256)).min(4096) as u32;
        self.launch(
            "k_zero",
            (grid.max(1), 1, 1),
            (256, 1, 1),
            &[Arg::buf(buf), Arg::I64(words as i64)],
        )
    }

    fn sync(&self) -> Result<()> {
        self.wait_pending();
        Ok(())
    }

    fn mem_info(&self) -> (u64, u64) {
        let total = self.device.recommended_max_working_set_size() as u64;
        let current = self.device.current_allocated_size() as u64;
        (total.saturating_sub(current), total)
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
        if grid.1 != 1 || grid.2 != 1 || block.1 != 1 || block.2 != 1 {
            return Err(anyhow!("Metal backend expects 1D grids"));
        }
        autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(pipe);
            for (i, a) in args.iter().enumerate() {
                let idx = i as u64;
                match *a {
                    Arg::Ptr(token) => {
                        let (id, offset) = unpack_ptr(token);
                        let b = self
                            .buffers
                            .lock()
                            .unwrap()
                            .live
                            .get(&id)
                            .cloned()
                            .ok_or_else(|| {
                                anyhow!("Metal kernel {name}: unknown buffer id {id}")
                            })?;
                        enc.set_buffer(idx, Some(&b), offset);
                    }
                    Arg::I32(v) => enc.set_bytes(idx, 4, &v as *const i32 as *const c_void),
                    Arg::U32(v) => enc.set_bytes(idx, 4, &v as *const u32 as *const c_void),
                    Arg::I64(v) => enc.set_bytes(idx, 8, &v as *const i64 as *const c_void),
                    Arg::F32(v) => enc.set_bytes(idx, 4, &v as *const f32 as *const c_void),
                }
            }
            enc.dispatch_thread_groups(
                MTLSize {
                    width: grid.0 as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: block.0 as u64,
                    height: 1,
                    depth: 1,
                },
            );
            enc.end_encoding();
            cb.commit();
            let raw = cb as *const CommandBufferRef as *mut metal::objc::runtime::Object;
            let _: *mut metal::objc::runtime::Object = unsafe { msg_send![raw, retain] };
            let owned = unsafe { CommandBuffer::from_ptr(raw.cast()) };
            self.enqueue(owned);
            Ok(())
        })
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
        self.mps_gemm(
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
        self.mps_gemm(
            batch, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc,
            stride_c, true,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_table_recycles_ids_and_packs_pointers_without_wrap() {
        let mut tbl = BufferTable::<usize>::new();
        let mut last_id = 0;
        for i in 0..70_000usize {
            let id = tbl.insert(i).unwrap();
            let offset = (i % 1024) * 4;
            let (got_id, got_off) = unpack_ptr(pack_ptr(id, offset));
            assert_eq!(got_id, id);
            assert_eq!(got_off, offset as u64);
            assert!(id > 0 && id <= MAX_BUFFER_ID);
            tbl.remove(id);
            last_id = id;
        }
        assert_eq!(last_id, 1);
        assert!(tbl.live.is_empty());
    }

    #[test]
    #[ignore = "requires Metal GPU"]
    fn metal_backend_reports_all_compiled_kernels() {
        let dev = MetalBackend::new().expect("MetalBackend::new");
        for &name in super::super::KERNEL_NAMES {
            assert!(dev.has_kernel(name), "missing kernel {name}");
        }
        for &name in super::super::EXTRA_KERNEL_NAMES {
            assert!(!dev.has_kernel(name), "unexpected extra kernel {name}");
        }
    }
}
