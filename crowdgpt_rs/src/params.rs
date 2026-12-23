use anyhow::{Result, anyhow, bail};
use memmap2::MmapOptions;
use rayon::prelude::*;
use serde_json::Value;
use std::fs::File;
use std::path::Path;

use crate::backend::{Buf, Device};

pub const VOCAB: usize = 151_669;
pub const DIM: usize = 1_536;
pub const N_LAYERS: usize = 24;
pub const N_HEADS: usize = 16;
pub const N_KV_HEADS: usize = 4;
pub const HEAD_DIM: usize = 96;
pub const N_REP: usize = N_HEADS / N_KV_HEADS;
pub const MAX_SEQ: usize = 2_048;
pub const MLP_HIDDEN: usize = 2_560;
pub const KV_DIM: usize = N_KV_HEADS * HEAD_DIM;
pub const ENGRAM_BUCKETS: usize = 227_865;
pub const LOSS_CHUNK: usize = 256;
pub const ATTN_QS: usize = 256;
pub const LN_EPS: f32 = 1e-5;

pub const EXPECTED_MODEL_NUMEL: usize = 657_787_392;
pub const EXPECTED_ENGRAM_NUMEL: usize = ENGRAM_BUCKETS * DIM;

pub const ENG_LR: f32 = 1e-4;
pub const ENG_BETA1: f32 = 0.9;
pub const ENG_BETA2: f32 = 0.999;
pub const ENG_EPS: f32 = 1e-8;

pub const BASE_LR: f32 = 1e-4;
pub const BASE_BETA1: f32 = 0.9;
pub const BASE_BETA2: f32 = 0.95;
pub const BASE_EPS: f32 = 1e-8;
pub const BASE_WD: f32 = 0.01;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P {
    pub off: usize,
    pub len: usize,
}

impl P {
    pub fn slice(&self, w: &Buf) -> Buf {
        w.slice(self.off..self.off + self.len)
    }
}

#[derive(Clone, Debug)]
pub struct BlockOffsets {
    pub ln1_w: P,
    pub ln1_b: P,
    pub wq: P,
    pub wk: P,
    pub wv: P,
    pub wo: P,
    pub ln2_w: P,
    pub ln2_b: P,
    pub w1: P,
    pub w2: P,
    pub w3: P,
}

#[derive(Clone, Debug)]
pub struct ModelOffsets {
    pub wte: P,
    pub blocks: Vec<BlockOffsets>,
    pub lnf_w: P,
    pub lnf_b: P,
    pub all: Vec<(P, bool)>, // (param, apply weight decay)
    pub total: usize,
}

impl ModelOffsets {
    pub fn new() -> Self {
        let mut cur = 0usize;
        let mut all = Vec::new();
        let mut push = |len: usize, wd: bool| -> P {
            let p = P { off: cur, len };
            cur += len;
            all.push((p, wd));
            p
        };

        let wte = push(VOCAB * DIM, false);
        let mut blocks = Vec::with_capacity(N_LAYERS);
        for _ in 0..N_LAYERS {
            let ln1_w = push(DIM, false);
            let ln1_b = push(DIM, false);
            let wq = push(DIM * DIM, true);
            let wk = push(KV_DIM * DIM, true);
            let wv = push(KV_DIM * DIM, true);
            let wo = push(DIM * DIM, true);
            let ln2_w = push(DIM, false);
            let ln2_b = push(DIM, false);
            let w1 = push(MLP_HIDDEN * DIM, true);
            let w2 = push(MLP_HIDDEN * DIM, true);
            let w3 = push(DIM * MLP_HIDDEN, true);
            blocks.push(BlockOffsets {
                ln1_w,
                ln1_b,
                wq,
                wk,
                wv,
                wo,
                ln2_w,
                ln2_b,
                w1,
                w2,
                w3,
            });
        }
        let lnf_w = push(DIM, false);
        let lnf_b = push(DIM, false);
        assert_eq!(cur, EXPECTED_MODEL_NUMEL);
        Self {
            wte,
            blocks,
            lnf_w,
            lnf_b,
            all,
            total: cur,
        }
    }
}

pub(crate) struct StInfo {
    dtype: String,
    numel: usize,
    start: u64,
    end: u64,
}

enum Backing {
    Mmap(memmap2::Mmap),
    Owned(Vec<u8>),
}

/// A read-only view over the flat tensor stored in a CrowdGPT safetensors file.
/// Used by the volunteer client to stream base weights when building a delta,
/// without keeping an extra fp32 copy of the model in RAM.
pub struct FlatSafetensors {
    backing: Backing,
    base: usize,
    info: StInfo,
}

impl FlatSafetensors {
    pub fn open(path: &Path, expected_numel: usize) -> Result<Self> {
        let (mmap, base, info) = parse_safetensors(path, expected_numel)?;
        Ok(Self {
            backing: Backing::Mmap(mmap),
            base,
            info,
        })
    }

    /// Wrap a raw little-endian bf16 payload (the coordinator's inline weight
    /// stream has no safetensors header).
    pub fn from_bf16_le_bytes(data: Vec<u8>, expected_numel: usize) -> Result<Self> {
        if data.len() != expected_numel * 2 {
            bail!(
                "bf16 payload has {} bytes, expected {}",
                data.len(),
                expected_numel * 2
            );
        }
        Ok(Self {
            backing: Backing::Owned(data),
            base: 0,
            info: StInfo {
                dtype: "BF16".into(),
                numel: expected_numel,
                start: 0,
                end: (expected_numel * 2) as u64,
            },
        })
    }

    pub fn numel(&self) -> usize {
        self.info.numel
    }

    fn bytes(&self) -> &[u8] {
        let start = self.base + self.info.start as usize;
        let end = self.base + self.info.end as usize;
        match &self.backing {
            Backing::Mmap(m) => &m[start..end],
            Backing::Owned(v) => &v[start..end],
        }
    }

    /// Convert `count` values starting at flat offset `start` to fp32.
    pub fn read_f32(&self, start: usize, dst: &mut [f32]) -> Result<()> {
        let n = dst.len();
        if start + n > self.info.numel {
            bail!("read_f32 out of range: {start}+{n} > {}", self.info.numel);
        }
        let bytes = self.bytes();
        let elem = if self.info.dtype == "F32" {
            4usize
        } else {
            2usize
        };
        let slice = &bytes[start * elem..(start + n) * elem];
        convert_slice_bf16_to_f32(slice, dst, &self.info.dtype)
    }
}

pub fn parse_safetensors(
    path: &Path,
    expected_numel: usize,
) -> Result<(memmap2::Mmap, usize, StInfo)> {
    let file = File::open(path).map_err(|e| anyhow!("open {}: {e}", path.display()))?;
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .map_err(|e| anyhow!("mmap {}: {e}", path.display()))?;
    if mmap.len() < 8 {
        bail!("{}: too small for safetensors", path.display());
    }
    let hlen = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
    if hlen > mmap.len() - 8 {
        bail!("{}: invalid header length {}", path.display(), hlen);
    }
    let header: Value = serde_json::from_slice(&mmap[8..8 + hlen])
        .map_err(|e| anyhow!("{}: bad header JSON: {e}", path.display()))?;
    let obj = header
        .as_object()
        .ok_or_else(|| anyhow!("{}: header is not an object", path.display()))?;
    let tensor = if let Some(v) = obj.get("weights") {
        v
    } else if let Some(v) = obj.get("flat") {
        v
    } else if obj.len() == 1 {
        obj.values().next().unwrap()
    } else {
        bail!("{}: cannot identify tensor key", path.display());
    };
    let dtype = tensor
        .get("dtype")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("{}: missing dtype", path.display()))?
        .to_string();
    let shape = tensor
        .get("shape")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("{}: missing shape", path.display()))?;
    let mut numel: usize = 1;
    for d in shape {
        let n = d
            .as_u64()
            .ok_or_else(|| anyhow!("{}: bad shape dimension", path.display()))?
            as usize;
        numel = numel
            .checked_mul(n)
            .ok_or_else(|| anyhow!("{}: shape overflow", path.display()))?;
    }
    if numel != expected_numel {
        bail!(
            "{}: numel {numel} != expected {expected_numel}",
            path.display()
        );
    }
    let offs = tensor
        .get("data_offsets")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("{}: missing data_offsets", path.display()))?;
    if offs.len() != 2 {
        bail!("{}: bad data_offsets", path.display());
    }
    let start = offs[0].as_u64().unwrap();
    let end = offs[1].as_u64().unwrap();
    let elem = match dtype.as_str() {
        "BF16" => 2u64,
        "F32" => 4u64,
        other => bail!("{}: unsupported dtype {other}", path.display()),
    };
    if end < start || (end - start) != numel as u64 * elem {
        bail!("{}: inconsistent byte size", path.display());
    }
    let base = 8usize + hlen;
    if base as u64 + end > mmap.len() as u64 {
        bail!("{}: data past end of file", path.display());
    }
    Ok((
        mmap,
        base,
        StInfo {
            dtype,
            numel,
            start,
            end,
        },
    ))
}

fn convert_slice_bf16_to_f32(src: &[u8], dst: &mut [f32], dtype: &str) -> Result<()> {
    if dtype == "F32" {
        dst.par_iter_mut().enumerate().for_each(|(i, d)| {
            let o = i * 4;
            *d = f32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
        });
    } else if dtype == "BF16" {
        dst.par_iter_mut().enumerate().for_each(|(i, d)| {
            let o = i * 2;
            let bits = u16::from_le_bytes([src[o], src[o + 1]]) as u32;
            *d = f32::from_bits(bits << 16);
        });
    } else {
        bail!("unsupported dtype {dtype}");
    }
    Ok(())
}

pub fn load_model_safetensors(dev: &Device, path: &Path) -> Result<(Buf, Vec<f32>)> {
    let (mmap, base, info) = parse_safetensors(path, EXPECTED_MODEL_NUMEL)?;
    let bytes = &mmap[base + info.start as usize..base + info.end as usize];
    let n = info.numel;
    let mut w_host = vec![0f32; n];
    let w_gpu = dev.alloc(n)?;

    let elem = if info.dtype == "F32" { 4usize } else { 2usize };
    let chunk_elems = 8 * 1024 * 1024usize; // 16-32 MiB input chunks
    let mut start = 0usize;
    while start < n {
        let count = chunk_elems.min(n - start);
        convert_slice_bf16_to_f32(
            &bytes[start * elem..(start + count) * elem],
            &mut w_host[start..start + count],
            &info.dtype,
        )?;
        let dst = w_gpu.slice(start..start + count);
        dev.memcpy_htod(&w_host[start..start + count], &dst)?;
        start += count;
    }
    dev.sync()?;
    Ok((w_gpu, w_host))
}

pub fn load_engram_safetensors(path: &Path) -> Result<Vec<f32>> {
    let (mmap, base, info) = parse_safetensors(path, EXPECTED_ENGRAM_NUMEL)?;
    let bytes = &mmap[base + info.start as usize..base + info.end as usize];
    let n = info.numel;
    let mut host = vec![0f32; n];
    let elem = if info.dtype == "F32" { 4usize } else { 2usize };
    // convert in a few chunks to keep peak transient memory low
    let chunk_elems = 32 * 1024 * 1024usize;
    let mut start = 0usize;
    while start < n {
        let count = chunk_elems.min(n - start);
        convert_slice_bf16_to_f32(
            &bytes[start * elem..(start + count) * elem],
            &mut host[start..start + count],
            &info.dtype,
        )?;
        start += count;
    }
    Ok(host)
}

pub fn find_latest_blob(dir: &Path, prefix: &str) -> Result<std::path::PathBuf> {
    let mut best: Option<(std::time::SystemTime, std::path::PathBuf)> = None;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_string();
        if !(name.starts_with(prefix) && name.ends_with(".safetensors")) {
            continue;
        }
        let meta = entry.metadata()?;
        if !meta.is_file() {
            continue;
        }
        let mt = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
        if best.as_ref().map(|(t, _)| mt > *t).unwrap_or(true) {
            best = Some((mt, entry.path()));
        }
    }
    best.map(|(_, p)| p)
        .ok_or_else(|| anyhow!("no {prefix}*.safetensors in {}", dir.display()))
}
