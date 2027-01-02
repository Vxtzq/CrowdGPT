//! Delta codecs shared with the CrowdGPT coordinator.
//!
//! The wire formats here mirror the official Python client (`crowd_sparse.py` and
//! `client.py`): SPK2 chunk-wise top-k with 2-bit values, SPK1 global-top-k with
//! bf16 values, the dense bf16 stream, the NGD1 1-bit container and the sparse
//! engram tail (bf16 rows or q4 rows).

use anyhow::{Result, bail};
use flate2::Compression;
use flate2::write::GzEncoder;
use half::f16;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::io::Write;

use crate::params::FlatSafetensors;

pub const SPK2_CHUNK: usize = 4096;
pub const SPK2_LEVELS: usize = 4;
pub const SPK2_SIGMA: f64 = 6.0;
pub const SPK2_LLOYD_ITERS: usize = 3;

pub const ENGRAM_Q4_BLOCK: usize = 128;
pub const ENGRAM_Q4_LEVELS: f64 = 7.0;

pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let bias = 0x7fff + lsb;
    (bits.wrapping_add(bias) >> 16) as u16
}

pub fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

pub fn round_ties_even(x: f64) -> f64 {
    x.round_ties_even()
}

#[derive(Clone, Debug)]
pub struct SparseConfig {
    pub frac: f64,
    pub min_entries: usize,
    #[allow(dead_code)] // always on, as in client.py; kept for the config shape
    pub error_feedback: bool,
}

impl Default for SparseConfig {
    fn default() -> Self {
        Self {
            frac: 0.02,
            min_entries: 1,
            error_feedback: true,
        }
    }
}

impl SparseConfig {
    pub fn new(frac: f64, min_entries: usize, error_feedback: bool) -> Result<Self> {
        if !(frac > 0.0 && frac <= 1.0) {
            bail!("sparse frac must be in (0, 1], got {frac}");
        }
        if min_entries < 1 {
            bail!("min_entries must be >= 1");
        }
        Ok(Self {
            frac,
            min_entries,
            error_feedback,
        })
    }
}

// ---------------------------------------------------------------------------
// SPK2 quantizer
// ---------------------------------------------------------------------------

fn split_magnitudes(a: &[f32], iters: usize) -> (Vec<bool>, f64, f64) {
    let n = a.len();
    if n == 0 {
        return (Vec::new(), 0.0, 0.0);
    }
    let total: f64 = a.iter().map(|&x| x as f64).sum();
    let mut t = total / n as f64;
    let mut big = vec![false; n];
    for _ in 0..iters {
        let mut nb = 0usize;
        let mut s_big = 0.0f64;
        for (i, &x) in a.iter().enumerate() {
            let b = x as f64 >= t;
            big[i] = b;
            if b {
                nb += 1;
                s_big += x as f64;
            }
        }
        if nb == 0 || nb == n {
            break;
        }
        t = 0.5 * ((total - s_big) / (n - nb) as f64 + s_big / nb as f64);
    }
    let mut nb = 0usize;
    let mut s_big = 0.0f64;
    for (i, &x) in a.iter().enumerate() {
        let b = x as f64 >= t;
        big[i] = b;
        if b {
            nb += 1;
            s_big += x as f64;
        }
    }
    if nb == 0 || nb == n {
        let m = total / n as f64;
        for b in big.iter_mut() {
            *b = true;
        }
        return (big, m, m);
    }
    (big, (total - s_big) / (n - nb) as f64, s_big / nb as f64)
}

fn quantise_2bit_stat(v: &[f32]) -> (Vec<u8>, [f32; 4]) {
    if v.is_empty() {
        return (Vec::new(), [0.0; 4]);
    }
    let n = v.len();
    let mu = v.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
    let var = v
        .iter()
        .map(|&x| {
            let d = x as f64 - mu;
            d * d
        })
        .sum::<f64>()
        / n as f64;
    let mut sd = var.sqrt();
    if sd == 0.0 {
        sd = 1.0;
    }
    let lo = mu - SPK2_SIGMA * sd;
    let hi = mu + SPK2_SIGMA * sd;
    let edges = [
        lo,
        lo + (hi - lo) * 0.25,
        lo + (hi - lo) * 0.5,
        lo + (hi - lo) * 0.75,
        hi,
    ];
    let mut codes = Vec::with_capacity(n);
    for &x in v {
        let xf = x as f64;
        // np.digitize(v, edges[1:-1]): index of the first edge strictly greater than x.
        let mut code = 0usize;
        for &e in &edges[1..4] {
            if xf >= e {
                code += 1;
            } else {
                break;
            }
        }
        codes.push(code.min(SPK2_LEVELS - 1) as u8);
    }
    let mut cents = [0f32; 4];
    for j in 0..SPK2_LEVELS {
        cents[j] = ((edges[j] + edges[j + 1]) * 0.5) as f32;
    }
    for j in 0..SPK2_LEVELS {
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for (i, &c) in codes.iter().enumerate() {
            if c as usize == j {
                sum += v[i] as f64;
                cnt += 1;
            }
        }
        if cnt > 0 {
            cents[j] = (sum / cnt as f64) as f32;
        }
    }
    (codes, cents)
}

pub fn quantise_2bit(vals: &[f32]) -> (Vec<u8>, [f32; 4]) {
    let n = vals.len();
    let mut n_neg = 0usize;
    for &v in vals {
        if v < 0.0 {
            n_neg += 1;
        }
    }
    if n_neg == 0 || n_neg == n {
        return quantise_2bit_stat(vals);
    }
    let mut neg_mag = Vec::with_capacity(n_neg);
    let mut neg_pos = Vec::with_capacity(n_neg);
    let mut pos = Vec::with_capacity(n - n_neg);
    let mut pos_pos = Vec::with_capacity(n - n_neg);
    for (i, &v) in vals.iter().enumerate() {
        if v < 0.0 {
            neg_mag.push(-v);
            neg_pos.push(i);
        } else {
            pos.push(v);
            pos_pos.push(i);
        }
    }
    let (big_n, n_small, n_big) = split_magnitudes(&neg_mag, SPK2_LLOYD_ITERS);
    let (big_p, p_small, p_big) = split_magnitudes(&pos, SPK2_LLOYD_ITERS);
    let mut codes = vec![0u8; n];
    for (k, &i) in neg_pos.iter().enumerate() {
        codes[i] = if big_n[k] { 0 } else { 1 };
    }
    for (k, &i) in pos_pos.iter().enumerate() {
        codes[i] = if big_p[k] { 3 } else { 2 };
    }
    (
        codes,
        [
            (-n_big) as f32,
            (-n_small) as f32,
            p_small as f32,
            p_big as f32,
        ],
    )
}

pub fn dequantise_2bit_f16(codes: &[u8], cents: &[f16; 4]) -> Vec<f32> {
    codes
        .iter()
        .map(|&c| cents[(c & 3) as usize].to_f32())
        .collect()
}

pub fn pack_2bit(codes: &[u8]) -> Vec<u8> {
    let n = codes.len();
    let mut out = vec![0u8; n.div_ceil(4)];
    for (i, &c) in codes.iter().enumerate() {
        out[i / 4] |= (c & 3) << (2 * (i % 4));
    }
    out
}

#[cfg(test)]
pub fn unpack_2bit(raw: &[u8], count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count);
    for b in raw {
        for k in 0..4 {
            if out.len() < count {
                out.push((b >> (2 * k)) & 3);
            }
        }
    }
    out
}

pub fn spk2_chunk_entries(chunk_len: usize, frac: f64) -> usize {
    let n = chunk_len;
    let k = round_ties_even(frac * n as f64) as i64;
    k.max(1).min(n as i64) as usize
}

#[derive(Clone, Debug, Default)]
pub struct SparseStats {
    pub emitted: usize,
    pub coords: usize,
    pub chunks: usize,
    pub mass: f64,
    pub mass_sent: f64,
    pub sq_sel: f64,
    pub sq_err: f64,
}

impl SparseStats {
    pub fn quant_error(&self) -> f64 {
        if self.sq_sel > 0.0 {
            (self.sq_err / self.sq_sel).sqrt()
        } else {
            0.0
        }
    }
}

pub struct SPK2Writer {
    pub total: usize,
    pub frac: f64,
    pub chunk: usize,
    carry: Vec<f32>,
    carry_off: usize,
    expected: usize,
    parts: Vec<u8>,
    /// Flat fp16 error-feedback residual (SPK2/SPK3). Read into every chunk
    /// before selection and rewritten as `d - dequantized` afterwards.
    residual: Option<Vec<f16>>,
    pub n_chunks: usize,
    pub entries: usize,
    pub mass_in: f64,
    pub mass_sent: f64,
    pub sq_sel: f64,
    pub sq_err: f64,
    pub m_full: u32,
    pub m_last: u32,
}

impl SPK2Writer {
    pub fn new(total: usize, frac: f64) -> Self {
        Self {
            total,
            frac,
            chunk: SPK2_CHUNK,
            carry: Vec::new(),
            carry_off: 0,
            expected: 0,
            parts: Vec::new(),
            residual: None,
            n_chunks: 0,
            entries: 0,
            mass_in: 0.0,
            mass_sent: 0.0,
            sq_sel: 0.0,
            sq_err: 0.0,
            m_full: spk2_chunk_entries(SPK2_CHUNK, frac) as u32,
            m_last: 0,
        }
    }

    /// Writer with a zeroed fp16 error-feedback residual buffer of `total`
    /// elements (matching the official client's flat residual).
    pub fn new_with_residual(total: usize, frac: f64) -> Self {
        let mut w = Self::new(total, frac);
        w.residual = Some(vec![f16::from_f32(0.0); total]);
        w
    }

    pub fn feed(&mut self, v: &[f32]) -> Result<()> {
        if self.expected + v.len() > self.total {
            bail!(
                "delta overruns the flat vector: {}+{} > {}",
                self.expected,
                v.len(),
                self.total
            );
        }
        if !self.carry.is_empty() {
            let mut buf = Vec::with_capacity(self.carry.len() + v.len());
            buf.extend_from_slice(&self.carry);
            buf.extend_from_slice(v);
            let base = self.carry_off;
            let mut off = 0usize;
            while off + self.chunk <= buf.len() {
                self.emit_chunk(base + off, &buf[off..off + self.chunk]);
                off += self.chunk;
            }
            self.carry = buf[off..].to_vec();
            self.carry_off = base + off;
        } else {
            let base = self.expected;
            let mut off = 0usize;
            while off + self.chunk <= v.len() {
                self.emit_chunk(base + off, &v[off..off + self.chunk]);
                off += self.chunk;
            }
            self.carry = v[off..].to_vec();
            self.carry_off = base + off;
        }
        self.expected += v.len();
        Ok(())
    }

    fn emit_chunk(&mut self, start: usize, d_in: &[f32]) {
        let n = d_in.len();
        if n == 0 {
            return;
        }
        let mut d = d_in.to_vec();
        if let Some(res) = self.residual.as_ref() {
            for i in 0..n {
                d[i] += res[start + i].to_f32();
            }
        }
        let d = &d[..];
        let _ = &start;
        self.mass_in += d.iter().map(|&x| (x as f64).abs()).sum::<f64>();
        let m = spk2_chunk_entries(n, self.frac);
        let mut idx: Vec<u32>;
        if m >= n {
            idx = (0..n as u32).collect();
        } else {
            idx = (0..n as u32).collect();
            let abs = |i: u32| -> f32 { d[i as usize].abs() };
            let cmp = |&a: &u32, &b: &u32| -> Ordering {
                let aa = abs(a);
                let bb = abs(b);
                bb.total_cmp(&aa).then_with(|| a.cmp(&b))
            };
            idx.select_nth_unstable_by(m - 1, cmp);
            idx.truncate(m);
            idx.sort_unstable();
        }
        let selected: Vec<f32> = idx.iter().map(|&i| d[i as usize]).collect();
        let (codes, cents) = quantise_2bit(&selected);
        let cents_f16: [f16; 4] = [
            f16::from_f32(cents[0]),
            f16::from_f32(cents[1]),
            f16::from_f32(cents[2]),
            f16::from_f32(cents[3]),
        ];
        let deq = dequantise_2bit_f16(&codes, &cents_f16);
        if let Some(res) = self.residual.as_mut() {
            // Rewrite the whole chunk as `d - dequantized(selected)`, stored fp16.
            for i in 0..n {
                res[start + i] = f16::from_f32(d[i]);
            }
            for (k, &i) in idx.iter().enumerate() {
                res[start + i as usize] = f16::from_f32(d[i as usize] - deq[k]);
            }
        }
        for (i, &v) in selected.iter().enumerate() {
            let dv = v as f64;
            let err = v - deq[i];
            self.mass_sent += (deq[i] as f64).abs();
            self.sq_sel += dv * dv;
            self.sq_err += (err as f64) * (err as f64);
        }
        for i in &idx {
            self.parts.extend_from_slice(&(*i as u16).to_le_bytes());
        }
        self.parts.extend_from_slice(&pack_2bit(&codes));
        for c in &cents_f16 {
            self.parts.extend_from_slice(&c.to_le_bytes());
        }
        if start + self.chunk > self.total {
            self.m_last = m as u32;
        } else if self.n_chunks == 0 {
            self.m_full = m as u32;
        }
        self.n_chunks += 1;
        self.entries += m;
        let _ = &mut idx;
    }

    pub fn finish(mut self) -> Result<Vec<u8>> {
        if self.expected != self.total {
            bail!("delta is {} params, expected {}", self.expected, self.total);
        }
        if !self.carry.is_empty() {
            let carry = std::mem::take(&mut self.carry);
            let off = self.carry_off;
            self.emit_chunk(off, &carry);
        }
        if self.m_last == 0 {
            self.m_last = self.m_full;
        }
        let mut out = Vec::with_capacity(24 + self.parts.len());
        out.extend_from_slice(b"SPK2");
        out.extend_from_slice(&(self.chunk as u32).to_le_bytes());
        out.extend_from_slice(&(self.n_chunks as u32).to_le_bytes());
        out.extend_from_slice(&(self.total as u32).to_le_bytes());
        out.extend_from_slice(&self.m_full.to_le_bytes());
        out.extend_from_slice(&self.m_last.to_le_bytes());
        out.extend_from_slice(&self.parts);
        Ok(out)
    }

    #[allow(dead_code)]
    pub fn stats(&self) -> SparseStats {
        SparseStats {
            emitted: self.entries,
            coords: self.total,
            chunks: self.n_chunks,
            mass: self.mass_in,
            mass_sent: self.mass_sent,
            sq_sel: self.sq_sel,
            sq_err: self.sq_err,
        }
    }
}

// ---------------------------------------------------------------------------
// SPK3 wire format (Crowd-v1.7: raw fp32 controls + SPK2 over the rest)
// ---------------------------------------------------------------------------

pub const SPK3_MAGIC: &[u8; 4] = b"SPK3";
pub const SPK3_META_BYTES: usize = 8; // <4s f4
pub const SPK3_MODEL: usize = crate::v17::V17_MODEL_NUMEL;
pub const SPK3_CONTROLS: usize = crate::v17::V17_CONTROLS_NUMEL;
pub const SPK3_COMPACT: usize = crate::v17::V17_SPK3_COMPACT;
pub const SPK3_LAYOUT: &str = crate::v17::V17_SPK3_LAYOUT;
pub const SPK3_SPAN_BYTES: usize = 124 * 8;
pub const SPK3_PREFIX: usize = SPK3_META_BYTES + SPK3_SPAN_BYTES + 4 * SPK3_CONTROLS;

/// Exact byte length of a full SPK3 block (prefix + SPK2 header + chunks at
/// 1/16 density).
pub fn spk3_block_bytes() -> usize {
    let chunks = SPK3_COMPACT / SPK2_CHUNK;
    assert_eq!(SPK3_COMPACT % SPK2_CHUNK, 0);
    SPK3_PREFIX + 24 + chunks * (256 * 2 + 64 + 8)
}

/// Yield `(full_start, full_end, source_start, is_control)` in model order.
pub fn spk3_segments(ranges: &[(u32, u32)]) -> Vec<(usize, usize, usize, bool)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut removed = 0usize;
    for &(start, size) in ranges {
        let start = start as usize;
        let size = size as usize;
        if start > pos {
            out.push((pos, start, pos - removed, false));
        }
        out.push((start, start + size, removed, true));
        removed += size;
        pos = start + size;
    }
    if pos < SPK3_MODEL {
        out.push((pos, SPK3_MODEL, pos - removed, false));
    }
    out
}

pub fn spk3_layout_bytes(ranges: &[(u32, u32)]) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(ranges.len() * 8);
    for &(start, size) in ranges {
        raw.extend_from_slice(&start.to_le_bytes());
        raw.extend_from_slice(&size.to_le_bytes());
    }
    if raw.len() != SPK3_SPAN_BYTES || crate::v17::sha256_hex(&raw) != SPK3_LAYOUT {
        bail!("unrecognized SPK3 control layout");
    }
    Ok(raw)
}

pub fn spk3_pack(ranges: &[(u32, u32)], controls: &[f32], compact: &[u8]) -> Result<Vec<u8>> {
    let spans = spk3_layout_bytes(ranges)?;
    let want: usize = ranges.iter().map(|&(_, n)| n as usize).sum();
    if controls.len() != want {
        bail!("wrong SPK3 control size: {} != {want}", controls.len());
    }
    if controls.iter().any(|v| !v.is_finite()) {
        bail!("nonfinite SPK3 controls");
    }
    let mut out = Vec::with_capacity(SPK3_PREFIX + compact.len());
    out.extend_from_slice(SPK3_MAGIC);
    out.extend_from_slice(&1.0f32.to_le_bytes());
    out.extend_from_slice(&spans);
    for &v in controls {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(compact);
    Ok(out)
}

/// Parse an SPK3 block: `(ranges, controls, scale, compact_slice)`.
#[cfg(test)]
pub fn spk3_unpack(
    raw: &[u8],
    model_size: usize,
) -> Result<(Vec<(u32, u32)>, Vec<f32>, f32, &[u8])> {
    if model_size != SPK3_MODEL || raw.len() < SPK3_PREFIX {
        bail!("wrong SPK3 model or short prefix");
    }
    if &raw[..4] != SPK3_MAGIC {
        bail!("bad SPK3 header");
    }
    let scale = f32::from_le_bytes(raw[4..8].try_into().unwrap());
    if !(scale > 0.0 && scale <= 1.0) {
        bail!("bad SPK3 scale");
    }
    let spans = &raw[SPK3_META_BYTES..SPK3_META_BYTES + SPK3_SPAN_BYTES];
    if crate::v17::sha256_hex(spans) != SPK3_LAYOUT {
        bail!("SPK3 layout mismatch");
    }
    let mut ranges = Vec::with_capacity(124);
    for c in spans.chunks_exact(8) {
        ranges.push((
            u32::from_le_bytes(c[0..4].try_into().unwrap()),
            u32::from_le_bytes(c[4..8].try_into().unwrap()),
        ));
    }
    let cstart = SPK3_META_BYTES + SPK3_SPAN_BYTES;
    let controls: Vec<f32> = raw[cstart..SPK3_PREFIX]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if controls.iter().any(|v| !v.is_finite()) {
        bail!("nonfinite SPK3 controls");
    }
    Ok((ranges, controls, scale, &raw[SPK3_PREFIX..]))
}

/// Build the SPK3 block from the flat delta, split into fp32 controls
/// (`len <= 6144`) and SPK2 over the remaining coordinates at `frac` (must be
/// 0.0625 for the standard v1.7 layout).
pub fn build_spk3_block(
    w_host: &[f32],
    base: &FlatSafetensors,
    ranges: &[(u32, u32)],
    frac: f64,
) -> Result<(Vec<u8>, SparseStats)> {
    if w_host.len() != SPK3_MODEL || base.numel() != SPK3_MODEL {
        bail!(
            "SPK3 size mismatch: model {}, base {}",
            w_host.len(),
            base.numel()
        );
    }
    if spk3_layout_bytes(ranges)?.len() != SPK3_SPAN_BYTES {
        unreachable!();
    }
    let mut w = SPK2Writer::new_with_residual(SPK3_COMPACT, frac);
    let mut controls: Vec<f32> = Vec::with_capacity(SPK3_CONTROLS);
    let mut all_abs = 0.0f64;
    let mut controls_abs = 0.0f64;
    let mut base_buf: Vec<f32> = Vec::new();
    for &(start, size) in ranges {
        let start = start as usize;
        let size = size as usize;
        base_buf.resize(size, 0.0);
        base.read_f32(start, &mut base_buf)?;
        let delta: Vec<f32> = (0..size).map(|i| w_host[start + i] - base_buf[i]).collect();
        all_abs += delta.iter().map(|&v| (v as f64).abs()).sum::<f64>();
        controls_abs += delta.iter().map(|&v| (v as f64).abs()).sum::<f64>();
        controls.extend_from_slice(&delta);
    }
    // Feed the remaining coordinates in model order as one stream.
    let segs = spk3_segments(ranges);
    let mut piece = vec![0f32; 1 << 20];
    let mut base_piece = vec![0f32; 1 << 20];
    for &(fs, fe, _, is_control) in &segs {
        if is_control {
            continue;
        }
        let mut off = fs;
        while off < fe {
            let n = (fe - off).min(piece.len());
            base.read_f32(off, &mut base_piece[..n])?;
            for i in 0..n {
                piece[i] = w_host[off + i] - base_piece[i];
            }
            w.feed(&piece[..n])?;
            off += n;
        }
    }
    let mut stats = SparseStats {
        emitted: w.entries,
        coords: SPK3_MODEL,
        chunks: w.n_chunks,
        mass: w.mass_in + controls_abs,
        mass_sent: w.mass_sent + controls_abs,
        sq_sel: w.sq_sel,
        sq_err: w.sq_err,
    };
    let _ = all_abs;
    let compact = w.finish()?;
    let block = spk3_pack(ranges, &controls, &compact)?;
    if block.len() != spk3_block_bytes() {
        bail!(
            "unexpected SPK3 block size: {} != {}",
            block.len(),
            spk3_block_bytes()
        );
    }
    stats.emitted += SPK3_CONTROLS;
    Ok((block, stats))
}

// ---------------------------------------------------------------------------
// SPK1 wire format
// ---------------------------------------------------------------------------

pub fn spk1_entry_count(numel: usize, cfg: &SparseConfig) -> usize {
    let k = round_ties_even(cfg.frac * numel as f64) as i64;
    k.max(cfg.min_entries as i64).min(numel as i64) as usize
}

pub fn encode_spk1(pairs: &[(Vec<u32>, Vec<u16>)], total: usize) -> Vec<u8> {
    let mut count = 0usize;
    for (idx, _) in pairs {
        count += idx.len();
    }
    let mut out = Vec::with_capacity(12 + count * 6);
    out.extend_from_slice(b"SPK1");
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    for (idx, _) in pairs {
        for &i in idx {
            out.extend_from_slice(&i.to_le_bytes());
        }
    }
    for (_, vals) in pairs {
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

#[derive(Clone, Copy)]
struct HeapEntry {
    abs_bits: u32,
    idx: u32,
    val_bits: u32,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.abs_bits == other.abs_bits && self.idx == other.idx
    }
}
impl Eq for HeapEntry {}
impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.abs_bits
            .cmp(&other.abs_bits)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

/// Top-k by |value| for one tensor, consuming a flat delta buffer.
pub fn select_topk(delta: &[f32], cfg: &SparseConfig) -> (Vec<u32>, Vec<u16>) {
    let n = delta.len();
    let k = spk1_entry_count(n, cfg);
    if k >= n {
        let idx: Vec<u32> = (0..n as u32).collect();
        let vals: Vec<u16> = delta.iter().map(|&v| f32_to_bf16(v)).collect();
        return (idx, vals);
    }
    let mut heap: BinaryHeap<std::cmp::Reverse<HeapEntry>> = BinaryHeap::with_capacity(k + 1);
    for (i, &v) in delta.iter().enumerate() {
        let ab = v.abs().to_bits();
        if heap.len() < k {
            heap.push(std::cmp::Reverse(HeapEntry {
                abs_bits: ab,
                idx: i as u32,
                val_bits: v.to_bits(),
            }));
        } else if let Some(std::cmp::Reverse(min)) = heap.peek()
            && ab > min.abs_bits
        {
            heap.pop();
            heap.push(std::cmp::Reverse(HeapEntry {
                abs_bits: ab,
                idx: i as u32,
                val_bits: v.to_bits(),
            }));
        }
    }
    let entries: Vec<HeapEntry> = heap.into_iter().map(|r| r.0).collect();
    let mut idx: Vec<u32> = entries.iter().map(|e| e.idx).collect();
    let mut vals: Vec<u16> = entries
        .iter()
        .map(|e| f32_to_bf16(f32::from_bits(e.val_bits)))
        .collect();
    // Keep deterministic order.
    let mut order: Vec<usize> = (0..idx.len()).collect();
    order.sort_unstable_by_key(|&i| idx[i]);
    let ni: Vec<u32> = order.iter().map(|&i| idx[i]).collect();
    let nv: Vec<u16> = order.iter().map(|&i| vals[i]).collect();
    idx = ni;
    vals = nv;
    (idx, vals)
}

// ---------------------------------------------------------------------------
// Per-parameter helpers
// ---------------------------------------------------------------------------

/// Read base weights in chunks and call `f(delta_chunk, global_offset)`.
pub fn stream_delta<F>(w_host: &[f32], base: &FlatSafetensors, mut f: F) -> Result<()>
where
    F: FnMut(&[f32], usize) -> Result<()>,
{
    let total = base.numel();
    if w_host.len() != total {
        bail!("model size {} != base {}", w_host.len(), total);
    }
    const PIECE: usize = 1 << 20;
    let mut base_buf = vec![0f32; PIECE];
    let mut delta = vec![0f32; PIECE];
    let mut off = 0usize;
    while off < total {
        let n = PIECE.min(total - off);
        base.read_f32(off, &mut base_buf[..n])?;
        for i in 0..n {
            delta[i] = w_host[off + i] - base_buf[i];
        }
        f(&delta[..n], off)?;
        off += n;
    }
    Ok(())
}

pub fn build_spk2_block(
    w_host: &[f32],
    base: &FlatSafetensors,
    cfg: &SparseConfig,
) -> Result<(Vec<u8>, SparseStats)> {
    let mut w = SPK2Writer::new(w_host.len(), cfg.frac);
    stream_delta(w_host, base, |d, _off| w.feed(d))?;
    let stats = SparseStats {
        emitted: w.entries,
        coords: w.total,
        chunks: w.n_chunks,
        mass: w.mass_in,
        mass_sent: w.mass_sent,
        sq_sel: w.sq_sel,
        sq_err: w.sq_err,
    };
    let block = w.finish()?;
    Ok((block, stats))
}

pub fn build_spk1_block(
    w_host: &[f32],
    base: &FlatSafetensors,
    params: &[(crate::params::P, bool)],
    cfg: &SparseConfig,
) -> Result<(Vec<u8>, SparseStats)> {
    let total = base.numel();
    if w_host.len() != total {
        bail!("model size {} != base {}", w_host.len(), total);
    }
    let mut pairs: Vec<(Vec<u32>, Vec<u16>)> = Vec::with_capacity(params.len());
    let mut stats = SparseStats {
        coords: total,
        ..Default::default()
    };
    for &(p, _) in params {
        let delta = if p.len <= (1 << 22) {
            let mut d = vec![0f32; p.len];
            base.read_f32(p.off, &mut d)?;
            for i in 0..p.len {
                d[i] = w_host[p.off + i] - d[i];
            }
            d
        } else {
            // Large tensors (the embedding table) still fit comfortably on the host
            // once, but avoid allocating a second full copy of the model.
            let mut d = vec![0f32; p.len];
            base.read_f32(p.off, &mut d)?;
            for i in 0..p.len {
                d[i] = w_host[p.off + i] - d[i];
            }
            d
        };
        stats.mass += delta.iter().map(|v| (*v as f64).abs()).sum::<f64>();
        let (local_idx, local_vals) = select_topk(&delta, cfg);
        let sent: f64 = local_vals
            .iter()
            .map(|&b| (bf16_to_f32(b) as f64).abs())
            .sum();
        stats.mass_sent += sent;
        stats.emitted += local_idx.len();
        let gi: Vec<u32> = local_idx.into_iter().map(|i| i + p.off as u32).collect();
        pairs.push((gi, local_vals));
    }
    let block = encode_spk1(&pairs, total);
    stats.chunks = pairs.len();
    Ok((block, stats))
}

// ---------------------------------------------------------------------------
// Dense bf16 and NGD1 containers
// ---------------------------------------------------------------------------

pub fn write_dense_bf16<W: Write>(
    out: &mut W,
    w_host: &[f32],
    base: &FlatSafetensors,
) -> Result<()> {
    stream_delta(w_host, base, |d, _off| {
        let mut bytes = Vec::with_capacity(d.len() * 2);
        for &v in d {
            bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out.write_all(&bytes)?;
        Ok(())
    })?;
    Ok(())
}

fn ngd1_frame(values: &[f32]) -> Result<Vec<u8>> {
    let n = values.len();
    let nb = n.div_ceil(1024).max(1);
    let mut padded = vec![0f32; nb * 1024];
    padded[..n].copy_from_slice(values);
    let mut frame = Vec::new();
    frame.extend_from_slice(b"NGD1");
    frame.extend_from_slice(&(n as u64).to_le_bytes());
    frame.extend_from_slice(&1024u32.to_le_bytes());
    // Scales: mean(|block|) in float16, with the last block divided by its real length.
    for b in 0..nb {
        let start = b * 1024;
        let count = if b + 1 == nb { n - start } else { 1024 } as f64;
        let s: f64 = padded[start..start + 1024]
            .iter()
            .map(|&v| (v as f64).abs())
            .sum::<f64>();
        let scale = f16::from_f32((s / count) as f32);
        frame.extend_from_slice(&scale.to_le_bytes());
    }
    // Sign bits packed little-endian (numpy packbits bitorder=little).
    let mut bits = vec![0u8; (nb * 1024).div_ceil(8)];
    for (i, &v) in padded.iter().enumerate() {
        if v >= 0.0 {
            bits[i / 8] |= 1 << (i % 8);
        }
    }
    frame.extend_from_slice(&bits);
    use flate2::write::ZlibEncoder;
    let mut z = ZlibEncoder::new(Vec::new(), Compression::new(6));
    z.write_all(&frame)?;
    Ok(z.finish()?)
}

/// `params` are the server parameters as (flat offset, length). Frames start
/// at every parameter, as in the Python writer, so a 1024-value scale block
/// never spans two tensors.
pub fn write_ngd1<W: Write>(
    out: &mut W,
    w_host: &[f32],
    base: &FlatSafetensors,
    params: &[(usize, usize)],
) -> Result<usize> {
    const PIECE: usize = 4_000_000;
    let total = base.numel();
    if w_host.len() != total {
        bail!("model size {} != base {}", w_host.len(), total);
    }
    let mut spans: Vec<(usize, usize)> =
        params.iter().copied().filter(|&(_, len)| len > 0).collect();
    spans.sort_unstable();
    let tiled = spans
        .iter()
        .try_fold(0usize, |cur, &(off, len)| (off == cur).then_some(cur + len));
    if tiled != Some(total) {
        bail!("ngd1: parameter layout does not cover the {total} model values");
    }
    let mut base_buf = vec![0f32; PIECE];
    let mut delta = vec![0f32; PIECE];
    let mut frames: Vec<Vec<u8>> = Vec::new();
    for &(start, len) in &spans {
        let end = start + len;
        let mut off = start;
        while off < end {
            let n = PIECE.min(end - off);
            base.read_f32(off, &mut base_buf[..n])?;
            for i in 0..n {
                delta[i] = w_host[off + i] - base_buf[i];
            }
            frames.push(ngd1_frame(&delta[..n])?);
            off += n;
        }
    }
    out.write_all(b"NGD2")?;
    out.write_all(&(total as u64).to_le_bytes())?;
    out.write_all(&(frames.len() as u32).to_le_bytes())?;
    for f in &frames {
        out.write_all(&(f.len() as u32).to_le_bytes())?;
        out.write_all(f)?;
    }
    Ok(frames.len())
}

// ---------------------------------------------------------------------------
// Engram selection and q4 encoding
// ---------------------------------------------------------------------------

pub fn select_rows_by_mass(
    masses: &[f64],
    max_frac: f64,
    mass_frac: f64,
) -> (Vec<usize>, f64, f64) {
    let n = masses.len();
    if n == 0 {
        return (Vec::new(), 0.0, 0.0);
    }
    let total: f64 = masses.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return (Vec::new(), 0.0, 0.0);
    }
    let max_frac = max_frac.clamp(0.0, 1.0);
    let mass_frac = mass_frac.clamp(0.0, 1.0);
    let budget = ((n as f64 * max_frac).floor() as usize).max(1);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| masses[b].total_cmp(&masses[a]).then_with(|| a.cmp(&b)));
    let target = total * mass_frac;
    let mut need = budget;
    let mut running = 0.0f64;
    for (k, &i) in order[..budget.min(n)].iter().enumerate() {
        running += masses[i];
        if running >= target {
            need = k + 1;
            break;
        }
    }
    let keep = n.min(budget).min(need.max(1));
    let selected: Vec<usize> = order[..keep]
        .iter()
        .copied()
        .filter(|&i| masses[i] > 1e-8)
        .collect();
    if selected.is_empty() {
        return (Vec::new(), 0.0, 0.0);
    }
    let covered: f64 = selected.iter().map(|&i| masses[i]).sum::<f64>() / total;
    let covered = covered.clamp(0.0, 1.0);
    (selected, covered, (1.0 - covered).max(0.0))
}

pub fn engram_q4_row_bytes(dim: usize) -> usize {
    let n_blocks = dim.div_ceil(ENGRAM_Q4_BLOCK);
    n_blocks * 2 + dim.div_ceil(2)
}

/// Encode `n_rows` row-major float32 deltas into the q4 wire layout.
pub fn engram_q4_encode_rows(rows_f32: &[f32], n_rows: usize, dim: usize) -> Result<Vec<u8>> {
    if n_rows == 0 {
        return Ok(Vec::new());
    }
    if rows_f32.len() != n_rows * dim {
        bail!("engram rows len {} != {}*{}", rows_f32.len(), n_rows, dim);
    }
    let n_blocks = dim.div_ceil(ENGRAM_Q4_BLOCK);
    let scale_len = n_blocks * 2;
    let packed_len = dim.div_ceil(2);
    let row_bytes = scale_len + packed_len;
    let mut out = vec![0u8; n_rows * row_bytes];
    for r in 0..n_rows {
        let src = &rows_f32[r * dim..(r + 1) * dim];
        let dst = &mut out[r * row_bytes..(r + 1) * row_bytes];
        // scales
        let mut scales_eff = vec![0f32; n_blocks];
        for b in 0..n_blocks {
            let start = b * ENGRAM_Q4_BLOCK;
            let end = (start + ENGRAM_Q4_BLOCK).min(dim);
            let mut max_abs = 0f32;
            for &v in &src[start..end] {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let raw = (max_abs as f64 / ENGRAM_Q4_LEVELS) as f32;
            let clamped = if raw.is_nan() { raw } else { raw.min(65504.0) };
            let sc = f16::from_f32(clamped);
            scales_eff[b] = sc.to_f32();
            dst[b * 2..b * 2 + 2].copy_from_slice(&sc.to_le_bytes());
        }
        // quantized nibbles, low nibble = even column
        let mut nib = vec![8u8; packed_len * 2];
        for col in 0..dim {
            let b = col / ENGRAM_Q4_BLOCK;
            let sc = scales_eff[b];
            let inv = if sc > 0.0 {
                1.0f64 / (sc as f64).max(1e-30)
            } else {
                0.0
            };
            let val = (src[col] as f64 * inv) as f32;
            let mut q = val.round_ties_even().clamp(-7.0, 7.0) as i16;
            let u = (q + 8) as u8;
            nib[col] = u;
            q = 0;
            let _ = q;
        }
        for j in 0..packed_len {
            let lo = nib[2 * j] & 0x0f;
            let hi = nib[2 * j + 1] & 0x0f;
            dst[scale_len + j] = lo | (hi << 4);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Gzip delta container
// ---------------------------------------------------------------------------

/// Dense bf16 delta inside the usual gzip container, streamed in pieces so the
/// 1.3 GiB dense tensor never has to be materialized in memory.
pub fn write_dense_delta_file(
    path: &std::path::Path,
    header_bytes: &[u8],
    w_host: &[f32],
    base: &FlatSafetensors,
    engram_idx: &[u32],
    engram_vals: &[u8],
    level: u32,
) -> Result<u64> {
    let file = std::fs::File::create(path)?;
    let mut gz = GzEncoder::new(std::io::BufWriter::new(file), Compression::new(level));
    gz.write_all(header_bytes)?;
    write_dense_bf16(&mut gz, w_host, base)?;
    if !engram_idx.is_empty() {
        let mut buf = Vec::with_capacity(engram_idx.len() * 4);
        for &i in engram_idx {
            buf.extend_from_slice(&i.to_le_bytes());
        }
        gz.write_all(&buf)?;
    }
    if !engram_vals.is_empty() {
        gz.write_all(engram_vals)?;
    }
    let mut inner = gz.finish()?;
    inner.flush()?;
    drop(inner);
    Ok(std::fs::metadata(path)?.len())
}

pub fn write_delta_file(
    path: &std::path::Path,
    header_bytes: &[u8],
    block: &[u8],
    engram_idx: &[u32],
    engram_vals: &[u8],
    level: u32,
) -> Result<u64> {
    let file = std::fs::File::create(path)?;
    let mut gz = GzEncoder::new(std::io::BufWriter::new(file), Compression::new(level));
    gz.write_all(header_bytes)?;
    gz.write_all(block)?;
    if !engram_idx.is_empty() {
        let mut buf = Vec::with_capacity(engram_idx.len() * 4);
        for &i in engram_idx {
            buf.extend_from_slice(&i.to_le_bytes());
        }
        gz.write_all(&buf)?;
    }
    if !engram_vals.is_empty() {
        gz.write_all(engram_vals)?;
    }
    let mut inner = gz.finish()?;
    inner.flush()?;
    drop(inner);
    Ok(std::fs::metadata(path)?.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames of an NGD2 container, decompressed.
    fn ngd2_frames(buf: &[u8]) -> Vec<Vec<u8>> {
        use std::io::Read;
        assert_eq!(&buf[..4], b"NGD2");
        let count = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
        let mut pos = 16;
        let mut out = Vec::new();
        for _ in 0..count {
            let len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let mut frame = Vec::new();
            flate2::read::ZlibDecoder::new(&buf[pos..pos + len])
                .read_to_end(&mut frame)
                .unwrap();
            out.push(frame);
            pos += len;
        }
        out
    }

    #[test]
    fn ngd1_frames_start_at_every_parameter() {
        // A large tensor followed by a small norm gain with a much smaller step.
        let (big, small) = (2000usize, 48usize);
        let total = big + small;
        let base = FlatSafetensors::from_bf16_le_bytes(vec![0u8; total * 2], total).unwrap();
        let mut w = vec![1.0f32; big];
        w.extend(std::iter::repeat_n(0.001f32, small));
        let mut buf = Vec::new();
        let n = write_ngd1(&mut buf, &w, &base, &[(big, small), (0, big)]).unwrap();
        assert_eq!(n, 2);
        let frames = ngd2_frames(&buf);
        // Second frame: "NGD1", count, block, then the one fp16 scale.
        let frame = &frames[1];
        assert_eq!(
            u64::from_le_bytes(frame[4..12].try_into().unwrap()),
            small as u64
        );
        let scale = f16::from_le_bytes([frame[16], frame[17]]).to_f32();
        assert!((scale - 0.001).abs() < 1e-5, "small tensor scale {scale}");
        // A layout that misses values is refused, not written with shifted frames.
        assert!(write_ngd1(&mut Vec::<u8>::new(), &w, &base, &[(0, big)]).is_err());
    }

    #[test]
    fn spk3_pack_unpack_roundtrip() {
        let offs = crate::v17::V17Offsets::new(crate::v17::V17Config::default());
        let ranges = offs.spk3_ranges();
        let n: usize = ranges.iter().map(|&(_, s)| s as usize).sum();
        let controls: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
        let compact = vec![0xabu8, 0xcd, 0xef];
        let block = spk3_pack(&ranges, &controls, &compact).unwrap();
        assert_eq!(block.len(), SPK3_PREFIX + compact.len());
        let (r2, c2, scale, tail) = spk3_unpack(&block, SPK3_MODEL).unwrap();
        assert_eq!(r2, ranges);
        assert_eq!(c2, controls);
        assert_eq!(scale, 1.0);
        assert_eq!(tail, &compact[..]);
        let mut bad = block.clone();
        bad[0] = b'X';
        assert!(spk3_unpack(&bad, SPK3_MODEL).is_err());
        assert!(spk3_pack(&ranges, &controls[1..], &compact).is_err());
    }

    #[test]
    fn pack_2bit_bit_order() {
        assert_eq!(pack_2bit(&[0, 1, 2, 3]), vec![0xe4]);
        for n in 0..10usize {
            let codes: Vec<u8> = (0..n).map(|i| ((i * 7) % 4) as u8).collect();
            let packed = pack_2bit(&codes);
            assert_eq!(packed.len(), n.div_ceil(4));
            assert_eq!(unpack_2bit(&packed, n), codes);
        }
    }

    #[test]
    fn spk2_constant_chunk_roundtrip() {
        let vals = vec![0.25f32; 64];
        let (codes, cents) = quantise_2bit(&vals);
        assert_eq!(
            codes.iter().collect::<std::collections::HashSet<_>>().len(),
            1
        );
        let cf = [
            f16::from_f32(cents[0]),
            f16::from_f32(cents[1]),
            f16::from_f32(cents[2]),
            f16::from_f32(cents[3]),
        ];
        let deq = dequantise_2bit_f16(&codes, &cf);
        assert!((deq[0] - 0.25).abs() < 1e-4);
    }

    #[test]
    fn spk2_writer_header_and_size() {
        let n = 10_000usize;
        let delta: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
        let mut w = SPK2Writer::new(n, 0.25);
        // odd pieces still align chunks to the flat vector
        let mut off = 0;
        for p in [1536usize, 1536, 1536, 1536, 1536, 884, 1436] {
            w.feed(&delta[off..off + p]).unwrap();
            off += p;
        }
        let block = w.finish().unwrap();
        assert_eq!(&block[..4], b"SPK2");
        let chunk = u32::from_le_bytes(block[4..8].try_into().unwrap()) as usize;
        let n_chunks = u32::from_le_bytes(block[8..12].try_into().unwrap());
        let total = u32::from_le_bytes(block[12..16].try_into().unwrap()) as usize;
        let m_full = u32::from_le_bytes(block[16..20].try_into().unwrap());
        let m_last = u32::from_le_bytes(block[20..24].try_into().unwrap());
        assert_eq!(chunk, SPK2_CHUNK);
        assert_eq!(n_chunks, 3);
        assert_eq!(total, n);
        assert_eq!(m_full, 1024);
        assert_eq!(m_last, spk2_chunk_entries(n - 2 * SPK2_CHUNK, 0.25) as u32);
    }

    #[test]
    fn engram_selection_matches_reference() {
        let mut masses = vec![0.0f64; 1000];
        for &i in &[3usize, 500, 999] {
            masses[i] = 1.0;
        }
        let (idx, covered, omitted) = select_rows_by_mass(&masses, 0.10, 0.995);
        let mut sorted = idx.clone();
        sorted.sort();
        assert_eq!(sorted, vec![3, 500, 999]);
        assert!((covered - 1.0).abs() < 1e-12);
        assert!(omitted.abs() < 1e-12);
        let (idx, _, _) = select_rows_by_mass(&[10.0, 1.0, 1.0, 0.0], 1.0, 0.90);
        assert_eq!(idx, vec![0, 1]);
        let (idx, _, _) = select_rows_by_mass(&[10.0, 1.0, 1.0, 0.0], 1.0, 0.80);
        assert_eq!(idx, vec![0]);
        let (idx, _, _) = select_rows_by_mass(&[1.0, 1.0, 1.0, 1.0], 1.0, 0.5);
        assert_eq!(idx, vec![0, 1]);
        assert!(select_rows_by_mass(&[0.0; 16], 0.1, 0.995).0.is_empty());
    }

    #[test]
    fn spk3_block_size_matches_reference() {
        assert_eq!(SPK3_PREFIX, 606_764);
        assert_eq!(
            spk3_block_bytes(),
            606_764 + 24 + 161_352 * (256 * 2 + 64 + 8)
        );
    }

    #[test]
    fn spk3_segments_cover_model_in_order() {
        let offs = crate::v17::V17Offsets::new(crate::v17::V17Config::default());
        let ranges = offs.spk3_ranges();
        let segs = spk3_segments(&ranges);
        let mut compact = 0usize;
        let mut controls = 0usize;
        for (fs, fe, src, is_control) in segs {
            let len = fe - fs;
            assert!(src + len <= SPK3_COMPACT);
            if is_control {
                controls += len;
                assert_eq!(
                    len,
                    ranges.iter().find(|(s, _)| *s as usize == fs).unwrap().1 as usize
                );
            } else {
                assert_eq!(src, compact);
                compact += len;
            }
        }
        assert_eq!(controls, SPK3_CONTROLS);
        assert_eq!(compact, SPK3_COMPACT);
    }

    #[test]
    fn engram_q4_row_bytes_and_cos() {
        assert_eq!(engram_q4_row_bytes(1536), 792);
        assert_eq!(engram_q4_row_bytes(128), 66);
        assert_eq!(engram_q4_row_bytes(129), 69);
        assert_eq!(engram_q4_row_bytes(1), 3);
        let dim = 1536;
        let mut rows = vec![0f32; dim * 2];
        for (i, v) in rows.iter_mut().enumerate() {
            let x = (i as f32 * 0.37).sin() * 0.02;
            *v = x;
        }
        let enc = engram_q4_encode_rows(&rows, 2, dim).unwrap();
        assert_eq!(enc.len(), 2 * 792);
        // decode and check cosine
        let decode = |raw: &[u8], nr: usize, d: usize| -> Vec<f32> {
            let n_blocks = d.div_ceil(128);
            let scale_len = n_blocks * 2;
            let packed = d.div_ceil(2);
            let rb = scale_len + packed;
            let mut out = vec![0f32; nr * d];
            for r in 0..nr {
                let row = &raw[r * rb..(r + 1) * rb];
                let mut scales = vec![0f32; n_blocks];
                for b in 0..n_blocks {
                    scales[b] = f16::from_le_bytes([row[b * 2], row[b * 2 + 1]]).to_f32();
                }
                for c in 0..d {
                    let byte = row[scale_len + c / 2];
                    let nib = if c % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                    let q = (nib as i32 - 8).clamp(-7, 7) as f32;
                    out[r * d + c] = q * scales[c / 128];
                }
            }
            out
        };
        let dec = decode(&enc, 2, dim);
        let dot: f64 = rows
            .iter()
            .zip(dec.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let na: f64 = rows
            .iter()
            .map(|&a| (a as f64) * (a as f64))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = dec
            .iter()
            .map(|&a| (a as f64) * (a as f64))
            .sum::<f64>()
            .sqrt();
        assert!(dot / (na * nb) > 0.99, "cos {}", dot / (na * nb));
    }
}
