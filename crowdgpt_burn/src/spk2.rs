//! SPK2, the delta container client.py sends by default (`crowd_sparse.SPK2Writer`).
//! Of every 4096 consecutive positions of the server's flat vector it keeps the
//! largest, as offsets and 2-bit codes into four fp16 centroids per chunk.
//!
//! The bytes are crowd_sparse.py's, numpy's float32 rounding included, with one
//! exception: where magnitudes tie at the cut, the lowest offset wins. numpy's
//! choice there depends on the CPU's vector instructions.

use half::f16;

pub const CHUNK: usize = 4096;
const MAGIC: &[u8; 4] = b"SPK2";
/// The quantiser's threshold refinements per sign.
const LLOYD_ITERS: usize = 3;
/// The statistical quantiser's bins span the mean ± this many standard deviations.
const SIGMA: f64 = 6.0;

/// `spk2_chunk_entries`: `frac` of a chunk's positions, at least one.
pub fn chunk_entries(len: usize, frac: f64) -> usize {
    // Python's round() takes ties to even.
    ((frac * len as f64).round_ties_even() as usize)
        .min(len)
        .max(1)
}

pub struct Writer {
    total: usize,
    frac: f64,
    chunk: usize,
    fed: usize,
    /// The start of a chunk that the next piece completes.
    partial: Vec<f32>,
    body: Vec<u8>,
    chunks: usize,
    m_full: usize,
    /// Set by a short last chunk.
    m_last: Option<usize>,
    entries: usize,
}

impl Writer {
    /// For a flat vector of `total` positions.
    pub fn new(total: usize, frac: f64) -> Self {
        Self::with_chunk(total, frac, CHUNK)
    }

    fn with_chunk(total: usize, frac: f64, chunk: usize) -> Self {
        assert!(
            frac > 0.0 && frac <= 1.0,
            "sparse frac must be in (0, 1], got {frac}"
        );
        let m_full = chunk_entries(chunk, frac);
        let (partial, body) = (Vec::new(), Vec::new());
        Self {
            total,
            frac,
            chunk,
            fed: 0,
            partial,
            body,
            chunks: 0,
            m_full,
            m_last: None,
            entries: 0,
        }
    }

    /// The next positions of the delta, in the server's order.
    pub fn feed(&mut self, mut delta: &[f32]) {
        assert!(
            self.fed + delta.len() <= self.total,
            "the delta overruns the flat vector of {}",
            self.total
        );
        self.fed += delta.len();
        if !self.partial.is_empty() {
            let take = delta.len().min(self.chunk - self.partial.len());
            self.partial.extend_from_slice(&delta[..take]);
            delta = &delta[take..];
            if self.partial.len() < self.chunk {
                return;
            }
            let chunk = std::mem::take(&mut self.partial);
            self.emit(&chunk);
        }
        let mut chunks = delta.chunks_exact(self.chunk);
        for chunk in &mut chunks {
            self.emit(chunk);
        }
        self.partial.extend_from_slice(chunks.remainder());
    }

    /// The block, and the positions it sends (`baseCount` in the submission).
    pub fn finish(mut self) -> (Vec<u8>, usize) {
        assert_eq!(
            self.fed, self.total,
            "the delta does not cover the flat vector"
        );
        if !self.partial.is_empty() {
            let chunk = std::mem::take(&mut self.partial);
            self.m_last = Some(self.emit(&chunk));
        }
        let mut out = MAGIC.to_vec();
        let m_last = self.m_last.unwrap_or(self.m_full);
        for field in [self.chunk, self.chunks, self.total, self.m_full, m_last] {
            out.extend(
                u32::try_from(field)
                    .expect("SPK2 fields are 32-bit")
                    .to_le_bytes(),
            );
        }
        out.extend(self.body);
        (out, self.entries)
    }

    /// One chunk: offsets, codes, centroids. Returns the entries sent.
    fn emit(&mut self, chunk: &[f32]) -> usize {
        // The client adds its error-feedback residual, zero at the start of a task: -0 becomes +0.
        let d: Vec<f32> = chunk.iter().map(|x| x + 0.0).collect();
        let m = chunk_entries(d.len(), self.frac);
        let mut offsets: Vec<u16> =
            (0..u16::try_from(d.len()).expect("a chunk fits 16-bit offsets")).collect();
        if m < d.len() {
            let larger_first = |a: &u16, b: &u16| {
                d[usize::from(*b)]
                    .abs()
                    .total_cmp(&d[usize::from(*a)].abs())
                    .then(a.cmp(b))
            };
            offsets.select_nth_unstable_by(m - 1, larger_first);
            offsets.truncate(m);
            offsets.sort_unstable();
        }
        let values: Vec<f32> = offsets.iter().map(|&i| d[usize::from(i)]).collect();
        let (codes, centroids) = quantise(&values);
        self.body
            .extend(offsets.iter().flat_map(|offset| offset.to_le_bytes()));
        self.body.extend(
            codes
                .chunks(4)
                .map(|four| four.iter().rev().fold(0, |byte, code| byte << 2 | code)),
        );
        self.body.extend(
            centroids
                .iter()
                .flat_map(|c| f16::from_f32(*c).to_le_bytes()),
        );
        self.chunks += 1;
        self.entries += m;
        m
    }
}

/// numpy's float32 sum: pairwise, with eight accumulators below 129 values.
fn sum(a: &[f32]) -> f32 {
    let n = a.len();
    if n < 8 {
        a.iter().fold(0.0, |total, x| total + x)
    } else if n <= 128 {
        let mut r: [f32; 8] = a[..8].try_into().expect("eight values");
        let whole = n - n % 8;
        for block in a[8..whole].chunks_exact(8) {
            r.iter_mut().zip(block).for_each(|(r, x)| *r += x);
        }
        let total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        a[whole..].iter().fold(total, |total, x| total + x)
    } else {
        let half = n / 2 - n / 2 % 8;
        sum(&a[..half]) + sum(&a[half..])
    }
}

fn mean(a: &[f32]) -> f32 {
    sum(a) / a.len() as f32
}

/// `quantise_2bit`: codes 0/1 are large/small negatives, 2/3 small/large positives,
/// each centroid the mean of its values. A one-signed chunk goes to `quantise_stat`.
fn quantise(v: &[f32]) -> (Vec<u8>, [f32; 4]) {
    let negatives = v.iter().filter(|x| **x < 0.0).count();
    if negatives == 0 || negatives == v.len() {
        return quantise_stat(v);
    }
    let negative: Vec<f32> = v.iter().filter(|x| **x < 0.0).map(|x| -x).collect();
    let positive: Vec<f32> = v.iter().filter(|x| !(**x < 0.0)).copied().collect();
    let (large_n, small_n_mean, large_n_mean) = split_magnitudes(&negative);
    let (large_p, small_p_mean, large_p_mean) = split_magnitudes(&positive);
    let (mut large_n, mut large_p) = (large_n.into_iter(), large_p.into_iter());
    let codes = v
        .iter()
        .map(|x| match *x < 0.0 {
            true if large_n.next().expect("a negative") => 0,
            true => 1,
            false if large_p.next().expect("a positive") => 3,
            false => 2,
        })
        .collect();
    let centroids = [-large_n_mean, -small_n_mean, small_p_mean, large_p_mean].map(|c| c as f32);
    (codes, centroids)
}

/// `_split_magnitudes`: two levels by Lloyd-Max, returning `(is_large, small_mean, large_mean)`.
fn split_magnitudes(a: &[f32]) -> (Vec<bool>, f64, f64) {
    let total = f64::from(sum(a));
    // numpy compares a float32 array with a Python float in float32.
    let large =
        |threshold: f64| -> Vec<bool> { a.iter().map(|x| *x >= threshold as f32).collect() };
    let large_sum = |large: &[bool]| {
        let values: Vec<f32> = a
            .iter()
            .zip(large)
            .filter(|(_, large)| **large)
            .map(|(x, _)| *x)
            .collect();
        (f64::from(sum(&values)), values.len())
    };
    let mut threshold = f64::from(mean(a));
    for _ in 0..LLOYD_ITERS {
        let (large_total, count) = large_sum(&large(threshold));
        if count == 0 || count == a.len() {
            break;
        }
        threshold =
            0.5 * ((total - large_total) / (a.len() - count) as f64 + large_total / count as f64);
    }
    let is_large = large(threshold);
    let (large_total, count) = large_sum(&is_large);
    if count == 0 || count == a.len() {
        let m = f64::from(mean(a));
        return (vec![true; a.len()], m, m);
    }
    (
        is_large,
        (total - large_total) / (a.len() - count) as f64,
        large_total / count as f64,
    )
}

/// `_quantise_2bit_stat`: four even bins over the mean ± 6σ, each sending its values' mean.
fn quantise_stat(v: &[f32]) -> (Vec<u8>, [f32; 4]) {
    let mu = mean(v);
    let squares: Vec<f32> = v.iter().map(|x| (x - mu) * (x - mu)).collect();
    let sd = f64::from(mean(&squares).sqrt());
    // A constant chunk has no spread: a unit sigma keeps the bins finite.
    let (mu, sd) = (f64::from(mu), if sd == 0.0 { 1.0 } else { sd });
    // np.linspace: start + i * step, and the end exactly.
    let (start, stop) = (mu - SIGMA * sd, mu + SIGMA * sd);
    let step = (stop - start) / 4.0;
    let edges = [
        start,
        step + start,
        2.0 * step + start,
        3.0 * step + start,
        stop,
    ];
    let codes: Vec<u8> = v
        .iter()
        .map(|x| {
            edges[1..4]
                .iter()
                .filter(|edge| **edge <= f64::from(*x))
                .count() as u8
        })
        .collect();
    let centroids = std::array::from_fn(|bin| {
        let members: Vec<f32> = v
            .iter()
            .zip(&codes)
            .filter(|(_, code)| usize::from(**code) == bin)
            .map(|(x, _)| *x)
            .collect();
        if members.is_empty() {
            ((edges[bin] + edges[bin + 1]) * 0.5) as f32
        } else {
            mean(&members)
        }
    });
    (codes, centroids)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(values: &[f32], frac: f64, chunk: usize) -> Vec<u8> {
        let mut writer = Writer::with_chunk(values.len(), frac, chunk);
        // Uneven pieces, as parameters are; numpy.split's cuts.
        let cuts = [0, 7, 27, values.len()].map(|cut| cut.min(values.len()));
        for cut in cuts.windows(2) {
            writer.feed(&values[cut[0]..cut[1]]);
        }
        writer.finish().0
    }

    fn fnv1a(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
        })
    }

    /// Expected values from `spk2_chunk_entries`.
    #[test]
    fn chunk_entries_match_client() {
        let cases = [
            (4096, 0.02),
            (4096, 0.1),
            (5, 0.5),
            (7, 0.5),
            (3, 0.01),
            (10, 1.0),
            (4096, 0.03125),
            (1000, 0.0125),
        ];
        assert_eq!(
            cases.map(|(len, frac)| chunk_entries(len, frac)),
            [82, 410, 2, 4, 1, 10, 128, 12]
        );
    }

    /// Expected bytes from client.py's `SPK2Writer`, chunks of 16: both signs, a short last chunk.
    #[test]
    fn mixed_signs_match_client() {
        let values = [
            1.230_153_3e-6,
            0.000_298_745_55,
            -0.000_274_137_86,
            -0.000_890_591_8,
            -0.000_454_670_78,
            -0.000_991_646_5,
            6.014_360_4e-5,
            0.001_340_215_2,
            -0.000_492_206_54,
            -0.000_620_474_9,
            0.000_489_842_03,
            0.000_356_887,
            0.000_105_414_25,
            -0.000_930_468,
            -2.925_182_2e-5,
            0.000_695_303_2,
            -0.001_344_214_5,
            -0.000_457_615_77,
            -0.001_901_222_7,
            -0.001_289_537_8,
            -0.001_841_735_1,
            -0.000_235_091_14,
            -0.001_267_446_4,
            0.000_271_264_35,
            0.000_156_751_09,
            -0.000_186_930_95,
            -0.002_516_759_8,
            -0.000_538_692_87,
            -4.850_094_4e-5,
            0.000_113_308_98,
            -0.001_530_135_7,
            -0.000_477_753_3,
            -0.000_978_519_1,
            -0.000_808_837_24,
            0.001_060_898_6,
            -0.000_807_534_67,
            -3.252_170_4e-5,
            0.000_884_389_85,
            -0.000_583_600_43,
            -0.000_111_701_95,
        ];
        let want = [
            83, 80, 75, 50, 16, 0, 0, 0, 3, 0, 0, 0, 40, 0, 0, 0, 4, 0, 0, 0, 2, 0, 0, 0, 3, 0, 5,
            0, 7, 0, 13, 0, 113, 16, 148, 118, 147, 125, 21, 125, 21, 2, 0, 4, 0, 10, 0, 14, 0,
            154, 73, 155, 40, 153, 51, 151, 138, 141, 0, 0, 2, 0, 12, 2, 148, 2, 148, 88, 20, 88,
            20,
        ];
        assert_eq!(encode(&values, 0.25, 16), want);
    }

    /// Expected bytes from client.py's `SPK2Writer`, every position sent: a positive chunk
    /// (the statistical quantiser), a constant one (no spread), signed zeros.
    #[test]
    fn one_signed_and_constant_chunks_match_client() {
        let mut values = vec![
            0.210_464_15,
            0.163_781_78,
            1.325_055_8,
            0.176_140_23,
            1.458_823_4,
            1.647_144_7,
            0.959_382_7,
            0.219_354_02,
            0.741_470_4,
            2.100_416_7,
            0.862_259_7,
            1.299_288_9,
            0.174_516_23,
            0.676_689_6,
            0.288_782_12,
            0.782_910_3,
        ];
        values.extend([0.5; 16]);
        values.extend([-0.0, 0.0, -2.5]);
        let want = [
            83, 80, 75, 50, 16, 0, 0, 0, 3, 0, 0, 0, 35, 0, 0, 0, 16, 0, 0, 0, 3, 0, 0, 0, 0, 0, 1,
            0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0, 9, 0, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0,
            15, 0, 101, 106, 169, 85, 82, 191, 27, 54, 132, 61, 239, 66, 0, 0, 1, 0, 2, 0, 3, 0, 4,
            0, 5, 0, 6, 0, 7, 0, 8, 0, 9, 0, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 15, 0, 170, 170,
            170, 170, 0, 196, 0, 188, 0, 56, 0, 69, 0, 0, 1, 0, 2, 0, 15, 0, 193, 0, 193, 0, 0, 0,
            0,
        ];
        assert_eq!(encode(&values, 1.0, 16), want);
    }

    /// Fingerprints of client.py's bytes for full chunks; at a tenth, each sign has
    /// more than 128 values and numpy's sum splits in two.
    #[test]
    fn full_chunks_match_client() {
        let values: Vec<f32> = (0..4096 * 2 + 1000_u64)
            .map(|i| {
                (((i * 2_654_435_761 + 12_345) % 1_000_003) as f64 - 500_001.5) as f32
                    / (1 << 20) as f32
            })
            .collect();
        for (frac, len, hash) in [
            (0.1, 2119, 0x06dc_33bd_c108_165f),
            (0.02, 463, 0x911e_7123_24eb_c2bc),
        ] {
            let bytes = encode(&values, frac, CHUNK);
            assert_eq!((bytes.len(), fnv1a(&bytes)), (len, hash), "frac {frac}");
        }
    }

    /// Fingerprints of client.py's bytes for 30 000 chunks of 64: rounding that rarely
    /// shows needs many. Every third chunk has heavy tails, every third one sign.
    #[test]
    fn many_chunks_match_client() {
        let values: Vec<f32> = (0..64 * 30_000_u64)
            .map(|i| {
                let x = (((i * 2_654_435_761 + 12_345) % 1_000_003) as f64 - 500_001.5) as f32
                    / (1 << 20) as f32;
                match i / 64 % 3 {
                    0 => x,
                    1 => x * x.abs(),
                    _ => x.abs() + 1.0 / 1024.0,
                }
            })
            .collect();
        for (frac, len, hash) in [
            (0.5, 2_400_024, 0xa6a7_db00_5f68_4467),
            (0.25, 1_320_024, 0x1278_56f2_9729_642f),
        ] {
            let bytes = encode(&values, frac, 64);
            assert_eq!((bytes.len(), fnv1a(&bytes)), (len, hash), "frac {frac}");
        }
    }

    /// Expected bytes from client.py's `SPK2Writer`: its zero residual turns -0 into +0,
    /// which shows in the centroid of eight zeros.
    #[test]
    fn negative_zeros_match_client() {
        let values: Vec<f32> = [[-0.0; 8], [1.0; 8]].concat();
        let want = [
            83, 80, 75, 50, 16, 0, 0, 0, 1, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 0, 0,
            1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0, 9, 0, 10, 0, 11, 0, 12, 0, 13, 0, 14,
            0, 15, 0, 85, 85, 170, 170, 0, 191, 0, 0, 0, 60, 128, 65,
        ];
        assert_eq!(encode(&values, 1.0, 16), want);
    }

    #[test]
    fn ties_go_to_the_lowest_offset() {
        let values = [1.0, -3.0, 2.0, -2.0, 2.0, 3.0, -2.0, 0.5];
        let bytes = encode(&[values.as_slice(); 4].concat(), 0.5, 8);
        let first_chunk = &bytes[24..32];
        let offsets: Vec<u16> = first_chunk
            .chunks(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(offsets, [1, 2, 3, 5]);
    }
}
