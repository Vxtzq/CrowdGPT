//! The delta file a task submits (`_write_delta_file_sparse`, `_write_delta_file`):
//! gzip of a JSON header, the base model's delta, SPK2 or dense bf16, then the
//! engram rows that moved.

use std::io::{self, Write};

use flate2::Compression;
use flate2::write::GzEncoder;
use half::bf16;
use serde_json::{Map, Value, json};

/// `CROWDGPT_ENGRAM_DELTA_MAX_FRAC`'s default: at most this share of the table's rows.
pub const ENGRAM_MAX_FRAC: f64 = 0.10;
/// `CROWDGPT_ENGRAM_DELTA_MASS`'s default: the rows sent cover this share of the update mass.
pub const ENGRAM_MASS: f64 = 0.995;

/// What a submission reports besides its delta.
pub struct Report {
    /// As the task gave it.
    pub task_id: Value,
    pub loss: f64,
    pub local_steps: u64,
    pub tokens: u64,
    /// `submit_extra`, from "paradigm" to "lossSamples".
    pub extra: Map<String, Value>,
}

/// The header: the fields of `run_single_round_wrapper`'s `pl`. `base` is a sparse
/// block's `(baseBytes, baseCount)`.
pub fn header(
    report: &Report,
    codec: &str,
    base: Option<(usize, usize)>,
    engram_rows: usize,
) -> String {
    let Value::Object(mut fields) = json!({
        "taskId": report.task_id,
        "loss": report.loss,
        "localSteps": report.local_steps,
        "tokensProcessed": report.tokens,
        "loraRank": 0,
        "isDelta": true,
        "weightFormat": "bf16",
        "hasEngram": engram_rows > 0,
        "engramSparseCount": engram_rows,
        "deltaCodec": codec,
    }) else {
        unreachable!("an object literal")
    };
    if let Some((bytes, entries)) = base {
        fields.insert("baseCodec".into(), "sparse".into());
        fields.insert("baseBytes".into(), bytes.into());
        fields.insert("baseCount".into(), entries.into());
    }
    fields.extend(report.extra.clone());
    Value::Object(fields).to_string()
}

/// Rows of the engram table, and their change as bf16.
#[derive(Default)]
pub struct EngramRows {
    pub rows: Vec<u32>,
    pub values: Vec<u16>,
}

/// `_engram_sparse_delta`: the rows that moved most, largest first, until they cover
/// `mass_frac` of the update mass or `max_frac` of the table.
pub fn engram_rows(
    after: &[f32],
    before: &[f32],
    dim: usize,
    max_frac: f64,
    mass_frac: f64,
) -> EngramRows {
    let masses: Vec<f32> = after
        .chunks(dim)
        .zip(before.chunks(dim))
        .map(|(after, before)| {
            aten_sum(
                &after
                    .iter()
                    .zip(before)
                    .map(|(a, b)| (a - b).abs())
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let rows = select_rows_by_mass(&masses, max_frac, mass_frac);
    let values = rows
        .iter()
        .flat_map(|&row| {
            let range = row * dim..(row + 1) * dim;
            after[range.clone()]
                .iter()
                .zip(&before[range])
                .map(|(a, b)| bf16::from_f32(a - b).to_bits())
        })
        .collect();
    EngramRows {
        rows: rows
            .into_iter()
            .map(|row| u32::try_from(row).expect("a 32-bit row"))
            .collect(),
        values,
    }
}

/// `_select_rows_by_mass`.
fn select_rows_by_mass(masses: &[f32], max_frac: f64, mass_frac: f64) -> Vec<usize> {
    let n = masses.len();
    let mass = |i: usize| f64::from(masses[i]);
    // Python's sum(), min() and max(), NaN included.
    let total = (0..n).fold(0.0, |total, i| total + mass(i));
    if n == 0 || !total.is_finite() || total <= 0.0 {
        return Vec::new();
    }
    let unit = |x: f64| {
        let x = if x > 0.0 { x } else { 0.0 };
        if x < 1.0 { x } else { 1.0 }
    };
    let (max_frac, mass_frac) = (unit(max_frac), unit(mass_frac));
    let budget = ((n as f64 * max_frac).floor() as usize).max(1);
    let mut order: Vec<usize> = (0..n).collect();
    // Stable: equal masses keep row order.
    order.sort_by(|a, b| mass(*b).partial_cmp(&mass(*a)).expect("finite masses"));
    let target = total * mass_frac;
    let mut need = budget;
    let mut running = 0.0;
    for (k, &i) in order.iter().take(budget).enumerate() {
        running += mass(i);
        if running >= target {
            need = k + 1;
            break;
        }
    }
    let keep = n.min(budget).min(need.max(1));
    order[..keep]
        .iter()
        .copied()
        .filter(|&i| mass(i) > 1e-8)
        .collect()
}

/// torch's float32 sum of a contiguous row on the CPU (ATen's `cascade_sum`, inner
/// reduction), with its 8-lane vectors: four interleaved accumulators, summed in
/// blocks of 16 groups or more and cascaded across levels, then the lanes in order.
/// AVX-512 builds of torch use 16 lanes, and may differ in the last bit.
fn aten_sum(x: &[f32]) -> f32 {
    const LANES: usize = 8;
    const ILP: usize = 4;
    const LEVELS: usize = 4;
    type Vector = [f32; LANES];
    let add = |a: Vector, b: Vector| -> Vector { std::array::from_fn(|lane| a[lane] + b[lane]) };
    let vector =
        |i: usize| -> Vector { x[i * LANES..(i + 1) * LANES].try_into().expect("8 lanes") };

    let vectors = x.len() / LANES;
    let groups = vectors / ILP;
    // `utils::CeilLog2`, 1 up to 2.
    let ceil_log2 = if groups <= 2 {
        1
    } else {
        usize::BITS - (groups - 1).leading_zeros()
    } as usize;
    let level_power = (ceil_log2 / LEVELS).max(4);
    let level_step = 1 << level_power;
    let mut acc = [[[0.0; LANES]; ILP]; LEVELS];
    let mut i = 0;
    while i + level_step <= groups {
        for _ in 0..level_step {
            for k in 0..ILP {
                acc[0][k] = add(acc[0][k], vector(i * ILP + k));
            }
            i += 1;
        }
        for j in 1..LEVELS {
            for k in 0..ILP {
                acc[j][k] = add(acc[j][k], acc[j - 1][k]);
                acc[j - 1][k] = [0.0; LANES];
            }
            if i & ((level_step - 1) << (j * level_power)) != 0 {
                break;
            }
        }
    }
    for i in i..groups {
        for k in 0..ILP {
            acc[0][k] = add(acc[0][k], vector(i * ILP + k));
        }
    }
    for j in 1..LEVELS {
        for k in 0..ILP {
            acc[0][k] = add(acc[0][k], acc[j][k]);
        }
    }
    let mut sum = acc[0][0];
    for i in groups * ILP..vectors {
        sum = add(sum, vector(i));
    }
    for k in 1..ILP {
        sum = add(sum, acc[0][k]);
    }
    let tail = x[vectors * LANES..].iter().fold(0.0, |total, x| total + x);
    sum.iter().fold(tail, |total, lane| total + lane)
}

/// The file, written as it goes.
pub struct DeltaFile<W: Write>(GzEncoder<W>);

impl<W: Write> DeltaFile<W> {
    /// Starts with the header's length and the header.
    pub fn new(out: W, header: &str) -> io::Result<Self> {
        // compresslevel=6, as client.py.
        let mut gz = GzEncoder::new(out, Compression::new(6));
        gz.write_all(
            &u32::try_from(header.len())
                .expect("a 32-bit header")
                .to_le_bytes(),
        )?;
        gz.write_all(header.as_bytes())?;
        Ok(Self(gz))
    }

    /// An SPK2 block.
    pub fn write_block(&mut self, block: &[u8]) -> io::Result<()> {
        self.0.write_all(block)
    }

    /// `_write_base_delta_bf16`: the next positions' change, rounded to bf16.
    pub fn write_dense(&mut self, after: &[f32], before: &[f32]) -> io::Result<()> {
        let bytes: Vec<u8> = after
            .iter()
            .zip(before)
            .flat_map(|(a, b)| bf16::from_f32(a - b).to_le_bytes())
            .collect();
        self.0.write_all(&bytes)
    }

    pub fn finish(mut self, engram: &EngramRows) -> io::Result<W> {
        let rows: Vec<u8> = engram
            .rows
            .iter()
            .flat_map(|row| row.to_le_bytes())
            .collect();
        let values: Vec<u8> = engram
            .values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.0.write_all(&rows)?;
        self.0.write_all(&values)?;
        let mut out = self.0.finish()?;
        out.flush()?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact in f32, the same in Python: distinct integers below 2^24, halved, over 2^20.
    fn values(n: usize) -> Vec<f32> {
        (0..n as u64)
            .map(|i| {
                ((((i * 2_654_435_761 + 12_345) % 1_000_003) as f64 - 500_001.5) as f32
                    / (1 << 20) as f32)
                    .abs()
            })
            .collect()
    }

    /// Expected rows from client.py's `_select_rows_by_mass`.
    #[test]
    fn row_selection_matches_client() {
        let masses = [0.5, 2.0, 2.0, 0.0, 1e-9, 3.0, 0.25, 2.0];
        let spread: Vec<f32> = (0..40).map(|i| (i * 37 % 11) as f32 / 4.0).collect();
        let cases: [(&[f32], f64, f64, &[usize]); 10] = [
            (&masses, 0.5, 0.995, &[5, 1, 2, 7]),
            (&masses, 1.0, 0.6, &[5, 1, 2]),
            (&masses, f64::NAN, 0.995, &[5]),
            (&[1e-9, 5e-9], 1.0, 0.995, &[]),
            (&[0.0, 0.0], 1.0, 0.995, &[]),
            (
                &spread,
                0.3,
                0.9,
                &[8, 19, 30, 5, 16, 27, 38, 2, 13, 24, 35, 10],
            ),
            (&masses, 0.3, 0.995, &[5, 1]),
            (&[2.0, 2.0, 0.0, 0.0], 1.0, 0.5, &[0]),
            (&masses, 1.0, f64::NAN, &[5]),
            (&masses, -1.0, 2.0, &[5]),
        ];
        for (masses, max_frac, mass_frac, want) in cases {
            assert_eq!(
                select_rows_by_mass(masses, max_frac, mass_frac),
                want,
                "{masses:?} {max_frac} {mass_frac}"
            );
        }
    }

    /// Expected from client.py's `_engram_sparse_delta(table, ref, frac=0.1)`, on a table
    /// of 40 rows of 9 whose rows move by different powers of two.
    #[test]
    fn engram_rows_match_client() {
        let (rows, dim) = (40, 9);
        let before: Vec<f32> = (0..rows * dim)
            .map(|i| ((i * 7919 % 1000) as f32 - 500.0) / 256.0)
            .collect();
        let after: Vec<f32> = (0..rows * dim)
            .map(|i| {
                let row = i / dim;
                let delta = if row % 5 == 3 {
                    0.0
                } else {
                    ((i * 104_729 % 2001) as f32 - 1000.0) / 4096.0
                };
                before[i] + delta * 2f32.powi(-((row % 7) as i32))
            })
            .collect();
        let got = engram_rows(&after, &before, dim, 0.1, ENGRAM_MASS);
        assert_eq!(got.rows, [7, 0, 14, 21]);
        let want: [u16; 36] = [
            0xbdb9, 0x3d9a, 0x3e76, 0xbdaa, 0x3da8, 0xbe77, 0xbd9b, 0x3db8, 0xbe6f, 0xbe7a, 0xbda2,
            0x3db1, 0xbe72, 0xbd92, 0x3dc0, 0xbe6b, 0xbd84, 0x3dcf, 0x3d82, 0x3e6a, 0xbdc2, 0x3d91,
            0x3e72, 0xbdb2, 0x3da0, 0x3e79, 0xbda4, 0x3e5e, 0xbdd9, 0x3d73, 0x3e66, 0xbdca, 0x3d88,
            0x3e6e, 0xbdbb, 0x3d98,
        ];
        assert_eq!(got.values, want);
    }

    fn unpacked(gz: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        io::Read::read_to_end(&mut flate2::read::GzDecoder::new(gz), &mut out)
            .expect("a gzip file");
        out
    }

    /// Expected from client.py's `_write_delta_file_sparse`, unpacked.
    #[test]
    fn sparse_files_match_client() {
        let mut file = DeltaFile::new(Vec::new(), r#"{"taskId": 1}"#).unwrap();
        file.write_block(b"SPK2xyz").unwrap();
        let engram = EngramRows {
            rows: vec![3, 70_000],
            values: vec![0x3f80, 0xbf00, 1, 0x7f7f],
        };
        let want =
            "0d0000007b227461736b4964223a20317d53504b3278797a0300000070110100803f00bf01007f7f";
        let got: String = unpacked(&file.finish(&engram).unwrap())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(got, want);
    }

    /// Expected from torch's `(a - b).to(torch.bfloat16)`: ties go to even.
    #[test]
    fn dense_deltas_match_client() {
        let after = [
            1.0 + 2f32.powi(-8),
            1.0 + 3.0 * 2f32.powi(-8),
            -(1.0 + 3.0 * 2f32.powi(-8)),
            0.1,
            3.0,
            -0.0,
        ];
        let before = [0.0, 0.0, 0.0, 0.0, 1e-3, 0.0];
        let mut file = DeltaFile::new(Vec::new(), "").unwrap();
        file.write_dense(&after, &before).unwrap();
        let got = unpacked(&file.finish(&EngramRows::default()).unwrap());
        let want = [
            0x80, 0x3f, 0x82, 0x3f, 0x82, 0xbf, 0xcd, 0x3d, 0x40, 0x40, 0x00, 0x80,
        ];
        assert_eq!(got[4..], want);
    }

    /// Expected: client.py's `pl` for the same report.
    #[test]
    fn header_matches_client() {
        let Value::Object(extra) =
            json!({"paradigm": "backprop", "actualSeed": null, "lossStd": 1e-5})
        else {
            unreachable!("an object literal")
        };
        let report = Report {
            task_id: json!(42),
            loss: 3.5,
            local_steps: 500,
            tokens: 2_048_000,
            extra,
        };
        let parsed = |text: String| serde_json::from_str::<Value>(&text).expect("JSON");
        let want = json!({
            "taskId": 42, "loss": 3.5, "localSteps": 500, "tokensProcessed": 2_048_000, "loraRank": 0,
            "isDelta": true, "weightFormat": "bf16", "hasEngram": true, "engramSparseCount": 7,
            "deltaCodec": "sparse", "baseCodec": "sparse", "baseBytes": 123, "baseCount": 45,
            "paradigm": "backprop", "actualSeed": null, "lossStd": 1e-5,
        });
        assert_eq!(parsed(header(&report, "sparse", Some((123, 45)), 7)), want);
        let want = json!({
            "taskId": 42, "loss": 3.5, "localSteps": 500, "tokensProcessed": 2_048_000, "loraRank": 0,
            "isDelta": true, "weightFormat": "bf16", "hasEngram": false, "engramSparseCount": 0,
            "deltaCodec": "off", "paradigm": "backprop", "actualSeed": null, "lossStd": 1e-5,
        });
        assert_eq!(parsed(header(&report, "off", None, 0)), want);
    }

    /// Expected bits from `torch.sum(dim=1)` on the CPU.
    #[test]
    fn row_sums_match_torch() {
        let cases: [(usize, [u32; 6]); 4] = [
            (
                1536,
                [
                    1_136_081_252,
                    1_136_070_000,
                    1_136_073_506,
                    1_136_081_473,
                    1_136_070_625,
                    1_136_068_174,
                ],
            ),
            (
                72,
                [
                    1_099_641_213,
                    1_099_455_902,
                    1_099_638_814,
                    1_099_445_262,
                    1_099_404_857,
                    1_099_652_294,
                ],
            ),
            (
                1000,
                [
                    1_131_324_900,
                    1_131_302_062,
                    1_131_326_908,
                    1_131_292_942,
                    1_131_305_914,
                    1_131_319_708,
                ],
            ),
            (
                9,
                [
                    1_074_670_814,
                    1_074_791_238,
                    1_074_781_678,
                    1_074_642_134,
                    1_074_117_402,
                    1_074_095_738,
                ],
            ),
        ];
        let x = values(1536 * 6);
        for (n, want) in cases {
            let got: Vec<u32> = x[..6 * n]
                .chunks(n)
                .map(|row| aten_sum(row).to_bits())
                .collect();
            assert_eq!(got, want, "rows of {n}");
        }
    }
}
