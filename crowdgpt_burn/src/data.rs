//! The text a task trains on (client.py's `StreamingShardDataset` in a cohort): one slice of
//! a dataset chunk on Hugging Face, cut into windows of `tokens_per_sample` tokens and read
//! in an order every pool member derives from the cohort seed, so the members train on the
//! same text.

use std::error::Error;
use std::ops::Range;
use std::time::Duration;

use rand_mt::Mt;
use reqwest::header::{CONTENT_LENGTH, RANGE};

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub const HUB: &str = "https://huggingface.co";

/// Where a task's text comes from: its `datasetConfig` and cohort targets.
pub struct Source {
    pub token_format: TokenFormat,
    pub repo_id: String,
    pub chunk: u64,
    /// The server's slice size in bytes, `subChunkSize`.
    pub slice_bytes: u64,
    pub tokens_per_sample: usize,
    /// `crossCheck.targetSeed`.
    pub seed: u64,
    /// `crossCheck.targetLocalSteps` and `targetBatchSize`.
    pub steps: u64,
    pub batch: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TokenFormat {
    U16,
    U32,
}

impl TokenFormat {
    pub fn from_width(bytes: u64) -> Result<Self> {
        match bytes {
            2 => Ok(Self::U16),
            4 => Ok(Self::U32),
            _ => Err(format!("unsupported datasetConfig.tokenBytes: {bytes}").into()),
        }
    }

    fn width(self) -> u64 {
        match self {
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }

    pub fn decode(self, bytes: &[u8]) -> Result<Vec<u32>> {
        if !(bytes.len() as u64).is_multiple_of(self.width()) {
            return Err("truncated token in shard slice".into());
        }
        Ok(match self {
            Self::U16 => bytes
                .chunks_exact(2)
                .map(|pair| u32::from(u16::from_le_bytes([pair[0], pair[1]])))
                .collect(),
            Self::U32 => bytes
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
                .collect(),
        })
    }
}

const MIB: u64 = 1 << 20;
/// Most a slice holds; past it the reading order wraps into a fresh pass.
const MAX_SLICE: u64 = 64 * MIB;

/// The slice's bytes in a chunk of `chunk_bytes`: room for every window of the task, in
/// whole MiB, between the server's size and `MAX_SLICE`, and inside the chunk.
fn slice(source: &Source, chunk_bytes: u64) -> Range<u64> {
    let need = (source.steps
        * source.batch
        * source.tokens_per_sample as u64
        * source.token_format.width())
    .div_ceil(MIB)
        * MIB;
    let size = need
        .min(MAX_SLICE)
        .max(source.slice_bytes)
        .min(chunk_bytes)
        .max(1);
    let start = source.seed % (chunk_bytes / size).max(1) * size;
    start..(start + size).min(chunk_bytes)
}

/// Downloads the task's slice from `hub`.
pub async fn load(client: &reqwest::Client, hub: &str, source: &Source) -> Result<Windows> {
    let (url, chunk_bytes) = locate(client, hub, source).await?;
    let range = slice(source, chunk_bytes);
    let bytes = fetch(client, &url, range).await?;
    let tokens = source.token_format.decode(&bytes)?;
    Windows::new(tokens, source.tokens_per_sample, source.seed)
}

/// The chunk's address and size, under either of the names the dataset has used.
async fn locate(client: &reqwest::Client, hub: &str, source: &Source) -> Result<(String, u64)> {
    let mut last = String::new();
    for name in [
        format!("chunk_{:04}.bin", source.chunk),
        format!("chunk_{}.bin", source.chunk),
    ] {
        let url = format!(
            "{hub}/datasets/{}/resolve/main/chunks/{name}",
            source.repo_id
        );
        for _ in 0..2 {
            match client
                .head(&url)
                .timeout(Duration::from_secs(30))
                .send()
                .await
            {
                Ok(response) if response.status().is_success() => {
                    // The header, not `content_length()`, which is the (empty) body's for a HEAD.
                    let size = response
                        .headers()
                        .get(CONTENT_LENGTH)
                        .and_then(|size| size.to_str().ok()?.parse().ok());
                    match size {
                        Some(size) if size > 0 => return Ok((url, size)),
                        _ => last = format!("{url}: no size"),
                    }
                }
                Ok(response) => last = format!("{url}: HTTP {}", response.status()),
                Err(error) => {
                    last = format!("{url}: {error}");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            }
        }
    }
    Err(format!("no chunk {} ({last})", source.chunk).into())
}

/// The bytes in `range`. Network failures are retried after 2, 4, 8 and 16 s; an HTTP error
/// is final.
async fn fetch(client: &reqwest::Client, url: &str, range: Range<u64>) -> Result<Vec<u8>> {
    let header = format!("bytes={}-{}", range.start, range.end - 1);
    let mut attempt = 0;
    let bytes = loop {
        let response = client
            .get(url)
            .header(RANGE, &header)
            .send()
            .await
            .and_then(|r| r.error_for_status());
        match response {
            Ok(response) => match response.bytes().await {
                Ok(bytes) => break bytes,
                Err(error) if attempt == 4 => return Err(error.into()),
                Err(_) => {}
            },
            Err(error) if error.is_status() || attempt == 4 => return Err(error.into()),
            Err(_) => {}
        }
        attempt += 1;
        tokio::time::sleep(Duration::from_secs(1 << attempt)).await;
    };
    if bytes.len() as u64 != range.end - range.start {
        return Err(format!("{url}: {} bytes for {header}", bytes.len()).into());
    }
    Ok(bytes.into())
}

/// A slice's windows, in the cohort's reading order.
pub struct Windows {
    tokens: Vec<u32>,
    width: usize,
    count: usize,
    key: u32,
    /// A pass over the windows, and its order.
    order: Option<(u64, Vec<u32>)>,
}

impl Windows {
    pub fn new(tokens: Vec<u32>, width: usize, seed: u64) -> Result<Self> {
        if width < 2 {
            return Err("a window must contain at least two tokens".into());
        }
        let count = tokens.len() / width;
        if count == 0 || u32::try_from(count).is_err() {
            return Err(format!(
                "{} tokens can't be cut into windows of {width}",
                tokens.len()
            )
            .into());
        }
        Ok(Self {
            tokens,
            width,
            count,
            key: seed as u32,
            order: None,
        })
    }

    pub fn len(&self) -> usize {
        self.count
    }

    /// Micro-step `step`'s inputs and targets: the next `batch` windows of the order, each
    /// giving its tokens but the last as inputs and but the first as targets.
    pub fn batch(&mut self, step: u64, batch: usize) -> (Vec<i64>, Vec<i64>) {
        let mut inputs = Vec::with_capacity(batch * (self.width - 1));
        let mut targets = Vec::with_capacity(batch * (self.width - 1));
        for position in step * batch as u64..(step + 1) * batch as u64 {
            let (pass, at) = (
                position / self.count as u64,
                (position % self.count as u64) as usize,
            );
            if self
                .order
                .as_ref()
                .is_none_or(|(current, _)| *current != pass)
            {
                self.order = Some((pass, permutation([self.key, pass as u32], self.count)));
            }
            let start =
                self.order.as_ref().expect("an order for this pass").1[at] as usize * self.width;
            let window = &self.tokens[start..start + self.width];
            inputs.extend(
                window[..self.width - 1]
                    .iter()
                    .map(|&token| i64::from(token)),
            );
            targets.extend(window[1..].iter().map(|&token| i64::from(token)));
        }
        (inputs, targets)
    }
}

/// numpy's `RandomState(key).permutation(n)`: Fisher-Yates from the end, each swap drawn by
/// masked rejection (`random_interval`).
fn permutation(key: [u32; 2], n: usize) -> Vec<u32> {
    let mut mt = Mt::new_with_key(key);
    let mut order: Vec<u32> = (0..n as u32).collect();
    for i in (1..n).rev() {
        let max = i as u32;
        let mask = u32::MAX >> max.leading_zeros();
        let j = loop {
            let draw = mt.next_u32() & mask;
            if draw <= max {
                break draw;
            }
        };
        order.swap(i, j as usize);
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(
        slice_bytes: u64,
        tokens_per_sample: usize,
        seed: u64,
        steps: u64,
        batch: u64,
    ) -> Source {
        Source {
            token_format: TokenFormat::U32,
            repo_id: String::new(),
            chunk: 3,
            slice_bytes,
            tokens_per_sample,
            seed,
            steps,
            batch,
        }
    }

    #[test]
    fn token_width_controls_both_range_and_decoding() {
        let mut s = source(MIB, 4097, 0, 301, 2);
        assert_eq!(slice(&s, 400_000_000), 0..10 * MIB);
        s.token_format = TokenFormat::from_width(2).unwrap();
        assert_eq!(slice(&s, 400_000_000), 0..5 * MIB);
        assert_eq!(
            s.token_format
                .decode(&[0, 0, 0x34, 0x12, 255, 255])
                .unwrap(),
            vec![0, 4660, 65535]
        );
        assert_eq!(
            TokenFormat::U32.decode(&[0x34, 0x12, 1, 0]).unwrap(),
            vec![70196]
        );
        assert!(TokenFormat::from_width(3).is_err());
        assert!(s.token_format.decode(&[0, 1, 2]).is_err());
    }

    /// Expected from numpy's `RandomState(key).permutation(n)`.
    #[test]
    fn permutations_match_numpy() {
        assert_eq!(permutation([0, 0], 10), [3, 7, 6, 4, 1, 0, 2, 8, 5, 9]);
        assert_eq!(
            permutation([u32::MAX, 3], 17),
            [12, 6, 15, 10, 9, 5, 11, 2, 16, 4, 1, 7, 8, 14, 0, 3, 13]
        );
        let order = permutation([123_456_789, 0], 8188);
        assert_eq!(order[..8], [5918, 2800, 6669, 3393, 2099, 7282, 1249, 3818]);
        assert_eq!(
            order[8180..],
            [7792, 974, 7157, 5458, 2079, 6042, 6045, 815]
        );
        let weighted: u64 = order
            .iter()
            .enumerate()
            .map(|(i, &window)| i as u64 * u64::from(window))
            .sum();
        assert_eq!(weighted, 136_964_179_331);
    }

    /// Expected from client.py's `cohort_slice_bytes` and the offset `StreamingShardDataset` reads at.
    #[test]
    fn slices_match_client() {
        let sizes = [
            ((10 * MIB, 400 * MIB, 2049, 500, 2), 10 * MIB),
            ((10 * MIB, 400 * MIB, 2049, 566, 2), 10 * MIB),
            ((10 * MIB, 400 * MIB, 2049, 1000, 2), 16 * MIB),
            ((10 * MIB, 400 * MIB, 2049, 5000, 2), 64 * MIB),
            ((10 * MIB, 30 * MIB, 2049, 5000, 2), 30 * MIB),
            ((10 * MIB, 3 * MIB, 2049, 10, 2), 3 * MIB),
            ((10 * MIB, 400 * MIB, 2049, 0, 0), 10 * MIB),
        ];
        for ((slice_bytes, chunk_bytes, width, steps, batch), want) in sizes {
            let range = slice(&source(slice_bytes, width, 0, steps, batch), chunk_bytes);
            assert_eq!(
                range.end - range.start,
                want,
                "{steps} steps of {batch} in {chunk_bytes}"
            );
        }
        let starts = [
            ((5 * MIB, MIB, 2049, 123_456_789, 10, 2), 4 * MIB..5 * MIB),
            (
                (70 * MIB + 12, 10 * MIB, 2049, 7, 1500, 2),
                24 * MIB..48 * MIB,
            ),
            ((30 * MIB, 10 * MIB, 2049, 5, 5000, 2), 0..30 * MIB),
            ((3 * MIB, MIB, 65, (1 << 31) - 1, 100, 4), MIB..2 * MIB),
        ];
        for ((chunk_bytes, slice_bytes, width, seed, steps, batch), want) in starts {
            assert_eq!(
                slice(&source(slice_bytes, width, seed, steps, batch), chunk_bytes),
                want
            );
        }
    }

    /// A fake chunk, the same in the Python that made the expected values.
    fn fake_tokens(range: Range<u64>) -> Vec<u32> {
        (range.start / 4..range.end / 4)
            .map(|i| ((i * 2_654_435_761 + 12_345) % 151_669) as u32)
            .collect()
    }

    /// Expected from client.py's `StreamingShardDataset` on the same fake chunk: windows of
    /// steps 0, 1, 63, 64 and 200 at batch 2 (step 63 ends the first pass of 127 windows),
    /// then step 64's batch.
    #[test]
    fn batches_match_client() {
        let source = source(MIB, 2049, 123_456_789, 10, 2);
        let mut windows =
            Windows::new(fake_tokens(slice(&source, 3 * MIB)), 2049, source.seed).unwrap();
        assert_eq!(windows.len(), 127);
        let picks = [
            (0, [61, 5]),
            (1, [120, 2]),
            (63, [47, 1]),
            (64, [44, 60]),
            (200, [98, 34]),
        ];
        for (step, want) in picks {
            let (inputs, _) = windows.batch(step, 2);
            let starts: Vec<u32> = inputs.chunks(2048).map(|row| row[0] as u32).collect();
            let want: Vec<u32> = want
                .iter()
                .map(|&window| windows.tokens[window * 2049])
                .collect();
            assert_eq!(starts, want, "step {step}");
        }
        let (inputs, targets) = windows.batch(64, 2);
        let ends = |rows: &[i64]| -> Vec<Vec<i64>> {
            rows.chunks(2048)
                .map(|row| row[..3].iter().chain(&row[2045..]).copied().collect())
                .collect()
        };
        let want = [
            [54465, 131_057, 55980, 11028, 87620, 12543],
            [14629, 91221, 16144, 122_861, 47784, 124_376],
        ];
        assert_eq!(ends(&inputs), want);
        let want = [
            [131_057, 55980, 132_572, 87620, 12543, 89135],
            [91221, 16144, 92736, 47784, 124_376, 49299],
        ];
        assert_eq!(ends(&targets), want);
    }
}
