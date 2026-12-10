//! Flat weights: the base model in the server's order, then the engram.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::path::Path;

use half::{bf16, f16};

use crate::model::SplitMix64;

/// How a stream stores each weight, little-endian.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Format {
    F32,
    Bf16,
    F16,
}

impl Format {
    pub fn width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
        }
    }

    fn decode(self, bytes: &[u8]) -> f32 {
        match self {
            Self::F32 => f32::from_le_bytes(bytes.try_into().expect("4 bytes")),
            Self::Bf16 => bf16::from_le_bytes(bytes.try_into().expect("2 bytes")).to_f32(),
            Self::F16 => f16::from_le_bytes(bytes.try_into().expect("2 bytes")).to_f32(),
        }
    }
}

/// `len` weights stored in `format`, read from `from`.
pub struct Stream {
    pub from: Box<dyn Read + Send>,
    pub format: Format,
    pub len: usize,
}

/// Where a new model's weights come from. It asks for them in the server's order.
pub enum Weights {
    Random(SplitMix64),
    /// One stream after the other.
    Streams(VecDeque<Stream>),
}

impl Weights {
    pub fn random(seed: u64) -> Self {
        Self::Random(SplitMix64::new(seed))
    }

    /// A file of fp32 values.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let bytes = file.metadata()?.len();
        if bytes % 4 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: not whole fp32 values", path.display()),
            ));
        }
        let len = usize::try_from(bytes / 4).map_err(io::Error::other)?;
        Ok(Self::Streams(VecDeque::from([Stream {
            from: Box::new(BufReader::new(file)),
            format: Format::F32,
            len,
        }])))
    }

    /// The next `len` weights; `init` draws each one of a random model.
    pub fn take(&mut self, len: usize, mut init: impl FnMut(&mut SplitMix64) -> f32) -> Vec<f32> {
        match self {
            Self::Random(rng) => (0..len).map(|_| init(rng)).collect(),
            Self::Streams(streams) => read(streams, len).expect("too few weights"),
        }
    }

    /// True when the streams hold nothing more.
    pub fn is_finished(&self) -> bool {
        match self {
            Self::Random(_) => true,
            Self::Streams(streams) => streams.iter().all(|stream| stream.len == 0),
        }
    }
}

fn read(streams: &mut VecDeque<Stream>, len: usize) -> io::Result<Vec<f32>> {
    let mut values = Vec::with_capacity(len);
    let mut buffer = vec![0; 1 << 20];
    while values.len() < len {
        let Some(stream) = streams.front_mut() else {
            return Err(io::ErrorKind::UnexpectedEof.into());
        };
        if stream.len == 0 {
            streams.pop_front();
            continue;
        }
        let width = stream.format.width();
        let count = (len - values.len())
            .min(stream.len)
            .min(buffer.len() / width);
        let bytes = &mut buffer[..count * width];
        stream.from.read_exact(bytes)?;
        values.extend(
            bytes
                .chunks_exact(width)
                .map(|value| stream.format.decode(value)),
        );
        stream.len -= count;
    }
    Ok(values)
}

pub fn write(to: &mut impl Write, values: &[f32]) -> io::Result<()> {
    let mut buffer = Vec::with_capacity(1 << 20);
    for part in values.chunks(1 << 18) {
        buffer.clear();
        buffer.extend(part.iter().flat_map(|value| value.to_le_bytes()));
        to.write_all(&buffer)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(bytes: Vec<u8>, format: Format) -> Stream {
        let len = bytes.len() / format.width();
        Stream {
            from: Box::new(io::Cursor::new(bytes)),
            format,
            len,
        }
    }

    #[test]
    fn reads_cross_streams() {
        let first = [1.5f32, -2.25, 3.0e-3];
        let second = [
            bf16::from_f32(0.5),
            bf16::from_f32(-7.0),
            bf16::MIN_POSITIVE_SUBNORMAL,
            bf16::NAN,
        ];
        let mut weights = Weights::Streams(VecDeque::from([
            stream(
                first.iter().flat_map(|value| value.to_le_bytes()).collect(),
                Format::F32,
            ),
            stream(Vec::new(), Format::F16),
            stream(
                second
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
                Format::Bf16,
            ),
        ]));
        let unused = |_: &mut SplitMix64| unreachable!("read from the streams");
        assert_eq!(weights.take(2, unused), [1.5, -2.25]);
        let across = weights.take(3, unused);
        assert_eq!(across, [3.0e-3, 0.5, -7.0]);
        assert!(!weights.is_finished());
        let last = weights.take(2, unused);
        assert_eq!(last[0].to_bits(), 1 << 16);
        assert_eq!(last[1].to_bits(), u32::from(bf16::NAN.to_bits()) << 16);
        assert!(weights.is_finished());
    }

    #[test]
    #[should_panic(expected = "too few weights")]
    fn short_streams_panic() {
        let mut weights = Weights::Streams(VecDeque::from([stream(vec![0; 8], Format::F32)]));
        weights.take(3, |_| unreachable!("read from the stream"));
    }
}
