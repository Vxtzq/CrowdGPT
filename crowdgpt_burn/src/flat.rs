//! Flat weight files: the base model in the server's order, then the engram,
//! as little-endian fp32.

use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::path::Path;

use crate::model::SplitMix64;

/// Where a new model's weights come from. It asks for them in the file's order.
pub enum Weights {
    Random(SplitMix64),
    File(BufReader<File>),
}

impl Weights {
    pub fn random(seed: u64) -> Self {
        Self::Random(SplitMix64::new(seed))
    }

    pub fn open(path: &Path) -> io::Result<Self> {
        Ok(Self::File(BufReader::new(File::open(path)?)))
    }

    /// The next `len` weights; `init` draws each one of a random model.
    pub fn take(&mut self, len: usize, mut init: impl FnMut(&mut SplitMix64) -> f32) -> Vec<f32> {
        match self {
            Self::Random(rng) => (0..len).map(|_| init(rng)).collect(),
            Self::File(file) => read(file, len).expect("the weights file is too short"),
        }
    }

    /// True when a file holds nothing more.
    pub fn is_finished(&mut self) -> io::Result<bool> {
        match self {
            Self::Random(_) => Ok(true),
            Self::File(file) => Ok(file.read(&mut [0])? == 0),
        }
    }
}

fn read(from: &mut impl Read, len: usize) -> io::Result<Vec<f32>> {
    let mut values = Vec::with_capacity(len);
    let mut buffer = vec![0; 1 << 20];
    while values.len() < len {
        let bytes = buffer.len().min((len - values.len()) * 4);
        from.read_exact(&mut buffer[..bytes])?;
        values.extend(buffer[..bytes].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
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
