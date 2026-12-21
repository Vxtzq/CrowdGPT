//! Protected control tensors for the negotiated v17-fp32-1 protocol.
use crate::spk2;
use sha2::{Digest, Sha256};
use std::path::Path;

pub const TAG: &str = "v17-fp32-1";
pub const BASE: usize = 661_049_233;
const CONTROLS: usize = 151_441;
const LAYOUT: &str = "4c422274e2b2d4f754664c1a5d03599ed083872ca3251a007f655e26cd8095ab";
const BLOCK_BYTES: usize = 94_836_356;

// Consume complete tensors in the same order as Python's core_named_parameters.
pub struct Writer {
    offset: usize,
    lengths: std::vec::IntoIter<usize>,
    compact: spk2::Writer,
    block: Vec<u8>,
}

impl Writer {
    pub fn new(lengths: &[usize]) -> Result<Self, String> {
        let mut spans = Vec::new();
        let mut pos = 0_usize;
        if lengths.len() != 285 {
            return Err("unexpected v1.7 tensor count".into());
        }
        for &n in lengths {
            if n == 0 || n > BASE - pos {
                return Err("invalid v1.7 tensor size".into());
            }
            if n <= 6144 {
                spans.extend((pos as u32).to_le_bytes());
                spans.extend((n as u32).to_le_bytes());
            }
            pos += n;
        }
        let hash: String = Sha256::digest(&spans)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if pos != BASE || hash != LAYOUT {
            return Err("unexpected v1.7 control layout".into());
        }
        let mut block = Vec::with_capacity(BLOCK_BYTES);
        block.extend(b"SPK3");
        block.extend(1.0_f32.to_le_bytes());
        block.extend(spans);
        Ok(Self {
            offset: 0,
            lengths: lengths.to_vec().into_iter(),
            compact: spk2::Writer::new(BASE - CONTROLS, 1. / 16.),
            block,
        })
    }
    pub fn feed(&mut self, delta: &[f32]) -> Result<(), String> {
        if self.lengths.as_slice().first() != Some(&delta.len())
            || delta.iter().any(|d| !d.is_finite())
        {
            return Err("wrong tensor length or non-finite delta".into());
        }
        self.lengths.next();
        self.offset += delta.len();
        if delta.len() <= 6144 {
            self.block
                .extend(delta.iter().flat_map(|x| x.to_le_bytes()));
        } else {
            self.compact.feed(delta);
        }
        Ok(())
    }
    pub fn finish(mut self) -> Result<(Vec<u8>, usize), String> {
        if self.offset != BASE || self.lengths.len() != 0 {
            return Err("incomplete v1.7 update".into());
        }
        let (compact, count) = self.compact.finish();
        self.block.extend(compact);
        if self.block.len() != BLOCK_BYTES {
            return Err("invalid SPK3 length".into());
        }
        Ok((self.block, count + CONTROLS))
    }
}

pub fn write_test_vector(lengths: &[usize], path: &Path) -> crate::data::Result<()> {
    use std::io::Write;
    let mut writer = Writer::new(lengths)?;
    for (index, &n) in lengths.iter().enumerate() {
        let value = if n <= 6144 {
            (index + 1) as f32 * 1.0e-9
        } else {
            1. / 4096.
        };
        writer.feed(&vec![value; n])?;
    }
    let (block, count) = writer.finish()?;
    std::fs::File::create_new(path)?.write_all(&block)?;
    println!("SPK3 {} bytes, {} entries", block.len(), count);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refuses_wrong_layout() {
        assert!(Writer::new(&[]).is_err());
        assert!(Writer::new(&[1; 285]).is_err());
        assert!(Writer::new(&[usize::MAX; 285]).is_err());
    }
}
