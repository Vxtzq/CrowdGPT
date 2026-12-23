//! Streaming shard dataset for CrowdGPT training rounds.
//!
//! Mirrors `StreamingShardDataset` in the official `client.py`: chunk discovery on
//! Hugging Face, range-sliced sub-chunks of uint32 tokens, background prefetching,
//! and the seed-ordered window reading used by cross-checked cohorts.

use anyhow::{Result, anyhow, bail};
use serde_json::Value;
use std::sync::mpsc;
use std::time::Duration;

use crate::http::{HttpClient, HttpResponse};

pub const COHORT_MAX_SLICE: usize = 64 * 1024 * 1024;

fn parse_content_length(h: &HttpResponse) -> u64 {
    h.header("content-length")
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

pub struct StreamingShardDataset {
    pub repo_id: String,
    pub ci: u64,
    pub sub_size: usize,
    pub tps: usize,
    pub token_bytes: usize,
    auth_token: Option<String>,
    pub slot: u32,
    pub cohort_mode: bool,
    fmt: String,
    pub chunk_size: u64,
    pub off: u64,
    data: Vec<u32>,
    pub n: usize,
    pub steps_used: usize,
    pos: usize,
    perm: Option<(u64, Vec<u32>)>,
    prefetch_rx: Option<mpsc::Receiver<(u64, Vec<u8>)>>,
    http: HttpClient,
}

impl StreamingShardDataset {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        repo_id: &str,
        ci: u64,
        ss: usize,
        tps: usize,
        slot: u32,
        auth_token: Option<String>,
        cohort_mode: bool,
        steps: u64,
        bs: u64,
        token_bytes: usize,
    ) -> Result<Self> {
        if tps < 2 {
            bail!("tokensPerSample must be >= 2, got {tps}");
        }
        let token_bytes = if token_bytes == 2 { 2 } else { 4 };
        let http = HttpClient::new();
        let mut fmt = "chunk_{:04d}.bin".to_string();
        let chunk_size = Self::discover(&http, repo_id, ci, &mut fmt)?;
        let mut sub_size = ss.max(1);
        if cohort_mode {
            sub_size =
                Self::cohort_slice_bytes(ss as u64, chunk_size, tps as u64, steps, bs, token_bytes)
                    as usize;
        }
        let n_slices = (chunk_size / sub_size as u64).max(1);
        let off = (slot as u64 % n_slices) * sub_size as u64;
        let mut ds = Self {
            repo_id: repo_id.to_string(),
            ci,
            sub_size,
            tps,
            token_bytes,
            auth_token,
            slot,
            cohort_mode,
            fmt,
            chunk_size,
            off,
            data: Vec::new(),
            n: 0,
            steps_used: 0,
            pos: 0,
            perm: None,
            prefetch_rx: None,
            http,
        };
        ds.load(off)?;
        ds.prefetch(off + sub_size as u64);
        Ok(ds)
    }

    /// Bytes for a cohort slice: `steps x bs` windows of `tps` uint32 tokens,
    /// rounded up to a whole MiB, clamped between the server's slice, 64 MiB,
    /// and the chunk size. Every input comes from the task metadata so every
    /// cohort member computes the same slice.
    pub fn cohort_slice_bytes(
        ss: u64,
        chunk: u64,
        tps: u64,
        steps: u64,
        bs: u64,
        token_bytes: usize,
    ) -> u64 {
        let mib = 1024u64 * 1024;
        let tb = if token_bytes == 2 { 2u64 } else { 4u64 };
        let raw = steps
            .saturating_mul(bs)
            .saturating_mul(tps)
            .saturating_mul(tb);
        let need = raw.div_ceil(mib).saturating_mul(mib);
        chunk.min(ss.max(need.min(COHORT_MAX_SLICE as u64))).max(1)
    }

    fn url_for(&self, fmt: &str) -> String {
        format!(
            "https://huggingface.co/datasets/{}/resolve/main/chunks/{}",
            self.repo_id,
            fmt.replace("{:04d}", &format!("{:04}", self.ci))
                .replace("{:d}", &self.ci.to_string())
        )
    }

    fn url_with_index(repo_id: &str, fmt: &str, idx: u64) -> String {
        let name = fmt
            .replace("{:04d}", &format!("{:04}", idx))
            .replace("{:d}", &idx.to_string());
        format!("https://huggingface.co/datasets/{repo_id}/resolve/main/chunks/{name}")
    }

    fn discover(http: &HttpClient, repo_id: &str, idx: u64, fmt: &mut String) -> Result<u64> {
        let mut last = "no response".to_string();
        for candidate in ["chunk_{:04d}.bin", "chunk_{:d}.bin"] {
            let url = Self::url_with_index(repo_id, candidate, idx);
            for _ in 0..2 {
                match http.head(&url, &[], Some(Duration::from_secs(30))) {
                    Ok(r) if r.status == 200 => {
                        let sz = parse_content_length(&r);
                        if sz > 0 {
                            *fmt = candidate.to_string();
                            return Ok(sz);
                        }
                        last = format!("{url}: empty content-length");
                    }
                    Ok(r) => {
                        last = format!("{url}: HTTP {}", r.status);
                    }
                    Err(e) => {
                        last = format!("{url}: {e}");
                        std::thread::sleep(Duration::from_secs(1));
                    }
                }
            }
        }
        bail!("No chunk {idx} ({last})")
    }

    fn slice(&self, off: u64) -> Result<Vec<u8>> {
        let end = (off + self.sub_size as u64)
            .min(self.chunk_size)
            .saturating_sub(1);
        let url = self.url_for(&self.fmt);
        let headers = vec![("Range".to_string(), format!("bytes={off}-{end}"))];
        let mut last_err: Option<anyhow::Error> = None;
        for attempt in 0..5 {
            match self
                .http
                .get(&url, &headers, Some(Duration::from_secs(120)))
            {
                Ok(r) if (200..300).contains(&r.status) => return Ok(r.body),
                Ok(r) => {
                    return Err(anyhow!(
                        "data slice HTTP {} for {}: {}",
                        r.status,
                        url,
                        r.detail()
                    ));
                }
                Err(e) => {
                    last_err = Some(e);
                    if attempt < 4 {
                        std::thread::sleep(Duration::from_secs(1u64 << (attempt + 1)));
                    }
                }
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow!("data slice failed: {url}")))
    }

    fn set_raw(&mut self, raw: Vec<u8>) -> Result<()> {
        let tb = self.token_bytes;
        let usable = (raw.len() / tb) * tb;
        let raw = &raw[..usable];
        let mut tk = Vec::with_capacity(usable / tb);
        if tb == 2 {
            for c in raw.chunks_exact(2) {
                tk.push(u16::from_le_bytes(c.try_into().unwrap()) as u32);
            }
        } else {
            for c in raw.chunks_exact(4) {
                tk.push(u32::from_le_bytes(c.try_into().unwrap()));
            }
        }
        self.n = tk.len() / self.tps;
        self.data = tk;
        self.steps_used = 0;
        self.perm = None;
        Ok(())
    }

    fn load(&mut self, off: u64) -> Result<()> {
        let raw = self.slice(off)?;
        self.set_raw(raw)?;
        self.off = off;
        Ok(())
    }

    fn prefetch(&mut self, off: u64) {
        if off >= self.chunk_size || self.cohort_mode {
            return;
        }
        let url = self.url_for(&self.fmt);
        let end = (off + self.sub_size as u64)
            .min(self.chunk_size)
            .saturating_sub(1);
        let (tx, rx) = mpsc::channel();
        self.prefetch_rx = Some(rx);
        std::thread::spawn(move || {
            let http = HttpClient::new();
            let headers = vec![("Range".to_string(), format!("bytes={off}-{end}"))];
            for attempt in 0..5 {
                match http.get(&url, &headers, Some(Duration::from_secs(120))) {
                    Ok(r) if (200..300).contains(&r.status) => {
                        let _ = tx.send((off, r.body));
                        return;
                    }
                    Ok(_) => return,
                    Err(_) => {
                        if attempt < 4 {
                            std::thread::sleep(Duration::from_secs(1u64 << (attempt + 1)));
                        }
                    }
                }
            }
        });
    }

    pub fn needs_new_subchunk(&self, bs: usize) -> bool {
        if self.n == 0 {
            return true;
        }
        if self.cohort_mode {
            return false;
        }
        let cover = (self.n / bs.max(1)).max(1);
        self.steps_used >= cover
    }

    /// Advance to the next sub-chunk of this chunk, or wrap to the start of a
    /// (possibly refreshed) chunk when the end of the file is reached.
    pub fn advance(
        &mut self,
        srv: Option<&str>,
        fmt: &str,
        hw_headers: &[(String, String)],
    ) -> Result<bool> {
        let no = self.off + self.sub_size as u64;
        if no < self.chunk_size {
            let got = match self.prefetch_rx.take() {
                Some(rx) => rx
                    .recv_timeout(Duration::from_secs(120))
                    .ok()
                    .filter(|(off, _)| *off == no),
                None => None,
            };
            if let Some((_, raw)) = got {
                self.off = no;
                self.set_raw(raw)?;
            } else {
                self.load(no)?;
            }
            self.prefetch(no + self.sub_size as u64);
            return Ok(true);
        }
        let _ = self.req_chunk_refresh(srv, fmt, hw_headers);
        self.chunk_size = Self::discover(&self.http, &self.repo_id, self.ci, &mut self.fmt)?;
        self.off = 0;
        self.load(0)?;
        self.prefetch(self.sub_size as u64);
        Ok(true)
    }

    fn req_chunk_refresh(
        &mut self,
        srv: Option<&str>,
        fmt: &str,
        hw_headers: &[(String, String)],
    ) -> bool {
        let Some(srv) = srv else { return false };
        if self.cohort_mode {
            return false;
        }
        let base = srv.trim_end_matches('/');
        let url = format!("{base}/fl/task?format={fmt}&skip_weights=true");
        let mut headers = hw_headers.to_vec();
        if let Some(tok) = &self.auth_token {
            headers.push(("Authorization".to_string(), format!("Bearer {tok}")));
        }
        let r = match self.http.get(&url, &headers, Some(Duration::from_secs(30))) {
            Ok(r) => r,
            Err(_) => return false,
        };
        if r.status != 200 {
            return false;
        }
        let ct = r.header("content-type").unwrap_or("").to_ascii_lowercase();
        let md: Value = if ct.contains("json") {
            match r.json() {
                Some(v) => v,
                None => return false,
            }
        } else {
            let raw = &r.body;
            if raw.len() < 4 {
                return false;
            }
            let ml = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
            if raw.len() < 4 + ml {
                return false;
            }
            match serde_json::from_slice::<Value>(&raw[4..4 + ml]) {
                Ok(v) => v,
                Err(_) => return false,
            }
        };
        let ni = md
            .get("datasetConfig")
            .and_then(|d| d.get("chunkIdx"))
            .and_then(|v| v.as_u64())
            .unwrap_or(self.ci);
        if ni != self.ci {
            self.ci = ni;
            return true;
        }
        false
    }

    fn cohort_windows(&mut self, pos: usize, bs: usize) -> Result<Vec<usize>> {
        if self.n == 0 {
            bail!("cohort dataset has no windows");
        }
        let mut out = Vec::with_capacity(bs);
        for i in 0..bs {
            let idx = pos + i;
            let ep = (idx / self.n) as u32;
            let j = idx % self.n;
            let need_new = match &self.perm {
                Some((cur, _)) => *cur != ep as u64,
                None => true,
            };
            if need_new {
                let perm = crate::rng::cohort_permutation(self.slot, ep, self.n);
                self.perm = Some((ep as u64, perm));
            }
            out.push(self.perm.as_ref().unwrap().1[j] as usize);
        }
        Ok(out)
    }

    /// Return `bs` training windows as `(inputs, targets)`.
    ///
    /// Outside a cohort the windows are drawn at random from `seed`. In a
    /// cohort `seed` is unused: micro-step `step` reads entries
    /// `step*bs .. step*bs+bs` of the cohort's seeded reading order, so members
    /// read identical batches.
    pub fn get_batch(
        &mut self,
        bs: usize,
        seed: Option<u64>,
        step: Option<usize>,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        if self.data.is_empty() || self.n == 0 {
            let _ = self.advance(None, "bf16", &[])?;
        }
        if self.n == 0 {
            bail!("dataset slice has no complete windows");
        }
        self.steps_used += 1;
        let starts: Vec<usize> = if self.cohort_mode {
            let p = match step {
                Some(s) => s * bs,
                None => self.pos,
            };
            self.pos = p + bs;
            self.cohort_windows(p, bs)?
        } else {
            let sd = seed.unwrap_or(1) as u32;
            let mut rng = crate::rng::Mt19937::from_seed(sd);
            let mut v = Vec::with_capacity(bs);
            for _ in 0..bs {
                let w = if self.n <= 1 {
                    0
                } else {
                    rng.interval((self.n - 1) as u32) as usize
                };
                v.push(w);
            }
            v
        };
        let tps = self.tps;
        let mut x = Vec::with_capacity(bs * (tps - 1));
        let mut y = Vec::with_capacity(bs * (tps - 1));
        for s in starts {
            let start = s * tps;
            if start + tps > self.data.len() {
                bail!(
                    "window {} out of range: start {} + tps {} > {}",
                    s,
                    start,
                    tps,
                    self.data.len()
                );
            }
            for k in 0..tps - 1 {
                x.push(self.data[start + k] as i32);
                y.push(self.data[start + k + 1] as i32);
            }
        }
        Ok((x, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cohort_slice_matches_reference() {
        let mib = 1024 * 1024u64;
        assert_eq!(
            StreamingShardDataset::cohort_slice_bytes(10 * mib, 353_000_000, 2049, 566, 2, 4),
            10 * mib
        );
        // 1000 steps x bs 4 x 2049 x 4 bytes = ~32.8 MB -> rounded to 32 MiB
        let s = StreamingShardDataset::cohort_slice_bytes(10 * mib, 353_000_000, 2049, 1000, 4, 4);
        assert_eq!(s, 32 * mib);
        assert_eq!(
            StreamingShardDataset::cohort_slice_bytes(10 * mib, 353_000_000, 2049, 200_000, 8, 4),
            COHORT_MAX_SLICE as u64
        );
        assert_eq!(
            StreamingShardDataset::cohort_slice_bytes(10 * mib, 5 * mib, 2049, 100_000, 8, 4),
            5 * mib
        );
        // v1.7 uint16 tokens halve the byte need.
        assert_eq!(
            StreamingShardDataset::cohort_slice_bytes(10 * mib, 353_000_000, 4097, 144, 2, 2),
            10 * mib
        );
    }
}
