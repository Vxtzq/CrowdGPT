//! The weights a task starts from: the files its `weights` names on Hugging Face, or the
//! coordinator's payload. Hugging Face files go in the cache client.py keeps when installed,
//! named as it names them, so the two clients share one copy.

use std::cmp::Reverse;
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, TryLockError};
use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use reqwest::header::{CONTENT_LENGTH, HeaderMap, RANGE};
use reqwest::redirect::Policy;
use reqwest::{Client, StatusCode};
use safetensors::Dtype;
use safetensors::tensor::Metadata;
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncWriteExt, BufWriter};

use crate::data::Result;
use crate::flat::{Format, Stream, Weights};
use crate::model::ModelConfig;
use crate::net;
use crate::view::{self, Overlay, Status};

/// The repo of the files a task's `weights` names without an address.
const MODEL_REPO: &str = "Vxtzq/Crowd-v1.6";
const KEEP_PER_ROLE: usize = 1;
const MAX_CACHE: u64 = 6 << 30;
/// Age at which an unfinished download is dropped.
const STALE_PART: Duration = Duration::from_secs(60 * 60);
/// What a cached file must exceed when its size is unknown.
const MIN_UNSIZED: u64 = 10_000_000;
const RETRY_WAIT: Duration = Duration::from_secs(if cfg!(test) { 0 } else { 5 });

#[derive(Clone, Copy)]
enum Role {
    Model,
    Engram,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Engram => "engram",
        }
    }

    fn file(self) -> &'static str {
        match self {
            Self::Model => "model_bf16.safetensors",
            Self::Engram => "engram_bf16.safetensors",
        }
    }
}

/// The files a model of `config` reads, with the weights each holds.
fn roles(config: &ModelConfig) -> impl Iterator<Item = (Role, usize)> {
    [
        (Role::Model, config.base_numel()),
        (Role::Engram, config.engram_numel()),
    ]
    .into_iter()
    .filter(|&(_, len)| len > 0)
}

/// The weights a task starts from. The model is built from them and its delta is taken
/// against them, so they are read more than once.
pub enum Start {
    /// Safetensors files, each with the weights it holds.
    Files(Vec<(PathBuf, usize)>),
    /// The coordinator's payload, whose bf16 weights start at `at`.
    Payload {
        bytes: Arc<Vec<u8>>,
        at: usize,
        len: usize,
    },
}

impl Start {
    pub fn weights(&self) -> Result<Weights> {
        let streams = match self {
            Self::Files(files) => files
                .iter()
                .map(|(path, len)| tensor(path, *len))
                .collect::<Result<_>>()?,
            Self::Payload { bytes, at, len } => {
                let mut from = Cursor::new(Shared(bytes.clone()));
                from.set_position(*at as u64);
                VecDeque::from([Stream {
                    from: Box::new(from),
                    format: Format::Bf16,
                    len: *len,
                }])
            }
        };
        Ok(Weights::Streams(streams))
    }
}

struct Shared(Arc<Vec<u8>>);

impl AsRef<[u8]> for Shared {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

/// Splits the coordinator's task payload: a little-endian u32 length, that many bytes of
/// metadata JSON, then the base model's and the engram's weights as bf16.
pub fn from_payload(payload: Vec<u8>, config: &ModelConfig) -> Result<(Value, Start)> {
    let length = payload
        .get(..4)
        .ok_or("task payload without its metadata length")?;
    let at = 4 + u32::from_le_bytes(length.try_into()?) as usize;
    let metadata = serde_json::from_slice(
        payload
            .get(4..at)
            .ok_or("task payload with truncated metadata")?,
    )?;
    let len = config.base_numel() + config.engram_numel();
    if payload.len() - at < len * 2 {
        return Err(format!(
            "incomplete task payload: {} weight bytes, expected {}",
            payload.len() - at,
            len * 2
        )
        .into());
    }
    Ok((
        metadata,
        Start::Payload {
            bytes: Arc::new(payload),
            at,
            len,
        },
    ))
}

/// The weights of a safetensors file: its tensor `weights` or `flat`, or its only one.
fn tensor(path: &Path, len: usize) -> Result<Stream> {
    let fail = |what: String| format!("{}: {what}", path.display());
    let mut file = BufReader::new(File::open(path)?);
    let mut header = [0; 8];
    file.read_exact(&mut header)?;
    let header = u64::from_le_bytes(header);
    if header > 100_000_000 {
        return Err(fail(format!("a header of {header} bytes")).into());
    }
    let mut metadata = vec![0; header as usize];
    file.read_exact(&mut metadata)?;
    let metadata: Metadata = serde_json::from_slice(&metadata)?;
    let file_len = file.get_ref().metadata()?.len();
    if file_len != 8 + header + metadata.data_len() as u64 {
        return Err(fail(format!(
            "{file_len} bytes, but its header describes {}",
            metadata.data_len()
        ))
        .into());
    }
    let tensors = metadata.tensors();
    let info = match (
        metadata.info("weights").or(metadata.info("flat")),
        tensors.len(),
    ) {
        (Some(info), _) => info,
        (None, 1) => tensors.into_values().next().expect("one tensor"),
        (None, count) => {
            return Err(fail(format!("which of {count} tensors holds the weights?")).into());
        }
    };
    let format = match info.dtype {
        Dtype::F32 => Format::F32,
        Dtype::BF16 => Format::Bf16,
        Dtype::F16 => Format::F16,
        dtype => return Err(fail(format!("weights of type {dtype}")).into()),
    };
    let numel = info.shape.iter().product::<usize>();
    if numel != len {
        return Err(fail(format!("{numel} weights, expected {len}")).into());
    }
    let (start, end) = info.data_offsets;
    file.seek(SeekFrom::Start(8 + header + start as u64))?;
    Ok(Stream {
        from: Box::new(file.take((end - start) as u64)),
        format,
        len,
    })
}

/// client.py's `CHECKPOINT_DIR`, where its installer puts it.
pub fn checkpoint_dir() -> Option<PathBuf> {
    // iPadOS and iOS: the app's own Application Support, inside its sandbox.
    if cfg!(target_os = "ios") {
        return Some(
            dirs::home_dir()?
                .join("Library")
                .join("Application Support")
                .join("CrowdGPT")
                .join("checkpoints"),
        );
    }
    let app = if cfg!(any(target_os = "macos", windows)) {
        "CrowdGPT"
    } else {
        "crowdgpt"
    };
    Some(dirs::data_local_dir()?.join(app).join("checkpoints"))
}

/// The folder of cached files.
pub fn cache_dir() -> Option<PathBuf> {
    Some(checkpoint_dir()?.join("hf_weights").join("blobs"))
}

/// The task's weights from Hugging Face, as its `weights` names them: cached files when they
/// are current, else downloaded into `cache` and checked against their SHA-256.
pub async fn from_hf(
    client: &Client,
    cache: &Path,
    task: &Value,
    config: &ModelConfig,
) -> Result<Start> {
    let hf = &task["weights"];
    if hf["source"] != "huggingface" {
        return Err("the task names no weights on Hugging Face".into());
    }
    let revision = hf["revision"]
        .as_str()
        .filter(|revision| !revision.is_empty())
        .unwrap_or("main");
    let direct = net::builder().redirect(Policy::none()).build()?;
    fs::create_dir_all(cache)?;
    let (mut files, mut hits, mut overlay) = (Vec::new(), 0, None);
    for (role, len) in roles(config) {
        let info = &hf["files"][role.name()];
        let url = info["url"]
            .as_str()
            .map_or_else(|| resolve_url(revision, role), str::to_owned);
        let (id, head_size) = identity(&direct, &url).await;
        let positive = |size: &u64| *size > 0;
        let size = match info["size"]
            .as_u64()
            .filter(positive)
            .or(head_size.filter(positive))
        {
            Some(size) => Some(size),
            None => content_length(client, &url).await,
        };
        let path = cache.join(blob_name(role, id.as_deref(), size, revision));
        if is_cached(&path, size) {
            hits += 1;
            log::info!(
                "{} unchanged on Hugging Face: using the cached copy",
                role.file()
            );
        } else {
            if overlay.is_none() {
                view::status(Status::Downloading);
                overlay = Some(view::show(Overlay::DownloadWeights));
            }
            log::info!("Downloading {} from Hugging Face...", role.file());
            download(client, &url, &path, size, true).await?;
            if let Some(want) = info["sha256"].as_str().filter(|want| !want.is_empty()) {
                let got = tokio::task::spawn_blocking({
                    let path = path.clone();
                    move || sha256(&path)
                })
                .await??;
                if got != want.to_lowercase() {
                    fs::remove_file(&path).ok();
                    return Err(format!(
                        "{} SHA-256 mismatch: expected {want}, got {got}",
                        role.file()
                    )
                    .into());
                }
            }
        }
        // The newest file of a role is the one pruning keeps.
        File::options()
            .write(true)
            .open(&path)
            .and_then(|file| file.set_modified(SystemTime::now()))
            .ok();
        files.push((path, len));
    }
    log::info!("Weight cache: {hits}/{} hit", files.len());
    let start = Start::Files(files);
    start.weights()?;
    remove_parts(cache);
    prune(cache);
    Ok(start)
}

/// Downloads the model repo's newest files into `cache`, so that a task whose weights are on
/// Hugging Face finds them there. It asks the coordinator nothing, so it takes no pool place.
pub async fn prefetch(client: &Client, cache: &Path, config: &ModelConfig) -> Result<()> {
    let url = format!("https://huggingface.co/api/models/{MODEL_REPO}");
    let response = client
        .get(url)
        .timeout(Duration::from_secs(15))
        .send()
        .await?
        .error_for_status()?;
    let repo: Value = serde_json::from_slice(&response.bytes().await?)?;
    let Some(revision) = repo["sha"].as_str() else {
        return Ok(());
    };
    let direct = net::builder().redirect(Policy::none()).build()?;
    fs::create_dir_all(cache)?;
    for (role, _) in roles(config) {
        let url = resolve_url(revision, role);
        let (id, size) = identity(&direct, &url).await;
        let size = size.filter(|&size| size > 0);
        let path = cache.join(blob_name(role, id.as_deref(), size, revision));
        if fs::metadata(&path).is_ok_and(|file| size.is_none_or(|size| file.len() == size)) {
            continue;
        }
        download(client, &url, &path, size, false).await?;
    }
    Ok(())
}

fn resolve_url(revision: &str, role: Role) -> String {
    format!(
        "https://huggingface.co/{MODEL_REPO}/resolve/{revision}/{}",
        role.file()
    )
}

/// A file's content id and size from Hugging Face's answer to its address, without following
/// the redirect to its CDN: `X-Linked-Etag` is the SHA-256 of the file.
async fn identity(direct: &Client, url: &str) -> (Option<String>, Option<u64>) {
    match direct
        .head(url)
        .timeout(Duration::from_secs(15))
        .send()
        .await
    {
        Ok(response) => identity_of(response.status(), response.headers()),
        Err(_) => (None, None),
    }
}

fn identity_of(status: StatusCode, headers: &HeaderMap) -> (Option<String>, Option<u64>) {
    let header = |name: &str| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .filter(|value| !value.is_empty())
    };
    let id: String = header("x-linked-etag")
        .or(header("etag"))
        .unwrap_or_default()
        .replace("W/", "")
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(64)
        .collect();
    let size =
        header("x-linked-size").or(header("content-length").filter(|_| status == StatusCode::OK));
    (
        Some(id).filter(|id| !id.is_empty()),
        size.and_then(|size| size.parse().ok()),
    )
}

/// The size a HEAD reports after redirects.
async fn content_length(client: &Client, url: &str) -> Option<u64> {
    let response = client
        .head(url)
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .ok()?;
    response
        .headers()
        .get(CONTENT_LENGTH)?
        .to_str()
        .ok()?
        .parse()
        .ok()
        .filter(|&size| size > 0)
}

/// Named by content when Hugging Face gives an id, else by revision.
fn blob_name(role: Role, id: Option<&str>, size: Option<u64>, revision: &str) -> String {
    let key = id.map_or_else(
        || {
            format!(
                "rev-{}",
                revision
                    .chars()
                    .filter(char::is_ascii_alphanumeric)
                    .take(40)
                    .collect::<String>()
            )
        },
        str::to_owned,
    );
    format!("{}__{key}__{}.safetensors", role.name(), size.unwrap_or(0))
}

fn is_cached(path: &Path, size: Option<u64>) -> bool {
    fs::metadata(path)
        .is_ok_and(|file| size.map_or(file.len() > MIN_UNSIZED, |size| file.len() == size))
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut path = path.as_os_str().to_owned();
    path.push(suffix);
    path.into()
}

/// Downloads `url` to `dest` through `dest.part`, resuming what an interrupted download left
/// there. Three tries, 5 and 10 s apart. `shown`: its progress is reported, unlike a
/// prefetch's, which runs behind training.
async fn download(
    client: &Client,
    url: &str,
    dest: &Path,
    size: Option<u64>,
    shown: bool,
) -> Result<()> {
    let _lock = lock(&with_suffix(dest, ".lock")).await?;
    // Whoever held the lock may have just finished it.
    if is_cached(dest, size) {
        return Ok(());
    }
    fs::remove_file(dest).ok();
    let part = with_suffix(dest, ".part");
    let mut attempt = 0;
    loop {
        match resume(client, url, &part, dest, size, shown).await {
            Ok(()) => return Ok(()),
            Err(error) if attempt == 2 => {
                return Err(format!("failed to download {url}: {error}").into());
            }
            Err(error) => log::info!("Download retry {} for {url}: {error}", attempt + 1),
        }
        attempt += 1;
        tokio::time::sleep(RETRY_WAIT * attempt).await;
    }
}

/// Holds the lock at `path`, which client.py takes too, once whoever holds it lets go; it is
/// released when the file is dropped.
async fn lock(path: &Path) -> io::Result<File> {
    let file = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)?;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(TryLockError::WouldBlock) => tokio::time::sleep(Duration::from_millis(200)).await,
            Err(TryLockError::Error(error)) => return Err(error),
        }
    }
}

/// One try: the bytes `part` lacks, then `part` renamed to `dest`.
async fn resume(
    client: &Client,
    url: &str,
    part: &Path,
    dest: &Path,
    size: Option<u64>,
    shown: bool,
) -> Result<()> {
    let mut done = fs::metadata(part).map_or(0, |file| file.len());
    if size.is_some_and(|size| done > size) {
        fs::remove_file(part)?;
        done = 0;
    }
    if size == Some(done) {
        return Ok(fs::rename(part, dest)?);
    }
    let mut request = client.get(url);
    if done > 0 {
        request = request.header(RANGE, format!("bytes={done}-"));
    }
    let mut response = request.send().await?;
    if response.status() == StatusCode::RANGE_NOT_SATISFIABLE {
        fs::remove_file(part)?;
    }
    response = response.error_for_status()?;
    // A server that ignores the range sends the whole file.
    let append = response.status() == StatusCode::PARTIAL_CONTENT && done > 0;
    if !append {
        done = 0;
    }
    let total = size.unwrap_or(done + response.content_length().unwrap_or(0));
    let file = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(part)
        .await?;
    let mut out = BufWriter::with_capacity(1 << 20, file);
    while let Some(chunk) = response.chunk().await? {
        out.write_all(&chunk).await?;
        done += chunk.len() as u64;
        if shown {
            view::progress(done, total);
        }
    }
    out.flush().await?;
    drop(out);
    if let Some(size) = size
        && done != size
    {
        return Err(format!("{done} bytes, expected {size}").into());
    }
    Ok(fs::rename(part, dest)?)
}

pub fn sha256(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 8 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// Files in `cache` with their size and age.
fn entries(cache: &Path) -> Vec<(PathBuf, u64, SystemTime)> {
    let Ok(entries) = fs::read_dir(cache) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let file = entry.metadata().ok().filter(fs::Metadata::is_file)?;
            Some((
                entry.path(),
                file.len(),
                file.modified().unwrap_or(SystemTime::UNIX_EPOCH),
            ))
        })
        .collect()
}

fn file_name(path: &Path) -> &str {
    path.file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
}

/// Drops what interrupted downloads of this client's names left, unless one is running.
fn remove_parts(cache: &Path) {
    for (path, ..) in entries(cache) {
        let Some(dest) = file_name(&path)
            .strip_suffix(".part")
            .filter(|dest| dest.ends_with(".safetensors"))
        else {
            continue;
        };
        let busy = File::open(cache.join(format!("{dest}.lock")))
            .is_ok_and(|lock| matches!(lock.try_lock(), Err(TryLockError::WouldBlock)));
        if !busy {
            fs::remove_file(&path).ok();
        }
    }
}

/// Keeps the newest file of each role, within `MAX_CACHE` bytes, and drops downloads idle
/// for `STALE_PART`.
pub fn prune(cache: &Path) {
    let now = SystemTime::now();
    let mut blobs = Vec::new();
    for (path, len, modified) in entries(cache) {
        let name = file_name(&path);
        if name.ends_with(".part")
            && now
                .duration_since(modified)
                .is_ok_and(|idle| idle > STALE_PART)
        {
            if fs::remove_file(&path).is_ok() {
                log::info!("[cache] removed stale {name}");
            }
        } else if name.ends_with(".safetensors") {
            blobs.push((path, len, modified));
        }
    }
    blobs.sort_by_key(|&(_, _, modified)| Reverse(modified));
    let mut seen = HashMap::new();
    let mut kept = Vec::new();
    for (path, len, modified) in blobs {
        let role = file_name(&path)
            .split("__")
            .next()
            .unwrap_or_default()
            .to_owned();
        let count = seen.entry(role.clone()).or_insert(0);
        if *count < KEEP_PER_ROLE {
            *count += 1;
            kept.push((path, len, modified));
        } else if fs::remove_file(&path).is_ok() {
            log::info!("[cache] pruned old {role} weights ({} MB)", len >> 20);
        }
    }
    let mut total = kept.iter().map(|&(_, len, _)| len).sum::<u64>();
    while total > MAX_CACHE && kept.len() > 1 {
        let (path, len, _) = kept.pop().expect("more than one file");
        if fs::remove_file(&path).is_ok() {
            log::info!(
                "[cache] pruned {} for size cap ({} MB)",
                file_name(&path),
                len >> 20
            );
            total -= len;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, Write};
    use std::net::TcpListener;
    use std::sync::Mutex;

    use half::{bf16, f16};
    use reqwest::header::{HeaderName, HeaderValue};
    use safetensors::tensor::TensorView;
    use serde_json::json;

    use super::*;

    /// A local HTTP server of files by path, which may ignore `Range`, and the requests it got.
    struct Server {
        url: String,
        requests: Arc<Mutex<Vec<String>>>,
    }

    impl Server {
        fn new(files: HashMap<&'static str, Vec<u8>>, ranges: bool) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let requests = Arc::new(Mutex::new(Vec::new()));
            let log = requests.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let mut stream = stream.unwrap();
                    let mut reader = io::BufReader::new(stream.try_clone().unwrap());
                    let mut lines = Vec::new();
                    loop {
                        let mut line = String::new();
                        reader.read_line(&mut line).unwrap();
                        if line.trim().is_empty() {
                            break;
                        }
                        lines.push(line.trim().to_lowercase());
                    }
                    let request: Vec<&str> = lines[0].split(' ').collect();
                    let range = lines.iter().find_map(|line| {
                        line.strip_prefix("range: bytes=")?
                            .strip_suffix('-')?
                            .parse::<usize>()
                            .ok()
                    });
                    let note = range.map_or(String::new(), |from| format!(" from {from}"));
                    log.lock()
                        .unwrap()
                        .push(format!("{} {}{note}", request[0], request[1]));
                    let (status, body) = match (files.get(request[1]), range.filter(|_| ranges)) {
                        (None, _) => ("404 Not Found", &[][..]),
                        (Some(body), Some(from)) if from >= body.len() => {
                            ("416 Range Not Satisfiable", &[][..])
                        }
                        (Some(body), Some(from)) => ("206 Partial Content", &body[from..]),
                        (Some(body), None) => ("200 OK", &body[..]),
                    };
                    let head = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    stream.write_all(head.as_bytes()).ok();
                    if request[0] == "get" {
                        stream.write_all(body).ok();
                    }
                }
            });
            Self { url, requests }
        }

        fn take(&self) -> Vec<String> {
            std::mem::take(&mut self.requests.lock().unwrap())
        }
    }

    fn run<T>(future: impl Future<Output = T>) -> T {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(future)
    }

    fn client() -> Client {
        net::builder().no_proxy().build().unwrap()
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("crowdgpt-burn-{name}-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = entries(dir)
            .iter()
            .map(|(path, ..)| file_name(path).to_owned())
            .collect();
        names.sort();
        names
    }

    fn safetensors(tensors: &[(&str, Dtype, &[u8])]) -> Vec<u8> {
        let views = tensors.iter().map(|&(name, dtype, data)| {
            (
                name,
                TensorView::new(dtype, vec![data.len() * 8 / dtype.bitsize()], data).unwrap(),
            )
        });
        safetensors::serialize(views, None).unwrap()
    }

    fn unused(_: &mut crate::model::SplitMix64) -> f32 {
        unreachable!("read from the weights")
    }

    #[test]
    fn blob_names_match_client() {
        let id = "2aefe67c167441e1e4b4687255e1b74148c270f26641063c6f41dff6dc03cf70";
        assert_eq!(
            blob_name(Role::Model, Some(id), Some(1_315_574_872), "main"),
            format!("model__{id}__1315574872.safetensors")
        );
        assert_eq!(
            blob_name(Role::Engram, None, None, "main"),
            "engram__rev-main__0.safetensors"
        );
        assert_eq!(
            blob_name(Role::Model, None, Some(0), "main"),
            "model__rev-main__0.safetensors"
        );
        let revision = format!("refs/pr-7 \u{2713}{}", "a1b2".repeat(12));
        let expected = "engram__rev-refspr7a1b2a1b2a1b2a1b2a1b2a1b2a1b2a1b2a__123.safetensors";
        assert_eq!(
            blob_name(Role::Engram, None, Some(123), &revision),
            expected
        );
    }

    #[test]
    fn identities_match_client() {
        let identity = |status: u16, headers: &[(&str, &str)]| {
            let headers = headers
                .iter()
                .map(|&(name, value)| {
                    (
                        HeaderName::from_bytes(name.as_bytes()).unwrap(),
                        HeaderValue::from_str(value).unwrap(),
                    )
                })
                .collect();
            identity_of(StatusCode::from_u16(status).unwrap(), &headers)
        };
        let sha = "2aefe67c167441e1e4b4687255e1b74148c270f26641063c6f41dff6dc03cf70";
        let linked = format!("\"{sha}\"");
        let headers = [
            ("X-Linked-Etag", &linked[..]),
            ("X-Linked-Size", "1315574872"),
            ("ETag", "\"other\""),
            ("Content-Length", "1234"),
        ];
        assert_eq!(
            identity(302, &headers),
            (Some(sha.into()), Some(1_315_574_872))
        );
        assert_eq!(
            identity(
                200,
                &[("ETag", "W/\"ab-c/W/d\""), ("Content-Length", "4567")]
            ),
            (Some("abcd".into()), Some(4567))
        );
        assert_eq!(
            identity(302, &[("ETag", "W/\"x\""), ("Content-Length", "89")]),
            (Some("x".into()), None)
        );
        let long = format!("\"e\"{}", "f".repeat(70));
        let headers = [
            ("X-Linked-Etag", ""),
            ("ETag", &long[..]),
            ("X-Linked-Size", "12x"),
            ("Content-Length", "5"),
        ];
        assert_eq!(
            identity(302, &headers),
            (Some(format!("e{}", "f".repeat(63))), None)
        );
        assert_eq!(identity(404, &[]), (None, None));
        assert_eq!(identity(200, &[("X-Linked-Size", "0")]), (None, Some(0)));
    }

    #[test]
    fn safetensors_weights_are_read() {
        let dir = scratch("tensors");
        let values = [0.5f32, -1.25, 3.0, 1024.0];
        let f32s: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let bf16s: Vec<u8> = values
            .iter()
            .flat_map(|&value| bf16::from_f32(value).to_le_bytes())
            .collect();
        let f16s: Vec<u8> = values
            .iter()
            .flat_map(|&value| f16::from_f32(value).to_le_bytes())
            .collect();
        let write = |name: &str, tensors: &[(&str, Dtype, &[u8])]| {
            let path = dir.join(name);
            fs::write(&path, safetensors(tensors)).unwrap();
            path
        };
        let read = |path: &Path, len| {
            tensor(path, len).map(|stream| Weights::Streams([stream].into()).take(len, unused))
        };
        let reversed: Vec<u8> = values
            .iter()
            .rev()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let tensors = [
            ("a", Dtype::F32, &f32s[..8]),
            ("flat", Dtype::F32, &reversed),
            ("weights", Dtype::BF16, &bf16s),
        ];
        let named = write("named", &tensors);
        assert_eq!(read(&named, 4).unwrap(), values);
        let flat = write(
            "flat",
            &[("flat", Dtype::F32, &f32s), ("other", Dtype::BF16, &bf16s)],
        );
        assert_eq!(read(&flat, 4).unwrap(), values);
        let lone = write("lone", &[("anything", Dtype::F16, &f16s)]);
        assert_eq!(read(&lone, 4).unwrap(), values);

        assert!(read(&named, 5).is_err());
        assert!(
            read(
                &write("two", &[("a", Dtype::F32, &f32s), ("b", Dtype::F32, &f32s)]),
                4
            )
            .is_err()
        );
        assert!(read(&write("f64", &[("weights", Dtype::F64, &f32s)]), 2).is_err());
        let bytes = fs::read(&lone).unwrap();
        fs::write(&lone, &bytes[..bytes.len() - 1]).unwrap();
        assert!(read(&lone, 4).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn payloads_split() {
        let config = ModelConfig::TINY;
        let len = config.base_numel() + config.engram_numel();
        let metadata = json!({"taskId": "t", "steps": [1, 2]});
        let values: Vec<bf16> = (0..len)
            .map(|i| bf16::from_f32(i as f32 / 7.0 - 9.0))
            .collect();
        let text = metadata.to_string();
        let mut payload = (text.len() as u32).to_le_bytes().to_vec();
        payload.extend(text.as_bytes());
        payload.extend(values.iter().flat_map(|value| value.to_le_bytes()));

        let (parsed, start) = from_payload(payload.clone(), &config).unwrap();
        assert_eq!(parsed, metadata);
        let expected: Vec<f32> = values.iter().map(|value| value.to_f32()).collect();
        for _ in 0..2 {
            let mut weights = start.weights().unwrap();
            assert_eq!(weights.take(len, unused), expected);
            assert!(weights.is_finished());
        }
        assert!(from_payload(payload[..payload.len() - 1].to_vec(), &config).is_err());
        assert!(from_payload(payload[..10].to_vec(), &config).is_err());
        assert!(from_payload(vec![1, 0], &config).is_err());
    }

    #[test]
    fn downloads_resume() {
        let body: Vec<u8> = (0..300_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let size = Some(body.len() as u64);
        let server = Server::new(HashMap::from([("/f", body.clone())]), true);
        let url = format!("{}/f", server.url);
        let dir = scratch("resume");
        let (dest, part) = (dir.join("f.safetensors"), dir.join("f.safetensors.part"));
        let client = client();

        fs::write(&part, &body[..1000]).unwrap();
        run(download(&client, &url, &dest, size, true)).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), body);
        assert_eq!(names(&dir), ["f.safetensors", "f.safetensors.lock"]);
        assert_eq!(server.take(), ["get /f from 1000"]);
        // A cached file is kept.
        run(download(&client, &url, &dest, size, true)).unwrap();
        assert_eq!(server.take(), Vec::<String>::new());
        // A complete part is only renamed; an oversized one is started over.
        fs::rename(&dest, &part).unwrap();
        run(download(&client, &url, &dest, size, true)).unwrap();
        assert_eq!(server.take(), Vec::<String>::new());
        fs::remove_file(&dest).unwrap();
        fs::write(&part, vec![0; body.len() + 1]).unwrap();
        run(download(&client, &url, &dest, size, true)).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), body);
        assert_eq!(server.take(), ["get /f"]);
        // A file of the wrong size is replaced; of an unknown size, it is taken whole.
        fs::write(&dest, &body[..10]).unwrap();
        run(download(&client, &url, &dest, None, true)).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), body);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ignored_ranges_start_over() {
        let body: Vec<u8> = (0..5000u32).map(|i| (i % 253) as u8).collect();
        let server = Server::new(HashMap::from([("/f", body.clone())]), false);
        let dir = scratch("ignored");
        let dest = dir.join("f.safetensors");
        fs::write(dir.join("f.safetensors.part"), vec![9; 1000]).unwrap();
        run(download(
            &client(),
            &format!("{}/f", server.url),
            &dest,
            Some(body.len() as u64),
            true,
        ))
        .unwrap();
        assert_eq!(fs::read(&dest).unwrap(), body);
        assert_eq!(server.take(), ["get /f from 1000"]);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn short_downloads_fail() {
        let server = Server::new(HashMap::from([("/f", vec![1; 3000])]), true);
        let dir = scratch("short");
        let dest = dir.join("f.safetensors");
        assert!(
            run(download(
                &client(),
                &format!("{}/f", server.url),
                &dest,
                Some(4000),
                true
            ))
            .is_err()
        );
        assert_eq!(server.take(), ["get /f", "get /f from 3000", "get /f"]);
        assert!(!dest.exists());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn hashes_are_sha256() {
        let dir = scratch("sha");
        fs::write(dir.join("abc"), "abc").unwrap();
        assert_eq!(
            sha256(&dir.join("abc")).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn hf_files_are_cached_and_checked() {
        let config = ModelConfig::TINY;
        let file = |len: usize, scale: f32| {
            let values: Vec<f32> = (0..len)
                .map(|i| bf16::from_f32(i as f32 * scale).to_f32())
                .collect();
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|&value| bf16::from_f32(value).to_le_bytes())
                .collect();
            (values, safetensors(&[("weights", Dtype::BF16, &bytes)]))
        };
        let (model, model_file) = file(config.base_numel(), 1e-3);
        let (engram, engram_file) = file(config.engram_numel(), -2e-3);
        let dir = scratch("hf");
        let (model_sha, engram_sha) = (dir.join("model"), dir.join("engram"));
        fs::write(&model_sha, &model_file).unwrap();
        fs::write(&engram_sha, &engram_file).unwrap();
        let (model_sha, engram_sha) = (sha256(&model_sha).unwrap(), sha256(&engram_sha).unwrap());
        let (model_len, engram_len) = (model_file.len(), engram_file.len());
        let server = Server::new(
            HashMap::from([("/model", model_file), ("/engram", engram_file)]),
            true,
        );
        let cache = dir.join("blobs");
        let task = |revision: &str, model_sha: &str| {
            json!({"weights": {"source": "huggingface", "revision": revision, "files": {
                "model": {"url": format!("{}/model", server.url), "size": model_len, "sha256": model_sha},
                "engram": {"url": format!("{}/engram", server.url), "size": engram_len, "sha256": engram_sha},
            }}})
        };
        let client = client();

        let start = run(from_hf(
            &client,
            &cache,
            &task("r1", &model_sha.to_uppercase()),
            &config,
        ))
        .unwrap();
        assert_eq!(
            server.take(),
            ["head /model", "get /model", "head /engram", "get /engram"]
        );
        let mut weights = start.weights().unwrap();
        assert_eq!(weights.take(model.len(), unused), model);
        assert_eq!(weights.take(engram.len(), unused), engram);
        assert!(weights.is_finished());
        let model_blob = format!("model__rev-r1__{model_len}.safetensors");
        let engram_blob = format!("engram__rev-r1__{engram_len}.safetensors");
        let blobs = [
            engram_blob.clone(),
            format!("{engram_blob}.lock"),
            model_blob.clone(),
            format!("{model_blob}.lock"),
        ];
        assert_eq!(names(&cache), blobs);

        run(from_hf(&client, &cache, &task("r1", "bad"), &config)).unwrap();
        assert_eq!(server.take(), ["head /model", "head /engram"]);
        assert!(run(from_hf(&client, &cache, &task("r2", "bad"), &config)).is_err());
        assert_eq!(server.take(), ["head /model", "get /model"]);
        assert_eq!(
            names(&cache),
            [
                &blobs[..],
                &[format!("model__rev-r2__{model_len}.safetensors.lock")]
            ]
            .concat()
        );
        assert!(
            run(from_hf(
                &client,
                &cache,
                &json!({"weights": {"source": "coordinator"}}),
                &config
            ))
            .is_err()
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prune_keeps_newest_within_cap() {
        let dir = scratch("prune");
        let now = SystemTime::now();
        let make = |name: &str, len: u64, minutes_ago: u64| {
            let file = File::create(dir.join(name)).unwrap();
            file.set_len(len).unwrap();
            file.set_modified(now - Duration::from_secs(60 * minutes_ago))
                .unwrap();
        };
        make("model__old__4.safetensors", 4, 30);
        make("model__new__4.safetensors", 4, 10);
        make("engram__only__2.safetensors", 2, 20);
        make("stale.safetensors.part", 1, 61);
        make("fresh.safetensors.part", 1, 59);
        make("notes.txt", 1, 600);
        prune(&dir);
        let kept = [
            "engram__only__2.safetensors",
            "fresh.safetensors.part",
            "model__new__4.safetensors",
            "notes.txt",
        ];
        assert_eq!(names(&dir), kept);

        // Sparse files over the cap: the oldest goes, but never the last one.
        make("engram__only__2.safetensors", 3 << 30, 20);
        make("model__new__4.safetensors", 4 << 30, 10);
        make("model__big__7.safetensors", 7 << 30, 5);
        prune(&dir);
        assert_eq!(
            names(&dir),
            [
                "fresh.safetensors.part",
                "model__big__7.safetensors",
                "notes.txt"
            ]
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn parts_go_unless_downloading() {
        let dir = scratch("parts");
        for name in [
            "model__a__1.safetensors.part",
            "engram__b__1.safetensors.part",
            "model__a__1.safetensors.gpu-0123abcd.part",
        ] {
            fs::write(dir.join(name), "x").unwrap();
        }
        fs::write(dir.join("model__a__1.safetensors.lock"), "").unwrap();
        let held = File::create(dir.join("engram__b__1.safetensors.lock")).unwrap();
        held.lock().unwrap();
        remove_parts(&dir);
        let kept = [
            "engram__b__1.safetensors.lock",
            "engram__b__1.safetensors.part",
            "model__a__1.safetensors.gpu-0123abcd.part",
            "model__a__1.safetensors.lock",
        ];
        assert_eq!(names(&dir), kept);
        drop(held);
        fs::remove_dir_all(&dir).ok();
    }
}
