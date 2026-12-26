//! Volunteer client for the CrowdGPT coordinator protocol (v4.27).
//!
//! This mirrors the headless flow of the official Python client:
//! local state and authentication, coordinator discovery/failover, round and
//! task polling, streaming Hugging Face weights with a content-addressed
//! cache, cohort / solo training, delta encoding (SPK2/SPK1 sparse, dense
//! bf16 and NGD1) and direct or chunked upload with retry/refusal handling.

pub(crate) mod hf;
pub(crate) mod host;
pub(crate) mod net;
pub(crate) mod round;
pub(crate) mod upload;

use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{IsTerminal, Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::backend::{BackendKind, Device, Precision};
use crate::http::HttpClient;
use crate::params::{DIM, HEAD_DIM, LOSS_CHUNK, MLP_HIDDEN, N_HEADS, N_KV_HEADS, N_LAYERS, VOCAB};

pub const CLIENT_VERSION: &str = "4.45";

/// The version sent to the server. The Python client passes its own in
/// `CROWDGPT_CLIENT_VERSION` when it starts this binary, so a raised minimum
/// version on the server does not lock out an up to date client. Run alone,
/// the binary uses `CLIENT_VERSION`.
pub fn client_version() -> &'static str {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| version_from(std::env::var("CROWDGPT_CLIENT_VERSION").ok().as_deref()))
}

fn version_from(env: Option<&str>) -> String {
    match env.map(str::trim) {
        Some(v)
            if !v.is_empty()
                && v.len() <= 16
                && v.split('.')
                    .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit())) =>
        {
            v.to_string()
        }
        _ => CLIENT_VERSION.to_string(),
    }
}
pub const DEFAULT_SERVER: &str = "https://server.crowdgpt.net";
pub const DATASET_REPO_ID: &str = "Vxtzq/CrowdGPT";
pub const HF_MODEL_REPO_ID: &str = "Vxtzq/Crowd-v1.6";
pub const MAX_SEQ_LEN: usize = 2048;
pub const MAX_SEQ_LEN_V17: usize = 4096;
pub const MODEL_VERSIONS: &str = "v1.6,v1.7";
pub const DELTANET_KERNEL: &str = "torch";
/// Which program sends the requests. `X-Client-Version` stays the level of the
/// Python client protocol this one follows.
pub const ENGINE: &str = concat!("crowdgpt-rs/", env!("CARGO_PKG_VERSION"));

pub(crate) fn engine_header() -> (String, String) {
    ("X-Client-Engine".into(), ENGINE.into())
}

pub const EXPECTED_MODEL_BYTES: usize = crate::params::EXPECTED_MODEL_NUMEL * 2;
pub const EXPECTED_ENGRAM_BYTES: usize = crate::params::EXPECTED_ENGRAM_NUMEL * 2;
pub const EXPECTED_WEIGHT_BYTES: usize = EXPECTED_MODEL_BYTES + EXPECTED_ENGRAM_BYTES;

pub const UPLOAD_CHUNK_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_DIRECT_UPLOAD_BYTES: u64 = 80 * 1024 * 1024;
pub const SUBMIT_TRANSIENT_BUDGET_S: f64 = 900.0;
pub const FINALIZE_PENDING_WAIT_S: f64 = 900.0;
pub const FINALIZE_PENDING_POLL_S: f64 = 30.0;
pub const CAL_TIME_BUDGET: f64 = 90.0;
pub const CAL_MIN_MICRO: usize = 3;
pub const CAL_MAX_MICRO_HARD: usize = 20;
pub const UPLOAD_BUFFER_MIN: f64 = 25.0;
pub const ROUND_UPLOAD_RESERVE_MIN: f64 = 3.0;
pub const STREAM_CONNECT_TIMEOUT: u64 = 15;
pub const STREAM_READ_TIMEOUT: u64 = 120;
pub const NONFINITE_STEP_LIMIT: usize = 3;
pub const THROUGHPUT_MIN_TRAIN_S: f64 = 120.0;
pub const THROUGHPUT_EMA: f64 = 0.5;
pub const DEFAULT_CLIENT_LR: f64 = 1e-4;
pub const MAX_TARGET_LR: f64 = 1e-2;
pub const MAX_TARGET_WARMUP_STEPS: i64 = 32;
pub const ALLOWED_BATCH_SIZES: &[usize] = &[1, 2, 4, 8, 16, 32, 64, 128];
pub const MAX_CACHED_REVISIONS: usize = 1;
pub const MAX_HF_CACHE_GB: f64 = 6.0;
pub const STALE_PART_AGE_SEC: u64 = 60 * 60;
pub const STALE_BAK_AGE_SEC: u64 = 24 * 60 * 60;
pub const SAFETY_MARGIN_GB: f64 = 1.0;
pub const ALLOCATOR_RESERVE_GB: f64 = 0.5;

#[derive(Debug)]
pub enum ClientError {
    CoordinatorRejected {
        detail: String,
        #[allow(dead_code)]
        status: u16,
    },
    CohortAbort(String),
    UploadUnconfirmed(String),
}

impl fmt::Display for ClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ClientError::CoordinatorRejected { detail, .. } => write!(f, "{detail}"),
            ClientError::CohortAbort(d) => write!(f, "{d}"),
            ClientError::UploadUnconfirmed(d) => write!(f, "{d}"),
        }
    }
}

impl std::error::Error for ClientError {}

pub(crate) fn err_coordinator(status: u16, detail: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(ClientError::CoordinatorRejected {
        detail: detail.into(),
        status,
    })
}
pub(crate) fn err_cohort_abort(detail: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(ClientError::CohortAbort(detail.into()))
}
pub(crate) fn err_upload_unconfirmed(detail: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(ClientError::UploadUnconfirmed(detail.into()))
}

pub fn log_info(msg: &str) {
    println!("{msg}");
    let _ = std::io::stdout().flush();
}
pub fn log_warn(msg: &str) {
    eprintln!("{msg}");
}

#[derive(Clone, Debug)]
pub struct ClientConfig {
    pub server: String,
    pub user: Option<String>,
    pub password: Option<String>,
    pub email: Option<String>,
    pub token: Option<String>,
    pub anon: bool,
    pub login: bool,
    pub register: bool,
    pub rounds: usize,
    pub no_engram: bool,
    pub vram_gb: f64,
    pub state_dir: PathBuf,
    pub sparse_container: String,
    pub use_hf_weights: bool,
    pub dry_run: bool,
    pub dtype: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ServerCodec {
    pub codec: Option<String>,
    pub frac: Option<f64>,
    pub engram_codec: Option<String>,
    pub control_codec: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct SavedAuth {
    pub token: String,
    pub username: Option<String>,
    pub server: String,
    #[allow(dead_code)]
    pub remember: bool,
}

pub(crate) struct Client {
    pub(crate) cfg: ClientConfig,
    pub(crate) http: HttpClient,
    pub(crate) gpu: Device,
    pub(crate) backend_kind: BackendKind,
    pub(crate) precision: Precision,
    pub(crate) device_id: String,
    pub(crate) gpu_name: String,
    pub(crate) compute_cap: String,
    pub(crate) vram_budget_gb: f64,
    pub(crate) engram_active: bool,
    pub(crate) state_dir: PathBuf,
    pub(crate) auth_backoff_last: f64,
    pub(crate) auth_backoff_s: f64,
    pub(crate) server_codec: ServerCodec,
    pub(crate) bs_declared: usize,
    pub(crate) bs_declared_v17: usize,
    pub(crate) bs_downscales: usize,
    pub(crate) sparse_container: String,
}

pub fn default_state_dir() -> PathBuf {
    if let Some(v) = std::env::var_os("CROWDGPT_STATE_DIR") {
        let p = PathBuf::from(v);
        if let Ok(rest) = p.strip_prefix("~")
            && let Some(home) = std::env::var_os("HOME")
        {
            return Path::new(&home).join(rest);
        }
        return p;
    }
    if let Some(home) = std::env::var_os("HOME") {
        Path::new(&home).join(".local/share/crowdgpt/checkpoints")
    } else {
        PathBuf::from(".crowdgpt-checkpoints")
    }
}

pub(crate) fn ensure_dir(p: &Path) -> Result<()> {
    fs::create_dir_all(p).with_context(|| format!("create {}", p.display()))?;
    Ok(())
}

pub(crate) fn read_json(path: &Path) -> Option<Value> {
    let data = fs::read(path).ok()?;
    serde_json::from_slice(&data).ok()
}

pub(crate) fn write_private(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        ensure_dir(parent)?;
    }
    let mut f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("open {}", path.display()))?;
    f.write_all(text.as_bytes())?;
    f.flush()?;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    Ok(())
}

pub(crate) fn save_auth_token(
    state_dir: &Path,
    server: &str,
    username: &str,
    token: &str,
    remember: bool,
) -> Result<()> {
    ensure_dir(state_dir)?;
    let payload = json!({
        "token": token,
        "username": username,
        "server": server,
        "remember": remember,
    });
    write_private(
        &state_dir.join("auth_token.json"),
        &serde_json::to_string(&payload)?,
    )
}

pub(crate) fn load_saved_auth(state_dir: &Path) -> Option<SavedAuth> {
    let v = read_json(&state_dir.join("auth_token.json"))?;
    let token = v.get("token")?.as_str()?.to_string();
    if token.is_empty() {
        return None;
    }
    let server = v
        .get("server")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let username = v
        .get("username")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let remember = v.get("remember").and_then(|x| x.as_bool()).unwrap_or(false);
    Some(SavedAuth {
        token,
        username,
        server,
        remember,
    })
}

fn random_hex16() -> String {
    let mut bytes = [0u8; 8];
    if let Ok(mut f) = File::open("/dev/urandom")
        && f.read_exact(&mut bytes).is_ok()
    {
        return bytes.iter().map(|b| format!("{b:02x}")).collect();
    }
    static CTR: AtomicU64 = AtomicU64::new(0);
    let n = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
        ^ ((std::process::id() as u64) << 32)
        ^ CTR.fetch_add(1, Ordering::Relaxed);
    format!("{:016x}", n)
}

pub(crate) fn load_or_create_device_id(state_dir: &Path) -> String {
    ensure_dir(state_dir).ok();
    let path = state_dir.join("device_id.json");
    fn read_id(path: &Path) -> Option<String> {
        let v = read_json(path)?;
        let s = v.get("id")?.as_str()?;
        if (8..=32).contains(&s.len()) {
            Some(s.to_string())
        } else {
            None
        }
    }
    if let Some(id) = read_id(&path) {
        return id;
    }
    let new_id = random_hex16();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let payload = json!({"id": new_id, "created": now}).to_string();
    for _ in 0..3 {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            Ok(mut f) => {
                let _ = f.write_all(payload.as_bytes());
                let _ = f.flush();
                let _ = f.sync_all();
                return new_id;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                for _ in 0..20 {
                    if let Some(id) = read_id(&path) {
                        return id;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                let _ = fs::remove_file(&path);
                continue;
            }
            Err(_) => return new_id,
        }
    }
    new_id
}

pub(crate) fn load_throughput(state_dir: &Path) -> Value {
    let path = state_dir.join("throughput.json");
    if let Some(v) = read_json(&path)
        && v.is_object()
        && v.get("devices").map(|d| d.is_object()).unwrap_or(false)
    {
        return v;
    }
    json!({"devices": {}})
}

pub fn record_throughput(
    state_dir: &Path,
    key: &str,
    mode: &str,
    tokens: u64,
    seconds: f64,
) -> Option<f64> {
    if tokens == 0 || !seconds.is_finite() || seconds < THROUGHPUT_MIN_TRAIN_S {
        return None;
    }
    let mut rate = tokens as f64 / seconds;
    let mut data = load_throughput(state_dir);
    let devices = data
        .as_object_mut()
        .unwrap()
        .entry("devices")
        .or_insert_with(|| json!({}));
    if !devices.is_object() {
        *devices = json!({});
    }
    let dev_obj = devices.as_object_mut().unwrap();
    let dev = dev_obj.entry(key.to_string()).or_insert_with(|| json!({}));
    if !dev.is_object() {
        *dev = json!({});
    }
    let cur = dev.as_object_mut().unwrap();
    if let Some(prev) = cur
        .get(mode)
        .and_then(|v| v.get("tok_s"))
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && *v > 0.0)
    {
        rate = THROUGHPUT_EMA * rate + (1.0 - THROUGHPUT_EMA) * prev;
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    cur.insert(
        mode.to_string(),
        json!({"tok_s": round_to(rate, 1), "at": now}),
    );
    let path = state_dir.join("throughput.json");
    let tmp = state_dir.join(format!("throughput.json.{}.tmp", std::process::id()));
    let text = serde_json::to_string(&data).unwrap_or_else(|_| "{\"devices\":{}}".into());
    if let Err(e) = fs::write(&tmp, text).and_then(|_| fs::rename(&tmp, &path)) {
        log_warn(&format!(
            "[throughput] could not save {}: {e}",
            path.display()
        ));
    }
    Some(rate)
}

pub fn round_to(x: f64, digits: i32) -> f64 {
    let m = 10f64.powi(digits);
    (x * m).round() / m
}

pub(crate) fn hash_seed(s: &str) -> u64 {
    // FNV-1a: deterministic replacement for Python's randomized hash(), only
    // used for solo (non cross-checked) batch selection.
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h % 10000
}

fn bytes_per_block_params() -> u64 {
    (DIM * 2
        + DIM * (N_HEADS * HEAD_DIM)
        + DIM * (N_KV_HEADS * HEAD_DIM)
        + DIM * (N_KV_HEADS * HEAD_DIM)
        + DIM * DIM
        + DIM * 2
        + DIM * MLP_HIDDEN
        + DIM * MLP_HIDDEN
        + MLP_HIDDEN * DIM) as u64
}

pub(crate) fn estimate_vram_bytes(bs: usize, sl: usize, u8: bool) -> u64 {
    let per_block = bytes_per_block_params();
    let head_params = (VOCAB * DIM) as u64;
    let opt = if u8 { 2u64 } else { 8u64 };
    let head_bytes = head_params * (4 + 4 + opt);
    let blocks = N_LAYERS as u64 * per_block;
    let block_bytes = blocks * (4 + 4 + opt);
    let bs = bs as u64;
    let sl = sl as u64;
    let act = N_LAYERS as u64 * bs * sl * DIM as u64 * 4
        + bs * sl * (DIM as u64 * 12 + MLP_HIDDEN as u64 * 3) * 4;
    let loss = bs * LOSS_CHUNK as u64 * VOCAB as u64 * 4;
    let workspace = (ALLOCATOR_RESERVE_GB * 1024.0 * 1024.0 * 1024.0) as u64;
    head_bytes + block_bytes + act + loss + workspace
}

/// Conservative VRAM estimate for Crowd-v1.7 (mirrors the Python planner).
pub(crate) fn estimate_vram_bytes_v17(
    bs: usize,
    sl: usize,
    u8: bool,
    cfg: &crate::v17::V17Config,
) -> u64 {
    let dim = cfg.dim as u64;
    let vocab = cfg.vocab as u64;
    let d_ff = cfg.mlp_hidden as u64;
    let n_phys = (cfg.num_entry + cfg.num_core + cfg.num_exit) as u64;
    let n_eff = cfg.effective_layers() as u64;
    let ce_chunk = cfg.chunked_ce_tokens.max(32) as u64;
    let head_params = vocab * dim;
    let per_block = dim * d_ff * 3 + dim * dim * 4;
    let total_core = head_params + n_phys * per_block + (dim * d_ff * 3 + dim * dim * 2);
    let opt = if u8 { 2u64 } else { 8u64 };
    let param_bytes = total_core * (4 + 4 + opt);
    let bs = bs as u64;
    let sl = sl as u64;
    let act = n_eff * bs * sl * dim * 4 + bs * sl * (dim * 14 + d_ff * 3) * 4;
    let loss = (bs * sl).min(ce_chunk) * vocab * 4;
    // DeltaNet chunked-WY scratch and activations.
    let extra = (bs * cfg.n_heads as u64 * (sl / cfg.deltanet_chunk as u64)) * 64 * 64 * 4 * 3
        + bs * sl * dim * 4 * 6;
    let workspace = (ALLOCATOR_RESERVE_GB * 1024.0 * 1024.0 * 1024.0) as u64;
    param_bytes + act + loss + extra + workspace
}

impl Client {
    pub(crate) fn recommend_batch_size_v17(
        &self,
        sl: usize,
        force_mode: Option<&str>,
        cfg: &crate::v17::V17Config,
    ) -> usize {
        let u8 = force_mode == Some("adamw8bit");
        let budget = (self.vram_budget_gb.max(0.0) * 1024.0 * 1024.0 * 1024.0) as u64;
        let mut best = 1usize;
        for &bs in ALLOWED_BATCH_SIZES {
            if estimate_vram_bytes_v17(bs, sl, u8, cfg) <= budget {
                best = bs;
            } else {
                break;
            }
        }
        best
    }

    pub(crate) fn spk3_header(&self) -> String {
        let local = std::env::var("CROWDGPT_DELTA_CODEC")
            .map(|v| !v.is_empty())
            .unwrap_or(false);
        if self.sparse_container == "sk2" && !local {
            crate::v17::V17_SPK3_TAG.to_string()
        } else {
            String::new()
        }
    }

    pub(crate) fn recommend_batch_size(&self, sl: usize, force_mode: Option<&str>) -> usize {
        let u8 = force_mode == Some("adamw8bit");
        let budget = (self.vram_budget_gb.max(0.0) * 1024.0 * 1024.0 * 1024.0) as u64;
        let mut best = 1usize;
        for &bs in ALLOWED_BATCH_SIZES {
            if estimate_vram_bytes(bs, sl, u8) <= budget {
                best = bs;
            } else {
                break;
            }
        }
        best
    }

    /// Kept apart from the Python client's entry for the same card. The two
    /// engines train at different speeds, and one shared estimate oversizes
    /// the slower one's tasks.
    pub(crate) fn throughput_key(&self) -> String {
        format!("RS-{}|{}", self.backend_kind.header_name(), self.gpu_name)
    }

    /// Measured training throughput for this device by precision
    /// (`"bf16"`, `"fp32"`), from `throughput.json`.
    pub(crate) fn tokens_per_sec_by_precision(&self) -> BTreeMap<String, f64> {
        let data = load_throughput(&self.state_dir);
        let mut out = BTreeMap::new();
        let Some(dev) = data
            .get("devices")
            .and_then(|d| d.get(self.throughput_key()))
            .and_then(|d| d.as_object())
        else {
            return out;
        };
        for (mode, v) in dev {
            if let Some(r) = v.get("tok_s").and_then(|x| x.as_f64())
                && r.is_finite()
                && r > 0.0
            {
                out.insert(mode.clone(), r);
            }
        }
        out
    }

    /// The legacy `X-Client-Tokens-Per-Sec` value, as the Python client
    /// computes it: the fp32 rate when this client trains in fp32 (a stale bf16
    /// rate must not pin it, #338), otherwise the slower of the measured rates.
    pub(crate) fn reported_tokens_per_sec(&self) -> Option<f64> {
        let rates = self.tokens_per_sec_by_precision();
        if self.precision == Precision::Fp32 {
            return rates.get("fp32").copied();
        }
        rates.values().copied().reduce(f64::min)
    }

    pub(crate) fn hardware_headers(&self) -> Vec<(String, String)> {
        let bs_est = self.recommend_batch_size(MAX_SEQ_LEN, None);
        let declared = if self.bs_declared > 0 {
            self.bs_declared
        } else {
            bs_est
        };
        let v17_cfg = crate::v17::V17Config::default();
        let bs_v17 = self.recommend_batch_size_v17(MAX_SEQ_LEN_V17, None, &v17_cfg);
        let declared_v17 = if self.bs_declared_v17 > 0 {
            self.bs_declared_v17
        } else {
            bs_v17
        };
        let mut h = vec![
            (
                "X-Client-Backend".into(),
                self.backend_kind.header_name().into(),
            ),
            ("X-Client-Batch-Size".into(), bs_est.to_string()),
            ("X-Client-Batch-Size-Declared".into(), declared.to_string()),
            ("X-Client-Batch-Size-V17".into(), bs_v17.to_string()),
            (
                "X-Client-Batch-Size-Declared-V17".into(),
                declared_v17.to_string(),
            ),
            (
                "X-Client-Oom-Downscales".into(),
                self.bs_downscales.to_string(),
            ),
            (
                "X-Client-Vram-Gb".into(),
                format!("{:.2}", self.vram_budget_gb),
            ),
            ("X-Client-Gpu-Name".into(), self.gpu_name.clone()),
            ("X-Client-Autocast".into(), self.precision.label().into()),
            ("X-Client-Optim".into(), "adamw32".into()),
            ("X-Client-Optim-Can-Fp32".into(), "1".into()),
            ("X-Client-Optim-Can-8bit".into(), "0".into()),
            (
                "X-Client-Engram".into(),
                if self.engram_active { "1" } else { "0" }.into(),
            ),
            ("X-Client-SPK3".into(), self.spk3_header()),
            ("X-Client-Delta-Codec".into(), "sparse".into()),
            ("X-Client-Engram-Codec".into(), "q4".into()),
            ("X-Client-Target-Lr".into(), "1".into()),
            ("X-Client-Target-Warmup".into(), "1".into()),
            ("X-Client-Compiled".into(), "0".into()),
            ("X-Client-Device".into(), self.device_id.clone()),
            ("X-Client-Compute-Cap".into(), self.compute_cap.clone()),
            ("X-Client-Version".into(), client_version().into()),
            ("X-Client-Model-Versions".into(), MODEL_VERSIONS.into()),
            ("X-Client-DeltaNet-Kernel".into(), DELTANET_KERNEL.into()),
            engine_header(),
        ];
        if let Some(tps) = self.reported_tokens_per_sec() {
            h.push(("X-Client-Tokens-Per-Sec".into(), format!("{tps:.0}")));
        }
        // Per-precision rates, so coordinators can size bf16 and fp32 pools apart.
        let by_prec = self.tokens_per_sec_by_precision();
        if let Some(r) = by_prec.get("bf16") {
            h.push(("X-Client-Tokens-Per-Sec-Bf16".into(), format!("{r:.0}")));
        }
        if let Some(r) = by_prec.get("fp32") {
            h.push(("X-Client-Tokens-Per-Sec-Fp32".into(), format!("{r:.0}")));
        }
        h
    }

    pub(crate) fn base_headers(&self, token: Option<&str>) -> Vec<(String, String)> {
        let mut h = Vec::new();
        if let Some(t) = token {
            h.push(("Authorization".into(), format!("Bearer {t}")));
        }
        h.push(("X-Client-Device".into(), self.device_id.clone()));
        h.push(("X-Client-Version".into(), client_version().into()));
        h.push(("X-Client-Engram-Codec".into(), "q4".into()));
        h.push(("X-Client-Model-Versions".into(), MODEL_VERSIONS.into()));
        h.push(("X-Client-DeltaNet-Kernel".into(), DELTANET_KERNEL.into()));
        h.push(engine_header());
        h
    }
}

pub(crate) fn prompt_line(prompt: &str) -> Option<String> {
    print!("{prompt}");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    if std::io::stdin().read_line(&mut line).is_err() {
        return None;
    }
    let line = line.trim_end_matches(['\r', '\n']).to_string();
    Some(line)
}

/// Read a line from the terminal without echoing it (for passwords). Echo is
/// restored before returning, even when the read fails.
pub(crate) fn prompt_password(prompt: &str) -> Option<String> {
    use std::os::fd::AsRawFd;
    let fd = std::io::stdin().as_raw_fd();
    let mut saved: libc::termios = unsafe { std::mem::zeroed() };
    let have_tty = unsafe { libc::tcgetattr(fd, &mut saved) } == 0;
    if have_tty {
        let mut quiet = saved;
        quiet.c_lflag &= !libc::ECHO;
        quiet.c_lflag |= libc::ECHONL;
        unsafe { libc::tcsetattr(fd, libc::TCSANOW, &quiet) };
    }
    let line = prompt_line(prompt);
    if have_tty {
        unsafe { libc::tcsetattr(fd, libc::TCSANOW, &saved) };
    }
    line
}

fn register_error_message(code: &str) -> &'static str {
    match code {
        "network" => "cannot reach the coordinator",
        "username_taken" => "that username is already taken",
        "email_taken" => "that email is already registered",
        "weak_password" => "the password is too weak (use at least 6 characters)",
        "invalid_input" => "the username, email, or password was rejected",
        "account_conflict" => "that username or email is already registered",
        "rate_limited" => "too many attempts; try again later",
        "server_error" => "the coordinator had a server error",
        _ => "the coordinator rejected the registration",
    }
}

fn run_register(cfg: &ClientConfig, http: &HttpClient) -> i32 {
    let username = cfg.user.as_deref().unwrap_or("").trim().to_string();
    let email = cfg
        .email
        .clone()
        .or_else(|| std::env::var("CROWDGPT_EMAIL").ok())
        .unwrap_or_default()
        .trim()
        .to_string();
    let mut password = cfg
        .password
        .clone()
        .or_else(|| std::env::var("CROWDGPT_PASSWORD").ok());
    if username.is_empty() {
        log_warn("[register] Registration needs --user.");
        return 2;
    }
    if email.is_empty() {
        log_warn("[register] Registration needs --email (or CROWDGPT_EMAIL).");
        return 2;
    }
    if !email.contains('@') {
        log_warn("[register] Registration email does not look valid.");
        return 2;
    }
    if password.is_none() {
        if !std::io::stdin().is_terminal() {
            log_warn(
                "[register] Registration needs --password or CROWDGPT_PASSWORD when stdin is not a terminal.",
            );
            return 2;
        }
        let Some(p) = prompt_password("Password: ") else {
            log_warn("Registration cancelled.");
            return 130;
        };
        let Some(c) = prompt_password("Confirm password: ") else {
            log_warn("Registration cancelled.");
            return 130;
        };
        if p != c {
            log_warn("Passwords do not match.");
            return 2;
        }
        password = Some(p);
    }
    let password = password.unwrap_or_default();
    if password.len() < 6 {
        log_warn("Password must be at least 6 characters.");
        return 2;
    }
    match net::do_register(http, &cfg.server, &username, &email, &password) {
        Ok(token) => {
            if let Err(e) = save_auth_token(&cfg.state_dir, &cfg.server, &username, &token, true) {
                log_warn(&format!(
                    "Account created, but the session could not be saved: {e}"
                ));
                log_info(&format!(
                    "Registered {username} on {}. Log in with --user/--password next time.",
                    cfg.server
                ));
                return 0;
            }
            log_info(&format!(
                "Registered {username} on {}. Session saved for headless training.",
                cfg.server
            ));
            0
        }
        Err(code) => {
            log_warn(&format!(
                "Registration failed: {}.",
                register_error_message(&code)
            ));
            1
        }
    }
}

fn run_login(cfg: &ClientConfig, http: &HttpClient) -> i32 {
    let username = cfg.user.as_deref().unwrap_or("").trim().to_string();
    let password = cfg
        .password
        .clone()
        .or_else(|| std::env::var("CROWDGPT_PASSWORD").ok());
    if username.is_empty() {
        log_warn("[login] Login needs --user.");
        return 2;
    }
    let password = match password {
        Some(p) => p,
        None => {
            if !std::io::stdin().is_terminal() {
                log_warn(
                    "[login] Login needs --password or CROWDGPT_PASSWORD when stdin is not a terminal.",
                );
                return 2;
            }
            match prompt_password("Password: ") {
                Some(p) => p,
                None => {
                    log_warn("Login cancelled.");
                    return 130;
                }
            }
        }
    };
    match net::do_login(http, &cfg.server, &username, &password) {
        Ok(token) => {
            if let Err(e) = save_auth_token(&cfg.state_dir, &cfg.server, &username, &token, true) {
                log_warn(&format!(
                    "Logged in, but the session could not be saved: {e}"
                ));
                return 1;
            }
            log_info(&format!(
                "Logged in as {username} on {}. Session saved for headless training.",
                cfg.server
            ));
            0
        }
        Err(code) => {
            let reason = if code == "network" {
                "cannot reach the coordinator"
            } else {
                "the coordinator rejected the login"
            };
            log_warn(&format!("Login failed: {reason}."));
            1
        }
    }
}

fn resolve_auth_token(cfg: &ClientConfig, http: &HttpClient) -> Result<Option<String>, i32> {
    if cfg.anon {
        return Ok(None);
    }
    let cli_token = cfg.token.clone().or_else(|| {
        std::env::var("CROWDGPT_TOKEN")
            .ok()
            .filter(|s| !s.is_empty())
    });
    if let Some(t) = cli_token.filter(|s| !s.is_empty()) {
        return Ok(Some(t));
    }
    let user = cfg.user.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let password = cfg
        .password
        .clone()
        .or_else(|| std::env::var("CROWDGPT_PASSWORD").ok())
        .filter(|s| !s.is_empty());
    if let Some(u) = user {
        if let Some(p) = password {
            match net::do_login(http, &cfg.server, u, &p) {
                Ok(t) => return Ok(Some(t)),
                Err(code) => {
                    log_warn(&format!("[auth] login failed: {code}"));
                    return Err(2);
                }
            }
        }
        log_warn("[auth] --user requires --password or CROWDGPT_PASSWORD.");
        return Err(2);
    }
    if let Some(saved) = load_saved_auth(&cfg.state_dir) {
        let want = cfg.server.trim_end_matches('/');
        let got = saved.server.trim_end_matches('/');
        if got == want && !saved.token.is_empty() {
            if let Some(u) = saved.username.as_deref().filter(|u| !u.is_empty()) {
                log_info(&format!("[auth] using the saved session for {u}"));
            }
            return Ok(Some(saved.token));
        }
    }
    log_warn(
        "[auth] no saved session for this server; run --login, --register or pass --user/--password.",
    );
    Err(2)
}

fn is_unified_memory(total_bytes: u64) -> bool {
    // ROCm APUs expose most of system RAM as "VRAM". Treat a device whose
    // total memory is >= 80% of physical RAM as unified memory.
    crate::backend::ram_total_bytes().is_some_and(|ram| total_bytes as f64 >= 0.8 * ram as f64)
}

/// Choose fp32 or bf16, matching `_pick_autocast` plus local overrides.
/// CUDA and ROCm default to bf16 (the official client's bf16 autocast path);
/// Metal defaults to fp32 like the Python MPS client. `CROWDGPT_DTYPE` or
/// `--dtype` can force either mode.
fn resolve_precision(cfg: &ClientConfig, kind: BackendKind, gpu: &Device) -> Result<Precision> {
    let forced = cfg
        .dtype
        .clone()
        .or_else(|| std::env::var("CROWDGPT_DTYPE").ok())
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let want = match forced.as_str() {
        "" | "auto" => match kind {
            BackendKind::Cuda | BackendKind::Rocm => Precision::Bf16,
            BackendKind::Metal => Precision::Fp32,
        },
        "bf16" | "bfloat16" => Precision::Bf16,
        "fp32" | "float32" => Precision::Fp32,
        other => anyhow::bail!("unknown dtype {other:?} (expected auto|fp32|bf16)"),
    };
    if want == Precision::Bf16 && !gpu.supports_bf16() {
        return Ok(Precision::Fp32);
    }
    Ok(want)
}

pub fn run_client(cfg: ClientConfig) -> Result<i32> {
    ensure_dir(&cfg.state_dir)?;
    let http = HttpClient::new();
    if cfg.register {
        return Ok(run_register(&cfg, &http));
    }
    if cfg.login {
        return Ok(run_login(&cfg, &http));
    }
    let token = match resolve_auth_token(&cfg, &http) {
        Ok(t) => t,
        Err(code) => return Ok(code),
    };
    let gpu = Device::new().context("GPU initialisation failed")?;
    let backend_kind = gpu.kind();
    let gpu_name = gpu.name();
    let compute_cap = match (backend_kind, gpu.compute_capability()) {
        (BackendKind::Cuda, Some((maj, min))) => format!("sm_{maj}{min}"),
        _ => String::new(),
    };
    let precision = resolve_precision(&cfg, backend_kind, &gpu)?;
    let (free_gb, total_gb) = gpu.mem_info_gb();
    let mut budget_gb =
        ((free_gb.min(total_gb) - SAFETY_MARGIN_GB - ALLOCATOR_RESERVE_GB).max(0.25) * 100.0)
            .round()
            / 100.0;
    let unified = is_unified_memory((total_gb * 1024.0f64.powi(3)) as u64);
    if backend_kind == BackendKind::Rocm
        && !unified
        && let Ok(frac) = std::env::var("CROWDGPT_ROCM_VRAM_FRACTION")
        && let Ok(f) = frac.trim().parse::<f64>()
        && (0.5..=1.0).contains(&f)
    {
        budget_gb = (budget_gb * f * 100.0).round() / 100.0;
    }
    if cfg.vram_gb > 0.0 {
        budget_gb = (budget_gb.min(cfg.vram_gb) * 100.0).round() / 100.0;
    }
    let device_id = load_or_create_device_id(&cfg.state_dir);
    let engram_active =
        !cfg.no_engram && std::env::var("CROWDGPT_ENGRAM").unwrap_or_else(|_| "1".into()) == "1";
    let sparse_container = {
        let raw = if !cfg.sparse_container.is_empty() {
            cfg.sparse_container.trim().to_ascii_lowercase()
        } else {
            std::env::var("CROWDGPT_SPARSE_CONTAINER")
                .unwrap_or_else(|_| "sk2".into())
                .trim()
                .to_ascii_lowercase()
        };
        if raw == "sk1" {
            "sk1".to_string()
        } else {
            "sk2".to_string()
        }
    };
    let state_dir = cfg.state_dir.clone();
    let mut client = Client {
        cfg,
        http,
        gpu,
        backend_kind,
        precision,
        device_id,
        gpu_name,
        compute_cap,
        vram_budget_gb: budget_gb,
        engram_active,
        state_dir,
        auth_backoff_last: 0.0,
        auth_backoff_s: 30.0,
        server_codec: ServerCodec::default(),
        bs_declared: 0,
        bs_declared_v17: 0,
        bs_downscales: 0,
        sparse_container,
    };
    log_info(&format!(
        "[client] v{} {} {} | autocast {} | budget {:.2} GB | engram {} | device {}…",
        client_version(),
        backend_kind.label(),
        client.gpu_name,
        client.precision.label(),
        client.vram_budget_gb,
        if client.engram_active { "on" } else { "off" },
        &client.device_id[..client.device_id.len().min(8)]
    ));
    if client.cfg.dry_run {
        log_info("Dry run: fetching task metadata...");
        let md = net::fetch_task_metadata(&mut client, token.as_deref(), None)?;
        return match md {
            Some(v) => {
                log_info(&format!(
                    "Task metadata OK: {}",
                    v.get("status")
                        .map(value_str)
                        .unwrap_or_else(|| "task available".into())
                ));
                Ok(0)
            }
            None => Ok(5),
        };
    }
    let max_rounds = if client.cfg.rounds > 0 {
        client.cfg.rounds
    } else {
        0
    };
    host::install_stop_handlers();
    let mut round_count = 0usize;
    let mut fails = 0usize;
    while max_rounds == 0 || round_count < max_rounds {
        if host::stop_requested() {
            break;
        }
        round_count += 1;
        if max_rounds > 0 {
            log_info(&format!("Round {round_count}/{max_rounds}"));
        } else {
            log_info(&format!("Round {round_count}"));
        }
        let res = round::run_single_round(&mut client, token.as_deref());
        match res {
            Ok(()) => fails = 0,
            Err(e) => {
                fails += 1;
                if let Some(ce) = e.downcast_ref::<ClientError>() {
                    match ce {
                        ClientError::CoordinatorRejected { .. } => return Err(e),
                        ClientError::CohortAbort(_) => return Err(e),
                        ClientError::UploadUnconfirmed(_) => {
                            log_warn(&format!("Round failed: {e}"));
                        }
                    }
                } else if host::stop_requested() {
                    log_info(&format!("Round stopped: {e:#}"));
                } else {
                    log_warn(&format!("Round failed: {e:#}"));
                }
            }
        }
        if host::stop_requested() || (max_rounds > 0 && round_count >= max_rounds) {
            break;
        }
        const ROUND_WAIT_S: u64 = 10;
        log_info(&host::round_end_line(fails, ROUND_WAIT_S));
        if !net::interruptible_sleep(ROUND_WAIT_S as f64, None) {
            break;
        }
    }
    Ok(0)
}

pub(crate) fn value_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

// Keep BTreeMap import used for deterministic JSON output in tests/debug.
#[allow(dead_code)]
pub(crate) fn sorted_json_obj(v: &Value) -> BTreeMap<String, Value> {
    v.as_object()
        .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_comes_from_the_python_client_when_it_is_a_plain_version() {
        assert_eq!(version_from(Some("4.57")), "4.57");
        assert_eq!(version_from(Some(" 4.57.1 ")), "4.57.1");
        for bad in [
            None,
            Some(""),
            Some("4..5"),
            Some("4.5a"),
            Some("4.5\nX"),
            Some("1.2.3.4.5.6.7.8.9"),
        ] {
            assert_eq!(version_from(bad), CLIENT_VERSION, "{bad:?}");
        }
    }

    #[test]
    fn engine_header_names_crowdgpt_rs_and_its_version() {
        let (name, value) = engine_header();
        assert_eq!(name, "X-Client-Engine");
        assert_eq!(value, format!("crowdgpt-rs/{}", env!("CARGO_PKG_VERSION")));
        // What the coordinator keeps: lowercase letters, digits and ._/-
        assert!(
            value
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || "._/-".contains(c))
        );
    }
}
