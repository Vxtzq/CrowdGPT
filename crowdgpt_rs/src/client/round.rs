//! One volunteer round: wait for the coordinator, fetch metadata/weights, stream
//! the dataset, train a task (cohort cross-check or solo), encode the delta and
//! upload it, with the heartbeat refusal conversion.

use anyhow::{Result, anyhow, bail};
use rayon::prelude::*;
use serde_json::{Map, Value, json};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::backend::Precision;
use crate::client::hf::fetch_weights_from_hf;
use crate::client::host::{self, Phase};
use crate::client::net::{
    Heartbeat, fetch_task, fetch_task_metadata, release_task, wait_for_round,
};
use crate::client::upload::upload_delta_file;
use crate::client::{
    CAL_MAX_MICRO_HARD, CAL_MIN_MICRO, CAL_TIME_BUDGET, Client, ClientError, DATASET_REPO_ID,
    DEFAULT_CLIENT_LR, MAX_TARGET_LR, MAX_TARGET_WARMUP_STEPS, NONFINITE_STEP_LIMIT, ServerCodec,
    THROUGHPUT_MIN_TRAIN_S, UPLOAD_BUFFER_MIN, err_cohort_abort, err_coordinator, hash_seed,
    log_info, log_warn, record_throughput, round_to,
};
use crate::data::StreamingShardDataset;
use crate::delta::{
    SparseConfig, SparseStats, build_spk1_block, build_spk2_block, build_spk3_block,
    engram_q4_encode_rows, f32_to_bf16, round_ties_even, select_rows_by_mass, write_delta_file,
    write_dense_delta_file, write_ngd1,
};
use crate::engine::Engine;
use crate::params::{DIM, EXPECTED_ENGRAM_NUMEL, EXPECTED_MODEL_NUMEL, FlatSafetensors, P};
use crate::v17::{V17_SPK3_TAG, V17Config, task_is_v17, v17_sizes};
use crate::v17_engine::V17Engine;

/// The training engine of a round: the v1.6 dense model or Crowd-v1.7.
enum TrainEngine {
    V16(Box<Engine>),
    /// `rows` > 1: the engine is built for one row and each micro-step runs the
    /// batch's rows one after another, each with `ls / rows`, as the official
    /// client's `_serial_v17_backward` does when a cohort batch exceeds the local
    /// estimate. Full equal-length windows give every row the same CE/MTP
    /// denominator, so the accumulated gradient is the full-batch gradient.
    V17 {
        eng: Box<V17Engine>,
        rows: usize,
    },
}

impl TrainEngine {
    fn configure_lr(&mut self, lr: f32, eng_lr: f32, warmup: u64, emb_beta: f32) {
        match self {
            TrainEngine::V16(e) => e.configure_lr(lr, eng_lr, warmup, emb_beta),
            TrainEngine::V17 { eng: e, .. } => e.configure_lr(lr, eng_lr, warmup, emb_beta),
        }
    }
    fn zero_grads(&mut self) -> Result<()> {
        match self {
            TrainEngine::V16(e) => e.zero_grads(),
            TrainEngine::V17 { eng: e, .. } => e.zero_grads(),
        }
    }
    /// One micro-step. Returns the loss the round reports: the training loss for
    /// v1.6, the next-token CE (without z-loss and MTP) for v1.7, as the
    /// official client reports it.
    fn micro_step(&mut self, x: &[i32], y: &[i32], ls: f32) -> Result<f32> {
        match self {
            TrainEngine::V16(e) => e.micro_step(x, y, ls),
            TrainEngine::V17 { eng: e, rows } => {
                let rows = (*rows).max(1);
                if rows == 1 {
                    e.micro_step(x, y, ls)?;
                    return Ok(e.last_ce);
                }
                if !x.len().is_multiple_of(rows) || y.len() != x.len() {
                    bail!(
                        "batch of {} tokens does not split into {rows} rows",
                        x.len()
                    );
                }
                let n = x.len() / rows;
                let mut ce = 0.0f64;
                for r in 0..rows {
                    e.micro_step(
                        &x[r * n..(r + 1) * n],
                        &y[r * n..(r + 1) * n],
                        ls / rows as f32,
                    )?;
                    ce += e.last_ce as f64;
                }
                Ok((ce / rows as f64) as f32)
            }
        }
    }
    fn window_end_scaled(
        &mut self,
        accum_count: usize,
        accum_target: usize,
    ) -> Result<(f64, f32, bool)> {
        match self {
            TrainEngine::V16(e) => e.window_end_scaled(accum_count, accum_target),
            TrainEngine::V17 { eng: e, .. } => e.window_end_scaled(accum_count, accum_target),
        }
    }
    fn sync_w_host(&mut self) -> Result<()> {
        match self {
            TrainEngine::V16(_) => Ok(()),
            TrainEngine::V17 { eng: e, .. } => e.sync_w_host(),
        }
    }
    fn w_host(&self) -> &[f32] {
        match self {
            TrainEngine::V16(e) => &e.w_host,
            TrainEngine::V17 { eng: e, .. } => &e.w_host,
        }
    }
    fn engram_table(&self) -> Option<&[f32]> {
        match self {
            TrainEngine::V16(e) => e.use_engram.then_some(&e.engram_table[..]),
            TrainEngine::V17 { eng: e, .. } => e.use_engram.then_some(&e.engram_table[..]),
        }
    }
    fn engram_dim(&self) -> usize {
        match self {
            TrainEngine::V16(_) => DIM,
            TrainEngine::V17 { eng: e, .. } => e.cfg.engram_dim,
        }
    }
    /// Server parameters in flat order, with their weight-decay flag.
    fn params(&self) -> &[(P, bool)] {
        match self {
            TrainEngine::V16(e) => &e.params.offs.all,
            TrainEngine::V17 { eng: e, .. } => &e.offs.all,
        }
    }
    fn spk3_ranges(&self) -> Option<Vec<(u32, u32)>> {
        match self {
            TrainEngine::V16(_) => None,
            TrainEngine::V17 { eng: e, .. } => Some(e.offs.spk3_ranges()),
        }
    }
}

struct TaskMeta {
    tid: String,
    sl: usize,
    cohort_mode: bool,
    cc_seed: Option<i64>,
    cc_steps: Option<u64>,
    cc_bs: Option<usize>,
    cc_accum: Option<usize>,
    cc_autocast: Option<String>,
    cc_optim: String,
    lr: f64,
    lr_from_server: bool,
    warmup: u64,
    created_at: Option<f64>,
}

fn value_string_lower(v: Option<&Value>) -> Option<String> {
    v.and_then(|x| x.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
}

fn value_as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

fn value_as_i64(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n
            .as_i64()
            .or_else(|| n.as_u64().and_then(|u| i64::try_from(u).ok()))
            .or_else(|| {
                n.as_f64()
                    .filter(|f| f.is_finite() && f.fract() == 0.0)
                    .map(|f| f as i64)
            }),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

fn parse_target_lr(md: &Value) -> (f64, bool) {
    let cc = md.get("crossCheck").and_then(|v| v.as_object());
    let raw = match cc.and_then(|o| o.get("targetLr")) {
        Some(v) => v,
        None => return (DEFAULT_CLIENT_LR, false),
    };
    if raw.is_boolean() {
        log_warn(&format!(
            "[COHORT] ignoring invalid targetLr={raw} — using {}",
            DEFAULT_CLIENT_LR
        ));
        return (DEFAULT_CLIENT_LR, false);
    }
    match value_as_f64(raw) {
        Some(val) if val.is_finite() && val > 0.0 && val <= MAX_TARGET_LR => (val, true),
        Some(_) => {
            log_warn(&format!(
                "[COHORT] ignoring out-of-range targetLr={raw} — using {}",
                DEFAULT_CLIENT_LR
            ));
            (DEFAULT_CLIENT_LR, false)
        }
        None => {
            log_warn(&format!(
                "[COHORT] ignoring invalid targetLr={raw} — using {}",
                DEFAULT_CLIENT_LR
            ));
            (DEFAULT_CLIENT_LR, false)
        }
    }
}

fn parse_target_warmup(md: &Value) -> (u64, bool) {
    let cc = md.get("crossCheck").and_then(|v| v.as_object());
    let raw = match cc.and_then(|o| o.get("targetWarmupSteps")) {
        Some(v) => v,
        None => return (0, false),
    };
    if raw.is_boolean() {
        log_warn(&format!(
            "[COHORT] ignoring invalid targetWarmupSteps={raw} — using 0"
        ));
        return (0, false);
    }
    let val = value_as_i64(raw);
    match val {
        Some(v) if (0..=MAX_TARGET_WARMUP_STEPS).contains(&v) => (v as u64, true),
        Some(_) => {
            log_warn(&format!(
                "[COHORT] ignoring out-of-range targetWarmupSteps={raw} — using 0"
            ));
            (0, false)
        }
        None => {
            log_warn(&format!(
                "[COHORT] ignoring invalid targetWarmupSteps={raw} — using 0"
            ));
            (0, false)
        }
    }
}

/// Record the delta codec the coordinator asks for, logging when it changes.
fn update_server_codec(client: &mut Client, md: &Value) {
    let cross = md.get("crossCheck").and_then(|v| v.as_object());
    let srv_codec = value_string_lower(cross.and_then(|o| o.get("targetDeltaCodec")));
    let srv_engram = value_string_lower(cross.and_then(|o| o.get("targetEngramCodec")));
    let srv_control = value_string_lower(cross.and_then(|o| o.get("controlCodec")));
    let srv_frac = cross.and_then(|o| o.get("targetSparseFrac")).and_then(|v| {
        v.as_f64()
            .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
    });
    let old = client.server_codec.clone();
    if old.codec != srv_codec
        || old.frac != srv_frac
        || old.engram_codec != srv_engram
        || old.control_codec != srv_control
    {
        client.server_codec = ServerCodec {
            codec: srv_codec.clone(),
            frac: srv_frac,
            engram_codec: srv_engram.clone(),
            control_codec: srv_control.clone(),
        };
        if srv_codec.is_some() || srv_engram.is_some() {
            let mut msg = format!(
                "[CODEC] server asks for {}",
                srv_codec.as_deref().unwrap_or("default")
            );
            if let Some(f) = srv_frac {
                msg.push_str(&format!(" at {:.1}%", f * 100.0));
            }
            if let Some(e) = &srv_engram {
                msg.push_str(&format!(", engram {e}"));
            }
            log_info(&msg);
        }
    }
}

fn parse_task_meta(md: &Value) -> TaskMeta {
    let cross = md.get("crossCheck").and_then(|v| v.as_object());
    let mut cohort_mode = cross
        .and_then(|o| o.get("enabled"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let mut cc_seed = if cohort_mode {
        cross
            .and_then(|o| o.get("targetSeed"))
            .and_then(value_as_i64)
    } else {
        None
    };
    let mut cc_steps = if cohort_mode {
        cross
            .and_then(|o| o.get("targetLocalSteps"))
            .and_then(value_as_i64)
            .filter(|v| *v >= 0)
            .map(|v| v as u64)
    } else {
        None
    };
    let mut cc_bs = if cohort_mode {
        cross
            .and_then(|o| o.get("targetBatchSize"))
            .and_then(value_as_i64)
            // 0 is the server's per_client_bs mode: each member trains at its own bs.
            .filter(|v| *v >= 0)
            .map(|v| v as usize)
    } else {
        None
    };
    let mut cc_accum = if cohort_mode {
        cross
            .and_then(|o| o.get("targetAccumSteps"))
            .and_then(value_as_i64)
            .filter(|v| *v > 0)
            .map(|v| v as usize)
    } else {
        None
    };
    let mut cc_autocast = if cohort_mode {
        cross
            .and_then(|o| o.get("targetAutocast"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
    } else {
        None
    };
    let cc_optim = if cohort_mode {
        cross
            .and_then(|o| o.get("targetOptimizer"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "any".into())
    } else {
        "any".into()
    };
    if cohort_mode
        && (cc_seed.is_none()
            || cc_steps.is_none()
            || cc_bs.is_none()
            || cc_accum.is_none()
            || cc_autocast.is_none())
    {
        log_warn("Cross-check metadata incomplete; disabling cohort mode for this round");
        cohort_mode = false;
        cc_seed = None;
        cc_steps = None;
        cc_bs = None;
        cc_accum = None;
        cc_autocast = None;
    }
    let (lr, lr_from_server) = parse_target_lr(md);
    let (warmup, _) = parse_target_warmup(md);
    if cohort_mode {
        log_info(&format!(
            "[COHORT] ENABLED: seed={} steps={} bs_target={} accum={} autocast={} optim={} lr={} warmup={}",
            cc_seed.map(|v| v.to_string()).unwrap_or_default(),
            cc_steps.map(|v| v.to_string()).unwrap_or_default(),
            cc_bs.map(|v| v.to_string()).unwrap_or_default(),
            cc_accum.map(|v| v.to_string()).unwrap_or_default(),
            cc_autocast.clone().unwrap_or_default(),
            cc_optim,
            lr,
            warmup
        ));
    } else {
        log_info("[COHORT] disabled (server will use Krum for this shard)");
    }
    let created_at = md.get("createdAt").and_then(|v| match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    });
    let sl = md
        .get("modelConfig")
        .and_then(|mc| mc.get("maxSeqLen"))
        .and_then(value_as_i64)
        .filter(|v| *v > 0)
        .map(|v| v as usize)
        .unwrap_or(if crate::v17::task_is_v17(md) {
            crate::v17::V17Config::from_meta(md).max_seq
        } else {
            crate::params::MAX_SEQ
        });
    TaskMeta {
        tid: md
            .get("taskId")
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| v.to_string())
            })
            .unwrap_or_default(),
        sl,
        cohort_mode,
        cc_seed,
        cc_steps,
        cc_bs,
        cc_accum,
        cc_autocast,
        cc_optim,
        lr,
        lr_from_server,
        warmup,
        created_at,
    }
}

fn cohort_optimizer(target: &str) -> Result<Option<String>> {
    match target {
        "adamw_fp32" | "adamw32" => Ok(Some("adamw32".into())),
        "adamw8bit" | "adamw8" => Err(err_cohort_abort(
            "This task requires AdamW8bit. The selected backend cannot run it.",
        )),
        "" | "any" => Ok(None),
        other => {
            log_warn(&format!(
                "[COHORT] unknown targetOptimizer={other} — using native"
            ));
            Ok(None)
        }
    }
}

fn parse_emb_shared_at_ms() -> Option<f64> {
    let raw =
        std::env::var("CROWDGPT_EMB_SHARED_AT").unwrap_or_else(|_| "2026-12-05T18:00:00Z".into());
    let s = raw.trim();
    // Minimal ISO-8601 UTC parser: YYYY-MM-DDTHH:MM:SSZ
    let b = s.as_bytes();
    if b.len() < 20 {
        return None;
    }
    let num = |a: usize, z: usize| -> Option<i64> { s.get(a..z)?.parse::<i64>().ok() };
    let y = num(0, 4)?;
    let mo = num(5, 7)?;
    let d = num(8, 10)?;
    let hh = num(11, 13)?;
    let mm = num(14, 16)?;
    let ss = num(17, 19)?;
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || hh > 23 || mm > 59 || ss > 60 {
        return None;
    }
    // days from civil (Howard Hinnant).
    let y2 = if mo <= 2 { y - 1 } else { y };
    let era = if y2 >= 0 { y2 } else { y2 - 399 } / 400;
    let yoe = y2 - era * 400;
    let mp = (mo + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    let secs = days * 86400 + hh * 3600 + mm * 60 + ss;
    Some(secs as f64 * 1000.0)
}

/// Share of the embedding step's common part to keep: a set local
/// CROWDGPT_EMB_SHARED wins, then the server's modelConfig.embShared, then 0.1,
/// as in the Python client's projection.py.
fn emb_shared_value(env: Option<&str>, server: Option<f64>) -> f64 {
    let local = env.and_then(|v| {
        v.trim()
            .parse::<f64>()
            .ok()
            .filter(|x| x.is_finite())
            .map(|x| x.clamp(0.0, 1.0))
    });
    match env {
        Some(v) if !v.is_empty() => local.unwrap_or(0.1),
        _ => server
            .filter(|x| x.is_finite())
            .map(|x| x.clamp(0.0, 1.0))
            .unwrap_or(0.1),
    }
}

fn emb_shared_beta(created_ms: Option<f64>, server: Option<f64>) -> f32 {
    let env = std::env::var("CROWDGPT_EMB_SHARED").ok();
    let shared = emb_shared_value(env.as_deref(), server);
    if shared >= 1.0 {
        return 1.0;
    }
    let t0 = match parse_emb_shared_at_ms() {
        Some(t) => t,
        None => return 1.0,
    };
    match created_ms {
        Some(c) if c >= t0 => shared as f32,
        _ => 1.0,
    }
}

fn env_float_positive(name: &str, default: f64) -> f64 {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => v
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|x| x.is_finite() && *x > 0.0)
            .unwrap_or(default),
        _ => default,
    }
}

fn effective_codec(client: &Client) -> String {
    if let Ok(v) = std::env::var("CROWDGPT_DELTA_CODEC")
        && !v.is_empty()
    {
        return v.trim().to_ascii_lowercase();
    }
    match client.server_codec.codec.as_deref() {
        Some(c) if matches!(c, "off" | "sparse" | "ngd1") => c.to_string(),
        _ => "off".to_string(),
    }
}

fn effective_engram_codec(client: &Client) -> String {
    if let Ok(v) = std::env::var("CROWDGPT_ENGRAM_CODEC") {
        let l = v.trim().to_ascii_lowercase();
        if l == "bf16" || l == "q4" {
            return l;
        }
    }
    match client.server_codec.engram_codec.as_deref() {
        Some(c) if c == "bf16" || c == "q4" => c.to_string(),
        _ => "bf16".to_string(),
    }
}

fn parse_sparse_env_float(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn sparse_fraction(client: &Client) -> f64 {
    let local_env = std::env::var("CROWDGPT_DELTA_CODEC")
        .map(|v| !v.is_empty())
        .unwrap_or(false);
    let frac = if !local_env {
        if let Some(f) = client.server_codec.frac {
            if f.is_finite() && f > 0.0 && f <= 1.0 {
                (round_to(f, 6)).clamp(1e-9, 1.0)
            } else {
                0.02
            }
        } else {
            parse_sparse_env_float("CROWDGPT_SPARSE_FRAC", 0.02)
        }
    } else {
        parse_sparse_env_float("CROWDGPT_SPARSE_FRAC", 0.02)
    };
    if frac > 0.0 && frac <= 1.0 {
        frac
    } else {
        0.02
    }
}

fn sparse_min_entries() -> usize {
    std::env::var("CROWDGPT_SPARSE_MIN_ENTRIES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|v| *v >= 1)
        .unwrap_or(1)
}

fn now_unix_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

/// What a round trains on: the task metadata and the base weights.
struct RoundInputs {
    md: Value,
    meta: TaskMeta,
    optim_mode: Option<String>,
    model_base: FlatSafetensors,
    engram_base: Option<FlatSafetensors>,
}

/// Fetch the task metadata and its base weights, from Hugging Face when the
/// task points there and from the coordinator stream otherwise. `None` means
/// there is nothing to train this round.
fn load_task_and_weights(
    client: &mut Client,
    token: Option<&str>,
    hb: &Heartbeat,
) -> Result<Option<RoundInputs>> {
    log_info("Fetching task metadata...");
    let mut md = match fetch_task_metadata(client, token, Some(hb))? {
        Some(v) => v,
        None => return Ok(None),
    };
    update_server_codec(client, &md);
    let mut meta = parse_task_meta(&md);
    if meta.tid.is_empty() {
        return Ok(None);
    }
    hb.set_tid(Some(meta.tid.clone()));
    let mut optim_mode = cohort_optimizer(&meta.cc_optim)?;
    let mut model_base: Option<FlatSafetensors> = None;
    let mut engram_base: Option<FlatSafetensors> = None;
    let engram_active = client.engram_active;

    if client.cfg.use_hf_weights {
        let src = md
            .get("weights")
            .and_then(|w| w.get("source"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let v17_task = task_is_v17(&md);
        if src == "huggingface" {
            host::status(Phase::Downloading);
            log_info("Checking weights on Hugging Face...");
            let got = fetch_weights_from_hf(client, &md, Some(hb)).and_then(|(m, e)| {
                if engram_active && e.is_none() {
                    Err(anyhow!("Incomplete Hugging Face weights"))
                } else {
                    Ok((m, e))
                }
            });
            match got {
                Ok((m, e)) => {
                    model_base = Some(m);
                    engram_base = e;
                }
                Err(e) => {
                    if stopped(hb) {
                        return Ok(None);
                    }
                    if v17_task {
                        // The HF downloader already retries and resumes. Do not
                        // turn a failed pinned revision into a second /fl/task
                        // request streaming ~2 GB per peer from the coordinator
                        // (Python client 4.45, #400).
                        release_task(client, token, &meta.tid, Some(hb));
                        let msg = e.to_string();
                        let detail: String = msg
                            .split("https://")
                            .next()
                            .unwrap_or("")
                            .split("http://")
                            .next()
                            .unwrap_or("")
                            .chars()
                            .take(180)
                            .collect();
                        bail!(
                            "v1.7 Hugging Face weights failed ({detail}). Skipping coordinator download for this task."
                        );
                    }
                    log_warn(&format!("Hugging Face weight download failed: {e}"));
                    log_warn("Falling back to coordinator weight stream...");
                }
            }
        } else if v17_task {
            log_info("[CrowdV17] Task has no Hugging Face weights. Coordinator stream required.");
        }
    }
    if model_base.is_none() || (engram_active && engram_base.is_none()) {
        host::status(Phase::Downloading);
        log_info("Downloading weights from coordinator...");
        let fetched = fetch_task(client, token, Some(hb))?;
        let Some((md2, wb)) = fetched else {
            return Ok(None);
        };
        md = md2;
        update_server_codec(client, &md);
        meta = parse_task_meta(&md);
        hb.set_tid(Some(meta.tid.clone()));
        if meta.tid.is_empty() {
            log_warn("Coordinator task metadata missing taskId.");
            return Ok(None);
        }
        optim_mode = cohort_optimizer(&meta.cc_optim)?;
        let (model_numel, engram_numel) = if task_is_v17(&md) {
            v17_sizes(&md)
        } else {
            (EXPECTED_MODEL_NUMEL, EXPECTED_ENGRAM_NUMEL)
        };
        let (model_bytes, engram_bytes) = (model_numel * 2, engram_numel * 2);
        let needed = model_bytes + if engram_active { engram_bytes } else { 0 };
        if wb.len() < needed {
            bail!(
                "Incomplete coordinator payload: got {}, expected {needed}",
                wb.len()
            );
        }
        let mut wb = wb;
        let eng = if engram_active {
            let mut rest = wb.split_off(model_bytes);
            rest.truncate(engram_bytes);
            Some(FlatSafetensors::from_bf16_le_bytes(rest, engram_numel)?)
        } else {
            None
        };
        wb.truncate(model_bytes);
        let mb = FlatSafetensors::from_bf16_le_bytes(wb, model_numel)?;
        model_base = Some(mb);
        engram_base = eng;
    }
    let Some(model_base) = model_base else {
        bail!("no model weights were loaded");
    };
    Ok(Some(RoundInputs {
        md,
        meta,
        optim_mode,
        model_base,
        engram_base,
    }))
}

/// The precision for this round: the client's own, unless a cohort task asks
/// for another. `None` means the cohort needs bf16 and this GPU cannot run it.
fn round_precision(client: &Client, meta: &TaskMeta) -> Option<Precision> {
    let mut precision = client.precision;
    if meta.cohort_mode {
        match meta.cc_autocast.as_deref() {
            Some("bf16") => {
                if !client.gpu.supports_bf16() {
                    log_info(&format!(
                        "[COHORT] cannot reach bf16 on {} — aborting round",
                        client.backend_kind.label()
                    ));
                    return None;
                }
                precision = crate::backend::Precision::Bf16;
            }
            Some("fp32") => {
                if precision == crate::backend::Precision::Bf16 {
                    log_info("[COHORT] server requires fp32 — disabling autocast");
                }
                precision = crate::backend::Precision::Fp32;
            }
            _ => {}
        }
    }

    Some(precision)
}

/// Select the engram rows that carry most of the update mass and encode their
/// deltas with `engram_codec` (`q4` or `bf16`). Returns (row indices, bytes).
fn encode_engram_delta(
    engine: &TrainEngine,
    engram_base: Option<&FlatSafetensors>,
    engram_codec: &str,
) -> Result<(Vec<u32>, Vec<u8>)> {
    let mut engram_idx: Vec<u32> = Vec::new();
    let mut engram_vals: Vec<u8> = Vec::new();
    {
        if let (Some(eb), Some(table)) = (engram_base, engine.engram_table()) {
            let dim = engine.engram_dim();
            let nrows = table.len() / dim;
            if eb.numel() != table.len() {
                bail!(
                    "engram base has {} values, table {}",
                    eb.numel(),
                    table.len()
                );
            }
            let max_frac = parse_sparse_env_float("CROWDGPT_ENGRAM_DELTA_MAX_FRAC", 0.10);
            let mass_frac = parse_sparse_env_float("CROWDGPT_ENGRAM_DELTA_MASS", 0.995);
            let mut masses = vec![0.0f64; nrows];
            let chunk_rows = 8192usize;
            let mut base_buf = vec![0f32; chunk_rows * dim];
            let mut r0 = 0usize;
            while r0 < nrows {
                let cnt = chunk_rows.min(nrows - r0);
                eb.read_f32(r0 * dim, &mut base_buf[..cnt * dim])?;
                let trows = &table[r0 * dim..(r0 + cnt) * dim];
                masses[r0..r0 + cnt]
                    .par_iter_mut()
                    .zip(trows.par_chunks(dim))
                    .zip(base_buf[..cnt * dim].par_chunks(dim))
                    .for_each(|((m, trow), brow)| {
                        let mut acc = 0.0f64;
                        for d in 0..dim {
                            acc += (trow[d] - brow[d]).abs() as f64;
                        }
                        *m = acc;
                    });
                r0 += cnt;
            }
            let (selected, covered, omitted) = select_rows_by_mass(&masses, max_frac, mass_frac);
            if !selected.is_empty() {
                let n = selected.len();
                let row_bytes = if engram_codec == "q4" {
                    crate::delta::engram_q4_row_bytes(dim)
                } else {
                    dim * 2
                };
                log_info(&format!(
                    "[ENGRAM] {n} rows ({:.2}% of table, {:.1} MB {engram_codec}) cover {:.2}% of update mass{}",
                    n as f64 / nrows as f64 * 100.0,
                    n as f64 * row_bytes as f64 / 1024.0 / 1024.0,
                    covered * 100.0,
                    if omitted > 1e-4 {
                        format!(
                            " [cap {:.0}% cut {:.2}%]",
                            max_frac * 100.0,
                            omitted * 100.0
                        )
                    } else {
                        String::new()
                    }
                ));
                let mut rows_f32 = vec![0f32; n * dim];
                let mut b = vec![0f32; dim];
                for (k, &row) in selected.iter().enumerate() {
                    eb.read_f32(row * dim, &mut b)?;
                    let trow = &table[row * dim..(row + 1) * dim];
                    for d in 0..dim {
                        rows_f32[k * dim + d] = trow[d] - b[d];
                    }
                    engram_idx.push(row as u32);
                }
                if engram_codec == "q4" {
                    engram_vals = engram_q4_encode_rows(&rows_f32, n, dim)?;
                } else {
                    engram_vals = Vec::with_capacity(n * dim * 2);
                    for &v in &rows_f32 {
                        engram_vals.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                    }
                }
                log_info(&format!(
                    "[ENGRAM] uploading {} sparse row updates ({engram_codec})",
                    engram_idx.len()
                ));
            }
        }
    }
    Ok((engram_idx, engram_vals))
}

/// The encoded base-weight delta. The dense and NGD1 codecs are written
/// straight to the file, so for them `block` stays empty.
struct BaseDelta {
    codec: &'static str,
    block: Vec<u8>,
    meta: Map<String, Value>,
    sparse_stats: Option<SparseStats>,
    sparse_frac: f64,
}

/// Choose the base delta codec (`sparse`, `ngd1` or dense `off`) and build the
/// sparse block when that is the one chosen. NGD1 cannot carry engram rows.
fn encode_base_delta(
    client: &Client,
    engine: &TrainEngine,
    model_base: &FlatSafetensors,
    has_engram: bool,
    control_codec: Option<&str>,
) -> Result<BaseDelta> {
    let codec_want = effective_codec(client);
    if let Some(cc) = control_codec {
        // Crowd-v1.7 protected controls: only SPK3 at 1/16 over SK2 is defined.
        let frac = sparse_fraction(client);
        let ranges = engine.spk3_ranges();
        let local_codec = std::env::var("CROWDGPT_DELTA_CODEC")
            .map(|v| !v.is_empty())
            .unwrap_or(false);
        if cc != V17_SPK3_TAG
            || codec_want != "sparse"
            || (frac - 0.0625).abs() > 1e-12
            || client.sparse_container != "sk2"
            || local_codec
            || ranges.is_none()
        {
            bail!(
                "unsupported control codec or sparse configuration (controlCodec {cc}, codec {codec_want}, frac {frac}, container {})",
                client.sparse_container
            );
        }
        let (block, st) = build_spk3_block(engine.w_host(), model_base, &ranges.unwrap(), frac)?;
        let mut base_meta = Map::new();
        base_meta.insert("baseCodec".into(), json!("sparse"));
        base_meta.insert("baseBytes".into(), json!(block.len()));
        base_meta.insert("baseCount".into(), json!(st.emitted));
        return Ok(BaseDelta {
            codec: "sparse",
            block,
            meta: base_meta,
            sparse_stats: Some(st),
            sparse_frac: frac,
        });
    }
    let codec: &'static str;
    let mut block: Vec<u8> = Vec::new();
    let mut base_meta = Map::new();
    let mut sparse_stats = None;
    let mut sparse_frac_used = 0.0f64;
    if codec_want == "sparse" {
        codec = "sparse";
        sparse_frac_used = sparse_fraction(client);
        let cfg = SparseConfig::new(sparse_frac_used, sparse_min_entries(), true)
            .unwrap_or_else(|_| SparseConfig::default());
        if client.sparse_container == "sk1" {
            let (b, st) = build_spk1_block(engine.w_host(), model_base, engine.params(), &cfg)?;
            block = b;
            sparse_stats = Some(st);
        } else {
            let (b, st) = build_spk2_block(engine.w_host(), model_base, &cfg)?;
            block = b;
            sparse_stats = Some(st);
        }
        let st = sparse_stats.as_ref().unwrap();
        base_meta.insert("baseCodec".into(), json!("sparse"));
        base_meta.insert("baseBytes".into(), json!(block.len()));
        base_meta.insert("baseCount".into(), json!(st.emitted));
    } else if codec_want == "ngd1" && !has_engram {
        codec = "ngd1";
    } else {
        codec = "off";
    }
    Ok(BaseDelta {
        codec,
        block,
        meta: base_meta,
        sparse_stats,
        sparse_frac: sparse_frac_used,
    })
}

/// Write the submit header and the delta to `tmp_path`, removing the file if
/// writing fails, and log its size. Returns the file size in bytes.
#[allow(clippy::too_many_arguments)]
fn write_delta(
    tmp_path: &std::path::Path,
    header_bytes: &[u8],
    base: &BaseDelta,
    engine: &TrainEngine,
    model_base: &FlatSafetensors,
    engram_idx: &[u32],
    engram_vals: &[u8],
    sparse_container: &str,
) -> Result<u64> {
    let write_res: Result<u64> = (|| match base.codec {
        "sparse" => write_delta_file(
            tmp_path,
            header_bytes,
            &base.block,
            engram_idx,
            engram_vals,
            6,
        ),
        "ngd1" => {
            use std::io::Write;
            let mut f = std::fs::File::create(tmp_path)?;
            f.write_all(header_bytes)?;
            let params: Vec<(usize, usize)> = engine
                .params()
                .iter()
                .map(|(p, _)| (p.off, p.len))
                .collect();
            write_ngd1(&mut f, engine.w_host(), model_base, &params)?;
            f.flush()?;
            Ok(std::fs::metadata(tmp_path)?.len())
        }
        _ => write_dense_delta_file(
            tmp_path,
            header_bytes,
            engine.w_host(),
            model_base,
            engram_idx,
            engram_vals,
            6,
        ),
    })();
    let delta_size = match write_res {
        Ok(sz) => sz,
        Err(e) => {
            let _ = std::fs::remove_file(tmp_path);
            return Err(e);
        }
    };
    match base.codec {
        "sparse" => {
            if let Some(st) = base.sparse_stats.as_ref() {
                let m = if st.mass > 0.0 {
                    st.mass_sent / st.mass
                } else {
                    0.0
                };
                log_info(&format!(
                    "[CODEC] {} {:.1}%: {}/{} entries ({:.1}% of |delta|), {:.1} MB, 2-bit error {:.1}% of sent values",
                    sparse_container,
                    base.sparse_frac * 100.0,
                    st.emitted,
                    st.coords,
                    m * 100.0,
                    delta_size as f64 / 1024.0 / 1024.0,
                    st.quant_error() * 100.0
                ));
            }
        }
        "ngd1" => log_info(&format!(
            "[CODEC] ngd1 payload {:.1} MB",
            delta_size as f64 / 1024.0 / 1024.0
        )),
        _ => {}
    }
    Ok(delta_size)
}

pub fn run_single_round(client: &mut Client, token: Option<&str>) -> Result<()> {
    host::status(Phase::Waiting);
    let Some(rs) = wait_for_round(client, token)? else {
        // Only a stop signal ends the wait without a status.
        return Ok(());
    };
    let cr = rs.get("current_round").cloned().unwrap_or(json!(0));
    let headers = client.base_headers(token);
    let hb = Heartbeat::start(client.http.clone(), &client.cfg.server, &headers, cr);
    let res = run_round_with_heartbeat(client, token, &rs, &hb);
    let rejected = hb.close();
    match res {
        Ok(()) => {
            if let Some(r) = rejected {
                Err(err_coordinator(403, r))
            } else {
                Ok(())
            }
        }
        Err(e) => {
            let is_reject = matches!(
                e.downcast_ref::<ClientError>(),
                Some(ClientError::CoordinatorRejected { .. })
            );
            if is_reject {
                return Err(e);
            }
            if let Some(r) = rejected {
                Err(err_coordinator(
                    403,
                    format!("{r} (the round had also failed: {e})"),
                ))
            } else {
                Err(e)
            }
        }
    }
}

fn run_round_with_heartbeat(
    client: &mut Client,
    token: Option<&str>,
    rs: &Value,
    hb: &Heartbeat,
) -> Result<()> {
    let Some(RoundInputs {
        md,
        meta,
        optim_mode,
        model_base,
        engram_base,
    }) = load_task_and_weights(client, token, hb)?
    else {
        return Ok(());
    };
    let engram_active = client.engram_active;

    let Some(precision) = round_precision(client, &meta) else {
        return Ok(());
    };

    let sl = meta.sl;
    let beta = emb_shared_beta(
        meta.created_at,
        md.get("modelConfig")
            .and_then(|mc| mc.get("embShared"))
            .and_then(value_as_f64),
    );
    let dc = md
        .get("datasetConfig")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let sc = md.get("shardConfig").cloned().unwrap_or_else(|| json!({}));
    let repo_id = dc
        .get("repoId")
        .and_then(|v| v.as_str())
        .unwrap_or(DATASET_REPO_ID);
    let ci = dc.get("chunkIdx").and_then(|v| v.as_u64()).unwrap_or(0);
    let ss = dc
        .get("subChunkSize")
        .and_then(|v| v.as_u64())
        .unwrap_or(10 * 1024 * 1024) as usize;
    let tps = dc
        .get("tokensPerSample")
        .and_then(|v| v.as_u64())
        .unwrap_or((sl + 1) as u64) as usize;
    let mut slot = sc.get("slot").and_then(|v| v.as_i64()).unwrap_or(0);
    let is_v17 = task_is_v17(&md);
    let v17_cfg = is_v17.then(|| V17Config::from_meta(&md));
    let bs_est = match &v17_cfg {
        Some(cfg) => client.recommend_batch_size_v17(sl, optim_mode.as_deref(), cfg),
        None => client.recommend_batch_size(sl, optim_mode.as_deref()),
    };
    if is_v17 {
        client.bs_declared_v17 = bs_est;
    }
    client.bs_declared = bs_est;
    client.bs_downscales = 0;
    let bs = if meta.cohort_mode {
        meta.cc_bs.filter(|v| *v > 0).unwrap_or(bs_est)
    } else {
        bs_est
    };
    if meta.cohort_mode && bs > bs_est {
        log_info(&format!(
            "[COHORT] target bs={} exceeds local estimate (bs={bs_est}); using target bs",
            bs
        ));
    }

    if meta.cohort_mode {
        slot = meta.cc_seed.unwrap_or(0);
    }
    let mut ds = StreamingShardDataset::new(
        repo_id,
        ci,
        ss,
        tps,
        slot as u32,
        token.map(str::to_string),
        meta.cohort_mode,
        meta.cc_steps.unwrap_or(0),
        bs as u64,
        if crate::v17::task_is_v17(&md) {
            dc.get("tokenBytes")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(2)
        } else {
            dc.get("tokenBytes")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(4)
        },
    )?;
    if meta.cohort_mode {
        log_info(&format!(
            "[COHORT] chunk {}: reading bytes {}-{} of {} ({} windows for {} steps x bs {}, none repeated until all are read; same slice and order for all members)",
            ds.ci,
            ds.off,
            (ds.off + ds.sub_size as u64)
                .min(ds.chunk_size)
                .saturating_sub(1),
            ds.chunk_size,
            ds.n,
            meta.cc_steps.unwrap_or(0),
            bs
        ));
    }

    host::status(Phase::Preparing);
    log_info("Preparing model...");
    let force_lr = meta.cohort_mode && meta.lr_from_server;
    if force_lr
        && (std::env::var("CROWDGPT_CLIENT_LR").is_ok()
            || std::env::var("CROWDGPT_CLIENT_ENGRAM_LR").is_ok())
    {
        log_info(&format!(
            "[COHORT] honoring server targetLr={} (ignoring local CROWDGPT_CLIENT_*LR override)",
            meta.lr
        ));
    }
    let (base_lr, eng_lr) = if force_lr {
        (meta.lr, meta.lr)
    } else {
        (
            env_float_positive("CROWDGPT_CLIENT_LR", meta.lr),
            env_float_positive("CROWDGPT_CLIENT_ENGRAM_LR", meta.lr),
        )
    };
    let gpu = client.gpu.clone();
    let engram_arg = if engram_active {
        engram_base.as_ref()
    } else {
        None
    };
    let seed = meta.cc_seed.unwrap_or(1).max(1) as u64;
    // The previous round's buffers sit in the allocator cache: give them back first.
    gpu.trim_cache();
    let built = match &v17_cfg {
        Some(cfg) => {
            log_info("Model: Crowd-v1.7 (looped DeltaNet/GQA, engram, MTP)");
            // A cohort batch above the local estimate runs its rows serially.
            let rows = if meta.cohort_mode && bs > bs_est && bs > 1 {
                bs
            } else {
                1
            };
            if rows > 1 {
                log_info(&format!(
                    "[COHORT] bs={bs} exceeds the local estimate (bs={bs_est}): running the {rows} rows of each batch one after another"
                ));
            }
            V17Engine::new(
                gpu,
                cfg.clone(),
                &model_base,
                engram_arg,
                bs / rows,
                sl,
                seed,
                precision,
            )
            .map(|mut e| {
                // Buffers the engine plans from free memory stay within --vram-gb.
                if client.cfg.vram_gb > 0.0 {
                    e.set_mem_cap((client.cfg.vram_gb * 1024f64.powi(3)) as u64);
                }
                TrainEngine::V17 {
                    eng: Box::new(e),
                    rows,
                }
            })
        }
        None => Engine::from_flat(gpu, &model_base, engram_arg, bs, sl, seed, precision)
            .map(|e| TrainEngine::V16(Box::new(e))),
    };
    let mut engine = match built {
        Ok(e) => e,
        Err(e) => {
            if meta.cohort_mode {
                return Err(err_cohort_abort(format!(
                    "Insufficient memory to build the model at cohort batch size {bs}: {e}"
                )));
            }
            bail!("Insufficient memory to build the model at batch size {bs}: {e}");
        }
    };
    engine.configure_lr(base_lr as f32, eng_lr as f32, meta.warmup, beta);
    let mbt = bs * sl;
    let accum = match meta.cc_accum.filter(|_| meta.cohort_mode) {
        Some(a) => a.max(1),
        None => (round_ties_even(131072.0 / mbt as f64) as usize).max(1),
    };
    let ls = 1.0f32 / accum as f32;
    let cohort_steps = meta.cc_steps.unwrap_or(0) as usize;
    log_info(&format!(
        "Backend: {} | autocast: {} | bs={bs} | accum={accum} | lr={base_lr} | warmup={} | dtype={} | engram={} | optim=adamw32",
        client.backend_kind.header_name(),
        precision == crate::backend::Precision::Bf16,
        meta.warmup,
        precision.label(),
        if engram_active { "on" } else { "off" }
    ));

    // ---- Calibration (solo) / training ----
    let cs = Instant::now();
    let mut micro_step = 0usize;
    let mut tt = 0u64;
    let mut accum_count;
    let mut als;
    let mut round_loss_sum = 0.0f64;
    let mut round_loss_sq_sum = 0.0f64;
    let mut round_loss_count = 0usize;
    let mut last_step_loss: Option<f64> = None;
    let mut applied = 0usize;
    let mut skipped = 0usize;
    let mut last_stats = Instant::now() - Duration::from_secs(10);
    let hw_headers = client.hardware_headers();
    let server = client.cfg.server.clone();

    // A cohort peer that skips a step no longer matches the pool, so it stops
    // at the first one, as the Python client does.
    let nonfinite_limit = nonfinite_step_limit(meta.cohort_mode);
    let step_window_end = |engine: &mut TrainEngine,
                           accum_count: usize,
                           accum_target: usize,
                           applied: &mut usize,
                           skipped: &mut usize,
                           micro_step: usize|
     -> Result<bool> {
        let (_t, _norm, finite) = engine.window_end_scaled(accum_count, accum_target)?;
        if finite {
            *applied += 1;
            Ok(true)
        } else {
            *skipped += 1;
            log_warn(&format!(
                "Non-finite gradients at micro-step {micro_step}: optimizer step skipped ({}/{})",
                *skipped, nonfinite_limit
            ));
            Ok(*skipped < nonfinite_limit)
        }
    };

    let _training = host::Training::start();
    if meta.cohort_mode {
        log_info("[COHORT] training");
    } else {
        log_info("[CAL] calibrating");
    }
    let cal_max = CAL_MIN_MICRO.max(accum.min(CAL_MAX_MICRO_HARD));
    if !meta.cohort_mode {
        engine.zero_grads()?;
        let mut cal_count = 0usize;
        while micro_step < cal_max && cs.elapsed().as_secs_f64() < CAL_TIME_BUDGET {
            if stopped(hb) {
                interrupted();
                return Ok(());
            }
            if ds.needs_new_subchunk(bs) {
                ds.advance(Some(&server), "bf16", &hw_headers)?;
            }
            let seed = hash_seed("cal") + micro_step as u64;
            let (x, y) = ds.get_batch(bs, Some(seed), Some(micro_step))?;
            let raw = engine.micro_step(&x, &y, ls)?;
            let lval = raw as f64;
            micro_step += 1;
            cal_count += 1;
            tt += x.len() as u64;
            if lval.is_finite() {
                last_step_loss = Some(lval);
                round_loss_sum += lval;
                round_loss_sq_sum += lval * lval;
                round_loss_count += 1;
            }
            if last_stats.elapsed().as_secs_f64() >= 1.0 {
                last_stats = Instant::now();
                log_info(&format!(
                    "[CAL] step {micro_step} loss {:.4} tps {:.0}",
                    lval,
                    tt as f64 / cs.elapsed().as_secs_f64().max(0.001)
                ));
            }
        }
        if stopped(hb) {
            interrupted();
            return Ok(());
        }
        if cal_count > 0
            && !step_window_end(
                &mut engine,
                cal_count,
                accum,
                &mut applied,
                &mut skipped,
                micro_step,
            )?
        {
            abandon_nonfinite(client, token, &meta, hb, skipped);
            return Ok(());
        }
    }

    // Deadline for solo rounds (cohort rounds run exactly targetLocalSteps).
    let deadline: Option<Instant> = if meta.cohort_mode {
        log_info("[train] cohort training");
        None
    } else {
        let max_h = rs
            .get("max_round_hours")
            .and_then(|v| v.as_f64())
            .unwrap_or(2.0);
        let el_h = rs
            .get("round_elapsed_hours")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let rh = (max_h - el_h).max(0.1);
        let eta = cs.elapsed().as_secs_f64();
        let remaining = (rh * 3600.0 - eta - UPLOAD_BUFFER_MIN * 60.0).max(60.0);
        log_info("[train] training");
        Some(Instant::now() + Duration::from_secs_f64(remaining))
    };

    loop {
        if stopped(hb) {
            break;
        }
        if meta.cohort_mode {
            if micro_step >= cohort_steps {
                break;
            }
        } else if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            break;
        }
        engine.zero_grads()?;
        accum_count = 0;
        als = 0.0f64;
        for mi in 0..accum {
            if stopped(hb) {
                break;
            }
            if meta.cohort_mode {
                if micro_step >= cohort_steps {
                    break;
                }
            } else if let Some(dl) = deadline
                && Instant::now() >= dl
            {
                break;
            }
            if ds.needs_new_subchunk(bs) {
                ds.advance(Some(&server), "bf16", &hw_headers)?;
            }
            let seed = if meta.cohort_mode {
                None
            } else {
                Some(hash_seed("t") + micro_step as u64 * 1000 + mi as u64)
            };
            let (x, y) = ds.get_batch(bs, seed, Some(micro_step))?;
            let raw = engine.micro_step(&x, &y, ls)?;
            let lval = raw as f64;
            tt += x.len() as u64;
            accum_count += 1;
            micro_step += 1;
            if lval.is_finite() {
                als += lval;
                round_loss_sum += lval;
                round_loss_sq_sum += lval * lval;
                round_loss_count += 1;
                last_step_loss = Some(lval);
            }
            if last_stats.elapsed().as_secs_f64() >= 1.0 {
                last_stats = Instant::now();
                let elapsed = cs.elapsed().as_secs_f64();
                let (target, left) = host::train_progress(
                    micro_step,
                    meta.cohort_mode.then_some(cohort_steps),
                    elapsed,
                    deadline.map(|d| d.saturating_duration_since(Instant::now()).as_secs_f64()),
                );
                log_info(&host::train_line(
                    micro_step,
                    target,
                    als / accum_count.max(1) as f64,
                    tt as f64 / elapsed.max(0.001),
                    left,
                ));
            }
        }
        if stopped(hb) || accum_count == 0 {
            break;
        }
        if !step_window_end(
            &mut engine,
            accum_count,
            accum,
            &mut applied,
            &mut skipped,
            micro_step,
        )? {
            abandon_nonfinite(client, token, &meta, hb, skipped);
            return Ok(());
        }
    }

    let train_s = cs.elapsed().as_secs_f64();
    if tt > 0 && train_s >= THROUGHPUT_MIN_TRAIN_S {
        let key = client.throughput_key();
        if let Some(tps) =
            record_throughput(&client.state_dir, &key, precision.label(), tt, train_s)
        {
            let reported = client.reported_tokens_per_sec().unwrap_or(tps);
            log_info(&format!(
                "[THROUGHPUT] {:.0} tok/s this task ({}); reporting {:.0} tok/s to the coordinator",
                tt as f64 / train_s,
                precision.label(),
                reported
            ));
        }
    }
    if host::stop_requested() {
        interrupted();
        return Ok(());
    }
    if hb.should_stop() {
        log_info("Round ended before local training finished. Partial progress was not submitted.");
        return Ok(());
    }
    hb.set_tid(None);
    if meta.cohort_mode && micro_step != cohort_steps {
        log_info(&format!(
            "[COHORT] only completed {micro_step}/{cohort_steps} steps; aborting upload"
        ));
        return Ok(());
    }
    let (fl, fl_std) = if round_loss_count > 0 {
        let mean = round_loss_sum / round_loss_count as f64;
        let var = (round_loss_sq_sum / round_loss_count as f64 - mean * mean).max(0.0);
        (mean, var.sqrt())
    } else {
        (last_step_loss.unwrap_or(10.0), 0.0)
    };
    log_info(&format!(
        "Done: {micro_step} micro-steps, loss {fl:.4} ± {fl_std:.4} (mean of {round_loss_count}, last {})",
        last_step_loss
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "n/a".into())
    ));
    if skipped > 0 {
        log_info(&format!(
            "   {skipped} optimizer step(s) skipped for non-finite gradients"
        ));
    }
    engine.sync_w_host()?;
    let weights_finite = engine.w_host().par_iter().all(|v| v.is_finite())
        && engine
            .engram_table()
            .is_none_or(|t| t.par_iter().all(|v| v.is_finite()));
    if !weights_finite {
        log_warn(
            "The trained weights contain NaN/Inf; discarding this task without uploading (the coordinator bans the whole subnet for 24 h on a non-finite delta).",
        );
        return Ok(());
    }

    // ---- Engram sparse delta ----
    let engram_codec = effective_engram_codec(client);
    let (engram_idx, engram_vals) = encode_engram_delta(
        &engine,
        engram_base.as_ref().filter(|_| engram_active),
        &engram_codec,
    )?;
    let has_engram = !engram_idx.is_empty();
    let engram_sparse_count = engram_idx.len();

    // ---- Base delta codec ----
    let control_codec = md
        .get("crossCheck")
        .and_then(|c| c.get("controlCodec"))
        .and_then(|v| v.as_str())
        .filter(|v| !v.is_empty())
        .map(str::to_string);
    let base = encode_base_delta(
        client,
        &engine,
        &model_base,
        has_engram,
        control_codec.as_deref(),
    )?;
    let codec = base.codec;

    // ---- Submit metadata ----
    let diloco_inner: i64 = std::env::var("CROWDGPT_DILOCO_INNER")
        .ok()
        .and_then(|v| v.trim().parse::<i64>().ok())
        .unwrap_or(0);
    let mut obj = Map::new();
    obj.insert("taskId".into(), json!(meta.tid));
    let control_meta = control_codec.clone();
    obj.insert("loss".into(), json!(fl));
    obj.insert("localSteps".into(), json!(micro_step));
    obj.insert("tokensProcessed".into(), json!(tt));
    obj.insert("loraRank".into(), json!(0));
    obj.insert("isDelta".into(), json!(true));
    obj.insert("weightFormat".into(), json!("bf16"));
    obj.insert("hasEngram".into(), json!(has_engram));
    obj.insert("engramSparseCount".into(), json!(engram_sparse_count));
    obj.insert("engramCodec".into(), json!(engram_codec));
    obj.insert("deltaCodec".into(), json!(codec));
    for (k, v) in base.meta.clone() {
        obj.insert(k, v);
    }
    if let Some(cc) = control_meta {
        obj.insert("controlCodec".into(), json!(cc));
    }
    obj.insert("paradigm".into(), json!("backprop"));
    obj.insert(
        "deltaSchema".into(),
        json!(if beta < 1.0 { "embproj1" } else { "plain" }),
    );
    obj.insert("dilocoInner".into(), json!(diloco_inner));
    obj.insert("optimizerSteps".into(), json!(applied));
    obj.insert("accum".into(), json!(accum));
    obj.insert("crossCheckUsed".into(), json!(meta.cohort_mode));
    obj.insert(
        "actualSeed".into(),
        if meta.cohort_mode {
            json!(meta.cc_seed)
        } else {
            Value::Null
        },
    );
    obj.insert("actualSteps".into(), json!(micro_step));
    obj.insert("actualBatchSize".into(), json!(bs));
    obj.insert("declaredBatchSize".into(), json!(client.bs_declared));
    obj.insert("oomDownscales".into(), json!(client.bs_downscales));
    obj.insert(
        "lastLoss".into(),
        last_step_loss.map(Value::from).unwrap_or(Value::Null),
    );
    obj.insert("lossStd".into(), json!(fl_std));
    obj.insert("lossSamples".into(), json!(round_loss_count));
    let meta_val = Value::Object(obj);
    let pl = serde_json::to_string(&meta_val)?;
    let mut header_bytes = Vec::with_capacity(4 + pl.len());
    header_bytes.extend_from_slice(&(pl.len() as u32).to_le_bytes());
    header_bytes.extend_from_slice(pl.as_bytes());

    // ---- Write delta file ----
    let tmp_path = client.state_dir.join(format!(
        "delta-{}-{}.gz",
        std::process::id(),
        now_unix_nanos()
    ));
    let delta_size = write_delta(
        &tmp_path,
        &header_bytes,
        &base,
        &engine,
        &model_base,
        &engram_idx,
        &engram_vals,
        &client.sparse_container,
    )?;

    // Hand the delta to the uploader only if no refusal arrived before commit.
    if !hb.commit() {
        log_warn("Coordinator refused this client; delta discarded, no upload.");
        let _ = std::fs::remove_file(&tmp_path);
        return Ok(());
    }
    host::status(Phase::Uploading);
    upload_delta_file(client, token, &tmp_path, delta_size, &meta_val);
    Ok(())
}

fn nonfinite_step_limit(cohort_mode: bool) -> usize {
    if cohort_mode { 1 } else { NONFINITE_STEP_LIMIT }
}

/// Drop a task whose gradients went non-finite and hand it back to the
/// coordinator, so the pool does not wait for its timeout.
fn abandon_nonfinite(
    client: &Client,
    token: Option<&str>,
    meta: &TaskMeta,
    hb: &Heartbeat,
    skipped: usize,
) {
    if meta.cohort_mode {
        log_warn(
            "Training produced non-finite gradients in a cross-checked cohort; releasing this task without uploading to avoid diverging from pool peers.",
        );
    } else {
        log_warn(&format!(
            "Training produced non-finite gradients {skipped} times; abandoning this task without uploading (a NaN/Inf delta gets the whole subnet banned for 24 h)."
        ));
    }
    release_task(client, token, &meta.tid, Some(hb));
}

/// Whether training should stop: the round ended, or a stop signal came.
fn stopped(hb: &Heartbeat) -> bool {
    hb.should_stop() || host::stop_requested()
}

/// Logs why the task ends without a delta. A stop signal reads as in Burn.
fn interrupted() {
    if host::stop_requested() {
        log_info("Training interrupted. Partial progress was not submitted.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cohort_md(extra: Value) -> Value {
        let mut cc = json!({
            "enabled": true,
            "targetSeed": 42,
            "targetLocalSteps": 64,
            "targetBatchSize": 2,
            "targetAccumSteps": 32,
            "targetAutocast": "BF16",
        });
        for (k, v) in extra.as_object().unwrap() {
            cc[k] = v.clone();
        }
        json!({"taskId": "t-1", "crossCheck": cc})
    }

    #[test]
    fn solo_task_uses_defaults() {
        let m = parse_task_meta(&json!({"taskId": 17, "createdAt": "1700000000000"}));
        assert_eq!(m.tid, "17");
        assert!(!m.cohort_mode);
        assert_eq!(m.cc_seed, None);
        assert_eq!(m.cc_optim, "any");
        assert_eq!(
            (m.lr, m.lr_from_server, m.warmup),
            (DEFAULT_CLIENT_LR, false, 0)
        );
        assert_eq!(m.created_at, Some(1.7e12));
    }

    #[test]
    fn cohort_fields_parse_from_numbers_and_strings() {
        let m = parse_task_meta(&cohort_md(json!({
            "targetSeed": "7",
            "targetBatchSize": 4.0,
            "targetOptimizer": " AdamW_FP32 ",
            "targetLr": "3e-4",
            "targetWarmupSteps": 8,
        })));
        assert!(m.cohort_mode);
        assert_eq!(m.cc_seed, Some(7));
        assert_eq!(m.cc_steps, Some(64));
        assert_eq!(m.cc_bs, Some(4));
        assert_eq!(m.cc_accum, Some(32));
        assert_eq!(m.cc_autocast.as_deref(), Some("bf16"));
        assert_eq!(m.cc_optim, "adamw_fp32");
        assert_eq!((m.lr, m.lr_from_server, m.warmup), (3e-4, true, 8));
    }

    #[test]
    fn incomplete_cohort_falls_back_to_solo() {
        for missing in [
            "targetSeed",
            "targetLocalSteps",
            "targetBatchSize",
            "targetAccumSteps",
            "targetAutocast",
        ] {
            let mut md = cohort_md(json!({}));
            md["crossCheck"].as_object_mut().unwrap().remove(missing);
            let m = parse_task_meta(&md);
            assert!(
                !m.cohort_mode,
                "{missing} missing should disable cohort mode"
            );
            assert_eq!(
                (m.cc_seed, m.cc_steps, m.cc_bs, m.cc_accum),
                (None, None, None, None)
            );
            assert_eq!(m.cc_autocast, None);
        }
        // Negative sizes count as missing.
        assert!(!parse_task_meta(&cohort_md(json!({"targetBatchSize": -1}))).cohort_mode);
        assert!(!parse_task_meta(&cohort_md(json!({"targetLocalSteps": -1}))).cohort_mode);
    }

    #[test]
    fn emb_shared_follows_the_server_unless_set_locally() {
        assert_eq!(emb_shared_value(None, None), 0.1);
        assert_eq!(emb_shared_value(None, Some(1.0)), 1.0);
        assert_eq!(emb_shared_value(None, Some(0.05)), 0.05);
        assert_eq!(emb_shared_value(None, Some(3.0)), 1.0);
        assert_eq!(emb_shared_value(Some(""), Some(0.05)), 0.05);
        assert_eq!(emb_shared_value(Some("0.2"), Some(1.0)), 0.2);
        assert_eq!(emb_shared_value(Some("junk"), Some(1.0)), 0.1);
    }

    #[test]
    fn cohort_stops_at_the_first_non_finite_step() {
        assert_eq!(nonfinite_step_limit(true), 1);
        assert_eq!(nonfinite_step_limit(false), NONFINITE_STEP_LIMIT);
    }

    #[test]
    fn zero_target_batch_size_keeps_cohort_mode() {
        // The server's per_client_bs mode: every member picks its own bs.
        let m = parse_task_meta(&cohort_md(json!({"targetBatchSize": 0})));
        assert!(m.cohort_mode);
        assert_eq!(m.cc_bs, Some(0));
    }

    #[test]
    fn target_lr_rejects_invalid_values() {
        let lr = |v: Value| parse_target_lr(&json!({"crossCheck": {"targetLr": v}}));
        assert_eq!(lr(json!(5e-4)), (5e-4, true));
        assert_eq!(lr(json!(MAX_TARGET_LR)), (MAX_TARGET_LR, true));
        for bad in [
            json!(true),
            json!(0),
            json!(-1e-4),
            json!(0.5),
            json!("abc"),
            json!(null),
        ] {
            assert_eq!(
                lr(bad.clone()),
                (DEFAULT_CLIENT_LR, false),
                "targetLr={bad}"
            );
        }
        assert_eq!(parse_target_lr(&json!({})), (DEFAULT_CLIENT_LR, false));
    }

    #[test]
    fn target_warmup_rejects_invalid_values() {
        let w = |v: Value| parse_target_warmup(&json!({"crossCheck": {"targetWarmupSteps": v}}));
        assert_eq!(w(json!(0)), (0, true));
        assert_eq!(
            w(json!(MAX_TARGET_WARMUP_STEPS)),
            (MAX_TARGET_WARMUP_STEPS as u64, true)
        );
        assert_eq!(w(json!(4.0)), (4, true));
        assert_eq!(w(json!(" 6 ")), (6, true));
        for bad in [
            json!(MAX_TARGET_WARMUP_STEPS + 1),
            json!(-1),
            json!(2.5),
            json!(true),
            json!("x"),
        ] {
            assert_eq!(w(bad.clone()), (0, false), "targetWarmupSteps={bad}");
        }
    }

    #[test]
    fn cohort_optimizer_mapping() {
        assert_eq!(
            cohort_optimizer("adamw_fp32").unwrap().as_deref(),
            Some("adamw32")
        );
        assert_eq!(
            cohort_optimizer("adamw32").unwrap().as_deref(),
            Some("adamw32")
        );
        assert_eq!(cohort_optimizer("any").unwrap(), None);
        assert_eq!(cohort_optimizer("lion").unwrap(), None);
        let err = cohort_optimizer("adamw8bit").unwrap_err();
        assert!(matches!(
            err.downcast_ref::<ClientError>(),
            Some(ClientError::CohortAbort(_))
        ));
    }

    #[test]
    fn vram_estimate_grows_with_batch_size() {
        use crate::client::{ALLOWED_BATCH_SIZES, estimate_vram_bytes};
        let est: Vec<u64> = ALLOWED_BATCH_SIZES
            .iter()
            .map(|&bs| estimate_vram_bytes(bs, 2048, false))
            .collect();
        assert!(est.windows(2).all(|p| p[0] < p[1]));
        assert!(estimate_vram_bytes(2, 2048, true) < estimate_vram_bytes(2, 2048, false));
    }
}
