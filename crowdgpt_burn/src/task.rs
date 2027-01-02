//! One task between its weights and its upload, as client.py's `run_single_round_wrapper`
//! runs a pool's task: the pool's targets, the training, and the delta file it submits.

use std::error::Error;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use burn::tensor::Device;
use serde_json::{Value, json};

use crate::bench::ChunkArgs;
use crate::data::{self, Source, Windows};
use crate::devices::{self, Selector};
use crate::flat::Weights;
use crate::model::{Model, ModelConfig, PreviewCard, Schedule};
use crate::placement::{self, Choice, Placed};
use crate::upload::{self, DeltaFile, EngramCodec, EngramRows, Report};
use crate::view::Status;
use crate::weights::{self, Start};
use crate::{net, spk2};

const DATASET_REPO: &str = "Vxtzq/CrowdGPT";
/// `DEFAULT_CLIENT_LR` and `MAX_TARGET_LR`.
const LR: f64 = 1e-4;
const MAX_LR: f64 = 1e-2;
const MAX_WARMUP: u64 = 32;
/// `_emb_shared_beta`: tasks created from 2026-12-05T18:00:00Z on project the embedding's
/// shared shift, and say so with `deltaSchema`.
const EMB_SHARED_FROM_MS: f64 = 1_796_493_600_000.0;
/// `crowd_sparse.SparseConfig`'s default share of positions.
const SPARSE_FRAC: f64 = 0.02;
/// Tokens per optimizer update when the server sets no accumulation (`131072 / mbt`).
const TOKENS_PER_UPDATE: f64 = 131_072.0;

/// Why a task ends without a delta.
#[derive(Debug)]
pub enum Stop {
    /// This task only: client.py returns from the round, and the next one may do.
    Skip(String),
    /// This machine can't train the pool's tasks: client.py's `CohortAbort`, which stops training.
    Abort(String),
    Failed(Box<dyn Error + Send + Sync>),
}

impl fmt::Display for Stop {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Skip(reason) | Self::Abort(reason) => f.write_str(reason),
            Self::Failed(error) => error.fmt(f),
        }
    }
}

impl Stop {
    fn failed(error: impl Into<Box<dyn Error + Send + Sync>>) -> Self {
        Self::Failed(error.into())
    }
}

impl From<Box<dyn Error + Send + Sync>> for Stop {
    fn from(error: Box<dyn Error + Send + Sync>) -> Self {
        Self::Failed(error)
    }
}

impl From<io::Error> for Stop {
    fn from(error: io::Error) -> Self {
        Self::Failed(error.into())
    }
}

impl From<serde_json::Error> for Stop {
    fn from(error: serde_json::Error) -> Self {
        Self::Failed(error.into())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Codec {
    /// SPK2 over this share of the positions.
    Sparse(f64),
    /// Compact SPK2 stream plus all FP32 controls.
    Spk3,
    /// Dense bf16.
    Off,
}

/// A pool's task, from the metadata `/fl/task` gives.
pub struct Task {
    /// As the server gave it.
    pub id: Value,
    pub seed: u32,
    /// Micro-steps.
    pub steps: u64,
    pub batch: usize,
    /// Positions per row: a window less one.
    pub seq: usize,
    pub schedule: Schedule,
    pub codec: Codec,
    pub engram_codec: EngramCodec,
    pub config: ModelConfig,
    /// `crossCheck.targetAutocast`: fp32, bf16 or any.
    pub autocast: String,
    pub data: Source,
}

/// Python's `bool()` of a JSON value.
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

/// `_parse_target_lr`.
fn target_lr(raw: &Value) -> f64 {
    match raw {
        Value::Null => LR,
        Value::Number(number) => match number.as_f64() {
            Some(lr) if lr > 0.0 && lr <= MAX_LR => lr,
            _ => {
                log::info!("[COHORT] ignoring out-of-range targetLr={raw} — using {LR}");
                LR
            }
        },
        _ => {
            log::info!("[COHORT] ignoring invalid targetLr={raw} — using {LR}");
            LR
        }
    }
}

/// `_parse_target_warmup_steps`: a whole number, written as a float or not.
fn target_warmup(raw: &Value) -> u32 {
    let whole = match raw {
        Value::Null => return 0,
        Value::Number(number) => number.as_i64().or_else(|| {
            number
                .as_f64()
                .filter(|x| x.fract() == 0.0)
                .map(|x| x as i64)
        }),
        _ => None,
    };
    match whole {
        Some(steps) if (0..=MAX_WARMUP as i64).contains(&steps) => steps as u32,
        _ => {
            log::info!("[COHORT] ignoring invalid targetWarmupSteps={raw} — using 0");
            0
        }
    }
}

/// `_emb_shared_beta`: the share of the embedding's shared shift an update keeps.
fn emb_shared(created_ms: &Value) -> f64 {
    match created_ms.as_f64() {
        Some(created) if created >= EMB_SHARED_FROM_MS => Schedule::CLIENT.emb_shared,
        _ => 1.0,
    }
}

/// `_effective_codec` and `_sparse_config` without the environment's say. NGD1 is never
/// written: the server refuses it.
fn codec(name: &Value, frac: &Value) -> Codec {
    if !name
        .as_str()
        .is_some_and(|name| name.trim().eq_ignore_ascii_case("sparse"))
    {
        return Codec::Off;
    }
    // round(frac, 6), as `_sparse_config` keys it.
    let frac = frac
        .as_f64()
        .and_then(|frac| format!("{frac:.6}").parse().ok());
    Codec::Sparse(
        frac.filter(|frac| *frac > 0.0 && *frac <= 1.0)
            .unwrap_or(SPARSE_FRAC),
    )
}

/// The micro-steps per update client.py picks when the server sets none.
fn default_accum(batch: usize, seq: usize) -> usize {
    ((TOKENS_PER_UPDATE / (batch * seq) as f64).round_ties_even() as usize).max(1)
}

impl Task {
    /// `_parse_task_meta` and the checks `run_single_round_wrapper` makes before training.
    pub fn parse(task: &Value, config: ModelConfig) -> Result<Self, Stop> {
        Self::parse_for(task, config, false)
    }

    /// Parse a pool task; `allow_bf16` is whether this device advertises bf16.
    pub fn parse_for(task: &Value, config: ModelConfig, allow_bf16: bool) -> Result<Self, Stop> {
        let cross = &task["crossCheck"];
        // A saved task can bypass coordinator negotiation. Never load a new
        // architecture or silently encode a protected update as SPK2.
        if config.is_v17() {
            crate::v17::validate(task)?;
        } else if [
            task.get("modelVersion"),
            task["modelConfig"].get("modelVersion"),
        ]
        .into_iter()
        .flatten()
        .any(|v| !matches!(v.as_str(), Some("v1.6" | "1.6")))
            || task["modelConfig"]["architecture"] == "CrowdV17"
            || !cross["controlCodec"].is_null()
        {
            return Err(Stop::Abort(
                "This Burn training path only supports Crowd v1.6 without a control codec".into(),
            ));
        }
        if !truthy(&task["taskId"]) {
            return Err(Stop::Skip("the task has no taskId".into()));
        }
        let targets = [
            "targetSeed",
            "targetLocalSteps",
            "targetBatchSize",
            "targetAccumSteps",
            "targetAutocast",
        ];
        if !truthy(&cross["enabled"]) || targets.iter().any(|target| cross[target].is_null()) {
            return Err(Stop::Skip(
                "the task is not a pool's: crossCheck is off or incomplete".into(),
            ));
        }
        match cross["targetOptimizer"].as_str() {
            Some("adamw8bit" | "adamw8") => {
                return Err(Stop::Abort(
                    "This task requires AdamW8bit, which crowdgpt-burn cannot run.".into(),
                ));
            }
            None | Some("" | "any" | "adamw_fp32" | "adamw32") => {}
            Some(other) => {
                log::info!("[COHORT] unknown targetOptimizer={other:?} — using AdamW fp32")
            }
        }
        let autocast = match cross["targetAutocast"].as_str() {
            Some(value @ ("fp32" | "bf16" | "any")) => value.to_string(),
            _ => {
                return Err(Stop::Skip(format!(
                    "unsupported targetAutocast={}",
                    cross["targetAutocast"]
                )));
            }
        };
        if autocast == "bf16" && !allow_bf16 {
            return Err(Stop::Skip(
                "[COHORT] the pool trains in bf16, this device advertises fp32 only".into(),
            ));
        }
        let whole = |key: &str| {
            cross[key]
                .as_u64()
                .ok_or_else(|| Stop::failed(format!("crossCheck.{key} is not a whole number")))
        };
        let seed = u32::try_from(whole("targetSeed")?)
            .map_err(|_| Stop::failed("crossCheck.targetSeed is too large"))?;
        let steps = whole("targetLocalSteps")?;
        let batch = whole("targetBatchSize")? as usize;
        if batch == 0 {
            let reason =
                "The pool leaves the batch size to each client: crowdgpt-burn cannot pick one.";
            return Err(Stop::Abort(reason.into()));
        }

        let dataset = &task["datasetConfig"];
        let field = |key: &str, default: u64| match &dataset[key] {
            Value::Null => Ok(default),
            value => value
                .as_u64()
                .ok_or_else(|| Stop::failed(format!("datasetConfig.{key} is not a whole number"))),
        };
        let tokens_per_sample = field("tokensPerSample", config.max_seq_len as u64 + 1)? as usize;
        if !(2..=config.max_seq_len + 1).contains(&tokens_per_sample) {
            let reason =
                format!("datasetConfig.tokensPerSample {tokens_per_sample} doesn't fit the model");
            return Err(Stop::failed(reason));
        }
        let data = Source {
            token_format: crate::data::TokenFormat::from_width(field("tokenBytes", 4)?)?,
            repo_id: dataset["repoId"]
                .as_str()
                .unwrap_or(DATASET_REPO)
                .to_owned(),
            chunk: field("chunkIdx", 0)?,
            slice_bytes: field("subChunkSize", 10 << 20)?,
            tokens_per_sample,
            seed: seed.into(),
            steps,
            batch: batch as u64,
        };

        let accum = match &cross["targetAccumSteps"] {
            accum if truthy(accum) => whole("targetAccumSteps")? as usize,
            _ => default_accum(batch, config.max_seq_len),
        };
        let schedule = Schedule {
            accum,
            lr: target_lr(&cross["targetLr"]),
            warmup: target_warmup(&cross["targetWarmupSteps"]),
            emb_shared: if config.is_v17() && emb_shared(&task["createdAt"]) < 1.0 {
                task["modelConfig"]["embShared"].as_f64().unwrap()
            } else {
                emb_shared(&task["createdAt"])
            },
            ..Schedule::CLIENT
        };
        let codec = if cross["controlCodec"] == crate::spk3::TAG {
            Codec::Spk3
        } else {
            codec(&cross["targetDeltaCodec"], &cross["targetSparseFrac"])
        };
        let engram_codec = EngramCodec::from_server(&cross["targetEngramCodec"]);
        let id = task["taskId"].clone();
        Ok(Self {
            id,
            seed,
            steps,
            batch,
            seq: tokens_per_sample - 1,
            schedule,
            codec,
            engram_codec,
            config,
            autocast,
            data,
        })
    }

    /// `deltaSchema`: whether updates projected the embedding's shared shift.
    fn schema(&self) -> &'static str {
        if self.schedule.emb_shared < 1.0 {
            "embproj1"
        } else {
            "plain"
        }
    }
}

/// What training tells as it goes.
pub enum Event {
    /// Training begins, and later its delta file is written: client.py's `training` and
    /// `uploading` statuses.
    Status(Status),
    /// After each micro-step. `loss` is the mean of this update's micro-steps so far,
    /// `step_loss` the micro-step's own.
    Step {
        step: u64,
        steps: u64,
        loss: f64,
        step_loss: f64,
        tokens_per_sec: f64,
        seconds_left: f64,
    },
    /// A live preview batch, as client.py's `model_preview` event.
    Preview { step: u64, cards: Vec<PreviewCard> },
    /// The training's pace when it ends, stopped or not, unless it was abandoned: what
    /// `X-Client-Tokens-Per-Sec` reports.
    Trained { tokens: u64, seconds: f64 },
}

/// A task's delta file, ready to upload.
#[derive(Debug)]
pub struct Delta {
    pub path: PathBuf,
    pub bytes: u64,
    /// The submission's fields, which the upload sends besides the file.
    pub header: String,
}

/// The reported losses: finite ones only, as a NaN would poison the mean.
#[derive(Default)]
struct Losses {
    sum: f64,
    squares: f64,
    count: u64,
    last: Option<f64>,
}

impl Losses {
    fn push(&mut self, loss: f64) {
        if loss.is_finite() {
            self.sum += loss;
            self.squares += loss * loss;
            self.count += 1;
            self.last = Some(loss);
        }
    }

    /// Mean and population standard deviation; 10 without a finite loss.
    fn summary(&self) -> (f64, f64) {
        if self.count == 0 {
            return (10.0, 0.0);
        }
        let mean = self.sum / self.count as f64;
        (
            mean,
            (self.squares / self.count as f64 - mean * mean)
                .max(0.0)
                .sqrt(),
        )
    }
}

/// Where tasks train.
pub struct Trainer {
    pub device: Device,
    pub chunks: ChunkArgs,
    /// `memory_config["ram_gb"]`, after `--vram-gb`.
    pub memory_gb: f64,
    pub layout: Choice,
    /// Where delta files are written.
    pub dir: PathBuf,
}

// The task loop owns reporting, interruption, delta encoding and upload for both models.
enum Network {
    Legacy(Box<Model>),
    V17(Box<crate::v17::Trainer>),
}

impl Network {
    fn base_weights(&self) -> Vec<std::borrow::Cow<'_, [f32]>> {
        match self {
            Self::Legacy(m) => m.base_weights(),
            Self::V17(m) => m.base_weights(),
        }
    }

    fn engram(&self) -> Option<&crate::engram::Engram> {
        match self {
            Self::Legacy(m) => m.engram(),
            Self::V17(m) => Some(&m.table),
        }
    }

    fn updates(&self) -> u32 {
        match self {
            Self::Legacy(m) => m.updates(),
            Self::V17(m) => m.updates,
        }
    }

    fn skipped(&self) -> u32 {
        match self {
            Self::Legacy(m) => m.skipped(),
            Self::V17(_) => 0, // A non-finite value ends a v1.7 task immediately.
        }
    }
}

impl Trainer {
    /// Where `task` trains on this device.
    pub fn place(&self, task: &Task) -> Placed {
        self.layout.place(
            &task.config,
            self.memory_gb,
            devices::is_cpu(&self.device),
            task.batch,
            task.seq,
        )
    }

    /// Trains `task` from `start` on `windows` and writes its delta file. Asks `stop`
    /// before each micro-step.
    pub fn run(
        &self,
        task: &Task,
        start: &Start,
        mut windows: Windows,
        stop: impl Fn() -> bool,
        mut events: impl FnMut(Event),
    ) -> Result<Delta, Stop> {
        let (memory_gb, batch, seq) = (self.memory_gb, task.batch, task.seq);
        let mut weights = start.weights()?;
        let (mut model, declared, dtype_name) = if task.config.is_v17() {
            let model = crate::v17::Trainer::new(&mut weights, &self.device, task.schedule);
            (Network::V17(Box::new(model)), crate::v17::BATCH, "fp32")
        } else {
            let placed = self.place(task);
            if placed.predegraded {
                let estimate = placed.estimate;
                log::info!(
                    "[COHORT] target bs={batch} exceeds local estimate (bs={estimate}); pre-degrading the head placement"
                );
            }
            if !placed.layout.recompute {
                log::info!(
                    "[VRAM] activation checkpointing off: the {memory_gb:.1} GB budget leaves room for every layer's \
                 activations at bs {batch}, seq {seq}"
                );
            }
            let chunks = self.chunks.chunks(placed.loss_chunk);
            let layout = placement::describe(&placed.layout, task.config.n_layers);
            log::info!("Placement: {layout}, loss chunk {}", chunks.loss);
            let mut model = Model::new(
                task.config,
                seq,
                chunks,
                placed.layout,
                task.schedule,
                &self.device,
                &mut weights,
            );
            let dtype = match task.autocast.as_str() {
                "fp32" => burn::tensor::DType::F32,
                "bf16" if crate::model::autocast(&self.device) == "bf16" => {
                    burn::tensor::DType::BF16
                }
                "bf16" => {
                    return Err(Stop::Skip(
                        "[COHORT] the pool trains in bf16, this device cannot run it".into(),
                    ));
                }
                _ => crate::model::compute_dtype(&self.device),
            };
            model.set_dtype(dtype);
            (
                Network::Legacy(Box::new(model)),
                placed.estimate,
                if dtype == burn::tensor::DType::BF16 {
                    "bf16"
                } else {
                    "fp32"
                },
            )
        };
        if !weights.is_finished() {
            return Err(Stop::failed("the start weights are longer than the model"));
        }
        let Schedule {
            accum, lr, warmup, ..
        } = task.schedule;
        let engram = if model.engram().is_some() {
            "on"
        } else {
            "off"
        };
        let (seed, steps) = (task.seed, task.steps);
        log::info!(
            "Training: seed {seed}, {steps} micro-steps at batch {batch} | accum {accum} | lr {lr} | warmup {warmup} \
             | {dtype_name} | engram {engram}"
        );
        events(Event::Status(Status::Training));

        let started = Instant::now();
        let row_tokens = (task.batch * task.seq) as u64;
        let mut losses = Losses::default();
        let (mut update_loss, mut update_steps) = (0.0, 0_u32);
        let mut step = 0;
        while step < task.steps {
            if stop() {
                events(Event::Trained {
                    tokens: step * row_tokens,
                    seconds: started.elapsed().as_secs_f64(),
                });
                return Err(Stop::Skip(
                    "Training interrupted. Partial progress was not submitted.".into(),
                ));
            }
            let (inputs, targets) = windows.batch(step, task.batch);
            let want_preview = step == 0 || (step + 1) % 10 == 0;
            let (loss, cards) = match &mut model {
                Network::Legacy(m) => {
                    m.backward_with_preview(&inputs, &targets, task.batch, want_preview)
                }
                // A v1.7 step takes minutes, so the round mostly ends inside one: the pace
                // is reported then too, as at the top of the loop.
                Network::V17(m) => match m.backward(&inputs, &targets, task.batch, &stop) {
                    Ok(loss) => (loss, Vec::new()),
                    Err(Stop::Skip(reason)) if stop() => {
                        events(Event::Trained {
                            tokens: step * row_tokens,
                            seconds: started.elapsed().as_secs_f64(),
                        });
                        return Err(Stop::Skip(reason));
                    }
                    Err(error) => return Err(error),
                },
            };
            let loss = f64::from(loss);
            losses.push(loss);
            update_loss += if loss.is_finite() { loss } else { 0.0 };
            update_steps += 1;
            step += 1;

            let seconds = started.elapsed().as_secs_f64();
            events(Event::Step {
                step,
                steps: task.steps,
                loss: update_loss / f64::from(update_steps),
                step_loss: loss,
                tokens_per_sec: (step * row_tokens) as f64 / seconds.max(1.0),
                seconds_left: (task.steps - step) as f64 * seconds / step as f64,
            });
            if !cards.is_empty() {
                events(Event::Preview { step, cards });
            }
            if step % accum as u64 == 0 || step == task.steps {
                (update_loss, update_steps) = (0.0, 0);
                match &mut model {
                    Network::V17(m) => m.optimize()?,
                    Network::Legacy(m) => {
                        if !m.optimize() && m.abandoned() {
                            return Err(Stop::Skip(format!(
                                "Training produced non-finite gradients {} times; abandoning this task without \
                         uploading (a NaN/Inf delta gets the whole subnet banned for 24 h).",
                                m.skipped()
                            )));
                        }
                    }
                }
            }
        }
        let tokens = task.steps * row_tokens;
        events(Event::Trained {
            tokens,
            seconds: started.elapsed().as_secs_f64(),
        });

        let (loss, loss_std) = losses.summary();
        let last = losses
            .last
            .map_or("n/a".into(), |last| format!("{last:.4}"));
        let count = losses.count;
        log::info!(
            "Done: {} micro-steps, loss {loss:.4} ± {loss_std:.4} (mean of {count}, last {last})",
            task.steps
        );
        if model.skipped() > 0 {
            log::info!(
                "   {} optimizer step(s) skipped for non-finite gradients",
                model.skipped()
            );
        }
        let finite = |weights: &[f32]| weights.iter().all(|weight| weight.is_finite());
        let base_finite = model.base_weights().iter().all(|weights| finite(weights));
        if !base_finite || !model.engram().is_none_or(|engram| finite(engram.weights())) {
            return Err(Stop::Skip(
                "The trained weights contain NaN/Inf; discarding this task without uploading \
                 (the coordinator bans the whole subnet for 24 h on a non-finite delta)."
                    .into(),
            ));
        }
        events(Event::Status(Status::Uploading));

        let Value::Object(mut extra) = json!({
            "paradigm": "backprop",
            "deltaSchema": task.schema(),
            "dilocoInner": 0,
            "optimizerSteps": model.updates(),
            "accum": accum,
            "crossCheckUsed": true,
            "actualSeed": task.seed,
            "actualSteps": task.steps,
            "actualBatchSize": task.batch,
            "declaredBatchSize": declared,
            "oomDownscales": 0,
            "lastLoss": losses.last,
            "lossStd": loss_std,
            "lossSamples": losses.count,
        }) else {
            unreachable!("an object literal")
        };
        if task.codec == Codec::Spk3 {
            extra.insert("controlCodec".into(), crate::spk3::TAG.into());
        }
        let report = Report {
            task_id: task.id.clone(),
            loss,
            local_steps: task.steps,
            tokens,
            extra,
        };
        let (path, file) = create_delta(&self.dir)?;
        match write_delta(&model, start, task, &report, file) {
            Ok(header) => Ok(Delta {
                bytes: fs::metadata(&path)?.len(),
                path,
                header,
            }),
            Err(error) => {
                let _ = fs::remove_file(&path);
                Err(error)
            }
        }
    }
}

/// A new `delta-<pid>-<n>.gz` in `dir`.
fn create_delta(dir: &Path) -> io::Result<(PathBuf, File)> {
    fs::create_dir_all(dir)?;
    for n in 0.. {
        let path = dir.join(format!("delta-{}-{n}.gz", std::process::id()));
        match File::create_new(&path) {
            Ok(file) => return Ok((path, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    unreachable!("a free name")
}

/// The delta from `start` to `model`, in the task's codec; returns the header.
fn write_delta(
    model: &Network,
    start: &Start,
    task: &Task,
    report: &Report,
    file: File,
) -> Result<String, Stop> {
    let base = model.base_weights();
    let pieces = || base.iter().flat_map(|weights| weights.chunks(1 << 20));
    let read = |from: &mut Weights, len| from.take(len, |_| unreachable!("start weights are read"));
    let mut before = start.weights()?;
    let block = match task.codec {
        Codec::Spk3 => {
            let lengths: Vec<_> = base.iter().map(|p| p.len()).collect();
            let mut writer = crate::spk3::Writer::new(&lengths).map_err(Stop::Abort)?;
            for tensor in &base {
                let mut delta = read(&mut before, tensor.len());
                for (value, &new) in delta.iter_mut().zip(tensor.iter()) {
                    *value = new - *value;
                }
                writer.feed(&delta).map_err(Stop::Abort)?;
            }
            Some(writer.finish().map_err(Stop::Abort)?)
        }
        Codec::Sparse(frac) => {
            let mut writer = spk2::Writer::new(task.config.base_numel(), frac);
            for piece in pieces() {
                let old = read(&mut before, piece.len());
                writer.feed(
                    &piece
                        .iter()
                        .zip(&old)
                        .map(|(new, old)| new - old)
                        .collect::<Vec<_>>(),
                );
            }
            let (block, entries) = writer.finish();
            log::info!(
                "[CODEC] SPK2 {:.1}%: {entries} of {} positions",
                frac * 100.0,
                task.config.base_numel()
            );
            Some((block, entries))
        }
        Codec::Off => {
            pieces().for_each(|piece| drop(read(&mut before, piece.len())));
            None
        }
    };
    let none = || EngramRows {
        codec: task.engram_codec,
        ..EngramRows::default()
    };
    let engram = model.engram().map_or_else(none, |engram| {
        let old = read(&mut before, engram.weights().len());
        upload::engram_rows(
            engram.weights(),
            &old,
            engram.dim(),
            upload::ENGRAM_MAX_FRAC,
            upload::ENGRAM_MASS,
            task.engram_codec,
        )
    });
    if !engram.rows.is_empty() {
        log::info!(
            "[ENGRAM] uploading {} sparse row updates ({})",
            engram.rows.len(),
            engram.codec.name()
        );
    }

    let base = block
        .as_ref()
        .map(|(block, entries)| (block.len(), *entries));
    let codec = if block.is_some() { "sparse" } else { "off" };
    let header = upload::header(report, codec, base, &engram);
    let mut delta = DeltaFile::new(BufWriter::new(file), &header)?;
    match &block {
        Some((block, _)) => delta.write_block(block)?,
        None => {
            let mut before = start.weights()?;
            for piece in pieces() {
                delta.write_dense(piece, &read(&mut before, piece.len()))?;
            }
        }
    }
    delta.finish(&engram)?;
    Ok(header)
}

#[derive(clap::Args)]
pub struct Args {
    /// Crowd v1.7 FP32 training (default; kept for compatibility, also CROWDGPT_BURN_V17=1)
    #[arg(long, conflicts_with = "v16")]
    v17: bool,
    /// Train the legacy Crowd v1.6 task (also CROWDGPT_BURN_V16=1)
    #[arg(long)]
    v16: bool,
    /// The task's metadata, as /fl/task?skip_weights=true gives it
    file: PathBuf,

    /// Folder for the delta file [default: crowdgpt-burn's, next to client.py's state]
    #[arg(long)]
    out: Option<PathBuf>,

    /// auto (the GPU wgpu ranks first), cpu, or gpu:N from `crowdgpt-burn devices`
    #[arg(long, default_value = "auto")]
    device: Selector,

    #[command(flatten)]
    chunks: ChunkArgs,

    #[command(flatten)]
    placement: placement::Args,

    /// Also write each micro-step's loss to this file, as CSV
    #[arg(long)]
    losses: Option<PathBuf>,
}

/// `crowdgpt-burn task`: a saved task, with its weights and text from Hugging Face.
pub fn run(args: &Args) -> ExitCode {
    match run_file(args) {
        Ok(delta) => {
            println!("{} ({} bytes)", delta.path.display(), delta.bytes);
            ExitCode::SUCCESS
        }
        Err(stop) => {
            eprintln!("crowdgpt-burn task: {stop}");
            ExitCode::FAILURE
        }
    }
}

fn run_file(args: &Args) -> Result<Delta, Stop> {
    let text = fs::read(&args.file)
        .map_err(|error| Stop::failed(format!("{}: {error}", args.file.display())))?;
    let metadata: Value = serde_json::from_slice(&text)?;
    let config = ModelConfig::for_training(args.v17, args.v16);
    let task = Task::parse(&metadata, config)?;
    let dir = args
        .out
        .clone()
        .or_else(delta_dir)
        .ok_or_else(|| Stop::failed("no folder for delta files"))?;
    let cache =
        weights::cache_dir().ok_or_else(|| Stop::failed("no folder for the weight cache"))?;
    let device = args.device.open().map_err(Stop::failed)?;
    let memory_gb = args.placement.memory(&device);
    let (chunks, layout) = (args.chunks, args.placement.layout);
    let trainer = Trainer {
        device,
        chunks,
        memory_gb,
        layout,
        dir,
    };
    let losses = match &args.losses {
        Some(path) => Some(
            File::create(path)
                .map_err(|error| Stop::failed(format!("{}: {error}", path.display())))?,
        ),
        None => None,
    };
    let mut progress = Progress::new(losses)?;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let client = net::client().map_err(Stop::failed)?;
    let (start, windows) = runtime.block_on(async {
        let start = weights::from_hf(&client, &cache, &metadata, &config).await?;
        data::Result::Ok((start, data::load(&client, data::HUB, &task.data).await?))
    })?;

    // A panic, such as running out of GPU memory, ends the task, not the program.
    let train = || {
        trainer.run(
            &task,
            &start,
            windows,
            || false,
            |event| progress.show(&event),
        )
    };
    thread::scope(|scope| scope.spawn(train).join())
        .unwrap_or_else(|_| Err(Stop::failed("training failed (see the panic above)")))
}

/// Logs training's progress every 5 s, and its end; writes every micro-step's
/// loss to `losses`, if given, a line each.
struct Progress {
    shown: Instant,
    losses: Option<File>,
}

impl Progress {
    fn new(mut losses: Option<File>) -> io::Result<Self> {
        if let Some(file) = &mut losses {
            writeln!(file, "step,loss")?;
        }
        Ok(Self {
            shown: Instant::now(),
            losses,
        })
    }

    fn show(&mut self, event: &Event) {
        match *event {
            Event::Step {
                step,
                steps,
                loss,
                step_loss,
                tokens_per_sec,
                seconds_left,
            } => {
                if let Some(Err(error)) = self
                    .losses
                    .as_mut()
                    .map(|file| writeln!(file, "{step},{step_loss}"))
                {
                    log::warn!("Losses no longer written: {error}");
                    self.losses = None;
                }
                if self.shown.elapsed().as_secs() >= 5 || step == steps {
                    self.shown = Instant::now();
                    let minutes = seconds_left / 60.0;
                    eprintln!(
                        "step {step}/{steps} | loss {loss:.4} | {tokens_per_sec:.0} tok/s | {minutes:.0} min left"
                    );
                }
            }
            Event::Status(_) => {}
            Event::Preview { .. } => {}
            Event::Trained { tokens, seconds } => {
                eprintln!("Trained {tokens} tokens in {seconds:.0} s")
            }
        }
    }
}

/// crowdgpt-burn's own folder for delta files: client.py removes the `delta-*.gz` in its
/// own after an hour, uploading or not.
pub fn delta_dir() -> Option<PathBuf> {
    Some(weights::checkpoint_dir()?.join("crowdgpt-burn"))
}

#[cfg(test)]
pub mod tests {
    use std::io::Read;

    use half::bf16;
    use safetensors::Dtype;
    use safetensors::tensor::TensorView;

    use super::*;
    use crate::model::{Chunks, Layout};

    pub fn cross(changes: Value) -> Value {
        let mut cross = json!({
            "enabled": true, "targetSeed": 7, "targetLocalSteps": 500, "targetBatchSize": 2,
            "targetAccumSteps": 8, "targetAutocast": "fp32",
        });
        for (key, value) in changes.as_object().unwrap() {
            cross[key] = value.clone();
        }
        json!({"taskId": "t", "crossCheck": cross})
    }

    fn parse(task: &Value) -> Result<Task, Stop> {
        Task::parse(task, ModelConfig::default())
    }

    #[test]
    fn refuse_unsupported_architectures_and_control_codecs() {
        let mut v17 = cross(json!({}));
        v17["modelVersion"] = json!("v1.7");
        assert!(matches!(parse(&v17), Err(Stop::Abort(_))));
        v17["modelVersion"] = json!("v1.6");
        v17["modelConfig"] = json!({"architecture":"CrowdV17"});
        assert!(matches!(parse(&v17), Err(Stop::Abort(_))));
        assert!(matches!(
            parse(&cross(json!({"controlCodec":"v17-fp32-1"}))),
            Err(Stop::Abort(_))
        ));
    }

    fn v17_metadata() -> Value {
        let mut meta = cross(json!({
            "targetOptimizer":"adamw_fp32","targetDeltaNetKernel":"torch",
            "targetDeltaCodec":"sparse","targetSparseFrac":0.0625,
            "controlCodec":"v17-fp32-1","targetEngramCodec":"q4",
            "targetLr":0.0004,"targetWarmupSteps":0
        }));
        meta["modelVersion"] = json!("v1.7");
        meta["modelConfig"] = crate::v17::preset();
        meta["modelConfig"]["embShared"] = json!(0.1);
        meta["modelSize"] = json!(661049233);
        meta["engramParams"] = json!(349999616);
        meta["createdAt"] = json!(1800000000000_u64);
        meta["weightFormat"] = json!("bf16");
        meta["datasetConfig"] = json!({
            "repoId":"CrowdGPT/CrowdGPT-v2-600B","chunkIdx":650,
            "totalChunks":830,"tokensPerSample":4097,"tokenBytes":2
        });
        meta
    }

    #[test]
    fn v17_negotiation_is_strict() {
        let mut meta = v17_metadata();
        let parse_v17 = |m: &Value| Task::parse_for(m, ModelConfig::V17, true);
        let task = parse_v17(&meta).unwrap();
        assert_eq!(task.codec, Codec::Spk3);
        assert_eq!(task.seq, 4096);
        assert_eq!(task.schema(), "embproj1");
        assert!(parse(&meta).is_err());
        assert!(parse_v17(&cross(json!({}))).is_err());
        for (path, value) in [
            ("/modelConfig/numLoops", json!(3)),
            ("/modelConfig/useDeltanet", json!(false)),
            ("/modelSize", json!(657787392)),
            ("/engramParams", json!(350000640)),
            ("/datasetConfig/tokenBytes", json!(4)),
            ("/datasetConfig/chunkIdx", json!(830)),
            ("/crossCheck/targetDeltaNetKernel", json!("fla")),
            ("/crossCheck/targetAutocast", json!("bf16")),
            ("/crossCheck/targetOptimizer", json!("adamw8bit")),
            ("/crossCheck/targetSparseFrac", json!(0.1)),
            ("/crossCheck/controlCodec", json!("future")),
            ("/crossCheck/targetBatchSize", json!(0)),
        ] {
            let mut bad = meta.clone();
            *bad.pointer_mut(path).unwrap() = value;
            assert!(parse_v17(&bad).is_err(), "{path}");
        }
        meta["crossCheck"]["controlCodec"] = Value::Null;
        assert_eq!(parse_v17(&meta).unwrap().codec, Codec::Sparse(0.0625));
    }

    // Local integration check only. No coordinator, credentials or upload.
    #[test]
    #[ignore = "requires local 1B weights and a real uint16 slice, see V17_CHECK.md"]
    fn full_size_v17_checkpoint() {
        let dir = PathBuf::from(std::env::var_os("BURN_V17_FIXTURE").unwrap());
        let mut meta = v17_metadata();
        meta["crossCheck"]["targetLocalSteps"] = json!(1);
        meta["crossCheck"]["targetBatchSize"] = json!(1);
        let c = ModelConfig::V17;
        let mut task = Task::parse(&meta, c).unwrap();
        // Keep all production tensors. Limit only the time axis for a CPU smoke check.
        task.seq = std::env::var("BURN_V17_POSITIONS")
            .unwrap_or_else(|_| "16".into())
            .parse()
            .unwrap();
        assert!((2..=4096).contains(&task.seq));
        let selector: Selector = std::env::var("BURN_V17_DEVICE")
            .unwrap_or_else(|_| "cpu".into())
            .parse()
            .unwrap();
        let start = Start::Files(vec![
            (dir.join("model_bf16.safetensors"), c.base_numel()),
            (dir.join("engram_bf16.safetensors"), c.engram_numel()),
        ]);
        let bytes = fs::read(dir.join("slice.bin")).unwrap();
        let ids = data::TokenFormat::U16
            .decode(&bytes[..2 * (task.seq + 1)])
            .unwrap();
        let windows = Windows::new(ids, task.seq + 1, 0).unwrap();
        let mut engine = trainer(&dir);
        engine.device = selector.open().unwrap();
        let delta = engine
            .run(&task, &start, windows, || false, |_| {})
            .unwrap();
        let h: Value = serde_json::from_str(&delta.header).unwrap();
        println!("{} {}", delta.path.display(), delta.header);
        assert_eq!(h["controlCodec"], crate::spk3::TAG);
        assert_eq!(h["baseBytes"], 94836356);
        assert_eq!(h["engramCodec"], "q4");
        assert_eq!(h["optimizerSteps"], 1);
        assert_eq!(h["tokensProcessed"], task.seq);
        assert!(h["loss"].as_f64().unwrap().is_finite());
    }

    /// Expected from client.py's `_parse_target_lr`, `_parse_target_warmup_steps` and `_emb_shared_beta`.
    #[test]
    fn targets_match_client() {
        let lrs = [
            (json!(null), 1e-4),
            (json!(3e-4), 3e-4),
            (json!(1e-2), 1e-2),
            (json!(0.010000000000000002), 1e-4),
            (json!(0), 1e-4),
            (json!(-1e-4), 1e-4),
            (json!(true), 1e-4),
            (json!(false), 1e-4),
            (json!(2), 1e-4),
            (json!("x"), 1e-4),
            (json!(1e-9), 1e-9),
        ];
        for (raw, want) in lrs {
            assert_eq!(target_lr(&raw), want, "{raw}");
        }
        let warmups = [
            (json!(null), 0),
            (json!(0), 0),
            (json!(5), 5),
            (json!(32), 32),
            (json!(33), 0),
            (json!(-1), 0),
            (json!(7.0), 7),
            (json!(7.5), 0),
            (json!(true), 0),
            (json!("x"), 0),
            (json!(1e30), 0),
        ];
        for (raw, want) in warmups {
            assert_eq!(target_warmup(&raw), want, "{raw}");
        }
        let betas = [
            (json!(null), 1.0),
            (json!(0), 1.0),
            (json!(1_796_493_599_999_u64), 1.0),
            (json!(1_796_493_600_000_u64), 0.1),
            (json!(1_796_493_600_000.5), 0.1),
            (json!(1.8e12), 0.1),
            (json!(true), 1.0),
            (json!("x"), 1.0),
        ];
        for (raw, want) in betas {
            assert_eq!(emb_shared(&raw), want, "{raw}");
        }
    }

    /// Expected from client.py's `_effective_codec` and `_sparse_config`, with no environment.
    #[test]
    fn codecs_match_client() {
        let cases = [
            (json!([null, null]), Codec::Off),
            (json!(["sparse", 0.03125]), Codec::Sparse(0.03125)),
            (json!(["SPARSE ", 0.03125]), Codec::Sparse(0.03125)),
            (json!(["sparse", null]), Codec::Sparse(0.02)),
            (json!(["sparse", 0]), Codec::Sparse(0.02)),
            (json!(["sparse", 1.5]), Codec::Sparse(0.02)),
            (json!(["sparse", 0.0312500004]), Codec::Sparse(0.03125)),
            (json!(["sparse", 0.0078125]), Codec::Sparse(0.007812)),
            (json!(["off", 0.03125]), Codec::Off),
            (json!(["ngd1", null]), Codec::Off),
            (json!(["dense", null]), Codec::Off),
            (json!(["sparse", 1]), Codec::Sparse(1.0)),
        ];
        for (raw, want) in cases {
            assert_eq!(codec(&raw[0], &raw[1]), want, "{raw}");
        }
    }

    /// Expected from client.py's `_parse_task_meta`, `_cohort_optimizer` (on a backend without
    /// AdamW8bit) and its accumulation for a task that sets none.
    #[test]
    fn tasks_parse_like_client() {
        let task = parse(&cross(json!({}))).unwrap();
        assert_eq!(
            (
                task.seed,
                task.steps,
                task.batch,
                task.seq,
                task.schedule.accum
            ),
            (7, 500, 2, 2048, 8)
        );
        assert_eq!(
            (
                task.schedule.lr,
                task.schedule.warmup,
                task.schedule.emb_shared
            ),
            (1e-4, 0, 1.0)
        );
        assert_eq!((task.codec, task.schema()), (Codec::Off, "plain"));
        let data = &task.data;
        assert_eq!(
            (data.repo_id.as_str(), data.chunk, data.slice_bytes),
            ("Vxtzq/CrowdGPT", 0, 10 << 20)
        );
        assert_eq!(
            (
                task.data.tokens_per_sample,
                task.data.seed,
                task.data.steps,
                task.data.batch
            ),
            (2049, 7, 500, 2)
        );
        assert!(parse(&cross(json!({"enabled": 1}))).is_ok());
        assert_eq!(
            parse(&cross(json!({"targetAccumSteps": 0})))
                .unwrap()
                .schedule
                .accum,
            32
        );
        for (batch, want) in [(1, 64), (2, 32), (3, 21), (4, 16), (64, 1), (128, 1)] {
            assert_eq!(default_accum(batch, 2048), want, "batch {batch}");
        }

        let skipped = |task: Value| matches!(parse(&task), Err(Stop::Skip(_)));
        let aborted = |task: Value| matches!(parse(&task), Err(Stop::Abort(_)));
        assert!(skipped(cross(json!({"targetAutocast": null}))));
        assert!(skipped(cross(json!({"enabled": false}))));
        assert!(skipped(cross(json!({"targetSeed": null}))));
        assert!(skipped(
            json!({"taskId": "", "crossCheck": cross(json!({}))["crossCheck"]})
        ));
        assert!(skipped(cross(json!({"targetAutocast": "bf16"}))));
        for optimizer in ["adamw8bit", "adamw8"] {
            assert!(aborted(cross(json!({"targetOptimizer": optimizer}))));
        }
        for optimizer in [
            json!(null),
            json!("any"),
            json!(""),
            json!("adamw32"),
            json!("adamw_fp32"),
            json!("lion"),
        ] {
            assert!(parse(&cross(json!({"targetOptimizer": optimizer}))).is_ok());
        }
        assert!(aborted(cross(json!({"targetBatchSize": 0}))));
    }

    pub const TINY: ModelConfig = ModelConfig::TINY;

    /// A tiny pool task's metadata, with `changes` to its targets.
    pub fn metadata(changes: Value) -> Value {
        let mut metadata = cross(changes);
        metadata["createdAt"] = json!(1.8e12);
        metadata["datasetConfig"] = json!({"tokensPerSample": TINY.max_seq_len + 1});
        metadata
    }

    /// The coordinator's payload: `metadata` and the tiny model's start weights; `poison`
    /// turns one weight to NaN.
    pub fn payload(metadata: &Value, poison: Option<usize>) -> Vec<u8> {
        let mut bytes = Vec::new();
        let (random, device) = (&mut Weights::random(1), &Device::flex());
        let model = Model::new(
            TINY,
            TINY.max_seq_len,
            Chunks::default(),
            Layout::DEVICE,
            Schedule::CLIENT,
            device,
            random,
        );
        model.write_weights(&mut bytes).unwrap();
        let mut values: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
            .collect();
        if let Some(at) = poison {
            values[at] = f32::NAN;
        }
        let text = metadata.to_string();
        let mut payload = (text.len() as u32).to_le_bytes().to_vec();
        payload.extend(text.as_bytes());
        payload.extend(
            values
                .iter()
                .flat_map(|value| bf16::from_f32(*value).to_le_bytes()),
        );
        payload
    }

    /// A tiny pool task, with its start weights as the coordinator sends them.
    fn tiny(changes: Value, poison: Option<usize>) -> (Task, Start) {
        let (metadata, start) =
            weights::from_payload(payload(&metadata(changes), poison), &TINY).unwrap();
        (Task::parse(&metadata, TINY).unwrap(), start)
    }

    pub fn windows(task: &Task, tokens: &[u32]) -> Windows {
        Windows::new(tokens.to_vec(), TINY.max_seq_len + 1, task.seed.into()).unwrap()
    }

    pub fn text(windows: usize) -> Vec<u32> {
        let mut rng = crate::model::SplitMix64::new(2);
        (0..windows * (TINY.max_seq_len + 1))
            .map(|_| rng.below(TINY.vocab_size as u64) as u32)
            .collect()
    }

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("crowdgpt-burn-task-{name}-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        dir
    }

    pub fn trainer(dir: &Path) -> Trainer {
        let (chunks, layout) = (ChunkArgs::default(), Choice::Auto);
        Trainer {
            device: Device::flex(),
            chunks,
            memory_gb: 8.0,
            layout,
            dir: dir.to_owned(),
        }
    }

    type Trained = (Result<Delta, Stop>, Vec<Event>);

    /// Trains into `dir`: the result, and the events on the way.
    fn train(dir: &Path, task: &Task, start: &Start, windows: Windows, stop: bool) -> Trained {
        let mut events = Vec::new();
        let result = trainer(dir).run(task, start, windows, || stop, |event| events.push(event));
        (result, events)
    }

    /// `crowdgpt-burn dump`'s loop, which tools/compare_burn.py checks against client.py,
    /// on the same task: the trained model and its losses.
    fn reference(task: &Task, start: &Start, mut windows: Windows) -> (Model, Losses) {
        let mut weights = start.weights().unwrap();
        let device = &Device::flex();
        let mut model = Model::new(
            TINY,
            task.seq,
            Chunks::default(),
            Layout::DEVICE,
            task.schedule,
            device,
            &mut weights,
        );
        let mut losses = Losses::default();
        for step in 0..task.steps {
            let (inputs, targets) = windows.batch(step, task.batch);
            losses.push(f64::from(model.backward(&inputs, &targets, task.batch)));
            if model.update_due() || step + 1 == task.steps {
                assert!(model.optimize());
            }
        }
        (model, losses)
    }

    /// A delta file's header, base delta and engram rows.
    fn unpack(path: &Path, base_bytes: usize) -> (Value, Vec<u8>, Vec<u8>) {
        let mut bytes = Vec::new();
        flate2::read::GzDecoder::new(File::open(path).unwrap())
            .read_to_end(&mut bytes)
            .unwrap();
        let at = 4 + u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&bytes[4..at]).unwrap();
        let base_bytes = header["baseBytes"]
            .as_u64()
            .map_or(base_bytes, |len| len as usize);
        (
            header,
            bytes[at..at + base_bytes].to_vec(),
            bytes[at + base_bytes..].to_vec(),
        )
    }

    fn engram_bytes(rows: &EngramRows) -> Vec<u8> {
        let rows_bytes = rows.rows.iter().flat_map(|row| row.to_le_bytes());
        rows_bytes.chain(rows.values.iter().copied()).collect()
    }

    fn old_weights(start: &Start) -> Vec<f32> {
        start
            .weights()
            .unwrap()
            .take(TINY.base_numel() + TINY.engram_numel(), |_| unreachable!())
    }

    /// Five micro-steps two at a time: two whole updates and a short last one, with a
    /// server lr and warmup, the embedding projection and SPK2.
    #[test]
    fn tasks_train_and_write_their_delta() {
        let targets = json!({
            "targetLocalSteps": 5, "targetAccumSteps": 2, "targetLr": 3e-4, "targetWarmupSteps": 2,
            "targetDeltaCodec": "sparse", "targetSparseFrac": 0.25, "targetEngramCodec": "q4",
        });
        let (task, start) = tiny(targets, None);
        let text = text(7);
        let dir = scratch("sparse");
        let (delta, events) = train(&dir, &task, &start, windows(&task, &text), false);
        let delta = delta.unwrap();

        let (model, losses) = reference(&task, &start, windows(&task, &text));
        let old = old_weights(&start);
        let new: Vec<f32> = model
            .base_weights()
            .iter()
            .flat_map(|piece| piece.iter().copied())
            .collect();
        let mut writer = spk2::Writer::new(TINY.base_numel(), 0.25);
        writer.feed(
            &new.iter()
                .zip(&old)
                .map(|(new, old)| new - old)
                .collect::<Vec<_>>(),
        );
        let (block, entries) = writer.finish();
        let engram = model.engram().unwrap();
        let rows = upload::engram_rows(
            engram.weights(),
            &old[new.len()..],
            TINY.dim,
            0.1,
            0.995,
            EngramCodec::Q4,
        );

        let (header, base, tail) = unpack(&delta.path, 0);
        assert_eq!(base, block);
        assert_eq!(tail, engram_bytes(&rows));
        assert_eq!(
            serde_json::from_str::<Value>(&delta.header).unwrap(),
            header
        );
        assert_eq!(delta.bytes, fs::metadata(&delta.path).unwrap().len());
        let (loss, loss_std) = losses.summary();
        let want = json!({
            "taskId": "t", "loss": loss, "localSteps": 5, "tokensProcessed": 1300, "loraRank": 0,
            "isDelta": true, "weightFormat": "bf16", "hasEngram": true, "engramSparseCount": rows.rows.len(),
            "engramCodec": "q4", "deltaCodec": "sparse", "baseCodec": "sparse", "baseBytes": block.len(),
            "baseCount": entries,
            "paradigm": "backprop", "deltaSchema": "embproj1", "dilocoInner": 0, "optimizerSteps": 3,
            "accum": 2, "crossCheckUsed": true, "actualSeed": 7, "actualSteps": 5, "actualBatchSize": 2,
            "declaredBatchSize": 2, "oomDownscales": 0, "lastLoss": losses.last, "lossStd": loss_std,
            "lossSamples": 5,
        });
        assert_eq!(header, want);

        let steps: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                Event::Step {
                    step, step_loss, ..
                } => Some((*step, *step_loss)),
                Event::Status(_) | Event::Preview { .. } | Event::Trained { .. } => None,
            })
            .collect();
        assert_eq!(
            steps.iter().map(|(step, _)| *step).collect::<Vec<_>>(),
            [1, 2, 3, 4, 5]
        );
        assert_eq!(
            steps.iter().map(|(_, step_loss)| step_loss).sum::<f64>() / 5.0,
            loss
        );
        assert_eq!(steps.last().map(|(_, step_loss)| *step_loss), losses.last);
        assert!(matches!(
            events.first(),
            Some(Event::Status(Status::Training))
        ));
        let end = &events[events.len() - 2..];
        assert!(matches!(
            end,
            [
                Event::Trained { tokens: 1300, .. },
                Event::Status(Status::Uploading)
            ]
        ));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn losses_go_to_their_file() {
        let dir = scratch("losses");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("losses.csv");
        let mut progress = Progress::new(Some(File::create(&path).unwrap())).unwrap();
        for (step, step_loss) in [(1, 2.5), (2, f64::NAN)] {
            let event = Event::Step {
                step,
                steps: 3,
                loss: 0.0,
                step_loss,
                tokens_per_sec: 0.0,
                seconds_left: 0.0,
            };
            progress.show(&event);
        }
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "step,loss\n1,2.5\n2,NaN\n"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Three micro-steps in one short window, sent dense.
    #[test]
    fn dense_deltas_are_written() {
        let (task, start) = tiny(json!({"targetLocalSteps": 3}), None);
        let text = text(5);
        let dir = scratch("dense");
        let delta = train(&dir, &task, &start, windows(&task, &text), false)
            .0
            .unwrap();

        let (model, _) = reference(&task, &start, windows(&task, &text));
        let old = old_weights(&start);
        let new: Vec<f32> = model
            .base_weights()
            .iter()
            .flat_map(|piece| piece.iter().copied())
            .collect();
        let dense = new
            .iter()
            .zip(&old)
            .flat_map(|(new, old)| bf16::from_f32(new - old).to_le_bytes());
        let dense: Vec<u8> = dense.collect();
        let rows = upload::engram_rows(
            model.engram().unwrap().weights(),
            &old[new.len()..],
            TINY.dim,
            0.1,
            0.995,
            EngramCodec::Bf16,
        );

        let (header, base, tail) = unpack(&delta.path, dense.len());
        assert_eq!(base, dense);
        assert_eq!(tail, engram_bytes(&rows));
        let fields = [
            "deltaCodec",
            "engramCodec",
            "optimizerSteps",
            "accum",
            "baseCodec",
        ]
        .map(|key| header.get(key));
        let want = [json!("off"), json!("bf16"), json!(1), json!(8)];
        assert_eq!(
            fields,
            [
                Some(&want[0]),
                Some(&want[1]),
                Some(&want[2]),
                Some(&want[3]),
                None
            ]
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stopped_tasks_leave_no_delta() {
        let (task, start) = tiny(json!({"targetLocalSteps": 3}), None);
        let dir = scratch("stop");
        let (stopped, events) = train(&dir, &task, &start, windows(&task, &text(5)), true);
        assert!(matches!(stopped, Err(Stop::Skip(_))));
        assert!(matches!(
            events[..],
            [
                Event::Status(Status::Training),
                Event::Trained { tokens: 0, .. }
            ]
        ));
        assert!(!dir.exists());
    }

    /// A NaN in the first block: every update is skipped, and the third gives the task up.
    #[test]
    fn non_finite_gradients_abandon_the_task() {
        let first_block = TINY.vocab_size * TINY.dim;
        let (task, start) = tiny(
            json!({"targetLocalSteps": 8, "targetAccumSteps": 2}),
            Some(first_block),
        );
        let dir = scratch("gradients");
        let (abandoned, events) = train(&dir, &task, &start, windows(&task, &text(9)), false);
        assert!(matches!(abandoned, Err(Stop::Skip(reason)) if reason.contains("3 times")));
        assert!(matches!(events[0], Event::Status(Status::Training)));
        assert!(
            events[1..]
                .iter()
                .all(|event| matches!(event, Event::Step { .. } | Event::Preview { .. }))
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, Event::Step { .. }))
                .count(),
            6
        );
        assert!(!dir.exists());
    }

    /// A NaN in an engram row the text never reaches: training goes well, the weights don't.
    #[test]
    fn non_finite_weights_are_not_sent() {
        // Every token is 5, so only rows (0 * 1000003 + 5) % 200 and (5 * 1000003 + 5) % 200 are read.
        let tokens = vec![5; 3 * (TINY.max_seq_len + 1)];
        let (task, start) = tiny(
            json!({"targetLocalSteps": 2}),
            Some(TINY.base_numel() + 100 * TINY.dim),
        );
        let dir = scratch("weights");
        let (discarded, events) = train(&dir, &task, &start, windows(&task, &tokens), false);
        assert!(matches!(discarded, Err(Stop::Skip(reason)) if reason.contains("NaN/Inf")));
        assert!(matches!(events.last(), Some(Event::Trained { .. })));
        assert!(!dir.exists());
    }

    /// The start weights vanish once training is over: no delta, and no half-written file.
    #[test]
    fn failed_deltas_are_removed() {
        let (task, start) = tiny(json!({"targetLocalSteps": 2}), None);
        let dir = scratch("failed");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("start.safetensors");
        let bytes: Vec<u8> = old_weights(&start)
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let view = TensorView::new(Dtype::F32, vec![bytes.len() / 4], &bytes).unwrap();
        fs::write(
            &path,
            safetensors::serialize([("weights", view)], None).unwrap(),
        )
        .unwrap();
        let start = Start::Files(vec![(path.clone(), bytes.len() / 4)]);
        let failed = trainer(&dir).run(
            &task,
            &start,
            windows(&task, &text(3)),
            || false,
            |event| {
                if let Event::Trained { .. } = event {
                    fs::remove_file(&path).unwrap();
                }
            },
        );
        assert!(matches!(failed, Err(Stop::Failed(_))));
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Expected from the sums `run_single_round_wrapper` keeps.
    #[test]
    fn losses_match_client() {
        let mut losses = Losses::default();
        assert_eq!(losses.summary(), (10.0, 0.0));
        for loss in [3.25, f64::NAN, 2.5, f64::INFINITY, 2.75, 4.0] {
            losses.push(loss);
        }
        assert_eq!(losses.summary(), (3.125, 0.57282196186948));
        assert_eq!((losses.count, losses.last), (4, Some(4.0)));
        // Rounding leaves a variance of -1.7e-18 here.
        let mut losses = Losses::default();
        (0..3).for_each(|_| losses.push(0.1));
        assert_eq!(losses.summary(), (0.10000000000000002, 0.0));
    }
}
