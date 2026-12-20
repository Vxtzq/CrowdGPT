//! `crowdgpt-burn bench`: tools/bench_throughput.py for Burn, with the same
//! options and JSON.
//!
//!     crowdgpt-burn bench --layers 1 --steps 10
//!     crowdgpt-burn bench --device cpu --layers 1 --steps 1 --warmup 0
//!
//! Weights and tokens come from a fixed seed, so `firstLoss` of a `--warmup 0`
//! run must match across devices. A 4 GB GPU runs trimmed models (`--layers`)
//! until blocks stream through it.
//!
//! To find where a GPU stalls, trace into the journal, which survives a crash:
//!
//!     CROWDGPT_BURN_TRACE=1 systemd-cat -t crowdgpt-burn \
//!         crowdgpt-burn bench --layers 1 --seq 128 --steps 1 --warmup 0

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::ValueEnum;
use clap::builder::RangedU64ValueParser;
use serde_json::json;

use crate::devices::{self, Selector};
use crate::flat::Weights;
use crate::model::{Chunks, Model, ModelConfig, Schedule, SplitMix64};
use crate::placement;

const WEIGHT_SEED: u64 = 0;
const DATA_SEED: u64 = 1;

#[derive(Clone, Copy, ValueEnum)]
enum Preset {
    /// The model the network trains
    Real,
    /// A toy model, to check a device in seconds
    Tiny,
}

impl Preset {
    fn config(self) -> ModelConfig {
        match self {
            Self::Real => ModelConfig::default(),
            Self::Tiny => ModelConfig::TINY,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Real => "real",
            Self::Tiny => "tiny",
        }
    }
}

fn positive() -> RangedU64ValueParser<usize> {
    RangedU64ValueParser::new().range(1..)
}

/// How to split the work; see `Chunks`.
#[derive(Clone, Copy, clap::Args)]
pub struct ChunkArgs {
    /// Positions per loss chunk [default: the placement's, 256 unless memory is short]
    #[arg(long, value_parser = positive())]
    loss_chunk: Option<usize>,

    /// Positions per readout job: more is faster per position, but a longer job
    #[arg(long, default_value_t = Chunks::default().job_rows, value_parser = positive())]
    job_rows: usize,

    /// Vocabulary rows per slice, 0 for one slice; smaller keeps GPU jobs short
    #[arg(long, default_value_t = Chunks::default().vocab)]
    vocab_chunk: usize,

    /// Query positions per attention job, 0 for the whole sequence at once
    #[arg(long, default_value_t = Chunks::default().attn)]
    attn_chunk: usize,
}

impl ChunkArgs {
    /// `planned_loss` unless `--loss-chunk` is given.
    pub fn chunks(&self, planned_loss: usize) -> Chunks {
        let loss = self.loss_chunk.unwrap_or(planned_loss);
        Chunks {
            vocab: self.vocab_chunk,
            loss,
            job_rows: self.job_rows,
            attn: self.attn_chunk,
        }
    }
}

impl Default for ChunkArgs {
    fn default() -> Self {
        let Chunks {
            vocab,
            job_rows,
            attn,
            ..
        } = Chunks::default();
        Self {
            loss_chunk: None,
            job_rows,
            vocab_chunk: vocab,
            attn_chunk: attn,
        }
    }
}

#[derive(clap::Args)]
pub struct Args {
    /// auto (the GPU wgpu ranks first), cpu, or gpu:N from `crowdgpt-burn devices`
    #[arg(long, default_value = "auto")]
    device: Selector,

    #[arg(long, value_enum, default_value = "real")]
    preset: Preset,

    /// Measured steps
    #[arg(long, default_value_t = 10, value_parser = positive())]
    steps: usize,

    /// Unmeasured steps first
    #[arg(long, default_value_t = 2)]
    warmup: usize,

    /// Positions per sequence [default: the preset's longest]
    #[arg(long, value_parser = positive())]
    seq: Option<usize>,

    /// Sequences per step
    #[arg(long, default_value_t = 1, value_parser = positive())]
    batch: usize,

    /// Steps per optimizer update; client.py trains with 32
    #[arg(long, default_value_t = 1, value_parser = positive())]
    accum: usize,

    /// Clip the base gradients to this norm; client.py trains with 1
    #[arg(long)]
    clip_norm: Option<f64>,

    #[command(flatten)]
    chunks: ChunkArgs,

    #[command(flatten)]
    placement: placement::Args,

    /// Trim blocks after build (smoke tests only)
    #[arg(long)]
    layers: Option<usize>,

    /// Drop the engram, as client.py's --no-engram does
    #[arg(long)]
    no_engram: bool,

    /// Steps per round, for the projection
    #[arg(long, default_value_t = 500, value_parser = positive())]
    round_steps: usize,

    /// Positions per step, for the projection
    #[arg(long, default_value_t = 2048, value_parser = positive())]
    round_seq: usize,

    /// Fleet size, for the projection
    #[arg(long, default_value_t = 1, value_parser = positive())]
    devices: usize,

    /// Also write the JSON here
    #[arg(long)]
    out: Option<PathBuf>,
}

/// `torch.randint(0, vocab, (bs, sl))`, for the inputs and the targets.
fn random_batch(rng: &mut SplitMix64, vocab: usize, len: usize) -> (Vec<i64>, Vec<i64>) {
    let mut draw = || (0..len).map(|_| rng.below(vocab as u64) as i64).collect();
    (draw(), draw())
}

fn round(value: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (value * scale).round() / scale
}

pub fn run(args: &Args) -> ExitCode {
    let full = args.preset.config();
    let seq = args.seq.unwrap_or(full.max_seq_len);
    if seq > full.max_seq_len {
        eprintln!(
            "crowdgpt-burn bench: --seq is at most {} for this preset",
            full.max_seq_len
        );
        return ExitCode::from(2);
    }
    let device_name = args.device.label();
    let device = match args.device.open() {
        Ok(device) => device,
        Err(message) => {
            eprintln!("crowdgpt-burn bench: {message}");
            return ExitCode::from(2);
        }
    };
    let batch = args.batch;
    // As in bench_throughput.py, 0 keeps every block.
    let layers = match args.layers {
        Some(n) if n > 0 && n < full.n_layers => n,
        _ => full.n_layers,
    };
    let engram_rows = if args.no_engram { 0 } else { full.engram_rows };
    let config = ModelConfig {
        n_layers: layers,
        engram_rows,
        ..full
    };

    let schedule = Schedule {
        accum: args.accum,
        clip_norm: args.clip_norm,
        ..Schedule::CLIENT
    };
    let memory_gb = args.placement.memory(&device);
    let placed =
        args.placement
            .layout
            .place(&config, memory_gb, devices::is_cpu(&device), batch, seq);
    let chunks = args.chunks.chunks(placed.loss_chunk);
    let Chunks {
        loss: loss_chunk,
        job_rows,
        vocab: vocab_chunk,
        attn: attn_chunk,
    } = chunks;
    let mut weights = Weights::random(WEIGHT_SEED);
    let mut model = Model::new(
        config,
        seq,
        chunks,
        placed.layout,
        schedule,
        &device,
        &mut weights,
    );
    if model.trace.enabled() {
        let tasks =
            std::env::var("CUBECL_WGPU_MAX_TASKS").unwrap_or_else(|_| "32 (default)".into());
        eprintln!(
            "[trace] device={device_name} layers={layers} engram_rows={engram_rows} seq={seq} batch={batch} \
             accum={} clip_norm={:?} loss_chunk={loss_chunk} job_rows={job_rows} \
             attn_chunk={attn_chunk} vocab_chunk={vocab_chunk} layout={:?} warmup={} steps={} \
             CUBECL_WGPU_MAX_TASKS={tasks}",
            args.accum, args.clip_norm, placed.layout, args.warmup, args.steps
        );
    }
    model
        .trace
        .mark(format_args!("init: {} parameters", model.num_params()));
    let mut data = SplitMix64::new(DATA_SEED);
    for _ in 0..args.warmup {
        let (inputs, targets) = random_batch(&mut data, config.vocab_size, batch * seq);
        model.train_step(&inputs, &targets, batch);
    }
    model.finish();
    device.sync().expect("device failed during warmup");
    let start = Instant::now();
    let mut losses = Vec::with_capacity(args.steps);
    for _ in 0..args.steps {
        let (inputs, targets) = random_batch(&mut data, config.vocab_size, batch * seq);
        losses.push(model.train_step(&inputs, &targets, batch));
    }
    model.finish();
    device
        .sync()
        .expect("device failed during the measured steps");
    if model.abandoned() {
        eprintln!(
            "crowdgpt-burn bench: non-finite gradients; client.py would have abandoned the task"
        );
        return ExitCode::FAILURE;
    }
    let seconds = start.elapsed().as_secs_f64();

    // Keys sorted, as json.dumps(sort_keys=True) writes them.
    let tokens = args.steps * batch * seq;
    let tokens_per_second = tokens as f64 / seconds;
    let tokens_per_second_rounded = round(tokens_per_second, 2);
    let tokens_per_gpu_day = (tokens_per_second * 86400.0) as u64;
    let result = json!({
        "backend": "BURN",
        "config": {
            "batch": batch,
            "layers": layers,
            "preset": args.preset.name(),
            "seq": seq,
            "trimmedLayers": full.n_layers - layers,
        },
        "cuda": null,
        "device": device_name,
        "hip": null,
        "params": model.num_params(),
        "projection": {
            "devices": args.devices,
            "roundHours": round(args.round_steps as f64 * args.round_seq as f64 / tokens_per_second_rounded / 3600.0, 2),
            "roundSeq": args.round_seq,
            "roundSteps": args.round_steps,
            "tokensPerDayAtThisSize": (tokens_per_second_rounded * 86400.0 * args.devices as f64) as u64,
            "tokensPerGpuDay": tokens_per_gpu_day,
        },
        "schema": "ng-throughput-1",
        "throughput": {
            "autocast": if crate::model::autocast(&device) == "bf16" {
                serde_json::json!({"dtype": "bf16", "enabled": true})
            } else {
                serde_json::json!({"dtype": "None", "enabled": false})
            },
            "batch": batch,
            "firstLoss": round(f64::from(losses[0]), 6),
            "lastLoss": round(f64::from(losses[losses.len() - 1]), 6),
            "lossChunk": loss_chunk,
            "peakReservedGb": model.peak_reserved.map(|bytes| round(bytes as f64 / 1024f64.powi(3), 2)),
            "seconds": round(seconds, 4),
            "seq": seq,
            "steps": args.steps,
            "tokens": tokens,
            "tokensPerGpuDay": tokens_per_gpu_day,
            "tokensPerSecond": tokens_per_second_rounded,
        },
        "torch": null,
    });
    let text = serde_json::to_string_pretty(&result).expect("the result serialises");
    println!("{text}");
    if let Some(path) = &args.out {
        if let Err(error) = std::fs::write(path, format!("{text}\n")) {
            eprintln!(
                "crowdgpt-burn bench: cannot write {}: {error}",
                path.display()
            );
            return ExitCode::FAILURE;
        }
    }
    if tokens_per_second_rounded.is_finite() && tokens_per_second_rounded > 0.0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
