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

use std::time::Instant;

use burn::tensor::{Device, Int, Tensor, TensorData};
use serde_json::json;

use crate::devices::Selector;
use crate::model::{LOSS_CHUNK, MAX_SEQ_LEN, Model, N_LAYERS, SplitMix64, VOCAB_CHUNK, VOCAB_SIZE};

/// `PRESETS["real"]` in bench_throughput.py.
const PRESET_SEQ: usize = MAX_SEQ_LEN;
const PRESET_BATCH: usize = 1;
const WEIGHT_SEED: u64 = 0;
const DATA_SEED: u64 = 1;

const USAGE: &str = "\
usage: crowdgpt-burn bench [options]

  --device auto|gpu:N|cpu
                        auto: the GPU wgpu ranks first; gpu:N: entry N of
                        `crowdgpt-burn devices`; cpu: Burn's CPU backend (default: auto)
  --preset real         the shipped model configuration (default: real)
  --steps N             measured steps (default: 10)
  --warmup N            unmeasured steps first (default: 2)
  --seq N               positions per sequence (default: 2048)
  --batch N             sequences per step (default: 1)
  --loss-chunk N        positions per loss chunk (default: 256)
  --vocab-chunk N       vocabulary rows per slice, 0 for one slice; smaller keeps
                        GPU jobs short on slow GPUs (default: 16384)
  --layers N            trim blocks after build (smoke tests only)
  --round-steps N       steps per round, for the projection (default: 500)
  --round-seq N         positions per step, for the projection (default: 2048)
  --devices N           fleet size for the round projection (default: 1)
  --out PATH            also write the JSON here";

struct Args {
    device: String,
    preset: String,
    steps: usize,
    warmup: usize,
    seq: Option<usize>,
    batch: Option<usize>,
    loss_chunk: Option<usize>,
    vocab_chunk: usize,
    layers: Option<usize>,
    round_steps: usize,
    round_seq: usize,
    devices: usize,
    out: Option<String>,
    help: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            device: "auto".into(),
            preset: "real".into(),
            steps: 10,
            warmup: 2,
            seq: None,
            batch: None,
            loss_chunk: None,
            vocab_chunk: VOCAB_CHUNK,
            layers: None,
            round_steps: 500,
            round_seq: 2048,
            devices: 1,
            out: None,
            help: false,
        }
    }
}

fn parse(argv: &[String]) -> Result<Args, String> {
    let mut args = Args::default();
    let mut rest = argv.iter();
    while let Some(arg) = rest.next() {
        let (key, inline) = match arg.split_once('=') {
            Some((key, value)) => (key, Some(value.to_string())),
            None => (arg.as_str(), None),
        };
        let mut value = || inline.clone().or_else(|| rest.next().cloned()).ok_or(format!("{key} needs a value"));
        let number = |text: String| text.parse::<usize>().map_err(|_| format!("{key}: not a number: {text:?}"));
        match key {
            "-h" | "--help" => args.help = true,
            "--device" => args.device = value()?,
            "--preset" => args.preset = value()?,
            "--steps" => args.steps = number(value()?)?,
            "--warmup" => args.warmup = number(value()?)?,
            "--seq" => args.seq = Some(number(value()?)?),
            "--batch" => args.batch = Some(number(value()?)?),
            "--loss-chunk" => args.loss_chunk = Some(number(value()?)?),
            "--vocab-chunk" => args.vocab_chunk = number(value()?)?,
            "--layers" => args.layers = Some(number(value()?)?),
            "--round-steps" => args.round_steps = number(value()?)?,
            "--round-seq" => args.round_seq = number(value()?)?,
            "--devices" => args.devices = number(value()?)?,
            "--out" => args.out = Some(value()?),
            "--overheads" => {
                return Err("--overheads is not supported: blocks are always recomputed, like the client's default".into());
            }
            _ => return Err(format!("unknown option {arg:?}")),
        }
    }
    Selector::parse(&args.device)?;
    if args.preset != "real" {
        return Err(format!("--preset must be real, not {:?}", args.preset));
    }
    if args.steps == 0 {
        return Err("--steps must be at least 1".into());
    }
    if args.seq.is_some_and(|seq| seq == 0 || seq > MAX_SEQ_LEN) {
        return Err(format!("--seq must be between 1 and {MAX_SEQ_LEN}"));
    }
    if args.batch == Some(0) || args.loss_chunk == Some(0) {
        return Err("--batch and --loss-chunk must be at least 1".into());
    }
    if args.round_steps == 0 || args.round_seq == 0 || args.devices == 0 {
        return Err("--round-steps, --round-seq and --devices must be at least 1".into());
    }
    Ok(args)
}

/// `torch.randint(0, VOCAB_SIZE, (bs, sl))`, from the host generator.
fn random_batch(rng: &mut SplitMix64, batch: usize, seq: usize, device: &Device) -> (Tensor<2, Int>, Tensor<2, Int>) {
    let mut draw = || -> Tensor<2, Int> {
        let ids: Vec<i64> = (0..batch * seq).map(|_| rng.below(VOCAB_SIZE as u64) as i64).collect();
        Tensor::from_data(TensorData::new(ids, [batch, seq]), device)
    };
    let inputs = draw();
    let targets = draw();
    (inputs, targets)
}

fn round(value: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (value * scale).round() / scale
}

pub fn main(argv: &[String]) -> i32 {
    let args = match parse(argv) {
        Ok(args) => args,
        Err(message) => {
            eprintln!("crowdgpt-burn bench: {message}\n{USAGE}");
            return 2;
        }
    };
    if args.help {
        println!("{USAGE}");
        return 0;
    }

    let selector = Selector::parse(&args.device).expect("validated by parse");
    let device_name = selector.label();
    let device = match selector.open() {
        Ok(device) => device,
        Err(message) => {
            eprintln!("crowdgpt-burn bench: {message}");
            return 2;
        }
    };
    let seq = args.seq.unwrap_or(PRESET_SEQ);
    let batch = args.batch.unwrap_or(PRESET_BATCH);
    let loss_chunk = args.loss_chunk.unwrap_or(LOSS_CHUNK);
    // As in bench_throughput.py, 0 keeps every block.
    let layers = match args.layers {
        Some(n) if n > 0 && n < N_LAYERS => n,
        _ => N_LAYERS,
    };

    let mut model = Model::init(layers, seq, args.vocab_chunk, &device, WEIGHT_SEED);
    if model.trace.enabled() {
        let tasks = std::env::var("CUBECL_WGPU_MAX_TASKS").unwrap_or_else(|_| "32 (default)".into());
        eprintln!(
            "[trace] device={device_name} layers={layers} seq={seq} batch={batch} loss_chunk={loss_chunk} \
             vocab_chunk={} warmup={} steps={} CUBECL_WGPU_MAX_TASKS={tasks}",
            args.vocab_chunk, args.warmup, args.steps
        );
    }
    model.trace.mark(format_args!("init: {} parameters uploaded", model.num_params()));
    let mut data = SplitMix64::new(DATA_SEED);
    for _ in 0..args.warmup {
        let (inputs, targets) = random_batch(&mut data, batch, seq, &device);
        model.train_step(inputs, targets, loss_chunk);
    }
    device.sync().expect("device failed during warmup");
    let start = Instant::now();
    let mut losses = Vec::with_capacity(args.steps);
    for _ in 0..args.steps {
        let (inputs, targets) = random_batch(&mut data, batch, seq, &device);
        losses.push(model.train_step(inputs, targets, loss_chunk));
    }
    device.sync().expect("device failed during the measured steps");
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
            "preset": args.preset,
            "seq": seq,
            "trimmedLayers": N_LAYERS - layers,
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
            "autocast": {"dtype": "None", "enabled": false},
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
            eprintln!("crowdgpt-burn bench: cannot write {path}: {error}");
            return 1;
        }
    }
    if tokens_per_second_rounded.is_finite() && tokens_per_second_rounded > 0.0 { 0 } else { 1 }
}
