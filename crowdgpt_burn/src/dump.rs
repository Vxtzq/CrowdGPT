//! `crowdgpt-burn dump`: the other side of tools/compare_burn.py. It trains on
//! the weights and tokens in a folder and writes back what it computed.
//!
//! In: `config.json`, `weights.f32` (see flat.rs), `tokens.i64` and
//! `targets.i64` (`[steps, batch, seq]`, little-endian).
//! Out: `burn_losses.json`, `burn_grads.f32` (the first update's, before
//! clipping) and `burn_weights.f32`, both laid out like the weights. With
//! `sparseFrac` in the config, `burn_delta.spk2`, the base model's delta as
//! client.py would send it; with `submit` too, the files a task submits,
//! `burn_upload_sparse.gz` with q4 engram rows and `burn_upload_off.gz` (dense)
//! with bf16 ones.

use std::error::Error;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{Value, json};

use crate::bench::ChunkArgs;
use crate::devices::{self, Selector};
use crate::flat::Weights;
use crate::model::{Model, ModelConfig, Schedule};
use crate::placement;
use crate::spk2;
use crate::upload::{self, DeltaFile, EngramCodec, EngramRows, Report};

#[derive(clap::Args)]
pub struct Args {
    /// Folder written by tools/compare_burn.py
    dir: PathBuf,

    /// auto (the GPU wgpu ranks first), cpu, or gpu:N from `crowdgpt-burn devices`
    #[arg(long, default_value = "auto")]
    device: Selector,

    #[command(flatten)]
    chunks: ChunkArgs,

    #[command(flatten)]
    placement: placement::Args,
}

pub fn run(args: &Args) -> ExitCode {
    match dump(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("crowdgpt-burn dump: {error}");
            ExitCode::FAILURE
        }
    }
}

fn number(config: &Value, key: &str) -> Result<usize, String> {
    config[key]
        .as_u64()
        .map(|value| value as usize)
        .ok_or(format!("config.json: {key} is not a whole number"))
}

fn float(config: &Value, key: &str) -> Result<f64, String> {
    config[key]
        .as_f64()
        .ok_or(format!("config.json: {key} is not a number"))
}

/// `submit` in config.json: what the header reports besides the delta.
fn report(submit: &Value) -> Result<Report, String> {
    let bad = |key: &str| format!("config.json: submit.{key} is missing or of the wrong kind");
    Ok(Report {
        task_id: submit.get("taskId").cloned().ok_or_else(|| bad("taskId"))?,
        loss: submit["loss"].as_f64().ok_or_else(|| bad("loss"))?,
        local_steps: submit["localSteps"]
            .as_u64()
            .ok_or_else(|| bad("localSteps"))?,
        tokens: submit["tokensProcessed"]
            .as_u64()
            .ok_or_else(|| bad("tokensProcessed"))?,
        extra: submit["extra"]
            .as_object()
            .cloned()
            .ok_or_else(|| bad("extra"))?,
    })
}

fn read_ids(path: &Path) -> Result<Vec<i64>, Box<dyn Error>> {
    let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(bytes
        .chunks_exact(8)
        .map(|id| i64::from_le_bytes(id.try_into().expect("8 bytes")))
        .collect())
}

fn dump(args: &Args) -> Result<(), Box<dyn Error>> {
    let file = |name: &str| args.dir.join(name);
    let text: Value = serde_json::from_slice(&fs::read(file("config.json"))?)?;
    let config = ModelConfig {
        vocab_size: number(&text, "vocabSize")?,
        dim: number(&text, "dim")?,
        n_layers: number(&text, "nLayers")?,
        n_heads: number(&text, "nHeads")?,
        n_kv_heads: number(&text, "nKvHeads")?,
        head_dim: number(&text, "headDim")?,
        mlp_hidden: number(&text, "mlpHidden")?,
        max_seq_len: number(&text, "maxSeqLen")?,
        engram_rows: number(&text, "engramRows")?,
    };
    let (batch, seq) = (number(&text, "batch")?, number(&text, "seq")?);
    let schedule = Schedule {
        accum: number(&text, "accum")?,
        clip_norm: text["clipNorm"].as_f64(),
        lr: float(&text, "lr")?,
        warmup: number(&text, "warmupSteps")? as u32,
        emb_shared: float(&text, "embShared")?,
    };
    let (tokens, targets) = (
        read_ids(&file("tokens.i64"))?,
        read_ids(&file("targets.i64"))?,
    );
    if batch * seq == 0 || schedule.accum == 0 || tokens.is_empty() {
        return Err("config.json: batch, seq, accum and the token count must be positive".into());
    }
    if tokens.len() != targets.len() || tokens.len() % (batch * seq) != 0 {
        return Err("tokens.i64 and targets.i64 must hold the same number of whole batches".into());
    }

    let device = args.device.open()?;
    let memory_gb = args.placement.memory(&device);
    let placed =
        args.placement
            .layout
            .place(&config, memory_gb, devices::is_cpu(&device), batch, seq);
    let mut weights = Weights::open(&file("weights.f32"))?;
    let chunks = args.chunks.chunks(placed.loss_chunk);
    let mut model = Model::new(
        config,
        seq,
        chunks,
        placed.layout,
        schedule,
        &device,
        &mut weights,
    );
    if !weights.is_finished() {
        return Err("weights.f32 is longer than the model".into());
    }

    let steps = tokens.len() / (batch * seq);
    let mut losses = Vec::with_capacity(steps);
    for (step, (tokens, targets)) in tokens
        .chunks(batch * seq)
        .zip(targets.chunks(batch * seq))
        .enumerate()
    {
        losses.push(model.backward(tokens, targets, batch));
        let last = step + 1 == steps;
        if model.update_due() || last {
            if step < schedule.accum {
                let mut out = BufWriter::new(File::create(file("burn_grads.f32"))?);
                model.write_grads(&mut out)?;
            }
            if !model.optimize() {
                return Err(format!("update at step {step} skipped: non-finite gradients").into());
            }
        }
    }
    let mut out = BufWriter::new(File::create(file("burn_weights.f32"))?);
    model.write_weights(&mut out)?;
    fs::write(file("burn_losses.json"), json!(losses).to_string())?;

    let Some(frac) = text["sparseFrac"].as_f64() else {
        return Ok(());
    };
    // Each piece of the base model, with what weights.f32 had there; the engram follows.
    let base = model.base_weights();
    let pieces = || base.iter().flat_map(|weights| weights.chunks(1 << 20));
    let before = |start: &mut Weights, len| start.take(len, |_| unreachable!("read from the file"));
    let mut start = Weights::open(&file("weights.f32"))?;
    let mut writer = spk2::Writer::new(pieces().map(<[f32]>::len).sum(), frac);
    for piece in pieces() {
        let before = before(&mut start, piece.len());
        writer.feed(
            &piece
                .iter()
                .zip(&before)
                .map(|(after, before)| after - before)
                .collect::<Vec<_>>(),
        );
    }
    let (block, entries) = writer.finish();
    fs::write(file("burn_delta.spk2"), &block)?;

    let Some(submit) = text.get("submit") else {
        return Ok(());
    };
    let report = report(submit)?;
    let engram_before = model
        .engram()
        .map(|engram| before(&mut start, engram.weights().len()));
    let engram = |codec| match (model.engram(), &engram_before) {
        (Some(engram), Some(before)) => upload::engram_rows(
            engram.weights(),
            before,
            engram.dim(),
            upload::ENGRAM_MAX_FRAC,
            upload::ENGRAM_MASS,
            codec,
        ),
        _ => EngramRows {
            codec,
            ..EngramRows::default()
        },
    };
    let rows = engram(EngramCodec::Q4);
    let header = upload::header(&report, "sparse", Some((block.len(), entries)), &rows);
    let mut delta = DeltaFile::new(
        BufWriter::new(File::create(file("burn_upload_sparse.gz"))?),
        &header,
    )?;
    delta.write_block(&block)?;
    delta.finish(&rows)?;

    let rows = engram(EngramCodec::Bf16);
    let header = upload::header(&report, "off", None, &rows);
    let mut delta = DeltaFile::new(
        BufWriter::new(File::create(file("burn_upload_off.gz"))?),
        &header,
    )?;
    let mut start = Weights::open(&file("weights.f32"))?;
    for piece in pieces() {
        delta.write_dense(piece, &before(&mut start, piece.len()))?;
    }
    delta.finish(&rows)?;
    Ok(())
}
