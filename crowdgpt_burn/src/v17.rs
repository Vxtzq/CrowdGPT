//! Crowd v1.7 FP32 training and offline Python parity checks.
use crate::{
    data::{TokenFormat, Windows},
    devices::Selector,
    model::{download, upload},
    spk3,
};
mod hybrid;
mod layout;
pub(crate) use hybrid::training::Trainer;
pub const ENGRAM_DIM: usize = 512;
// Serialize sequences within a microbatch. The strict pool's default is two.
pub const BATCH: usize = 2;

pub(crate) fn preset() -> Value {
    json!({
        "architecture":"CrowdV17","modelVersion":"v1.7",
        "vocabSize":65536,"dim":1536,"nLayers":20,
        "numEntryLayers":6,"numCoreLayers":8,"numExitLayers":6,
        "numLoops":2,"maxLoops":3,"effectiveLayers":28,
        "nHeads":16,"nKvHeads":4,"headDim":96,"mlpHidden":4352,
        "maxSeqLen":4096,"ropeTheta":50000.0,"rmsNormEps":1e-6,
        "qkNorm":true,"useLoopFilm":true,"useValueResidual":true,
        "useDeltanet":true,"deltanetFullEvery":4,"deltanetChunkSize":64,
        "weightTying":true,"mtpWeight":0.2,"zLossWeight":1e-4,
        "engramBuckets":683593,"engramDim":ENGRAM_DIM,"engramLayer":2
    })
}

/// Check both saved tasks and negotiated ones before fetching any checkpoint.
/// The server's "torch" selects the reference recurrence, never the FLA variant.
pub(crate) fn validate(task: &Value) -> Result<(), crate::task::Stop> {
    use crate::{model::ModelConfig, task::Stop};
    let model = &task["modelConfig"];
    let data = &task["datasetConfig"];
    let cross = &task["crossCheck"];
    let expected = preset();
    for (key, value) in expected.as_object().unwrap() {
        if &model[key] != value && !(value.is_number() && value.as_f64() == model[key].as_f64()) {
            return Err(Stop::Abort(format!("Unsupported v1.7 modelConfig.{key}")));
        }
    }
    if task["modelVersion"] != "v1.7"
        || task["modelSize"] != ModelConfig::V17.base_numel()
        || task["engramParams"] != ModelConfig::V17.engram_numel()
        || task["weightFormat"] != "bf16"
        || data["tokenBytes"] != 2
        || data["tokensPerSample"] != 4097
        || data["repoId"].as_str().is_none_or(str::is_empty)
        || data["chunkIdx"]
            .as_u64()
            .zip(data["totalChunks"].as_u64())
            .is_none_or(|(i, n)| i >= n)
    {
        return Err(Stop::Abort(
            "Incompatible Crowd v1.7 checkpoint or dataset metadata".into(),
        ));
    }
    if !matches!(cross["targetAutocast"].as_str(), Some("fp32" | "any"))
        || !matches!(
            cross["targetOptimizer"].as_str(),
            Some("adamw32" | "adamw_fp32" | "any")
        )
        || cross["targetDeltaNetKernel"] != "torch"
        || !matches!(cross["targetBatchSize"].as_u64(), Some(1..=2))
        || !matches!(cross["targetEngramCodec"].as_str(), Some("q4" | "bf16"))
        || cross["targetLocalSteps"]
            .as_u64()
            .is_none_or(|n| n == 0 || n > u32::MAX as u64)
        || cross["targetLr"]
            .as_f64()
            .is_none_or(|lr| lr <= 0. || lr > 0.01)
        || cross["targetWarmupSteps"].as_u64().is_none_or(|n| n > 32)
        || model["embShared"]
            .as_f64()
            .is_none_or(|beta| !(0.0..=1.0).contains(&beta))
    {
        return Err(Stop::Abort("Unsupported v1.7 pool. Burn requires FP32 AdamW, reference DeltaNet and a fixed batch of one or two.".into()));
    }
    if cross["targetDeltaCodec"] != "sparse"
        || cross["targetSparseFrac"]
            .as_f64()
            .is_none_or(|f| f <= 0. || f > 1.)
        || (!cross["controlCodec"].is_null()
            && (cross["controlCodec"] != spk3::TAG || cross["targetSparseFrac"] != 0.0625))
    {
        return Err(Stop::Abort(
            "Unsupported v1.7 delta codec or density".into(),
        ));
    }
    Ok(())
}
use burn::tensor::{
    Device, Tensor,
    activation::{sigmoid, silu},
    module::linear,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::PathBuf, process::ExitCode};

#[derive(clap::Args)]
pub struct Args {
    /// Output of tools/burn_v17_reference.py
    reference: PathBuf,
    #[arg(long, default_value = "cpu")]
    device: Selector,
    /// Optional local little-endian v1.7 slice also used to generate the reference.
    #[arg(long)]
    shard: Option<PathBuf>,
    /// Optional output for a full-layout SPK3 test vector. Never sent to a server.
    #[arg(long)]
    spk3_output: Option<PathBuf>,
}

type Params = BTreeMap<String, Tensor<1>>;

fn constant(values: &[f32], device: &Device) -> Tensor<1> {
    upload(values, device).autodiff()
}

fn normalise(x: Tensor<3>) -> Tensor<3> {
    let sq = x.clone().mul(x.clone()).sum_dim(2);
    x.mul(sq.clamp_min(1.0e-12).sqrt().recip())
}

// Inputs have [batch * heads, time, head width]. Decay and update gates
// have a trailing singleton. Carry only the recurrent state across chunks.
fn gated_delta(
    q: Tensor<3>,
    k: Tensor<3>,
    v: Tensor<3>,
    log_a: Tensor<3>,
    beta: Tensor<3>,
) -> Tensor<3> {
    let [bh, t, h] = q.dims();
    let device = q.device();
    let mut state = Tensor::<3>::zeros([bh, h, h], &device).autodiff();
    let mut blocks = Vec::new();
    for start in (0..t).step_by(64) {
        let n = (t - start).min(64);
        let chunk = |x: &Tensor<3>| x.clone().narrow(1, start, n);
        let (q, k, v, beta) = (chunk(&q), chunk(&k), chunk(&v), chunk(&beta));
        let mask = |diag: bool| {
            let a: Vec<_> = (0..n * n)
                .map(|i| {
                    if i / n > i % n || (diag && i / n == i % n) {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            constant(&a, &device).reshape([1, n, n]).repeat_dim(0, bh)
        };
        let causal = mask(true);
        let strict = mask(false);
        let cumulative = causal.clone().matmul(chunk(&log_a));
        let decay = cumulative
            .clone()
            .sub(cumulative.clone().swap_dims(1, 2))
            .clamp(-20., 20.)
            .exp();
        let k_t = k.clone().swap_dims(1, 2);
        // Invert the unit lower triangular system by merging adjacent diagonal
        // blocks. For each pair, the new lower left block is -D^-1 C A^-1.
        // Forming high powers of L can overflow on correlated keys in FP32.
        let mut inv = causal.clone().sub(strict.clone());
        let neg_l = k
            .clone()
            .matmul(k_t.clone())
            .mul(strict)
            .mul(decay.clone())
            .mul(beta.clone())
            .neg();
        let mut width = 1;
        while width < n {
            let links: Vec<f32> = (0..n * n)
                .map(|i| {
                    let (r, c) = (i / n / width, i % n / width);
                    if r % 2 == 1 && c + 1 == r { 1. } else { 0. }
                })
                .collect();
            let off = neg_l
                .clone()
                .mul(constant(&links, &device).reshape([1, n, n]));
            let update = if width == 1 {
                off
            } else {
                inv.clone().matmul(off).matmul(inv.clone())
            };
            inv = inv.add(update);
            width *= 2;
        }
        let a = cumulative.clone().exp();
        let y = inv.matmul(
            v.sub(k.clone().matmul(state.clone()).mul(a.clone()))
                .mul(beta),
        );
        let local = q
            .clone()
            .matmul(k_t)
            .mul(causal)
            .mul(decay)
            .matmul(y.clone());
        blocks.push(q.matmul(state.clone()).mul(a).add(local));
        let end = cumulative.clone().narrow(1, n - 1, 1);
        let weights = end.clone().sub(cumulative).clamp(-20., 20.).exp();
        state = state
            .mul(end.exp())
            .add(k.mul(weights).swap_dims(1, 2).matmul(y));
    }
    Tensor::cat(blocks, 1)
}

fn forward(p: &Params, [b, t, d, nh, h]: [usize; 5]) -> Tensor<3> {
    let x = p["input"].clone().reshape([b, t, d]);
    let project = |name: &str, out: usize, bias: bool| {
        let w = p[&format!("{name}.weight")].clone().reshape([out, d]);
        let bias = bias.then(|| p[&format!("{name}.bias")].clone());
        linear(x.clone(), w.transpose(), bias)
    };
    let heads = |name: &str| {
        project(name, nh * h, false)
            .reshape([b, t, nh, h])
            .swap_dims(1, 2)
            .reshape([b * nh, t, h])
    };
    let gate = |name: &str| {
        sigmoid(project(name, nh, true))
            .swap_dims(1, 2)
            .reshape([b * nh, t, 1])
    };
    let q = normalise(heads("q_proj"));
    let k = normalise(heads("k_proj"));
    let y = gated_delta(
        q,
        k,
        heads("v_proj"),
        gate("alpha_proj").clamp_min((-8.0f32).exp()).log(),
        gate("beta_proj"),
    );
    let rms = y
        .clone()
        .mul(y.clone())
        .mean_dim(2)
        .add_scalar(1.0e-6)
        .sqrt()
        .recip();
    let norm = p["o_norm.weight"].clone().reshape([1, 1, h]);
    let z = y
        .mul(rms)
        .mul(norm)
        .mul(silu(heads("g_proj")))
        .reshape([b, nh, t, h])
        .swap_dims(1, 2)
        .reshape([b, t, nh * h]);
    linear(
        z,
        p["proj.weight"].clone().reshape([d, nh * h]).transpose(),
        None,
    )
}

fn relative(x: &[f32], reference: &Value) -> Result<f64, String> {
    let target: Vec<f32> = serde_json::from_value(reference.clone()).map_err(|e| e.to_string())?;
    if x.len() != target.len() || x.is_empty() {
        return Err("reference shape mismatch".into());
    }
    let mut e = 0.;
    let mut norm = 0.;
    for (&actual, expected) in x.iter().zip(target) {
        e += f64::from(actual - expected).powi(2);
        norm += f64::from(expected).powi(2);
    }
    let error = e.sqrt() / norm.sqrt().max(1.0e-9);
    if !error.is_finite() {
        return Err("non-finite output".into());
    }
    Ok(error)
}

fn check(case: &Value, device: &Device) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let shape: [usize; 5] = serde_json::from_value(case["shape"].clone())?;
    let [b, t, d, _, _] = shape;
    let weights: BTreeMap<String, Vec<f32>> = serde_json::from_value(case["parameters"].clone())?;
    let p: Params = weights
        .into_iter()
        .map(|(name, data)| (name, constant(&data, device).require_grad()))
        .collect();
    let output = forward(&p, shape);
    let probe: Vec<f32> = serde_json::from_value(case["probe"].clone())?;
    let loss = output
        .clone()
        .mul(constant(&probe, device).reshape([b, t, d]))
        .sum();
    let mut grads = loss.backward();
    let fwd = relative(&download(output.inner()), &case["output"])?;
    let mut errors = BTreeMap::new();
    for (name, param) in &p {
        let grad = param
            .grad_remove(&mut grads)
            .ok_or_else(|| format!("missing gradient for {name}"))?;
        let error = relative(&download(grad), &case["gradients"][name])?;
        errors.insert(name, error);
    }
    println!(
        "{}",
        json!({"shape":shape,"output_rel_l2":fwd,"grad_rel_l2":errors})
    );
    if fwd > 1.0e-4 || errors.values().any(|e| *e > 1.0e-4) {
        return Err("GDN parity tolerance exceeded".into());
    }
    Ok(())
}

fn execute(args: Args) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let fixture: Value = serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(
        args.reference,
    )?))?;
    let device = args.device.open()?;
    let cases = fixture["cases"]
        .as_array()
        .filter(|v| !v.is_empty())
        .ok_or("missing GDN cases")?;
    for case in cases {
        check(case, &device)?;
    }
    let lengths: Vec<usize> = serde_json::from_value(fixture["lengths"].clone())?;
    if layout::tensors(crate::model::ModelConfig::V17, ENGRAM_DIM)
        .iter()
        .map(|(_, n)| *n)
        .ne(lengths.iter().copied())
    {
        return Err("production checkpoint does not match Python tensor boundaries".into());
    }
    hybrid::training::check(&fixture["model"], &device)?;
    hybrid::check_model(&fixture["model"], &device)?;
    if let Some(path) = args.shard {
        let bytes = std::fs::read(path)?;
        let mut windows = Windows::new(TokenFormat::U16.decode(&bytes)?, 4097, 378696)?;
        let expected: Vec<[String; 2]> = serde_json::from_value(fixture["shard"].clone())?;
        if expected.len() != 301 {
            return Err("missing shard batches".into());
        }
        use sha2::{Digest, Sha256};
        let digest = |ids: Vec<i64>| {
            let bytes: Vec<_> = ids
                .into_iter()
                .flat_map(|x| (x as u16).to_le_bytes())
                .collect();
            Sha256::digest(bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        for (i, pair) in expected.iter().enumerate() {
            let (x, y) = windows.batch(i as u64, 2);
            if [digest(x), digest(y)] != *pair {
                return Err(format!("batch {i} mismatch").into());
            }
        }
        println!("301 input/label batch pairs matched");
    }
    if let Some(path) = args.spk3_output {
        spk3::write_test_vector(&lengths, &path)?;
    }
    println!(
        "v1.7 offline component checks passed on {}",
        args.device.label()
    );
    Ok(())
}

pub fn run(args: Args) -> ExitCode {
    match execute(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_recurrence_and_backward_cross_a_chunk_boundary() {
        let device = Device::flex();
        let n = 67;
        let sequence = |v| constant(&vec![v; n], &device).reshape([1, n, 1]);
        let values = sequence(1.0).require_grad();
        // For q=k=v=1, decay=0.8 and update gate=0.25, the scalar rule is
        // s(t) = 0.6*s(t-1) + 0.25*v(t). The reverse sum obeys the same rule.
        let out = gated_delta(
            sequence(1.0),
            sequence(1.0),
            values.clone(),
            sequence(0.8_f32.ln()),
            sequence(0.25),
        );
        let mut gradients = out.clone().sum().backward();
        let dv = download(values.grad_remove(&mut gradients).unwrap());
        let y = download(out.inner());
        let mut expected = 0.0;
        for i in 0..n {
            expected = 0.6 * expected + 0.25;
            assert!((y[i] - expected).abs() < 1e-5);
            assert!((dv[n - 1 - i] - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn correlated_keys_remain_stable_through_full_chunks_and_tail() {
        let device = Device::flex();
        let n = 143;
        let sequence = |v| constant(&vec![v; n], &device).reshape([1, n, 1]);
        let values = sequence(1.0).require_grad();
        // Identical unit keys and a large update gate stress the triangular solve.
        // The direct scalar recurrence is contractive, including across chunks.
        let out = gated_delta(
            sequence(1.0),
            sequence(1.0),
            values.clone(),
            sequence(0.99_f32.ln()),
            sequence(0.92),
        );
        let mut gradients = out.clone().sum().backward();
        let dv = download(values.grad_remove(&mut gradients).unwrap());
        let y = download(out.inner());
        let mut expected = 0.0;
        for i in 0..n {
            expected = 0.99 * (1.0 - 0.92) * expected + 0.92;
            assert!((y[i] - expected).abs() < 2e-5, "output {i}: {}", y[i]);
            assert!(
                (dv[n - 1 - i] - expected).abs() < 2e-5,
                "gradient {i}: {}",
                dv[n - 1 - i]
            );
        }
    }
}
