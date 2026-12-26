// Kernel-launch wrappers take many scalar arguments by design.
#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop
)]
// Newer clippy only; its fix (`as_chunks`) does not compile with our `try_into`s.
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

mod backend;
mod check;
mod client;
#[cfg(target_os = "linux")]
mod cuda_libs;
mod data;
mod delta;
mod dn;
mod engine;
mod http;
mod params;
mod rng;
mod v17;
mod v17_engine;

/// A boolean environment switch: set and not one of `0`, `false`, `no`, `off`
/// or empty (case ignored). `CROWDGPT_DN_STREAMED=0` therefore leaves the
/// batched path on.
pub(crate) fn env_flag(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "" | "0" | "false" | "no" | "off"
        ),
        Err(std::env::VarError::NotUnicode(_)) => true,
        Err(std::env::VarError::NotPresent) => false,
    }
}

use anyhow::{Context, Result, anyhow, bail};
use clap::Parser;
use engine::Engine;
use params::N_LAYERS;
use serde_json::json;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// CrowdGPT GPU client (CUDA, ROCm, Metal): the default mode is the volunteer client that
/// talks to a CrowdGPT coordinator (v4.27 protocol); `--bench` keeps the
/// local training-step throughput benchmark.
#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    /// Run the local throughput benchmark instead of the volunteer client
    #[arg(long)]
    bench: bool,

    /// Check that this machine can train (opens the GPU, compiles the kernels and runs one
    /// kernel and one GEMM against the CPU), print one `[check] ok|fail` line and exit 0 or 1
    #[arg(long)]
    check: bool,

    // ------------------------------------------------------------------
    // Volunteer client options
    // ------------------------------------------------------------------
    /// Coordinator URL
    #[arg(long, default_value = client::DEFAULT_SERVER)]
    server: String,
    /// Account username (for --login, --register, or direct login)
    #[arg(long)]
    user: Option<String>,
    /// Account password (or CROWDGPT_PASSWORD)
    #[arg(long)]
    password: Option<String>,
    /// Email for --register (or CROWDGPT_EMAIL)
    #[arg(long)]
    email: Option<String>,
    /// Auth token (or CROWDGPT_TOKEN)
    #[arg(long)]
    token: Option<String>,
    /// Train anonymously without an account
    #[arg(long)]
    anon: bool,
    /// Log in with --user/--password, save the session, and exit
    #[arg(long)]
    login: bool,
    /// Create an account, save the session, and exit
    #[arg(long)]
    register: bool,
    /// Stop after this many rounds (0 = run until stopped)
    #[arg(long, default_value_t = 0)]
    rounds: usize,
    /// Train without the engram table (also applies to --bench)
    #[arg(long)]
    no_engram: bool,
    /// Cap the GPU memory budget in GiB (0 = auto)
    #[arg(long, default_value_t = 0.0)]
    vram_gb: f64,
    /// Directory for auth token, device id, checkpoints and HF weight cache
    #[arg(long)]
    state_dir: Option<PathBuf>,
    /// Sparse container: sk2 (default) or sk1
    #[arg(long)]
    sparse_container: Option<String>,
    /// Training precision: auto (bf16 on CUDA/ROCm, fp32 on Metal), fp32 or bf16
    #[arg(long)]
    dtype: Option<String>,
    /// Fetch task metadata only and exit (0 ok, 5 no task)
    #[arg(long)]
    dry_run: bool,
    /// Disable Hugging Face weight downloads (force the coordinator stream)
    #[arg(long)]
    no_hf: bool,
    /// Backend the CrowdGPT client picked: cuda, rocm or metal (sets
    /// CROWDGPT_BACKEND unless that is already set)
    #[arg(long, hide = true)]
    device: Option<String>,
    /// Accepted for the CrowdGPT client's Burn launcher; plain logs are the only mode
    #[arg(long, hide = true)]
    no_tui: bool,
    /// Accepted for the CrowdGPT client's Burn launcher; memory is planned here
    #[arg(long, hide = true)]
    layout: Option<String>,

    // ------------------------------------------------------------------
    // Benchmark options (used with --bench)
    // ------------------------------------------------------------------
    /// Timed micro-steps
    #[arg(long, default_value_t = 4)]
    steps: usize,
    /// Untimed micro-steps before the timed run (followed by one window end).
    /// With --v17 the first one plans the memory keeps, which take blocks out
    /// of the allocator cache, and the second one refills it.
    #[arg(long, default_value_t = 2)]
    warmup: usize,
    /// Micro-batch size
    #[arg(long, default_value_t = 2)]
    batch: usize,
    /// Sequence length
    #[arg(long, default_value_t = 2048)]
    seq: usize,
    /// Micro-steps per optimizer step (default: round(131072 / (batch*seq)))
    #[arg(long)]
    accum: Option<usize>,
    /// Model safetensors file (default: newest model__*.safetensors in --blobs-dir)
    #[arg(long)]
    model: Option<PathBuf>,
    /// Engram safetensors file (default: newest engram__*.safetensors in --blobs-dir)
    #[arg(long)]
    engram: Option<PathBuf>,
    /// Directory holding downloaded checkpoint blobs
    #[arg(long)]
    blobs_dir: Option<PathBuf>,
    /// Write the JSON result to this file as well as stdout
    #[arg(long)]
    out: Option<PathBuf>,
    /// RNG seed for token batches
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Optional raw little-endian i32 input tokens [batch*seq] for fixed inputs
    #[arg(long)]
    x_file: Option<PathBuf>,
    /// Optional raw little-endian i32 target tokens [batch*seq] for fixed inputs
    #[arg(long)]
    y_file: Option<PathBuf>,
    /// Print per-step diagnostics to stderr
    #[arg(long)]
    debug: bool,
    /// Print per-parameter dense gradient norms after the first warm-up micro-step
    #[arg(long)]
    grad_report: bool,
    /// Benchmark the Crowd-v1.7 model (CrowdV17) instead of v1.6
    #[arg(long)]
    v17: bool,
    /// v1.7: compare one micro-step (ls = 1) against a PyTorch reference JSON
    /// (loss, per-parameter gradient norms, sampled gradient values)
    #[arg(long)]
    ref_json: Option<PathBuf>,
}

fn expand_tilde(p: PathBuf) -> PathBuf {
    if let Ok(s) = p.strip_prefix("~")
        && let Some(home) = std::env::var_os("HOME")
    {
        return Path::new(&home).join(s);
    }
    p
}

fn read_tokens(path: &Path, expected: usize) -> Result<Vec<i32>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if bytes.len() != expected * 4 {
        bail!(
            "{}: got {} bytes, expected {} ({} i32 tokens)",
            path.display(),
            bytes.len(),
            expected * 4,
            expected
        );
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn round_to(x: f64, digits: i32) -> f64 {
    let m = 10f64.powi(digits);
    (x * m).round() / m
}

fn main() -> Result<()> {
    #[cfg(target_os = "linux")]
    cuda_libs::reexec_with_venv_libs();
    let args = Args::parse_from(strip_run_subcommand(std::env::args_os().collect()));
    if args.check {
        let result = select_backend(&args).and_then(|()| {
            let dev = backend::Device::new().context("opening the GPU")?;
            check::run(&dev)
        });
        println!("{}", check::line(&result));
        std::process::exit(if result.is_ok() { 0 } else { 1 });
    }
    select_backend(&args)?;
    if !args.bench {
        return run_volunteer_client(args);
    }
    if args.v17 || args.ref_json.is_some() {
        return run_bench_v17(args);
    }
    run_bench(args)
}

/// Set `CROWDGPT_BACKEND` from `--device` unless it is already set.
fn select_backend(args: &Args) -> Result<()> {
    if let Some(device) = args.device.as_deref()
        && std::env::var_os("CROWDGPT_BACKEND").is_none()
    {
        let backend = backend_for_device(device).map_err(|e| anyhow!(e))?;
        // SAFETY: set before any other thread starts; the backend reads it on open.
        unsafe { std::env::set_var("CROWDGPT_BACKEND", backend) };
    }
    Ok(())
}

fn run_volunteer_client(args: Args) -> Result<()> {
    let state_dir = args
        .state_dir
        .as_deref()
        .map(|p| expand_tilde(p.to_path_buf()))
        .unwrap_or_else(client::default_state_dir);
    let use_hf_weights = !args.no_hf
        && std::env::var("CROWDGPT_HF_WEIGHTS")
            .map(|v| {
                let s = v.trim().to_ascii_lowercase();
                !(s == "0" || s == "false" || s == "no" || s == "off")
            })
            .unwrap_or(true);
    let cfg = client::ClientConfig {
        server: args.server.trim_end_matches('/').to_string(),
        user: args.user,
        password: args.password,
        email: args.email,
        token: args.token,
        anon: args.anon,
        login: args.login,
        register: args.register,
        rounds: args.rounds,
        no_engram: args.no_engram,
        vram_gb: args.vram_gb,
        state_dir,
        sparse_container: args.sparse_container.unwrap_or_default(),
        use_hf_weights,
        dry_run: args.dry_run,
        dtype: args.dtype,
    };
    match client::run_client(cfg) {
        Ok(code) => {
            if code == 0 {
                Ok(())
            } else {
                std::process::exit(code);
            }
        }
        Err(e) => {
            let code = match e.downcast_ref::<client::ClientError>() {
                Some(client::ClientError::CoordinatorRejected { .. }) => 7,
                Some(client::ClientError::CohortAbort(_)) => 6,
                Some(client::ClientError::UploadUnconfirmed(_)) => 1,
                None => 1,
            };
            eprintln!("{e:#}");
            std::process::exit(code);
        }
    }
}

/// Check `--batch`, `--seq`, `--steps` and `--accum`; return the accumulation
/// count (default: round(131072 / (batch*seq))).
fn bench_accum(args: &Args) -> Result<usize> {
    if args.batch == 0 || args.seq == 0 {
        bail!("--batch and --seq must be >= 1");
    }
    if args.steps == 0 {
        bail!("--steps must be >= 1");
    }
    let nt = args.batch * args.seq;
    let accum = args
        .accum
        .unwrap_or_else(|| ((131072.0f64 / nt as f64).round() as usize).max(1));
    if accum == 0 {
        bail!("--accum must be >= 1");
    }
    Ok(accum)
}

/// Benchmark precision from `--dtype`, else `CROWDGPT_DTYPE`, else `auto`
/// (bf16 on CUDA/ROCm, fp32 on Metal, like the volunteer client).
fn bench_precision(args: &Args, gpu: &backend::Device) -> Result<backend::Precision> {
    let dtype = args
        .dtype
        .clone()
        .or_else(|| std::env::var("CROWDGPT_DTYPE").ok())
        .unwrap_or_else(|| "auto".into())
        .trim()
        .to_ascii_lowercase();
    Ok(match dtype.as_str() {
        "" | "auto" => match gpu.kind() {
            backend::BackendKind::Metal => backend::Precision::Fp32,
            _ => backend::Precision::Bf16,
        },
        "bf16" | "bfloat16" => backend::Precision::Bf16,
        "fp32" | "float32" => backend::Precision::Fp32,
        other => bail!("unknown --dtype {other} (expected auto|fp32|bf16)"),
    })
}

fn run_bench(args: Args) -> Result<()> {
    let accum = bench_accum(&args)?;
    let nt = args.batch * args.seq;

    let default_blobs = expand_tilde(PathBuf::from(
        "~/.local/share/crowdgpt/checkpoints/hf_weights/blobs",
    ));
    let blobs_dir = args.blobs_dir.as_deref().unwrap_or(&default_blobs);
    let model_path = match &args.model {
        Some(p) => expand_tilde(p.clone()),
        None => params::find_latest_blob(blobs_dir, "model__")?,
    };
    let engram_path = if args.no_engram {
        None
    } else {
        Some(match &args.engram {
            Some(p) => expand_tilde(p.clone()),
            None => params::find_latest_blob(blobs_dir, "engram__")?,
        })
    };

    let gpu = backend::Device::new()?;
    let precision = bench_precision(&args, &gpu)?;
    if args.debug {
        eprintln!("GPU: {} ({})", gpu.info(), gpu.backend_version());
        eprintln!("precision: {}", precision.label());
        eprintln!("model: {}", model_path.display());
        match &engram_path {
            Some(p) => eprintln!("engram: {}", p.display()),
            None => eprintln!("engram: off"),
        }
    }

    let load_t0 = Instant::now();
    let mut eng = match &engram_path {
        Some(ep) => Engine::new(
            gpu,
            &model_path,
            ep,
            args.batch,
            args.seq,
            args.seed,
            precision,
        ),
        None => Engine::new_no_engram(gpu, &model_path, args.batch, args.seq, args.seed, precision),
    }
    .context("engine init")?;
    if args.debug {
        eprintln!(
            "loaded in {:.2}s; {}",
            load_t0.elapsed().as_secs_f64(),
            eng.gpu.info()
        );
    }

    let fixed_x = match &args.x_file {
        Some(p) => Some(read_tokens(&expand_tilde(p.clone()), nt)?),
        None => None,
    };
    let fixed_y = match &args.y_file {
        Some(p) => Some(read_tokens(&expand_tilde(p.clone()), nt)?),
        None => None,
    };
    if fixed_x.is_some() != fixed_y.is_some() {
        bail!("--x-file and --y-file must be given together");
    }

    let mut x = vec![0i32; nt];
    let mut y = vec![0i32; nt];
    let ls = 1.0f32 / accum as f32;

    let fill_batch =
        |eng: &mut Engine, x: &mut Vec<i32>, y: &mut Vec<i32>| match (&fixed_x, &fixed_y) {
            (Some(xf), Some(yf)) => {
                x.copy_from_slice(xf);
                y.copy_from_slice(yf);
            }
            _ => {
                eng.fill_random(x);
                eng.fill_random(y);
            }
        };

    // Warm-up micro-steps accumulate grads just like the bench; the following
    // window_end steps the optimizers once and allocates the Adam state.
    for w in 0..args.warmup {
        fill_batch(&mut eng, &mut x, &mut y);
        let loss = eng.micro_step(&x, &y, ls)?;
        if args.debug {
            eprintln!("warmup micro {w}: loss {loss:.6}");
        }
        if args.grad_report && w == 0 {
            for (name, norm) in eng.grad_norms()? {
                eprintln!("GRADNORM {name} {norm:.10e}");
            }
        }
    }
    if args.warmup > 0 {
        let (end, norm, finite) = eng.window_end()?;
        if args.debug {
            eprintln!(
                "warmup window_end {:.6}s norm {:.6} finite {}",
                end, norm, finite
            );
        }
    }

    eng.gpu.sync()?;
    eng.gpu.kprof_reset();
    let t0 = Instant::now();
    let mut losses = Vec::with_capacity(args.steps);
    for _ in 0..args.steps {
        fill_batch(&mut eng, &mut x, &mut y);
        let loss = eng.micro_step(&x, &y, ls)?;
        losses.push(loss);
    }
    eng.gpu.sync()?;
    let micro = t0.elapsed().as_secs_f64() / args.steps.max(1) as f64;
    eng.gpu
        .kprof_report("micro-step", args.steps, micro * args.steps as f64);

    let (end, norm, finite) = eng.window_end()?;
    eng.gpu.kprof_report("window end (optimizer)", 1, end);
    if args.debug {
        eprintln!("window_end {:.6}s norm {:.6} finite {}", end, norm, finite);
    }

    let per_step = micro + end / accum as f64;
    let seconds = per_step * args.steps as f64;
    let tokens = (args.steps * args.batch * args.seq) as f64;
    let tokens_per_second = if seconds > 0.0 { tokens / seconds } else { 0.0 };
    let tokens_per_gpu_day = (tokens_per_second * 86400.0) as u64;
    let first_loss = losses.first().copied().unwrap_or(0.0);
    let last_loss = losses.last().copied().unwrap_or(0.0);
    let peak_reserved_gb = eng
        .gpu
        .peak_reserved_bytes()
        .map(|b| b as usize)
        .unwrap_or_else(|| eng.reserved_bytes()) as f64
        / 1024.0f64.powi(3);

    let round_steps = 500usize;
    let round_seq = 2048usize;
    let round_hours = round_steps as f64 * round_seq as f64 / tokens_per_second.max(1e-9) / 3600.0;
    let total_params = params::EXPECTED_MODEL_NUMEL
        + if engram_path.is_some() {
            params::EXPECTED_ENGRAM_NUMEL
        } else {
            0
        };

    let kind = eng.gpu.kind();
    let (backend_name, device_name) = match kind {
        backend::BackendKind::Cuda => ("cuda", "cuda:0"),
        backend::BackendKind::Rocm => ("rocm", "rocm:0"),
        backend::BackendKind::Metal => ("mps", "mps:0"),
    };
    let cuda_ver = if kind == backend::BackendKind::Cuda {
        serde_json::json!(eng.gpu.backend_version())
    } else {
        serde_json::Value::Null
    };
    let hip_ver = if kind == backend::BackendKind::Rocm {
        serde_json::json!(eng.gpu.backend_version())
    } else {
        serde_json::Value::Null
    };
    let result = json!({
        "schema": "ng-throughput-1",
        "engine": "crowdgpt-rs",
        "device": device_name,
        "backend": backend_name,
        "torch": serde_json::Value::Null,
        "hip": hip_ver,
        "cuda": cuda_ver,
        "config": {
            "seq": args.seq,
            "batch": args.batch,
            "preset": "real",
            "layers": N_LAYERS,
            "trimmedLayers": 0,
            "attention": "crowdgpt-rs",
            "attentionPolicy": "manual",
            "attentionTried": [],
            "compile": "off",
            "compiledBlocks": 0,
            "gpuLayers": N_LAYERS,
            "headOnGpu": true,
            "lossCheckpointing": true,
            "checkpointing": true,
            "weightDtype": precision.label(),
            "model": "Crowd-v1.6",
            "engram": engram_path.is_some(),
        },
        "params": total_params,
        "throughput": {
            "steps": args.steps,
            "batch": args.batch,
            "seq": args.seq,
            "accum": accum,
            "microStepSeconds": round_to(micro, 6),
            "windowEndSeconds": round_to(end, 6),
            "seconds": round_to(seconds, 4),
            "tokens": tokens as u64,
            "tokensPerSecond": round_to(tokens_per_second, 2),
            "tokensPerGpuDay": tokens_per_gpu_day,
            "peakReservedGb": round_to(peak_reserved_gb, 2),
            "firstLoss": round_to(first_loss as f64, 6),
            "lastLoss": round_to(last_loss as f64, 6),
            "autocast": {
                "enabled": precision == backend::Precision::Bf16,
                "dtype": if precision == backend::Precision::Bf16 { "torch.bfloat16" } else { "torch.float32" },
            },
            "lossChunk": params::LOSS_CHUNK,
        },
        "projection": {
            "roundSteps": round_steps,
            "roundSeq": round_seq,
            "devices": 1,
            "roundHours": round_to(round_hours, 2),
            "tokensPerGpuDay": tokens_per_gpu_day,
            "tokensPerDayAtThisSize": (tokens_per_second * 86400.0) as u64,
        },
    });

    let text = serde_json::to_string_pretty(&result)?;
    println!("{text}");
    if let Some(out) = &args.out {
        let out = expand_tilde(out.clone());
        std::fs::write(&out, format!("{text}\n"))
            .map_err(|e| anyhow!("write {}: {e}", out.display()))?;
    }
    let _ = std::io::stdout().flush();
    Ok(())
}

fn pick_blob(dir: &Path, prefix: &str, numel: usize) -> Result<PathBuf> {
    let mut found: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with(prefix) && name.ends_with(".safetensors") {
            let mt = entry
                .metadata()?
                .modified()
                .unwrap_or(std::time::UNIX_EPOCH);
            found.push((mt, entry.path()));
        }
    }
    found.sort_by_key(|e| std::cmp::Reverse(e.0));
    for (_, p) in found {
        if params::FlatSafetensors::open(&p, numel).is_ok() {
            return Ok(p);
        }
    }
    bail!(
        "no {prefix}*.safetensors with {numel} parameters in {}",
        dir.display()
    )
}

fn run_bench_v17(args: Args) -> Result<()> {
    if let Some(dir) = std::env::var_os("CROWDGPT_DN_TEST") {
        return run_dn_test(Path::new(&dir), args.batch, args.seq);
    }
    use v17::{V17_MODEL_NUMEL, V17Config};
    use v17_engine::V17Engine;
    let cfg = V17Config::default();
    let default_blobs = expand_tilde(PathBuf::from(
        "~/.local/share/crowdgpt/checkpoints/hf_weights/blobs",
    ));
    let blobs_dir = args.blobs_dir.as_deref().unwrap_or(&default_blobs);
    let model_path = match &args.model {
        Some(p) => expand_tilde(p.clone()),
        None => pick_blob(blobs_dir, "model__", V17_MODEL_NUMEL)?,
    };
    let engram_path = if args.no_engram {
        None
    } else {
        Some(match &args.engram {
            Some(p) => expand_tilde(p.clone()),
            None => pick_blob(blobs_dir, "engram__", cfg.engram_numel())?,
        })
    };
    let accum = bench_accum(&args)?;
    let gpu = backend::Device::new()?;
    let precision = bench_precision(&args, &gpu)?;
    eprintln!(
        "GPU: {} | precision {} | model {}",
        gpu.info(),
        precision.label(),
        model_path.display()
    );
    let mb = params::FlatSafetensors::open(&model_path, V17_MODEL_NUMEL)?;
    let eb = match &engram_path {
        Some(p) => Some(params::FlatSafetensors::open(p, cfg.engram_numel())?),
        None => None,
    };
    let t0 = Instant::now();
    // Debug: CROWDGPT_V17_SERIAL=1 builds a one-row engine and runs the batch row by row.
    let serial = crate::env_flag("CROWDGPT_V17_SERIAL") && args.batch > 1;
    let phys_batch = if serial { 1 } else { args.batch };
    let mut eng = V17Engine::new(
        gpu,
        cfg.clone(),
        &mb,
        eb.as_ref(),
        phys_batch,
        args.seq,
        args.seed,
        precision,
    )
    .context("v1.7 engine init")?;
    if args.vram_gb > 0.0 {
        eng.set_mem_cap((args.vram_gb * 1024f64.powi(3)) as u64);
    }
    drop(mb);
    drop(eb);
    eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let nt = args.batch * args.seq;
    let fixed = match (&args.x_file, &args.y_file) {
        (Some(xp), Some(yp)) => Some((
            read_tokens(&expand_tilde(xp.clone()), nt)?,
            read_tokens(&expand_tilde(yp.clone()), nt)?,
        )),
        (None, None) => None,
        _ => bail!("--x-file and --y-file must be given together"),
    };

    if let Some(rp) = &args.ref_json {
        let rj: serde_json::Value =
            serde_json::from_slice(&std::fs::read(expand_tilde(rp.clone()))?)?;
        let (x, y) = fixed
            .clone()
            .ok_or_else(|| anyhow!("--ref-json needs --x-file and --y-file"))?;
        eng.zero_grads()?;
        let ts = Instant::now();
        let loss = if serial {
            let n = args.seq;
            let (mut l, mut ce) = (0.0f32, 0.0f32);
            for r in 0..args.batch {
                l += eng.micro_step(
                    &x[r * n..(r + 1) * n],
                    &y[r * n..(r + 1) * n],
                    1.0 / args.batch as f32,
                )?;
                ce += eng.last_ce;
            }
            eng.last_ce = ce / args.batch as f32;
            l / args.batch as f32
        } else {
            eng.micro_step(&x, &y, 1.0)?
        };
        eng.gpu.sync()?;
        let step_s = ts.elapsed().as_secs_f64();
        let ref_loss = rj["loss"].as_f64().unwrap_or(f64::NAN);
        println!(
            "next-token ce rust {:.8} ref {:.8}",
            eng.last_ce,
            rj["ce"].as_f64().unwrap_or(f64::NAN)
        );
        if let Some(dd) = std::env::var_os("CROWDGPT_V17_DUMP") {
            eng.dump_block0(Path::new(&dd))?;
        }
        if let Some(bi) = rj["block_in"].as_array() {
            let (an, xe) = eng.activation_norms()?;
            println!("block inputs (eff idx: rust / ref / rel err):");
            for (k, r) in bi.iter().enumerate() {
                let r = r.as_f64().unwrap_or(f64::NAN);
                let a = an.get(k).copied().unwrap_or(f64::NAN);
                println!(
                    "  {k:2}: {a:.6e} / {r:.6e} / {:.2e}",
                    (a - r).abs() / r.abs().max(1e-30)
                );
            }
            if let Some(gi) = rj["grad_in"].as_array() {
                println!("d(block input) (eff idx: rust / ref / rel err):");
                for (k, r) in gi.iter().enumerate() {
                    let r = r.as_f64().unwrap_or(f64::NAN);
                    let a = eng.grad_in_norms.get(k).copied().unwrap_or(f64::NAN);
                    println!(
                        "  g{k:2}: {a:.6e} / {r:.6e} / {:.2e}",
                        (a - r).abs() / r.abs().max(1e-30)
                    );
                }
            }
            let r = rj["xe_norm"].as_f64().unwrap_or(f64::NAN);
            println!(
                "  xe: {xe:.6e} / {r:.6e} / {:.2e}",
                (xe - r).abs() / r.abs().max(1e-30)
            );
        }
        println!(
            "loss rust {loss:.8} ref {ref_loss:.8} diff {:.3e} ({step_s:.2}s)",
            loss as f64 - ref_loss
        );
        let names: Vec<String> = rj["names"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|v| v.as_str().unwrap_or("").to_string())
                    .collect()
            })
            .unwrap_or_default();
        let ref_norms: Vec<f64> = rj["norms"]
            .as_array()
            .map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0)).collect())
            .unwrap_or_default();
        let norms = eng.grad_norms()?;
        if norms.len() != ref_norms.len() {
            bail!(
                "parameter count {} != reference {}",
                norms.len(),
                ref_norms.len()
            );
        }
        let mut rows: Vec<(f64, usize)> = norms
            .iter()
            .zip(&ref_norms)
            .enumerate()
            .map(|(i, (a, r))| (((a - r).abs() / r.abs().max(1e-12)), i))
            .collect();
        let tot_rust = norms.iter().map(|v| v * v).sum::<f64>().sqrt();
        let tot_ref = ref_norms.iter().map(|v| v * v).sum::<f64>().sqrt();
        println!("total grad norm rust {tot_rust:.8} ref {tot_ref:.8}");
        if let Some(en) = rj["engram_norm"].as_f64() {
            println!(
                "engram grad norm rust {:.8} ref {en:.8}",
                eng.engram_grad_norm()
            );
        }
        rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let show = if args.debug { rows.len() } else { 25 };
        println!("worst relative norm errors:");
        for &(rel, i) in rows.iter().take(show) {
            println!(
                "  {rel:10.3e}  {:<48} rust {:.6e} ref {:.6e}",
                names.get(i).map(|s| s.as_str()).unwrap_or("?"),
                norms[i],
                ref_norms[i]
            );
        }
        if crate::env_flag("CROWDGPT_V17_LAYOUT") {
            println!("by layout order:");
            for (i, n) in names.iter().enumerate() {
                let rel = (norms[i] - ref_norms[i]).abs() / ref_norms[i].abs().max(1e-12);
                println!(
                    "  {i:3} {rel:9.2e} {n:<48} {:.4e} {:.4e}",
                    norms[i], ref_norms[i]
                );
            }
        }
        let bad = rows.iter().filter(|r| r.0 > 1e-3).count();
        println!(
            "{bad} of {} parameters differ by more than 1e-3 (relative)",
            rows.len()
        );
        // Sampled element values.
        if let Some(samples) = rj["samples"].as_object() {
            let mut worst = (0.0f64, String::new());
            for (i, (p, _)) in eng.offs.all.iter().enumerate() {
                let Some(name) = names.get(i) else { continue };
                let Some(list) = samples.get(name).and_then(|v| v.as_array()) else {
                    continue;
                };
                let idx: Vec<usize> = list
                    .iter()
                    .map(|e| p.off + e[0].as_u64().unwrap_or(0) as usize)
                    .collect();
                let vals = eng.grad_at(&idx)?;
                for (e, v) in list.iter().zip(vals) {
                    let r = e[1].as_f64().unwrap_or(0.0);
                    let err =
                        (v as f64 - r).abs() / (ref_norms[i] / (p.len as f64).sqrt()).max(1e-20);
                    if err > worst.0 {
                        worst = (err, format!("{name}[{}] rust {v:.6e} ref {r:.6e}", e[0]));
                    }
                }
            }
            println!(
                "worst sampled element (error / rms grad): {:.3e} {}",
                worst.0, worst.1
            );
        }
        // One optimizer step, compared as per-parameter ||dw|| when the reference has one.
        if let (Some(lr), Some(dn)) = (rj["step_lr"].as_f64(), rj["dnorms"].as_array()) {
            let w0 = eng.w_host.clone();
            let rows: Vec<u32> = eng.engram_grads.keys().copied().collect();
            let ed = eng.cfg.engram_dim;
            let e0: Vec<f32> = rows
                .iter()
                .flat_map(|&r| eng.engram_table[r as usize * ed..(r as usize + 1) * ed].to_vec())
                .collect();
            eng.configure_lr(lr as f32, lr as f32, 0, 1.0);
            let (secs, norm, finite) = eng.window_end_scaled(1, 1)?;
            eng.sync_w_host()?;
            println!(
                "optimizer step {secs:.2}s clip norm rust {norm:.6} ref {:.6} finite {finite}",
                rj["clip_norm"].as_f64().unwrap_or(f64::NAN)
            );
            let mut worst: Vec<(f64, String)> = Vec::new();
            for (i, (p, _)) in eng.offs.all.iter().enumerate() {
                let d: f64 = (p.off..p.off + p.len)
                    .map(|j| ((eng.w_host[j] - w0[j]) as f64).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let r = dn.get(i).and_then(|v| v.as_f64()).unwrap_or(f64::NAN);
                let name = names.get(i).cloned().unwrap_or_default();
                worst.push((
                    (d - r).abs() / r.abs().max(1e-20),
                    format!("{name} rust {d:.6e} ref {r:.6e}"),
                ));
            }
            worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let bad = worst.iter().filter(|w| w.0 > 1e-3).count();
            println!(
                "|dw|: {bad} of {} parameters differ by more than 1e-3; worst:",
                worst.len()
            );
            for w in worst.iter().take(5) {
                println!("    {:.3e}  {}", w.0, w.1);
            }
            let ed_norm: f64 = rows
                .iter()
                .enumerate()
                .flat_map(|(k, &r)| {
                    let (a, b) = (
                        &eng.engram_table[r as usize * ed..(r as usize + 1) * ed],
                        &e0[k * ed..(k + 1) * ed],
                    );
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| ((x - y) as f64).powi(2))
                        .collect::<Vec<_>>()
                })
                .sum::<f64>()
                .sqrt();
            println!(
                "engram |dw| rust {ed_norm:.6e} ref {:.6e} ({} rows)",
                rj["engram_dnorm"].as_f64().unwrap_or(f64::NAN),
                rows.len()
            );
            // Debug: write the SPK3 block of this step's delta and the raw fp32 delta.
            if let Some(dir) = std::env::var_os("CROWDGPT_V17_SPK3_OUT") {
                let dir = Path::new(&dir);
                let ranges = eng.offs.spk3_ranges();
                let (block, st) = delta::build_spk3_block(
                    &eng.w_host,
                    &params::FlatSafetensors::open(&model_path, V17_MODEL_NUMEL)?,
                    &ranges,
                    0.0625,
                )?;
                std::fs::write(dir.join("spk3.bin"), &block)?;
                let mut base = vec![0f32; eng.w_host.len()];
                params::FlatSafetensors::open(&model_path, V17_MODEL_NUMEL)?
                    .read_f32(0, &mut base)?;
                let d: Vec<u8> = eng
                    .w_host
                    .iter()
                    .zip(&base)
                    .flat_map(|(w, b)| (w - b).to_le_bytes())
                    .collect();
                std::fs::write(dir.join("delta.f32"), d)?;
                println!(
                    "spk3 block {} bytes, {} entries, mass sent {:.4}",
                    block.len(),
                    st.emitted,
                    st.mass_sent / st.mass
                );
            }
        }
        return Ok(());
    }

    let ls = 1.0f32 / accum as f32;
    let mut x = vec![0i32; nt];
    let mut y = vec![0i32; nt];
    let fill = |eng: &mut V17Engine, x: &mut Vec<i32>, y: &mut Vec<i32>| match &fixed {
        Some((xf, yf)) => {
            x.copy_from_slice(xf);
            y.copy_from_slice(yf);
        }
        None => {
            eng.fill_random(x);
            eng.fill_random(y);
        }
    };
    eng.zero_grads()?;
    for w in 0..args.warmup {
        fill(&mut eng, &mut x, &mut y);
        let l = eng.micro_step(&x, &y, ls)?;
        eprintln!("warmup micro {w}: loss {l:.6}");
        let report_at = std::env::var("CROWDGPT_GRAD_REPORT_STEP")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0usize);
        if args.grad_report && w == report_at {
            // Per-parameter dense gradient norms, accumulated over warm-up
            // micro-steps 0..=CROWDGPT_GRAD_REPORT_STEP (default 0).
            let norms = eng.grad_norms()?;
            for (i, ((p, _), g)) in eng.offs.all.iter().zip(&norms).enumerate() {
                eprintln!("grad {i} off {} len {} {g:.9e}", p.off, p.len);
            }
            eprintln!("grad engram - {:.9e}", eng.engram_grad_norm());
        }
    }
    if args.warmup > 0 {
        let (s, n, f) = eng.window_end_scaled(0, 0)?;
        eprintln!("warmup window_end {s:.3}s norm {n:.6} finite {f}");
    }
    eng.gpu.sync()?;
    eng.gpu.kprof_reset();
    let t0 = Instant::now();
    let a0 = backend::ALLOC_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let b0 = backend::ALLOC_BYTES.load(std::sync::atomic::Ordering::Relaxed);
    let da0 = backend::DRIVER_ALLOCS.load(std::sync::atomic::Ordering::Relaxed);
    let df0 = backend::DRIVER_FREES.load(std::sync::atomic::Ordering::Relaxed);
    let mut losses = Vec::new();
    for _ in 0..args.steps {
        fill(&mut eng, &mut x, &mut y);
        losses.push(eng.micro_step(&x, &y, ls)?);
    }
    eng.gpu.sync()?;
    let micro = t0.elapsed().as_secs_f64() / args.steps.max(1) as f64;
    let n_alloc = (backend::ALLOC_COUNT.load(std::sync::atomic::Ordering::Relaxed) - a0)
        / args.steps.max(1) as u64;
    let alloc_mb = (backend::ALLOC_BYTES.load(std::sync::atomic::Ordering::Relaxed) - b0) as f64
        / args.steps.max(1) as f64
        / 1048576.0;
    let per = |c: &std::sync::atomic::AtomicU64, c0: u64| {
        (c.load(std::sync::atomic::Ordering::Relaxed) - c0) as f64 / args.steps.max(1) as f64
    };
    eprintln!(
        "allocations per micro-step: {n_alloc} ({alloc_mb:.0} MiB); cache misses {:.1}, blocks freed {:.1}",
        per(&backend::DRIVER_ALLOCS, da0),
        per(&backend::DRIVER_FREES, df0)
    );
    eng.gpu
        .kprof_report("micro-step", args.steps, micro * args.steps as f64);
    if !eng.prof.acc.is_empty() {
        let tot: f64 = eng.prof.acc.iter().map(|e| e.1).sum();
        eprintln!("phase times per micro-step (synced):");
        for (n, v) in &eng.prof.acc {
            let per = v / (args.steps + args.warmup).max(1) as f64;
            eprintln!("  {n:24} {:8.1} ms  {:5.1}%", per * 1e3, v / tot * 100.0);
        }
        let steps = (args.steps + args.warmup).max(1) as f64;
        for (n, _) in &eng.prof.acc {
            let mut rows: Vec<_> = eng
                .prof
                .kacc
                .iter()
                .filter(|((p, _), _)| p == n)
                .map(|((_, k), v)| (k.clone(), *v))
                .collect();
            if rows.is_empty() {
                continue;
            }
            rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
            let tot_k: f64 = rows.iter().map(|r| r.1.1).sum();
            eprintln!("  kernels of {n} ({:.1} ms/step):", tot_k / steps);
            for (k, (c, ms)) in rows.iter().take(14) {
                eprintln!(
                    "    {:8.2} ms {:6.0} calls  {k}",
                    ms / steps,
                    *c as f64 / steps
                );
            }
        }
    }
    let (end, norm, finite) = eng.window_end_scaled(0, 0)?;
    eng.gpu.kprof_report("window end (optimizer)", 1, end);
    let per_step = micro + end / accum as f64;
    let seconds = per_step * args.steps as f64;
    let tokens = (args.steps * args.batch * args.seq) as f64;
    let tps = if seconds > 0.0 { tokens / seconds } else { 0.0 };
    let tokens_per_gpu_day = (tps * 86400.0) as u64;
    // Measured allocator high-water mark (weights included) where the backend
    // tracks it; otherwise the engine's own estimate.
    let peak_reserved_gb = eng
        .gpu
        .peak_reserved_bytes()
        .map(|b| b as usize)
        .unwrap_or_else(|| eng.reserved_bytes()) as f64
        / 1024.0f64.powi(3);
    let round_steps = 500usize;
    let round_seq = 2048usize;
    let round_hours = round_steps as f64 * round_seq as f64 / tps.max(1e-9) / 3600.0;
    let total_params = V17_MODEL_NUMEL
        + if engram_path.is_some() {
            cfg.engram_numel()
        } else {
            0
        };
    let kind = eng.gpu.kind();
    let (backend_name, device_name) = match kind {
        backend::BackendKind::Cuda => ("cuda", "cuda:0"),
        backend::BackendKind::Rocm => ("rocm", "rocm:0"),
        backend::BackendKind::Metal => ("mps", "mps:0"),
    };
    let ver = |k: backend::BackendKind| {
        if kind == k {
            json!(eng.gpu.backend_version())
        } else {
            serde_json::Value::Null
        }
    };
    let layers = cfg.effective_layers();
    let bf16 = precision == backend::Precision::Bf16;
    // Same shape as the v1.6 benchmark (ng-throughput-1); v1.7-only values
    // (gradNorm, finite, DeltaNet path, allocation counts) are extra fields.
    let result = json!({
        "schema": "ng-throughput-1",
        "engine": "crowdgpt-rs",
        "device": device_name,
        "backend": backend_name,
        "torch": serde_json::Value::Null,
        "hip": ver(backend::BackendKind::Rocm),
        "cuda": ver(backend::BackendKind::Cuda),
        "config": {
            "seq": args.seq,
            "batch": args.batch,
            "preset": "real",
            "layers": layers,
            "trimmedLayers": 0,
            "attention": "crowdgpt-rs",
            "attentionPolicy": "manual",
            "attentionTried": [],
            "compile": "off",
            "compiledBlocks": 0,
            "gpuLayers": layers,
            "headOnGpu": true,
            "lossCheckpointing": true,
            "checkpointing": true,
            "weightDtype": precision.label(),
            "model": "Crowd-v1.7",
            "engram": engram_path.is_some(),
            "deltanetPath": if eng.dn.aligned { "batched" } else { "streamed" },
            "deltanetFused": eng.dn.fused,
        },
        "params": total_params,
        "throughput": {
            "steps": args.steps,
            "batch": args.batch,
            "seq": args.seq,
            "accum": accum,
            "microStepSeconds": round_to(micro, 6),
            "windowEndSeconds": round_to(end, 6),
            "seconds": round_to(seconds, 4),
            "tokens": tokens as u64,
            "tokensPerSecond": round_to(tps, 2),
            "tokensPerGpuDay": tokens_per_gpu_day,
            "peakReservedGb": round_to(peak_reserved_gb, 2),
            "firstLoss": round_to(losses.first().copied().unwrap_or(0.0) as f64, 6),
            "lastLoss": round_to(losses.last().copied().unwrap_or(0.0) as f64, 6),
            "gradNorm": norm,
            "finite": finite,
            "allocationsPerMicroStep": n_alloc,
            "allocatedMibPerMicroStep": round_to(alloc_mb, 1),
            "autocast": {
                "enabled": bf16,
                "dtype": if bf16 { "torch.bfloat16" } else { "torch.float32" },
            },
            "lossChunk": cfg.chunked_ce_tokens,
        },
        "projection": {
            "roundSteps": round_steps,
            "roundSeq": round_seq,
            "devices": 1,
            "roundHours": round_to(round_hours, 2),
            "tokensPerGpuDay": tokens_per_gpu_day,
            "tokensPerDayAtThisSize": tokens_per_gpu_day,
        },
    });
    let txt = serde_json::to_string_pretty(&result)?;
    println!("{txt}");
    if let Some(p) = &args.out {
        std::fs::File::create(expand_tilde(p.clone()))?.write_all(txt.as_bytes())?;
    }
    Ok(())
}

/// Debug: run the DeltaNet core (`dn_forward` + `dn_backward`) on inputs from
/// `dir/in.bin` (q,k,v,g [B*T*NH*HD] each, alpha,beta [B*T*NH], o_norm [HD],
/// d_out [B*T*NH*HD]) and write `dir/rust.bin` (out, dq, dk, dv, dg, dalpha,
/// dbeta, d_onorm). Selected with CROWDGPT_DN_TEST=dir together with --v17.
pub fn run_dn_test(dir: &Path, b: usize, t: usize) -> Result<()> {
    use backend::{Buf, Device};
    let cfg = v17::V17Config::default();
    let dev = Device::new()?;
    let (nh, hd) = (cfg.n_heads, cfg.head_dim);
    let n = b * t * nh * hd;
    let nhh = b * t * nh;
    let raw = std::fs::read(dir.join("in.bin"))?;
    let f: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let need = 5 * n + 2 * nhh + hd;
    if f.len() != need {
        bail!("in.bin has {} floats, expected {need}", f.len());
    }
    let mut o = 0usize;
    let mut take = |len: usize| -> Result<Buf> {
        let b = dev.clone_htod(&f[o..o + len])?;
        o += len;
        Ok(b)
    };
    let (q, k, v, g) = (take(n)?, take(n)?, take(n)?, take(n)?);
    let (al, be) = (take(nhh)?, take(nhh)?);
    let onw = take(hd)?;
    let dout = take(n)?;
    let mut s = dn::DnScratch::new(&dev, &cfg, b, t, false)?;
    let out = dev.alloc(n)?;
    let tmp = dev.alloc(n)?;
    let (dq, dk, dv, dg) = (dev.alloc(n)?, dev.alloc(n)?, dev.alloc(n)?, dev.alloc(n)?);
    let (dal, dbe, don) = (dev.alloc(nhh)?, dev.alloc(nhh)?, dev.alloc(hd)?);
    let reps: usize = std::env::var("CROWDGPT_DN_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let (mut tf, mut tb) = (0.0f64, 0.0f64);
    for r in 0..reps {
        for bf in [&dq, &dk, &dv, &dg, &dal, &dbe, &don] {
            dev.memset_zero(bf)?;
        }
        dev.sync()?;
        let t0 = Instant::now();
        dn::dn_forward(
            &dev, &mut s, &cfg, &q, &k, &v, &g, &al, &be, &onw, &out, &tmp, false,
        )?;
        dev.sync()?;
        let t1 = Instant::now();
        dn::dn_backward(
            &dev, &mut s, &cfg, &dout, &onw, &dq, &dk, &dv, &dg, &dal, &dbe, &don, false,
        )?;
        dev.sync()?;
        if r > 0 || reps == 1 {
            tf += (t1 - t0).as_secs_f64();
            tb += t1.elapsed().as_secs_f64();
        }
    }
    let k_eff = if reps > 1 { reps - 1 } else { 1 } as f64;
    println!(
        "dn_forward {:.1} ms, dn_backward {:.1} ms",
        tf / k_eff * 1e3,
        tb / k_eff * 1e3
    );
    let mut res: Vec<f32> = Vec::new();
    for bf in [&out, &dq, &dk, &dv, &dg, &dal, &dbe, &don] {
        res.extend(dev.clone_dtoh(bf)?);
    }
    let bytes: Vec<u8> = res.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join("rust.bin"), bytes)?;
    println!("wrote {} floats", res.len());
    Ok(())
}

/// The CrowdGPT client starts Burn as `crowdgpt-burn run ...`, so a leading
/// `run` is accepted and dropped.
fn strip_run_subcommand(mut argv: Vec<std::ffi::OsString>) -> Vec<std::ffi::OsString> {
    if argv.get(1).is_some_and(|a| a == "run") {
        argv.remove(1);
    }
    argv
}

/// `CROWDGPT_BACKEND` value for the client's `--device` name.
fn backend_for_device(device: &str) -> std::result::Result<&'static str, String> {
    match device.trim().to_ascii_lowercase().as_str() {
        "cuda" => Ok("cuda"),
        "rocm" => Ok("rocm"),
        "metal" => Ok("metal"),
        "vulkan" => Err(
            "crowdgpt-rs has no Vulkan backend. Pick a CUDA, ROCm or Metal backend in the client."
                .into(),
        ),
        other => Err(format!(
            "unknown --device {other:?} (expected cuda, rocm or metal)"
        )),
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;
    use std::ffi::OsString;

    fn argv(a: &[&str]) -> Vec<OsString> {
        a.iter().map(OsString::from).collect()
    }

    #[test]
    fn leading_run_is_dropped() {
        assert_eq!(
            strip_run_subcommand(argv(&["crowdgpt-rs", "run", "--server", "http://x"])),
            argv(&["crowdgpt-rs", "--server", "http://x"])
        );
    }

    #[test]
    fn run_elsewhere_is_kept() {
        let a = argv(&["crowdgpt-rs", "--server", "run"]);
        assert_eq!(strip_run_subcommand(a.clone()), a);
        let b = argv(&["crowdgpt-rs", "--bench"]);
        assert_eq!(strip_run_subcommand(b.clone()), b);
    }

    #[test]
    fn client_launcher_arguments_parse() {
        let a = Args::try_parse_from(strip_run_subcommand(argv(&[
            "crowdgpt-rs",
            "run",
            "--server",
            "http://x",
            "--no-tui",
            "--device",
            "cuda",
            "--layout",
            "head",
            "--rounds",
            "1",
            "--vram-gb",
            "9",
            "--anon",
        ])))
        .expect("the client's arguments parse");
        assert!(!a.bench && a.anon && a.no_tui);
        assert_eq!(a.device.as_deref(), Some("cuda"));
        assert_eq!(a.rounds, 1);
    }

    #[test]
    fn check_flag_parses_with_device() {
        let a = Args::try_parse_from(argv(&["crowdgpt-rs", "--check", "--device", "cuda"]))
            .expect("--check parses");
        assert!(a.check && !a.bench);
        assert_eq!(a.device.as_deref(), Some("cuda"));
    }

    #[test]
    fn devices_map_to_backends() {
        assert_eq!(backend_for_device("cuda"), Ok("cuda"));
        assert_eq!(backend_for_device("ROCm"), Ok("rocm"));
        assert_eq!(backend_for_device("metal"), Ok("metal"));
        let err = backend_for_device("vulkan").unwrap_err();
        assert!(err.contains("Vulkan"), "{err}");
    }
}
