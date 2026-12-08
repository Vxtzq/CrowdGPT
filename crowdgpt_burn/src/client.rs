//! `crowdgpt-burn run`: training in the coordinator's rounds, as `client.py --headless` does.
//! Each round: wait for it to open, take a task, train it, and upload its delta in the
//! background while the next round starts.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use reqwest::header::{HeaderMap, HeaderName, HeaderValue};

use crate::bench::ChunkArgs;
use crate::coordinator::{self, Coordinator, DEFAULT_SERVER, Flag, Refused, secs, shown};
use crate::data;
use crate::devices::{self, Selector};
use crate::heartbeat::Heartbeat;
use crate::model::ModelConfig;
use crate::net;
use crate::state::{self, Throughput};
use crate::submit::{Then, Uploader};
use crate::task::{self, Event, Progress, Stop, Task, Trainer};
use crate::weights;

/// Declared as this client's batch size: the server's default `targetBatchSize`. It trains
/// at the pool's anyway, and has no memory estimate to declare instead.
const DECLARED_BATCH: u32 = 2;
/// Delta files older than this are left over: client.py removes its own too.
const STALE_DELTA: Duration = Duration::from_secs(60 * 60);

#[derive(clap::Args)]
pub struct Args {
    /// Coordinator URL
    #[arg(long, default_value = DEFAULT_SERVER)]
    server: String,

    /// Account to log in with
    #[arg(long)]
    user: Option<String>,

    /// Password for --user [or env CROWDGPT_PASSWORD]
    #[arg(long)]
    password: Option<String>,

    /// Session token [or env CROWDGPT_TOKEN]
    #[arg(long)]
    token: Option<String>,

    /// Train without an account
    #[arg(long)]
    anon: bool,

    /// Rounds to run; 0 runs until stopped
    #[arg(long, default_value_t = 0)]
    rounds: u64,

    /// GPU memory to declare, in GB: the coordinator gives a pool 500 steps per 8 GB of its
    /// smallest member's, fewer once this device's speed is measured
    #[arg(long, default_value_t = 8.0)]
    vram_gb: f64,

    /// auto (the GPU wgpu ranks first), cpu, or gpu:N from `crowdgpt-burn devices`
    #[arg(long, default_value = "auto")]
    device: Selector,

    #[command(flatten)]
    chunks: ChunkArgs,
}

/// How a run ends: client.py's headless exit codes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Exit {
    Done = 0,
    Failed = 1,
    /// No session to train with.
    Auth = 2,
    /// The device doesn't open.
    Backend = 3,
    /// A task this client can't train: AdamW8bit, a per-client batch size, or a crash.
    Aborted = 6,
    /// The coordinator refuses this client or its version.
    Refused = 7,
}

/// Why a round ended early.
enum End {
    Refused(String),
    Task(Stop),
}

impl From<Stop> for End {
    fn from(stop: Stop) -> Self {
        Self::Task(stop)
    }
}

impl From<Refused> for End {
    fn from(Refused(reason): Refused) -> Self {
        Self::Refused(reason)
    }
}

/// What the rounds share.
struct Client {
    coordinator: Coordinator,
    trainer: Arc<Trainer>,
    config: ModelConfig,
    /// Hugging Face's address: the tests' server in tests.
    hub: String,
    /// For Hugging Face.
    http: reqwest::Client,
    cache: PathBuf,
    /// `X-Client-Backend`: Burn's runtime.
    backend: &'static str,
    gpu: String,
    vram_gb: f64,
    throughput: Throughput,
    uploader: Uploader,
    /// Downloads the next weights after each upload.
    prefetch: bool,
    /// The user's stop.
    stop: Flag,
}

impl Client {
    /// The task request's description of this client, as client.py's `_hardware_headers`
    /// gives it for an fp32-only client without `torch.compile`. The coordinator pools
    /// only clients whose backend, engram and compilation match.
    fn hardware(&self) -> HeaderMap {
        let engram = if self.config.engram_numel() > 0 { "1" } else { "0" };
        let headers = [
            ("x-client-backend", self.backend.to_owned()),
            ("x-client-batch-size", DECLARED_BATCH.to_string()),
            ("x-client-batch-size-declared", DECLARED_BATCH.to_string()),
            ("x-client-oom-downscales", "0".into()),
            ("x-client-vram-gb", format!("{:.2}", self.vram_gb)),
            ("x-client-gpu-name", self.gpu.clone()),
            ("x-client-autocast", "fp32".into()),
            ("x-client-optim", "adamw32".into()),
            ("x-client-optim-can-fp32", "1".into()),
            ("x-client-optim-can-8bit", "0".into()),
            ("x-client-engram", engram.into()),
            ("x-client-delta-codec", "sparse".into()),
            ("x-client-target-lr", "1".into()),
            ("x-client-target-warmup", "1".into()),
            ("x-client-compiled", "0".into()),
            // Only CUDA reports one; the server infers the rest from the GPU's name.
            ("x-client-compute-cap", String::new()),
        ];
        // Measured on this device's finished tasks: absent until the first.
        let measured = self.throughput.reported().map(|rate| ("x-client-tokens-per-sec", format!("{rate:.0}")));
        let headers = headers.into_iter().chain(measured);
        headers
            .filter_map(|(name, value)| Some((HeaderName::from_static(name), HeaderValue::from_str(&value).ok()?)))
            .collect()
    }

    /// Runs rounds until `max` (0: no limit), the user's stop, or a refusal.
    async fn rounds(&mut self, max: u64) -> Exit {
        let (mut count, mut fails) = (0, 0);
        let exit = loop {
            count += 1;
            eprintln!("Round {count}{}", if max > 0 { format!("/{max}") } else { String::new() });
            match self.round().await {
                Ok(()) => fails = 0,
                Err(End::Task(Stop::Skip(reason))) => {
                    eprintln!("{reason}");
                    fails = 0;
                }
                Err(End::Task(Stop::Failed(error))) => {
                    eprintln!("Round failed: {error}");
                    fails += 1;
                }
                Err(End::Task(Stop::Abort(reason))) => {
                    eprintln!("Training stopped: {reason}");
                    break Exit::Aborted;
                }
                Err(End::Refused(reason)) => {
                    eprintln!("The coordinator refused to hand out work ({reason}). Training stopped.");
                    break Exit::Refused;
                }
            }
            if self.stop.is_set() || (max > 0 && count >= max) {
                break Exit::Done;
            }
            // Every retry downloads the weights again.
            let wait = if fails == 0 { 10 } else { (10 << (fails - 1).min(5)).min(300) };
            if fails == 0 {
                eprintln!("Round complete. Next round in {wait}s...");
            } else {
                eprintln!("Round failed ({fails} in a row). Retrying in {wait}s...");
            }
            if self.stop.sleep(secs(f64::from(wait))).await {
                break Exit::Done;
            }
        };
        // The last delta uploads to the end, unless the user is quitting.
        self.uploader.finish(self.stop.is_set().then(|| secs(15.0))).await;
        exit
    }

    async fn round(&mut self) -> Result<(), End> {
        let Some(status) = self.coordinator.wait_for_round(&self.stop).await? else { return Ok(()) };
        let heartbeat = Heartbeat::start(self.coordinator.clone(), status["current_round"].clone(), &self.stop);
        let result = self.task(&heartbeat).await;
        let rejected = heartbeat.close().await;
        if !self.uploader.active() {
            remove_stale_deltas(&self.trainer.dir);
        }
        match (rejected, result) {
            // The heartbeat's refusal ends training whatever else ended the round, unless the user did.
            (Some(reason), result) if !self.stop.is_set() => match result {
                Err(End::Refused(reason)) => Err(End::Refused(reason)),
                Err(End::Task(stop @ (Stop::Failed(_) | Stop::Abort(_)))) => {
                    Err(End::Refused(format!("{reason} (the round had also failed: {stop})")))
                }
                _ => Err(End::Refused(reason)),
            },
            (_, result) => result,
        }
    }

    /// The round's task: its metadata and weights, training, and its delta to the uploader.
    async fn task(&mut self, heartbeat: &Heartbeat) -> Result<(), End> {
        let hardware = self.hardware();
        eprintln!("Fetching task metadata...");
        let Some(metadata) = self.coordinator.task_metadata(&hardware, &heartbeat.end).await? else { return Ok(()) };
        let mut task = Task::parse(&metadata, self.config)?;
        if self.uploader.uploading(&task.id) {
            let id = shown(&task.id);
            eprintln!(
                "Task {id} is the one whose delta is still uploading; waiting for it to land before taking new \
                 work."
            );
            self.uploader.wait(&self.stop).await;
            return Ok(());
        }
        heartbeat.track(Some(&task.id));

        let mut start = None;
        if metadata["weights"]["source"] == "huggingface" {
            eprintln!("Checking weights on Hugging Face...");
            match self.stop.unless(weights::from_hf(&self.http, &self.cache, &metadata, &self.config)).await {
                None => return Ok(()),
                Some(Ok(files)) => start = Some(files),
                Some(Err(error)) => {
                    eprintln!("Hugging Face weight download failed: {error}");
                    eprintln!("Falling back to coordinator weight stream...");
                }
            }
        }
        let start = match start {
            Some(start) => start,
            None => {
                eprintln!("Downloading weights from coordinator...");
                let payload = self.coordinator.task_payload(&hardware, &self.config, &heartbeat.end).await?;
                let Some((metadata, start)) = payload else { return Ok(()) };
                task = Task::parse(&metadata, self.config)?;
                heartbeat.track(Some(&task.id));
                start
            }
        };
        let Some(windows) = self.stop.unless(data::load(&self.http, &self.hub, &task.data)).await else {
            return Ok(());
        };
        let windows = windows.map_err(Stop::from)?;
        let (chunk, count, steps, batch) = (task.data.chunk, windows.len(), task.steps, task.batch);
        eprintln!("[COHORT] chunk {chunk}: {count} windows for {steps} steps x bs {batch}, in the pool's order");

        let task_id = task.id.clone();
        let (trainer, stop) = (Arc::clone(&self.trainer), heartbeat.end.clone());
        let training = tokio::task::spawn_blocking(move || {
            let (mut progress, mut trained) = (Progress::default(), None);
            let result = trainer.run(&task, &start, windows, || stop.is_set(), |event| {
                if let Event::Trained { tokens, seconds } = event {
                    trained = Some((tokens, seconds));
                }
                progress.show(&event);
            });
            (result, trained)
        });
        // A panic, such as running out of GPU memory, would come back every round.
        let crashed = |_| Stop::Abort("training crashed (see the panic above).".into());
        let (result, trained) = training.await.map_err(crashed)?;
        // Also when the round ended mid-task: a slow device cut off at the deadline is the one
        // whose next pool needs fewer steps. Not after the user's stop, as another program may
        // have been competing for the device.
        if let Some((tokens, seconds)) = trained
            && !self.stop.is_set()
            && let Some(rate) = self.throughput.record(tokens, seconds)
        {
            let reported = self.throughput.reported().unwrap_or(rate);
            let this = tokens as f64 / seconds;
            eprintln!(
                "[THROUGHPUT] {this:.0} tok/s this task (fp32); reporting {reported:.0} tok/s to the coordinator"
            );
        }
        let delta = result?;
        heartbeat.track(None);
        let then = self.prefetch.then(|| {
            let (http, cache, config, stop) = (self.http.clone(), self.cache.clone(), self.config, self.stop.clone());
            Box::pin(async move {
                // Never asks the coordinator, so it takes no pool place.
                let _ = stop.unless(weights::prefetch(&http, &cache, &config)).await;
            }) as Then
        });
        self.uploader.hand_over(&self.coordinator, delta, task_id, heartbeat, then).await;
        Ok(())
    }
}

/// Removes the delta files left over for an hour: an upload that failed to delete its own,
/// or a run that was killed.
fn remove_stale_deltas(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let age = entry.metadata().and_then(|file| file.modified()).ok().and_then(|modified| modified.elapsed().ok());
        let stale = name.starts_with("delta-") && name.ends_with(".gz") && age.is_some_and(|age| age > STALE_DELTA);
        if stale && fs::remove_file(entry.path()).is_ok() {
            eprintln!("[cache] removed stale {name}");
        }
    }
}

/// The session token to train with, `None` for --anon.
async fn token(args: &Args, dir: &Path) -> Result<Option<String>, String> {
    if args.anon {
        return Ok(None);
    }
    let env = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
    if let Some(token) = args.token.clone().filter(|token| !token.is_empty()).or_else(|| env("CROWDGPT_TOKEN")) {
        return Ok(Some(token));
    }
    let password = args.password.clone().filter(|password| !password.is_empty()).or_else(|| env("CROWDGPT_PASSWORD"));
    match (&args.user, password) {
        (Some(user), Some(password)) => {
            let token = coordinator::login(&args.server, user, &password).await;
            token.map(Some).map_err(|error| format!("[auth] login failed: {error}"))
        }
        (Some(_), None) => Err("[auth] --user requires --password or CROWDGPT_PASSWORD.".into()),
        (None, _) => state::saved_token(dir, &args.server).map(Some).ok_or(
            "[auth] no saved session for this server; run `crowdgpt-burn login` or `crowdgpt-burn register`, or \
             pass --user and --password, --token, or --anon."
                .into(),
        ),
    }
}

/// The first Ctrl+C or SIGTERM stops training, as in client.py; the second quits at once.
fn quit_on_signals(stop: &Flag) {
    let (seen, stop) = (Arc::new(AtomicBool::new(false)), stop.clone());
    let on_signal = move || {
        if seen.swap(true, Ordering::Relaxed) {
            std::process::exit(130);
        }
        eprintln!("Stopping: the current micro-step ends, and an upload gets 15 s more. Ctrl+C again quits now.");
        stop.set();
    };
    #[cfg(unix)]
    if let Ok(mut terminate) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
        let on_signal = on_signal.clone();
        tokio::spawn(async move {
            while terminate.recv().await.is_some() {
                on_signal();
            }
        });
    }
    tokio::spawn(async move {
        while tokio::signal::ctrl_c().await.is_ok() {
            on_signal();
        }
    });
}

async fn start(args: &Args) -> Exit {
    let (Some(dir), Some(cache)) = (task::delta_dir(), weights::cache_dir()) else {
        eprintln!("crowdgpt-burn run: no folder for the client's state");
        return Exit::Failed;
    };
    let token = match token(args, &dir).await {
        Ok(token) => token,
        Err(error) => {
            eprintln!("{error}");
            return Exit::Auth;
        }
    };
    let device = match args.device.open() {
        Ok(device) => device,
        Err(error) => {
            eprintln!("Backend setup failed: {error}");
            return Exit::Backend;
        }
    };
    let (backend, gpu) = (args.device.backend(), devices::name(&device));
    let device_id = state::device_id(&dir);
    let short: String = device_id.chars().take(8).collect();
    eprintln!("Training on {gpu} ({backend}), device id {short}…, coordinator {}", args.server);
    let (coordinator, http) = match (Coordinator::new(&args.server, token.as_deref(), &device_id), net::client()) {
        (Ok(coordinator), Ok(http)) => (coordinator, http),
        (Err(error), _) => {
            eprintln!("crowdgpt-burn run: {error}");
            return Exit::Auth;
        }
        (_, Err(error)) => {
            eprintln!("crowdgpt-burn run: {error}");
            return Exit::Failed;
        }
    };
    let stop = Flag::default();
    quit_on_signals(&stop);
    let config = ModelConfig::default();
    let mut client = Client {
        coordinator,
        trainer: Arc::new(Trainer { device, chunks: args.chunks.chunks(), dir: dir.clone() }),
        config,
        hub: data::HUB.into(),
        http,
        cache,
        backend,
        throughput: Throughput { path: dir.join("throughput.json"), key: format!("{backend}|{gpu}") },
        gpu,
        vram_gb: args.vram_gb,
        uploader: Uploader::default(),
        prefetch: true,
        stop,
    };
    client.rounds(args.rounds).await
}

pub fn run(args: &Args) -> ExitCode {
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build();
    let exit = runtime.map_or_else(
        |error| {
            eprintln!("crowdgpt-burn run: {error}");
            Exit::Failed
        },
        |runtime| runtime.block_on(start(args)),
    );
    ExitCode::from(exit as u8)
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::sync::Mutex;
    use std::time::{Instant, SystemTime};

    use serde_json::{Value, json};

    use super::*;
    use crate::fake::{self, Server, block_on};
    use crate::task::tests::{TINY, metadata, payload, text, trainer, windows};

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("crowdgpt-burn-client-{name}-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn client(server: &Server, dir: &Path) -> Client {
        Client {
            coordinator: Coordinator::new(&server.url, Some("tok"), "0123456789abcdef").unwrap(),
            trainer: Arc::new(trainer(dir)),
            config: TINY,
            hub: server.url.clone(),
            http: reqwest::Client::builder().no_proxy().build().unwrap(),
            cache: dir.join("cache"),
            backend: Selector::Cpu.backend(),
            gpu: "CPU".into(),
            vram_gb: 8.0,
            throughput: Throughput { path: dir.join("throughput.json"), key: "BURN-CPU|CPU".into() },
            uploader: Uploader::default(),
            prefetch: false,
            stop: Flag::default(),
        }
    }

    const CHUNK: &str = "/datasets/Vxtzq/CrowdGPT/resolve/main/chunks/chunk_0000.bin";

    /// A coordinator with an open round and one task, and Hugging Face with the task's text;
    /// keeps the deltas it gets.
    fn coordinator(metadata: Value, tokens: &[u32]) -> (Server, Arc<Mutex<Vec<Vec<u8>>>>) {
        slow_coordinator(metadata, tokens, Duration::ZERO)
    }

    /// The same, taking `upload` to answer an upload.
    fn slow_coordinator(metadata: Value, tokens: &[u32], upload: Duration) -> (Server, Arc<Mutex<Vec<Vec<u8>>>>) {
        let payload = payload(&metadata, None);
        let chunk: Vec<u8> = tokens.iter().flat_map(|token| token.to_le_bytes()).collect();
        let deltas = Arc::new(Mutex::new(Vec::new()));
        let kept = Arc::clone(&deltas);
        let server = Server::new(move |request| match request.path() {
            "/fl/round_status" => fake::Reply::json(200, json!({"current_round": 1, "max_round_hours": 2, "round_elapsed_hours": 0})),
            "/fl/heartbeat" => fake::Reply::json(200, json!({"status": "ok", "task": "active"})),
            "/fl/task" if request.target.contains("skip_weights=true") => fake::Reply::json(200, metadata.clone()),
            "/fl/task" => fake::Reply::new(200, payload.clone()),
            CHUNK => match request.header("range").and_then(|range| range.strip_prefix("bytes=")?.split_once('-')) {
                Some((start, end)) => fake::Reply::new(206, &chunk[start.parse().unwrap()..=end.parse().unwrap()]),
                None => fake::Reply::new(200, chunk.clone()),
            },
            "/fl/submit" => {
                kept.lock().unwrap().push(request.body.clone());
                fake::Reply::json(200, json!({"status": "ok"})).delayed(upload)
            }
            _ => fake::Reply::new(404, ""),
        });
        (server, deltas)
    }

    /// One round as client.py's `run_single_round_wrapper` makes it: the task from the
    /// coordinator's metadata and payload, its text from Hugging Face, and the delta that
    /// `Trainer` writes for that task uploaded, then deleted.
    #[test]
    fn rounds_upload_their_delta() {
        let targets = json!({
            "targetLocalSteps": 5, "targetAccumSteps": 2, "targetLr": 3e-4, "targetWarmupSteps": 2,
            "targetDeltaCodec": "sparse", "targetSparseFrac": 0.25,
        });
        let metadata = metadata(targets);
        let tokens = text(7);
        let (server, deltas) = coordinator(metadata.clone(), &tokens);
        let dir = scratch("round");
        assert_eq!(block_on(client(&server, &dir).rounds(1)), Exit::Done);

        let (metadata, start) = weights::from_payload(payload(&metadata, None), &TINY).unwrap();
        let task = Task::parse(&metadata, TINY).unwrap();
        let reference = trainer(&scratch("reference")).run(&task, &start, windows(&task, &tokens), || false, |_| {});
        assert_eq!(*deltas.lock().unwrap(), [fs::read(reference.unwrap().path).unwrap()]);

        let targets = server.targets();
        let beats = |target: &&String| target.starts_with("GET /fl/heartbeat") || target == &"GET /fl/round_status";
        let main: Vec<_> = targets.iter().skip(1).filter(|target| !beats(target)).collect();
        assert_eq!(targets[0], "GET /fl/round_status");
        assert_eq!(main, [
            "GET /fl/task?format=bf16&skip_weights=true",
            "GET /fl/task?format=bf16",
            &format!("HEAD {CHUNK}"),
            &format!("GET {CHUNK}"),
            "POST /fl/submit",
        ]);
        assert!(targets.contains(&"GET /fl/heartbeat?taskId=t".into()));

        let request = server.requests().into_iter().find(|request| request.target.contains("skip_weights")).unwrap();
        let names = [
            "authorization", "x-client-device", "x-client-version", "x-client-backend", "x-client-batch-size",
            "x-client-batch-size-declared", "x-client-oom-downscales", "x-client-vram-gb", "x-client-gpu-name",
            "x-client-autocast", "x-client-optim", "x-client-optim-can-fp32", "x-client-optim-can-8bit",
            "x-client-engram", "x-client-delta-codec", "x-client-target-lr", "x-client-target-warmup",
            "x-client-compiled", "x-client-compute-cap", "x-client-tokens-per-sec",
        ];
        let want = [
            Some("Bearer tok"), Some("0123456789abcdef"), Some("4.23"), Some("BURN-CPU"), Some("2"), Some("2"), Some("0"),
            Some("8.00"), Some("CPU"), Some("fp32"), Some("adamw32"), Some("1"), Some("0"), Some("1"), Some("sparse"),
            Some("1"), Some("1"), Some("0"), Some(""), None,
        ];
        assert_eq!(names.map(|name| request.header(name)), want);
        // Uploaded and deleted; five micro-steps are too few to measure the speed by.
        assert!(fs::read_dir(&dir).unwrap().flatten().all(|entry| !entry.file_name().to_string_lossy().starts_with("delta-")));
        assert!(!dir.join("throughput.json").exists());
    }

    /// What ends training, as in client.py: AdamW8bit, and the coordinator's refusal, at the
    /// round status or from the heartbeat. A bf16 pool only skips the round.
    #[test]
    fn rounds_stop_like_client() {
        let dir = scratch("stop");
        let (server, _) = coordinator(metadata(json!({"targetOptimizer": "adamw8bit"})), &text(7));
        assert_eq!(block_on(client(&server, &dir).rounds(0)), Exit::Aborted);
        assert!(!server.targets().contains(&"GET /fl/task?format=bf16".into()));

        let (server, deltas) = coordinator(metadata(json!({"targetAutocast": "bf16"})), &text(7));
        assert_eq!(block_on(client(&server, &dir).rounds(2)), Exit::Done);
        let targets = server.targets();
        assert_eq!(targets.iter().filter(|target| target.contains("skip_weights")).count(), 2);
        assert!(!targets.contains(&"GET /fl/task?format=bf16".into()) && deltas.lock().unwrap().is_empty());

        let banned = Server::new(|_| fake::Reply::json(403, json!({"detail": "client banned"})));
        assert_eq!(block_on(client(&banned, &dir).rounds(0)), Exit::Refused);
        let blocked = Server::new(|request| match request.path() {
            "/fl/round_status" => fake::Reply::json(200, json!({"current_round": 1})),
            "/fl/heartbeat" => fake::Reply::json(200, json!({"status": "blocked"})),
            _ => fake::Reply::new(404, ""),
        });
        assert_eq!(block_on(client(&blocked, &dir).rounds(2)), Exit::Refused);

        let stopped = client(&banned, &dir);
        stopped.stop.set();
        let asked = banned.requests().len();
        assert_eq!(block_on({ stopped }.rounds(0)), Exit::Done);
        assert_eq!(banned.requests().len(), asked);
    }

    /// The coordinator hands a task out again until its delta lands: the client waits for
    /// the upload rather than train the task twice.
    #[test]
    fn uploading_tasks_are_not_trained_again() {
        let metadata = metadata(json!({"targetLocalSteps": 2, "targetAccumSteps": 1}));
        let (server, deltas) = slow_coordinator(metadata, &text(7), Duration::from_millis(400));
        assert_eq!(block_on(client(&server, &scratch("again")).rounds(2)), Exit::Done);
        let targets = server.targets();
        let count = |target: &str| targets.iter().filter(|got| *got == target).count();
        assert_eq!(count("GET /fl/task?format=bf16&skip_weights=true"), 2);
        assert_eq!((count("GET /fl/task?format=bf16"), deltas.lock().unwrap().len()), (1, 1));
    }

    /// client.py's heartbeat asks about the task from its metadata on: a task the coordinator
    /// closes while its weights download is not trained.
    #[test]
    fn gone_tasks_are_not_trained() {
        let metadata = metadata(json!({"targetLocalSteps": 2, "targetAccumSteps": 1}));
        let payload = payload(&metadata, None);
        let mut downloading = None::<Instant>;
        let server = Server::new(move |request| match request.path() {
            "/fl/round_status" => fake::Reply::json(200, json!({"current_round": 1})),
            "/fl/heartbeat" => {
                let gone = downloading.is_some_and(|since| since.elapsed() < Duration::from_millis(300));
                fake::Reply::json(200, json!({"status": "ok", "task": if gone { "gone" } else { "active" }}))
            }
            "/fl/task" if request.target.contains("skip_weights=true") => fake::Reply::json(200, metadata.clone()),
            "/fl/task" => {
                downloading = Some(Instant::now());
                fake::Reply::new(200, payload.clone()).delayed(Duration::from_millis(300))
            }
            _ => fake::Reply::new(404, ""),
        });
        assert_eq!(block_on(client(&server, &scratch("gone")).rounds(1)), Exit::Done);
        let targets = server.targets();
        assert!(targets.contains(&"GET /fl/heartbeat?taskId=t".into()));
        assert!(!targets.iter().any(|target| target.contains("chunk_0000") || target == "POST /fl/submit"));
    }

    /// `X-Client-Tokens-Per-Sec`: this device's slowest measured speed, in whole tokens per
    /// second as client.py writes it.
    #[test]
    fn speeds_are_reported_like_client() {
        let dir = scratch("speed");
        let server = Server::new(|_| fake::Reply::new(404, ""));
        let client = client(&server, &dir);
        let reported = |rate: f64| {
            let devices = json!({"BURN-CPU|CPU": {"fp32": {"tok_s": rate}}, "BURN-VULKAN|GPU": {"fp32": {"tok_s": 1.0}}});
            fs::write(&client.throughput.path, json!({"devices": devices}).to_string()).unwrap();
            let header = client.hardware().get("x-client-tokens-per-sec").cloned();
            header.map(|value| value.to_str().unwrap().to_owned())
        };
        let want = ["2000", "2002", "1234"].map(|rate| Some(rate.to_owned()));
        assert_eq!([2000.5, 2001.5, 1234.4].map(reported), want);
    }

    #[cfg(unix)]
    #[test]
    fn sigterm_stops_like_ctrl_c() {
        let stop = Flag::default();
        let stopped = block_on(async {
            quit_on_signals(&stop);
            let pid = std::process::id().to_string();
            assert!(std::process::Command::new("kill").args(["-TERM", &pid]).status().unwrap().success());
            stop.sleep(Duration::from_secs(5)).await
        });
        assert!(stopped);
    }

    #[test]
    fn stale_deltas_are_removed() {
        let dir = scratch("stale");
        let hours_ago = |hours: u64| SystemTime::now() - Duration::from_secs(hours * 3600);
        for (name, at) in [("delta-1-0.gz", hours_ago(2)), ("delta-1-1.gz", hours_ago(0)), ("device_id.json", hours_ago(5))] {
            fs::write(dir.join(name), "x").unwrap();
            File::options().write(true).open(dir.join(name)).unwrap().set_modified(at).unwrap();
        }
        remove_stale_deltas(&dir);
        let mut left: Vec<_> = fs::read_dir(&dir).unwrap().flatten().map(|entry| entry.file_name().into_string().unwrap()).collect();
        left.sort();
        assert_eq!(left, ["delta-1-1.gz", "device_id.json"]);

        // Not while an upload runs: through the server's waits, it may be the one uploading.
        let dir = scratch("uploading");
        let old = dir.join("delta-1-0.gz");
        fs::write(&old, "x").unwrap();
        File::options().write(true).open(&old).unwrap().set_modified(hours_ago(2)).unwrap();
        let metadata = metadata(json!({"targetLocalSteps": 2, "targetAccumSteps": 1}));
        let (server, deltas) = slow_coordinator(metadata, &text(7), Duration::from_millis(400));
        assert_eq!(block_on(client(&server, &dir).rounds(1)), Exit::Done);
        assert!(old.exists() && deltas.lock().unwrap().len() == 1);
    }
}
