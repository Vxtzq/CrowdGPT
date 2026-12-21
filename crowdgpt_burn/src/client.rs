//! `crowdgpt-burn run`: training in the coordinator's rounds, as `client.py --headless` does.
//! Each round: wait for it to open, take a task, train it, and upload its delta in the
//! background while the next round starts.

use std::fs;
use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use reqwest::header::{HeaderMap, HeaderName, HeaderValue};

use crate::bench::ChunkArgs;
use crate::coordinator::{self, Coordinator, DEFAULT_SERVER, Flag, Refused, secs, shown};
use crate::dashboard::{Dashboard, Header, Key};
use crate::data;
use crate::devices::{self, Selector};
use crate::heartbeat::Heartbeat;
use crate::model::{self as model_mod, ModelConfig};
use crate::net;
use crate::placement;
use crate::state::{self, Throughput};
use crate::submit::{Then, Uploader};
use crate::task::{self, Event, Stop, Task, Trainer};
use crate::view::{self, Status, Step};
use crate::weights;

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

    /// Don't train the engram table, as client.py's --no-engram [or env CROWDGPT_ENGRAM=0].
    /// Saves its memory; the coordinator pools such clients only with each other.
    #[arg(long)]
    no_engram: bool,

    /// Rounds to run; 0 runs until stopped
    #[arg(long, default_value_t = 0)]
    rounds: u64,

    /// auto, cpu, cuda, rocm, vulkan, metal, or gpu:N from `crowdgpt-burn devices`
    #[arg(long, default_value = "auto")]
    device: Selector,

    #[command(flatten)]
    chunks: ChunkArgs,

    #[command(flatten)]
    placement: placement::Args,

    /// Force the full-screen terminal dashboard
    #[arg(long)]
    tui: bool,

    /// Use plain log lines instead of the dashboard
    #[arg(long)]
    no_tui: bool,
}

impl Args {
    /// Whether the engram table trains: client.py's `ENGRAM_ACTIVE`, which `--no-engram`
    /// or `CROWDGPT_ENGRAM` other than 1 turns off.
    fn engram(&self) -> bool {
        !self.no_engram && std::env::var("CROWDGPT_ENGRAM").unwrap_or_else(|_| "1".into()) == "1"
    }

    /// As client.py's `_tui_enabled`: on a terminal unless asked otherwise.
    fn dashboard(&self) -> bool {
        let term = std::env::var("TERM").unwrap_or_default().to_lowercase();
        !self.no_tui
            && (self.tui || (term != "dumb" && term != "unknown" && io::stdout().is_terminal()))
    }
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

/// The user's say over the run: Ctrl+C, SIGTERM and the dashboard's keys, as client.py's
/// `HeadlessRunControl`.
#[derive(Clone, Default)]
struct Control {
    /// Ends waits and training: set to quit, and to pause.
    stop: Flag,
    quit: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
}

impl Control {
    /// The first stops training; the second quits at once.
    fn quit(&self) {
        if self.quit.swap(true, Ordering::Relaxed) {
            if let Some(dashboard) = view::detach() {
                dashboard.stop();
            }
            std::process::exit(130);
        }
        log::info!(
            "Stopping: the current micro-step ends, and an upload gets 15 s more. Ctrl+C again quits now."
        );
        self.stop.set();
    }

    fn quitting(&self) -> bool {
        self.quit.load(Ordering::Relaxed)
    }

    /// Stops training at the next safe step, or starts it again.
    fn toggle(&self) {
        if self.quitting() {
            return;
        }
        let paused = !self.paused.fetch_not(Ordering::Relaxed);
        view::paused(paused);
        if paused {
            self.stop.set();
            log::info!("Training stopped at the next safe step. Press s to start again.");
        } else {
            self.stop.clear();
            log::info!("Training started.");
        }
    }

    fn paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    /// Waits while paused; whether to go on.
    async fn resume(&self) -> bool {
        while self.paused() && !self.quitting() {
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        !self.quitting()
    }
}

/// The running client's [`Control`], for an app that embeds the client (the iPadOS app):
/// [`request_stop`] and [`set_paused`] act on it as the dashboard's keys do.
static EMBEDDED: std::sync::Mutex<Option<Control>> = std::sync::Mutex::new(None);

fn embedded() -> Option<Control> {
    EMBEDDED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Stops the run as a first Ctrl+C does: training ends at the next safe step and an upload
/// gets 15 s more. Never quits the process, unlike a second Ctrl+C.
#[allow(dead_code)] // the iPadOS app's (ios/), not the command line's
pub fn request_stop() {
    if let Some(control) = embedded()
        && !control.quitting()
    {
        control.quit();
    }
}

/// Pauses training at the next safe step, or starts it again, as the dashboard's s does.
#[allow(dead_code)] // the iPadOS app's (ios/), not the command line's
pub fn set_paused(paused: bool) {
    if let Some(control) = embedded()
        && control.paused() != paused
    {
        control.toggle();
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
    /// `_BS_STATE["declared"]`: the batch estimate of the last round that got its text.
    declared: Option<usize>,
    throughput: Throughput,
    uploader: Uploader,
    /// Downloads the next weights after each upload.
    prefetch: bool,
    control: Control,
}

impl Client {
    /// The task request's description of this client, as client.py's `_hardware_headers`
    /// gives it for an fp32-only client without `torch.compile`. The coordinator pools
    /// only clients whose backend, engram and compilation match.
    fn hardware(&self) -> HeaderMap {
        let engram = if self.config.engram_numel() > 0 {
            "1"
        } else {
            "0"
        };
        let (memory_gb, cpu) = (
            self.trainer.memory_gb,
            devices::is_cpu(&self.trainer.device),
        );
        let batch =
            placement::recommend_batch_size(&self.config, memory_gb, self.config.max_seq_len, cpu);
        let headers = [
            ("x-client-backend", self.backend.to_owned()),
            ("x-client-batch-size", batch.to_string()),
            (
                "x-client-batch-size-declared",
                self.declared.unwrap_or(batch).to_string(),
            ),
            ("x-client-oom-downscales", "0".into()),
            ("x-client-vram-gb", format!("{memory_gb:.2}")),
            ("x-client-gpu-name", self.gpu.clone()),
            ("x-client-autocast", model_mod::autocast(&self.trainer.device).into()),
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
        let measured = self
            .throughput
            .reported()
            .map(|rate| ("x-client-tokens-per-sec", format!("{rate:.0}")));
        let headers = headers.into_iter().chain(measured);
        headers
            .filter_map(|(name, value)| {
                Some((
                    HeaderName::from_static(name),
                    HeaderValue::from_str(&value).ok()?,
                ))
            })
            .collect()
    }

    /// Runs rounds until `max` (0: no limit), the user's quit, or a refusal; returns why it
    /// ended early.
    async fn rounds(&mut self, max: u64) -> (Exit, Option<String>) {
        let (mut count, mut fails) = (0, 0);
        let (exit, reason) = loop {
            if !self.control.resume().await {
                break (Exit::Done, None);
            }
            count += 1;
            log::info!(
                "Round {count}{}",
                if max > 0 {
                    format!("/{max}")
                } else {
                    String::new()
                }
            );
            match self.round().await {
                Ok(()) => fails = 0,
                Err(End::Task(Stop::Skip(reason))) => {
                    log::info!("{reason}");
                    fails = 0;
                }
                Err(End::Task(Stop::Failed(error))) => {
                    log::error!("Round failed: {error}");
                    fails += 1;
                }
                Err(End::Task(Stop::Abort(reason))) => {
                    break (Exit::Aborted, Some(format!("Training stopped: {reason}")));
                }
                Err(End::Refused(reason)) => {
                    let reason = format!(
                        "The coordinator refused to hand out work ({reason}). Training stopped."
                    );
                    break (Exit::Refused, Some(reason));
                }
            }
            if self.control.quitting() {
                break (Exit::Done, None);
            }
            // As client.py: a round the user paused is not counted against `max`.
            if self.control.paused() {
                continue;
            }
            if max > 0 && count >= max {
                break (Exit::Done, None);
            }
            // Every retry downloads the weights again.
            let wait = if fails == 0 {
                10
            } else {
                (10 << (fails - 1).min(5)).min(300)
            };
            if fails == 0 {
                log::info!("Round complete. Next round in {wait}s...");
            } else {
                log::info!("Round failed ({fails} in a row). Retrying in {wait}s...");
            }
            if self.control.stop.sleep(secs(f64::from(wait))).await && self.control.quitting() {
                break (Exit::Done, None);
            }
        };
        if let Some(reason) = &reason {
            log::info!("{reason}");
        }
        // The last delta uploads to the end, unless the user is quitting.
        self.uploader
            .finish(self.control.stop.is_set().then(|| secs(15.0)))
            .await;
        (exit, reason)
    }

    async fn round(&mut self) -> Result<(), End> {
        view::status(Status::Waiting);
        let stop = &self.control.stop;
        let Some(status) = self.coordinator.wait_for_round(stop).await? else {
            return Ok(());
        };
        let heartbeat = Heartbeat::start(
            self.coordinator.clone(),
            status["current_round"].clone(),
            stop,
        );
        let result = self
            .task(&heartbeat, status["current_round"].as_u64().unwrap_or(0))
            .await;
        let rejected = heartbeat.close().await;
        if !self.uploader.active() {
            remove_stale_deltas(&self.trainer.dir);
        }
        match (rejected, result) {
            // The heartbeat's refusal ends training whatever else ended the round, unless the user did.
            (Some(reason), result) if !self.control.stop.is_set() => match result {
                Err(End::Refused(reason)) => Err(End::Refused(reason)),
                Err(End::Task(stop @ (Stop::Failed(_) | Stop::Abort(_)))) => Err(End::Refused(
                    format!("{reason} (the round had also failed: {stop})"),
                )),
                _ => Err(End::Refused(reason)),
            },
            (_, result) => result,
        }
    }

    /// The round's task: its metadata and weights, training, and its delta to the uploader.
    async fn task(&mut self, heartbeat: &Heartbeat, round: u64) -> Result<(), End> {
        let hardware = self.hardware();
        log::info!("Fetching task metadata...");
        let Some(metadata) = self
            .coordinator
            .task_metadata(&hardware, &heartbeat.end)
            .await?
        else {
            return Ok(());
        };
        let allow_bf16 = model_mod::autocast(&self.trainer.device) == "bf16";
        let mut task = Task::parse_for(&metadata, self.config, allow_bf16)?;
        if self.uploader.uploading(&task.id) {
            let id = shown(&task.id);
            log::info!(
                "Task {id} is the one whose delta is still uploading; waiting for it to land before taking new \
                 work."
            );
            self.uploader.wait(&self.control.stop).await;
            return Ok(());
        }
        heartbeat.track(Some(&task.id));

        let mut start = None;
        if metadata["weights"]["source"] == "huggingface" {
            log::info!("Checking weights on Hugging Face...");
            let files = weights::from_hf(&self.http, &self.cache, &metadata, &self.config);
            match self.control.stop.unless(files).await {
                None => return Ok(()),
                Some(Ok(files)) => start = Some(files),
                Some(Err(error)) => {
                    log::info!("Hugging Face weight download failed: {error}");
                    log::info!("Falling back to coordinator weight stream...");
                }
            }
        }
        let start = match start {
            Some(start) => start,
            None => {
                log::info!("Downloading weights from coordinator...");
                let payload = self
                    .coordinator
                    .task_payload(&hardware, &self.config, &heartbeat.end)
                    .await?;
                let Some((metadata, start)) = payload else {
                    return Ok(());
                };
                task = Task::parse_for(&metadata, self.config, allow_bf16)?;
                heartbeat.track(Some(&task.id));
                start
            }
        };
        view::status(Status::Preparing);
        let Some(windows) = self
            .control
            .stop
            .unless(data::load(&self.http, &self.hub, &task.data))
            .await
        else {
            return Ok(());
        };
        let windows = windows.map_err(Stop::from)?;
        let (chunk, count, steps, batch) = (task.data.chunk, windows.len(), task.steps, task.batch);
        log::info!(
            "[COHORT] chunk {chunk}: {count} windows for {steps} steps x bs {batch}, in the pool's order"
        );
        self.declared = Some(self.trainer.place(&task).estimate);

        let task_id = task.id.clone();
        let (trainer, stop) = (Arc::clone(&self.trainer), heartbeat.end.clone());
        let training = tokio::task::spawn_blocking(move || {
            let mut trained = None;
            let result = trainer.run(
                &task,
                &start,
                windows,
                || stop.is_set(),
                |event| match event {
                    Event::Status(status) => view::status(status),
                    Event::Step {
                        step,
                        steps,
                        loss,
                        tokens_per_sec,
                        seconds_left,
                        ..
                    } => {
                        view::step(Step {
                            step,
                            steps,
                            loss,
                            tokens_per_sec,
                            minutes_left: seconds_left / 60.0,
                            round,
                        });
                    }
                    Event::Preview { step, cards } => {
                        let cards: Vec<_> = cards
                            .into_iter()
                            .map(|card| {
                                serde_json::json!({
                                    "context_ids": card.context_ids,
                                    "target_id": card.target_id,
                                    "pred_id": card.pred_id,
                                    "prob": card.prob,
                                })
                            })
                            .collect();
                        log::info!(
                            "[preview] {}",
                            serde_json::json!({"step": step, "cards": cards})
                        );
                    }
                    Event::Trained { tokens, seconds } => trained = Some((tokens, seconds)),
                },
            );
            (result, trained)
        });
        // A panic, such as running out of GPU memory, would come back every round.
        let crashed = |_| Stop::Abort("training crashed (see the panic above).".into());
        let (result, trained) = training.await.map_err(crashed)?;
        // Also when the round ended mid-task: a slow device cut off at the deadline is the one
        // whose next pool needs fewer steps. Not after the user's stop, as another program may
        // have been competing for the device.
        if let Some((tokens, seconds)) = trained
            && !self.control.stop.is_set()
            && let Some(rate) = self.throughput.record(tokens, seconds)
        {
            let reported = self.throughput.reported().unwrap_or(rate);
            let this = tokens as f64 / seconds;
            log::info!(
                "[THROUGHPUT] {this:.0} tok/s this task (fp32); reporting {reported:.0} tok/s to the coordinator"
            );
        }
        let delta = result?;
        heartbeat.track(None);
        let then = self.prefetch.then(|| {
            let (http, cache, config) = (self.http.clone(), self.cache.clone(), self.config);
            let stop = self.control.stop.clone();
            Box::pin(async move {
                // Never asks the coordinator, so it takes no pool place.
                let _ = stop.unless(weights::prefetch(&http, &cache, &config)).await;
            }) as Then
        });
        self.uploader
            .hand_over(&self.coordinator, delta, task_id, heartbeat, then)
            .await;
        Ok(())
    }
}

/// Removes the delta files left over for an hour: an upload that failed to delete its own,
/// or a run that was killed.
fn remove_stale_deltas(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let age = entry
            .metadata()
            .and_then(|file| file.modified())
            .ok()
            .and_then(|modified| modified.elapsed().ok());
        let stale = name.starts_with("delta-")
            && name.ends_with(".gz")
            && age.is_some_and(|age| age > STALE_DELTA);
        if stale && fs::remove_file(entry.path()).is_ok() {
            log::info!("[cache] removed stale {name}");
        }
    }
}

/// The session token to train with, `None` for --anon.
async fn token(args: &Args, dir: &Path) -> Result<Option<String>, String> {
    if args.anon {
        return Ok(None);
    }
    let env = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
    if let Some(token) = args
        .token
        .clone()
        .filter(|token| !token.is_empty())
        .or_else(|| env("CROWDGPT_TOKEN"))
    {
        return Ok(Some(token));
    }
    let password = args
        .password
        .clone()
        .filter(|password| !password.is_empty())
        .or_else(|| env("CROWDGPT_PASSWORD"));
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

/// Ctrl+C and SIGTERM quit, as in client.py.
fn quit_on_signals(control: &Control) {
    #[cfg(unix)]
    if let Ok(mut terminate) =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
    {
        let control = control.clone();
        tokio::spawn(async move {
            while terminate.recv().await.is_some() {
                control.quit();
            }
        });
    }
    let control = control.clone();
    tokio::spawn(async move {
        while tokio::signal::ctrl_c().await.is_ok() {
            control.quit();
        }
    });
}

/// Opens the dashboard if it is wanted and the terminal takes it; its keys act on `control`.
fn open_dashboard(args: &Args, dir: &Path, backend: &str, control: &Control) {
    if !args.dashboard() {
        return;
    }
    let username = args
        .user
        .clone()
        .or_else(|| state::saved_username(dir))
        .unwrap_or("saved session".into());
    let header = Header {
        username,
        server: args.server.clone(),
        backend: backend.into(),
    };
    let (dashboard, mut keys) = match Dashboard::start(header) {
        Ok(started) => started,
        Err(error) => {
            log::warn!("Terminal dashboard unavailable ({error}); using plain logs.");
            return;
        }
    };
    view::attach(dashboard);
    let control = control.clone();
    tokio::spawn(async move {
        while let Some(key) = keys.recv().await {
            match key {
                Key::Toggle => control.toggle(),
                Key::Quit => control.quit(),
            }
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
    log::info!(
        "Training on {gpu} ({backend}), device id {short}…, coordinator {}",
        args.server
    );
    let memory_gb = args.placement.memory(&device);
    let (coordinator, http) = match (
        Coordinator::new(&args.server, token.as_deref(), &device_id),
        net::client(),
    ) {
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
    let control = Control::default();
    *EMBEDDED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(control.clone());
    quit_on_signals(&control);
    open_dashboard(args, &dir, backend, &control);
    let config = if args.engram() {
        ModelConfig::default()
    } else {
        log::info!("Engram off: the engram table is neither downloaded nor trained.");
        ModelConfig {
            engram_rows: 0,
            ..ModelConfig::default()
        }
    };
    let trainer = Trainer {
        device,
        chunks: args.chunks,
        memory_gb,
        layout: args.placement.layout,
        dir: dir.clone(),
    };
    let mut client = Client {
        coordinator,
        trainer: Arc::new(trainer),
        config,
        hub: data::HUB.into(),
        http,
        cache,
        backend,
        throughput: Throughput {
            path: dir.join("throughput.json"),
            key: format!("{backend}|{gpu}"),
        },
        gpu,
        declared: None,
        uploader: Uploader::default(),
        prefetch: true,
        control,
    };
    let (exit, reason) = client.rounds(args.rounds).await;
    EMBEDDED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    // Unless a panic closed it already.
    if let Some(dashboard) = view::detach() {
        dashboard.stop();
        if let Some(summary) = dashboard.summary() {
            println!("{summary}");
        }
        // It took the reason along.
        if let Some(reason) = reason {
            log::error!("{reason}");
        }
    }
    exit
}

pub fn run(args: &Args) -> ExitCode {
    ExitCode::from(run_code(args))
}

/// [`run`]'s exit code as a number, for an app that embeds the client.
pub fn run_code(args: &Args) -> u8 {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build();
    let exit = runtime.map_or_else(
        |error| {
            eprintln!("crowdgpt-burn run: {error}");
            Exit::Failed
        },
        |runtime| runtime.block_on(start(args)),
    );
    exit as u8
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::sync::Mutex;
    use std::thread;
    use std::time::{Instant, SystemTime};

    use serde_json::{Value, json};

    use super::*;
    use crate::fake::{self, Server, block_on};
    use crate::task::tests::{TINY, metadata, payload, text, trainer, windows};

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "crowdgpt-burn-client-{name}-{}",
            std::process::id()
        ));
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
            declared: None,
            throughput: Throughput {
                path: dir.join("throughput.json"),
                key: "BURN-CPU|CPU".into(),
            },
            uploader: Uploader::default(),
            prefetch: false,
            control: Control::default(),
        }
    }

    const CHUNK: &str = "/datasets/Vxtzq/CrowdGPT/resolve/main/chunks/chunk_0000.bin";

    /// A coordinator with an open round and one task, and Hugging Face with the task's text;
    /// keeps the deltas it gets.
    fn coordinator(metadata: Value, tokens: &[u32]) -> (Server, Arc<Mutex<Vec<Vec<u8>>>>) {
        slow_coordinator(metadata, tokens, Duration::ZERO)
    }

    /// The same, taking `upload` to answer an upload.
    fn slow_coordinator(
        metadata: Value,
        tokens: &[u32],
        upload: Duration,
    ) -> (Server, Arc<Mutex<Vec<Vec<u8>>>>) {
        busy_coordinator(metadata, tokens, upload, || false)
    }

    /// The same, aggregating while `busy`.
    fn busy_coordinator(
        metadata: Value,
        tokens: &[u32],
        upload: Duration,
        busy: impl Fn() -> bool + Send + 'static,
    ) -> (Server, Arc<Mutex<Vec<Vec<u8>>>>) {
        let payload = payload(&metadata, None);
        let chunk: Vec<u8> = tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        let deltas = Arc::new(Mutex::new(Vec::new()));
        let kept = Arc::clone(&deltas);
        let server = Server::new(move |request| match request.path() {
            "/fl/round_status" if busy() => {
                fake::Reply::json(200, json!({"current_round": 1, "is_aggregating": true}))
            }
            "/fl/round_status" => fake::Reply::json(
                200,
                json!({"current_round": 1, "max_round_hours": 2, "round_elapsed_hours": 0}),
            ),
            "/fl/heartbeat" => fake::Reply::json(200, json!({"status": "ok", "task": "active"})),
            "/fl/task" if request.target.contains("skip_weights=true") => {
                fake::Reply::json(200, metadata.clone())
            }
            "/fl/task" => fake::Reply::new(200, payload.clone()),
            CHUNK => match request
                .header("range")
                .and_then(|range| range.strip_prefix("bytes=")?.split_once('-'))
            {
                Some((start, end)) => {
                    fake::Reply::new(206, &chunk[start.parse().unwrap()..=end.parse().unwrap()])
                }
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
        assert_eq!(block_on(client(&server, &dir).rounds(1)).0, Exit::Done);

        let (metadata, start) = weights::from_payload(payload(&metadata, None), &TINY).unwrap();
        let task = Task::parse(&metadata, TINY).unwrap();
        let reference = trainer(&scratch("reference")).run(
            &task,
            &start,
            windows(&task, &tokens),
            || false,
            |_| {},
        );
        assert_eq!(
            *deltas.lock().unwrap(),
            [fs::read(reference.unwrap().path).unwrap()]
        );

        let targets = server.targets();
        let beats = |target: &&String| {
            target.starts_with("GET /fl/heartbeat") || target == &"GET /fl/round_status"
        };
        let main: Vec<_> = targets
            .iter()
            .skip(1)
            .filter(|target| !beats(target))
            .collect();
        assert_eq!(targets[0], "GET /fl/round_status");
        assert_eq!(
            main,
            [
                "GET /fl/task?format=bf16&skip_weights=true",
                "GET /fl/task?format=bf16",
                &format!("HEAD {CHUNK}"),
                &format!("GET {CHUNK}"),
                "POST /fl/submit",
            ]
        );
        assert!(targets.contains(&"GET /fl/heartbeat?taskId=t".into()));

        let request = server
            .requests()
            .into_iter()
            .find(|request| request.target.contains("skip_weights"))
            .unwrap();
        let names = [
            "authorization",
            "x-client-device",
            "x-client-version",
            "x-client-engram-codec",
            "x-client-backend",
            "x-client-batch-size",
            "x-client-batch-size-declared",
            "x-client-oom-downscales",
            "x-client-vram-gb",
            "x-client-gpu-name",
            "x-client-autocast",
            "x-client-optim",
            "x-client-optim-can-fp32",
            "x-client-optim-can-8bit",
            "x-client-engram",
            "x-client-delta-codec",
            "x-client-target-lr",
            "x-client-target-warmup",
            "x-client-compiled",
            "x-client-compute-cap",
            "x-client-tokens-per-sec",
        ];
        let want = [
            Some("Bearer tok"),
            Some("0123456789abcdef"),
            Some("4.24"),
            Some("q4"),
            Some("BURN-CPU"),
            Some("2"),
            Some("2"),
            Some("0"),
            Some("8.00"),
            Some("CPU"),
            Some("fp32"),
            Some("adamw32"),
            Some("1"),
            Some("0"),
            Some("1"),
            Some("sparse"),
            Some("1"),
            Some("1"),
            Some("0"),
            Some(""),
            None,
        ];
        assert_eq!(names.map(|name| request.header(name)), want);
        // Uploaded and deleted; five micro-steps are too few to measure the speed by.
        assert!(
            fs::read_dir(&dir)
                .unwrap()
                .flatten()
                .all(|entry| !entry.file_name().to_string_lossy().starts_with("delta-"))
        );
        assert!(!dir.join("throughput.json").exists());
    }

    /// What ends training, as in client.py: AdamW8bit, and the coordinator's refusal, at the
    /// round status or from the heartbeat. A bf16 pool only skips the round.
    #[test]
    fn rounds_stop_like_client() {
        let dir = scratch("stop");
        let (server, _) = coordinator(metadata(json!({"targetOptimizer": "adamw8bit"})), &text(7));
        let (exit, reason) = block_on(client(&server, &dir).rounds(0));
        let want =
            "Training stopped: This task requires AdamW8bit, which crowdgpt-burn cannot run.";
        assert_eq!((exit, reason.as_deref()), (Exit::Aborted, Some(want)));
        assert!(
            !server
                .targets()
                .contains(&"GET /fl/task?format=bf16".into())
        );

        let (server, deltas) = coordinator(metadata(json!({"targetAutocast": "bf16"})), &text(7));
        assert_eq!(block_on(client(&server, &dir).rounds(2)).0, Exit::Done);
        let targets = server.targets();
        assert_eq!(
            targets
                .iter()
                .filter(|target| target.contains("skip_weights"))
                .count(),
            2
        );
        assert!(
            !targets.contains(&"GET /fl/task?format=bf16".into())
                && deltas.lock().unwrap().is_empty()
        );

        let banned = Server::new(|_| fake::Reply::json(403, json!({"detail": "client banned"})));
        let (exit, reason) = block_on(client(&banned, &dir).rounds(0));
        let want = "The coordinator refused to hand out work (coordinator rejected: HTTP 403 — client banned). \
                    Training stopped.";
        assert_eq!((exit, reason.as_deref()), (Exit::Refused, Some(want)));
        let blocked = Server::new(|request| match request.path() {
            "/fl/round_status" => fake::Reply::json(200, json!({"current_round": 1})),
            "/fl/heartbeat" => fake::Reply::json(200, json!({"status": "blocked"})),
            _ => fake::Reply::new(404, ""),
        });
        assert_eq!(block_on(client(&blocked, &dir).rounds(2)).0, Exit::Refused);

        let stopped = client(&banned, &dir);
        stopped.control.quit();
        let asked = banned.requests().len();
        assert_eq!(block_on({ stopped }.rounds(0)).0, Exit::Done);
        assert_eq!(banned.requests().len(), asked);
    }

    /// The coordinator hands a task out again until its delta lands: the client waits for
    /// the upload rather than train the task twice.
    #[test]
    fn uploading_tasks_are_not_trained_again() {
        let metadata = metadata(json!({"targetLocalSteps": 2, "targetAccumSteps": 1}));
        let (server, deltas) = slow_coordinator(metadata, &text(7), Duration::from_millis(400));
        assert_eq!(
            block_on(client(&server, &scratch("again")).rounds(2)).0,
            Exit::Done
        );
        let targets = server.targets();
        let count = |target: &str| targets.iter().filter(|got| *got == target).count();
        assert_eq!(count("GET /fl/task?format=bf16&skip_weights=true"), 2);
        assert_eq!(
            (
                count("GET /fl/task?format=bf16"),
                deltas.lock().unwrap().len()
            ),
            (1, 1)
        );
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
                let gone =
                    downloading.is_some_and(|since| since.elapsed() < Duration::from_millis(300));
                fake::Reply::json(
                    200,
                    json!({"status": "ok", "task": if gone { "gone" } else { "active" }}),
                )
            }
            "/fl/task" if request.target.contains("skip_weights=true") => {
                fake::Reply::json(200, metadata.clone())
            }
            "/fl/task" => {
                downloading = Some(Instant::now());
                fake::Reply::new(200, payload.clone()).delayed(Duration::from_millis(300))
            }
            _ => fake::Reply::new(404, ""),
        });
        assert_eq!(
            block_on(client(&server, &scratch("gone")).rounds(1)).0,
            Exit::Done
        );
        let targets = server.targets();
        assert!(targets.contains(&"GET /fl/heartbeat?taskId=t".into()));
        assert!(
            !targets
                .iter()
                .any(|target| target.contains("chunk_0000") || target == "POST /fl/submit")
        );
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
            fs::write(
                &client.throughput.path,
                json!({"devices": devices}).to_string(),
            )
            .unwrap();
            let header = client.hardware().get("x-client-tokens-per-sec").cloned();
            header.map(|value| value.to_str().unwrap().to_owned())
        };
        let want = ["2000", "2002", "1234"].map(|rate| Some(rate.to_owned()));
        assert_eq!([2000.5, 2001.5, 1234.4].map(reported), want);
    }

    /// `--no-engram` builds the model without the engram table and says so in
    /// `X-Client-Engram`, which the coordinator pools by.
    #[test]
    fn no_engram_like_client() {
        use clap::{Args as _, FromArgMatches as _};
        let parse = |words: &[&str]| {
            let command = clap::Command::new("run").no_binary_name(true);
            let matches = Args::augment_args(command).try_get_matches_from(words).unwrap();
            Args::from_arg_matches(&matches).unwrap()
        };
        assert!(!parse(&["--anon", "--no-engram"]).engram());
        if std::env::var_os("CROWDGPT_ENGRAM").is_none() {
            assert!(parse(&["--anon"]).engram());
        }
        let dir = scratch("engram");
        let server = Server::new(|_| fake::Reply::new(404, ""));
        let header = |client: &Client| client.hardware()["x-client-engram"].clone();
        let mut client = client(&server, &dir);
        assert_eq!(header(&client), "1");
        client.config.engram_rows = 0;
        assert_eq!(header(&client), "0");
    }

    #[cfg(unix)]
    #[test]
    fn sigterm_stops_like_ctrl_c() {
        let control = Control::default();
        let stopped = block_on(async {
            quit_on_signals(&control);
            let pid = std::process::id().to_string();
            assert!(
                std::process::Command::new("kill")
                    .args(["-TERM", &pid])
                    .status()
                    .unwrap()
                    .success()
            );
            control.stop.sleep(Duration::from_secs(5)).await
        });
        assert!(stopped && control.quitting());
    }

    /// s stops training and waits until it is pressed again, as client.py's
    /// `HeadlessRunControl`; a quit ends the wait, and the keys do nothing after it.
    #[test]
    fn pauses_like_client() {
        let dir = scratch("pause");
        let (server, deltas) = coordinator(
            metadata(json!({"targetLocalSteps": 2, "targetAccumSteps": 1})),
            &text(7),
        );
        let mut paused = client(&server, &dir);
        let control = paused.control.clone();
        control.toggle();
        assert!(control.paused() && control.stop.is_set());
        let (exit, asked) = thread::scope(|scope| {
            let resume = scope.spawn(|| {
                thread::sleep(Duration::from_millis(600));
                let asked = server.requests().len();
                control.toggle();
                asked
            });
            (block_on(paused.rounds(1)), resume.join().unwrap())
        });
        assert_eq!((exit, asked), ((Exit::Done, None), 0));
        assert!(!control.paused() && !control.stop.is_set());
        assert_eq!(deltas.lock().unwrap().len(), 1);

        // A round paused while it waits for the coordinator doesn't count: training goes on
        // once started again.
        let pressed = Arc::new(AtomicBool::new(false));
        let busy = Arc::clone(&pressed);
        let metadata = metadata(json!({"targetLocalSteps": 2, "targetAccumSteps": 1}));
        let (server, deltas) = busy_coordinator(metadata, &text(7), Duration::ZERO, move || {
            !busy.load(Ordering::Relaxed)
        });
        let mut waiting = client(&server, &dir);
        let control = waiting.control.clone();
        let exit = thread::scope(|scope| {
            scope.spawn(|| {
                while server.requests().is_empty() {
                    thread::sleep(Duration::from_millis(10));
                }
                control.toggle();
                pressed.store(true, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(300));
                control.toggle();
            });
            block_on(waiting.rounds(1))
        });
        assert_eq!(
            (exit, deltas.lock().unwrap().len()),
            ((Exit::Done, None), 1)
        );

        let quit = client(&server, &dir);
        quit.control.toggle();
        quit.control.quit();
        quit.control.toggle();
        assert!(quit.control.paused() && quit.control.stop.is_set());
        let asked = server.requests().len();
        assert_eq!(block_on({ quit }.rounds(0)), (Exit::Done, None));
        assert_eq!(server.requests().len(), asked);
    }

    #[test]
    fn stale_deltas_are_removed() {
        let dir = scratch("stale");
        let hours_ago = |hours: u64| SystemTime::now() - Duration::from_secs(hours * 3600);
        for (name, at) in [
            ("delta-1-0.gz", hours_ago(2)),
            ("delta-1-1.gz", hours_ago(0)),
            ("device_id.json", hours_ago(5)),
        ] {
            fs::write(dir.join(name), "x").unwrap();
            File::options()
                .write(true)
                .open(dir.join(name))
                .unwrap()
                .set_modified(at)
                .unwrap();
        }
        remove_stale_deltas(&dir);
        let mut left: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|entry| entry.file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(left, ["delta-1-1.gz", "device_id.json"]);

        // Not while an upload runs: through the server's waits, it may be the one uploading.
        let dir = scratch("uploading");
        let old = dir.join("delta-1-0.gz");
        fs::write(&old, "x").unwrap();
        File::options()
            .write(true)
            .open(&old)
            .unwrap()
            .set_modified(hours_ago(2))
            .unwrap();
        let metadata = metadata(json!({"targetLocalSteps": 2, "targetAccumSteps": 1}));
        let (server, deltas) = slow_coordinator(metadata, &text(7), Duration::from_millis(400));
        assert_eq!(block_on(client(&server, &dir).rounds(1)).0, Exit::Done);
        assert!(old.exists() && deltas.lock().unwrap().len() == 1);
    }
}
