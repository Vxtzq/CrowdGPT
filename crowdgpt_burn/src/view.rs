//! What a run shows besides its results, as client.py's `emit` events: log lines, the
//! round's status, training progress and downloads. The terminal dashboard shows them while
//! it runs; otherwise they are lines on stderr, as client.py --headless --no-tui prints them.

use std::sync::{Arc, Mutex, MutexGuard, Once, PoisonError, RwLock};
use std::time::{Duration, Instant};

use log::{Level, LevelFilter, Log, Metadata, Record};

use crate::dashboard::Dashboard;

/// What the round is doing: client.py's `status` event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Idle,
    Waiting,
    Downloading,
    Preparing,
    Training,
    Uploading,
}

impl Status {
    pub fn name(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Waiting => "waiting",
            Self::Downloading => "downloading",
            Self::Preparing => "preparing",
            Self::Training => "training",
            Self::Uploading => "uploading",
        }
    }
}

/// A wait or a download the dashboard names in its header: client.py's `overlay_show`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Overlay {
    WaitCoordinator,
    DownloadWeights,
}

/// Training's progress after a micro-step: client.py's `stats` event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    pub step: u64,
    pub steps: u64,
    pub loss: f64,
    pub tokens_per_sec: f64,
    pub minutes_left: f64,
    pub round: u64,
}

/// What an embedding app hears about the run (the iPadOS app), besides the dashboard or
/// the log lines: see [`observe`].
#[derive(Clone, Debug)]
#[allow(dead_code)] // read by the iPadOS app (ios/), not the command line
pub enum Event<'a> {
    Status(Status),
    Paused(bool),
    /// A download's bytes so far, of the total.
    Progress { done: u64, total: u64 },
    Step(Step),
    /// A delta reached the coordinator; whether it counted it.
    Submitted { counted: bool },
    Log { level: &'static str, message: &'a str },
}

/// Called with every [`Event`], from whichever thread the run is on.
pub type Observer = Box<dyn Fn(&Event) + Send + Sync>;

static OBSERVER: RwLock<Option<Observer>> = RwLock::new(None);

/// Hands every following event to `observer`, or stops with `None`.
#[allow(dead_code)] // the iPadOS app's (ios/), not the command line's
pub fn observe(observer: Option<Observer>) {
    *OBSERVER.write().unwrap_or_else(PoisonError::into_inner) = observer;
}

fn notify(event: &Event) {
    if let Some(observer) = OBSERVER
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
    {
        observer(event);
    }
}

/// The coordinator's verdict on an upload.
pub fn submitted(counted: bool) {
    notify(&Event::Submitted { counted });
}

static DASHBOARD: RwLock<Option<Arc<Dashboard>>> = RwLock::new(None);
static SHOWN: Mutex<Shown> = Mutex::new(Shown {
    step: None,
    step_line: None,
    progress: None,
    progress_line: None,
    observed_progress: None,
});

/// When each kind of event was last shown.
struct Shown {
    step: Option<Instant>,
    step_line: Option<Instant>,
    progress: Option<Instant>,
    progress_line: Option<Instant>,
    observed_progress: Option<Instant>,
}

fn dashboard() -> Option<Arc<Dashboard>> {
    DASHBOARD
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

fn shown() -> MutexGuard<'static, Shown> {
    SHOWN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Shows what follows on `dashboard`, until `detach`. A panic closes it first, so that its
/// message shows.
pub fn attach(dashboard: Arc<Dashboard>) {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let next = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if let Some(dashboard) = detach() {
                dashboard.stop();
            }
            next(info);
        }));
    });
    *DASHBOARD.write().unwrap_or_else(PoisonError::into_inner) = Some(dashboard);
}

pub fn detach() -> Option<Arc<Dashboard>> {
    DASHBOARD
        .write()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
}

/// Whether `every` has passed since `last`, which becomes now if so.
fn due(last: &mut Option<Instant>, every: Duration) -> bool {
    let now = Instant::now();
    let due = last.is_none_or(|last| now - last >= every);
    if due {
        *last = Some(now);
    }
    due
}

pub fn status(status: Status) {
    notify(&Event::Status(status));
    match dashboard() {
        Some(dashboard) => dashboard.status(status),
        None => log::info!("[status] {}", status.name()),
    }
}

pub fn paused(paused: bool) {
    notify(&Event::Paused(paused));
    if let Some(dashboard) = dashboard() {
        dashboard.paused(paused);
    }
}

/// Names `overlay` in the dashboard's header until the returned value is dropped.
pub fn show(overlay: Overlay) -> Showing {
    if let Some(dashboard) = dashboard() {
        dashboard.show(overlay);
    }
    Showing
}

/// Hides the overlay when dropped, as client.py does when what showed it ends.
#[must_use]
pub struct Showing;

impl Drop for Showing {
    fn drop(&mut self) {
        if let Some(dashboard) = dashboard() {
            dashboard.hide();
        }
    }
}

/// A download's bytes so far, of `total`: on the dashboard four times a second, as a line
/// every 5 s.
pub fn progress(done: u64, total: u64) {
    if done >= total || due(&mut shown().observed_progress, Duration::from_millis(250)) {
        notify(&Event::Progress { done, total });
    }
    if let Some(dashboard) = dashboard() {
        if due(&mut shown().progress, Duration::from_millis(250)) {
            dashboard.progress(done, total);
        }
    } else if due(&mut shown().progress_line, Duration::from_secs(5)) {
        const MIB: f64 = (1 << 20) as f64;
        let (done, total) = (done as f64 / MIB, total as f64 / MIB);
        let percent = if total > 0.0 {
            100.0 * done / total
        } else {
            0.0
        };
        log::info!("[progress] {percent:.1}% ({done:.0}/{total:.0} MB)");
    }
}

/// Training's progress, at most four times a second as client.py sends it.
pub fn step(step: Step) {
    let last = step.step >= step.steps;
    if !due(&mut shown().step, Duration::from_millis(250)) && !last {
        return;
    }
    notify(&Event::Step(step));
    if let Some(dashboard) = dashboard() {
        return dashboard.step(step);
    }
    if due(&mut shown().step_line, Duration::from_secs(10)) {
        let Step {
            step,
            steps,
            loss,
            tokens_per_sec,
            minutes_left,
            ..
        } = step;
        log::info!(
            "[train] step {step}/{steps} loss={loss:.4} tps={tokens_per_sec:.0} left={minutes_left:.0}m"
        );
    }
}

/// Python's names for the levels.
fn level_name(level: Level) -> &'static str {
    match level {
        Level::Error => "ERROR",
        Level::Warn => "WARNING",
        Level::Info => "INFO",
        Level::Debug => "DEBUG",
        Level::Trace => "TRACE",
    }
}

/// This crate's log lines go to the dashboard while it runs, else to stderr as client.py's
/// logging writes them.
struct Logger;

impl Log for Logger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        let target = metadata.target();
        if target.starts_with(env!("CARGO_CRATE_NAME")) {
            return metadata.level() <= Level::Info;
        }
        // Burn's and CubeCL's warnings explain a GPU that falls back or fails to open.
        metadata.level() <= Level::Warn && (target.starts_with("cubecl") || target.starts_with("burn"))
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let message = record.args().to_string();
        notify(&Event::Log {
            level: level_name(record.level()),
            message: &message,
        });
        match dashboard() {
            Some(dashboard) => dashboard.log(record.level(), message),
            None => {
                let time = chrono::Local::now().format("%H:%M:%S");
                eprintln!("{time} [{}] {message}", level_name(record.level()));
            }
        }
    }

    fn flush(&self) {}
}

pub fn init() {
    if log::set_logger(&Logger).is_ok() {
        log::set_max_level(LevelFilter::Info);
    }
}
