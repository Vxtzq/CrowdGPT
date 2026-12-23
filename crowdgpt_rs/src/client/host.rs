//! Running under the CrowdGPT client, which starts this binary the way it starts
//! `crowdgpt-burn run` (see `crowdgpt/client/device/burn_backend.py` there): it
//! reads `[status]`, `[train]` and round lines from stdout, and stops the run
//! with SIGINT. The first signal ends the current micro-step and lets an upload
//! in progress finish; a second one quits at once.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::{Duration, Instant};

/// Time an upload or a wait gets after a stop before the process quits, as in Burn.
pub(crate) const STOP_GRACE: Duration = Duration::from_secs(15);

/// A stop request: the first `request` asks to stop, a second asks to quit now.
#[derive(Default)]
pub(crate) struct StopFlag {
    requested: AtomicBool,
}

impl StopFlag {
    pub(crate) const fn new() -> Self {
        Self {
            requested: AtomicBool::new(false),
        }
    }

    /// Marks a stop; returns whether one was already pending.
    pub(crate) fn request(&self) -> bool {
        self.requested.swap(true, Ordering::Relaxed)
    }

    pub(crate) fn requested(&self) -> bool {
        self.requested.load(Ordering::Relaxed)
    }
}

static STOP: StopFlag = StopFlag::new();

/// Whether SIGINT or SIGTERM asked this run to stop.
pub(crate) fn stop_requested() -> bool {
    STOP.requested()
}

#[cfg(unix)]
extern "C" fn on_stop_signal(_sig: libc::c_int) {
    // Only async-signal-safe calls here: an atomic swap and _exit.
    if STOP.request() {
        unsafe { libc::_exit(130) };
    }
}

/// SIGINT and SIGTERM stop the run at the next safe point; a second signal
/// quits at once. A watcher thread logs the request, since the handler itself
/// must not.
pub(crate) fn install_stop_handlers() {
    #[cfg(unix)]
    // SAFETY: the handler only touches an atomic and calls _exit. SA_RESTART
    // keeps blocking reads and writes elsewhere from failing with EINTR.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_stop_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        action.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut action.sa_mask);
        for sig in [libc::SIGINT, libc::SIGTERM] {
            libc::sigaction(sig, &action, std::ptr::null_mut());
        }
    }
    let _ = std::thread::Builder::new()
        .name("stop-watch".into())
        .spawn(watch_stop);
}

fn watch_stop() {
    let tick = Duration::from_millis(100);
    while !STOP.requested() {
        std::thread::sleep(tick);
    }
    super::log_info(
        "Stopping: the current micro-step ends, and an upload gets 15 s more. Ctrl+C again quits now.",
    );
    let mut since: Option<Instant> = None;
    loop {
        let now = phase();
        if now == Phase::Training {
            since = None;
        } else if force_quit_due(now, since.get_or_insert_with(Instant::now).elapsed()) {
            super::log_info("Stopped: the 15 s grace ran out.");
            #[cfg(unix)]
            unsafe {
                libc::_exit(0)
            };
            #[cfg(not(unix))]
            std::process::exit(0);
        }
        std::thread::sleep(tick);
    }
}

/// What the client is doing, as the stop watcher sees it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Phase {
    Waiting,
    Downloading,
    Preparing,
    Training,
    Uploading,
    /// Training ended; the round is wrapping up. Never printed.
    Finishing,
}

impl Phase {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Phase::Waiting => "waiting",
            Phase::Downloading => "downloading",
            Phase::Preparing => "preparing",
            Phase::Training => "training",
            Phase::Uploading => "uploading",
            Phase::Finishing => "finishing",
        }
    }

    const ALL: [Phase; 6] = [
        Phase::Waiting,
        Phase::Downloading,
        Phase::Preparing,
        Phase::Training,
        Phase::Uploading,
        Phase::Finishing,
    ];
}

static PHASE: AtomicU8 = AtomicU8::new(0);

fn set_phase(phase: Phase) {
    PHASE.store(phase as u8, Ordering::Relaxed);
}

fn phase() -> Phase {
    Phase::ALL[PHASE.load(Ordering::Relaxed) as usize % Phase::ALL.len()]
}

/// Prints `[status] NAME` for the client and records the phase.
pub(crate) fn status(phase: Phase) {
    debug_assert!(phase != Phase::Finishing);
    set_phase(phase);
    super::log_info(&format!("[status] {}", phase.name()));
}

/// Training stopped; the stop grace applies from here on.
pub(crate) fn training_ended() {
    set_phase(Phase::Finishing);
}

/// Whether the stop watcher ends the process now. Training may finish its
/// micro-step however long that takes; any other phase gets `STOP_GRACE` from
/// the moment it was seen after the stop.
pub(crate) fn force_quit_due(phase: Phase, outside_training: Duration) -> bool {
    phase != Phase::Training && outside_training >= STOP_GRACE
}

/// Marks training for the stop watcher until dropped: a stop then lets the
/// micro-step finish instead of starting the grace.
pub(crate) struct Training;

impl Training {
    pub(crate) fn start() -> Self {
        status(Phase::Training);
        Training
    }
}

impl Drop for Training {
    fn drop(&mut self) {
        if phase() == Phase::Training {
            training_ended();
        }
    }
}

/// `[train]` line in the format the client parses:
/// `[train] step N/M loss=X tps=N left=Mm`.
pub(crate) fn train_line(
    step: usize,
    target: usize,
    loss: f64,
    tps: f64,
    minutes_left: f64,
) -> String {
    format!("[train] step {step}/{target} loss={loss:.4} tps={tps:.0} left={minutes_left:.0}m")
}

/// Target step count and minutes left. A cohort task has a fixed step count;
/// a solo task trains until a deadline, so its target is extrapolated from the
/// pace so far.
pub(crate) fn train_progress(
    step: usize,
    cohort_steps: Option<usize>,
    elapsed_s: f64,
    remaining_s: Option<f64>,
) -> (usize, f64) {
    let per_step = if step > 0 && elapsed_s > 0.0 {
        elapsed_s / step as f64
    } else {
        0.0
    };
    match (cohort_steps, remaining_s) {
        (Some(steps), _) => {
            let target = steps.max(step);
            (target, (target - step) as f64 * per_step / 60.0)
        }
        (None, Some(rem)) => {
            let rem = rem.max(0.0);
            let more = if per_step > 0.0 {
                (rem / per_step).round() as usize
            } else {
                0
            };
            (step + more, rem / 60.0)
        }
        (None, None) => (step, 0.0),
    }
}

/// Line logged before the wait for the next round, as Burn logs it.
pub(crate) fn round_end_line(fails: usize, wait_s: u64) -> String {
    if fails == 0 {
        format!("Round complete. Next round in {wait_s}s...")
    } else {
        format!("Round failed ({fails} in a row). Retrying in {wait_s}s...")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn second_request_reports_a_pending_stop() {
        let f = StopFlag::new();
        assert!(!f.requested());
        assert!(!f.request());
        assert!(f.requested());
        assert!(f.request());
    }

    #[test]
    fn phases_print_the_client_status_names() {
        let names: Vec<_> = [
            Phase::Waiting,
            Phase::Downloading,
            Phase::Preparing,
            Phase::Training,
            Phase::Uploading,
        ]
        .iter()
        .map(|p| p.name())
        .collect();
        assert_eq!(
            names,
            [
                "waiting",
                "downloading",
                "preparing",
                "training",
                "uploading"
            ]
        );
    }

    #[test]
    fn training_may_finish_its_micro_step_however_long() {
        assert!(!force_quit_due(Phase::Training, Duration::from_secs(3600)));
    }

    #[test]
    fn other_phases_get_fifteen_seconds_after_a_stop() {
        assert!(!force_quit_due(Phase::Uploading, Duration::from_secs(14)));
        assert!(force_quit_due(Phase::Uploading, Duration::from_secs(15)));
        assert!(force_quit_due(Phase::Waiting, Duration::from_secs(15)));
        assert!(force_quit_due(Phase::Finishing, Duration::from_secs(15)));
    }

    #[test]
    fn train_line_matches_the_client_format() {
        assert_eq!(
            train_line(12, 40, 4.16624, 1373.6, 7.4),
            "[train] step 12/40 loss=4.1662 tps=1374 left=7m"
        );
    }

    #[test]
    fn cohort_progress_counts_down_the_fixed_steps() {
        // 10 of 40 steps in 60 s: 30 steps left at 6 s each.
        let (target, left) = train_progress(10, Some(40), 60.0, None);
        assert_eq!(target, 40);
        assert!((left - 3.0).abs() < 1e-9);
    }

    #[test]
    fn solo_progress_extrapolates_to_the_deadline() {
        // 10 steps in 60 s with 120 s left: 20 more steps.
        let (target, left) = train_progress(10, None, 60.0, Some(120.0));
        assert_eq!(target, 30);
        assert!((left - 2.0).abs() < 1e-9);
    }

    #[test]
    fn progress_never_targets_fewer_steps_than_done() {
        let (target, left) = train_progress(10, None, 0.0, Some(0.0));
        assert_eq!(target, 10);
        assert_eq!(left, 0.0);
        let (target, _) = train_progress(50, Some(40), 60.0, None);
        assert_eq!(target, 50);
    }

    #[test]
    fn round_end_lines_match_burn() {
        assert_eq!(
            round_end_line(0, 10),
            "Round complete. Next round in 10s..."
        );
        assert_eq!(
            round_end_line(2, 10),
            "Round failed (2 in a row). Retrying in 10s..."
        );
    }
}
