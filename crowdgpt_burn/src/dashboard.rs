//! The terminal dashboard of `crowdgpt-burn run`, as client.py's `TerminalDashboard`: the
//! round's status, training progress, the loss history and the latest log lines, redrawn
//! 8 times a second. s or space stops and starts training; q quits.

use std::collections::VecDeque;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use chrono::{DateTime, Local};
use log::Level;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Padding, Paragraph};
use ratatui::{DefaultTerminal, Frame};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use crate::view::{Overlay, Status, Step};

const FRAME: Duration = Duration::from_millis(125);
const LOSSES: usize = 240;
const LOGS: usize = 10;
/// rich's grey37 and grey19.
const GREY: Color = Color::Indexed(59);
const DARK: Color = Color::Indexed(236);

/// A key the run acts on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    /// s or space: stop training at the next safe step, or start it again.
    Toggle,
    /// q or Ctrl+C, which raw mode turns into a key.
    Quit,
}

impl Key {
    fn of(key: KeyEvent) -> Option<Self> {
        if key.kind != KeyEventKind::Press {
            return None;
        }
        match key.code {
            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => Some(Self::Quit),
            KeyCode::Char('s' | 'S' | ' ') => Some(Self::Toggle),
            KeyCode::Char('q' | 'Q') => Some(Self::Quit),
            _ => None,
        }
    }
}

/// Who trains where, for the header.
pub struct Header {
    pub username: String,
    pub server: String,
    pub backend: String,
}

struct State {
    header: Header,
    status: Status,
    paused: bool,
    round: u64,
    step: u64,
    steps: u64,
    loss: Option<f64>,
    best: Option<f64>,
    tokens_per_sec: Option<f64>,
    minutes_left: Option<f64>,
    losses: Vec<f64>,
    logs: VecDeque<(DateTime<Local>, Level, String)>,
    overlay: Option<Overlay>,
    done: u64,
    total: u64,
}

pub struct Dashboard {
    state: Mutex<State>,
    closed: AtomicBool,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Dashboard {
    /// Takes over the terminal; the keys pressed come out of the receiver.
    pub fn start(header: Header) -> io::Result<(Arc<Self>, UnboundedReceiver<Key>)> {
        // Raw mode may be on even when the rest failed.
        let terminal = ratatui::try_init().inspect_err(|_| {
            ratatui::try_restore().ok();
        })?;
        let dashboard = Arc::new(Self {
            state: Mutex::new(State::new(header)),
            closed: AtomicBool::new(false),
            thread: Mutex::default(),
        });
        let (keys, pressed) = unbounded_channel();
        let drawing = Arc::clone(&dashboard);
        let thread = thread::Builder::new()
            .name("dashboard".into())
            .spawn(move || drawing.run(terminal, &keys));
        match thread {
            Ok(thread) => *lock(&dashboard.thread) = Some(thread),
            Err(error) => {
                ratatui::try_restore().ok();
                return Err(error);
            }
        }
        Ok((dashboard, pressed))
    }

    /// Stops drawing and gives the terminal back.
    pub fn stop(&self) {
        self.closed.store(true, Ordering::Relaxed);
        let thread = lock(&self.thread).take();
        // Not when the drawing thread itself panicked.
        if let Some(thread) = thread.filter(|thread| thread.thread().id() != thread::current().id())
        {
            thread.join().ok();
        }
        ratatui::try_restore().ok();
    }

    fn run(&self, mut terminal: DefaultTerminal, keys: &UnboundedSender<Key>) {
        while !self.closed.load(Ordering::Relaxed) {
            terminal.draw(|frame| self.state().render(frame)).ok();
            match event::poll(FRAME) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(_) => {
                    thread::sleep(FRAME);
                    continue;
                }
            }
            if let Ok(Event::Key(key)) = event::read()
                && let Some(key) = Key::of(key)
            {
                keys.send(key).ok();
            }
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    pub fn status(&self, status: Status) {
        self.state().status = status;
    }

    pub fn paused(&self, paused: bool) {
        self.state().paused = paused;
    }

    pub fn show(&self, overlay: Overlay) {
        let mut state = self.state();
        (state.overlay, state.done, state.total) = (Some(overlay), 0, 0);
    }

    pub fn hide(&self) {
        let mut state = self.state();
        (state.overlay, state.done, state.total) = (None, 0, 0);
    }

    pub fn progress(&self, done: u64, total: u64) {
        let mut state = self.state();
        (state.done, state.total) = (done, total);
    }

    pub fn step(&self, step: Step) {
        let finite = |value: f64| Some(value).filter(|value| value.is_finite());
        let mut state = self.state();
        (state.step, state.steps, state.round) = (step.step, step.steps, step.round);
        if let Some(loss) = finite(step.loss).filter(|&loss| loss > 0.0) {
            state.loss = Some(loss);
            if state.losses.len() == LOSSES {
                state.losses.remove(0);
            }
            state.losses.push(loss);
            state.best = Some(state.best.map_or(loss, |best| best.min(loss)));
        }
        state.tokens_per_sec = finite(step.tokens_per_sec).or(state.tokens_per_sec);
        state.minutes_left = finite(step.minutes_left).or(state.minutes_left);
    }

    pub fn log(&self, level: Level, message: String) {
        let mut state = self.state();
        if state.logs.len() == LOGS {
            state.logs.pop_front();
        }
        state.logs.push_back((Local::now(), level, message));
    }

    /// What client.py prints when its dashboard closes, if anything trained.
    pub fn summary(&self) -> Option<String> {
        let state = self.state();
        if state.step == 0 && state.steps == 0 && state.losses.is_empty() {
            return None;
        }
        let mut line = format!(
            "Round {} · {} / {} steps",
            state.round,
            thousands(state.step),
            thousands(state.steps)
        );
        if let Some(loss) = state.loss {
            line += &format!(" · last loss {loss:.4}");
        }
        Some(boxed("CrowdGPT session summary", &line))
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl State {
    fn new(header: Header) -> Self {
        Self {
            header,
            status: Status::Idle,
            paused: false,
            round: 0,
            step: 0,
            steps: 0,
            loss: None,
            best: None,
            tokens_per_sec: None,
            minutes_left: None,
            losses: Vec::new(),
            logs: VecDeque::new(),
            overlay: None,
            done: 0,
            total: 0,
        }
    }

    fn render(&self, frame: &mut Frame) {
        let area = frame.area();
        let wide = area.width >= 100 && area.height >= 28;
        let [header, body, footer] = Layout::vertical([
            Constraint::Length(3),
            Constraint::Fill(1),
            Constraint::Length(1),
        ])
        .areas(area);
        self.header(frame, header);
        let (training, graph, activity, rows) = if wide {
            let [left, right] = Layout::horizontal([Constraint::Fill(1); 2]).areas(body);
            let [training, graph] =
                Layout::vertical([Constraint::Fill(1), Constraint::Fill(2)]).areas(left);
            (
                training,
                graph,
                right,
                if area.height >= 36 { 10 } else { 8 },
            )
        } else {
            let fills = [
                Constraint::Fill(3),
                Constraint::Fill(2),
                Constraint::Fill(2),
            ];
            let [training, graph, activity] = Layout::vertical(fills).areas(body);
            (training, graph, activity, 3)
        };
        self.training(frame, training);
        self.graph(frame, graph, rows);
        self.activity(frame, activity, if wide { LOGS } else { 2 });
        let idle = self.status == Status::Idle;
        let action = if self.paused || idle { "start" } else { "stop" };
        let keys = format!(
            "[s] {action} training   [q] quit   ·   Ctrl+C quit   ·   --no-tui for plain logs"
        );
        frame.render_widget(Line::from(keys).dim(), footer);
    }

    fn header(&self, frame: &mut Frame, area: Rect) {
        let block = panel("", Color::Cyan);
        let inner = block.inner(area);
        frame.render_widget(block, area);
        let Header {
            username,
            server,
            backend,
        } = &self.header;
        let mut title = vec![
            "CrowdGPT".bold().cyan(),
            "  terminal trainer".dim(),
            format!("   {username}").bold(),
        ];
        if area.width >= 100 {
            title.push(format!(" · {server}").dim());
        }
        title.push(format!(" · {backend}").dim());
        let (mut text, style) = if self.paused {
            (
                "Paused — press s to start".to_owned(),
                Style::new().yellow().bold(),
            )
        } else {
            let (text, style) = status_text(self.status);
            (text.to_owned(), style)
        };
        if let Some(overlay) = self.overlay.filter(|_| !self.paused) {
            text = match overlay {
                Overlay::WaitCoordinator => "Waiting for coordinator",
                Overlay::DownloadWeights => "Downloading weights",
            }
            .to_owned();
            if self.total > 0 {
                text += &format!(" {:.0}%", 100.0 * self.done as f64 / self.total as f64);
            }
        }
        // The status keeps its width; the title is cut.
        let status = Line::styled(format!("● {text}"), style);
        let widths = [
            Constraint::Fill(1),
            Constraint::Length(status.width() as u16),
        ];
        let [left, right] = Layout::horizontal(widths).spacing(1).areas(inner);
        frame.render_widget(Line::from(title), left);
        frame.render_widget(status, right);
    }

    fn training(&self, frame: &mut Frame, area: Rect) {
        let block = panel(" Training ", Color::Green);
        let width = block.inner(area).width as usize;
        let percent = if self.steps > 0 {
            100.0 * self.step as f64 / self.steps as f64
        } else {
            0.0
        };
        let bar = bar(percent, width.saturating_sub(8).max(12));
        let lines = if self.steps == 0 && self.losses.is_empty() {
            vec![
                Line::from("Waiting for a training assignment…".dim().italic()),
                bar,
            ]
        } else {
            let mut step = vec![
                "Step ".dim(),
                thousands(self.step).bold(),
                format!(" / {}", thousands(self.steps)).dim(),
                format!("   {percent:5.1}%").bold().green(),
            ];
            if self.round > 0 {
                step.push(format!("   round {}", self.round).dim());
            }
            let shown = |value: Option<f64>, digits: usize| {
                value.map_or("—".into(), |value| format!("{value:.digits$}"))
            };
            let mut metrics = vec!["loss ".dim(), shown(self.loss, 4).bold().yellow()];
            if let Some(best) = self.best {
                metrics.extend(["   best ".dim(), format!("{best:.4}").yellow()]);
            }
            metrics.extend([
                "   tps ".dim(),
                shown(self.tokens_per_sec, 0).cyan(),
                "   eta ".dim(),
                eta(self.minutes_left).cyan(),
            ]);
            vec![Line::from(step), bar, Line::from(metrics)]
        };
        frame.render_widget(Paragraph::new(lines).block(block), area);
    }

    fn graph(&self, frame: &mut Frame, area: Rect, rows: usize) {
        let points = if self.losses.len() == 1 {
            "point"
        } else {
            "points"
        };
        let block = panel(
            &format!(" Loss history · {} {points} ", self.losses.len()),
            Color::Yellow,
        );
        let width = block.inner(area).width as usize;
        let lines = if let Some(&latest) = self.losses.last() {
            let low = self.losses.iter().copied().fold(f64::INFINITY, f64::min);
            let high = self
                .losses
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mut lines = chart(&self.losses, width.saturating_sub(4).max(16), rows);
            let axis = format!("min {low:.4}   max {high:.4}");
            lines.push(Line::from(vec![
                axis.dim(),
                format!("   latest {latest:.4}").bold().yellow(),
            ]));
            lines
        } else {
            vec![Line::from(
                "Waiting for the first loss value…".dim().italic(),
            )]
        };
        frame.render_widget(Paragraph::new(lines).block(block), area);
    }

    fn activity(&self, frame: &mut Frame, area: Rect, count: usize) {
        let block = panel(" Activity ", Color::Blue);
        let limit = (block.inner(area).width as usize).saturating_sub(9).max(12);
        let mut lines: Vec<Line> = (self.logs.iter().rev().take(count).rev())
            .map(|(time, level, message)| {
                let style = match level {
                    Level::Error => Style::new().red(),
                    Level::Warn => Style::new().yellow(),
                    _ => Style::new(),
                };
                let time = time.format("%H:%M:%S ").to_string().dim();
                Line::from(vec![time, Span::styled(clip(message, limit, true), style)])
            })
            .collect();
        if lines.is_empty() {
            lines.push(Line::from("No activity yet.".dim().italic()));
        }
        frame.render_widget(Paragraph::new(lines).block(block), area);
    }
}

fn panel(title: &str, color: Color) -> Block<'static> {
    Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(color))
        .title(Line::from(title.to_owned()).centered())
        .padding(Padding::horizontal(1))
}

fn status_text(status: Status) -> (&'static str, Style) {
    match status {
        Status::Idle => ("Idle", Style::new().dim()),
        Status::Waiting => ("Waiting for coordinator", Style::new().yellow()),
        Status::Downloading => ("Downloading weights", Style::new().cyan()),
        Status::Preparing => ("Preparing model", Style::new().cyan()),
        Status::Training => ("Training", Style::new().green().bold()),
        Status::Uploading => ("Uploading delta", Style::new().blue()),
    }
}

/// Python's `f"{n:,}"`.
fn thousands(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// Python's `_fmt_eta`, rounding as Python does.
fn eta(minutes: Option<f64>) -> String {
    let Some(minutes) = minutes.filter(|minutes| minutes.is_finite() && *minutes >= 0.0) else {
        return "—".into();
    };
    let total = (minutes * 60.0).round_ties_even() as u64;
    let (hours, minutes, seconds) = (total / 3600, total % 3600 / 60, total % 60);
    if hours > 0 {
        format!("{hours}h {minutes:02}m")
    } else if minutes > 0 {
        format!("{minutes}m {seconds:02}s")
    } else {
        format!("{seconds}s")
    }
}

fn bar(percent: f64, width: usize) -> Line<'static> {
    let width = width.max(8);
    let filled = (width as f64 * percent.clamp(0.0, 100.0) / 100.0).round_ties_even() as usize;
    Line::from(vec![
        "█".repeat(filled).green(),
        "░".repeat(width - filled).fg(GREY),
    ])
}

/// The last `width` losses (at least 8) as columns of `rows` block characters, from the
/// lowest to the highest; a flat history fills half.
fn chart(values: &[f64], width: usize, rows: usize) -> Vec<Line<'static>> {
    const BLOCKS: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let points = &values[values.len().saturating_sub(width.max(8))..];
    let low = points.iter().copied().fold(f64::INFINITY, f64::min);
    let high = points.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = if high > low { high - low } else { 1.0 };
    let level = |value: f64| {
        if high == low {
            rows * 4
        } else {
            ((value - low) / span * (rows * 8) as f64).round_ties_even() as usize
        }
    };
    (0..rows)
        .rev()
        .map(|row| {
            let cell = |value| level(value).saturating_sub(row * 8).min(8);
            let span = |cell: usize| {
                BLOCKS[cell]
                    .to_string()
                    .fg(if cell > 0 { Color::Green } else { DARK })
            };
            Line::from(
                points
                    .iter()
                    .map(|&value| span(cell(value)))
                    .collect::<Vec<_>>(),
            )
        })
        .collect()
}

/// Python's `_clip`: whitespace collapsed, and at most `limit` characters, the cut marked
/// with … at the end, or at the start with `tail`.
fn clip(text: &str, limit: usize, tail: bool) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let length = text.chars().count();
    if limit == 0 {
        String::new()
    } else if length <= limit {
        text
    } else if tail && limit > 1 {
        let kept: String = text.chars().skip(length - (limit - 1)).collect();
        format!("…{kept}")
    } else {
        let kept: String = text.chars().take(limit - 1).collect();
        format!("{kept}…")
    }
}

/// `body` in a rounded box titled `title`, as rich's `Panel` prints it.
fn boxed(title: &str, body: &str) -> String {
    let width = body.chars().count().max(title.chars().count() + 2) + 2;
    let title = format!(" {title} ");
    let left = (width - title.chars().count()) / 2;
    let right = width - title.chars().count() - left;
    let (top, bottom) = (
        format!("╭{}{title}{}╮", "─".repeat(left), "─".repeat(right)),
        "─".repeat(width),
    );
    format!("{top}\n│ {body:<pad$} │\n╰{bottom}╯", pad = width - 2)
}

#[cfg(test)]
mod tests {
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    use super::*;

    fn plain(line: &Line) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    /// The values client.py's helpers give.
    #[test]
    fn formats_like_client() {
        let charts = [
            (
                vec![5.0, 4.0, 3.5, 3.0, 2.0, 4.5, 1.0],
                10,
                3,
                vec!["█▂   ▅ ", "██▇▄ █ ", "████▆█ "],
            ),
            (vec![2.0, 2.0, 2.0], 8, 2, vec!["   ", "███"]),
            (
                (0..30).map(|i| f64::from(i % 7)).collect(),
                16,
                4,
                vec![
                    "     ▃█     ▃█  ",
                    "    ▅██    ▅██  ",
                    "  ▃████  ▃████  ",
                    " ▅█████ ▅█████ ▅",
                ],
            ),
        ];
        // Ties round to even, as Python's `round`.
        let ties = (vec![0.0, 1.0, 0.0625, 0.3125, 0.1875], 8, 1, vec![" █ ▂▂"]);
        for (values, width, rows, want) in charts.into_iter().chain([ties]) {
            assert_eq!(
                chart(&values, width, rows)
                    .iter()
                    .map(plain)
                    .collect::<Vec<_>>(),
                want
            );
        }
        let bars = [(0.0, 10), (37.5, 20), (100.0, 4), (12.34, 13)]
            .map(|(percent, width)| plain(&bar(percent, width)));
        assert_eq!(
            bars,
            [
                "░░░░░░░░░░",
                "████████░░░░░░░░░░░░",
                "████████",
                "██░░░░░░░░░░░"
            ]
        );
        let ties = [25.0, 45.0, 5.0].map(|percent| plain(&bar(percent, 10)));
        assert_eq!(ties, ["██░░░░░░░░", "████░░░░░░", "░░░░░░░░░░"]);
        let etas = [
            None,
            Some(-1.0),
            Some(0.0),
            Some(0.5),
            Some(1.25),
            Some(59.99),
            Some(61.0),
            Some(125.5),
        ];
        assert_eq!(
            etas.map(eta),
            [
                "—", "—", "0s", "30s", "1m 15s", "59m 59s", "1h 01m", "2h 05m"
            ]
        );
        assert_eq!(
            [2.5, 0.5, 89.5].map(|seconds| eta(Some(seconds / 60.0))),
            ["2s", "0s", "1m 30s"]
        );
        assert_eq!(
            [0, 7, 1234, 1_234_567].map(thousands),
            ["0", "7", "1,234", "1,234,567"]
        );
        let clips = [
            clip("  hello   world  ", 20, false),
            clip("abcdefghij", 5, false),
            clip("abcdefghij", 5, true),
            clip("abc", 0, false),
            clip("abcdef", 1, true),
        ];
        assert_eq!(clips, ["hello world", "abcd…", "…ghij", "", "…"]);
    }

    /// client.py's keys; Ctrl+C is one in raw mode.
    #[test]
    fn keys_are_like_client() {
        let press = |code, modifiers| Key::of(KeyEvent::new(code, modifiers));
        let none = KeyModifiers::NONE;
        let keys = [
            KeyCode::Char('s'),
            KeyCode::Char('S'),
            KeyCode::Char(' '),
            KeyCode::Char('q'),
            KeyCode::Char('Q'),
        ];
        let want = [Key::Toggle, Key::Toggle, Key::Toggle, Key::Quit, Key::Quit].map(Some);
        assert_eq!(keys.map(|code| press(code, none)), want);
        assert_eq!(
            press(KeyCode::Char('c'), KeyModifiers::CONTROL),
            Some(Key::Quit)
        );
        assert_eq!(press(KeyCode::Char('c'), none), None);
        assert_eq!(press(KeyCode::Enter, none), None);
        let release = KeyEvent::new_with_kind(KeyCode::Char('q'), none, KeyEventKind::Release);
        assert_eq!(Key::of(release), None);
    }

    fn state() -> State {
        let header = Header {
            username: "ada".into(),
            server: "https://coordinator.test".into(),
            backend: "BURN-CPU".into(),
        };
        State::new(header)
    }

    fn drawn(state: &State, width: u16, height: u16) -> Vec<String> {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|frame| state.render(frame)).unwrap();
        let buffer = terminal.backend().buffer().clone();
        buffer
            .content
            .chunks(width as usize)
            .map(|row| row.iter().map(|cell| cell.symbol()).collect())
            .collect()
    }

    fn has(screen: &[String], text: &str) -> bool {
        screen.iter().any(|line| line.contains(text))
    }

    /// The panels of client.py's dashboard, but the model's predictions.
    #[test]
    fn draws_like_client() {
        let mut state = state();
        let screen = drawn(&state, 120, 40);
        for text in [
            "CrowdGPT  terminal trainer   ada · https://coordinator.test · BURN-CPU",
            "● Idle",
            "Waiting for a training assignment…",
            "Loss history · 0 points",
            "Waiting for the first loss value…",
            "No activity yet.",
            "[s] start training   [q] quit   ·   Ctrl+C quit   ·   --no-tui for plain logs",
        ] {
            assert!(has(&screen, text), "{text:?} not in\n{}", screen.join("\n"));
        }

        state.status = Status::Training;
        state = with_dashboard(state, |dashboard| {
            for (step, loss) in [(1, 3.5), (2, 0.0), (1234, 3.25), (1235, 3.375)] {
                dashboard.step(Step {
                    step,
                    steps: 2000,
                    loss,
                    tokens_per_sec: 4567.4,
                    minutes_left: 1.25,
                    round: 12,
                });
            }
        });
        state
            .logs
            .push_back((Local::now(), Level::Error, "Round   failed:\nboom".into()));
        let screen = drawn(&state, 120, 40);
        for text in [
            "● Training",
            "Step 1,235 / 2,000    61.8%   round 12",
            "loss 3.3750   best 3.2500   tps 4567   eta 1m 15s",
            "Loss history · 3 points",
            "min 3.2500   max 3.5000   latest 3.3750",
            " Round failed: boom",
            "[s] stop training",
        ] {
            assert!(has(&screen, text), "{text:?} not in\n{}", screen.join("\n"));
        }
        assert_eq!(
            screen.iter().filter(|line| line.contains('█')).count(),
            1 + 10,
            "the bar and 10 chart rows"
        );

        state.overlay = Some(Overlay::DownloadWeights);
        (state.done, state.total) = (1, 3);
        assert!(has(&drawn(&state, 120, 40), "● Downloading weights 33%"));
        state.paused = true;
        let screen = drawn(&state, 120, 40);
        assert!(has(&screen, "● Paused — press s to start") && has(&screen, "[s] start training"));

        // Narrow: no server, 3 chart rows, 2 log lines.
        let screen = drawn(&state, 80, 24);
        assert!(has(&screen, "ada · BURN-CPU") && !has(&screen, "coordinator.test"));
        assert_eq!(
            screen.iter().filter(|line| line.contains('█')).count(),
            1 + 3
        );
        state.header.username = "a-rather-long-username".into();
        let screen = drawn(&state, 80, 24);
        assert_eq!(
            screen[1],
            "│ CrowdGPT  terminal trainer   a-rather-long-usern ● Paused — press s to start │"
        );

        // client.py keeps the last 240 losses.
        state = with_dashboard(state, |dashboard| {
            (1..=300).for_each(|step| {
                dashboard.step(Step {
                    step,
                    steps: 300,
                    loss: 3.0,
                    tokens_per_sec: 1.0,
                    minutes_left: 1.0,
                    round: 1,
                })
            });
        });
        assert!(has(&drawn(&state, 120, 40), "Loss history · 240 points"));

        // The last 10 lines are kept, and shown when wide; 2 when narrow.
        state = with_dashboard(state, |dashboard| {
            (1..=12).for_each(|entry| dashboard.log(Level::Info, format!("entry {entry:02}")));
        });
        let (wide, narrow) = (drawn(&state, 120, 40), drawn(&state, 80, 24));
        assert!(has(&wide, "entry 03") && has(&wide, "entry 12") && !has(&wide, "entry 02"));
        assert!(has(&narrow, "entry 11") && has(&narrow, "entry 12") && !has(&narrow, "entry 10"));
    }

    fn with_dashboard(state: State, change: impl FnOnce(&Dashboard)) -> State {
        let dashboard = Dashboard {
            state: Mutex::new(state),
            closed: AtomicBool::new(false),
            thread: Mutex::default(),
        };
        change(&dashboard);
        dashboard.state.into_inner().unwrap()
    }

    #[test]
    fn summaries_are_like_client() {
        let dashboard = Dashboard {
            state: Mutex::new(state()),
            closed: AtomicBool::new(false),
            thread: Mutex::default(),
        };
        assert_eq!(dashboard.summary(), None);
        dashboard.step(Step {
            step: 1500,
            steps: 2000,
            loss: 3.25,
            tokens_per_sec: 1.0,
            minutes_left: 1.0,
            round: 7,
        });
        let summary = "╭──────────── CrowdGPT session summary ────────────╮\n\
                       │ Round 7 · 1,500 / 2,000 steps · last loss 3.2500 │\n\
                       ╰──────────────────────────────────────────────────╯";
        assert_eq!(dashboard.summary().as_deref(), Some(summary));
    }
}
