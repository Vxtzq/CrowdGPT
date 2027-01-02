//! Requests to the coordinator as client.py makes them: the round's status, the task, the
//! session check, and GETs that move on to the next orchestrator when one can't be reached.

use std::future::{Future, poll_fn};
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::Poll;
use std::time::{Duration, Instant};

use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use reqwest::{Client, ClientBuilder, Response, StatusCode};
use serde_json::{Value, json};

use crate::data::Result;
use crate::model::ModelConfig;
use crate::net;
use crate::task::truthy;
use crate::view::{self, Overlay, Status};
use crate::weights::{self, Start};

pub const DEFAULT_SERVER: &str = "https://server.crowdgpt.net";
/// The legacy v1.6 protocol version; the server gates requests on it.
pub const CLIENT_VERSION: &str = "4.24";
/// The current client release whose protocol v1.7 Burn speaks.
pub const V17_CLIENT_VERSION: &str = "4.56";
/// The last minutes of a round, kept for uploads: no task starts or trains on in them.
const UPLOAD_RESERVE_MIN: f64 = 3.0;
/// How long POSTs keep waiting out 429 and 503 replies.
const MAX_RETRY_WAIT: u64 = 7200;

/// `seconds` as a wait, in milliseconds under test.
pub fn secs(seconds: f64) -> Duration {
    Duration::from_secs_f64(if cfg!(test) {
        seconds / 1000.0
    } else {
        seconds
    })
}

/// A stop that cuts waits short. A child is also set while its parent is: a round's stop
/// follows the user's.
#[derive(Clone, Default)]
pub struct Flag {
    own: Arc<AtomicBool>,
    parent: Option<Arc<AtomicBool>>,
}

impl Flag {
    pub fn child(&self) -> Self {
        Self {
            own: Arc::default(),
            parent: Some(self.own.clone()),
        }
    }

    pub fn set(&self) {
        self.own.store(true, Ordering::Relaxed);
    }

    pub fn clear(&self) {
        self.own.store(false, Ordering::Relaxed);
    }

    pub fn is_set(&self) -> bool {
        self.own.load(Ordering::Relaxed)
            || self
                .parent
                .as_ref()
                .is_some_and(|parent| parent.load(Ordering::Relaxed))
    }

    /// Sleeps for `duration` or until the flag is set; returns whether it is.
    pub async fn sleep(&self, duration: Duration) -> bool {
        let end = Instant::now() + duration;
        while !self.is_set() {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            tokio::time::sleep(left.min(Duration::from_millis(200))).await;
        }
        true
    }

    /// Runs `future` until it ends or the flag is set; `None`, and `future` dropped, when
    /// the flag comes first.
    pub async fn unless<T>(&self, future: impl Future<Output = T>) -> Option<T> {
        let mut future = pin!(future);
        let mut ticks = tokio::time::interval(Duration::from_millis(200));
        poll_fn(|context| {
            if let Poll::Ready(value) = future.as_mut().poll(context) {
                return Poll::Ready(Some(value));
            }
            while ticks.poll_tick(context).is_ready() {}
            if self.is_set() {
                Poll::Ready(None)
            } else {
                Poll::Pending
            }
        })
        .await
    }
}

/// The coordinator refuses this client (HTTP 403) or its version (426): training stops.
#[derive(Debug)]
pub struct Refused(pub String);

fn refused(what: &str, status: u16, detail: &str) -> Refused {
    let detail = if detail.is_empty() {
        String::new()
    } else {
        format!(" — {detail}")
    };
    Refused(format!("{what}: HTTP {status}{detail}"))
}

/// A reply read whole: the coordinator's replies are small, except the task payload.
pub struct Reply {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Vec<u8>,
}

impl Reply {
    pub(crate) async fn read(response: Response) -> reqwest::Result<Self> {
        let (status, headers) = (response.status(), response.headers().clone());
        Ok(Self {
            status,
            headers,
            body: response.bytes().await?.into(),
        })
    }

    /// The body as JSON; null when it isn't.
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_default()
    }

    pub fn detail(&self) -> String {
        detail(&self.body)
    }
}

/// `Retry-After` in seconds, `default` when absent or not a whole number.
pub fn retry_after(headers: &HeaderMap, default: u64) -> u64 {
    let value = headers
        .get("retry-after")
        .and_then(|value| value.to_str().ok()?.trim().parse::<i64>().ok());
    value.map_or(default, |value| value.max(0) as u64)
}

/// The text of a JSON value as Python's `str` gives it.
pub fn shown(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        other => other.to_string(),
    }
}

/// A short reason from an error reply, without ids or IP addresses: client.py's `_http_detail`.
pub fn detail(body: &[u8]) -> String {
    let text = match serde_json::from_slice::<Value>(body) {
        Ok(Value::Object(reply)) => {
            let mut fields = ["detail", "message", "status"]
                .iter()
                .filter_map(|key| reply.get(*key));
            fields
                .find(|value| truthy(value))
                .map_or_else(String::new, shown)
        }
        Ok(other) => shown(&other),
        Err(_) => {
            let text = String::from_utf8_lossy(body);
            let start = text
                .trim_start()
                .chars()
                .take(9)
                .collect::<String>()
                .to_ascii_lowercase();
            // A proxy's error page: only its title.
            if start.starts_with("<!doctype") || start.starts_with("<html") {
                title(&text)
            } else {
                text.into_owned()
            }
        }
    };
    let text = redact_ips(&redact_ids(&text));
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(180)
        .collect()
}

fn title(page: &str) -> String {
    let lower = page.to_ascii_lowercase();
    let Some(open) = lower.find("<title") else {
        return String::new();
    };
    let Some(start) = lower[open..].find('>').map(|at| open + at + 1) else {
        return String::new();
    };
    lower[start..]
        .find("</title>")
        .map_or_else(String::new, |end| unescape(&page[start..start + end]))
}

fn unescape(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let entity = rest.find(';').map(|end| &rest[1..end]);
        let decoded = entity.and_then(|entity| match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some('\u{a0}'),
            _ => {
                let number = entity.strip_prefix('#')?;
                let code = match number.strip_prefix(['x', 'X']) {
                    Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                    None => number.parse().ok()?,
                };
                char::from_u32(code)
            }
        });
        match (entity, decoded) {
            (Some(entity), Some(decoded)) => {
                out.push(decoded);
                rest = &rest[entity.len() + 2..];
            }
            _ => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out + rest
}

/// `[0-9a-fA-F]{8}-[0-9a-fA-F-]{27,}` → `<id>`.
fn redact_ids(text: &str) -> String {
    let bytes = text.as_bytes();
    let (mut out, mut copied, mut at) = (String::new(), 0, 0);
    while at < bytes.len() {
        if bytes.len() - at > 8
            && bytes[at..at + 8].iter().all(u8::is_ascii_hexdigit)
            && bytes[at + 8] == b'-'
        {
            let run = bytes[at + 9..]
                .iter()
                .take_while(|byte| byte.is_ascii_hexdigit() || **byte == b'-')
                .count();
            if run >= 27 {
                out += &text[copied..at];
                out += "<id>";
                at += 9 + run;
                copied = at;
                continue;
            }
        }
        at += 1;
    }
    out + &text[copied..]
}

/// `\b(?:\d{1,3}\.){3}\d{1,3}\b` → `<ip>`.
fn redact_ips(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let word = |at: usize| {
        chars
            .get(at)
            .is_some_and(|c| c.is_alphanumeric() || *c == '_')
    };
    let address = |start: usize| {
        let mut at = start;
        for group in 0..4 {
            let digits = chars[at..]
                .iter()
                .take(3)
                .take_while(|c| c.is_ascii_digit())
                .count();
            at += digits;
            if digits == 0 || (group < 3 && chars.get(at) != Some(&'.')) {
                return None;
            }
            at += usize::from(group < 3);
        }
        (!word(at)).then_some(at)
    };
    let (mut out, mut at) = (String::new(), 0);
    while at < chars.len() {
        if chars[at].is_ascii_digit()
            && (at == 0 || !word(at - 1))
            && let Some(end) = address(at)
        {
            out += "<ip>";
            at = end;
        } else {
            out.push(chars[at]);
            at += 1;
        }
    }
    out
}

/// `value` for a URL's query.
pub fn query(value: &str) -> String {
    value
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                char::from(byte).to_string()
            }
            _ => format!("%{byte:02X}"),
        })
        .collect()
}

/// Whether the round is in its last minutes, which are kept for uploads.
pub fn at_upload_cutoff(status: &Value) -> bool {
    let (Some(max), Some(elapsed)) = (
        status["max_round_hours"].as_f64(),
        status["round_elapsed_hours"].as_f64(),
    ) else {
        return false;
    };
    let left = max - elapsed;
    // Decimal hours round: 1e-9 h is 3.6 µs.
    left.is_finite() && left <= UPLOAD_RESERVE_MIN / 60.0 + 1e-9
}

/// Logs a repeated failure once until it changes, or again after 30 s.
#[derive(Default)]
struct Quiet {
    last: Option<String>,
    next: Option<Instant>,
}

impl Quiet {
    fn say(&mut self, message: String) {
        let now = Instant::now();
        if self.last.as_ref() != Some(&message) || self.next.is_none_or(|next| now >= next) {
            log::info!("{message} — retrying in 10s");
            self.next = Some(now + Duration::from_secs(30));
        }
        self.last = Some(message);
    }
}

fn builder() -> ClientBuilder {
    if cfg!(test) {
        net::builder().no_proxy()
    } else {
        net::builder()
    }
}

/// After a refused session the client waits 30 s, doubling to 5 min; a quiet 10 min resets it.
struct Backoff {
    last: Option<Instant>,
    wait: f64,
}

#[derive(Clone)]
pub struct Coordinator {
    http: Client,
    /// For uploads, whose reply comes after the server's checks: client.py waits up to 15 min.
    uploads: Client,
    /// The primary first.
    urls: Vec<String>,
    /// Sent with every request: the session, this install's id and the protocol's version.
    headers: HeaderMap,
    backoff: Arc<Mutex<Backoff>>,
}

impl Coordinator {
    pub fn new(server: &str, token: Option<&str>, device_id: &str) -> Result<Self> {
        let mut headers = HeaderMap::new();
        if let Some(token) = token {
            let mut value = HeaderValue::from_str(&format!("Bearer {token}"))?;
            value.set_sensitive(true);
            headers.insert(AUTHORIZATION, value);
        }
        headers.insert("x-client-device", HeaderValue::from_str(device_id)?);
        headers.insert("x-client-version", HeaderValue::from_static(CLIENT_VERSION));
        headers.insert("x-client-engram-codec", HeaderValue::from_static("q4"));
        Ok(Self {
            http: builder().build()?,
            uploads: builder().read_timeout(Duration::from_secs(900)).build()?,
            urls: vec![server.trim_end_matches('/').to_owned()],
            headers,
            backoff: Arc::new(Mutex::new(Backoff {
                last: None,
                wait: 30.0,
            })),
        })
    }

    /// v1.7 tasks and all subsequent upload requests use the current client protocol.
    /// Keep the legacy client version unchanged in v1.6 mode.
    pub(crate) fn enable_v17(&mut self) {
        self.headers.insert(
            "x-client-version",
            HeaderValue::from_static(V17_CLIENT_VERSION),
        );
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.urls[0])
    }

    /// GETs `path`, moving on to the next orchestrator when one can't be reached; an HTTP
    /// reply, an error one too, is returned as it is.
    pub async fn get(
        &self,
        path: &str,
        extra: &HeaderMap,
        timeout: Option<Duration>,
        stop: &Flag,
    ) -> Result<Response> {
        let (mut at, mut last) = (0, None);
        for attempt in 0..4 {
            if stop.is_set() {
                return Err("stopped".into());
            }
            let request = self
                .http
                .get(format!("{}{path}", self.urls[at]))
                .headers(self.headers.clone());
            let mut request = request.headers(extra.clone());
            if let Some(timeout) = timeout {
                request = request.timeout(timeout);
            }
            match request.send().await {
                Ok(response) => return Ok(response),
                Err(error) => {
                    let next = (at + 1) % self.urls.len();
                    let on = if next == at {
                        String::new()
                    } else {
                        format!(" on {}", self.urls[next])
                    };
                    log::info!("GET retry {}/4{on}: {error}", attempt + 1);
                    (at, last) = (next, Some(error));
                }
            }
            stop.sleep(secs(if attempt == 0 { 1.0 } else { 2.0 })).await;
        }
        Err(format!(
            "GET {path} failed on every orchestrator: {}",
            last.expect("an attempt failed")
        )
        .into())
    }

    /// POSTs `body` to the primary, once.
    pub async fn post(
        &self,
        path: &str,
        body: Vec<u8>,
        extra: HeaderMap,
    ) -> reqwest::Result<Reply> {
        let request = self
            .uploads
            .post(self.url(path))
            .headers(self.headers.clone())
            .headers(extra);
        Reply::read(request.body(body).send().await?).await
    }

    /// POSTs JSON as client.py's `_post_json_with_retry`: waits out 429 and 503 (for up to
    /// two hours in all), returns other 4xx replies, and retries the rest `retries` times.
    pub async fn post_json(&self, path: &str, payload: &Value, retries: u32) -> Result<Reply> {
        let body = serde_json::to_vec(payload)?;
        let (mut at, mut attempts, mut waited) = (0, 0, 0);
        loop {
            let url = format!("{}{path}", self.urls[at]);
            let request = self.uploads.post(&url).headers(self.headers.clone());
            let request = request.header(CONTENT_TYPE, "application/json");
            let error = match request.body(body.clone()).send().await {
                Ok(response) => match Reply::read(response).await {
                    Ok(reply) => {
                        let status = reply.status.as_u16();
                        if matches!(status, 429 | 503) {
                            let wait = retry_after(&reply.headers, 60).max(1);
                            if waited + wait > MAX_RETRY_WAIT {
                                return Ok(reply);
                            }
                            log::info!("{status} {url}; waiting {wait}s");
                            tokio::time::sleep(secs(wait.min(3600) as f64)).await;
                            waited += wait;
                            continue;
                        }
                        if reply.status.is_client_error() {
                            // The reply says which check failed: log it.
                            let detail = match &reply.json()["detail"] {
                                Value::Null => String::from_utf8_lossy(&reply.body)
                                    .chars()
                                    .take(300)
                                    .collect(),
                                detail => shown(detail),
                            };
                            log::info!("{status} refused by {url}: {detail}");
                            if !matches!(status, 408 | 425) {
                                return Ok(reply);
                            }
                        }
                        if !reply.status.is_client_error() && !reply.status.is_server_error() {
                            return Ok(reply);
                        }
                        format!("HTTP {status}")
                    }
                    Err(error) => error.to_string(),
                },
                Err(error) => error.to_string(),
            };
            attempts += 1;
            if attempts >= retries {
                return Err(format!("POST {} failed: {error}", self.url(path)).into());
            }
            let next = (at + 1) % self.urls.len();
            let on = if next == at {
                String::new()
            } else {
                format!(" on {}", self.urls[next])
            };
            log::info!("POST retry {attempts}/{retries}{on}: {error}");
            at = next;
            tokio::time::sleep(secs(2_f64.powi(attempts as i32).min(20.0))).await;
        }
    }

    /// Waits until a round takes tasks: open, not aggregating or cooling down, and not in
    /// its upload minutes. Returns its status; `None` when stopped.
    pub async fn wait_for_round(&self, stop: &Flag) -> std::result::Result<Option<Value>, Refused> {
        let (mut quiet, mut cutoff_round, mut overlay) = (Quiet::default(), None, None);
        while !stop.is_set() {
            let timeout = Some(Duration::from_secs(30));
            let response = match self
                .get("/fl/round_status", &HeaderMap::new(), timeout, stop)
                .await
            {
                Ok(response) => Reply::read(response).await.map_err(Into::into),
                Err(error) => Err(error),
            };
            let reply = match response {
                Ok(reply) => reply,
                Err(error) => {
                    let error: String = error.to_string().chars().take(180).collect();
                    quiet.say(format!("[wait] coordinator status request failed: {error}"));
                    stop.sleep(secs(10.0)).await;
                    continue;
                }
            };
            match reply.status.as_u16() {
                200 => {
                    let status = match serde_json::from_slice::<Value>(&reply.body) {
                        Ok(status) if status.is_object() => status,
                        _ => {
                            quiet.say(
                                "[wait] coordinator status request failed: not a JSON object"
                                    .into(),
                            );
                            stop.sleep(secs(10.0)).await;
                            continue;
                        }
                    };
                    quiet.last = None;
                    if !truthy(&status["is_aggregating"]) && !truthy(&status["in_cooldown"]) {
                        if !at_upload_cutoff(&status) {
                            return Ok(Some(status));
                        }
                        let round = status.get("current_round").map_or("—".into(), shown);
                        if cutoff_round.as_ref() != Some(&round) {
                            log::info!(
                                "Round {round} reached the upload cutoff. Waiting for the next round."
                            );
                            cutoff_round = Some(round);
                        }
                    }
                    view::status(Status::Waiting);
                    overlay.get_or_insert_with(|| view::show(Overlay::WaitCoordinator));
                    stop.sleep(secs(30.0)).await;
                }
                403 => {
                    let detail = reply.detail();
                    let shown = if detail.is_empty() {
                        "forbidden"
                    } else {
                        &detail
                    };
                    log::info!("coordinator refused the round status request (403): {shown}");
                    return Err(refused("coordinator rejected", 403, &detail));
                }
                status => {
                    let detail = reply.detail();
                    let detail = if detail.is_empty() {
                        detail
                    } else {
                        format!(": {detail}")
                    };
                    quiet.say(format!("[wait] coordinator status HTTP {status}{detail}"));
                    stop.sleep(secs(10.0)).await;
                }
            }
        }
        Ok(None)
    }

    /// The task's metadata, waiting while the pool fills; `None` when the round ends, the
    /// client is stopped, or three 4xx replies come in a row.
    pub async fn task_metadata(
        &self,
        hardware: &HeaderMap,
        stop: &Flag,
    ) -> std::result::Result<Option<Value>, Refused> {
        let mut rejected = 0;
        while !stop.is_set() {
            let timeout = Some(Duration::from_secs(30));
            let reply = match self
                .get(
                    "/fl/task?format=bf16&skip_weights=true",
                    hardware,
                    timeout,
                    stop,
                )
                .await
            {
                Ok(response) => Reply::read(response).await.map_err(Into::into),
                Err(error) => Err(error),
            };
            let reply = match reply {
                Ok(reply) => reply,
                Err(_) if stop.is_set() => return Ok(None),
                Err(error) => {
                    log::info!("Task metadata fetch failed: {error}");
                    stop.sleep(secs(10.0)).await;
                    continue;
                }
            };
            let status = reply.status.as_u16();
            self.refusal(&reply, "the task request", stop).await?;
            if status == 401 {
                continue;
            }
            let detail = reply.detail();
            if let Some(fill) = pool_wait(&reply.headers) {
                let waiting = if detail.is_empty() {
                    "waiting for available work".into()
                } else {
                    detail
                };
                log::info!("{}", if fill.is_empty() { waiting } else { fill });
                stop.sleep(secs(10.0)).await;
                continue;
            }
            let detail = if detail.is_empty() {
                detail
            } else {
                format!(": {detail}")
            };
            match status {
                200 => {
                    rejected = 0;
                    let json = reply
                        .headers
                        .get(CONTENT_TYPE)
                        .and_then(|kind| kind.to_str().ok());
                    let metadata =
                        if json.is_some_and(|kind| kind.to_ascii_lowercase().contains("json")) {
                            serde_json::from_slice::<Value>(&reply.body).ok()
                        } else {
                            metadata(&reply.body)
                        };
                    match metadata {
                        Some(metadata) if metadata["status"] == "wait" => {
                            let (fill, size) = (&metadata["poolFill"], &metadata["poolSize"]);
                            if truthy(fill) && truthy(size) {
                                log::info!(
                                    "Pool matchmaking {}/{} (waiting for peers)",
                                    shown(fill),
                                    shown(size)
                                );
                            } else if truthy(&metadata["message"]) {
                                log::info!("{}", shown(&metadata["message"]));
                            }
                            stop.sleep(secs(10.0)).await;
                        }
                        Some(metadata) => return Ok(Some(metadata)),
                        None => {
                            log::info!(
                                "Task metadata fetch failed: Invalid task metadata response"
                            );
                            stop.sleep(secs(10.0)).await;
                        }
                    }
                }
                429 | 503 | 504 => {
                    log::info!("[wait] /fl/task HTTP {status}{detail} — retrying in 10s");
                    stop.sleep(secs(10.0)).await;
                }
                400..500 => {
                    rejected += 1;
                    log::info!("[wait] /fl/task HTTP {status}{detail} (attempt {rejected}/3)");
                    if rejected >= 3 {
                        return Ok(None);
                    }
                    stop.sleep(secs(5.0)).await;
                }
                _ => {
                    log::info!("[wait] /fl/task HTTP {status}{detail} — retrying in 10s");
                    stop.sleep(secs(10.0)).await;
                }
            }
        }
        Ok(None)
    }

    /// The task with its weights from the coordinator: for a task whose weights aren't on
    /// Hugging Face. `None` when the round ends or the client is stopped.
    pub async fn task_payload(
        &self,
        hardware: &HeaderMap,
        config: &ModelConfig,
        stop: &Flag,
    ) -> std::result::Result<Option<(Value, Start)>, Refused> {
        while !stop.is_set() {
            view::status(Status::Downloading);
            let overlay = view::show(Overlay::DownloadWeights);
            let mut response = match self.get("/fl/task?format=bf16", hardware, None, stop).await {
                Ok(response) => response,
                Err(_) if stop.is_set() => return Ok(None),
                Err(error) => {
                    log::info!("Task fetch failed: {error}");
                    stop.sleep(secs(15.0)).await;
                    continue;
                }
            };
            if response.status() != StatusCode::OK {
                let reply = match Reply::read(response).await {
                    Ok(reply) => reply,
                    Err(error) => {
                        log::info!("Task fetch failed: {error}");
                        stop.sleep(secs(15.0)).await;
                        continue;
                    }
                };
                self.refusal(&reply, "the weights download", stop).await?;
                if reply.status != StatusCode::UNAUTHORIZED {
                    let detail = reply.detail();
                    let detail = if detail.is_empty() {
                        detail
                    } else {
                        format!(": {detail}")
                    };
                    log::info!(
                        "[wait] /fl/task HTTP {}{detail} — retrying in 10s",
                        reply.status.as_u16()
                    );
                    stop.sleep(secs(10.0)).await;
                }
                continue;
            }
            if let Some(fill) = pool_wait(response.headers()) {
                if !fill.is_empty() {
                    log::info!("{fill}");
                }
                stop.sleep(secs(10.0)).await;
                continue;
            }
            let total = response.content_length().unwrap_or(0);
            let mut payload = Vec::with_capacity(total as usize);
            let complete = loop {
                match response.chunk().await {
                    Ok(Some(_)) if stop.is_set() => {
                        log::info!("Stopped while downloading the weights.");
                        return Ok(None);
                    }
                    Ok(Some(chunk)) => {
                        payload.extend_from_slice(&chunk);
                        view::progress(payload.len() as u64, total);
                    }
                    Ok(None) => break Ok(()),
                    Err(error) => break Err(error),
                }
            };
            drop(overlay);
            let task = complete.map_err(Into::into).and_then(|()| {
                let weights = payload.len();
                let task = weights::from_payload(payload, config);
                task.inspect(|_| log::info!("/fl/task inline: metadata OK, {weights} bytes"))
            });
            match task {
                Ok(task) => return Ok(Some(task)),
                Err(error) => {
                    log::info!("Task fetch failed: {error}; retrying");
                    stop.sleep(secs(5.0)).await;
                }
            }
        }
        Ok(None)
    }

    /// Handles the replies that refuse a task request: 403 and 426 stop training; a 401
    /// is waited out, as the session may still be valid.
    async fn refusal(
        &self,
        reply: &Reply,
        what: &str,
        stop: &Flag,
    ) -> std::result::Result<(), Refused> {
        let detail = reply.detail();
        match reply.status.as_u16() {
            401 => self.after_401(what, stop).await,
            403 => {
                let shown = if detail.is_empty() {
                    "forbidden"
                } else {
                    &detail
                };
                log::info!("coordinator rejected {what} (403): {shown}");
                return Err(refused("coordinator rejected", 403, &detail));
            }
            426 => {
                let shown = if detail.is_empty() {
                    "install a newer client"
                } else {
                    &detail
                };
                log::info!("update required by the coordinator: {shown}");
                return Err(refused("update required", 426, &detail));
            }
            _ => {}
        }
        Ok(())
    }

    /// After a 401: retries at once when `/auth/me` still accepts the session, else waits
    /// with a growing backoff. The session stays: only the user signs out.
    async fn after_401(&self, what: &str, stop: &Flag) {
        if !self.session_rejected().await {
            log::info!(
                "HTTP 401 on {what}, but your session is still valid on the server (proxy hiccup?). Retrying..."
            );
            stop.sleep(secs(10.0)).await;
            return;
        }
        let wait = {
            let mut backoff = self.backoff.lock().expect("no panic holds it");
            if backoff
                .last
                .is_some_and(|last| last.elapsed() > secs(600.0))
            {
                backoff.wait = 30.0;
            }
            backoff.last = Some(Instant::now());
            let wait = backoff.wait;
            backoff.wait = (wait * 2.0).min(300.0);
            wait
        };
        view::status(Status::Waiting);
        log::info!(
            "The server is not accepting your session right now (401). Staying signed in and retrying in {wait}s."
        );
        stop.sleep(secs(wait)).await;
    }

    /// Whether the session is really refused: three 401s in a row from the primary's
    /// `/auth/me`. A 401 elsewhere may come from a proxy or a stale node.
    pub async fn session_rejected(&self) -> bool {
        let Some(token) = self.headers.get(AUTHORIZATION) else {
            return true;
        };
        for attempt in 0..3 {
            let request = self
                .http
                .get(self.url("/auth/me"))
                .header(AUTHORIZATION, token.clone());
            match request.timeout(Duration::from_secs(15)).send().await {
                Ok(response) if response.status() == StatusCode::UNAUTHORIZED => {}
                _ => return false,
            }
            if attempt < 2 {
                tokio::time::sleep(secs(3.0)).await;
            }
        }
        true
    }

    /// The heartbeat's reply about `task_id`, null when there is none.
    pub async fn heartbeat(&self, task_id: Option<&str>, stop: &Flag) -> Result<Value> {
        let path = task_id.map_or("/fl/heartbeat".into(), |id| {
            format!("/fl/heartbeat?taskId={}", query(id))
        });
        let reply = Reply::read(
            self.get(
                &path,
                &HeaderMap::new(),
                Some(Duration::from_secs(10)),
                stop,
            )
            .await?,
        )
        .await?;
        Ok(if reply.status == StatusCode::OK {
            reply.json()
        } else {
            Value::Null
        })
    }

    /// `/fl/round_status` from the primary, once, for the heartbeat.
    pub async fn round_status(&self) -> reqwest::Result<Reply> {
        let request = self
            .http
            .get(self.url("/fl/round_status"))
            .headers(self.headers.clone());
        Reply::read(request.timeout(Duration::from_secs(10)).send().await?).await
    }
}

/// When the coordinator asks to wait for the pool to fill: how full it is, if it says.
fn pool_wait(headers: &HeaderMap) -> Option<String> {
    if headers
        .get("x-status")
        .is_none_or(|status| status != "wait")
    {
        return None;
    }
    let header = |name: &str| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .filter(|value| !value.is_empty())
    };
    Some(header("x-pool-fill").map_or_else(String::new, |fill| {
        let size = header("x-pool-size").map_or_else(String::new, |size| format!("/{size}"));
        format!("Pool matchmaking {fill}{size} (waiting for peers)")
    }))
}

/// The metadata of a binary task reply: a little-endian u32 length, then that much JSON.
fn metadata(body: &[u8]) -> Option<Value> {
    let length = u32::from_le_bytes(body.get(..4)?.try_into().ok()?) as usize;
    serde_json::from_slice(body.get(4..4 + length)?).ok()
}

/// POSTs `body` to an `/auth/` endpoint: the status and the reply, `None` when the
/// coordinator can't be reached.
async fn auth(server: &str, endpoint: &str, body: Value) -> Option<(StatusCode, Vec<u8>)> {
    let http = builder().build().ok()?;
    let url = format!("{}/auth/{endpoint}", server.trim_end_matches('/'));
    let request = http
        .post(url)
        .header(CONTENT_TYPE, "application/json")
        .body(body.to_string());
    let response = request.timeout(Duration::from_secs(30)).send().await.ok()?;
    Some((response.status(), response.bytes().await.ok()?.into()))
}

fn token(reply: &Value) -> Option<String> {
    reply["token"]
        .as_str()
        .filter(|token| !token.is_empty())
        .map(str::to_owned)
}

/// `/auth/login`: the session's token, or why there is none.
pub async fn login(
    server: &str,
    user: &str,
    password: &str,
) -> std::result::Result<String, &'static str> {
    match auth(
        server,
        "login",
        json!({"username": user, "password": password}),
    )
    .await
    {
        Some((StatusCode::OK, body)) => {
            token(&serde_json::from_slice(&body).unwrap_or_default()).ok_or("no_token")
        }
        Some(_) => Err("invalid_credentials"),
        None => Err("network"),
    }
}

/// `/auth/register`: the new account's session token, or why there is none, in client.py's
/// codes.
pub async fn register(
    server: &str,
    user: &str,
    email: &str,
    password: &str,
) -> std::result::Result<String, &'static str> {
    let body = json!({"username": user, "password": password, "email": email});
    match auth(server, "register", body).await {
        Some((StatusCode::OK, body)) => match serde_json::from_slice(&body) {
            Ok(reply @ Value::Object(_)) => token(&reply).ok_or("register_failed"),
            _ => Err("server_error"),
        },
        Some((status, body)) => Err(register_error(status.as_u16(), &body)),
        None => Err("network"),
    }
}

/// client.py's `_register_error_code`: what the reply says, else what its status means.
fn register_error(status: u16, body: &[u8]) -> &'static str {
    let said = match serde_json::from_slice::<Value>(body) {
        Ok(Value::Object(reply)) => {
            let field = |key| reply.get(key).map_or_else(String::new, shown);
            let fields = ["detail", "error", "code", "message"].map(field);
            fields.join(" ").to_lowercase()
        }
        _ => String::new(),
    };
    let says = |subject: &str, words: &[&str]| {
        said.contains(subject) && words.iter().any(|word| said.contains(word))
    };
    if says("username", &["exist", "taken", "already"]) {
        "username_taken"
    } else if says("email", &["exist", "taken", "already", "registered"]) {
        "email_taken"
    } else if says("password", &["weak", "short", "6", "length"]) {
        "weak_password"
    } else {
        match status {
            429 => "rate_limited",
            409 => "account_conflict",
            400 => "invalid_input",
            500.. => "server_error",
            _ => "register_failed",
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::fake::{self, Server, block_on};

    fn coordinator(server: &Server, token: Option<&str>) -> Coordinator {
        Coordinator::new(&server.url, token, "0123456789abcdef").unwrap()
    }

    /// A server that gives `replies` in turn, then 404s.
    fn scripted(replies: Vec<fake::Reply>) -> Server {
        let mut replies = VecDeque::from(replies);
        Server::new(move |_| replies.pop_front().unwrap_or(fake::Reply::new(404, "")))
    }

    fn json(status: u16, value: Value) -> fake::Reply {
        fake::Reply::json(status, value)
    }

    /// Expected from client.py's `_http_detail`, except that a JSON detail that isn't text
    /// comes back as JSON, where Python gives its repr.
    #[test]
    fn details_match_client() {
        let accented = "é".repeat(200);
        let cases = [
            (
                r#"{"detail": "Too large; use /fl/submit/init"}"#,
                "Too large; use /fl/submit/init",
            ),
            (
                r#"{"detail": "", "message": "pool full", "status": "wait"}"#,
                "pool full",
            ),
            (
                r#"{"detail": null, "message": null, "status": "update_required"}"#,
                "update_required",
            ),
            (
                r#"{"detail": [{"loc": ["body"], "msg": "x"}]}"#,
                r#"[{"loc":["body"],"msg":"x"}]"#,
            ),
            (r#"{"other": 1}"#, ""),
            (r#""just a string""#, "just a string"),
            ("42", "42"),
            ("null", "None"),
            ("", ""),
            ("plain   text\n with\tspaces", "plain text with spaces"),
            (
                "  <!DOCTYPE html><html><head><title>502 Bad Gateway &amp; more &#x41;&#66;</title></head></html>",
                "502 Bad Gateway & more AB",
            ),
            (r#"<HTML><TITLE lang="en">  Oops </TITLE>"#, "Oops"),
            ("<html><body>no title</body></html>", ""),
            ("<html>", ""),
            (
                "not html <title>kept</title>",
                "not html <title>kept</title>",
            ),
            (
                r#"{"detail": "client banned (user:0f8fad5b-d9cb-469f-a165-70867728950e:dev:ab12)"}"#,
                "client banned (user:<id>:dev:ab12)",
            ),
            (
                r#"{"detail": "subnet 192.168.1.20 blocked; 1.2.3.4.5 and 1234.1.1.1 and a1.2.3.4 and 10.0.0.1x and 10.0.0.255"}"#,
                "subnet <ip> blocked; <ip>.5 and 1234.1.1.1 and a1.2.3.4 and 10.0.0.1x and <ip>",
            ),
            (
                r#"{"detail": "deadbeef-0000-0000-0000-00000000000 short and abcdef0123-4567-89ab-cdef-0123456789abcdef long"}"#,
                "deadbeef-0000-0000-0000-00000000000 short and ab<id> long",
            ),
            (&format!(r#"{{"detail": "{accented}"}}"#), &accented[..360]),
            (r#"{"detail": "a b  c"}"#, "a b c"),
        ];
        for (body, want) in cases {
            assert_eq!(detail(body.as_bytes()), want, "{body}");
        }
    }

    /// Expected from client.py's `_round_at_upload_cutoff`.
    #[test]
    fn cutoffs_match_client() {
        let cases = [
            (
                json!({"max_round_hours": 2, "round_elapsed_hours": 1.95}),
                true,
            ),
            (
                json!({"max_round_hours": 2, "round_elapsed_hours": 1.9}),
                false,
            ),
            (
                json!({"max_round_hours": 2, "round_elapsed_hours": 2.0 - 3.0 / 60.0}),
                true,
            ),
            (
                json!({"max_round_hours": 1, "round_elapsed_hours": 1.0 - 3.0 / 60.0 - 1e-9}),
                false,
            ),
            (
                json!({"max_round_hours": 1, "round_elapsed_hours": 1.0 - 3.0 / 60.0 - 2e-9}),
                false,
            ),
            (json!({"max_round_hours": 2}), false),
            (
                json!({"max_round_hours": null, "round_elapsed_hours": 1}),
                false,
            ),
            (
                json!({"max_round_hours": 2, "round_elapsed_hours": 3}),
                true,
            ),
            (
                json!({"max_round_hours": -1e308, "round_elapsed_hours": 1e308}),
                false,
            ),
        ];
        for (status, want) in cases {
            assert_eq!(at_upload_cutoff(&status), want, "{status}");
        }
    }

    #[test]
    fn queries_are_encoded() {
        assert_eq!(query("round_3_pool-1.x~"), "round_3_pool-1.x~");
        assert_eq!(query("a b/c&d=é"), "a%20b%2Fc%26d%3D%C3%A9");
    }

    /// client.py's `wait_for_round`: waits out aggregation, cooldown, the upload cutoff and
    /// errors; stops at a 403.
    #[test]
    fn rounds_wait_like_client() {
        let open = json!({"current_round": 4, "is_aggregating": false, "max_round_hours": 2, "round_elapsed_hours": 1});
        let server = scripted(vec![
            json(200, json!({"current_round": 4, "is_aggregating": true})),
            json(200, json!({"current_round": 4, "in_cooldown": 1})),
            json(
                200,
                json!({"current_round": 4, "max_round_hours": 2, "round_elapsed_hours": 1.96}),
            ),
            fake::Reply::new(502, "<html><title>Bad gateway</title></html>"),
            fake::Reply::new(200, "not json"),
            json(200, json!([1])),
            json(200, open.clone()),
        ]);
        let status =
            block_on(coordinator(&server, Some("tok")).wait_for_round(&Flag::default())).unwrap();
        assert_eq!(status, Some(open));
        let requests = server.requests();
        assert_eq!(requests.len(), 7);
        assert!(
            requests
                .iter()
                .all(|request| request.target == "/fl/round_status")
        );
        let request = &requests[0];
        let headers = [
            request.header("authorization"),
            request.header("x-client-device"),
            request.header("x-client-version"),
            request.header("x-client-engram-codec"),
        ];
        assert_eq!(
            headers,
            [
                Some("Bearer tok"),
                Some("0123456789abcdef"),
                Some("4.24"),
                Some("q4")
            ]
        );

        let banned = scripted(vec![json(
            403,
            json!({"detail": "subnet 10.1.2.3 temporarily blacklisted"}),
        )]);
        let Err(Refused(reason)) =
            block_on(coordinator(&banned, None).wait_for_round(&Flag::default()))
        else {
            panic!()
        };
        assert_eq!(
            reason,
            "coordinator rejected: HTTP 403 — subnet <ip> temporarily blacklisted"
        );
        assert!(
            coordinator(&banned, None)
                .headers
                .get(AUTHORIZATION)
                .is_none()
        );

        let stopped = Flag::default();
        stopped.set();
        let idle = scripted(Vec::new());
        assert!(
            block_on(coordinator(&idle, None).wait_for_round(&stopped))
                .unwrap()
                .is_none()
        );
        assert!(idle.requests().is_empty());
    }

    /// client.py's `fetch_task_metadata`: waits while the pool fills, through rate limits and
    /// a 401 that `/auth/me` doesn't confirm; gives up after three 4xx; stops at 403 and 426.
    #[test]
    fn task_requests_like_client() {
        let metadata = json!({"taskId": "round_4_p1", "crossCheck": {"enabled": true}});
        let mut replies = VecDeque::from(vec![
            fake::Reply::new(202, "")
                .header("X-Status", "wait")
                .header("X-Pool-Fill", "1")
                .header("X-Pool-Size", "2"),
            json(200, json!({"status": "wait", "poolFill": 1, "poolSize": 2})),
            json(429, json!({"detail": "slow down"})),
            json(401, json!({"detail": "bad token"})),
            json(503, json!({})),
            json(200, metadata.clone()),
        ]);
        let me = Arc::new(AtomicUsize::new(0));
        let asked = Arc::clone(&me);
        let server = Server::new(move |request| match request.path() {
            "/auth/me" => {
                asked.fetch_add(1, Ordering::Relaxed);
                json(200, json!({"username": "u"}))
            }
            _ => replies.pop_front().unwrap(),
        });
        let mut hardware = HeaderMap::new();
        hardware.insert("x-client-backend", HeaderValue::from_static("BURN-CPU"));
        let got =
            block_on(coordinator(&server, Some("tok")).task_metadata(&hardware, &Flag::default()))
                .unwrap();
        assert_eq!(got, Some(metadata.clone()));
        let tasks: Vec<_> = server
            .requests()
            .into_iter()
            .filter(|request| request.path() == "/fl/task")
            .collect();
        assert_eq!(tasks.len(), 6);
        assert!(
            tasks
                .iter()
                .all(|request| request.target == "/fl/task?format=bf16&skip_weights=true")
        );
        assert!(
            tasks
                .iter()
                .all(|request| request.header("x-client-backend") == Some("BURN-CPU"))
        );
        assert_eq!(me.load(Ordering::Relaxed), 1);

        let text = metadata.to_string();
        let mut binary = (text.len() as u32).to_le_bytes().to_vec();
        binary.extend(text.as_bytes());
        let server = scripted(vec![fake::Reply::new(200, binary)]);
        let got =
            block_on(coordinator(&server, None).task_metadata(&HeaderMap::new(), &Flag::default()))
                .unwrap();
        assert_eq!(got, Some(metadata.clone()));

        let server = scripted(Vec::new());
        assert!(
            block_on(coordinator(&server, None).task_metadata(&HeaderMap::new(), &Flag::default()))
                .unwrap()
                .is_none()
        );
        assert_eq!(server.requests().len(), 3);
        // A 200 starts the count again; one that says to wait, in its X-Status, doesn't.
        let missing = || fake::Reply::new(404, "");
        let wait = || {
            json(
                200,
                json!({"status": "wait", "message": "Server aggregating"}),
            )
        };
        let replies = vec![
            missing(),
            missing(),
            wait(),
            missing(),
            missing(),
            json(200, metadata.clone()),
        ];
        let got = block_on(
            coordinator(&scripted(replies), None)
                .task_metadata(&HeaderMap::new(), &Flag::default()),
        );
        assert_eq!(got.unwrap(), Some(metadata.clone()));
        let replies = vec![
            missing(),
            missing(),
            wait().header("X-Status", "wait"),
            missing(),
            json(200, metadata.clone()),
        ];
        let got = block_on(
            coordinator(&scripted(replies), None)
                .task_metadata(&HeaderMap::new(), &Flag::default()),
        );
        assert_eq!(got.unwrap(), None);

        let refusals = [
            (
                403,
                json!({"detail": "account suspended"}),
                "coordinator rejected: HTTP 403 — account suspended",
            ),
            (403, json!({}), "coordinator rejected: HTTP 403"),
            (
                426,
                json!({"message": "Client 4.0 is too old; update to 4.23+"}),
                "update required: HTTP 426 — Client 4.0 is too old; update to 4.23+",
            ),
        ];
        for (status, body, want) in refusals {
            let server = scripted(vec![json(status, body)]);
            let got = block_on(
                coordinator(&server, None).task_metadata(&HeaderMap::new(), &Flag::default()),
            );
            assert_eq!(got.unwrap_err().0, want);
        }
    }

    /// A refused session: three 401s from `/auth/me`, then a backoff of 30 s; an anonymous
    /// client is refused without asking.
    #[test]
    fn sessions_are_checked_like_client() {
        let server = Server::new(|request| match request.path() {
            "/auth/me" => json(401, json!({})),
            _ => json(200, json!({})),
        });
        let refused = coordinator(&server, Some("tok"));
        assert!(block_on(refused.session_rejected()));
        let me = server.requests();
        assert_eq!(me.len(), 3);
        assert!(
            me.iter()
                .all(|request| request.header("authorization") == Some("Bearer tok"))
        );
        assert!(block_on(coordinator(&server, None).session_rejected()));
        assert_eq!(server.requests().len(), 3);

        let waits: Vec<f64> = (0..6)
            .map(|_| {
                block_on(refused.after_401("a test", &Flag::default()));
                refused.backoff.lock().unwrap().wait
            })
            .collect();
        assert_eq!(waits, [60.0, 120.0, 240.0, 300.0, 300.0, 300.0]);
        // A quiet ten minutes start the waits again.
        refused.backoff.lock().unwrap().last = Some(Instant::now() - secs(601.0));
        block_on(refused.after_401("a test", &Flag::default()));
        assert_eq!(refused.backoff.lock().unwrap().wait, 60.0);
    }

    /// client.py's heartbeat request: the task id in the query; only a 200's reply counts.
    #[test]
    fn heartbeats_like_client() {
        let server = scripted(vec![
            json(200, json!({"task": "gone"})),
            json(500, json!({"task": "gone"})),
        ]);
        let coordinator = coordinator(&server, None);
        let got = block_on(coordinator.heartbeat(Some("round 4&p=1"), &Flag::default())).unwrap();
        assert_eq!(got, json!({"task": "gone"}));
        assert_eq!(
            block_on(coordinator.heartbeat(None, &Flag::default())).unwrap(),
            Value::Null
        );
        assert_eq!(
            server.targets(),
            [
                "GET /fl/heartbeat?taskId=round%204%26p%3D1",
                "GET /fl/heartbeat"
            ]
        );
    }

    /// client.py's `fetch_task`: the payload after waits and errors, retried when truncated.
    #[test]
    fn payloads_like_client() {
        let config = ModelConfig::TINY;
        let metadata = json!({"taskId": "t"});
        let text = metadata.to_string();
        let mut payload = (text.len() as u32).to_le_bytes().to_vec();
        payload.extend(text.as_bytes());
        let weights = (config.base_numel() + config.engram_numel()) * 2;
        let truncated = [&payload[..], &vec![0; weights - 2]].concat();
        payload.extend(vec![0; weights]);
        let server = scripted(vec![
            fake::Reply::new(200, "")
                .header("X-Status", "wait")
                .header("X-Pool-Fill", "1"),
            json(500, json!({"detail": "boom"})),
            fake::Reply::new(200, truncated),
            fake::Reply::new(200, payload),
        ]);
        let got = block_on(coordinator(&server, None).task_payload(
            &HeaderMap::new(),
            &config,
            &Flag::default(),
        ))
        .unwrap();
        let (got, start) = got.unwrap();
        assert_eq!(got, metadata);
        assert!(matches!(start, Start::Payload { len, .. } if len * 2 == weights));
        assert!(
            server
                .targets()
                .iter()
                .all(|target| target == "GET /fl/task?format=bf16")
        );
        assert_eq!(server.requests().len(), 4);

        let server = scripted(vec![json(426, json!({"detail": "too old"}))]);
        let got = block_on(coordinator(&server, None).task_payload(
            &HeaderMap::new(),
            &config,
            &Flag::default(),
        ));
        let Err(Refused(reason)) = got else {
            panic!("not refused")
        };
        assert_eq!(reason, "update required: HTTP 426 — too old");
    }

    /// client.py's `_post_json_with_retry` and `_get_with_failover`.
    #[test]
    fn requests_retry_like_client() {
        let server = scripted(vec![
            json(503, json!({})).header("Retry-After", "2"),
            json(500, json!({})),
            json(408, json!({"detail": "slow"})),
            json(200, json!({"uploadId": "u"})),
        ]);
        let reply =
            block_on(coordinator(&server, None).post_json("/fl/submit/init", &json!({"a": 1}), 3))
                .unwrap();
        assert_eq!(
            (reply.status, reply.json()),
            (StatusCode::OK, json!({"uploadId": "u"}))
        );
        let requests = server.requests();
        assert_eq!(requests.len(), 4);
        assert!(
            requests
                .iter()
                .all(|request| request.json() == json!({"a": 1}))
        );
        assert!(
            requests
                .iter()
                .all(|request| request.header("content-type") == Some("application/json"))
        );

        let server = scripted(vec![json(400, json!({"detail": "Invalid sparse delta"}))]);
        let reply =
            block_on(coordinator(&server, None).post_json("/fl/submit/finalize", &json!({}), 2))
                .unwrap();
        assert_eq!(
            (reply.status, reply.detail()),
            (StatusCode::BAD_REQUEST, "Invalid sparse delta".into())
        );

        let server = scripted(vec![json(500, json!({})), json(502, json!({}))]);
        let error =
            block_on(coordinator(&server, None).post_json("/fl/submit/finalize", &json!({}), 2))
                .err()
                .unwrap();
        assert_eq!(
            error.to_string(),
            format!("POST {}/fl/submit/finalize failed: HTTP 502", server.url)
        );

        // Past two hours of waiting in all, the reply is returned as it is.
        let server = scripted(vec![
            json(429, json!({})).header("Retry-After", "7201"),
            json(200, json!({})),
        ]);
        let reply =
            block_on(coordinator(&server, None).post_json("/fl/submit/init", &json!({}), 3))
                .unwrap();
        assert_eq!(
            (reply.status, server.requests().len()),
            (StatusCode::TOO_MANY_REQUESTS, 1)
        );

        let hang_ups = vec![
            fake::Reply::hang_up(),
            fake::Reply::hang_up(),
            fake::Reply::hang_up(),
            json(200, json!({})),
        ];
        let server = scripted(hang_ups);
        let response = block_on(coordinator(&server, None).get(
            "/fl/round_status",
            &HeaderMap::new(),
            None,
            &Flag::default(),
        ));
        assert_eq!(
            (response.unwrap().status(), server.requests().len()),
            (StatusCode::OK, 4)
        );
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let dead = Coordinator::new(
            &format!("http://127.0.0.1:{port}"),
            None,
            "0123456789abcdef",
        )
        .unwrap();
        let error = block_on(dead.get(
            "/fl/round_status",
            &HeaderMap::new(),
            None,
            &Flag::default(),
        ))
        .err()
        .unwrap();
        assert!(
            error
                .to_string()
                .starts_with("GET /fl/round_status failed on every orchestrator: "),
            "{error}"
        );
    }

    #[test]
    fn logins_like_client() {
        let server = Server::new(|request| match request.json()["password"].as_str() {
            Some("right") => json(200, json!({"token": "abc"})),
            _ => json(401, json!({"detail": "Invalid credentials"})),
        });
        assert_eq!(
            block_on(login(&format!("{}/", server.url), "u", "right")),
            Ok("abc".into())
        );
        assert_eq!(
            block_on(login(&server.url, "u", "wrong")),
            Err("invalid_credentials")
        );
        let request = &server.requests()[0];
        assert_eq!(
            (request.target.as_str(), request.json()),
            ("/auth/login", json!({"username": "u", "password": "right"}))
        );
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        assert_eq!(
            block_on(login(&format!("http://127.0.0.1:{port}"), "u", "right")),
            Err("network")
        );
    }

    /// Expected from client.py's `_register_error_code` and `do_register`.
    #[test]
    fn registrations_like_client() {
        let codes = [
            (400, json!({"detail": "Username taken"}), "username_taken"),
            (400, json!({"detail": "Email registered"}), "email_taken"),
            (
                400,
                json!({"detail": "Password too short"}),
                "weak_password",
            ),
            (
                400,
                json!({"detail": "Username 3-20 chars"}),
                "invalid_input",
            ),
            (400, json!({"detail": "Invalid email"}), "invalid_input"),
            (
                429,
                json!({"detail": "Too many registrations from this IP; try again later"}),
                "rate_limited",
            ),
            (
                403,
                json!({"detail": "Username belongs to a suspended account"}),
                "register_failed",
            ),
            (409, json!({"detail": "conflict"}), "account_conflict"),
            (400, json!(["username", "taken"]), "invalid_input"),
            (400, json!({"error": "USERNAME_EXISTS"}), "username_taken"),
            (
                400,
                json!({"code": 6, "message": "password"}),
                "weak_password",
            ),
            (418, json!({"detail": null}), "register_failed"),
        ];
        for (status, body, code) in codes {
            assert_eq!(
                register_error(status, body.to_string().as_bytes()),
                code,
                "{body}"
            );
        }
        assert_eq!(
            register_error(502, b"<html>Bad gateway</html>"),
            "server_error"
        );
        assert_eq!(
            register_error(500, br#"{"detail": "Internal Server Error"}"#),
            "server_error"
        );

        let server = scripted(vec![
            json(200, json!({"token": "abc", "uuid": "x", "username": "u"})),
            json(400, json!({"detail": "Username taken"})),
            json(200, json!({"uuid": "x"})),
            fake::Reply::new(200, "not json"),
            json(200, json!(["token"])),
        ]);
        let register = || block_on(register(&server.url, "u", "u@x.org", "secret"));
        assert_eq!(register(), Ok("abc".into()));
        let request = &server.requests()[0];
        let sent = json!({"username": "u", "password": "secret", "email": "u@x.org"});
        assert_eq!(
            (request.target.as_str(), request.json()),
            ("/auth/register", sent)
        );
        let failures = [register(), register(), register(), register()];
        assert_eq!(
            failures,
            [
                Err("username_taken"),
                Err("register_failed"),
                Err("server_error"),
                Err("server_error")
            ]
        );
    }

    #[test]
    fn v17_protocol_uses_current_client_release() {
        let server = scripted(vec![json(
            200,
            json!({"current_round": 4, "is_aggregating": false, "max_round_hours": 2, "round_elapsed_hours": 1}),
        )]);
        let mut coordinator = coordinator(&server, Some("tok"));
        coordinator.enable_v17();
        block_on(coordinator.wait_for_round(&Flag::default())).unwrap();
        assert_eq!(V17_CLIENT_VERSION, "4.56");
        assert_eq!(
            server.requests()[0].header("x-client-version"),
            Some(V17_CLIENT_VERSION)
        );
    }

    #[test]
    fn flags_follow_their_parent() {
        let (parent, other) = (Flag::default(), Flag::default());
        let child = parent.child();
        child.set();
        assert!(!parent.is_set());
        parent.set();
        assert!(parent.child().is_set());
        assert!(!other.is_set());
        let started = Instant::now();
        assert!(block_on(parent.sleep(Duration::from_secs(60))));
        assert_eq!(block_on(other.unless(async { 7 })), Some(7));
        assert_eq!(block_on(parent.unless(std::future::pending::<()>())), None);
        assert!(started.elapsed() < Duration::from_secs(5));
    }
}
