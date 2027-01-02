//! Coordinator HTTP: orchestrator failover, JSON retries, auth, round/task
//! polling and the heartbeat watcher.

use anyhow::{Result, anyhow};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::client::host;
use crate::client::{
    Client, DEFAULT_SERVER, EXPECTED_WEIGHT_BYTES, ROUND_UPLOAD_RESERVE_MIN,
    STREAM_CONNECT_TIMEOUT, STREAM_READ_TIMEOUT, err_coordinator, log_info, log_warn,
};
use crate::http::{HttpClient, HttpResponse, header_value};

pub fn orchestrator_urls(default: Option<&str>) -> Vec<String> {
    let mut urls = vec![
        default
            .unwrap_or(DEFAULT_SERVER)
            .trim_end_matches('/')
            .to_string(),
    ];
    if let Ok(raw) = std::env::var("CROWDGPT_ORCHESTRATORS") {
        for item in raw.split(',') {
            let item = item.trim().trim_end_matches('/');
            if !item.is_empty() && !urls.iter().any(|u| u == item) {
                urls.push(item.to_string());
            }
        }
    }
    urls
}

pub fn failover_url(url: &str, urls: &[String]) -> String {
    for (i, base) in urls.iter().enumerate() {
        if let Some(rest) = url.strip_prefix(base.as_str()) {
            let nxt = &urls[(i + 1) % urls.len()];
            return format!("{nxt}{rest}");
        }
    }
    url.to_string()
}

pub fn merge_headers(
    base: &[(String, String)],
    extra: &[(String, String)],
) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = base.to_vec();
    for (k, v) in extra {
        if let Some(e) = out.iter_mut().find(|(ek, _)| ek.eq_ignore_ascii_case(k)) {
            e.1 = v.clone();
        } else {
            out.push((k.clone(), v.clone()));
        }
    }
    out
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn sleep_secs(secs: f64) {
    if secs > 0.0 {
        std::thread::sleep(Duration::from_secs_f64(secs));
    }
}

/// Sleeps `secs` unless the heartbeat or a stop signal ends the wait first;
/// returns whether to go on.
pub fn interruptible_sleep(secs: f64, hb: Option<&Heartbeat>) -> bool {
    let go_on = || !host::stop_requested() && !hb.is_some_and(|h| h.should_stop());
    let end = std::time::Instant::now() + Duration::from_secs_f64(secs.max(0.0));
    loop {
        if !go_on() {
            return false;
        }
        let left = end.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return true;
        }
        std::thread::sleep(left.min(Duration::from_millis(200)));
    }
}

pub fn get_with_failover(
    http: &HttpClient,
    srv: &str,
    path: &str,
    headers: &[(String, String)],
    timeout: Option<Duration>,
    retries: usize,
) -> Result<HttpResponse> {
    let urls = orchestrator_urls(Some(srv));
    let mut current = urls[0].clone();
    let mut last = String::new();
    let n = retries.max(1);
    for attempt in 0..n {
        let url = format!("{current}{path}");
        match http.get(&url, headers, timeout) {
            Ok(r) => return Ok(r),
            Err(e) => {
                last = e.to_string();
                let nxt = failover_url(&current, &urls);
                if nxt != current {
                    log_warn(&format!("GET retry {}/{} on {nxt}: {last}", attempt + 1, n));
                    current = nxt;
                } else {
                    log_warn(&format!("GET retry {}/{}: {last}", attempt + 1, n));
                }
                if attempt + 1 < n {
                    sleep_secs((1u64 << attempt).min(2) as f64);
                }
            }
        }
    }
    Err(anyhow!("GET {path} failed on every orchestrator: {last}"))
}

pub fn post_json_with_retry(
    http: &HttpClient,
    srv: &str,
    url: &str,
    payload: &Value,
    headers: &[(String, String)],
    timeout: u64,
    retries: usize,
    budget_s: Option<f64>,
    quiet: &[u16],
) -> Result<HttpResponse> {
    post_json_with_retry_at(
        http, srv, url, payload, headers, timeout, retries, budget_s, quiet,
    )
    .map(|(r, _)| r)
}

/// Same as `post_json_with_retry`, but also returns the URL that gave the
/// answer, which is not `url` when the POST failed over to another orchestrator.
pub fn post_json_with_retry_at(
    http: &HttpClient,
    srv: &str,
    url: &str,
    payload: &Value,
    headers: &[(String, String)],
    timeout: u64,
    retries: usize,
    budget_s: Option<f64>,
    quiet: &[u16],
) -> Result<(HttpResponse, String)> {
    let urls = orchestrator_urls(Some(srv));
    let mut current = url.to_string();
    let mut real_attempts = 0usize;
    let mut total_waited = 0.0f64;
    let mut transient_waits = 0u32;
    let limit_s = budget_s.unwrap_or(7200.0);
    let transient_codes: &[u16] = if budget_s.is_some() {
        &[409, 429, 500, 502, 503, 504, 524]
    } else {
        &[429, 503]
    };
    let mut last_err: String;
    loop {
        match http.post_json(
            &current,
            headers,
            payload,
            Some(Duration::from_secs(timeout)),
        ) {
            Ok(r) => {
                if transient_codes.contains(&r.status) {
                    let mut wait_s: Option<f64> = None;
                    if let Some(ra) = r.header("retry-after")
                        && let Ok(v) = ra.trim().parse::<i64>()
                    {
                        wait_s = Some((v.max(1)) as f64);
                    }
                    let wait = wait_s
                        .unwrap_or_else(|| (5.0 * 2f64.powi(transient_waits as i32)).min(60.0));
                    if total_waited + wait > limit_s {
                        return Ok((r, current));
                    }
                    log_info(&format!("{} {current}; waiting {}s", r.status, wait as u64));
                    sleep_secs(wait.min(3600.0));
                    total_waited += wait;
                    transient_waits += 1;
                    continue;
                }
                if (400..500).contains(&r.status) {
                    let detail = r
                        .json()
                        .and_then(|v| v.get("detail").map(|d| d.to_string()));
                    if !quiet.contains(&r.status) {
                        log_warn(&format!(
                            "{} refused by {current}: {}",
                            r.status,
                            detail.unwrap_or_else(|| r.text().chars().take(300).collect())
                        ));
                    }
                    if r.status != 408 && r.status != 425 {
                        return Ok((r, current));
                    }
                    last_err = format!("HTTP {}", r.status);
                } else if (200..300).contains(&r.status) {
                    return Ok((r, current));
                } else {
                    last_err = format!("HTTP {}", r.status);
                }
            }
            Err(e) => {
                last_err = e.to_string();
            }
        }
        real_attempts += 1;
        if budget_s.is_none() && real_attempts >= retries {
            break;
        }
        if budget_s.is_some() && total_waited >= budget_s.unwrap_or(0.0) {
            break;
        }
        let wait_s = if budget_s.is_some() {
            (2f64.powi(real_attempts as i32)).min(60.0)
        } else {
            (2f64.powi(real_attempts as i32)).min(20.0)
        };
        let nxt = failover_url(&current, &urls);
        if nxt != current {
            log_warn(&format!(
                "POST retry {real_attempts}/{retries} on {nxt}: {last_err}"
            ));
            current = nxt;
        } else {
            log_warn(&format!("POST retry {real_attempts}/{retries}: {last_err}"));
        }
        sleep_secs(wait_s.min(3600.0));
        total_waited += wait_s;
    }
    Err(anyhow!("POST {url} failed: {last_err}"))
}

// ---------------------------------------------------------------------------
// Authentication
// ---------------------------------------------------------------------------

pub fn do_login(
    http: &HttpClient,
    srv: &str,
    username: &str,
    password: &str,
) -> std::result::Result<String, String> {
    let url = format!("{}/auth/login", srv.trim_end_matches('/'));
    let payload = json!({"username": username, "password": password});
    match http.post_json(&url, &[], &payload, Some(Duration::from_secs(30))) {
        Ok(r) if r.status == 200 => r
            .json()
            .and_then(|v| v.get("token").and_then(|t| t.as_str()).map(str::to_string))
            .ok_or_else(|| "invalid_credentials".to_string()),
        Ok(_) => Err("invalid_credentials".to_string()),
        Err(_) => Err("network".to_string()),
    }
}

fn register_error_code(r: &HttpResponse) -> String {
    let mut detail = String::new();
    if let Some(v) = r.json()
        && let Some(o) = v.as_object()
    {
        detail = ["detail", "error", "code", "message"]
            .iter()
            .map(|k| o.get(*k).map(|v| v.to_string()).unwrap_or_default())
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
    }
    if detail.contains("username")
        && (detail.contains("exist") || detail.contains("taken") || detail.contains("already"))
    {
        return "username_taken".into();
    }
    if detail.contains("email")
        && (detail.contains("exist")
            || detail.contains("taken")
            || detail.contains("already")
            || detail.contains("registered"))
    {
        return "email_taken".into();
    }
    if detail.contains("password")
        && (detail.contains("weak")
            || detail.contains("short")
            || detail.contains('6')
            || detail.contains("length"))
    {
        return "weak_password".into();
    }
    match r.status {
        429 => "rate_limited".into(),
        409 => "account_conflict".into(),
        400 => "invalid_input".into(),
        s if s >= 500 => "server_error".into(),
        _ => "register_failed".into(),
    }
}

pub fn do_register(
    http: &HttpClient,
    srv: &str,
    username: &str,
    email: &str,
    password: &str,
) -> std::result::Result<String, String> {
    let url = format!("{}/auth/register", srv.trim_end_matches('/'));
    let payload = json!({"username": username, "password": password, "email": email});
    match http.post_json(&url, &[], &payload, Some(Duration::from_secs(30))) {
        Ok(r) if r.status == 200 => match r
            .json()
            .and_then(|v| v.get("token").and_then(|t| t.as_str()).map(str::to_string))
        {
            Some(tok) if !tok.is_empty() => Ok(tok),
            _ => Err("register_failed".into()),
        },
        Ok(r) => Err(register_error_code(&r)),
        Err(_) => Err("network".into()),
    }
}

pub fn auth_really_rejected(http: &HttpClient, srv: &str, headers: &[(String, String)]) -> bool {
    let token = match header_value(headers, "Authorization") {
        Some(t) if t.starts_with("Bearer ") => t.to_string(),
        _ => return true,
    };
    let base = srv.trim_end_matches('/');
    let url = format!("{base}/auth/me");
    let h = vec![("Authorization".to_string(), token)];
    for i in 0..3 {
        match http.get(&url, &h, Some(Duration::from_secs(15))) {
            Ok(r) => {
                if r.status != 401 {
                    return false;
                }
            }
            Err(_) => return false,
        }
        if i < 2 {
            std::thread::sleep(Duration::from_secs(3));
        }
    }
    true
}

pub fn wait_auth_rejected(client: &mut Client) {
    let now = now_secs();
    if now - client.auth_backoff_last > 600.0 {
        client.auth_backoff_s = 30.0;
    }
    client.auth_backoff_last = now;
    let wait = client.auth_backoff_s;
    log_warn(&format!(
        "The server is not accepting your session right now (401). Staying signed in and retrying in {}s. If this persists, sign in again.",
        wait as u64
    ));
    sleep_secs(wait);
    client.auth_backoff_s = (client.auth_backoff_s * 2.0).min(300.0);
}

// ---------------------------------------------------------------------------
// Round / task polling
// ---------------------------------------------------------------------------

pub fn round_at_upload_cutoff(status: &Value) -> bool {
    let max_h = status.get("max_round_hours").and_then(|v| v.as_f64());
    let elapsed = status.get("round_elapsed_hours").and_then(|v| v.as_f64());
    match (max_h, elapsed) {
        (Some(a), Some(b)) => {
            let remaining = a - b;
            remaining.is_finite() && remaining <= ROUND_UPLOAD_RESERVE_MIN / 60.0 + 1e-9
        }
        _ => false,
    }
}

pub fn wait_for_round(client: &Client, token: Option<&str>) -> Result<Option<Value>> {
    let headers = client.base_headers(token);
    let mut last_error: Option<(String, String)> = None;
    let mut last_cutoff_round: Option<Value> = None;
    let mut next_error_log = 0.0;
    loop {
        let r = match get_with_failover(
            &client.http,
            &client.cfg.server,
            "/fl/round_status",
            &headers,
            Some(Duration::from_secs(30)),
            4,
        ) {
            Ok(r) => r,
            Err(e) => {
                let now = now_secs();
                let detail = format!("{e}").chars().take(180).collect::<String>();
                let key = ("exception".to_string(), detail.clone());
                if last_error.as_ref() != Some(&key) || now >= next_error_log {
                    log_warn(&format!(
                        "[wait] coordinator status request failed: {detail} — retrying in 10s"
                    ));
                    next_error_log = now + 30.0;
                }
                last_error = Some(key);
                if !interruptible_sleep(10.0, None) {
                    return Ok(None);
                }
                continue;
            }
        };
        if r.status == 200 {
            let st = match r.json() {
                Some(v) => v,
                None => {
                    if !interruptible_sleep(10.0, None) {
                        return Ok(None);
                    }
                    continue;
                }
            };
            let aggregating = st
                .get("is_aggregating")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let cooldown = st
                .get("in_cooldown")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if !aggregating && !cooldown {
                if !round_at_upload_cutoff(&st) {
                    return Ok(Some(st));
                }
                let round_number = st.get("current_round").cloned().unwrap_or(json!("—"));
                if last_cutoff_round.as_ref() != Some(&round_number) {
                    log_info(&format!(
                        "Round {} reached the upload cutoff. Waiting for the next round.",
                        display_value(&round_number)
                    ));
                    last_cutoff_round = Some(round_number);
                }
            }
            if !interruptible_sleep(30.0, None) {
                return Ok(None);
            }
        } else if r.status == 403 {
            let detail = r.detail();
            log_warn(&format!(
                "coordinator refused the round status request (403): {}",
                if detail.is_empty() {
                    "forbidden".to_string()
                } else {
                    detail.clone()
                }
            ));
            let msg = if detail.is_empty() {
                "coordinator rejected: HTTP 403".to_string()
            } else {
                format!("coordinator rejected: HTTP 403 — {detail}")
            };
            return Err(err_coordinator(403, msg));
        } else {
            let now = now_secs();
            let detail = r.detail();
            let key = (r.status.to_string(), detail.clone());
            if last_error.as_ref() != Some(&key) || now >= next_error_log {
                let mut msg = format!("[wait] coordinator status HTTP {}", r.status);
                if !detail.is_empty() {
                    msg.push_str(&format!(": {detail}"));
                }
                log_warn(&format!("{msg} — retrying in 10s"));
                next_error_log = now + 30.0;
            }
            last_error = Some(key);
            if !interruptible_sleep(10.0, None) {
                return Ok(None);
            }
        }
    }
}

fn display_value(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Hand an assignment back to the coordinator (`POST /fl/task/release`), like
/// the Python client's `_release_task_on_coordinator`. Only a confirmed
/// release returns true; 409 means the coordinator already has our delta.
pub fn release_task(
    client: &Client,
    token: Option<&str>,
    tid: &str,
    hb: Option<&Heartbeat>,
) -> bool {
    if tid.is_empty() {
        return false;
    }
    let enc: String = tid
        .bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect();
    let headers = merge_headers(&client.base_headers(token), &client.hardware_headers());
    let urls = orchestrator_urls(Some(&client.cfg.server));
    let mut reason = String::from("no attempt");
    for attempt in 0..3usize {
        if attempt > 0 {
            sleep_secs((1u64 << (attempt - 1)) as f64);
        }
        if hb.map(|h| h.should_stop()).unwrap_or(false) {
            return false;
        }
        let url = format!(
            "{}/fl/task/release?taskId={enc}",
            urls[attempt % urls.len()]
        );
        match client
            .http
            .post(&url, &headers, &[], Some(Duration::from_secs(5)))
        {
            Ok(r) if r.status == 200 => {
                match r
                    .json()
                    .and_then(|v| v.get("released").and_then(|b| b.as_bool()))
                {
                    Some(released) => {
                        log_info(&format!(
                            "Task {tid}: {}",
                            if released {
                                "released."
                            } else {
                                "no longer assigned."
                            }
                        ));
                        return released;
                    }
                    None => reason = "invalid release response".into(),
                }
            }
            Ok(r) if r.status == 409 => return false,
            Ok(r) => {
                reason = format!("HTTP {}", r.status);
                if r.status != 408 && r.status != 429 && r.status < 500 {
                    break;
                }
            }
            // A timeout can follow a successful POST; repeating the same task
            // id cannot release a newer assignment.
            Err(e) => reason = e.to_string(),
        }
    }
    log_warn(&format!(
        "Could not confirm release of task {tid} ({reason})."
    ));
    false
}

pub fn fetch_task_metadata(
    client: &mut Client,
    token: Option<&str>,
    hb: Option<&Heartbeat>,
) -> Result<Option<Value>> {
    let mut bad_4xx = 0usize;
    loop {
        if hb.map(|h| h.should_stop()).unwrap_or(false) {
            return Ok(None);
        }
        let base = client.base_headers(token);
        let hw = client.hardware_headers();
        let headers = merge_headers(&base, &hw);
        let r = match get_with_failover(
            &client.http,
            &client.cfg.server,
            "/fl/task?format=bf16&skip_weights=true",
            &headers,
            Some(Duration::from_secs(30)),
            4,
        ) {
            Ok(r) => r,
            Err(e) => {
                if hb.map(|h| h.should_stop()).unwrap_or(false) {
                    return Ok(None);
                }
                log_warn(&format!("Task metadata fetch failed: {e}"));
                sleep_secs(10.0);
                continue;
            }
        };
        if r.status == 401 {
            if !auth_really_rejected(&client.http, &client.cfg.server, &base) {
                log_warn(
                    "HTTP 401 on the task request, but your session is still valid on the server (proxy hiccup?). Retrying...",
                );
                sleep_secs(10.0);
                continue;
            }
            wait_auth_rejected(client);
            continue;
        }
        if r.status == 403 {
            let detail = r.detail();
            log_warn(&format!(
                "coordinator rejected the task request (403): {}",
                if detail.is_empty() {
                    "forbidden".to_string()
                } else {
                    detail.clone()
                }
            ));
            let msg = if detail.is_empty() {
                "coordinator rejected: HTTP 403".to_string()
            } else {
                format!("coordinator rejected: HTTP 403 — {detail}")
            };
            return Err(err_coordinator(403, msg));
        }
        if r.status == 426 {
            let detail = r.detail();
            log_warn(&format!(
                "update required by the coordinator: {}",
                if detail.is_empty() {
                    "install a newer client".to_string()
                } else {
                    detail.clone()
                }
            ));
            let msg = if detail.is_empty() {
                "update required: HTTP 426".to_string()
            } else {
                format!("update required: HTTP 426 — {detail}")
            };
            return Err(err_coordinator(426, msg));
        }
        if r.header("X-Status")
            .map(|v| v.eq_ignore_ascii_case("wait"))
            .unwrap_or(false)
        {
            let fill = r.header("X-Pool-Fill").map(str::to_string);
            let size = r.header("X-Pool-Size").map(str::to_string);
            if let Some(f) = fill {
                let mut msg = format!("Pool matchmaking {f}");
                if let Some(s) = size {
                    msg.push_str(&format!("/{s}"));
                }
                log_info(&format!("{msg} (waiting for peers)"));
            } else {
                let d = r.detail();
                log_info(
                    &(if d.is_empty() {
                        "waiting for available work".to_string()
                    } else {
                        d
                    })
                    .to_string(),
                );
            }
            if !interruptible_sleep(10.0, hb) {
                return Ok(None);
            }
            continue;
        }
        if r.status == 200 {
            bad_4xx = 0;
            let ct = r.header("content-type").unwrap_or("").to_ascii_lowercase();
            if ct.contains("json") {
                let md = r
                    .json()
                    .ok_or_else(|| anyhow!("Invalid task metadata response"))?;
                if md.get("status").and_then(|v| v.as_str()) == Some("wait") {
                    let fill = md.get("poolFill").and_then(|v| v.as_u64());
                    let total = md.get("poolSize").and_then(|v| v.as_u64());
                    if let (Some(f), Some(t)) = (fill, total) {
                        log_info(&format!("Pool matchmaking {f}/{t} (waiting for peers)"));
                    } else if let Some(msg) = md.get("message").and_then(|v| v.as_str()) {
                        log_info(msg);
                    }
                    if !interruptible_sleep(10.0, hb) {
                        return Ok(None);
                    }
                    continue;
                }
                return Ok(Some(md));
            }
            let raw = &r.body;
            if raw.len() >= 4 {
                let ml = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
                if raw.len() >= 4 + ml
                    && let Ok(md) = serde_json::from_slice::<Value>(&raw[4..4 + ml])
                {
                    return Ok(Some(md));
                }
            }
            log_warn("Invalid task metadata response");
            sleep_secs(10.0);
            continue;
        }
        if matches!(r.status, 429 | 503 | 504) {
            let d = r.detail();
            log_warn(&format!(
                "[wait] /fl/task HTTP {}{} — retrying in 10s",
                r.status,
                if d.is_empty() {
                    String::new()
                } else {
                    format!(": {d}")
                }
            ));
            sleep_secs(10.0);
            continue;
        }
        if (400..500).contains(&r.status) {
            bad_4xx += 1;
            let d = r.detail();
            log_warn(&format!(
                "[wait] /fl/task HTTP {}{} (attempt {bad_4xx}/3)",
                r.status,
                if d.is_empty() {
                    String::new()
                } else {
                    format!(": {d}")
                }
            ));
            if bad_4xx >= 3 {
                return Ok(None);
            }
            sleep_secs(5.0);
            continue;
        }
        let d = r.detail();
        log_warn(&format!(
            "[wait] /fl/task HTTP {}{} — retrying in 10s",
            r.status,
            if d.is_empty() {
                String::new()
            } else {
                format!(": {d}")
            }
        ));
        sleep_secs(10.0);
    }
}

fn stream_get_once(
    http: &HttpClient,
    srv: &str,
    path: &str,
    headers: &[(String, String)],
) -> Result<(u16, Vec<(String, String)>, Vec<u8>)> {
    let urls = orchestrator_urls(Some(srv));
    let mut current = urls[0].clone();
    let mut last_err: Option<anyhow::Error> = None;
    for attempt in 0..4 {
        let url = format!("{current}{path}");
        let mut req = http.agent().get(&url);
        for (k, v) in headers {
            req = req.set(k, v);
        }
        match req.call() {
            Ok(resp) | Err(ureq::Error::Status(_, resp)) => {
                let status = resp.status();
                let mut hs = Vec::new();
                for name in resp.headers_names() {
                    if let Some(v) = resp.header(&name) {
                        hs.push((name, v.to_string()));
                    }
                }
                let mut body = Vec::new();
                if let Some(cl) = resp
                    .header("content-length")
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    && cl < 3_000_000_000
                {
                    body.reserve(cl);
                }
                use std::io::Read;
                let mut reader = resp.into_reader();
                let mut buf = vec![0u8; 1024 * 1024];
                loop {
                    match reader.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => body.extend_from_slice(&buf[..n]),
                        Err(e) => return Err(anyhow!("stream read: {e}")),
                    }
                }
                return Ok((status, hs, body));
            }
            Err(ureq::Error::Transport(t)) => {
                last_err = Some(anyhow!("transport error: {t}"));
                let nxt = failover_url(&current, &urls);
                if nxt != current {
                    log_warn(&format!(
                        "GET retry {}/4 on {nxt}: {}",
                        attempt + 1,
                        last_err.as_ref().unwrap()
                    ));
                    current = nxt;
                } else {
                    log_warn(&format!(
                        "GET retry {}/4: {}",
                        attempt + 1,
                        last_err.as_ref().unwrap()
                    ));
                }
                if attempt < 3 {
                    std::thread::sleep(Duration::from_secs((1u64 << attempt).min(2)));
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow!("task fetch failed")))
}

pub fn fetch_task(
    client: &mut Client,
    token: Option<&str>,
    hb: Option<&Heartbeat>,
) -> Result<Option<(Value, Vec<u8>)>> {
    let _ = (STREAM_CONNECT_TIMEOUT, STREAM_READ_TIMEOUT);
    loop {
        if hb.map(|h| h.should_stop()).unwrap_or(false) {
            return Ok(None);
        }
        let base = client.base_headers(token);
        let hw = client.hardware_headers();
        let headers = merge_headers(&base, &hw);
        let res = stream_get_once(
            &client.http,
            &client.cfg.server,
            "/fl/task?format=bf16",
            &headers,
        );
        let (status, resp_headers, body) = match res {
            Ok(x) => x,
            Err(e) => {
                if hb.map(|h| h.should_stop()).unwrap_or(false) {
                    return Ok(None);
                }
                log_warn(&format!("Task fetch failed: {e}"));
                sleep_secs(15.0);
                continue;
            }
        };
        if status == 401 {
            if !auth_really_rejected(&client.http, &client.cfg.server, &base) {
                log_warn(
                    "HTTP 401 on the weights download, but your session is still valid on the server (proxy hiccup?). Retrying...",
                );
                sleep_secs(10.0);
                continue;
            }
            wait_auth_rejected(client);
            continue;
        }
        if status == 403 {
            let detail = extract_detail(&resp_headers, &body);
            log_warn(&format!(
                "coordinator rejected the task request (403): {}",
                if detail.is_empty() {
                    "forbidden".to_string()
                } else {
                    detail.clone()
                }
            ));
            let msg = if detail.is_empty() {
                "coordinator rejected: HTTP 403".to_string()
            } else {
                format!("coordinator rejected: HTTP 403 — {detail}")
            };
            return Err(err_coordinator(403, msg));
        }
        if status == 426 {
            let detail = extract_detail(&resp_headers, &body);
            log_warn(&format!(
                "update required by the coordinator: {}",
                if detail.is_empty() {
                    "update the client".to_string()
                } else {
                    detail.clone()
                }
            ));
            let msg = if detail.is_empty() {
                "update required: HTTP 426".to_string()
            } else {
                format!("update required: HTTP 426 — {detail}")
            };
            return Err(err_coordinator(426, msg));
        }
        if status != 200 {
            let detail = extract_detail(&resp_headers, &body);
            log_warn(&format!(
                "[wait] /fl/task HTTP {}{} — retrying in 10s",
                status,
                if detail.is_empty() {
                    String::new()
                } else {
                    format!(": {detail}")
                }
            ));
            sleep_secs(10.0);
            continue;
        }
        if header_value(&resp_headers, "X-Status")
            .map(|v| v.eq_ignore_ascii_case("wait"))
            .unwrap_or(false)
        {
            let fill = header_value(&resp_headers, "X-Pool-Fill").map(str::to_string);
            let size = header_value(&resp_headers, "X-Pool-Size").map(str::to_string);
            if let Some(f) = fill {
                let mut msg = format!("Pool matchmaking {f}");
                if let Some(s) = size {
                    msg.push_str(&format!("/{s}"));
                }
                log_info(&format!("{msg} (waiting for peers)"));
            }
            if !interruptible_sleep(10.0, hb) {
                return Ok(None);
            }
            continue;
        }
        if body.len() < 4 {
            log_warn(&format!(
                "/fl/task returned only {} bytes; retrying",
                body.len()
            ));
            sleep_secs(5.0);
            continue;
        }
        let ml = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
        if 4 + ml > body.len() {
            log_warn("Truncated header; retrying");
            sleep_secs(5.0);
            continue;
        }
        let md: Value = match serde_json::from_slice(&body[4..4 + ml]) {
            Ok(v) => v,
            Err(e) => {
                log_warn(&format!("Bad task metadata JSON: {e}; retrying"));
                sleep_secs(5.0);
                continue;
            }
        };
        let wb = &body[4 + ml..];
        log_info(&format!(
            "/fl/task inline: metadata OK, weights={} bytes",
            wb.len()
        ));
        if wb.len() < EXPECTED_WEIGHT_BYTES {
            log_warn(&format!("inline truncated at {}; retrying", wb.len()));
            sleep_secs(10.0);
            continue;
        }
        return Ok(Some((md, wb.to_vec())));
    }
}

fn extract_detail(headers: &[(String, String)], body: &[u8]) -> String {
    let r = HttpResponse {
        status: 0,
        headers: headers.to_vec(),
        body: body.to_vec(),
    };
    r.detail()
}

// ---------------------------------------------------------------------------
// Heartbeat watcher
// ---------------------------------------------------------------------------

pub struct Heartbeat {
    srv: String,
    headers: Vec<(String, String)>,
    round: Value,
    http: HttpClient,
    stop_training: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
    closed: Arc<AtomicBool>,
    handed_over: Arc<AtomicBool>,
    rejected: Arc<Mutex<Option<String>>>,
    tid: Arc<Mutex<Option<String>>>,
}

impl Heartbeat {
    pub fn start(
        http: HttpClient,
        srv: &str,
        headers: &[(String, String)],
        round: Value,
    ) -> Heartbeat {
        let hb = Heartbeat {
            srv: srv.trim_end_matches('/').to_string(),
            headers: headers.to_vec(),
            round,
            http,
            stop_training: Arc::new(AtomicBool::new(false)),
            shutdown: Arc::new(AtomicBool::new(false)),
            closed: Arc::new(AtomicBool::new(false)),
            handed_over: Arc::new(AtomicBool::new(false)),
            rejected: Arc::new(Mutex::new(None)),
            tid: Arc::new(Mutex::new(None)),
        };
        let worker = hb.clone_inner();
        std::thread::spawn(move || worker.run());
        hb
    }

    fn clone_inner(&self) -> Heartbeat {
        Heartbeat {
            srv: self.srv.clone(),
            headers: self.headers.clone(),
            round: self.round.clone(),
            http: self.http.clone(),
            stop_training: self.stop_training.clone(),
            shutdown: self.shutdown.clone(),
            closed: self.closed.clone(),
            handed_over: self.handed_over.clone(),
            rejected: self.rejected.clone(),
            tid: self.tid.clone(),
        }
    }

    pub fn set_tid(&self, tid: Option<String>) {
        if let Ok(mut g) = self.tid.lock() {
            *g = tid;
        }
    }

    pub fn should_stop(&self) -> bool {
        self.stop_training.load(Ordering::Relaxed)
    }

    pub fn rejected(&self) -> Option<String> {
        self.rejected.lock().ok().and_then(|g| g.clone())
    }

    pub fn commit(&self) -> bool {
        if self.rejected().is_none() {
            self.handed_over.store(true, Ordering::SeqCst);
            true
        } else {
            false
        }
    }

    pub fn close(&self) -> Option<String> {
        self.shutdown.store(true, Ordering::SeqCst);
        self.closed.store(true, Ordering::SeqCst);
        self.rejected()
    }

    fn end_round(&self, reason: &str) {
        if self.closed.load(Ordering::SeqCst)
            || self.handed_over.load(Ordering::SeqCst)
            || self.stop_training.load(Ordering::SeqCst)
        {
            return;
        }
        self.stop_training.store(true, Ordering::SeqCst);
        log_info(reason);
    }

    fn reject(&self, reason: &str) -> bool {
        if self.closed.load(Ordering::SeqCst) {
            return false;
        }
        if let Ok(mut g) = self.rejected.lock() {
            *g = Some(reason.to_string());
        }
        self.stop_training.store(true, Ordering::SeqCst);
        true
    }

    fn log_refusal(&self, detail: &str) {
        let tail = if self.handed_over.load(Ordering::SeqCst) {
            "Stopping; the delta already handed to the uploader is left to finish."
        } else {
            "Stopping without upload."
        };
        log_warn(&format!(
            "coordinator refused this client during the round: {detail}. {tail}"
        ));
    }

    fn run(self) {
        while !self.shutdown.load(Ordering::SeqCst) {
            let tid = self.tid.lock().ok().and_then(|g| g.clone());
            let params = match &tid {
                Some(t) if !t.is_empty() => format!("/fl/heartbeat?taskId={t}"),
                _ => "/fl/heartbeat".to_string(),
            };
            let r = match get_with_failover(
                &self.http,
                &self.srv,
                &params,
                &self.headers,
                Some(Duration::from_secs(30)),
                4,
            ) {
                Ok(r) => r,
                Err(_) => {
                    self.wait_15();
                    continue;
                }
            };
            let hj = if r.status == 200 {
                r.json().unwrap_or_else(|| json!({}))
            } else {
                json!({})
            };
            let blocked = hj.get("status").and_then(|v| v.as_str()) == Some("blocked");
            if tid.as_deref().map(|t| !t.is_empty()).unwrap_or(false)
                && hj.get("task").and_then(|v| v.as_str()) == Some("gone")
            {
                self.end_round(&format!(
                    "The coordinator closed task {}.",
                    tid.as_deref().unwrap_or("")
                ));
            }
            if blocked {
                let mut detail = "client blocked by the coordinator".to_string();
                let recorded = self.reject(&format!("coordinator rejected: {detail}"));
                let url = format!("{}/fl/round_status", self.srv);
                if let Ok(rr) = self
                    .http
                    .get(&url, &self.headers, Some(Duration::from_secs(30)))
                    && rr.status == 403
                {
                    let d = rr.detail();
                    if !d.is_empty()
                        && self.reject(&format!("coordinator rejected: HTTP 403 — {d}"))
                    {
                        detail = d;
                    }
                }
                if recorded {
                    self.log_refusal(&detail);
                }
                return;
            }
            let url = format!("{}/fl/round_status", self.srv);
            if let Ok(rr) = self
                .http
                .get(&url, &self.headers, Some(Duration::from_secs(30)))
            {
                if rr.status == 403 {
                    let detail = rr.detail();
                    let detail = if detail.is_empty() {
                        "forbidden".into()
                    } else {
                        detail
                    };
                    if self.reject(&format!("coordinator rejected: HTTP 403 — {detail}")) {
                        self.log_refusal(&detail);
                    }
                    return;
                }
                if rr.status == 200
                    && let Some(st) = rr.json()
                {
                    let cur = st.get("current_round").unwrap_or(&self.round);
                    if cur != &self.round {
                        self.end_round(&format!(
                            "The coordinator moved on from round {}.",
                            display_value(&self.round)
                        ));
                    } else if round_at_upload_cutoff(&st) {
                        self.end_round(&format!(
                            "Round {} reached the {}-minute upload cutoff.",
                            display_value(&self.round),
                            ROUND_UPLOAD_RESERVE_MIN
                        ));
                    }
                }
            }
            self.wait_15();
        }
    }

    fn wait_15(&self) {
        for _ in 0..15 {
            if self.shutdown.load(Ordering::SeqCst) {
                return;
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interruptible_sleep_waits_the_whole_time_when_nothing_stops() {
        let start = std::time::Instant::now();
        assert!(interruptible_sleep(0.45, None));
        assert!(start.elapsed() >= Duration::from_millis(450));
        assert!(interruptible_sleep(0.0, None));
        assert!(interruptible_sleep(-1.0, None));
    }
}
