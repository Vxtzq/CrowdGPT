//! Delta upload: direct POST (<= 80 MiB) and the chunked resumable protocol,
//! with finalize pending-wait / async polling and result logging.

use anyhow::{Result, anyhow, bail};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::{Duration, Instant};

use crate::client::net::{
    auth_really_rejected, merge_headers, post_json_with_retry, post_json_with_retry_at,
};
use crate::client::{
    Client, ClientError, FINALIZE_PENDING_POLL_S, FINALIZE_PENDING_WAIT_S, MAX_DIRECT_UPLOAD_BYTES,
    SUBMIT_TRANSIENT_BUDGET_S, UPLOAD_CHUNK_BYTES, err_upload_unconfirmed, log_info, log_warn,
};
use crate::http::HttpResponse;

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    let out = h.finalize();
    out.iter().map(|b| format!("{b:02x}")).collect()
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let out = h.finalize();
    Ok(out.iter().map(|b| format!("{b:02x}")).collect())
}

fn is_upload_unconfirmed(e: &anyhow::Error) -> bool {
    matches!(
        e.downcast_ref::<ClientError>(),
        Some(ClientError::UploadUnconfirmed(_))
    )
}

/// Max new uploads started because the coordinator forgot the one in progress.
const MAX_UPLOAD_RESTARTS: u32 = 3;

/// A chunk got 404: open uploads do not survive a coordinator restart.
#[derive(Debug)]
struct UploadForgotten(String);

impl std::fmt::Display for UploadForgotten {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for UploadForgotten {}

/// A 429/5xx from the proxy in front of the coordinator. A refusal the
/// coordinator stored for the upload can be a 5xx too, but it always comes as
/// JSON with a "detail".
fn is_gateway_error(r: &HttpResponse) -> bool {
    if r.status != 429 && r.status < 500 {
        return false;
    }
    match r.json() {
        Some(Value::Object(o)) => !o.contains_key("detail"),
        _ => true,
    }
}

/// Base URL of the node that answered `/fl/submit/init`, which is the only
/// one that knows the upload.
fn init_answer_base(answered_url: &str, fallback: &str) -> String {
    answered_url
        .strip_suffix("/fl/submit/init")
        .unwrap_or(fallback)
        .trim_end_matches('/')
        .to_string()
}

fn await_async_finalize(
    client: &Client,
    srv: &str,
    headers: &[(String, String)],
    upload_id: &str,
    task_id: &str,
) -> Result<HttpResponse> {
    let deadline = Instant::now() + Duration::from_secs_f64(SUBMIT_TRANSIENT_BUDGET_S);
    let mut told = false;
    loop {
        let url = format!(
            "{}/fl/submit/status?uploadId={upload_id}&taskId={task_id}",
            srv.trim_end_matches('/')
        );
        let polled = match client
            .http
            .get(&url, headers, Some(Duration::from_secs(30)))
        {
            Ok(r) if is_gateway_error(&r) => {
                let msg = format!("HTTP {} {}", r.status, r.detail());
                Err(anyhow!("{}", msg.trim_end()))
            }
            other => other,
        };
        match polled {
            Ok(r) => {
                if r.status == 202 {
                    if Instant::now() >= deadline {
                        return Err(err_upload_unconfirmed(format!(
                            "the server was still finalizing it after {} min",
                            (SUBMIT_TRANSIENT_BUDGET_S / 60.0) as u64
                        )));
                    }
                    if !told {
                        log_info(
                            "Server is finishing the upload in the background; waiting for its result...",
                        );
                        told = true;
                    }
                    std::thread::sleep(Duration::from_secs(5));
                    continue;
                }
                return Ok(r);
            }
            Err(e) => {
                if Instant::now() >= deadline {
                    return Err(err_upload_unconfirmed(format!(
                        "no answer about the background finalize for {} min (last: {e})",
                        (SUBMIT_TRANSIENT_BUDGET_S / 60.0) as u64
                    )));
                }
                log_info(&format!("Finalize poll retry: {e}"));
                std::thread::sleep(Duration::from_secs(5));
            }
        }
    }
}

fn finalize_chunked_upload(
    client: &Client,
    srv: &str,
    headers: &[(String, String)],
    upload_id: &str,
    task_id: Option<&str>,
) -> Result<HttpResponse> {
    let url = format!("{}/fl/submit/finalize", srv.trim_end_matches('/'));
    let mut payload = json!({"uploadId": upload_id, "async": true});
    if let Some(t) = task_id {
        payload["taskId"] = json!(t);
    }
    let mut unanswered = 0u32;
    let mut deadline: Option<Instant> = None;
    let mut told = false;
    loop {
        let quiet: &[u16] = if unanswered > 0 { &[404, 409] } else { &[] };
        let res = post_json_with_retry(
            &client.http,
            srv,
            &url,
            &payload,
            headers,
            900,
            1,
            None,
            quiet,
        );
        let r = match res {
            Ok(r) => r,
            Err(e) => {
                if is_upload_unconfirmed(&e) {
                    return Err(e);
                }
                unanswered += 1;
                let dl = *deadline.get_or_insert_with(|| {
                    Instant::now() + Duration::from_secs_f64(FINALIZE_PENDING_WAIT_S)
                });
                if Instant::now() >= dl {
                    return Err(err_upload_unconfirmed(format!(
                        "no answer to finalize for {} min (last: {e})",
                        (FINALIZE_PENDING_WAIT_S / 60.0) as u64
                    )));
                }
                log_info(&format!("Finalize retry {unanswered}: {e}"));
                let wait = (2u64.pow(unanswered.min(10))).min(FINALIZE_PENDING_POLL_S as u64);
                std::thread::sleep(Duration::from_secs(wait.max(1)));
                continue;
            }
        };
        if r.status == 202 {
            let tid = task_id.unwrap_or("");
            return await_async_finalize(client, srv, headers, upload_id, tid);
        }
        if unanswered > 0 && r.status == 409 {
            let dl = *deadline.get_or_insert_with(|| {
                Instant::now() + Duration::from_secs_f64(FINALIZE_PENDING_WAIT_S)
            });
            if Instant::now() >= dl {
                return Err(err_upload_unconfirmed(format!(
                    "the server was still finalizing it after {} min",
                    (FINALIZE_PENDING_WAIT_S / 60.0) as u64
                )));
            }
            if !told {
                log_info(&format!(
                    "The server is still finalizing this upload from the attempt that timed out; checking every {}s for up to {} min",
                    FINALIZE_PENDING_POLL_S as u64,
                    (FINALIZE_PENDING_WAIT_S / 60.0) as u64
                ));
                told = true;
            }
            std::thread::sleep(Duration::from_secs(FINALIZE_PENDING_POLL_S as u64));
            continue;
        }
        if unanswered > 0 && r.status == 404 {
            return Err(err_upload_unconfirmed(
                "the coordinator no longer knows this upload: the attempt that timed out most likely finished it, unless the server restarted in between",
            ));
        }
        return Ok(r);
    }
}

fn chunked_submit_once(
    client: &Client,
    headers: &[(String, String)],
    delta_path: &Path,
    meta: &Value,
    chunk_size: u64,
) -> Result<HttpResponse> {
    let total = std::fs::metadata(delta_path)?.len();
    let chunks = total.div_ceil(chunk_size).max(1);
    let checksum = sha256_file(delta_path)?;
    let mut init_payload = meta.as_object().cloned().unwrap_or_default();
    init_payload.insert("totalBytes".into(), json!(total));
    init_payload.insert("chunkSize".into(), json!(chunk_size));
    init_payload.insert("chunks".into(), json!(chunks));
    init_payload.insert("checksum".into(), json!(checksum));
    let init_url = format!("{}/fl/submit/init", client.cfg.server.trim_end_matches('/'));
    log_info(&format!(
        "Initializing chunked upload: {chunks} chunks, {:.1} MB total",
        total as f64 / 1024.0 / 1024.0
    ));
    let (r, answered_url) = post_json_with_retry_at(
        &client.http,
        &client.cfg.server,
        &init_url,
        &Value::Object(init_payload),
        headers,
        60,
        4,
        Some(SUBMIT_TRANSIENT_BUDGET_S),
        &[],
    )?;
    if r.status == 413 {
        bail!("CHUNK_TOO_LARGE");
    }
    if !(200..300).contains(&r.status) {
        return Ok(r);
    }
    let j = r.json().unwrap_or_else(|| json!({}));
    let upload_id = j
        .get("uploadId")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| anyhow!("Server did not return uploadId"))?;
    // Only the coordinator that answered init knows this upload, and failover
    // may have moved off the primary.
    let srv = init_answer_base(&answered_url, &client.cfg.server);
    let mut file = File::open(delta_path)?;
    for idx in 0..chunks {
        let start = idx * chunk_size;
        let end = total.min(start + chunk_size);
        let len = (end - start) as usize;
        file.seek(SeekFrom::Start(start))?;
        let mut part = vec![0u8; len];
        file.read_exact(&mut part)?;
        let part_sha = sha256_hex(&part);
        let mut attempt = 0u32;
        let chunk_deadline = Instant::now() + Duration::from_secs_f64(SUBMIT_TRANSIENT_BUDGET_S);
        loop {
            let url = format!("{srv}/fl/submit/chunk?uploadId={upload_id}&index={idx}");
            let mut ch = headers.to_vec();
            ch.push(("Content-Type".into(), "application/octet-stream".into()));
            ch.push(("X-Chunk-Sha256".into(), part_sha.clone()));
            match client
                .http
                .post(&url, &ch, &part, Some(Duration::from_secs(300)))
            {
                Ok(rr) => {
                    if rr.status == 413 {
                        bail!("CHUNK_TOO_LARGE");
                    }
                    if rr.status == 404 {
                        return Err(anyhow::Error::new(UploadForgotten(format!(
                            "chunk {}/{}: HTTP 404 {}",
                            idx + 1,
                            chunks,
                            rr.detail()
                        ))));
                    }
                    if rr.status == 403 {
                        // Banned, or not the owner: the caller reports it, as for init.
                        return Ok(rr);
                    }
                    if rr.status == 429 {
                        let retry_after = rr
                            .header("Retry-After")
                            .and_then(|v| v.trim().parse::<i64>().ok())
                            .map(|v| v.max(1) as u64)
                            .unwrap_or(60);
                        log_info(&format!(
                            "Server rate-limited chunk {}/{}; waiting {}s",
                            idx + 1,
                            chunks,
                            retry_after
                        ));
                        std::thread::sleep(Duration::from_secs(retry_after.min(3600)));
                        continue;
                    }
                    if (200..300).contains(&rr.status) {
                        break;
                    }
                    attempt += 1;
                    if Instant::now() >= chunk_deadline {
                        return Err(anyhow!("chunk {} failed: HTTP {}", idx + 1, rr.status));
                    }
                    log_info(&format!(
                        "Chunk {}/{} retry {attempt}: HTTP {}",
                        idx + 1,
                        chunks,
                        rr.status
                    ));
                    let wait = (2u64.pow(attempt.min(5))).min(30);
                    std::thread::sleep(Duration::from_secs(wait));
                }
                Err(e) => {
                    attempt += 1;
                    if Instant::now() >= chunk_deadline {
                        return Err(anyhow!("chunk {} failed: {e}", idx + 1));
                    }
                    log_info(&format!(
                        "Chunk {}/{} retry {attempt}: {e}",
                        idx + 1,
                        chunks
                    ));
                    let wait = (2u64.pow(attempt.min(5))).min(30);
                    std::thread::sleep(Duration::from_secs(wait));
                }
            }
        }
        log_info(&format!(
            "  chunk {}/{} ({:.1}/{:.1} MB)",
            idx + 1,
            chunks,
            end as f64 / 1024.0 / 1024.0,
            total as f64 / 1024.0 / 1024.0
        ));
    }
    log_info("Finalizing chunked upload...");
    let tid = meta.get("taskId").and_then(|v| v.as_str());
    finalize_chunked_upload(client, &srv, headers, &upload_id, tid)
}

fn chunked_submit_delta(
    client: &Client,
    headers: &[(String, String)],
    delta_path: &Path,
    meta: &Value,
) -> Result<HttpResponse> {
    let mut chunk_size = UPLOAD_CHUNK_BYTES;
    let mut restarts = 0u32;
    loop {
        match chunked_submit_once(client, headers, delta_path, meta, chunk_size) {
            Ok(r) => return Ok(r),
            Err(e) => {
                if is_upload_unconfirmed(&e) {
                    return Err(e);
                }
                if e.downcast_ref::<UploadForgotten>().is_some() {
                    restarts += 1;
                    if restarts > MAX_UPLOAD_RESTARTS {
                        return Err(e);
                    }
                    log_info(&format!(
                        "The coordinator no longer knows this upload ({e}). Starting it again ({restarts}/{MAX_UPLOAD_RESTARTS})."
                    ));
                    continue;
                }
                let msg = e.to_string();
                if (msg.contains("CHUNK_TOO_LARGE") || msg.contains("413"))
                    && chunk_size > 8 * 1024 * 1024
                {
                    chunk_size = (chunk_size / 2).max(8 * 1024 * 1024);
                    log_info(&format!(
                        "Chunk too large. Reducing to {:.0} MB and retrying.",
                        chunk_size as f64 / 1024.0 / 1024.0
                    ));
                    continue;
                }
                return Err(e);
            }
        }
    }
}

/// Upload a finished delta file, log the outcome, and always delete the file.
/// Returns true only when the coordinator accepted/counted the delta.
pub fn upload_delta_file(
    client: &Client,
    token: Option<&str>,
    delta_path: &Path,
    delta_size: u64,
    meta: &Value,
) -> bool {
    log_info(&format!(
        "Uploading {:.1} MB delta to server...",
        delta_size as f64 / 1024.0 / 1024.0
    ));
    let headers = client.base_headers(token);
    let tid = meta.get("taskId").map(|v| {
        v.as_str()
            .map(str::to_string)
            .unwrap_or_else(|| v.to_string())
    });
    let mut accepted = false;
    let mut outcome: Option<(String, String)> = None;
    let result: Result<HttpResponse> = (|| {
        let mut r: Option<HttpResponse> = None;
        if delta_size <= MAX_DIRECT_UPLOAD_BYTES {
            let direct_url = format!("{}/fl/submit", client.cfg.server.trim_end_matches('/'));
            for attempt in 0..3 {
                let body = std::fs::read(delta_path)?;
                let mut h = headers.clone();
                h.push(("Content-Type".into(), "application/octet-stream".into()));
                let codec = meta
                    .get("deltaCodec")
                    .and_then(|v| v.as_str())
                    .unwrap_or("off");
                if codec != "ngd1" {
                    h.push(("Content-Encoding".into(), "gzip".into()));
                }
                match client
                    .http
                    .post(&direct_url, &h, &body, Some(Duration::from_secs(600)))
                {
                    Ok(resp) => {
                        if matches!(resp.status, 413 | 429 | 500 | 502 | 503 | 504 | 524) {
                            r = Some(chunked_submit_delta(client, &headers, delta_path, meta)?);
                        } else {
                            r = Some(resp);
                        }
                        break;
                    }
                    Err(e) => {
                        if attempt == 2 {
                            log_info(&format!("Direct submit failed: {e}; trying chunked upload"));
                            r = Some(chunked_submit_delta(client, &headers, delta_path, meta)?);
                        } else {
                            std::thread::sleep(Duration::from_secs(1u64 << attempt));
                        }
                    }
                }
            }
        } else {
            r = Some(chunked_submit_delta(client, &headers, delta_path, meta)?);
        }
        Ok(r.unwrap_or_else(|| HttpResponse {
            status: 0,
            headers: Vec::new(),
            body: Vec::new(),
        }))
    })();
    match result {
        Ok(r) if r.status == 200 => {
            let j = r.json().unwrap_or_else(|| json!({}));
            if j.get("duplicate")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
                && j.get("reason").and_then(|v| v.as_str()) == Some("already_submitted")
            {
                log_info(
                    "Submitted successfully! (server already had this delta; an earlier attempt landed)",
                );
                accepted = true;
            } else if j
                .get("duplicate")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                let reason = j
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("duplicate");
                log_info(&format!("Not counted by server ({reason})"));
                outcome = Some(("not_counted".into(), reason.to_string()));
            } else {
                log_info("Submitted successfully!");
                accepted = true;
            }
            if accepted {
                outcome = Some(("submitted".into(), String::new()));
            }
        }
        Ok(r) if r.status != 0 => {
            let code = r.status;
            let detail = r.detail();
            if code == 401 {
                if auth_really_rejected(&client.http, &client.cfg.server, &headers) {
                    log_warn(&format!(
                        "Round lost — the server refused your session during the upload (HTTP 401): {detail}. You stay signed in."
                    ));
                } else {
                    log_warn(&format!(
                        "Round lost — upload got HTTP 401 but your session is still valid (proxy hiccup?): {detail}"
                    ));
                }
            } else if code == 403 {
                log_warn(&format!(
                    "Round lost — coordinator rejected the upload (HTTP 403): {}",
                    if detail.is_empty() {
                        "forbidden".into()
                    } else {
                        detail.clone()
                    }
                ));
            } else if code == 426 {
                log_warn(&format!(
                    "Round lost — client update required (HTTP 426): {}",
                    if detail.is_empty() {
                        "update the client".into()
                    } else {
                        detail.clone()
                    }
                ));
            } else {
                log_warn(&format!(
                    "Round lost — submit failed (HTTP {code}): {detail}"
                ));
            }
            outcome = Some(("lost".into(), format!("HTTP {code}: {detail}")));
        }
        Ok(_) => {
            outcome = Some(("lost".into(), "no response".into()));
        }
        Err(e) => {
            if is_upload_unconfirmed(&e) {
                log_warn(&format!(
                    "Upload not confirmed: {e}. It may still have counted."
                ));
                outcome = Some((
                    "not_counted".into(),
                    format!("{e}").chars().take(160).collect(),
                ));
            } else {
                log_warn(&format!("Upload failed: {e}"));
                outcome = Some(("lost".into(), format!("{e}").chars().take(160).collect()));
            }
        }
    }
    let _ = std::fs::remove_file(delta_path);
    if let Some((res, detail)) = outcome {
        log_info(&format!(
            "[task_end] taskId={} result={res}{}",
            tid.as_deref().unwrap_or(""),
            if detail.is_empty() {
                String::new()
            } else {
                format!(" detail={detail}")
            }
        ));
    }
    let _ = merge_headers;
    accepted
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resp(status: u16, body: &str) -> HttpResponse {
        HttpResponse {
            status,
            headers: Vec::new(),
            body: body.as_bytes().to_vec(),
        }
    }

    #[test]
    fn gateway_error_is_a_5xx_or_429_without_detail() {
        assert!(is_gateway_error(&resp(502, "<html>Bad gateway</html>")));
        assert!(is_gateway_error(&resp(524, "")));
        assert!(is_gateway_error(&resp(429, "{\"error\":\"slow down\"}")));
        assert!(!is_gateway_error(&resp(500, "{\"detail\":\"bad delta\"}")));
        assert!(!is_gateway_error(&resp(200, "{}")));
        assert!(!is_gateway_error(&resp(404, "")));
    }

    #[test]
    fn upload_continues_on_the_node_that_answered_init() {
        assert_eq!(
            init_answer_base("https://b.example/fl/submit/init", "https://a.example"),
            "https://b.example"
        );
        assert_eq!(
            init_answer_base("https://odd.example/other", "https://a.example/"),
            "https://a.example"
        );
    }

    #[test]
    fn forgotten_upload_is_its_own_error() {
        let e = anyhow::Error::new(UploadForgotten(
            "chunk 4/13: HTTP 404 Unknown uploadId".into(),
        ));
        assert!(e.downcast_ref::<UploadForgotten>().is_some());
        assert!(!is_upload_unconfirmed(&e));
    }
}
