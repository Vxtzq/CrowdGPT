//! A task's delta on its way to the coordinator, as client.py uploads it: one upload at a
//! time, in the background while the next task trains, then the file is deleted.

use std::fmt;
use std::fs;
use std::future::Future;
use std::io::SeekFrom;
use std::pin::Pin;
use std::time::{Duration, Instant};

use reqwest::header::{CONTENT_ENCODING, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio::task::JoinHandle;

use crate::coordinator::{Coordinator, Flag, Reply, query, retry_after, secs, shown};
use crate::data::Result;
use crate::heartbeat::Heartbeat;
use crate::task::{Delta, truthy};
use crate::view::{self, Status};
use crate::weights;

const MIB: u64 = 1 << 20;
/// Larger deltas go up in chunks.
const MAX_DIRECT: u64 = 80 * MIB;
const CHUNK: u64 = 64 * MIB;
/// The smallest chunk a 413 halves down to.
const MIN_CHUNK: u64 = 8 * MIB;
const CHUNK_TRIES: u32 = 4;
/// How long a finalize is waited for once its answer got lost, or while the server finishes
/// it in the background: client.py's `FINALIZE_PENDING_WAIT_S` and `SUBMIT_TRANSIENT_BUDGET_S`.
const FINALIZE_WAIT: Duration = Duration::from_secs(900);
/// How often a finalize still running from an attempt that got no answer is checked.
const FINALIZE_POLL: f64 = 30.0;
/// How often the result of a background finalize is asked for.
const STATUS_POLL: f64 = 5.0;

/// The server may have counted the delta, but it never said so.
#[derive(Debug)]
struct Unconfirmed(String);

impl fmt::Display for Unconfirmed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unconfirmed {}

/// Work for after an upload.
pub type Then = Pin<Box<dyn Future<Output = ()> + Send>>;

struct Job {
    task_id: Value,
    handle: JoinHandle<bool>,
}

/// The background upload.
#[derive(Default)]
pub struct Uploader {
    job: Option<Job>,
}

impl Uploader {
    pub fn active(&self) -> bool {
        self.job
            .as_ref()
            .is_some_and(|job| !job.handle.is_finished())
    }

    /// Whether `task_id`'s delta is still uploading: the coordinator hands that task out
    /// again until it lands.
    pub fn uploading(&self, task_id: &Value) -> bool {
        self.active() && self.job.as_ref().is_some_and(|job| job.task_id == *task_id)
    }

    /// Waits for the upload to end, or for `stop`.
    pub async fn wait(&self, stop: &Flag) {
        while self.active() && !stop.is_set() {
            tokio::time::sleep(secs(0.5)).await;
        }
    }

    /// Waits for the upload to end, for at most `limit`.
    pub async fn finish(&mut self, limit: Option<Duration>) {
        if let Some(job) = &mut self.job {
            match limit {
                Some(limit) => drop(tokio::time::timeout(limit, &mut job.handle).await),
                None => drop((&mut job.handle).await),
            }
        }
    }

    /// Starts uploading `delta` once the previous upload ends, then runs `then`. Unless the
    /// coordinator refused this client meanwhile: then the delta is deleted.
    pub async fn hand_over(
        &mut self,
        coordinator: &Coordinator,
        delta: Delta,
        task_id: Value,
        heartbeat: &Heartbeat,
        then: Option<Then>,
    ) {
        let mut told = false;
        while self.active() && !heartbeat.rejected() {
            if !told {
                log::info!(
                    "Previous upload still in progress; this round's delta will upload right after it."
                );
                view::status(Status::Waiting);
                told = true;
            }
            tokio::time::sleep(secs(0.5)).await;
        }
        if !heartbeat.commit() {
            log::info!("Coordinator refused this client; delta discarded, no upload.");
            let _ = fs::remove_file(&delta.path);
            return;
        }
        let coordinator = coordinator.clone();
        let handle = tokio::spawn(async move {
            let accepted = upload(&coordinator, &delta).await;
            if let Some(then) = then {
                tokio::spawn(then);
            }
            accepted
        });
        self.job = Some(Job { task_id, handle });
    }
}

/// Uploads `delta` and deletes it; returns whether the server counted it.
pub async fn upload(coordinator: &Coordinator, delta: &Delta) -> bool {
    log::info!(
        "Uploading {:.1} MB delta to server (in background)...",
        delta.bytes as f64 / MIB as f64
    );
    let accepted = match send(coordinator, delta).await {
        Ok(reply) => report(coordinator, &reply).await,
        Err(error) if error.is::<Unconfirmed>() => {
            log::info!("Upload not confirmed: {error}. It may still have counted.");
            false
        }
        Err(error) => {
            log::info!("Upload failed: {error}");
            false
        }
    };
    let _ = fs::remove_file(&delta.path);
    accepted
}

async fn send(coordinator: &Coordinator, delta: &Delta) -> Result<Reply> {
    if delta.bytes <= MAX_DIRECT {
        for attempt in 0..3 {
            let mut headers = HeaderMap::new();
            headers.insert(
                CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
            headers.insert(CONTENT_ENCODING, HeaderValue::from_static("gzip"));
            let body = tokio::fs::read(&delta.path).await?;
            match coordinator.post("/fl/submit", body, headers).await {
                // Too large, too many or a server hiccup: chunks get through.
                Ok(reply) if matches!(reply.status.as_u16(), 413 | 429 | 500 | 502 | 503 | 504) => {
                    break;
                }
                Ok(reply) => return Ok(reply),
                Err(error) if attempt == 2 => {
                    log::info!("Direct submit failed: {error}; trying chunked upload")
                }
                Err(_) => tokio::time::sleep(secs(f64::from(1 << attempt))).await,
            }
        }
    }
    let mut size = CHUNK;
    loop {
        match chunked(coordinator, delta, size).await {
            Err(Failure::TooLarge) if size > MIN_CHUNK => {
                size = (size / 2).max(MIN_CHUNK);
                log::info!(
                    "Chunk too large. Reducing to {} MB and retrying.",
                    size / MIB
                );
            }
            Err(Failure::TooLarge) => {
                return Err("the server refuses even 8 MB chunks (HTTP 413)".into());
            }
            Err(Failure::Other(error)) => return Err(error),
            Ok(reply) => return Ok(reply),
        }
    }
}

enum Failure {
    /// HTTP 413: a smaller chunk may pass.
    TooLarge,
    Other(Box<dyn std::error::Error + Send + Sync>),
}

impl<E: Into<Box<dyn std::error::Error + Send + Sync>>> From<E> for Failure {
    fn from(error: E) -> Self {
        Self::Other(error.into())
    }
}

/// The upload in chunks of `size`, each with its SHA-256, the file's SHA-256 in the request
/// that opens it; returns the reply that closes it, or the one that refused it.
async fn chunked(
    coordinator: &Coordinator,
    delta: &Delta,
    size: u64,
) -> std::result::Result<Reply, Failure> {
    let total = delta.bytes;
    let chunks = total.div_ceil(size).max(1);
    let path = delta.path.clone();
    let checksum = tokio::task::spawn_blocking(move || weights::sha256(&path)).await;
    let checksum = checksum.map_err(|error| error.to_string())??;
    let Value::Object(mut init) = serde_json::from_str(&delta.header)? else {
        return Err("the delta's header is not a JSON object".into());
    };
    let task_id = init.get("taskId").filter(|id| !id.is_null()).cloned();
    init.extend([
        ("totalBytes".into(), json!(total)),
        ("chunkSize".into(), json!(size)),
        ("chunks".into(), json!(chunks)),
        ("checksum".into(), json!(checksum)),
    ]);
    log::info!(
        "Initializing chunked upload: {chunks} chunks, {:.1} MB total",
        total as f64 / MIB as f64
    );
    let reply = coordinator
        .post_json("/fl/submit/init", &Value::Object(init), 4)
        .await?;
    if reply.status == 413 {
        return Err(Failure::TooLarge);
    }
    if !reply.status.is_success() {
        return Ok(reply);
    }
    let upload_id = match &reply.json()["uploadId"] {
        id if truthy(id) => shown(id),
        _ => return Err("Server did not return uploadId".into()),
    };

    let mut file = tokio::fs::File::open(&delta.path).await?;
    for index in 0..chunks {
        let (start, end) = (index * size, ((index + 1) * size).min(total));
        let mut part = vec![0; (end - start) as usize];
        file.seek(SeekFrom::Start(start)).await?;
        file.read_exact(&mut part).await?;
        let part_sha: String = Sha256::digest(&part)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let mut headers = HeaderMap::new();
        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("application/octet-stream"),
        );
        headers.insert("x-chunk-sha256", HeaderValue::from_str(&part_sha)?);
        let path = format!(
            "/fl/submit/chunk?uploadId={}&index={index}",
            query(&upload_id)
        );
        let mut attempt = 0;
        loop {
            let error = match coordinator.post(&path, part.clone(), headers.clone()).await {
                Ok(reply) if reply.status == 413 => return Err(Failure::TooLarge),
                Ok(reply) if !reply.status.is_client_error() && !reply.status.is_server_error() => {
                    break;
                }
                Ok(reply) if reply.status == 429 => {
                    let wait = retry_after(&reply.headers, 60);
                    log::info!(
                        "Server rate-limited chunk {}/{chunks}; waiting {wait}s",
                        index + 1
                    );
                    tokio::time::sleep(secs(wait.min(3600) as f64)).await;
                    continue;
                }
                Ok(reply) => format!("HTTP {}", reply.status.as_u16()),
                Err(error) => error.to_string(),
            };
            attempt += 1;
            if attempt >= CHUNK_TRIES {
                return Err(format!("chunk {}/{chunks}: {error}", index + 1).into());
            }
            log::info!("Chunk {}/{chunks} retry {attempt}: {error}", index + 1);
            tokio::time::sleep(secs(2_f64.powi(attempt as i32).min(20.0))).await;
        }
        let (done, all) = (end as f64 / MIB as f64, total as f64 / MIB as f64);
        log::info!("  chunk {}/{chunks} ({done:.1}/{all:.1} MB)", index + 1);
    }
    log::info!("Finalizing chunked upload...");
    Ok(finalize(coordinator, &upload_id, task_id.as_ref()).await?)
}

/// Closes the upload as client.py does: the server finishes it in the background and its
/// result is polled. Once an attempt got no answer, the server may still be working on it or
/// may have counted it already: a 409 then means wait, and a 404 leaves it unconfirmed.
async fn finalize(
    coordinator: &Coordinator,
    upload_id: &str,
    task_id: Option<&Value>,
) -> Result<Reply> {
    let mut payload = json!({"uploadId": upload_id, "async": true});
    if let Some(task_id) = task_id {
        payload["taskId"] = task_id.clone();
    }
    let (mut unanswered, mut told) = (0_i32, false);
    let mut deadline = None;
    loop {
        let reply = match coordinator
            .post_json("/fl/submit/finalize", &payload, 1)
            .await
        {
            Ok(reply) => reply,
            Err(error) => {
                unanswered += 1;
                let deadline = *deadline.get_or_insert_with(|| Instant::now() + FINALIZE_WAIT);
                if Instant::now() >= deadline {
                    let error = format!("no answer to finalize for 15 min (last: {error})");
                    return Err(Unconfirmed(error).into());
                }
                log::info!("Finalize retry {unanswered}: {error}");
                tokio::time::sleep(secs(2_f64.powi(unanswered).min(FINALIZE_POLL))).await;
                continue;
            }
        };
        match reply.status.as_u16() {
            202 => return finalized(coordinator, upload_id, task_id).await,
            409 if unanswered > 0 => {
                let deadline = *deadline.get_or_insert_with(|| Instant::now() + FINALIZE_WAIT);
                if Instant::now() >= deadline {
                    let error = "the server was still finalizing it after 15 min";
                    return Err(Unconfirmed(error.into()).into());
                }
                if !told {
                    log::info!(
                        "The server is still finalizing this upload from the attempt that timed out; checking every 30s for up to 15 min"
                    );
                    told = true;
                }
                tokio::time::sleep(secs(FINALIZE_POLL)).await;
            }
            404 if unanswered > 0 => {
                let error = "the coordinator no longer knows this upload: the attempt that timed out most likely finished it, unless the server restarted in between";
                return Err(Unconfirmed(error.into()).into());
            }
            _ => return Ok(reply),
        }
    }
}

/// Polls a background finalize until it ends: its result, or the refusal the server stored.
/// The server already has the whole delta, so no answer in time leaves it unconfirmed.
async fn finalized(
    coordinator: &Coordinator,
    upload_id: &str,
    task_id: Option<&Value>,
) -> Result<Reply> {
    let mut path = format!("/fl/submit/status?uploadId={}", query(upload_id));
    if let Some(task_id) = task_id {
        path += &format!("&taskId={}", query(&shown(task_id)));
    }
    let deadline = Instant::now() + FINALIZE_WAIT;
    let mut told = false;
    loop {
        let timeout = Some(secs(30.0));
        let error = match coordinator
            .get(&path, &HeaderMap::new(), timeout, &Flag::default())
            .await
        {
            Ok(response) => match Reply::read(response).await {
                Ok(reply) if gateway(&reply) => format!("HTTP {}", reply.status.as_u16()),
                Ok(reply) if reply.status == 202 => {
                    if Instant::now() >= deadline {
                        let error = "the server was still finalizing it after 15 min";
                        return Err(Unconfirmed(error.into()).into());
                    }
                    if !told {
                        log::info!(
                            "Server is finishing the upload in the background; waiting for its result..."
                        );
                        told = true;
                    }
                    tokio::time::sleep(secs(STATUS_POLL)).await;
                    continue;
                }
                Ok(reply) => return Ok(reply),
                Err(error) => error.to_string(),
            },
            Err(error) => error.to_string(),
        };
        if Instant::now() >= deadline {
            let error =
                format!("no answer about the background finalize for 15 min (last: {error})");
            return Err(Unconfirmed(error).into());
        }
        log::info!("Finalize poll retry: {error}");
        tokio::time::sleep(secs(STATUS_POLL)).await;
    }
}

/// A 429 or 5xx from the proxy in front of the coordinator. A refusal the coordinator stored
/// for the upload can be a 5xx too, but it always comes as JSON with a "detail".
fn gateway(reply: &Reply) -> bool {
    (reply.status == 429 || reply.status.is_server_error()) && reply.json().get("detail").is_none()
}

/// Logs what the server made of the upload; returns whether it counted it.
async fn report(coordinator: &Coordinator, reply: &Reply) -> bool {
    if reply.status == 200 {
        let answer = reply.json();
        if truthy(&answer["duplicate"]) && answer["reason"] == "already_submitted" {
            // A replay: an earlier attempt landed and was counted, its answer got lost.
            log::info!(
                "Submitted successfully! (server already had this delta; an earlier attempt landed)"
            );
            return true;
        }
        if truthy(&answer["duplicate"]) {
            let reason = answer.get("reason").map_or("duplicate".into(), shown);
            log::info!("Not counted by server ({reason})");
            return false;
        }
        log::info!("Submitted successfully!");
        return true;
    }
    let (code, detail) = (reply.status.as_u16(), reply.detail());
    let or = |default: &'static str| {
        if detail.is_empty() {
            default.to_owned()
        } else {
            detail.clone()
        }
    };
    match code {
        401 if coordinator.session_rejected().await => {
            let detail = format!("{detail}. You stay signed in.");
            log::info!(
                "Round lost — the server refused your session during the upload (HTTP 401): {detail}"
            );
        }
        401 => log::info!(
            "Round lost — upload got HTTP 401 but your session is still valid (proxy hiccup?): {detail}"
        ),
        403 => log::info!(
            "Round lost — coordinator rejected the upload (HTTP 403): {}",
            or("forbidden")
        ),
        426 => log::info!(
            "Round lost — client update required (HTTP 426): {}",
            or("update the client")
        ),
        _ => log::info!("Round lost — submit failed (HTTP {code}): {detail}"),
    }
    false
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use super::*;
    use crate::fake::{self, Server, block_on};

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "crowdgpt-burn-submit-{name}-{}",
            std::process::id()
        ));
        fs::remove_dir_all(&dir).ok();
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn delta(dir: &Path, name: &str, bytes: &[u8]) -> Delta {
        let path = dir.join(name);
        fs::write(&path, bytes).unwrap();
        let header =
            json!({"taskId": "round_4_p1", "loss": 3.5, "deltaCodec": "sparse"}).to_string();
        Delta {
            path,
            bytes: bytes.len() as u64,
            header,
        }
    }

    fn coordinator(server: &Server) -> Coordinator {
        Coordinator::new(&server.url, Some("tok"), "0123456789abcdef").unwrap()
    }

    /// A server that answers each path with its replies in turn, then 200 `{}`.
    fn scripted(replies: Vec<(&'static str, fake::Reply)>) -> Server {
        let replies = Arc::new(Mutex::new(VecDeque::from(replies)));
        Server::new(move |request| {
            let mut replies = replies.lock().unwrap();
            let at = replies.iter().position(|(path, _)| *path == request.path());
            at.and_then(|at| replies.remove(at))
                .map_or_else(|| fake::Reply::json(200, json!({})), |(_, reply)| reply)
        })
    }

    fn sha(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    /// client.py's direct upload: the file as it is, said to be gzip; then deleted.
    #[test]
    fn deltas_upload_directly() {
        let dir = scratch("direct");
        let server = scripted(vec![
            ("/fl/submit", fake::Reply::hang_up()),
            (
                "/fl/submit",
                fake::Reply::json(200, json!({"status": "ok"})),
            ),
            (
                "/fl/submit",
                fake::Reply::json(200, json!({"duplicate": true, "reason": "already counted"})),
            ),
            (
                "/fl/submit",
                fake::Reply::json(403, json!({"detail": "banned"})),
            ),
        ]);
        let first = delta(&dir, "delta-1.gz", b"\x1f\x8b gzip bytes");
        assert!(block_on(upload(&coordinator(&server), &first)));
        assert!(!first.path.exists());
        let requests = server.requests();
        assert_eq!(requests[0].body, requests[1].body);
        let request = &requests[1];
        assert_eq!(request.body, b"\x1f\x8b gzip bytes");
        let headers = [
            "content-type",
            "content-encoding",
            "authorization",
            "x-client-version",
        ]
        .map(|name| request.header(name));
        assert_eq!(
            headers,
            [
                Some("application/octet-stream"),
                Some("gzip"),
                Some("Bearer tok"),
                Some("4.24")
            ]
        );

        for name in ["delta-2.gz", "delta-3.gz"] {
            let refused = delta(&dir, name, b"more");
            assert!(!block_on(upload(&coordinator(&server), &refused)));
            assert!(!refused.path.exists());
        }
        assert_eq!(server.requests().len(), 4);
    }

    /// A 413 on the direct upload moves to chunks; a 413 on a chunk or on the init halves
    /// them; each chunk carries its SHA-256, and the init the file's.
    #[test]
    fn deltas_upload_in_chunks() {
        let dir = scratch("chunks");
        let server = scripted(vec![
            (
                "/fl/submit",
                fake::Reply::json(413, json!({"detail": "Too large; use /fl/submit/init"})),
            ),
            (
                "/fl/submit/init",
                fake::Reply::json(200, json!({"uploadId": "u 1"})),
            ),
            ("/fl/submit/chunk", fake::Reply::json(413, json!({}))),
            ("/fl/submit/init", fake::Reply::json(413, json!({}))),
            (
                "/fl/submit/init",
                fake::Reply::json(200, json!({"uploadId": "u 2"})),
            ),
            ("/fl/submit/chunk", fake::Reply::json(500, json!({}))),
            // Waited out, not counted as failures.
            (
                "/fl/submit/chunk",
                fake::Reply::json(429, json!({})).header("Retry-After", "3"),
            ),
            (
                "/fl/submit/chunk",
                fake::Reply::json(429, json!({})).header("Retry-After", "3"),
            ),
            (
                "/fl/submit/chunk",
                fake::Reply::json(429, json!({})).header("Retry-After", "3"),
            ),
            (
                "/fl/submit/finalize",
                fake::Reply::json(200, json!({"status": "ok"})),
            ),
        ]);
        let bytes = b"0123456789".repeat(3);
        let delta = delta(&dir, "delta-1.gz", &bytes);
        assert!(block_on(upload(&coordinator(&server), &delta)));
        assert!(!delta.path.exists());

        let requests = server.requests();
        let targets: Vec<_> = requests
            .iter()
            .map(|request| request.target.as_str())
            .collect();
        assert_eq!(
            targets,
            [
                "/fl/submit",
                "/fl/submit/init",
                "/fl/submit/chunk?uploadId=u%201&index=0",
                "/fl/submit/init",
                "/fl/submit/init",
                "/fl/submit/chunk?uploadId=u%202&index=0",
                "/fl/submit/chunk?uploadId=u%202&index=0",
                "/fl/submit/chunk?uploadId=u%202&index=0",
                "/fl/submit/chunk?uploadId=u%202&index=0",
                "/fl/submit/chunk?uploadId=u%202&index=0",
                "/fl/submit/finalize",
            ]
        );
        let sizes: Vec<_> = [1, 3, 4]
            .map(|at| requests[at].json()["chunkSize"].clone())
            .into();
        assert_eq!(sizes, [json!(64 * MIB), json!(32 * MIB), json!(16 * MIB)]);
        let init = json!({
            "taskId": "round_4_p1", "loss": 3.5, "deltaCodec": "sparse",
            "totalBytes": 30, "chunkSize": 16 * MIB, "chunks": 1, "checksum": sha(&bytes),
        });
        assert_eq!(requests[4].json(), init);
        for chunk in &requests[5..10] {
            assert_eq!(chunk.body, bytes);
            assert_eq!(chunk.header("x-chunk-sha256"), Some(sha(&bytes).as_str()));
            assert_eq!(
                chunk.header("content-type"),
                Some("application/octet-stream")
            );
        }
        assert_eq!(
            requests[10].json(),
            json!({"uploadId": "u 2", "async": true, "taskId": "round_4_p1"})
        );
    }

    /// The finalize runs in the background and its result is polled; one whose answer got
    /// lost is not a lost round, and the replay of a delta that landed counts.
    #[test]
    fn finalize_waits_for_the_server() {
        let dir = scratch("finalize");
        let server = scripted(vec![
            (
                "/fl/submit/init",
                fake::Reply::json(200, json!({"uploadId": "u"})),
            ),
            (
                "/fl/submit/finalize",
                fake::Reply::json(202, json!({"status": "finalizing"})),
            ),
            (
                "/fl/submit/status",
                fake::Reply::json(202, json!({"status": "finalizing"})),
            ),
            // From the proxy, not the coordinator: asked again.
            ("/fl/submit/status", fake::Reply::json(502, json!({}))),
            (
                "/fl/submit/status",
                fake::Reply::json(200, json!({"status": "ok"})),
            ),
        ]);
        let delta = delta(&dir, "delta-1.gz", b"abcdefghij");
        let Ok(reply) = block_on(chunked(&coordinator(&server), &delta, 64 * MIB)) else {
            panic!("failed")
        };
        assert_eq!(reply.json(), json!({"status": "ok"}));
        let requests = server.requests();
        let targets: Vec<_> = requests
            .iter()
            .map(|request| request.target.as_str())
            .collect();
        assert_eq!(
            targets[2..],
            [
                "/fl/submit/finalize",
                "/fl/submit/status?uploadId=u&taskId=round_4_p1",
                "/fl/submit/status?uploadId=u&taskId=round_4_p1",
                "/fl/submit/status?uploadId=u&taskId=round_4_p1",
            ]
        );

        let lost = scripted(vec![
            (
                "/fl/submit/init",
                fake::Reply::json(200, json!({"uploadId": "u"})),
            ),
            ("/fl/submit/finalize", fake::Reply::hang_up()),
            (
                "/fl/submit/finalize",
                fake::Reply::json(404, json!({"detail": "Unknown uploadId"})),
            ),
        ]);
        let Err(Failure::Other(error)) = block_on(chunked(&coordinator(&lost), &delta, 64 * MIB))
        else {
            panic!("a 404 after a lost answer was taken as the server's answer")
        };
        assert!(error.is::<Unconfirmed>());

        let replayed = scripted(vec![(
            "/fl/submit",
            fake::Reply::json(
                200,
                json!({"duplicate": true, "reason": "already_submitted"}),
            ),
        )]);
        assert!(block_on(upload(&coordinator(&replayed), &delta)));
    }

    /// Chunks cover the file in order; four failures of one end the upload.
    #[test]
    fn chunks_cover_the_file() {
        let dir = scratch("cover");
        let server = scripted(vec![(
            "/fl/submit/init",
            fake::Reply::json(200, json!({"uploadId": "u"})),
        )]);
        let bytes = b"abcdefghij";
        let delta = delta(&dir, "delta-1.gz", bytes);
        let Ok(reply) = block_on(chunked(&coordinator(&server), &delta, 4)) else {
            panic!("failed")
        };
        assert_eq!(reply.status, 200);
        let chunks: Vec<_> = server
            .requests()
            .into_iter()
            .filter(|request| request.path() == "/fl/submit/chunk")
            .collect();
        let parts = [&bytes[..4], &bytes[4..8], &bytes[8..]];
        assert_eq!(chunks.len(), 3);
        for (index, (chunk, part)) in chunks.iter().zip(parts).enumerate() {
            assert!(chunk.target.ends_with(&format!("&index={index}")));
            assert_eq!(chunk.body, part);
            assert_eq!(chunk.header("x-chunk-sha256"), Some(sha(part).as_str()));
        }
        assert_eq!(server.requests()[0].json()["chunks"], 3);

        let failing = Server::new(|request| match request.path() {
            "/fl/submit/init" => fake::Reply::json(200, json!({"uploadId": "u"})),
            _ => fake::Reply::json(502, json!({})),
        });
        assert!(!block_on(upload(&coordinator(&failing), &delta)));
        assert!(!delta.path.exists());
        let tries = failing
            .requests()
            .iter()
            .filter(|request| request.path() == "/fl/submit/chunk")
            .count();
        assert_eq!(tries, 4);
    }

    /// One upload at a time; a refused client's delta is deleted, not uploaded.
    #[test]
    fn uploads_take_turns() {
        let dir = scratch("turns");
        let server = Server::new(|request| {
            let delay = if request.body == b"first" {
                Duration::from_millis(150)
            } else {
                Duration::ZERO
            };
            fake::Reply::json(200, json!({})).delayed(delay)
        });
        block_on(async {
            let coordinator = coordinator(&server);
            let heartbeat = Heartbeat::start(coordinator.clone(), json!(4), &Flag::default());
            let mut uploader = Uploader::default();
            let done = Flag::default();
            let then: Then = Box::pin({
                let done = done.clone();
                async move { done.set() }
            });
            uploader
                .hand_over(
                    &coordinator,
                    delta(&dir, "a.gz", b"first"),
                    json!("t1"),
                    &heartbeat,
                    Some(then),
                )
                .await;
            assert!(uploader.uploading(&json!("t1")) && !uploader.uploading(&json!("t2")));
            let started = Instant::now();
            uploader
                .hand_over(
                    &coordinator,
                    delta(&dir, "b.gz", b"second"),
                    json!("t2"),
                    &heartbeat,
                    None,
                )
                .await;
            assert!(started.elapsed() >= Duration::from_millis(100));
            uploader.finish(None).await;
            assert!(!uploader.active());
            assert!(
                done.sleep(Duration::from_secs(5)).await,
                "the work after the first upload never ran"
            );
            heartbeat.close().await;
        });
        let bodies: Vec<_> = server
            .requests()
            .into_iter()
            .filter(|request| request.path() == "/fl/submit")
            .map(|r| r.body)
            .collect();
        assert_eq!(bodies, [b"first".to_vec(), b"second".to_vec()]);

        let blocked = Server::new(|request| match request.path() {
            "/fl/heartbeat" => fake::Reply::json(200, json!({"status": "blocked"})),
            _ => fake::Reply::json(403, json!({})),
        });
        block_on(async {
            let coordinator = coordinator(&blocked);
            let heartbeat = Heartbeat::start(coordinator.clone(), json!(4), &Flag::default());
            while !heartbeat.rejected() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            let refused = delta(&dir, "c.gz", b"third");
            let path = refused.path.clone();
            let mut uploader = Uploader::default();
            uploader
                .hand_over(&coordinator, refused, json!("t3"), &heartbeat, None)
                .await;
            assert!(!uploader.active() && !path.exists());
            heartbeat.close().await;
        });
        assert!(
            blocked
                .requests()
                .iter()
                .all(|request| request.path() != "/fl/submit")
        );
    }
}
