//! Hugging Face weight resolution, content-addressed cache and cache pruning.

use anyhow::{Result, anyhow, bail};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::client::net::Heartbeat;
use crate::client::{
    Client, HF_MODEL_REPO_ID, MAX_CACHED_REVISIONS, MAX_HF_CACHE_GB, STALE_BAK_AGE_SEC,
    STALE_PART_AGE_SEC, ensure_dir, log_info,
};
use crate::http::HttpClient;
use crate::params::{EXPECTED_ENGRAM_NUMEL, EXPECTED_MODEL_NUMEL, FlatSafetensors};
use crate::v17::{V17_MODEL_NUMEL, V17Config, task_is_v17};

fn require_hf_url(url: &str, label: &str) -> Result<()> {
    let mut ok = false;
    if let Some(rest) = url.strip_prefix("https://") {
        let authority = rest.split('/').next().unwrap_or("");
        if !authority.contains('@') {
            let (host, port) = match authority.rsplit_once(':') {
                Some((h, p)) => (h, Some(p)),
                None => (authority, None),
            };
            let port_ok = matches!(port, None | Some("443"));
            if host.eq_ignore_ascii_case("huggingface.co") && port_ok {
                ok = true;
            }
        }
    }
    if !ok {
        bail!(
            "{label}: weight URL is not on https://huggingface.co, refused: {}",
            url.chars().take(120).collect::<String>()
        );
    }
    Ok(())
}

fn hf_head_identity(http: &HttpClient, url: &str) -> (Option<String>, Option<u64>) {
    let r = match http.head_no_redirect(url, Some(Duration::from_secs(15))) {
        Ok(r) => r,
        Err(_) => return (None, None),
    };
    let cid_raw = r
        .header("X-Linked-Etag")
        .or_else(|| r.header("ETag"))
        .unwrap_or("");
    let cleaned: String = cid_raw
        .replace("W/", "")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    let cid = if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.chars().take(64).collect())
    };
    let sz = r.header("X-Linked-Size").or_else(|| {
        if r.status == 200 {
            r.header("content-length")
        } else {
            None
        }
    });
    let size = sz.and_then(|s| s.trim().parse::<u64>().ok());
    (cid, size)
}

fn weight_blob_path(
    state_dir: &Path,
    role: &str,
    cid: Option<&str>,
    size: Option<u64>,
    revision: &str,
) -> PathBuf {
    let key = match cid {
        Some(c) => c.to_string(),
        None => {
            let rev: String = revision
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .collect();
            format!("rev-{}", rev.chars().take(40).collect::<String>())
        }
    };
    state_dir
        .join("hf_weights")
        .join("blobs")
        .join(format!("{role}__{key}__{}.safetensors", size.unwrap_or(0)))
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let out = hasher.finalize();
    Ok(out.iter().map(|b| format!("{b:02x}")).collect())
}

fn touch_now(path: &Path) {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    if let Ok(c) = CString::new(path.as_os_str().as_bytes()) {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let tv = libc::timeval {
            tv_sec: now,
            tv_usec: 0,
        };
        let arr = [tv, tv];
        unsafe {
            libc::utimes(c.as_ptr(), arr.as_ptr());
        }
    }
}

fn download_file(
    http: &HttpClient,
    url: &str,
    dest: &Path,
    expected_size: Option<u64>,
    label: &str,
    hb: Option<&Heartbeat>,
) -> Result<()> {
    if let Some(parent) = dest.parent() {
        ensure_dir(parent)?;
    }
    if let Ok(md) = fs::metadata(dest) {
        let sz = md.len();
        if let Some(exp) = expected_size {
            if sz == exp {
                return Ok(());
            }
        } else if sz > 10_000_000 {
            return Ok(());
        }
        let _ = fs::remove_file(dest);
    }
    let part = PathBuf::from(format!("{}.part", dest.display()));
    let mut last_err = String::new();
    for attempt in 0..3 {
        if hb.map(|h| h.should_stop()).unwrap_or(false) {
            bail!("Stop requested");
        }
        let mut done = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if let Some(exp) = expected_size {
            if done > exp {
                let _ = fs::remove_file(&part);
                done = 0;
            }
            if done == exp {
                fs::rename(&part, dest)?;
                return Ok(());
            }
        }
        match try_download(http, url, &part, done, expected_size, hb) {
            Ok(()) => {
                if let Some(exp) = expected_size {
                    let got = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
                    if got != exp {
                        last_err = format!("Size mismatch for {label}: got {got}, expected {exp}");
                    } else {
                        fs::rename(&part, dest)?;
                        return Ok(());
                    }
                } else {
                    fs::rename(&part, dest)?;
                    return Ok(());
                }
            }
            Err(e) => {
                let msg = e.to_string();
                if msg.contains("Stop requested") {
                    return Err(e);
                }
                last_err = msg;
            }
        }
        if attempt < 2 {
            log_info(&format!(
                "Download retry {} for {label}: {last_err}",
                attempt + 1
            ));
            std::thread::sleep(Duration::from_secs(5 * (attempt as u64 + 1)));
        }
    }
    bail!("Failed to download {label}: {last_err}")
}

fn try_download(
    http: &HttpClient,
    url: &str,
    part: &Path,
    mut done: u64,
    expected_size: Option<u64>,
    hb: Option<&Heartbeat>,
) -> Result<()> {
    let mut req = http.agent().get(url);
    if done > 0 {
        req = req.set("Range", &format!("bytes={done}-"));
    }
    let resp = match req.call() {
        Ok(r) => r,
        Err(ureq::Error::Status(416, _r)) => {
            if let Some(exp) = expected_size
                && done >= exp
            {
                return Ok(());
            }
            let _ = fs::remove_file(part);
            return Err(anyhow!("HTTP 416 unsatisfiable range"));
        }
        Err(ureq::Error::Status(code, _)) => return Err(anyhow!("HTTP {code}")),
        Err(ureq::Error::Transport(t)) => return Err(anyhow!("transport error: {t}")),
    };
    let status = resp.status();
    if status != 200 && status != 206 {
        return Err(anyhow!("HTTP {status}"));
    }
    let append = status == 206 && done > 0;
    if !append {
        done = 0;
    }
    let mut file = if append {
        OpenOptions::new().append(true).open(part)?
    } else {
        OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(part)?
    };
    let mut reader = resp.into_reader();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        if hb.is_some_and(|h| h.should_stop()) || crate::client::host::stop_requested() {
            let _ = file.flush();
            bail!("Stop requested");
        }
        let n = reader
            .read(&mut buf)
            .map_err(|e| anyhow!("stream read: {e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        done += n as u64;
    }
    file.flush()?;
    if let Some(exp) = expected_size
        && done != exp
    {
        return Err(anyhow!("Size mismatch: got {done}, expected {exp}"));
    }
    Ok(())
}

fn info_size(info: &Value) -> Option<u64> {
    info.get("size").and_then(|v| {
        v.as_u64()
            .or_else(|| v.as_f64().map(|f| f as u64))
            .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
    })
}

struct Job {
    role: &'static str,
    url: String,
    path: PathBuf,
    size: Option<u64>,
    label: &'static str,
    cached: bool,
    cid: Option<String>,
    sha: Option<String>,
}

pub fn fetch_weights_from_hf(
    client: &Client,
    md: &Value,
    hb: Option<&Heartbeat>,
) -> Result<(FlatSafetensors, Option<FlatSafetensors>)> {
    let wcfg = md
        .get("weights")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    if wcfg.get("source").and_then(|v| v.as_str()) != Some("huggingface") {
        bail!("Task metadata does not advertise Hugging Face weights.");
    }
    let is_v17 = task_is_v17(md);
    let repo = wcfg
        .get("repo")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            if is_v17 {
                "CrowdGPT/Crowd-v1.7".to_string()
            } else {
                HF_MODEL_REPO_ID.to_string()
            }
        });
    let cfg = V17Config::from_meta(md);
    let expected_model = md
        .get("modelSize")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(if is_v17 {
            V17_MODEL_NUMEL
        } else {
            EXPECTED_MODEL_NUMEL
        });
    let expected_engram = md
        .get("engramParams")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(if is_v17 {
            cfg.engram_numel()
        } else {
            EXPECTED_ENGRAM_NUMEL
        });
    let revision = wcfg
        .get("revision")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("main");
    let files = wcfg
        .get("files")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let model_info = files
        .get("model")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let engram_info = files
        .get("engram")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let model_url = model_info
        .get("url")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            format!("https://huggingface.co/{repo}/resolve/{revision}/model_bf16.safetensors")
        });
    let engram_url = engram_info
        .get("url")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            format!("https://huggingface.co/{repo}/resolve/{revision}/engram_bf16.safetensors")
        });
    require_hf_url(&model_url, "model_bf16.safetensors")?;
    if client.engram_active {
        require_hf_url(&engram_url, "engram_bf16.safetensors")?;
    }
    let sha_of = |info: &Value| -> Option<String> {
        info.get("sha256")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
    };
    let mut jobs: Vec<Job> = Vec::new();
    let specs: [(&'static str, &str, &Value, &'static str, bool); 2] = [
        (
            "model",
            &model_url,
            &model_info,
            "model_bf16.safetensors",
            true,
        ),
        (
            "engram",
            &engram_url,
            &engram_info,
            "engram_bf16.safetensors",
            client.engram_active,
        ),
    ];
    for (role, url, info, label, active) in specs {
        if !active {
            continue;
        }
        let (cid, hsize) = hf_head_identity(&client.http, url);
        let mut size = info_size(info).or(hsize);
        if size.is_none()
            && let Ok(r) = client.http.head(url, &[], Some(Duration::from_secs(30)))
            && let Some(cl) = r
                .header("content-length")
                .and_then(|v| v.trim().parse::<u64>().ok())
            && cl > 0
        {
            size = Some(cl);
        }
        let path = weight_blob_path(&client.state_dir, role, cid.as_deref(), size, revision);
        let cached = match fs::metadata(&path) {
            Ok(md) => match size {
                Some(exp) => md.len() == exp,
                None => md.len() > 10_000_000,
            },
            Err(_) => false,
        };
        jobs.push(Job {
            role,
            url: url.to_string(),
            path,
            size,
            label,
            cached,
            cid,
            sha: sha_of(info),
        });
    }
    let need: Vec<usize> = jobs
        .iter()
        .enumerate()
        .filter(|(_, j)| !j.cached)
        .map(|(i, _)| i)
        .collect();
    if !need.is_empty() {
        let names: Vec<&str> = need.iter().map(|&i| jobs[i].label).collect();
        log_info(&format!(
            "Downloading {} from Hugging Face...",
            names.join(", ")
        ));
        for &i in &need {
            let (url, path, size, label, sha) = (
                jobs[i].url.clone(),
                jobs[i].path.clone(),
                jobs[i].size,
                jobs[i].label,
                jobs[i].sha.clone(),
            );
            download_file(&client.http, &url, &path, size, label, hb)?;
            if let Some(want) = sha {
                let got = sha256_file(&path)?;
                if got != want {
                    let _ = fs::remove_file(&path);
                    bail!("{label} SHA-256 mismatch: expected {want}, got {got}");
                }
            }
        }
    }
    let hits = jobs.iter().filter(|j| j.cached).count();
    log_info(&format!(
        "Weight cache: {}/{} hit ({}%)",
        hits,
        jobs.len().max(1),
        100 * hits / jobs.len().max(1)
    ));
    for j in &jobs {
        if j.cached {
            let id = j
                .cid
                .as_deref()
                .map(|c| c.chars().take(10).collect::<String>())
                .unwrap_or_else(|| format!("rev {revision}"));
            log_info(&format!(
                "{} unchanged on Hugging Face ({id}…): using cached copy, no download",
                j.label
            ));
        }
        touch_now(&j.path);
    }
    let model_path = jobs
        .iter()
        .find(|j| j.role == "model")
        .map(|j| j.path.clone())
        .ok_or_else(|| anyhow!("missing model job"))?;
    let iw = FlatSafetensors::open(&model_path, expected_model)?;
    let ie = if client.engram_active {
        let engram_path = jobs
            .iter()
            .find(|j| j.role == "engram")
            .map(|j| j.path.clone())
            .ok_or_else(|| anyhow!("missing engram job"))?;
        Some(FlatSafetensors::open(&engram_path, expected_engram)?)
    } else {
        None
    };
    prune_hf_cache(&client.state_dir);
    Ok((iw, ie))
}

fn dir_size(p: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(rd) = fs::read_dir(p) {
        for e in rd.flatten() {
            if let Ok(m) = e.metadata() {
                if m.is_dir() {
                    total += dir_size(&e.path());
                } else {
                    total += m.len();
                }
            }
        }
    }
    total
}

fn mtime(path: &Path) -> SystemTime {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .unwrap_or(UNIX_EPOCH)
}

/// Remove `<blob>.lock` files (left by the Python client's `filelock`) whose
/// blob is gone. A lock is removed only while we hold it ourselves, so one
/// that another process holds is never touched.
fn prune_orphan_locks(blobs: &Path) {
    use std::os::fd::AsRawFd;
    let Ok(rd) = fs::read_dir(blobs) else { return };
    let mut removed = 0usize;
    for e in rd.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        let Some(blob) = name.strip_suffix(".lock") else {
            continue;
        };
        if !blob.ends_with(".safetensors") || blobs.join(blob).exists() {
            continue;
        }
        let part = blobs.join(format!("{blob}.part"));
        if part.exists() {
            continue;
        }
        let Ok(f) = File::open(&p) else { continue };
        let fd = f.as_raw_fd();
        if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            continue;
        }
        if fs::remove_file(&p).is_ok() {
            removed += 1;
        }
        unsafe { libc::flock(fd, libc::LOCK_UN) };
    }
    if removed > 0 {
        log_info(&format!(
            "[cache] removed {removed} stale weight lock files"
        ));
    }
}

pub fn prune_hf_cache(state_dir: &Path) {
    let hf_root = state_dir.join("hf_weights");
    if hf_root.is_dir() {
        if let Ok(rd) = fs::read_dir(&hf_root) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() && e.file_name() != "blobs" {
                    let sz = dir_size(&p);
                    let _ = fs::remove_dir_all(&p);
                    log_info(&format!(
                        "[cache] removed legacy revision folder {} ({:.0} MB)",
                        e.file_name().to_string_lossy(),
                        sz as f64 / 1024.0 / 1024.0
                    ));
                }
            }
        }
        let blobs = hf_root.join("blobs");
        if blobs.is_dir() {
            use std::collections::BTreeMap;
            let mut groups: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
            if let Ok(rd) = fs::read_dir(&blobs) {
                for e in rd.flatten() {
                    let p = e.path();
                    let name = e.file_name().to_string_lossy().to_string();
                    if name.ends_with(".safetensors") {
                        let role = name.split("__").next().unwrap_or("").to_string();
                        groups.entry(role).or_default().push(p);
                    }
                }
            }
            for (role, mut fs_paths) in groups {
                fs_paths.sort_by_key(|p| mtime(p));
                fs_paths.reverse();
                for f in fs_paths.into_iter().skip(MAX_CACHED_REVISIONS) {
                    let sz = fs::metadata(&f).map(|m| m.len()).unwrap_or(0);
                    if fs::remove_file(&f).is_ok() {
                        log_info(&format!(
                            "[cache] pruned old {role} weights ({:.0} MB)",
                            sz as f64 / 1024.0 / 1024.0
                        ));
                    }
                }
            }
            let mut files: Vec<PathBuf> = fs::read_dir(&blobs)
                .map(|rd| {
                    rd.flatten()
                        .map(|e| e.path())
                        .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false))
                        .collect()
                })
                .unwrap_or_default();
            files.sort_by_key(|p| mtime(p));
            let mut total: u64 = files
                .iter()
                .filter_map(|p| fs::metadata(p).ok().map(|m| m.len()))
                .sum();
            let cap = (MAX_HF_CACHE_GB * 1024.0 * 1024.0 * 1024.0) as u64;
            while total > cap && files.len() > 1 {
                let victim = files.remove(0);
                let sz = fs::metadata(&victim).map(|m| m.len()).unwrap_or(0);
                if fs::remove_file(&victim).is_ok() {
                    total = total.saturating_sub(sz);
                    log_info(&format!(
                        "[cache] pruned {} for size cap ({:.0} MB)",
                        victim.file_name().unwrap_or_default().to_string_lossy(),
                        sz as f64 / 1024.0 / 1024.0
                    ));
                }
            }
        }
        prune_orphan_locks(&blobs);
        if fs::read_dir(&hf_root)
            .map(|mut it| it.next().is_none())
            .unwrap_or(false)
        {
            let _ = fs::remove_dir(&hf_root);
        }
    }
    let now = SystemTime::now();
    let older = |p: &Path, secs: u64| -> bool {
        now.duration_since(mtime(p))
            .map(|d| d.as_secs() > secs)
            .unwrap_or(false)
    };
    fn walk_parts(dir: &Path, now: SystemTime, out: &mut Vec<PathBuf>) {
        if let Ok(rd) = fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk_parts(&p, now, out);
                } else if p.extension().map(|x| x == "part").unwrap_or(false) {
                    let old = fs::metadata(&p)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|t| now.duration_since(t).ok())
                        .map(|d| d.as_secs() > STALE_PART_AGE_SEC)
                        .unwrap_or(false);
                    if old {
                        out.push(p);
                    }
                }
            }
        }
    }
    let mut stale_parts = Vec::new();
    walk_parts(state_dir, now, &mut stale_parts);
    for p in stale_parts {
        if fs::remove_file(&p).is_ok() {
            log_info(&format!(
                "[cache] removed stale {}",
                p.file_name().unwrap_or_default().to_string_lossy()
            ));
        }
    }
    if let Ok(rd) = fs::read_dir(state_dir) {
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with("delta-") && name.ends_with(".gz") && older(&p, STALE_PART_AGE_SEC)
            {
                let _ = fs::remove_file(&p);
            }
            if (name.ends_with(".bak") || name.ends_with(".new")) && older(&p, STALE_BAK_AGE_SEC) {
                let _ = fs::remove_file(&p);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;

    #[test]
    fn orphan_locks_are_removed_only_when_free() {
        let dir = std::env::temp_dir().join(format!("crowdgpt-locks-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let touch = |n: &str| File::create(dir.join(n)).unwrap();
        touch("model__a__1.safetensors");
        touch("model__a__1.safetensors.lock");
        touch("model__b__1.safetensors.lock");
        touch("engram__c__1.safetensors.lock");
        touch("other.lock");
        let held = File::open(dir.join("engram__c__1.safetensors.lock")).unwrap();
        assert_eq!(unsafe { libc::flock(held.as_raw_fd(), libc::LOCK_EX) }, 0);

        prune_orphan_locks(&dir);

        assert!(
            dir.join("model__a__1.safetensors.lock").exists(),
            "blob present"
        );
        assert!(
            !dir.join("model__b__1.safetensors.lock").exists(),
            "orphan, free"
        );
        assert!(
            dir.join("engram__c__1.safetensors.lock").exists(),
            "held by another fd"
        );
        assert!(dir.join("other.lock").exists(), "not a weight lock");
        drop(held);
        let _ = fs::remove_dir_all(&dir);
    }
}
