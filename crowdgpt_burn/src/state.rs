//! What the client keeps between runs, in its own folder: this install's id, the saved
//! session and the measured training speed, as client.py keeps them in its own.

use std::fs::{self, File};
use std::hash::{BuildHasher, RandomState};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

/// Training runs shorter than this are mostly warm-up: they say nothing about the speed.
const MIN_TRAIN_S: f64 = 120.0;
/// The newest task's weight in the speed estimate.
const EMA: f64 = 0.5;

/// Options to open a file only its owner may read.
fn private() -> fs::OpenOptions {
    let mut options = File::options();
    options.write(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options
}

fn write_new(path: &Path, text: &str) -> io::Result<File> {
    let mut file = private().create_new(true).open(path)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    Ok(file)
}

/// This install's id, which tells the coordinator apart two devices on one account: read
/// from `device_id.json`, or made and saved there. Two processes starting together agree on
/// the one that is saved first.
pub fn device_id(dir: &Path) -> String {
    let path = dir.join("device_id.json");
    let read = || {
        let saved: Value = serde_json::from_slice(&fs::read(&path).ok()?).ok()?;
        saved["id"]
            .as_str()
            .filter(|id| (8..=32).contains(&id.chars().count()))
            .map(str::to_owned)
    };
    if let Some(id) = read() {
        return id;
    }
    // 64 random bits, as client.py's 16 hex digits of a uuid4.
    let id = format!("{:016x}", RandomState::new().hash_one(SystemTime::now()));
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64();
    let text = json!({"id": id, "created": created}).to_string();
    let _ = fs::create_dir_all(dir);
    for _ in 0..3 {
        match write_new(&path, &text) {
            Ok(_) => return id,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                for _ in 0..20 {
                    if let Some(id) = read() {
                        return id;
                    }
                    thread::sleep(Duration::from_millis(50));
                }
                // Unreadable: replace it, or every start would make a new id.
                if fs::remove_file(&path).is_err() {
                    break;
                }
            }
            Err(_) => {
                let _ = fs::remove_file(&path);
                return id;
            }
        }
    }
    id
}

/// Saves the session `run` trains with on `server`.
pub fn save_token(dir: &Path, server: &str, username: &str, token: &str) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let mut file = private()
        .create(true)
        .truncate(true)
        .open(dir.join("auth_token.json"))?;
    // A file from before keeps its mode.
    #[cfg(unix)]
    file.set_permissions(std::os::unix::fs::PermissionsExt::from_mode(0o600))?;
    let session = json!({"token": token, "username": username, "server": server, "remember": true});
    file.write_all(session.to_string().as_bytes())
}

/// The saved session's token, when it is for `server`.
pub fn saved_token(dir: &Path, server: &str) -> Option<String> {
    let saved: Value = serde_json::from_slice(&fs::read(dir.join("auth_token.json")).ok()?).ok()?;
    let saved_server = saved["server"].as_str()?.trim_end_matches('/');
    let token = saved["token"].as_str().filter(|token| !token.is_empty())?;
    (!saved_server.is_empty() && saved_server == server.trim_end_matches('/'))
        .then(|| token.to_owned())
}

/// The saved session's account, whatever its server, as client.py's dashboard names it.
pub fn saved_username(dir: &Path) -> Option<String> {
    let saved: Value = serde_json::from_slice(&fs::read(dir.join("auth_token.json")).ok()?).ok()?;
    saved["username"]
        .as_str()
        .filter(|username| !username.is_empty())
        .map(str::to_owned)
}

/// The training speed measured on this device's tasks, which `X-Client-Tokens-Per-Sec`
/// reports so that the coordinator gives a slow device fewer steps.
pub struct Throughput {
    pub path: PathBuf,
    /// The device: another one's speed must not carry over.
    pub key: String,
}

impl Throughput {
    fn load(&self) -> Value {
        let text = fs::read(&self.path).ok();
        let data: Value = text
            .and_then(|text| serde_json::from_slice(&text).ok())
            .unwrap_or_default();
        if data["devices"].is_object() {
            data
        } else {
            json!({"devices": {}})
        }
    }

    /// Folds a task's tokens per second of training into the estimate and saves it. Returns
    /// the new estimate, `None` for a run too short to tell.
    pub fn record(&self, tokens: u64, seconds: f64) -> Option<f64> {
        if tokens == 0 || !seconds.is_finite() || seconds < MIN_TRAIN_S {
            return None;
        }
        let mut rate = tokens as f64 / seconds;
        let mut data = self.load();
        let device = &mut data["devices"][&self.key];
        if !device.is_object() {
            *device = json!({});
        }
        if let Some(previous) = device["fp32"]["tok_s"]
            .as_f64()
            .filter(|rate| rate.is_finite() && *rate > 0.0)
        {
            rate = EMA * rate + (1.0 - EMA) * previous;
        }
        let rounded: f64 = format!("{rate:.1}").parse().expect("a number");
        let at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        device["fp32"] = json!({"tok_s": rounded, "at": at});
        let saved =
            fs::create_dir_all(self.path.parent().unwrap_or(Path::new("."))).and_then(|()| {
                let name = self.path.file_name().unwrap_or_default().to_string_lossy();
                let temporary = self
                    .path
                    .with_file_name(format!("{name}.{}.tmp", std::process::id()));
                fs::write(&temporary, data.to_string())?;
                fs::rename(&temporary, &self.path)
            });
        if let Err(error) = saved {
            log::info!(
                "[throughput] could not save {}: {error}",
                self.path.display()
            );
        }
        Some(rate)
    }

    /// The device's estimate, the slowest of its precisions, as the coordinator only uses
    /// it to lower a pool's steps.
    pub fn reported(&self) -> Option<f64> {
        let data = self.load();
        let modes = data["devices"][&self.key].as_object()?;
        let rates = modes.values().filter_map(|mode| mode["tok_s"].as_f64());
        rates
            .filter(|rate| rate.is_finite() && *rate > 0.0)
            .min_by(f64::total_cmp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("crowdgpt-burn-state-{name}-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// client.py's `_load_or_create_device_id`: made once, kept, and replaced when unreadable.
    #[test]
    fn device_ids_like_client() {
        let dir = scratch("device");
        let id = device_id(&dir);
        assert!(
            id.len() == 16 && id.chars().all(|c| c.is_ascii_hexdigit()),
            "{id}"
        );
        let saved: Value =
            serde_json::from_slice(&fs::read(dir.join("device_id.json")).unwrap()).unwrap();
        assert!(saved["id"] == id.as_str() && saved["created"].as_f64().unwrap() > 1.7e9);
        assert_eq!(device_id(&dir), id);

        for kept in ["abcdefgh", &"x".repeat(32)] {
            fs::write(dir.join("device_id.json"), json!({"id": kept}).to_string()).unwrap();
            assert_eq!(device_id(&dir), kept);
        }
        for bad in [
            json!({"id": "short"}).to_string(),
            json!({"id": "y".repeat(33)}).to_string(),
            "{".into(),
        ] {
            fs::write(dir.join("device_id.json"), bad).unwrap();
            let id = device_id(&dir);
            assert_eq!(id.len(), 16);
            assert_eq!(device_id(&dir), id);
        }
    }

    #[test]
    fn saved_sessions_are_per_server() {
        let dir = scratch("session");
        assert_eq!(saved_token(&dir, "https://a"), None);
        let session =
            json!({"token": "tok", "username": "u", "server": "https://a/", "remember": true});
        fs::write(dir.join("auth_token.json"), session.to_string()).unwrap();
        assert_eq!(saved_token(&dir, "https://a").as_deref(), Some("tok"));
        assert_eq!(saved_token(&dir, "https://a/").as_deref(), Some("tok"));
        assert_eq!(saved_token(&dir, "https://b"), None);
        fs::write(
            dir.join("auth_token.json"),
            json!({"token": "", "server": "https://a"}).to_string(),
        )
        .unwrap();
        assert_eq!(saved_token(&dir, "https://a"), None);

        save_token(&dir, "https://b/", "u", "tok2").unwrap();
        assert_eq!(saved_token(&dir, "https://b").as_deref(), Some("tok2"));
        let saved: Value =
            serde_json::from_slice(&fs::read(dir.join("auth_token.json")).unwrap()).unwrap();
        assert_eq!(
            saved,
            json!({"token": "tok2", "username": "u", "server": "https://b/", "remember": true})
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(dir.join("auth_token.json"))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600);
        }
    }

    /// Expected from client.py's `_record_throughput` and `_reported_tokens_per_sec`.
    #[test]
    fn throughput_matches_client() {
        let dir = scratch("throughput");
        let throughput = Throughput {
            path: dir.join("throughput.json"),
            key: "BURN-CPU|CPU".into(),
        };
        let records = [
            ((1000, 100.0), None, None),
            ((240_000, 120.0), Some(2000.0), Some(2000.0)),
            ((0, 500.0), None, Some(2000.0)),
            ((1_300_000, 650.0), Some(2000.0), Some(2000.0)),
            ((999, 119.99), None, Some(2000.0)),
            ((123_457, 333.3), Some(1185.2040204020402), Some(1185.2)),
        ];
        for ((tokens, seconds), rate, reported) in records {
            assert_eq!(
                throughput.record(tokens, seconds),
                rate,
                "{tokens} in {seconds}"
            );
            assert_eq!(throughput.reported(), reported);
        }
        let saved: Value = serde_json::from_slice(&fs::read(&throughput.path).unwrap()).unwrap();
        assert_eq!(saved["devices"]["BURN-CPU|CPU"]["fp32"]["tok_s"], 1185.2);

        let other = Throughput {
            path: throughput.path.clone(),
            key: "BURN-VULKAN|GPU".into(),
        };
        assert_eq!(other.reported(), None);
        let mut both = saved.clone();
        both["devices"]["BURN-CPU|CPU"]["bf16"] = json!({"tok_s": 900.5, "at": 1});
        fs::write(&throughput.path, both.to_string()).unwrap();
        assert_eq!(throughput.reported(), Some(900.5));
        fs::write(&throughput.path, "not json").unwrap();
        assert_eq!(throughput.reported(), None);
        assert_eq!(throughput.record(240_000, 120.0), Some(2000.0));
    }
}
