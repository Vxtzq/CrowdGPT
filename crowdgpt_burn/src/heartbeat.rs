//! The heartbeat of a round, as client.py's `HeartbeatManager`: every 15 s it tells the
//! coordinator this client is alive and learns whether its round goes on.

use std::sync::{Arc, Mutex};

use serde_json::Value;
use tokio::task::JoinHandle;

use crate::coordinator::{Coordinator, Flag, at_upload_cutoff, secs, shown};

/// What the heartbeat learned and the round's owner decided, under one lock.
#[derive(Default)]
struct Beat {
    task_id: Option<String>,
    /// The coordinator's refusal of this client.
    rejected: Option<String>,
    /// From `close`: a refusal can't change this round any more.
    closed: bool,
    /// From `commit`: the round's delta belongs to the uploader.
    handed_over: bool,
}

pub struct Heartbeat {
    beat: Arc<Mutex<Beat>>,
    /// Set when the round ends for this client: training stops at its next micro-step.
    pub end: Flag,
    shutdown: Flag,
    task: JoinHandle<()>,
}

impl Heartbeat {
    /// Starts beating for `round`; `stop` is the user's stop.
    pub fn start(coordinator: Coordinator, round: Value, stop: &Flag) -> Self {
        let (beat, end, shutdown) = (Arc::default(), stop.child(), stop.child());
        let task = tokio::spawn(run(
            coordinator,
            round,
            Arc::clone(&beat),
            end.clone(),
            shutdown.clone(),
        ));
        Self {
            beat,
            end,
            shutdown,
            task,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Beat> {
        self.beat.lock().expect("no panic holds it")
    }

    /// The task the heartbeat asks about.
    pub fn track(&self, task_id: Option<&Value>) {
        self.lock().task_id = task_id.map(shown);
    }

    pub fn rejected(&self) -> bool {
        self.lock().rejected.is_some()
    }

    /// Before the delta goes to the uploader: whether it may (no refusal so far). From then
    /// on a refusal still ends the client, but not that upload.
    pub fn commit(&self) -> bool {
        let mut beat = self.lock();
        beat.handed_over = beat.rejected.is_none();
        beat.handed_over
    }

    /// Ends the round: lets a check in flight finish for up to 3 s, then returns the refusal
    /// recorded before.
    pub async fn close(mut self) -> Option<String> {
        self.shutdown.set();
        let _ = tokio::time::timeout(secs(3.0), &mut self.task).await;
        self.task.abort();
        let mut beat = self.lock();
        beat.closed = true;
        beat.rejected.clone()
    }
}

async fn run(
    coordinator: Coordinator,
    round: Value,
    beat: Arc<Mutex<Beat>>,
    end: Flag,
    shutdown: Flag,
) {
    let lock = || beat.lock().expect("no panic holds it");
    let end_round = |reason: String| {
        let beat = lock();
        if !beat.closed && !beat.handed_over && !end.is_set() {
            end.set();
            log::info!("{reason}");
        }
    };
    // Records a refusal unless the round is closed; then the next round's wait meets it.
    let reject = |reason: String| {
        let mut beat = lock();
        if !beat.closed {
            beat.rejected = Some(reason);
            end.set();
        }
        !beat.closed
    };
    let refused = |detail: &str| {
        let tail = if lock().handed_over {
            "Stopping; the delta already handed to the uploader is left to finish."
        } else {
            "Stopping without upload."
        };
        log::info!("coordinator refused this client during the round: {detail}. {tail}");
    };

    while !shutdown.is_set() {
        let task_id = lock().task_id.clone();
        // A failed heartbeat skips this beat's checks, as in client.py.
        if let Ok(reply) = coordinator.heartbeat(task_id.as_deref(), &shutdown).await {
            if let Some(task_id) = &task_id
                && reply["task"] == "gone"
            {
                end_round(format!("The coordinator closed task {task_id}."));
            }
            if reply["status"] == "blocked" {
                // Recorded before asking why: until it is, the delta could still go to the uploader.
                let mut detail = "client blocked by the coordinator".to_owned();
                let recorded = reject(format!("coordinator rejected: {detail}"));
                if let Ok(status) = coordinator.round_status().await
                    && status.status == 403
                {
                    let reason = status.detail();
                    if !reason.is_empty()
                        && reject(format!("coordinator rejected: HTTP 403 — {reason}"))
                    {
                        detail = reason;
                    }
                }
                if recorded {
                    refused(&detail);
                }
                return;
            }
            if let Ok(status) = coordinator.round_status().await {
                match status.status.as_u16() {
                    403 => {
                        let detail = status.detail();
                        let detail = if detail.is_empty() {
                            "forbidden".into()
                        } else {
                            detail
                        };
                        if reject(format!("coordinator rejected: HTTP 403 — {detail}")) {
                            refused(&detail);
                        }
                        return;
                    }
                    200 => {
                        let status = status.json();
                        let current = status.get("current_round").unwrap_or(&round);
                        if *current != round {
                            end_round(format!(
                                "The coordinator moved on from round {}.",
                                shown(&round)
                            ));
                        } else if at_upload_cutoff(&status) {
                            end_round(format!(
                                "Round {} reached the 3-minute upload cutoff.",
                                shown(&round)
                            ));
                        }
                    }
                    _ => {}
                }
            }
        }
        shutdown.sleep(secs(15.0)).await;
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use serde_json::json;

    use super::*;
    use crate::fake::{self, Server, block_on};

    /// A coordinator whose heartbeat and round status replies the test changes as it goes.
    struct Scene {
        server: Server,
        beat: Arc<Mutex<fake::Reply>>,
        status: Arc<Mutex<fake::Reply>>,
    }

    fn reply(status: u16, body: serde_json::Value) -> fake::Reply {
        fake::Reply::json(status, body)
    }

    fn copy(reply: &fake::Reply) -> fake::Reply {
        fake::Reply {
            status: reply.status,
            headers: reply.headers.clone(),
            body: reply.body.clone(),
            delay: reply.delay,
        }
    }

    impl Scene {
        fn new() -> Self {
            let beat = Arc::new(Mutex::new(reply(
                200,
                json!({"status": "ok", "task": "active"}),
            )));
            let status = Arc::new(Mutex::new(reply(
                200,
                json!({"current_round": 4, "max_round_hours": 2, "round_elapsed_hours": 1}),
            )));
            let (beats, statuses) = (Arc::clone(&beat), Arc::clone(&status));
            let server = Server::new(move |request| match request.path() {
                "/fl/heartbeat" if request.target.ends_with("taskId=gone%201") => {
                    reply(200, json!({"status": "ok", "task": "gone"}))
                }
                "/fl/heartbeat" => copy(&beats.lock().unwrap()),
                _ => copy(&statuses.lock().unwrap()),
            });
            Self {
                server,
                beat,
                status,
            }
        }

        fn start(&self, stop: &Flag) -> Heartbeat {
            let coordinator = Coordinator::new(&self.server.url, None, "0123456789abcdef").unwrap();
            Heartbeat::start(coordinator, json!(4), stop)
        }

        fn count(&self, path: &str) -> usize {
            self.server
                .requests()
                .iter()
                .filter(|request| request.path() == path)
                .count()
        }
    }

    async fn until(what: &str, done: impl Fn() -> bool) {
        let started = Instant::now();
        while !done() {
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "{what} never happened"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    /// client.py's `HeartbeatManager`: the round ends for a closed task, a new round, or the
    /// upload cutoff; not before the task is known, and not after the hand-over.
    #[test]
    fn rounds_end_like_client() {
        block_on(async {
            let scene = Scene::new();
            let heartbeat = scene.start(&Flag::default());
            until("three beats", || scene.count("/fl/heartbeat") >= 3).await;
            assert!(!heartbeat.end.is_set());
            assert!(scene.server.targets().contains(&"GET /fl/heartbeat".into()));
            heartbeat.track(Some(&json!("gone 1")));
            until("the end", || heartbeat.end.is_set()).await;
            assert!(!heartbeat.rejected());
            assert!(heartbeat.commit());
            assert_eq!(heartbeat.close().await, None);

            let next = reply(200, json!({"current_round": 5}));
            let cutoff = reply(
                200,
                json!({"current_round": 4, "max_round_hours": 2, "round_elapsed_hours": 1.97}),
            );
            for status in [next, cutoff] {
                let scene = Scene::new();
                let heartbeat = scene.start(&Flag::default());
                until("two beats", || scene.count("/fl/round_status") >= 2).await;
                assert!(!heartbeat.end.is_set());
                *scene.status.lock().unwrap() = status;
                until("the end", || heartbeat.end.is_set()).await;
                assert_eq!(heartbeat.close().await, None);
            }

            // Handed over: the delta is the uploader's, a new round changes nothing.
            let scene = Scene::new();
            let heartbeat = scene.start(&Flag::default());
            assert!(heartbeat.commit());
            *scene.status.lock().unwrap() = reply(200, json!({"current_round": 5}));
            let seen = scene.count("/fl/round_status");
            until("two more beats", || {
                scene.count("/fl/round_status") >= seen + 2
            })
            .await;
            assert!(!heartbeat.end.is_set());
            heartbeat.close().await;
        });
    }

    /// A refusal: recorded at once, with the reason round_status gives, and the beating
    /// stops. It blocks the hand-over; after the hand-over it is still recorded.
    #[test]
    fn refusals_are_kept_like_client() {
        block_on(async {
            let scene = Scene::new();
            let heartbeat = scene.start(&Flag::default());
            until("a beat", || scene.count("/fl/round_status") >= 1).await;
            *scene.status.lock().unwrap() =
                reply(403, json!({"detail": "account suspended (u-1)"}));
            *scene.beat.lock().unwrap() = reply(200, json!({"status": "blocked"}));
            until("the refusal", || heartbeat.rejected()).await;
            assert!(heartbeat.end.is_set());
            assert!(!heartbeat.commit());
            let beats = scene.count("/fl/heartbeat");
            tokio::time::sleep(Duration::from_millis(60)).await;
            assert_eq!(scene.count("/fl/heartbeat"), beats);
            assert_eq!(
                heartbeat.close().await.as_deref(),
                Some("coordinator rejected: HTTP 403 — account suspended (u-1)")
            );

            let scene = Scene::new();
            let heartbeat = scene.start(&Flag::default());
            assert!(heartbeat.commit());
            *scene.beat.lock().unwrap() = reply(200, json!({"status": "blocked"}));
            *scene.status.lock().unwrap() = reply(403, json!({}));
            until("the refusal", || heartbeat.rejected()).await;
            assert_eq!(
                heartbeat.close().await.as_deref(),
                Some("coordinator rejected: client blocked by the coordinator")
            );

            let scene = Scene::new();
            let heartbeat = scene.start(&Flag::default());
            *scene.status.lock().unwrap() = reply(403, json!({}));
            until("the refusal", || heartbeat.rejected()).await;
            assert_eq!(
                heartbeat.close().await.as_deref(),
                Some("coordinator rejected: HTTP 403 — forbidden")
            );
        });
    }

    /// The user's stop ends the round and the beating.
    #[test]
    fn stops_end_the_beating() {
        block_on(async {
            let scene = Scene::new();
            let stop = Flag::default();
            let heartbeat = scene.start(&stop);
            until("a beat", || scene.count("/fl/heartbeat") >= 1).await;
            stop.set();
            assert!(heartbeat.end.is_set());
            tokio::time::sleep(Duration::from_millis(40)).await;
            let beats = scene.count("/fl/heartbeat");
            tokio::time::sleep(Duration::from_millis(60)).await;
            assert_eq!(scene.count("/fl/heartbeat"), beats);
            assert_eq!(heartbeat.close().await, None);
        });
    }
}
