//! The C interface the Swift app calls; `include/crowdgpt_core.h` declares it.
//!
//! - `cg_run` trains in the coordinator's rounds until stopped, as `crowdgpt-burn run`
//!   does, and blocks: the app calls it on a thread of its own. Every status change,
//!   training step, download progress, upload verdict and log line reaches the app's
//!   callback as one JSON object.
//! - `cg_stop` and `cg_set_paused` act on that run as the terminal dashboard's keys do.
//! - `cg_login` signs in and returns the session token, which the app keeps in the
//!   Keychain and passes to `cg_run` as `--token`.
//! - `cg_string_free` frees every string this library returns.

use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Once;

use clap::{Args as _, FromArgMatches as _};
use serde_json::{Value, json};

use crate::view::{self, Event};
use crate::{client, coordinator};

/// The app's callback: `context` as given to `cg_run`, and one event as a NUL-terminated
/// JSON object, valid only during the call.
pub type Callback = extern "C" fn(context: *mut c_void, event_json: *const c_char);

/// `cg_run`'s exit code when the run panicked; the others are `client.py --headless`'s:
/// 0 done, 1 failed, 2 no session, 3 no device, 6 a task this client can't train,
/// 7 refused by the coordinator.
const PANICKED: i32 = 101;
/// `cg_run`'s exit code when its arguments don't parse.
const BAD_ARGUMENTS: i32 = 64;

/// `crowdgpt-burn run`'s options, parsed as its subcommand parses them.
fn parse(arguments: Vec<String>) -> Result<client::Args, clap::Error> {
    let command = clap::Command::new("crowdgpt-burn run").no_binary_name(true);
    let mut matches = client::Args::augment_args(command).try_get_matches_from(arguments)?;
    client::Args::from_arg_matches_mut(&mut matches)
}

fn init() {
    static INIT: Once = Once::new();
    INIT.call_once(view::init);
}

/// An event as the JSON the app reads.
fn to_json(event: &Event) -> Value {
    match event {
        Event::Status(status) => json!({"type": "status", "status": status.name()}),
        Event::Paused(paused) => json!({"type": "paused", "paused": paused}),
        Event::Progress { done, total } => {
            json!({"type": "progress", "done": done, "total": total})
        }
        Event::Step(step) => json!({
            "type": "step",
            "step": step.step,
            "steps": step.steps,
            "loss": finite(step.loss),
            "tokensPerSec": finite(step.tokens_per_sec),
            "minutesLeft": finite(step.minutes_left),
            "round": step.round,
        }),
        Event::Submitted { counted } => json!({"type": "submitted", "counted": counted}),
        Event::Log { level, message } => {
            json!({"type": "log", "level": level, "message": message})
        }
    }
}

/// JSON has no NaN or infinity.
fn finite(x: f64) -> Value {
    if x.is_finite() { json!(x) } else { Value::Null }
}

/// Sends `value` to the app's callback.
fn deliver(callback: Callback, context: usize, value: &Value) {
    if let Ok(text) = CString::new(value.to_string()) {
        callback(context as *mut c_void, text.as_ptr());
    }
}

/// The arguments `argv[0..argc]` as strings; `None` if one isn't UTF-8 or is null.
///
/// # Safety
/// `argv` points to `argc` NUL-terminated strings (or is null when `argc` is 0).
unsafe fn arguments(argv: *const *const c_char, argc: usize) -> Option<Vec<String>> {
    if argc == 0 {
        return Some(Vec::new());
    }
    if argv.is_null() {
        return None;
    }
    // SAFETY: the caller's promise.
    let pointers = unsafe { std::slice::from_raw_parts(argv, argc) };
    pointers
        .iter()
        .map(|&pointer| {
            if pointer.is_null() {
                return None;
            }
            // SAFETY: the caller's promise.
            unsafe { CStr::from_ptr(pointer) }
                .to_str()
                .ok()
                .map(str::to_owned)
        })
        .collect()
}

/// Trains in the coordinator's rounds with `crowdgpt-burn run`'s options `argv[0..argc]`
/// (without a program name), e.g. `--token T --device metal --no-tui`, until `cg_stop`,
/// `--rounds`, or the coordinator's refusal. Blocks; returns the exit code.
///
/// # Safety
/// `argv` points to `argc` NUL-terminated strings. `callback`, if not null, may be called
/// from this thread and from the run's own threads until `cg_run` returns; `context` must
/// stay valid until then.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cg_run(
    argv: *const *const c_char,
    argc: usize,
    callback: Option<Callback>,
    context: *mut c_void,
) -> i32 {
    init();
    let context = context as usize;
    let say = |value: Value| {
        if let Some(callback) = callback {
            deliver(callback, context, &value);
        }
    };
    // SAFETY: the caller's promise.
    let Some(arguments) = (unsafe { arguments(argv, argc) }) else {
        say(json!({"type": "log", "level": "ERROR", "message": "cg_run: invalid arguments"}));
        return BAD_ARGUMENTS;
    };
    let args = match parse(arguments) {
        Ok(args) => args,
        Err(error) => {
            say(json!({"type": "log", "level": "ERROR", "message": error.to_string()}));
            return BAD_ARGUMENTS;
        }
    };
    if let Some(callback) = callback {
        view::observe(Some(Box::new(move |event: &Event| {
            deliver(callback, context, &to_json(event));
        })));
    }
    let code = catch_unwind(AssertUnwindSafe(|| client::run_code(&args)));
    view::observe(None);
    match code {
        Ok(code) => i32::from(code),
        Err(panic) => {
            let message = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|text| (*text).to_owned()))
                .unwrap_or_else(|| "panic".into());
            say(json!({"type": "log", "level": "ERROR", "message": format!("The client stopped: {message}")}));
            PANICKED
        }
    }
}

/// Stops the run: training ends at the next safe step, an upload under way gets 15 s
/// more, and `cg_run` returns. Does nothing when no run is going.
#[unsafe(no_mangle)]
pub extern "C" fn cg_stop() {
    client::request_stop();
}

/// Pauses training at the next safe step (`paused` true), or starts it again.
#[unsafe(no_mangle)]
pub extern "C" fn cg_set_paused(paused: bool) {
    client::set_paused(paused);
}

/// Signs in to `server` (null: CrowdGPT's own) as `user`. On success returns true and sets
/// `*token`; on failure returns false and sets `*error`. Free either with `cg_string_free`.
///
/// # Safety
/// `user` and `password` are NUL-terminated strings, `server` one or null; `token` and
/// `error` are valid to write or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cg_login(
    server: *const c_char,
    user: *const c_char,
    password: *const c_char,
    token: *mut *mut c_char,
    error: *mut *mut c_char,
) -> bool {
    init();
    let text = |pointer: *const c_char| -> Option<String> {
        if pointer.is_null() {
            return None;
        }
        // SAFETY: the caller's promise.
        unsafe { CStr::from_ptr(pointer) }
            .to_str()
            .ok()
            .map(str::to_owned)
    };
    let put = |out: *mut *mut c_char, value: String| {
        if !out.is_null() {
            let value = CString::new(value).unwrap_or_default();
            // SAFETY: the caller's promise.
            unsafe { *out = value.into_raw() };
        }
    };
    let server = text(server).unwrap_or_else(|| coordinator::DEFAULT_SERVER.into());
    let (Some(user), Some(password)) = (text(user), text(password)) else {
        put(error, "user and password are required".into());
        return false;
    };
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(failure) => {
            put(error, failure.to_string());
            return false;
        }
    };
    let result = catch_unwind(AssertUnwindSafe(|| {
        runtime.block_on(coordinator::login(&server, &user, &password))
    }));
    match result {
        Ok(Ok(session)) => {
            put(token, session);
            true
        }
        Ok(Err(reason)) => {
            put(error, reason.into());
            false
        }
        Err(_) => {
            put(error, "login failed unexpectedly".into());
            false
        }
    }
}

/// The coordinator `cg_run` and `cg_login` use when given none. Free with `cg_string_free`.
#[unsafe(no_mangle)]
pub extern "C" fn cg_default_server() -> *mut c_char {
    CString::new(coordinator::DEFAULT_SERVER)
        .unwrap_or_default()
        .into_raw()
}

/// Frees a string this library returned. Null is allowed.
///
/// # Safety
/// `text` came from this library and isn't freed yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cg_string_free(text: *mut c_char) {
    if !text.is_null() {
        // SAFETY: the caller's promise: it is one of ours.
        drop(unsafe { CString::from_raw(text) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::{Status, Step};

    #[test]
    fn events_are_json() {
        assert_eq!(
            to_json(&Event::Status(Status::Training)),
            json!({"type": "status", "status": "training"})
        );
        let step = Step {
            step: 3,
            steps: 500,
            loss: f64::NAN,
            tokens_per_sec: 1200.0,
            minutes_left: 41.5,
            round: 7,
        };
        let value = to_json(&Event::Step(step));
        assert_eq!(value["loss"], Value::Null);
        assert_eq!(value["round"], 7);
        assert_eq!(
            to_json(&Event::Log {
                level: "INFO",
                message: "hi \"there\""
            })
            .to_string(),
            r#"{"level":"INFO","message":"hi \"there\"","type":"log"}"#
        );
    }

    #[test]
    fn run_options_parse_without_a_program_name() {
        let words = |list: &[&str]| list.iter().map(|word| word.to_string()).collect();
        let parsed = parse(words(&["--token", "t", "--device", "metal", "--no-tui", "--vram-gb", "10.5"]));
        assert!(parsed.is_ok(), "{:?}", parsed.err());
        assert!(parse(words(&["--anon", "--no-engram", "--device", "metal", "--no-tui"])).is_ok());
        assert!(parse(words(&["--no-such-option"])).is_err());
    }

    extern "C" fn collect(context: *mut c_void, event: *const c_char) {
        // SAFETY: the test passes a Vec<String>, and the event is a C string.
        let events = unsafe { &mut *(context as *mut Vec<String>) };
        events.push(unsafe { CStr::from_ptr(event) }.to_string_lossy().into_owned());
    }

    #[test]
    fn bad_arguments_are_reported() {
        let mut events: Vec<String> = Vec::new();
        let argument = CString::new("--no-such-option").unwrap();
        let argv = [argument.as_ptr()];
        // SAFETY: one valid string; `events` outlives the call.
        let code = unsafe {
            cg_run(
                argv.as_ptr(),
                1,
                Some(collect),
                &mut events as *mut Vec<String> as *mut c_void,
            )
        };
        assert_eq!(code, BAD_ARGUMENTS);
        assert!(events[0].contains("\"level\":\"ERROR\""));
    }

    #[test]
    fn login_needs_a_user() {
        let mut error: *mut c_char = std::ptr::null_mut();
        // SAFETY: nulls are allowed for user and password; `error` is ours to write.
        let ok = unsafe {
            cg_login(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut error,
            )
        };
        assert!(!ok);
        // SAFETY: set by cg_login.
        unsafe { cg_string_free(error) };
    }
}
