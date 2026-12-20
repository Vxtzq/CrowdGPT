//! `crowdgpt-burn login` and `register`: a session saved for `run`, as client.py's
//! --login and --register save one for --headless.

use std::io::{self, IsTerminal};
use std::path::Path;
use std::process::ExitCode;

use crate::coordinator::{self, DEFAULT_SERVER};
use crate::state;
use crate::task;

#[derive(clap::Args)]
pub struct LoginArgs {
    /// Coordinator URL
    #[arg(long, default_value = DEFAULT_SERVER)]
    server: String,

    /// Account name
    #[arg(long)]
    user: String,

    /// Password [or env CROWDGPT_PASSWORD]; asked for when missing
    #[arg(long)]
    password: Option<String>,
}

#[derive(clap::Args)]
pub struct RegisterArgs {
    /// Coordinator URL
    #[arg(long, default_value = DEFAULT_SERVER)]
    server: String,

    /// Account name
    #[arg(long)]
    user: String,

    /// Email [or env CROWDGPT_EMAIL]
    #[arg(long)]
    email: Option<String>,

    /// Password [or env CROWDGPT_PASSWORD]; asked for, twice, when missing
    #[arg(long)]
    password: Option<String>,
}

const USAGE: u8 = 2;
const FAILED: u8 = 1;
const CANCELLED: u8 = 130;

fn given(value: Option<&str>, env: &str) -> Option<String> {
    value
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .or_else(|| std::env::var(env).ok())
}

/// The password from --password or CROWDGPT_PASSWORD, or typed on the terminal (twice to
/// `confirm`).
fn password(value: Option<&str>, what: &str, confirm: bool) -> Result<String, u8> {
    if let Some(password) = given(value, "CROWDGPT_PASSWORD") {
        return Ok(password);
    }
    if !io::stdin().is_terminal() {
        eprintln!("{what} needs --password or CROWDGPT_PASSWORD when stdin is not a terminal.");
        return Err(USAGE);
    }
    let cancelled = |_| {
        eprintln!("{what} cancelled.");
        CANCELLED
    };
    let password = rpassword::prompt_password("Password: ").map_err(cancelled)?;
    if confirm && rpassword::prompt_password("Confirm password: ").map_err(cancelled)? != password {
        eprintln!("Passwords do not match.");
        return Err(USAGE);
    }
    Ok(password)
}

fn block_on<T>(future: impl Future<Output = T>) -> T {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime")
        .block_on(future)
}

fn exit(result: Result<(), u8>) -> ExitCode {
    ExitCode::from(result.err().unwrap_or(0))
}

pub fn login(args: &LoginArgs) -> ExitCode {
    exit(try_login(args))
}

fn try_login(args: &LoginArgs) -> Result<(), u8> {
    let user = args.user.trim();
    if user.is_empty() {
        eprintln!("Login needs --user.");
        return Err(USAGE);
    }
    let password = password(args.password.as_deref(), "Login", false)?;
    let dir = task::delta_dir().ok_or_else(no_folder)?;
    log_in(&args.server, user, &password, &dir)
}

fn log_in(server: &str, user: &str, password: &str, dir: &Path) -> Result<(), u8> {
    let token = block_on(coordinator::login(server, user, password)).map_err(|error| {
        // Every reply but a 200 is "invalid_credentials", a 429 or a 5xx too.
        let reason = match error {
            "network" => "cannot reach the coordinator",
            _ => "the coordinator rejected the login",
        };
        eprintln!("Login failed: {reason}.");
        FAILED
    })?;
    state::save_token(dir, server, user, &token).map_err(|error| {
        eprintln!("Logged in, but the session could not be saved: {error}");
        FAILED
    })?;
    println!("Logged in as {user} on {server}. Session saved for `crowdgpt-burn run`.");
    Ok(())
}

pub fn register(args: &RegisterArgs) -> ExitCode {
    exit(try_register(args))
}

fn try_register(args: &RegisterArgs) -> Result<(), u8> {
    let user = args.user.trim();
    if user.is_empty() {
        eprintln!("Registration needs --user.");
        return Err(USAGE);
    }
    let email = given(args.email.as_deref(), "CROWDGPT_EMAIL").unwrap_or_default();
    let email = email.trim();
    if email.is_empty() {
        eprintln!("Registration needs --email (or CROWDGPT_EMAIL).");
        return Err(USAGE);
    }
    if !email.contains('@') {
        eprintln!("Registration email does not look valid.");
        return Err(USAGE);
    }
    let password = password(args.password.as_deref(), "Registration", true)?;
    let dir = task::delta_dir().ok_or_else(no_folder)?;
    sign_up(&args.server, user, email, &password, &dir)
}

fn sign_up(server: &str, user: &str, email: &str, password: &str, dir: &Path) -> Result<(), u8> {
    if password.chars().count() < 6 {
        eprintln!("Password must be at least 6 characters.");
        return Err(USAGE);
    }
    let token = block_on(coordinator::register(server, user, email, password)).map_err(|code| {
        eprintln!("Registration failed: {}.", register_failure(code));
        FAILED
    })?;
    if let Err(error) = state::save_token(dir, server, user, &token) {
        eprintln!("Account created, but the session could not be saved: {error}");
        println!("Registered {user} on {server}. Log in with --user and --password next time.");
        return Ok(());
    }
    println!("Registered {user} on {server}. Session saved for `crowdgpt-burn run`.");
    Ok(())
}

fn register_failure(code: &str) -> &'static str {
    match code {
        "network" => "cannot reach the coordinator",
        "username_taken" => "that username is already taken",
        "email_taken" => "that email is already registered",
        "weak_password" => "the password is too weak (use at least 6 characters)",
        "invalid_input" => "the username, email, or password was rejected",
        "account_conflict" => "that username or email is already registered",
        "rate_limited" => "too many attempts; try again later",
        "server_error" => "the coordinator had a server error",
        _ => "the coordinator rejected the registration",
    }
}

fn no_folder() -> u8 {
    eprintln!("no folder for the client's state");
    FAILED
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use serde_json::json;

    use super::*;
    use crate::fake::{self, Server};

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "crowdgpt-burn-account-{name}-{}",
            std::process::id()
        ));
        fs::remove_dir_all(&dir).ok();
        dir
    }

    fn coordinator() -> Server {
        Server::new(
            |request| match (request.path(), request.json()["password"].as_str()) {
                ("/auth/login", Some("right")) => fake::Reply::json(200, json!({"token": "abc"})),
                ("/auth/login", _) => {
                    fake::Reply::json(401, json!({"detail": "Invalid credentials"}))
                }
                ("/auth/register", _) if request.json()["username"] == "taken" => {
                    fake::Reply::json(400, json!({"detail": "Username taken"}))
                }
                ("/auth/register", _) => {
                    fake::Reply::json(200, json!({"token": "new", "username": "u"}))
                }
                _ => fake::Reply::new(404, ""),
            },
        )
    }

    /// client.py's `run_login` and `run_register`: the session saved for `run`, nothing on
    /// a refusal, and no request for a password the server would refuse.
    #[test]
    fn sessions_are_saved_like_client() {
        let server = coordinator();
        let dir = scratch("saved");
        assert_eq!(log_in(&server.url, "u", "wrong", &dir), Err(FAILED));
        assert!(!dir.join("auth_token.json").exists());
        assert_eq!(log_in(&server.url, "u", "right", &dir), Ok(()));
        assert_eq!(
            state::saved_token(&dir, &server.url).as_deref(),
            Some("abc")
        );

        assert_eq!(
            sign_up(&server.url, "taken", "t@x.org", "secret", &dir),
            Err(FAILED)
        );
        assert_eq!(
            state::saved_token(&dir, &server.url).as_deref(),
            Some("abc")
        );
        let asked = server.requests().len();
        assert_eq!(
            sign_up(&server.url, "u", "u@x.org", "short", &dir),
            Err(USAGE)
        );
        assert_eq!(server.requests().len(), asked);
        assert_eq!(sign_up(&server.url, "u", "u@x.org", "secret", &dir), Ok(()));
        assert_eq!(
            state::saved_token(&dir, &server.url).as_deref(),
            Some("new")
        );
        assert_eq!(
            server.requests().last().unwrap().json(),
            json!({"username": "u", "password": "secret", "email": "u@x.org"})
        );
    }
}
