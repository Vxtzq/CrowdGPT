"""--register and --login from the command line."""

import getpass
import logging
import os
import sys

from crowdgpt.client.transfer import accounts

log = logging.getLogger("client")


_REGISTER_ERRORS = {
    "network": "cannot reach the coordinator",
    "username_taken": "that username is already taken",
    "email_taken": "that email is already registered",
    "weak_password": "the password is too weak (use at least 6 characters)",
    "invalid_input": "the username, email, or password was rejected",
    "account_conflict": "that username or email is already registered",
    "rate_limited": "too many attempts; try again later",
    "server_error": "the coordinator had a server error",
    "register_failed": "the coordinator rejected the registration",
}


def run_register(args):
    username = (args.user or "").strip()
    email = (getattr(args, "email", None) or os.environ.get("CROWDGPT_EMAIL") or "").strip()
    password = args.password or os.environ.get("CROWDGPT_PASSWORD")
    if not username:
        log.error("Registration needs --user.")
        return 2
    if not email:
        log.error("Registration needs --email (or CROWDGPT_EMAIL).")
        return 2
    if "@" not in email:
        log.error("Registration email does not look valid.")
        return 2
    if password is None:
        if not sys.stdin.isatty():
            log.error("Registration needs --password or CROWDGPT_PASSWORD when stdin is not a terminal.")
            return 2
        try:
            password = getpass.getpass("Password: ")
            confirm = getpass.getpass("Confirm password: ")
        except (EOFError, KeyboardInterrupt):
            log.error("Registration cancelled.")
            return 130
        if password != confirm:
            log.error("Passwords do not match.")
            return 2
    if len(password) < 6:
        log.error("Password must be at least 6 characters.")
        return 2
    try:
        token, err = accounts.do_register(args.server, username, email, password)
    except KeyboardInterrupt:
        log.error("Registration cancelled.")
        return 130
    if not token:
        log.error(f"Registration failed: {_REGISTER_ERRORS.get(err, err or 'unknown error')}.")
        return 1
    try:
        accounts._save_auth_token(args.server, username, token, True)
    except Exception as exc:
        log.warning(f"Account created, but the session could not be saved: {exc}")
        print(f"Registered {username} on {args.server}. Log in with --user/--password next time.")
        return 0
    print(f"Registered {username} on {args.server}. Session saved for headless training.")
    return 0


def run_login(args):
    username = (args.user or "").strip()
    password = args.password or os.environ.get("CROWDGPT_PASSWORD")
    if not username:
        log.error("Login needs --user.")
        return 2
    if password is None:
        if not sys.stdin.isatty():
            log.error("Login needs --password or CROWDGPT_PASSWORD when stdin is not a terminal.")
            return 2
        try:
            password = getpass.getpass("Password: ")
        except (EOFError, KeyboardInterrupt):
            log.error("Login cancelled.")
            return 130
    token, err = accounts.do_login(args.server, username, password)
    if not token:
        # do_login reports every non-200 reply as invalid_credentials, including 429 and 5xx.
        reason = "cannot reach the coordinator" if err == "network" else "the coordinator rejected the login"
        log.error(f"Login failed: {reason}.")
        return 1
    try:
        accounts._save_auth_token(args.server, username, token, True)
    except Exception as exc:
        log.error(f"Logged in, but the session could not be saved: {exc}")
        return 1
    print(f"Logged in as {username} on {args.server}. Session saved for headless training.")
    return 0
