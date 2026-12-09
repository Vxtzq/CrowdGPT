"""Command line: argument parsing, headless / web / GUI runners, register, login and main()."""
import argparse, ctypes, getpass, json, logging, os, signal, sys, threading, time, webbrowser

from ..core import launcher, errors, config, storage, filelog
from ..model import tokenizer
from ..device import hardware, placement, backend_setup
from ..transfer import network, upload
from . import update_policy, webpage, doctor, jsapi, tui, gui
from ..training import rounds

log = logging.getLogger("client")


def _import_crowd_web():
    """Import the web UI module on demand: the updater ships only client.py and client.html."""
    try:
        from . import web as crowd_web
    except ImportError as err:
        raise RuntimeError("the web UI module crowdgpt/client/app/web.py is missing: reinstall or update CrowdGPT") from err
    return crowd_web


def parse_args():
    p = argparse.ArgumentParser(prog="client.py", description="CrowdGPT client. Runs GUI by default; use --headless for SSH/servers.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--headless", action="store_true", help="no window; train in the terminal")
    p.add_argument("--register", action="store_true", help="create an account, save the session, and exit")
    p.add_argument("--login", action="store_true", help="log in with --user, save the session, and exit")
    p.add_argument("--server", default=config.DEFAULT_SERVER, help="coordinator URL")
    p.add_argument("--user", default=None, help="username")
    p.add_argument("--email", default=None, help="email for --register (or env CROWDGPT_EMAIL)")
    p.add_argument("--password", default=None, help="password (or env CROWDGPT_PASSWORD)")
    p.add_argument("--token", default=None, help="auth token (or env CROWDGPT_TOKEN)")
    p.add_argument("--anon", action="store_true", help="train without an account")
    p.add_argument("--backend", default=None, choices=["auto", "cpu", "cuda", "rocm", "mps", "xpu", "directml"])
    p.add_argument("--vram-gb", type=float, default=0.0)
    p.add_argument("--gpu", type=int, metavar="N", default=os.environ.get("CROWDGPT_GPU", "").strip() or None,
                   help="train on GPU N only (CUDA/ROCm/XPU index) as a device of its own, so one install can run "
                        "one process per GPU (or env CROWDGPT_GPU)")
    p.add_argument("--gpus", default=os.environ.get("CROWDGPT_GPUS", "").strip() or None, metavar="SPEC",
                   help="train across multiple local GPUs in ONE pool slot via micro-batch parallelism "
                        "(e.g. '0,1' or 'all', or env CROWDGPT_GPUS)")
    p.add_argument("--rounds", type=int, default=0)
    p.add_argument("--no-tokenizer", action="store_true")
    p.add_argument("--no-update", action="store_true")
    p.add_argument("--no-engram", action="store_true")
    p.add_argument("--paradigm", default=os.environ.get("CROWDGPT_PARADIGM", ""),
                   choices=("", "backprop", "solo", "relora", "dust", "mosaic"),
                   help="v2 training paradigm (default backprop; per-paradigm knobs are env vars)")
    p.add_argument("--diloco-inner", type=int,
                   default=int(os.environ.get("CROWDGPT_DILOCO_INNER", "0") or 0),
                   help="DiLoCo inner steps per outer round (0 = sync every round, v1 behaviour)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--tui", action="store_true", help="force the full-screen terminal dashboard in headless mode")
    p.add_argument("--no-tui", action="store_true", help="use plain log lines instead of the dashboard")
    p.add_argument("--doctor", action="store_true", help="run read-only environment diagnostics and exit")
    p.add_argument("--json", action="store_true", help="with --doctor, print the report as JSON")
    p.add_argument("--web", action="store_true", help="serve the client UI over HTTP")
    p.add_argument("--no-browser", action="store_true", help="with --web on a desktop, don't open the browser")
    p.add_argument("--web-autostart", action=argparse.BooleanOptionalAction, default=None,
                   help="with --web, start training after login (or env CROWDGPT_WEB_AUTOSTART; default on with --headless)")
    p.add_argument("--web-host", default=None, help="web UI bind address (or env CROWDGPT_WEB_HOST; default 127.0.0.1)")
    p.add_argument("--web-port", type=int, default=None, help="web UI port (or env CROWDGPT_WEB_PORT; default 8765)")
    p.add_argument("--web-auth", default=None, help="web UI auth mode: auto, token or none (or env CROWDGPT_WEB_AUTH; default auto)")
    p.add_argument("--web-token", default=None, help="fixed web UI token, 16+ characters (or env CROWDGPT_WEB_TOKEN)")
    p.add_argument("--version", action="version", version=f"crowdgpt-client {launcher.CLIENT_VERSION}")
    args = p.parse_args()
    if getattr(args, "paradigm", ""): os.environ["CROWDGPT_PARADIGM"] = str(args.paradigm)
    os.environ["CROWDGPT_DILOCO_INNER"] = str(int(getattr(args, "diloco_inner", 0) or 0))
    if args.json and not args.doctor:
        p.error("--json requires --doctor")
    if args.gpu is not None and args.gpus is not None:
        p.error("--gpu and --gpus cannot be combined")
    if args.gpu is not None:
        if args.gpu < 0: p.error("--gpu must be 0 or more")
        if not (args.headless or args.web or args.doctor or args.register or args.login):
            p.error("--gpu (or CROWDGPT_GPU) needs --headless or --web; the window has its own GPU selector")
        if args.backend in ("cpu", "mps", "directml"): p.error(f"--gpu picks a CUDA, ROCm or XPU device, not --backend {args.backend}")
        # One web UI per worker: without --web-port or CROWDGPT_WEB_PORT, GPU N listens on 8765 + N.
        if args.web and args.web_port is None and not os.environ.get("CROWDGPT_WEB_PORT", "").strip(): args.web_port = 8765 + args.gpu
    if args.gpus is not None:
        try:
            hardware._parse_gpus_spec(args.gpus)
        except ValueError as err:
            p.error(str(err))
        if not (args.headless or args.web or args.doctor or args.register or args.login):
            p.error("--gpus (or CROWDGPT_GPUS) needs --headless or --web")
        if args.backend in ("cpu", "mps", "directml"):
            p.error(f"--gpus picks CUDA, ROCm or XPU devices, not --backend {args.backend}")
    return args

def _headless_emit(verbose=False):
    _last = {"prog": 0.0, "last_stats": 0.0}
    def emit(ev, data):
        if ev == 'log': log.info(str(data))
        elif ev == 'status': log.info(f"[status] {data}")
        elif ev == 'stats':
            now = time.time()
            if now - _last["last_stats"] < 10.0: return
            _last["last_stats"] = now
            log.info(f"[train] step {data.get('step')}/{data.get('target')} loss={data.get('loss', 0):.4f} tps={data.get('tps', 0):.0f} left={data.get('time_left', 0):.0f}m")
        elif ev == 'cal_stats': log.info(f"[cal] step {data.get('step')}/{data.get('total')} loss={data.get('loss', 0):.4f}")
        elif ev == 'model_preview':
            for c in data.get('cards', []): log.info(f"[preview] {str(c.get('context', ''))[-40:]!r} → pred={c.get('pred')!r} target={c.get('target')!r} {'✓' if c.get('match') else '✗'}")
        elif ev == 'overlay_progress':
            now = time.time()
            if now - _last["prog"] < 5.0: return
            _last["prog"] = now
            done = data.get('done', 0) / (1024 * 1024); total = data.get('total', 0) / (1024 * 1024)
            pct = 100.0 * done / total if total > 0 else 0.0
            log.info(f"[progress] {pct:.1f}% ({done:.0f}/{total:.0f} MB)")
        elif verbose: log.debug(f"[{ev}] {data}")
    return emit

def _install_stop_signal_handlers(stop_event, on_stop=None):
    """First SIGINT/SIGTERM requests a graceful stop; a second one hard-exits.

    No logging from the handler: logging can block on locks held by the thread
    the signal interrupted, which is exactly how the old handler ended up
    ignoring repeated Ctrl-C presses.
    """
    seen = []
    def _on_signal(signum, frame):
        if seen:
            try: signal.signal(signum, signal.SIG_DFL)
            except (ValueError, OSError): pass
            os._exit(130)
        seen.append(signum)
        if on_stop is not None:
            try: on_stop()
            except Exception: pass
        stop_event.set()
    for sig_name in ("SIGINT", "SIGTERM"):
        s = getattr(signal, sig_name, None)
        if s is not None:
            try: signal.signal(s, _on_signal)
            except (ValueError, OSError): pass
    return _on_signal

def run_headless(args):
    dashboard = None
    if tui._tui_enabled(args):
        try:
            username = args.user
            if not username and storage.AUTH_TOKEN_FILE.exists():
                try:
                    username = json.loads(storage.AUTH_TOKEN_FILE.read_text()).get("username")
                except Exception:
                    username = None  # corrupt token file; normal auth handling will decide
            dashboard = tui.TerminalDashboard()
            if getattr(getattr(dashboard, "console", None), "legacy_windows", False) and not getattr(args, "tui", False):
                log.warning("Legacy Windows console detected; using plain logs. Use Windows Terminal or enable VT processing for the dashboard.")
                dashboard = None
            if dashboard is not None:
                dashboard.update_context(username=username or "saved session", server=args.server)
                dashboard.start()
        except Exception as exc:
            log.warning(f"Terminal dashboard unavailable ({exc}); using plain logs.")
            dashboard = None
    if dashboard is None:
        return _run_headless(args, _headless_emit(verbose=args.debug))

    root = logging.getLogger()
    old_handlers = root.handlers[:]
    old_level = root.level
    root.handlers = [tui._DashboardLogHandler(dashboard), *[h for h in old_handlers if isinstance(h, filelog._ClientFileLog)]]
    root.setLevel(logging.DEBUG if args.debug else old_level)
    control = tui.HeadlessRunControl(dashboard)
    rc = 1
    try:
        if not dashboard.bind_controls(control.toggle, control.request_quit):
            log.info("Keyboard controls unavailable; use Ctrl+C to quit.")
        rc = _run_headless(args, dashboard.emit, dashboard, control)
        return rc
    finally:
        root.handlers = old_handlers
        root.setLevel(old_level)
        dashboard.stop()
        if rc:
            log.error(tui._HEADLESS_EXIT_MESSAGES.get(rc, f"Headless run failed (exit {rc})."))

def _run_headless(args, emit, dashboard=None, control=None):
    control = control or tui.HeadlessRunControl(dashboard)
    password = args.password or os.environ.get("CROWDGPT_PASSWORD"); token = args.token or os.environ.get("CROWDGPT_TOKEN")
    if args.anon: auth_token = None
    elif token: auth_token = token
    elif args.user and password:
        auth_token, err = network.do_login(args.server, args.user, password)
        if not auth_token: log.error(f"[auth] login failed: {err}"); return 2
    elif args.user:
        log.error("[auth] --user requires --password or CROWDGPT_PASSWORD.")
        return 2
    else:
        auth_token = None
        try:
            if storage.AUTH_TOKEN_FILE.exists():
                saved = json.loads(storage.AUTH_TOKEN_FILE.read_text())
                saved_server = (saved.get("server") or "").rstrip("/")
                if saved_server and saved_server == args.server.rstrip("/"):
                    auth_token = saved.get("token")
        except Exception: pass
        if not auth_token:
            log.error("[auth] no saved session for this server; run --login, --register or pass --user/--password.")
            return 2

    selected = args.backend if args.backend and args.backend != "auto" else None
    if selected is None and storage._GPU_PIN is None:   # a --gpu worker ignores the window's saved backend: it trains on its GPU
        bf = storage.CHECKPOINT_DIR / "selected_backend.json"
        try:
            if bf.exists():
                saved = json.loads(bf.read_text()).get("backend")
                if saved and hardware.get_available_backends().get(saved, False): selected = saved
        except Exception: pass
    if selected is None: selected = hardware.get_best_default_backend()

    try: backend_setup._do_backend_setup(selected, args.vram_gb, emit)
    except Exception: return 3
    if dashboard: dashboard.update_context(backend=selected)

    if not args.no_tokenizer: tokenizer._load_tokenizer_worker()
    stop_event = control.halt_event
    _install_stop_signal_handlers(stop_event, lambda: control.request_quit(announce=False))

    if args.dry_run:
        try: md = network.fetch_task_metadata(args.server, {"Authorization": f"Bearer {auth_token}"} if auth_token else {}, stop_event, emit)
        except errors.AuthRejected: return 2
        except errors.CoordinatorRejected: return 7
        if md is None: return 5
        return 0

    max_rounds = args.rounds if args.rounds and args.rounds > 0 else 0; round_count = 0
    while not control.quit_event.is_set():
        if control.pause_event.is_set():
            control.wait_while_paused()
            if control.quit_event.is_set(): break
            continue
        if not backend_setup._gpu_preflight(args.vram_gb, stop_event, emit): break
        round_count += 1; placement.apply_vram_override(args.vram_gb)
        log.info(f"Round {round_count}" + (f"/{max_rounds}" if max_rounds else ""))
        try: rounds.run_single_round_wrapper(args.server, auth_token, stop_event, emit)
        except errors.AuthRejected: return 2
        except errors.CoordinatorRejected:
            upload._join_upload(stop_event, timeout=(15.0 if stop_event.is_set() else None)); return 7   # let an earlier round's upload finish; if the user quit, wait at most 15s (a second Ctrl+C force-quits)
        except errors.CohortAbort as e:
            emit('log', f"Training stopped: {e}")
            upload._join_upload(stop_event, timeout=(15.0 if stop_event.is_set() else None))
            return 6
        except errors.ArchIncompatible: return 6
        except KeyboardInterrupt:
            if control.quit_event.is_set():
                break
            if control.pause_event.is_set():
                control.wait_while_paused()
                if control.quit_event.is_set():
                    break
                continue
            control.request_quit()
            break
        except Exception as e:
            import traceback; log.error(f"Round failed: {e}"); log.error(traceback.format_exc()[-2000:])

        if control.quit_event.is_set(): break
        if control.pause_event.is_set():
            control.wait_while_paused()
            if control.quit_event.is_set(): break
            continue
        if max_rounds and round_count >= max_rounds: break
        if not args.no_update: update_policy._check_updates_between_rounds(emit)
        if control.quit_event.is_set(): break
        stop_event.wait(timeout=10.0)
    # normal end of the run: the last round's upload must finish however long it takes; on quit wait at most 15s
    upload._join_upload(stop_event, timeout=(15.0 if stop_event.is_set() else None))
    return 0

def _open_web_browser(args, url):
    """On a desktop, --web shows the UI in the default browser instead of the window."""
    if args.headless or args.no_browser: return
    try: opened = webbrowser.open(url)
    except webbrowser.Error: opened = False
    if not opened: log.warning(f"[web] couldn't open a browser; open {url}")

def _apply_cli_settings(api, args):
    """Server, round cap, update switch, backend and VRAM limit from the CLI. They win over the saved choices for this
    run only; an unset --backend or --vram-gb keeps the saved one."""
    api.server_url = args.server
    api.max_rounds = args.rounds if args.rounds and args.rounds > 0 else 0
    api.no_update = bool(args.no_update)
    if args.backend: api.selected_backend = args.backend
    elif storage._GPU_PIN is not None: api.selected_backend = "auto"   # likewise: not a CPU/MPS choice saved by the window
    if args.vram_gb > 0: api.vram_gb = args.vram_gb

def run_web(args, stop_event=None):
    """Serve the client UI over HTTP until SIGINT/SIGTERM (or stop_event), then stop training, wait
    for it and its upload, and stop the server. CLI credentials log in; training starts only with autostart."""
    cw = _import_crowd_web()
    try: cfg, token = cw.prepare_web(args, os.environ, storage.WEB_TOKEN_FILE)
    except ValueError as e: log.error(f"[web] {e}"); return 2
    html_template = webpage._load_client_html_template()
    if html_template is None: return 4

    gui._load_hw_cache()
    api = jsapi.Api(); _apply_cli_settings(api, args)
    if not args.no_tokenizer: tokenizer.start_tokenizer_loader()
    gui._start_stall_watchdog()
    server, open_url = cw.start_web(api, cfg, token, webpage.render_client_html(html_template, args.server, updates_managed=args.no_update),
                                    (cw.cli_credentials(args, os.environ), api._saved, network.do_login))
    gui._start_hw_warmup(api, not (args.no_update or args.headless))  # headless: main() already checked
    _open_web_browser(args, open_url)

    stop_event = stop_event or threading.Event()
    _install_stop_signal_handlers(stop_event)
    while not stop_event.wait(1.0): pass                       # a timeout keeps Ctrl+C responsive on Windows
    api.stop()                                                   # compose allows 2 min: 90 s + 15 s + the server
    if api.thread is not None: api.thread.join(timeout=90.0)
    upload._join_upload(timeout=15.0)
    server.stop()                                                # last, so browsers still see stopped/idle
    return 0

def _pick_runner(args):
    """--web serves the UI over HTTP (with or without --headless, no TUI); else headless or the window."""
    if args.web: return run_web
    return run_headless if args.headless else gui.run_gui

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
        token, err = network.do_register(args.server, username, email, password)
    except KeyboardInterrupt:
        log.error("Registration cancelled.")
        return 130
    if not token:
        log.error(f"Registration failed: {_REGISTER_ERRORS.get(err, err or 'unknown error')}.")
        return 1
    try:
        storage._save_auth_token(args.server, username, token, True)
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
    token, err = network.do_login(args.server, username, password)
    if not token:
        # do_login reports every non-200 reply as invalid_credentials, including 429 and 5xx.
        reason = "cannot reach the coordinator" if err == "network" else "the coordinator rejected the login"
        log.error(f"Login failed: {reason}.")
        return 1
    try:
        storage._save_auth_token(args.server, username, token, True)
    except Exception as exc:
        log.error(f"Logged in, but the session could not be saved: {exc}")
        return 1
    print(f"Logged in as {username} on {args.server}. Session saved for headless training.")
    return 0

def main():
    args = parse_args()
    if args.debug: logging.getLogger().setLevel(logging.DEBUG)

    if args.no_engram and config.ENGRAM_ACTIVE:
        os.environ["CROWDGPT_ENGRAM"] = "0"; config.ENGRAM_ACTIVE = False

    if args.gpu is not None and not (args.register or args.login):
        try: hardware._pin_gpu(args.gpu, args.backend)
        except RuntimeError as e: log.error(f"[gpu] {e}"); sys.exit(2)
    elif args.gpus is not None and not (args.register or args.login):
        try: hardware._pin_multi_gpus(args.gpus, args.backend)
        except (RuntimeError, ValueError) as e: log.error(f"[gpus] {e}"); sys.exit(2)

    if args.doctor:
        sys.exit(doctor.run_doctor(args))
    filelog._configure_file_logging()
    if args.register:
        sys.exit(run_register(args))
    if args.login:
        sys.exit(run_login(args))
    if sys.platform == "win32":
        try: ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Vxtzq.CrowdGPT.1")
        except Exception: pass

    if not args.no_update and args.headless and update_policy._update_mode() == "auto":
        try:
            if launcher.check_for_update():
                launcher._restart_self()
        except Exception:
            pass

    sys.exit(_pick_runner(args)(args))
