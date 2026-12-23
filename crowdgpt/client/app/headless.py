"""The headless runner: terminal events, stop signals, the round loop."""

import json
import logging
import os
import signal
import threading
import time

from crowdgpt.client.app import run_control, tui, update_policy
from crowdgpt.client.core import errors, filelog, storage
from crowdgpt.client.device import backend_setup, burn_backend, hwprobe, low_vram, vram_budget
from crowdgpt.client.model import tokenizer
from crowdgpt.client.training import rounds
from crowdgpt.client.transfer import accounts, task_fetch, upload

log = logging.getLogger("client")


def _headless_emit(verbose=False):
    _last = {"prog": 0.0, "last_stats": 0.0}

    def loss_text(data):
        ce = data.get("next_token_ce")
        return f"loss={data.get('loss', 0):.4f}" + (f" next_token_ce={ce:.4f}" if ce is not None else "")

    def emit(ev, data):
        if ev == "log":
            log.info(str(data))
        elif ev == "status":
            log.info(f"[status] {data}")
        elif ev == "stats":
            now = time.time()
            if now - _last["last_stats"] < 10.0:
                return
            _last["last_stats"] = now
            log.info(
                f"[train] step {data.get('step')}/{data.get('target')} {loss_text(data)} tps={data.get('tps', 0):.0f} left={data.get('time_left', 0):.0f}m"
            )
        elif ev == "update_available":
            log.warning(update_policy._available_text(data.get("version")))
        elif ev == "cal_stats":
            log.info(f"[cal] step {data.get('step')}/{data.get('total')} {loss_text(data)}")
        elif ev == "model_preview":
            for c in data.get("cards", []):
                log.info(
                    f"[preview] {str(c.get('context', ''))[-40:]!r} → pred={c.get('pred')!r} target={c.get('target')!r} {'✓' if c.get('match') else '✗'}"
                )
        elif ev == "overlay_progress":
            now = time.time()
            if now - _last["prog"] < 5.0:
                return
            _last["prog"] = now
            done = data.get("done", 0) / (1024 * 1024)
            total = data.get("total", 0) / (1024 * 1024)
            pct = 100.0 * done / total if total > 0 else 0.0
            log.info(f"[progress] {pct:.1f}% ({done:.0f}/{total:.0f} MB)")
        elif verbose:
            log.debug(f"[{ev}] {data}")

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
            try:
                signal.signal(signum, signal.SIG_DFL)
            except (ValueError, OSError):
                pass
            os._exit(130)
        seen.append(signum)
        if on_stop is not None:
            try:
                on_stop()
            except Exception:
                pass
        stop_event.set()

    for sig_name in ("SIGINT", "SIGTERM"):
        s = getattr(signal, sig_name, None)
        if s is not None:
            try:
                signal.signal(s, _on_signal)
            except (ValueError, OSError):
                pass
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
            if getattr(getattr(dashboard, "console", None), "legacy_windows", False) and not getattr(
                args, "tui", False
            ):
                log.warning(
                    "Legacy Windows console detected; using plain logs. Use Windows Terminal or enable VT processing for the dashboard."
                )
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
    root.handlers = [
        tui._DashboardLogHandler(dashboard),
        *[h for h in old_handlers if isinstance(h, filelog._ClientFileLog)],
    ]
    root.setLevel(logging.DEBUG if args.debug else old_level)
    control = run_control.HeadlessRunControl(dashboard)
    rc = 1
    try:
        if not dashboard.bind_controls(control.toggle, control.request_quit, control.toggle_stop_after_current):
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
    control = control or run_control.HeadlessRunControl(dashboard)
    password = args.password or os.environ.get("CROWDGPT_PASSWORD")
    token = args.token or os.environ.get("CROWDGPT_TOKEN")
    if args.anon:
        auth_token = None
    elif token:
        auth_token = token
    elif args.user and password:
        auth_token, err = accounts.do_login(args.server, args.user, password)
        if not auth_token:
            log.error(f"[auth] login failed: {err}")
            return 2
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
        except Exception:
            pass
        if not auth_token:
            log.error("[auth] no saved session for this server; run --login, --register or pass --user/--password.")
            return 2

    selected = args.backend if args.backend and args.backend != "auto" else None
    if (
        selected is None and storage._GPU_PIN is None
    ):  # a --gpu worker ignores the window's saved backend: it trains on its GPU
        bf = storage.CHECKPOINT_DIR / "selected_backend.json"
        try:
            if bf.exists():
                saved = json.loads(bf.read_text()).get("backend")
                if saved and hwprobe.get_available_backends().get(saved, False):
                    selected = saved
        except Exception:
            pass
    if selected is None:
        selected = hwprobe.get_best_default_backend()

    try:
        backend_setup._do_backend_setup(selected, args.vram_gb, emit)
    except Exception:
        return 3
    if dashboard:
        dashboard.update_context(backend=selected)
    tokenizer.PREVIEW_ENABLED = not args.no_tokenizer
    if burn_backend.is_burn_backend(selected):
        if args.dry_run:
            emit("log", f"{burn_backend.engine_name(selected)} backend selected: {selected}")
            return 0
        stop_event = control.halt_event
        sac = getattr(control, "stop_after_current_event", None)
        if sac is None:
            sac = control.stop_after_current_event = threading.Event()
        _install_stop_signal_handlers(stop_event, lambda: control.request_quit(announce=False))
        rc = burn_backend.run_session(
            selected,
            server=args.server,
            token=auth_token,
            anon=(args.anon or auth_token is None),
            max_rounds=args.rounds,
            vram_gb=args.vram_gb,
            stop_event=stop_event,
            stop_after_event=sac,
            emit=emit,
        )
        return 2 if rc == 2 else (0 if rc == 0 else 6)

    if not args.no_tokenizer:
        tokenizer._load_tokenizer_worker()
    stop_event = control.halt_event
    sac = getattr(control, "stop_after_current_event", None)
    if sac is None:
        sac = control.stop_after_current_event = threading.Event()
    _install_stop_signal_handlers(stop_event, lambda: control.request_quit(announce=False))

    if args.dry_run:
        try:
            md = task_fetch.fetch_task_metadata(
                args.server, {"Authorization": f"Bearer {auth_token}"} if auth_token else {}, stop_event, emit
            )
        except errors.AuthRejected:
            return 2
        except errors.CoordinatorRejected:
            return 7
        if md is None:
            return 5
        return 0

    max_rounds = args.rounds if args.rounds and args.rounds > 0 else 0
    round_count = 0
    while not control.quit_event.is_set():
        if control.pause_event.is_set():
            control.wait_while_paused()
            if control.quit_event.is_set():
                break
            continue
        if sac.is_set():
            log.info("⏹ Stopping as requested (stop after current task).")
            break
        if not backend_setup._gpu_preflight(args.vram_gb, stop_event, emit):
            break
        round_count += 1
        vram_budget.apply_vram_override(args.vram_gb)
        log.info(f"Round {round_count}" + (f"/{max_rounds}" if max_rounds else ""))
        try:
            rounds.run_single_round_wrapper(args.server, auth_token, stop_event, emit, stop_after=sac)
        except errors.AuthRejected:
            return 2
        except errors.CoordinatorRejected as e:
            if getattr(e, "status", None) == 426 and not args.no_update:
                log.warning("This client version is no longer accepted by the coordinator; looking for an update.")
                update_policy._on_update_required(
                    emit, lambda: stop_event.is_set() or sac.is_set()
                )  # installs and restarts, or says how
            upload._join_upload(stop_event, timeout=(15.0 if stop_event.is_set() else None))
            return 7  # let an earlier round's upload finish; if the user quit, wait at most 15s (a second Ctrl+C force-quits)
        except errors.CohortAbort as e:
            if isinstance(e, errors.CohortKernelAbort):
                emit("log", f"⚠️ {e}")
                round_count -= 1
                stop_event.wait(timeout=10.0)
                continue
            if isinstance(e, errors.CohortMemoryAbort) and low_vram._low_vram_fallback_ok():
                emit(
                    "log",
                    f"⚠️ {e} Switching to the low-VRAM mode (VRAM ≤ {low_vram.LOW_VRAM_GB:g} GB) for the next round.",
                )
                args.vram_gb = low_vram.LOW_VRAM_GB
                try:
                    backend_setup._do_backend_setup(selected, args.vram_gb, emit)
                except Exception:
                    return 3
                round_count -= 1
                stop_event.wait(timeout=10.0)
                continue
            emit("log", f"Training stopped: {e}")
            upload._join_upload(stop_event, timeout=(15.0 if stop_event.is_set() else None))
            return 6
        except errors.ArchIncompatible:
            return 6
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
            import traceback

            log.error(f"Round failed: {e}")
            log.error(traceback.format_exc()[-2000:])

        if control.quit_event.is_set():
            break
        if sac.is_set():
            log.info("⏹ Stopping after the current task (as requested).")
            break
        if control.pause_event.is_set():
            control.wait_while_paused()
            if control.quit_event.is_set():
                break
            continue
        if max_rounds and round_count >= max_rounds:
            break
        if not args.no_update:
            update_policy._check_updates_between_rounds(emit, lambda: stop_event.is_set() or sac.is_set())
        if control.quit_event.is_set():
            break
        for _ in range(100):
            if stop_event.is_set() or sac.is_set():
                break
            stop_event.wait(0.1)
    # normal end of the run: the last round's upload must finish however long it takes; on quit wait at most 15s
    upload._join_upload(stop_event, timeout=(15.0 if stop_event.is_set() else None))
    return 0
