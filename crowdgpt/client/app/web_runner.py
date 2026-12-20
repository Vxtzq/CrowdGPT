"""The web UI runner (--web)."""

import logging
import os
import threading
import webbrowser

from crowdgpt.client.app import dash_glue, headless, hw_warmup, jsapi, stall_watchdog, webpage
from crowdgpt.client.core import storage
from crowdgpt.client.model import tokenizer
from crowdgpt.client.transfer import accounts, upload

log = logging.getLogger("client")


def _import_crowd_web():
    """Import the web UI module on demand: the updater ships only client.py and client.html."""
    try:
        from crowdgpt.client.app import web as crowd_web
    except ImportError as err:
        raise RuntimeError(
            "the web UI module crowdgpt/client/app/web.py is missing: reinstall or update CrowdGPT"
        ) from err
    return crowd_web


def _open_web_browser(args, url):
    """On a desktop, --web shows the UI in the default browser instead of the window."""
    if args.headless or args.no_browser:
        return
    try:
        opened = webbrowser.open(url)
    except webbrowser.Error:
        opened = False
    if not opened:
        log.warning(f"[web] couldn't open a browser; open {url}")


def _apply_cli_settings(api, args):
    """Server, round cap, update switch, backend and VRAM limit from the CLI. They win over the saved choices for this
    run only; an unset --backend or --vram-gb keeps the saved one."""
    api.server_url = args.server
    api.max_rounds = args.rounds if args.rounds and args.rounds > 0 else 0
    api.no_update = bool(args.no_update)
    api.no_tokenizer = bool(args.no_tokenizer)
    if args.backend:
        api.selected_backend = args.backend
    elif storage._GPU_PIN is not None:
        api.selected_backend = "auto"  # likewise: not a CPU/MPS choice saved by the window
    if args.vram_gb > 0:
        api.vram_gb = args.vram_gb


def run_web(args, stop_event=None):
    """Serve the client UI over HTTP until SIGINT/SIGTERM (or stop_event), then stop training, wait
    for it and its upload, and stop the server. CLI credentials log in; training starts only with autostart."""
    cw = _import_crowd_web()
    from crowdgpt.client.app import web_login

    try:
        cfg, token = cw.prepare_web(args, os.environ, storage.WEB_TOKEN_FILE)
    except ValueError as e:
        log.error(f"[web] {e}")
        return 2
    html_template = webpage._load_client_html_template()
    if html_template is None:
        return 4

    hw_warmup._load_hw_cache()
    api = jsapi.Api()
    _apply_cli_settings(api, args)
    if not args.no_tokenizer:
        tokenizer.start_tokenizer_loader()
    stall_watchdog._start_stall_watchdog()
    server, open_url = cw.start_web(
        api,
        cfg,
        token,
        webpage.render_client_html(html_template, args.server, updates_managed=args.no_update),
        (web_login.cli_credentials(args, os.environ), api._saved, accounts.do_login),
    )
    dash_glue._dash_start(api)  # the overview's data, as in the window
    hw_warmup._start_hw_warmup(api, not (args.no_update or args.headless))  # headless: main() already checked
    _open_web_browser(args, open_url)

    stop_event = stop_event or threading.Event()
    headless._install_stop_signal_handlers(stop_event)
    while not stop_event.wait(1.0):
        pass  # a timeout keeps Ctrl+C responsive on Windows
    api.stop()  # compose allows 2 min: 90 s + 15 s + the server
    if api.thread is not None:
        api.thread.join(timeout=90.0)
    upload._join_upload(timeout=15.0)
    dash_glue._gpu_live_stop(api)
    server.stop()  # last, so browsers still see stopped/idle
    return 0
