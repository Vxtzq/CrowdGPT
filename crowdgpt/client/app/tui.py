"""The terminal dashboard."""

import logging
import os
import sys
import threading
import time
from collections import deque

from crowdgpt.client.app import richlib, tui_events, tui_keys, tui_panels, tui_text
from crowdgpt.client.core import config, filelog


class _DashboardLogHandler(logging.Handler):
    def __init__(self, dashboard):
        super().__init__()
        self.dashboard = dashboard

    def emit(self, record):
        try:
            self.dashboard.add_log(record.getMessage(), record.levelname)
        except Exception:
            pass  # a display failure must never break training


class TerminalDashboard(tui_events.DashboardEvents, tui_panels.DashboardPanels, tui_keys.DashboardKeys):
    """Full-screen terminal view over the same events as the GUI."""

    def __init__(self, console=None, refresh_per_second=8):
        if not richlib._RICH_OK:
            raise RuntimeError("rich is not installed")
        self.console = console or richlib.Console()
        self.refresh_per_second = refresh_per_second
        self._live = None
        self._lock = threading.RLock()
        self._key_thread = None
        self._key_stop = threading.Event()
        self._on_toggle = None
        self._on_quit = None
        self._on_stop_after_current = None
        self.paused = False
        self._logs = deque(maxlen=300)
        self._losses = deque(maxlen=240)
        self._previews = []
        self._preview_step = 0
        self.username = "anonymous"
        self.server = config.DEFAULT_SERVER
        self.backend = "auto"
        self.device = ""
        self.status = "idle"
        self.round = 0
        self.step = 0
        self.target = 0
        self.loss = None
        self.next_token_ce = None
        self.best_loss = None
        self.tps = None
        self.time_left = None
        self.started_at = None
        self.overlay_title = ""
        self.overlay_done = 0
        self.overlay_total = 0
        self.overlay_indeterminate = False

    def update_context(self, **values):
        with self._lock:
            for key, value in values.items():
                if hasattr(self, key) and value is not None:
                    setattr(self, key, value)

    def set_paused(self, paused):
        with self._lock:
            self.paused = bool(paused)

    def add_log(self, message, level="INFO"):
        with self._lock:
            self._logs.append((time.time(), str(level).upper(), str(message)))

    def emit(self, event, data):
        self.handle_event(event, data)
        if event in ("log", "status"):
            filelog._FILE_EVENTS.info("[%s] %s", event, data)

    def snapshot(self):
        with self._lock:
            return {
                "username": self.username,
                "server": self.server,
                "backend": self.backend,
                "status": self.status,
                "paused": self.paused,
                "round": self.round,
                "step": self.step,
                "target": self.target,
                "loss": self.loss,
                "next_token_ce": self.next_token_ce,
                "best_loss": self.best_loss,
                "tps": self.tps,
                "time_left": self.time_left,
                "losses": list(self._losses),
                "previews": list(self._previews),
                "logs": list(self._logs),
                "overlay_title": self.overlay_title,
                "overlay_done": self.overlay_done,
                "overlay_total": self.overlay_total,
            }

    def start(self):
        if self._live is not None:
            return
        self._live = richlib.Live(
            get_renderable=self.render,
            console=self.console,
            refresh_per_second=self.refresh_per_second,
            screen=True,
            transient=False,
        )
        try:
            self._live.start(refresh=True)
        except Exception:
            try:
                self._live.stop()  # restore the alternate screen if start failed midway
            except Exception:
                pass
            self._live = None
            raise

    def stop(self):
        self.unbind_controls()
        live, self._live = self._live, None
        if live is not None:
            try:
                live.stop()
            except Exception:
                pass  # terminal may already be torn down or redirected
        with self._lock:
            losses = list(self._losses)
            step, target, loss = self.step, self.target, self.loss
            round_no = self.round
        if step or target or losses:
            summary = richlib.Text()
            summary.append(f"Round {round_no} · ", style="dim")
            summary.append(f"{tui_text._fmt_int(step)} / {tui_text._fmt_int(target)} steps", style="bold")
            if loss is not None:
                summary.append(f" · last loss {loss:.4f}", style="yellow")
            self.console.print(
                richlib.Panel(
                    summary, title="CrowdGPT session summary", box=richlib.rich_box.ROUNDED, border_style="cyan"
                )
            )


def _tui_enabled(args):
    if getattr(args, "no_tui", False):
        return False
    if not richlib._RICH_OK:
        return False
    if getattr(args, "tui", False):
        return True
    if getattr(args, "debug", False):
        return False
    if os.environ.get("TERM", "").lower() in ("dumb", "unknown"):
        return False
    try:
        return bool(sys.stdout.isatty())
    except Exception:
        return False


_HEADLESS_EXIT_MESSAGES = {
    2: "Authentication failed or no saved session. Run --login, pass --user/--password, or sign in with the desktop app.",
    3: "Backend setup failed.",
    5: "Could not fetch task metadata from the coordinator.",
    6: "The coordinator rejected this client's architecture.",
    7: "The coordinator refused this client (HTTP 403, or 426: this client version is no longer accepted). Update the client, or read the log above for the reason.",
}
