"""Pause, resume and stop of a headless run."""

import logging
import threading

log = logging.getLogger("client")


class HeadlessRunControl:
    """Coordinates the TUI keys with the headless training loop."""

    def __init__(self, dashboard=None):
        self.dashboard = dashboard
        self.quit_event = threading.Event()
        self.pause_event = threading.Event()
        self.halt_event = threading.Event()
        self.stop_after_current_event = threading.Event()

    def request_quit(self, announce=True):
        if self.quit_event.is_set():
            return
        self.quit_event.set()
        _sac = getattr(self, "stop_after_current_event", None)
        if _sac is not None:
            _sac.clear()
        self.halt_event.set()
        if announce:  # never log from a signal handler; logging can deadlock
            log.info("Stopping at the next safe step…")

    def toggle(self):
        if self.quit_event.is_set():
            return
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.halt_event.clear()
            if self.dashboard:
                self.dashboard.set_paused(False)
            log.info("Training started.")
        else:
            self.pause_event.set()
            self.halt_event.set()
            if self.dashboard:
                self.dashboard.set_paused(True)
            log.info("Training stopped at the next safe step. Press s to start again.")

    def toggle_stop_after_current(self):
        if self.quit_event.is_set():
            return
        ev = getattr(self, "stop_after_current_event", None)
        if ev is None:
            self.stop_after_current_event = ev = threading.Event()
        if ev.is_set():
            ev.clear()
            log.info("Stop-after-current cancelled; training continues.")
        else:
            ev.set()
            log.info(
                "Stop after current task armed: will stop when the current task finishes. Press x again to cancel."
            )

    def wait_while_paused(self):
        while not self.quit_event.is_set() and self.pause_event.is_set():
            self.quit_event.wait(0.2)
