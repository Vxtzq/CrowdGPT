"""Delivers client events to the pywebview page."""

import json
import logging
import queue
import threading
import time

log = logging.getLogger("client")


class PywebviewSink:
    """Delivers Api events to the desktop window: a bounded queue drained by one thread once the page has loaded."""

    def __init__(self, window, ready_event):
        self.window, self._ready = window, ready_event
        self._queue = queue.Queue(maxsize=2048)
        self._stuck = []  # evaluate_js calls that never returned
        threading.Thread(target=self._pump, daemon=True, name="ui-emit").start()

    def _eval(self, script, timeout=20.0):
        """evaluate_js with a deadline. One call that never returns (a web view that is reloading or has lost its
        surface) used to wedge the only pump thread for good: the page then never got another event, so a login
        button stayed frozen while training carried on in the background."""
        self._stuck = [t for t in self._stuck if t.is_alive()]
        if len(self._stuck) >= 4:
            return False  # the view is not answering: drop instead of piling up threads
        box = {}

        def _run():
            try:
                self.window.evaluate_js(script)
            except Exception as e:
                box["e"] = e

        th = threading.Thread(target=_run, daemon=True, name="ui-eval")
        th.start()
        th.join(timeout)
        if th.is_alive():
            self._stuck.append(th)
            log.warning(f"[ui] evaluate_js did not return within {timeout:.0f}s; skipping this event")
            return False
        if "e" in box:
            log.warning(f"Emit failed: {box['e']}")
            return False
        return True

    def send(self, ev, data):
        try:
            script = f"window.handleEvent({json.dumps(ev)}, {json.dumps(data)});"
        except Exception:
            return
        try:
            self._queue.put_nowait(script)
        except queue.Full:
            pass

    def _pump(self):
        self._ready.wait()
        time.sleep(0.1)
        while True:
            script = self._queue.get()
            self._eval(script)
