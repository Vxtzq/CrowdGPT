"""Delivers client events to the pywebview page."""
import json, logging, queue, threading, time

log = logging.getLogger("client")


class _EvalWorker:
    """Single reusable daemon thread for window.evaluate_js calls."""
    def __init__(self, sink):
        self._sink = sink
        self._req = queue.Queue(maxsize=2)
        self.thread = threading.Thread(target=self._loop, daemon=True, name="ui-eval")
        self.thread.start()

    def _loop(self):
        while True:
            item = self._req.get()
            if item is None:
                return
            script, done, box = item
            try:
                self._sink.window.evaluate_js(script)
            except Exception as e:
                box["e"] = e
            finally:
                done.set()

    def retire(self):
        try: self._req.put_nowait(None)
        except queue.Full: pass


class PywebviewSink:
    """Delivers Api events to the desktop window: a bounded queue drained by one thread once the page has loaded."""
    def __init__(self, window, ready_event):
        self.window, self._ready = window, ready_event
        self._queue = queue.Queue(maxsize=2048)
        self._stuck = []     # evaluate_js workers that timed out and were retired
        self._worker = None
        threading.Thread(target=self._pump, daemon=True, name="ui-emit").start()

    def _eval(self, script, timeout=20.0):
        """evaluate_js with a deadline. Reuses one worker thread on the normal path and only spawns a
        replacement if a call wedges past the deadline (e.g. a web view that is reloading or has lost its
        surface)."""
        self._stuck = [t for t in self._stuck if t.is_alive()]
        if len(self._stuck) >= 4: return False        # the view is not answering: drop instead of piling up threads
        if self._worker is None or not self._worker.thread.is_alive():
            self._worker = _EvalWorker(self)
        done = threading.Event()
        box = {}
        self._worker._req.put((script, done, box))
        if not done.wait(timeout):
            stuck = self._worker
            self._worker = None
            stuck.retire()
            self._stuck.append(stuck.thread)
            log.warning(f"[ui] evaluate_js did not return within {timeout:.0f}s; skipping this event")
            return False
        if "e" in box: log.warning(f"Emit failed: {box['e']}"); return False
        return True


    def send(self, ev, data):
        try: script = f"window.handleEvent({json.dumps(ev)}, {json.dumps(data)});"
        except Exception: return
        try: self._queue.put_nowait(script)
        except queue.Full: pass

    def _pump(self):
        self._ready.wait()
        time.sleep(0.1)
        while True:
            script = self._queue.get()
            self._eval(script)
