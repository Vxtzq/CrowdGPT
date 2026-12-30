"""Fans client events out to every connected browser, with replay after a reconnect."""
import asyncio
import contextlib
import json
from collections import deque


# Event -> state group. backlog() replays the latest frame per group; events in one group overwrite
# each other (a logout replaces the login). Events not listed, like login_error, aren't replayed.
WEB_STATE_GROUPS = {
    "login_success": "auth", "logged_out": "auth",
    "started": "train", "stopped": "train", "start_refused": "train",
    "stop_after_current": "stop_after_current",
    "overlay_show": "overlay", "overlay_hide": "overlay", "overlay_progress": "overlay_progress",
    "status": "status", "stats": "stats", "cal_stats": "stats", "model_preview": "preview",
    "round_note": "round_note",
    "backends": "backends", "vram": "vram", "gpus": "gpus", "training_options": "training_options", "v2_deps": "v2_deps", "meta": "meta",
    "dash": "dash", "gpu_live": "gpu_live",
}

class WebSink:
    """Delivers Api events to browsers: send() hands each event to the server loop, which fans it out
    into one bounded queue per subscriber (oldest dropped when full), so a slow browser never blocks emit.

    It also keeps the latest frame per state group and a ring of log frames, so backlog() can bring a
    new or reconnecting browser up to date. All of that state is only touched on the loop thread."""
    def __init__(self, queue_size=256, log_size=500):
        self._queue_size = queue_size
        self._loop = None
        self._subs = set()
        self._seq = 0
        self._state = {}                        # group -> (seq, frame)
        self._log = deque(maxlen=log_size)      # (seq, frame)
        # A phone can disconnect for an entire benchmark. Keep the small
        # per-stage results, never a history of setup prompts or progress.
        self._lab_results = deque(maxlen=16)
        self._evicted = 0                       # highest seq that has left the log ring
        self.last_status = None                 # data of the last status event, for /healthz

    def bind(self, loop): self._loop = loop
    def unbind(self): self._loop = None
    def subscriber_count(self): return len(self._subs)

    def subscribe(self):
        q = asyncio.Queue(maxsize=self._queue_size)
        self._subs.add(q)
        return q

    def unsubscribe(self, q): self._subs.discard(q)

    def close(self):
        """End every open stream: each subscriber gets None, which /events treats as the end."""
        loop = self._loop
        if loop is None or loop.is_closed(): return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._end_streams)

    def _end_streams(self):
        for q in tuple(self._subs):
            if q.full(): q.get_nowait()
            q.put_nowait(None)

    def backlog(self, last_id=None):
        """Frames a browser that has seen up to last_id is missing, in seq order. The full snapshot
        (state plus log tail) when last_id is None, already out of the log ring, or ahead of the sink."""
        if last_id is None or last_id < self._evicted or last_id > self._seq: last_id = 0
        kept = [*self._state.values(), *self._log, *self._lab_results]
        return [frame for seq, frame in sorted(kept) if seq > last_id]

    def send(self, ev, data):
        loop = self._loop
        if loop is None or loop.is_closed(): return
        try: payload = json.dumps({"ev": ev, "data": data})
        except (TypeError, ValueError): return
        with contextlib.suppress(RuntimeError):  # the loop closed between the check and the call
            loop.call_soon_threadsafe(self._publish, ev, payload, data)

    def _publish(self, ev, payload, data):
        if ev == "status": self.last_status = data
        self._seq += 1
        frame = f"id: {self._seq}\ndata: {payload}\n\n"
        self._remember(ev, frame, data)
        for q in tuple(self._subs):
            if q.full(): q.get_nowait()
            q.put_nowait(frame)

    def _remember(self, ev, frame, data):
        if ev == "logged_out" or (ev == "lab" and "mode" in data):
            self._lab_results.clear()
            for name in ("lab_job", "lab_version", "lab_stage", "lab_report", "lab", "lab_session", "lab_verification"):
                self._state.pop(name, None)
        if ev == "lab":
            # Keep each frame in only one slot. A newer event supersedes
            # any outstanding choice, including when another tab answered.
            kind = data.get("event")
            if kind != "verification":
                self._state.pop("lab", None)
            if kind in ("result", "skipped"):
                self._lab_results.append((self._seq, frame))
            else:
                group = "lab"
                if "mode" in data: group = "lab_job"
                elif kind == "lab_version": group = "lab_version"
                elif kind == "session": group = "lab_session"
                elif kind == "verification": group = "lab_verification"
                elif kind == "stage": group = "lab_stage"
                elif kind in ("recommended", "submitted", "full_checks", "checks_unavailable"):
                    group = "lab_report"
                self._state[group] = (self._seq, frame)
            return
        if ev == "log":
            if len(self._log) == self._log.maxlen: self._evicted = self._log[0][0]
            self._log.append((self._seq, frame))
        elif ev in WEB_STATE_GROUPS:
            if ev in ("stopped", "start_refused", "logged_out"):
                self._state.pop("stop_after_current", None)
            if ev == "logged_out":
                self._state.pop("round_note", None)
                self._state.pop("dash", None)           # the overview's snapshot is the old account's
            self._state[WEB_STATE_GROUPS[ev]] = (self._seq, frame)
