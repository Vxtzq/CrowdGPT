"""Opt-in per-round phase timing log."""

import datetime
import json
import os
import threading
import time
from pathlib import Path

TIMING_ENV_VAR = "CROWDGPT_TIMING_LOG"


class TimingRecorder:
    """Opt-in per-round phase timer. Construction and writes never raise."""

    def __init__(self, path=None, round_id=None):
        raw = path if path is not None else os.environ.get(TIMING_ENV_VAR, "")
        self.path = Path(raw).expanduser() if str(raw).strip() else None
        self.round = round_id
        self.started = time.monotonic()
        self.enabled = self.path is not None
        self._finished = False
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls):
        return cls()

    def set_round(self, round_id):
        if round_id is not None:
            self.round = int(round_id)

    def phase(self, name, seconds, *, bytes=0, tokens=0, ok=True, **extra):
        if not self.enabled:
            return
        row = {
            "schema": "ng-timing-1",
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds"),
            "round": self.round,
            "phase": name,
            "seconds": round(max(0.0, float(seconds)), 6),
            "bytes": int(max(0, bytes)),
            "tokens": int(max(0, tokens)),
            "ok": bool(ok),
        }
        for key, value in extra.items():
            if value is not None and isinstance(value, (str, int, float, bool)):
                row[key] = value
        line = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        except OSError:
            pass

    def finish(self, *, ok=True, error=None):
        with self._lock:
            if self._finished:
                return
            self._finished = True
        fields = {"error": error} if error else {}
        self.phase("total", time.monotonic() - self.started, ok=ok, **fields)
