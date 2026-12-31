"""Heartbeat to the coordinator while a task runs, and the upload cutoff of a round."""
import math, threading, time

from crowdgpt.client.transfer import transport


ROUND_UPLOAD_RESERVE_MIN = 3


def _round_at_upload_cutoff(status):
    try:
        remaining_hours = float(status["max_round_hours"]) - float(status["round_elapsed_hours"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    # Allow for rounding when the coordinator reports decimal hours (3.6 microseconds).
    return math.isfinite(remaining_hours) and remaining_hours <= ROUND_UPLOAD_RESERVE_MIN / 60 + 1e-9


class HeartbeatManager:
    def __init__(self, srv, h, cr, se, emit):
        self.srv = srv; self.h = h; self.cr = cr
        self.stop_training = threading.Event(); self.shutdown = threading.Event()
        self.se = se; self.emit = emit; self.tid = None
        self.rejected = None   # reason text once the coordinator blocks this client; run_single_round_wrapper raises it
        self.rejected_status = 403
        self._lock = threading.Lock()
        self._closed = False        # set by close(): from then on a refusal can no longer change this round
        self._handed_over = False   # set by commit(): this round's delta file now belongs to the uploader
        self._t = threading.Thread(target=self._r, daemon=True)
    JOIN_TIMEOUT = 3.0
    def start(self): self._t.start()
    def stop(self): self.shutdown.set()
    def should_stop(self): return self.stop_training.is_set()
    def _end_round(self, reason):
        with self._lock:
            if self._closed or self._handed_over or self.stop_training.is_set():
                return
            self.stop_training.set()
        self.emit("round_note", reason)
        self.emit("log", reason)
    def _reject(self, reason, *, status=403):
        """Heartbeat thread: record a refusal, unless the round was already closed (then the next round's
        wait_for_round reports it). A refusal after the hand-over is still recorded. Returns whether it was."""
        with self._lock:
            if self._closed: return False
            self.rejected = reason; self.rejected_status = int(status); self.stop_training.set(); return True
    def commit(self):
        """Main thread, before handing the delta to the uploader: True (and the file is the uploader's from now on)
        if no refusal was recorded yet, False if one was (the caller discards the delta). This does not stop
        refusals from being recorded: one arriving later still ends the client, it just doesn't touch the upload."""
        with self._lock:
            if self.rejected is None: self._handed_over = True
            return self.rejected is None
    def close(self):
        """Main thread, end of round: stop polling, let an in-flight check finish, then close the round.
        Returns the refusal recorded before closing. A check still running after JOIN_TIMEOUT can't record anything."""
        self.shutdown.set()
        if self._t.is_alive() and self._t is not threading.current_thread(): self._t.join(self.JOIN_TIMEOUT)
        with self._lock:
            self._closed = True; return self.rejected
    def _log_refusal(self, detail):
        tail = ("Stopping; the delta already handed to the uploader is left to finish." if self._handed_over
                else "Stopping without upload.")
        self.emit('log', f"⛔ coordinator refused this client during the round: {detail}. {tail}")
    def _r(self):
        while not self.shutdown.is_set() and not self.se.is_set():
            try:
                tid = self.tid
                r = transport._get_with_failover(self.srv, "/fl/heartbeat", headers=self.h, timeout=30,
                                       params={"taskId": tid} if tid else None,
                                       emit=self.emit, se=self.se)
                try: hj = r.json() if r.status_code == 200 else {}
                except ValueError: hj = {}
                if not isinstance(hj, dict): hj = {}
                blocked = hj.get("status") == "blocked"
                if tid and hj.get("task") == "gone":
                    self._end_round(f"The coordinator closed task {tid}.")
                if blocked:
                    # Record the block at once: the reason lookup below may fail or hang, and until the refusal is
                    # recorded commit() would still hand this round's delta to the uploader.
                    detail = "client blocked by the coordinator"
                    recorded = self._reject(f"coordinator rejected: {detail}")
                    try:   # heartbeat says only "blocked"; round_status carries the reason
                        r = transport._get_with_failover(
                            self.srv, "/fl/round_status", headers=self.h, timeout=30,
                            emit=self.emit, se=self.se,
                            retries=len(transport.orchestrator_urls(self.srv)),
                        )
                        if r.status_code == 403 and transport._http_detail(r) and self._reject(f"coordinator rejected: HTTP 403 — {transport._http_detail(r)}"):
                            detail = transport._http_detail(r)
                    except (Exception, KeyboardInterrupt): pass
                    if recorded: self._log_refusal(detail)
                    return
                r = transport._get_with_failover(self.srv, "/fl/round_status", headers=self.h, timeout=30,
                                                 emit=self.emit, se=self.se)
                if r.status_code == 403:
                    detail = transport._http_detail(r) or "forbidden"
                    if self._reject(f"coordinator rejected: HTTP 403 — {detail}", status=403): self._log_refusal(detail)
                    return
                if r.status_code == 426:
                    detail = transport._http_detail(r) or "update required"
                    req_ver = (r.headers.get("X-Required-Model-Version") or "").strip()
                    if req_ver and req_ver not in detail:
                        detail = f"{detail} (requires {req_ver})"
                    if self._reject(f"update required: HTTP 426 — {detail}", status=426): self._log_refusal(detail)
                    return
                if r.status_code == 200:
                    st = r.json()
                    if st.get("current_round", self.cr) != self.cr:
                        self._end_round(f"The coordinator moved on from round {self.cr}.")
                    elif _round_at_upload_cutoff(st):
                        self._end_round(f"Round {self.cr} reached the {ROUND_UPLOAD_RESERVE_MIN}-minute upload cutoff.")
            except KeyboardInterrupt:
                return  # Stop requested: _get_with_failover raises this once se is set
            except Exception: pass
            self.shutdown.wait(timeout=15)

def _sleep_unless_stopped(se, seconds, stop_after=None, hb=None):
    """Sleep in 1 s slices so a Stop request (or a round cut-off via hb) wakes the wait at once
    instead of after a fixed 5-10 s pause. True if a stop is now requested."""
    for _ in range(int(seconds)):
        if (se is not None and se.is_set()) or (stop_after is not None and stop_after.is_set()) or (hb is not None and hb.should_stop()):
            return True
        time.sleep(1)
    return (se is not None and se.is_set()) or (stop_after is not None and stop_after.is_set()) or (hb is not None and hb.should_stop())
