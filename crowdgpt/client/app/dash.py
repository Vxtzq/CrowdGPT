"""Data for the overview dashboard: what this client did, and what the coordinator already publishes.

Two sources, both read-only:
  * a local journal (checkpoints/dash_journal.jsonl) of the events the client already emits
    (task start, status changes, upload result, important log lines, prediction accuracy);
  * public coordinator endpoints: /api/stats, /api/public_log (pool_passed / pool_discarded),
    /api/loss_history (the model loss per merge, and the results waiting for the next one),
    /api/leaderboard/daily and /api/leaderboard.

Dash.observe() is called for every UI event and never raises. A background thread polls the
coordinator and pushes one 'dash' event with the whole snapshot to the page.
"""
import bisect
import datetime as dt
import json
import re
import threading
import time
from pathlib import Path

try:
    import requests
except Exception:  # the client already depends on requests; keep the module importable in tests
    requests = None

JOURNAL_DAYS = 14
WINDOW_S = 12 * 3600
RECENT_S = 36 * 3600            # the strip and the activity list only look this far back
POLL_S = 60
DAILY_EVERY_S = 120
ALLTIME_EVERY_S = 600
PENDING_EVERY_S = 60
PAST_DAYS_EVERY_S = 6 * 3600
PAST_DAYS_PAUSE_S = 0.3         # between the per-day history requests, to stay gentle with the server
STREAK_DAYS = 42
EPOCH_CELLS = 91
GOAL_TOKENS = 100_000_000_000   # the planned training run of Crowd-v1.6, as on crowdgpt.net/roadmap
GOAL_HORIZON_S = 10 * 365 * 86400   # a date further away than this is not worth printing

# Log lines worth keeping in the activity list: (prefix, kind). Upload results come from
# 'task_end' instead, so their log lines are not repeated here.
LOG_KINDS = (("🔄", "upd"), ("⬆️ update required", "upd"), ("⛔", "bad"), ("🔒", "bad"),
             ("⏸️", "wait"), ("🛑", "wait"), ("👋", "info"), ("⚠️", "wait"), ("Training stopped:", "bad"))
LOG_SKIP = ("Submitted successfully", "Round lost", "Not counted", "Uploading")
# the coordinator's round ended while the task was still training: the work is lost, not stopped by the user
ROUND_CUT_RE = re.compile(r"^Round \d+ ended before local training finished")


def classify_log(text):
    """Kind for an activity entry, or None when the line isn't kept."""
    if not isinstance(text, str) or any(s in text for s in LOG_SKIP):
        return None
    if ROUND_CUT_RE.match(text):
        return "bad"
    for prefix, kind in LOG_KINDS:
        if text.startswith(prefix):
            return kind
    return None


RETRY_RE = re.compile(r"^(GET|POST) retry \d+/\d+|^Download retry \d+|^Chunk \d+/\d+ retry \d+|^\[wait\] coordinator status request failed")
NET_GAP_S = 5 * 60              # retries closer than this make one activity line


def classify_retry(text):
    """The cause of a network retry the client logged, in a few words, or None for any other line."""
    if not isinstance(text, str) or not RETRY_RE.match(text):
        return None
    low = text.lower()
    if "timed out" in low:
        return "read timed out"
    if "connection" in low or "max retries" in low:
        return "connection failed"
    m = re.search(r"HTTP \d{3}", text)
    if m:
        return m.group(0)
    return text.split(": ", 1)[-1][:60]


class Journal:
    """Append-only JSON lines, pruned to JOURNAL_DAYS when loaded."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.items = []
        cutoff = time.time() - JOURNAL_DAYS * 86400
        try:
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(e, dict) and e.get("ts", 0) >= cutoff:
                        self.items.append(e)
        except OSError:
            pass
        if self.items:
            self._rewrite()

    def _rewrite(self):
        try:
            tmp = self.path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for e in self.items:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
            tmp.replace(self.path)
        except OSError:
            pass

    def add(self, kind, ts=None, **fields):
        e = {"ts": float(ts if ts is not None else time.time()), "kind": kind, **fields}
        with self.lock:
            self.items.append(e)
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
            except OSError:
                pass
        return e

    def snapshot(self):
        with self.lock:
            return list(self.items)


# ---------- pure builders (tested) ----------

def same_user(a, b):
    """The coordinator signs people in whatever the case they type, and lists them by the name they registered."""
    return str(a or "").lower() == str(b or "").lower()


def with_sessions(items):
    """Close each run of the client where its journal stops: before every 'start' entry, add an
    'off' status at the time of the last thing written, so nothing stretches over the downtime."""
    out, last_ts, last_status = [], None, None
    for e in items:
        if e.get("kind") == "start" and last_ts is not None and last_status not in (None, "idle", "off"):
            out.append({"ts": last_ts, "kind": "status", "s": "off"})
            last_status = "off"
        if e.get("kind") == "status":
            last_status = e.get("s")
        if e.get("kind") != "start":
            last_ts = e["ts"]
        out.append(e)
    return out


class _JournalIndex:
    """Pre-indexed view of a journal slice so dashboard builders stay O(N log N)."""

    def __init__(self, items):
        self.items = items
        self.tasks = []
        self.statuses = []
        self.outcomes = []
        self.tasks_by_id = {}
        self.task_ends_by_id = {}
        self.first_task_end_by_id = {}
        self.first_outcome_by_pool = {}
        self.round_cut_ts = []
        self.waitnotes = []
        for e in items:
            kind = e.get("kind")
            if kind == "task":
                self.tasks.append(e)
                tid = e.get("taskId")
                self.tasks_by_id.setdefault(tid, []).append(e["ts"])
            elif kind == "status":
                self.statuses.append(e)
            elif kind == "task_end":
                tid = e.get("taskId")
                self.task_ends_by_id.setdefault(tid, []).append(e)
                if tid not in self.first_task_end_by_id:
                    self.first_task_end_by_id[tid] = e
            elif kind == "outcome":
                self.outcomes.append(e)
                pool = e.get("pool")
                if pool and pool not in self.first_outcome_by_pool:
                    self.first_outcome_by_pool[pool] = e
            elif kind == "log":
                if ROUND_CUT_RE.match(str(e.get("text") or "")):
                    self.round_cut_ts.append(e["ts"])
            elif kind == "waitnote":
                self.waitnotes.append(e)

        self.all_task_ts = sorted(t["ts"] for t in self.tasks)
        for ts_list in self.tasks_by_id.values():
            ts_list.sort()
        self.task_end_ts_by_id = {}
        for tid, ends in self.task_ends_by_id.items():
            ends.sort(key=lambda e: e["ts"])
            self.task_end_ts_by_id[tid] = [e["ts"] for e in ends]
        self.statuses_by_ts = sorted(self.statuses, key=lambda s: s["ts"])
        self.status_ts = [s["ts"] for s in self.statuses_by_ts]
        self.upload_ts = [s["ts"] for s in self.statuses_by_ts if s.get("s") == "uploading"]
        self.stop_status_ts = [s["ts"] for s in self.statuses_by_ts if s.get("s") in ("idle", "off")]
        self.round_cut_ts.sort()
        self.waitnotes_by_ts = sorted(self.waitnotes, key=lambda n: n["ts"])
        self.waitnote_ts = [n["ts"] for n in self.waitnotes_by_ts]


def task_intervals(items, now, *, _idx=None):
    """[(task_entry, start, end, ended)] in journal order.

    A task ends at the first waiting/idle status after its upload started; one that never reached
    the upload ends at the first waiting/idle status (stopped or failed). A task with neither, and
    no later task, is still running (end = now)."""
    idx = _idx if _idx is not None else _JournalIndex(items)
    tasks = idx.tasks
    out = []
    for i, t in enumerate(tasks):
        start = t["ts"]
        nxt = tasks[i + 1]["ts"] if i + 1 < len(tasks) else None
        lo = bisect.bisect_right(idx.status_ts, start)
        hi = bisect.bisect_left(idx.status_ts, nxt) if nxt is not None else len(idx.status_ts)
        seq = idx.statuses_by_ts[lo:hi]
        up = next((k for k, s in enumerate(seq) if s.get("s") == "uploading"), None)
        after = seq[up + 1:] if up is not None else seq
        end = next((s["ts"] for s in after if s.get("s") in ("waiting", "idle", "off")), None)
        if end is None and nxt is not None:
            end = nxt
        out.append((t, start, end if end is not None else now, end is not None))
    return out


def outcome_kind(outcome):
    """ok when the pool kept every result it got, part when it kept only some (ours may be out), bad when none."""
    if not outcome.get("passed"):
        return "bad"
    sub, surv = outcome.get("submitted"), outcome.get("survivors")
    if isinstance(sub, int) and isinstance(surv, int) and surv < sub:
        return "part"
    return "ok"


def _retried_at(t, items, *, _idx=None):
    """When the client took the same task again (it re-joins its task after a restart), else never."""
    if _idx is not None:
        ts_list = _idx.tasks_by_id.get(t.get("taskId"))
        if not ts_list:
            return float("inf")
        pos = bisect.bisect_right(ts_list, t["ts"])
        return ts_list[pos] if pos < len(ts_list) else float("inf")
    return next((e["ts"] for e in items if e.get("kind") == "task" and e.get("taskId") == t.get("taskId")
                 and e["ts"] > t["ts"]), float("inf"))


def _reached_upload(t, items, *, _idx=None):
    if _idx is not None:
        pos = bisect.bisect_right(_idx.all_task_ts, t["ts"])
        nxt = _idx.all_task_ts[pos] if pos < len(_idx.all_task_ts) else float("inf")
        lo = bisect.bisect_right(_idx.upload_ts, t["ts"])
        hi = bisect.bisect_left(_idx.upload_ts, nxt) if nxt != float("inf") else len(_idx.upload_ts)
        return lo < hi
    nxt = next((e["ts"] for e in items if e.get("kind") == "task" and e["ts"] > t["ts"]), float("inf"))
    return any(e.get("kind") == "status" and e.get("s") == "uploading" and t["ts"] < e["ts"] < nxt for e in items)


NO_RESULT_S = 3 * 3600   # a pool settles well before this; an upload still without a result is "unk"


def task_result(t, items, now=None, *, _idx=None):
    """ok / part / bad / pend / unk / abort for a finished task, from its upload result and its pool's
    outcome. A try that never reached the upload is abort whatever its pool did: the pool's result isn't
    about it. An upload whose result hasn't turned up NO_RESULT_S later is unk (not found)."""
    pool = t.get("pool")
    until = _retried_at(t, items, _idx=_idx)
    if _idx is not None:
        tid = t.get("taskId")
        ends = _idx.task_ends_by_id.get(tid)
        end = None
        if ends:
            ts_list = _idx.task_end_ts_by_id[tid]
            pos = bisect.bisect_left(ts_list, t["ts"])
            if pos < len(ends) and ts_list[pos] < until:
                end = ends[pos]
    else:
        end = next((e for e in items if e.get("kind") == "task_end" and e.get("taskId") == t.get("taskId")
                    and t["ts"] <= e["ts"] < until), None)
    if end is not None and end.get("result") != "submitted":
        return "bad"
    if end is not None and (t.get("canaryTrackId") or end.get("canaryTrackId")):
        # Canary solo tasks are verified and accepted synchronously on /fl/submit HTTP 200
        # and do not emit canonical /api/public_log pool_passed events.
        return "ok"
    if end is None and not _reached_upload(t, items, _idx=_idx):
        return "abort"
    if _idx is not None:
        outcome = _idx.first_outcome_by_pool.get(pool) if pool else None
        if outcome is not None:
            return outcome_kind(outcome)
    else:
        for e in items:
            if e.get("kind") == "outcome" and pool and e.get("pool") == pool:
                return outcome_kind(e)
    if end is not None:
        return "unk" if now is not None and now - end["ts"] > NO_RESULT_S else "pend"
    return "abort"


def _still_sending(t, items, now, *, _idx=None):
    """The upload started and nothing has ended it yet: no result, no later task, no stop or restart.
    The client keeps retrying in the background and takes no new work until the coordinator has it."""
    if _idx is not None:
        pos = bisect.bisect_right(_idx.upload_ts, t["ts"])
        up = _idx.upload_ts[pos] if pos < len(_idx.upload_ts) else None
        if up is None or now - up > NO_RESULT_S:
            return False
        if bisect.bisect_right(_idx.all_task_ts, t["ts"]) < len(_idx.all_task_ts):
            return False
        if bisect.bisect_right(_idx.stop_status_ts, t["ts"]) < len(_idx.stop_status_ts):
            return False
        end_ts = _idx.task_end_ts_by_id.get(t.get("taskId"))
        if end_ts and bisect.bisect_right(end_ts, t["ts"]) < len(end_ts):
            return False
        return True
    up = next((e["ts"] for e in items if e.get("kind") == "status" and e.get("s") == "uploading" and e["ts"] > t["ts"]), None)
    if up is None or now - up > NO_RESULT_S:
        return False
    return not any(e["ts"] > t["ts"] and (e.get("kind") == "task"
                                          or (e.get("kind") == "task_end" and e.get("taskId") == t.get("taskId"))
                                          or (e.get("kind") == "status" and e.get("s") in ("idle", "off")))
                   for e in items)


def _unsettled_upload(t, items, s, e, now, *, _idx=None):
    """send while the upload is still going, pend when it reached the upload and then nothing came back."""
    if _idx is not None:
        if bisect.bisect_right(_idx.upload_ts, s) >= bisect.bisect_right(_idx.upload_ts, e):
            return None
        return "send" if _still_sending(t, items, now, _idx=_idx) else "pend"
    if not any(x.get("kind") == "status" and x.get("s") == "uploading" and s < x["ts"] <= e for x in items):
        return None
    return "send" if _still_sending(t, items, now) else "pend"


def build_prev(items, now, cur_task=None, *, _idx=None):
    """The last task we delivered before the running one, for the cross-check and counted steps: its pool
    usually settles while the next task trains. {taskId, chunk, k}, or None when the newest upload of
    another task failed or is older than NO_RESULT_S."""
    idx = _idx if _idx is not None else _JournalIndex(items)
    for end in reversed([e for e in items if e.get("kind") == "task_end"]):
        if now - end["ts"] > NO_RESULT_S:
            return None
        if cur_task is not None and end.get("taskId") == cur_task:
            continue
        if end.get("result") != "submitted":
            return None
        t = next((e for e in reversed(items) if e.get("kind") == "task" and e.get("taskId") == end.get("taskId")
                  and e["ts"] <= end["ts"]), None)
        if t is None:
            return None
        return {"taskId": t.get("taskId"), "chunk": t.get("chunk"), "k": task_result(t, items, now, _idx=idx)}
    return None


def build_strip(items, now, window=WINDOW_S, *, _idx=None):
    idx = _idx if _idx is not None else _JournalIndex(items)
    lo = now - window
    segs, busy, accepted, discarded = [], 0.0, 0, 0
    spans = task_intervals(items, now, _idx=idx)
    for t, s, e, ended in spans:
        if e < lo:
            continue
        k = task_result(t, items, now, _idx=idx) if ended else "run"
        cut = k == "abort" and round_cut(items, s, e, _idx=idx)
        if cut:
            k = "bad"
        if k == "abort":
            k = _unsettled_upload(t, items, s, e, now, _idx=idx) or k
        seg = {"s": max(s, lo), "e": e, "k": k, "chunk": t.get("chunk")}
        if k == "bad":
            seg["why"] = "Round ended first" if cut else short_reason(t, items, _idx=idx)
        segs.append(seg)
        busy += e - max(s, lo)
        accepted += k == "ok"
        discarded += k == "bad"
    # waiting time outside tasks, and how long the client was running at all
    st = idx.statuses
    ordered_spans = (
        len(spans) <= 1
        or all(spans[j][1] <= spans[j + 1][1] and spans[j][2] <= spans[j + 1][2]
               for j in range(len(spans) - 1))
    )
    span_ends = [te_ for _, _, te_, _ in spans] if ordered_spans else None
    running = 0.0
    for i, s in enumerate(st):
        a, b = s["ts"], (st[i + 1]["ts"] if i + 1 < len(st) else now)
        a, b = max(a, lo), min(b, now)
        if b <= a or s.get("s") in ("idle", "off"):
            continue
        running += b - a
        if s.get("s") != "waiting":
            continue
        if ordered_spans:
            j = bisect.bisect_right(span_ends, a)
            while j < len(spans) and spans[j][1] < b:
                _, ts_, te_, _ = spans[j]
                if te_ > a:
                    if ts_ > a:
                        b = min(b, ts_)
                    else:
                        a = max(a, te_)
                j += 1
        else:
            for _, ts_, te_, _ in spans:          # trim the wait to the part outside every task
                if ts_ < b and te_ > a:
                    if ts_ > a:
                        b = min(b, ts_)
                    else:
                        a = max(a, te_)
        if b - a >= 60:
            segs.append({"s": a, "e": b, "k": "wait"})
    segs.sort(key=lambda x: x["s"])
    return {"from": lo, "to": now, "segs": segs, "accepted": accepted, "discarded": discarded,
            "busy": round(min(1.0, busy / running), 3) if running > 300 else None}


WAIT_SHOWN_S = 5 * 60


def build_activity(items, now=None, limit=60, *, _idx=None):
    """Newest first. Uploads drop out once their pool has a result; waits show when they last 5 min or more."""
    now = time.time() if now is None else now
    idx = _idx if _idx is not None else _JournalIndex(items)
    out = []
    chunks = {e.get("taskId"): e.get("chunk") for e in idx.tasks}
    pools = {e.get("taskId"): e.get("pool") for e in idx.tasks}
    canary_tracks = {e.get("taskId"): e.get("canaryTrackId") for e in idx.tasks if e.get("canaryTrackId")}
    settled = set(idx.first_outcome_by_pool)
    last_try = {e.get("pool"): e for e in idx.tasks if e.get("pool")}
    statuses = idx.statuses
    running = {t.get("taskId") for t, _, _, ended in task_intervals(items, now, _idx=idx) if not ended}
    etas = {e.get("taskId"): e.get("min") for e in items if e.get("kind") == "eta"}
    for e in items:
        k = e.get("kind")
        if k == "task":
            # three lines per task: paired in a pool, weights downloaded, training started
            dl = e.get("dl_s")
            if isinstance(e.get("poolSize"), int) and e["poolSize"] > 1:
                out.append({"ts": e["ts"] - dl if isinstance(dl, (int, float)) else e["ts"] - 0.002, "k": "info",
                            "a": "Paired with " + paired_with(e.get("peers"), e["poolSize"]),
                            "b": f"pool {str(e.get('pool') or '').rsplit('_', 1)[-1]}" if e.get("pool") else ""})
            if isinstance(dl, (int, float)):
                size = f"{e['dl_mb'] / 1000:.1f} GB in " if isinstance(e.get("dl_mb"), (int, float)) and e["dl_mb"] > 0 else ""
                out.append({"ts": e["ts"] - 0.001, "k": "info",
                            "a": f"Weights for round {e['round']:,} ready" if isinstance(e.get("round"), int) else "Weights ready",
                            "b": f"{size}{round(dl)} s"})
            b = f"{e.get('steps')} steps" if e.get("steps") else ""
            if e.get("taskId") in running and etas.get(e.get("taskId")):
                b += f", about {etas[e.get('taskId')]} min"
            out.append({"ts": e["ts"], "k": "info", "a": f"Training chunk {e.get('chunk'):,}" if isinstance(e.get("chunk"), int) else "Training",
                        "b": b})
        elif k == "task_end":
            c = chunks.get(e.get("taskId"))
            name = f"chunk {c:,}" if isinstance(c, int) else "this task"
            if e.get("result") == "submitted":
                ctrack = e.get("canaryTrackId") or canary_tracks.get(e.get("taskId"))
                if ctrack:
                    out.append({"ts": e["ts"], "k": "ok", "a": f"{name[0].upper() + name[1:]} accepted",
                                "b": f"canary ({ctrack})"})
                elif pools.get(e.get("taskId")) not in settled:
                    out.append({"ts": e["ts"], "k": "info", "a": f"Uploaded {name}",
                                "b": "no result found" if now - e["ts"] > NO_RESULT_S else "waiting for the cross-check"})
            elif e.get("result") == "not_counted":
                out.append({"ts": e["ts"], "k": "bad", "a": f"{name[0].upper() + name[1:]} not counted", "b": e.get("detail") or ""})
            else:
                out.append({"ts": e["ts"], "k": "bad", "a": f"{name[0].upper() + name[1:]} lost", "b": e.get("detail") or ""})
        elif k == "outcome":
            if e.get("pool") in last_try and task_result(last_try[e["pool"]], items, _idx=idx) == "abort":
                continue                      # our result never reached that pool
            c = e.get("chunk")
            name = f"Chunk {c:,}" if isinstance(c, int) else "Your task"
            kind = outcome_kind(e)
            if kind == "ok":
                partners = [p for p in (e.get("partners") or []) if p]
                b = "cross-check passed" + (" with " + ", ".join(partners[:3]) if partners else "")
                if isinstance(e.get("round"), int):
                    b += f", round {e['round']:,}"
                out.append({"ts": e["ts"], "k": "ok", "a": f"{name} accepted", "b": b})
            elif kind == "part":
                out.append({"ts": e["ts"], "k": "info", "a": f"Your pool passed, {e.get('survivors')} of {e.get('submitted')} results kept",
                            "b": f"chunk {c:,}" if isinstance(c, int) else ""})
            else:
                out.append({"ts": e["ts"], "k": "bad", "a": f"{name} discarded", "b": discard_reason(e)})
        elif k == "log":
            out.append({"ts": e["ts"], "k": e.get("k", "info"), "a": e.get("text", "")[:120], "b": ""})
    # network retries: one line per burst instead of one per retry
    net = [e for e in items if e.get("kind") == "net"]
    groups = []
    for e in net:
        if groups and e["ts"] - groups[-1][-1]["ts"] <= NET_GAP_S:
            groups[-1].append(e)
        else:
            groups.append([e])
    for g in groups:
        whys = [e.get("why") or "" for e in g]
        common = max(set(whys), key=whys.count)
        out.append({"ts": g[0]["ts"], "k": "info",
                    "a": "Server slow to answer" if all(w == "read timed out" for w in whys) else "Connection trouble",
                    "b": f"{len(g)} retr{'y' if len(g) == 1 else 'ies'}, {common}"})
    # one entry per stretch of waiting, from its first 'waiting' to the next other status
    i = 0
    while i < len(statuses):
        if statuses[i].get("s") != "waiting":
            i += 1
            continue
        start = statuses[i]["ts"]
        while i < len(statuses) and statuses[i].get("s") == "waiting":
            i += 1
        end = statuses[i]["ts"] if i < len(statuses) else now
        if end - start >= WAIT_SHOWN_S:
            mins = f"{round((end - start) / 60)} min" + ("" if i < len(statuses) else " so far")
            wn_lo = bisect.bisect_left(idx.waitnote_ts, start)
            wn_hi = bisect.bisect_right(idx.waitnote_ts, end)
            notes = [n.get("text", "") for n in idx.waitnotes_by_ts[wn_lo:wn_hi]]
            if any("matchmaking" in n for n in notes):
                out.append({"ts": start, "k": "wait", "a": "Waiting for a partner", "b": f"no GPU with matching hardware free, {mins}"})
            else:
                out.append({"ts": start, "k": "wait", "a": "Waiting for a task", "b": mins})
    out.sort(key=lambda x: x["ts"], reverse=True)
    return out[:limit]


def round_cut(items, s, e, *, _idx=None):
    """True when the client logged that the round ended under a task that ran from s to e."""
    if _idx is not None:
        return bisect.bisect_right(_idx.round_cut_ts, s) < bisect.bisect_right(_idx.round_cut_ts, e + 5)
    return any(x.get("kind") == "log" and s < x["ts"] <= e + 5 and ROUND_CUT_RE.match(str(x.get("text") or ""))
               for x in items)


def short_gpu(name):
    """'NVIDIA GeForce RTX 3060' -> 'RTX 3060', 'Intel(R) Arc(TM) A770 Graphics' -> 'Arc A770'."""
    n = re.sub(r"\((R|TM)\)", "", str(name or ""))
    n = re.sub(r"^\s*(NVIDIA\s+)?(GeForce\s+)?", "", n, flags=re.I)
    n = re.sub(r"^(AMD|Intel)\s+", "", n, flags=re.I)
    n = re.sub(r"\s+Graphics$", "", n, flags=re.I)
    return re.sub(r"\s+", " ", n).strip()


def _article(name):
    first = name.split()[0] if name.split() else name
    if first and not any(ch.islower() for ch in first):   # read letter by letter: an RTX, a GTX, an A100
        return "an" if first[0].upper() in "AEFHILMNORSX" else "a"
    return "an" if first[:1].lower() in "aeiou" else "a"


def paired_with(peers, pool_size):
    """Who shares the task: 'an RTX 3060', 'an RTX 4090 and 1 other GPU', or None when alone.
    peers are the GPU names the coordinator sends (shardConfig.peerGpus); older coordinators send
    none, and then only the count is known."""
    n = pool_size - 1 if isinstance(pool_size, int) and pool_size > 1 else len(peers or [])
    if n <= 0:
        return None
    names = [x for x in (short_gpu(p) for p in (peers or [])) if x][:n]
    parts = [f"{_article(x)} {x}" for x in names]
    unknown = n - len(parts)
    if unknown:
        parts.append(f"{unknown} other GPU{'' if unknown == 1 else 's'}")
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def short_reason(t, items, *, _idx=None):
    """A few words for the label over a discarded task in the strip."""
    if _idx is not None:
        end = _idx.first_task_end_by_id.get(t.get("taskId"))
    else:
        end = next((e for e in items if e.get("kind") == "task_end" and e.get("taskId") == t.get("taskId")), None)
    if end is not None and end.get("result") == "not_counted":
        return "Not counted"
    if end is not None and end.get("result") != "submitted":
        return "Upload failed"
    if _idx is not None:
        o = _idx.first_outcome_by_pool.get(t.get("pool")) if t.get("pool") else None
    else:
        o = next((e for e in items if e.get("kind") == "outcome" and t.get("pool") and e.get("pool") == t.get("pool")), None)
    reason = str((o or {}).get("reason") or "")
    closed_by = str((o or {}).get("closed_by") or "")
    if reason == "missing_peer":
        return "Round ended first" if closed_by == "round_end" else "Partner didn't finish"
    if reason == "cross_check":
        return "Results didn't match"
    if reason == "memory":
        return "Server busy"
    if reason.startswith("adaptive_solo:"):
        return "Solo check failed"
    clients, submitted = (o or {}).get("clients"), (o or {}).get("submitted")
    if isinstance(clients, int) and isinstance(submitted, int):
        return "Partner didn't finish" if submitted < clients else "Results didn't match"
    return "Cross-check failed"


def discard_reason(outcome):
    reason = str(outcome.get("reason") or "")
    closed_by = str(outcome.get("closed_by") or "")
    if reason == "missing_peer":
        if closed_by == "round_end":
            return "the round ended before your partner finished"
        return "your partner didn't deliver"
    if reason == "cross_check":
        return "the results in the pool didn't match"
    if reason == "memory":
        return "the coordinator ran short of memory while checking the pool"
    if reason.startswith("adaptive_solo:"):
        return "the solo sanity check didn't pass"
    clients, submitted = outcome.get("clients"), outcome.get("submitted")
    if isinstance(clients, int) and isinstance(submitted, int) and submitted < clients:
        return "your partner didn't deliver"
    if isinstance(clients, int) and isinstance(submitted, int) and submitted >= clients:
        return "the results in the pool didn't match"
    return "the cross-check didn't pass"


LAST_SHOW_S = 10 * 60   # the result banner stays this long; the activity list keeps it after that
OUTCOME_LOOKBACK_S = 24 * 3600   # a delivered task's result may come in while the client is closed


def build_last(items, now=None, *, _idx=None):
    """The newest task whose pool has a public outcome: {ts, chunk, k, why}. Pools we never delivered
    to are skipped, and nothing is returned once the newest result is LAST_SHOW_S old."""
    idx = _idx if _idx is not None else _JournalIndex(items)
    tasks = {e.get("pool"): e for e in idx.tasks if e.get("pool")}
    for o in reversed(idx.outcomes):
        if now is not None and now - o["ts"] > LAST_SHOW_S:
            return None
        t = tasks.get(o.get("pool"))
        k = task_result(t, items, _idx=idx) if t is not None else outcome_kind(o)
        if k == "abort":
            continue
        if k == "bad":
            end = idx.first_task_end_by_id.get(t.get("taskId")) if t is not None else None
            why = "the upload didn't reach the server" if end is not None and end.get("result") != "submitted" else discard_reason(o)
        elif k == "part":
            why = f"{o.get('survivors')} of {o.get('submitted')} results kept"
        else:
            why = None
        return {"ts": o["ts"], "chunk": o.get("chunk"), "k": k, "why": why}
    return None


def build_epoch(ds, items):
    if not isinstance(ds, dict):
        return None
    size = int(ds.get("permutationSize") or ds.get("totalChunks") or 0)
    if size <= 0:
        return None
    done = max(0, int(ds.get("consumedThroughPos", -1)) + 1)
    assigned = max(done, int(ds.get("permutationProgress") or done))
    epoch = ds.get("currentEpoch")
    mine = sum(1 for e in items if e.get("kind") == "outcome" and outcome_kind(e) == "ok" and e.get("epoch") == epoch)
    return {"n": epoch, "size": size, "done": min(done, size), "assigned": min(assigned, size),
            "cells": EPOCH_CELLS, "mine": mine}


def build_rank(rows, me):
    if not me or not isinstance(rows, list):
        return None
    rows = sorted([r for r in rows if isinstance(r, dict)], key=lambda r: -(r.get("tokens") or 0))
    idx = next((i for i, r in enumerate(rows) if same_user(r.get("username"), me)), None)
    if idx is None:
        return {"rank": None, "of": len(rows), "rows": [], "next": None}
    lo, hi = max(0, idx - 2), min(len(rows), idx + 2)
    view = [{"r": i + 1, "name": rows[i].get("username"), "tokens": rows[i].get("tokens", 0),
             "subs": rows[i].get("submissions", 0), "me": i == idx} for i in range(lo, hi)]
    nxt = None
    if idx > 0:
        mine = rows[idx]
        gap = (rows[idx - 1].get("tokens") or 0) - (mine.get("tokens") or 0)
        per = (mine.get("tokens") or 0) / max(1, mine.get("submissions") or 0) if mine.get("submissions") else None
        nxt = {"name": rows[idx - 1].get("username"), "gap_tokens": gap,
               "gap_tasks": (int(gap // per) + 1) if per else None}
    return {"rank": idx + 1, "of": len(rows), "rows": view, "next": nxt}


def period_seconds(mode, now):
    """Length of a leaderboard period up to now: "today" runs from 00:00 UTC, "week" is the six
    UTC days before it plus today, as the server's days=7 sums them. Today counts as one hour at
    least: results are credited when they arrive, so work done before midnight would make the
    first minutes look far too fast."""
    midnight = dt.datetime.fromtimestamp(now, dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    today = now - midnight.timestamp()
    return max(3600.0, today) if mode == "today" else 6 * 86400 + today


def build_board(rows, me, tok_key, n_key, top=100, seconds=None):
    """Leaderboard page: the top rows by tokens (the server's own order), with you marked, and your
    own row apart when you are below the top. Rows with no tokens at all are left out.
    With `seconds`, the length of the period, each row also gets its average tokens per second
    and the board a total for everyone, so steady work over the whole period shows."""
    if not isinstance(rows, list):
        return None
    rows = sorted([r for r in rows if isinstance(r, dict) and (r.get(tok_key) or 0) > 0],
                  key=lambda r: -(r.get(tok_key) or 0))

    def row(i):
        r = rows[i]
        out = {"r": i + 1, "name": r.get("username"), "tokens": r.get(tok_key) or 0,
               "n": r.get(n_key) or 0, "me": bool(me) and same_user(r.get("username"), me),
               "power": bool(r.get("power"))}
        if seconds:
            out["rate"] = out["tokens"] / seconds
        return out
    out = [row(i) for i in range(min(top, len(rows)))]
    idx = next((i for i, r in enumerate(rows) if me and same_user(r.get("username"), me)), None)
    board = {"rows": out, "of": len(rows), "me": row(idx) if idx is not None and idx >= top else None}
    if seconds:
        tokens = sum(r.get(tok_key) or 0 for r in rows)
        steps = sum(s for s in (r.get("steps") for r in rows) if isinstance(s, (int, float)))
        board["total"] = {"tokens": tokens, "steps": steps, "rate": tokens / seconds, "stepsRate": steps / seconds}
    return board


def build_goal(total_tokens, week_tokens, now, goal=GOAL_TOKENS):
    """When the planned tokens would be done at the pace of the last seven days (the server's days=7
    total over the same period as the Weekly board); `now` is when that total was fetched.
    None without a total, or without a pace while the goal is still ahead. A goal more than
    GOAL_HORIZON_S away gets no date, only "far"."""
    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if not num(total_tokens):
        return None
    pace = week_tokens / period_seconds("week", now) if num(week_tokens) and week_tokens > 0 else None
    reached = total_tokens >= goal
    if pace is None and not reached:
        return None
    left = None if reached else (goal - total_tokens) / pace
    far = left is not None and left > GOAL_HORIZON_S
    return {"goal": goal, "done": total_tokens, "perDay": pace * 86400 if pace else None,
            "at": None if reached or far else now + left, "reached": reached, "far": far}


ARCH_NAMES = {"pascal": "Pascal", "turing": "Turing", "ampere": "Ampere", "ada": "Ada", "hopper": "Hopper",
              "blackwell_rtx": "Blackwell RTX", "blackwell_dc": "Blackwell DC", "volta": "Volta",
              "rdna4": "RDNA 4 (RX 9000)", "rdna3": "RDNA 3 (RX 7000)", "rdna2": "RDNA 2 (RX 6000)",
              "rdna1": "RDNA 1 (RX 5000)", "polaris": "Polaris (RX 400/500)", "vega": "Vega",
              "cdna3": "CDNA 3 (MI300)", "cdna2": "CDNA 2 (MI200)", "cdna1": "CDNA 1 (MI100)",
              "amd_igpu": "Integrated graphics"}
BACKEND_NAMES = {"CUDA": "CUDA", "ROCM": "ROCm", "MPS": "Apple MPS", "CPU": "CPU", "XPU": "Intel XPU",
                 "DIRECTML": "DirectML"}


def build_hardware(breakdown):
    """matchmaking.poolBreakdown ('CUDA-bf16-ada': {training, clients, ...}) as readable rows,
    the most GPUs first. Clients are counted under their own card family; a mixed pool's
    status is counted once, under its first member's family."""
    out = []
    for key, v in (breakdown or {}).items():
        if not isinstance(v, dict):
            continue
        parts = str(key).split("-", 2)
        backend = BACKEND_NAMES.get(parts[0].upper(), parts[0]) if parts else str(key)
        label = [backend] + parts[1:2]
        arch = parts[2] if len(parts) > 2 else ""
        if arch and arch not in ("unknown", "rocm", parts[0].lower()):
            label.append(ARCH_NAMES.get(arch, arch.replace("_", " ").title()))
        out.append({"key": key, "label": ", ".join(label), "pools": v.get("training") or 0,
                    "forming": v.get("forming") or 0, "gpus": v.get("clients") or 0})
    out.sort(key=lambda h: (-h["gpus"], h["label"]))
    return out


def build_tasks(items, now, limit=60, *, _idx=None):
    """Contributions page: every task in the journal, newest first, with its result and how long it took."""
    idx = _idx if _idx is not None else _JournalIndex(items)
    spans = task_intervals(items, now, _idx=idx)
    if limit is not None:
        spans = spans[-limit:] if limit > 0 else []
    out = []
    for t, s, e, ended in spans:
        k = task_result(t, items, now, _idx=idx) if ended else "run"
        if k == "abort" and round_cut(items, s, e, _idx=idx):
            k = "bad"
        if k == "abort":
            k = _unsettled_upload(t, items, s, e, now, _idx=idx) or k
        out.append({"ts": s, "chunk": t.get("chunk"), "pool": t.get("pool"), "steps": t.get("steps"),
                    "round": t.get("round"), "k": k, "dur": round(e - s)})
    out.reverse()
    return out


def build_rounds(body, limit=None):
    """The network's loss per merged round (mean, and the spread between pools), oldest first."""
    rounds = body.get("rounds") if isinstance(body, dict) else body
    out = []
    for r in rounds or []:
        if isinstance(r, dict) and isinstance(r.get("loss"), (int, float)):
            out.append({"round": r.get("round"), "ts": r.get("ts"), "loss": r["loss"],
                        "lo": r.get("lossMin"), "hi": r.get("lossMax"), "deltas": r.get("deltas")})
    out.sort(key=lambda r: r["ts"] or 0)
    return out if limit is None else out[-limit:]


PENDING_SHOW = 210   # the overview's grid: 7 rows of 30 squares at most; the count above it is the full one


def build_pending(body, items, show=PENDING_SHOW):
    """The next model update: the cross-checked pool results the server took in after its last merge,
    oldest first, with how many an update usually takes (the middle of the last six merges) and which
    are ours. The server's results carry no pool id, but an outcome the coordinator sent us has the
    same timestamp as the result it made (both are the server's), so ours are matched on that."""
    if not isinstance(body, dict):
        return None
    merged = sorted((r for r in body.get("rounds") or []
                     if isinstance(r, dict) and isinstance(r.get("ts"), (int, float))), key=lambda r: r["ts"])
    pools = [p for p in body.get("pools") or [] if isinstance(p, dict) and isinstance(p.get("ts"), (int, float))]
    if not merged:
        return None
    since = merged[-1]["ts"]
    new = sorted((p for p in pools if p["ts"] > since), key=lambda p: p["ts"])
    per_round = {}
    for p in pools:
        per_round[p.get("round")] = per_round.get(p.get("round"), 0) + 1
    counts = sorted(per_round.get(r.get("round"), 0) for r in merged[-6:])
    usual = counts[len(counts) // 2] or None
    ours = {int(e["ts"]) for e in items if e.get("kind") == "outcome" and isinstance(e.get("ts"), (int, float))
            and e["ts"] > since and outcome_kind(e) in ("ok", "part")}
    shown = new[-show:]
    res = [{"ts": p["ts"], "loss": p.get("loss") if isinstance(p.get("loss"), (int, float)) else None,
            "mine": int(p["ts"]) in ours} for p in shown]
    return {"since": since, "n": len(new), "usual": usual, "results": res,
            "mine": sum(1 for p in new if int(p["ts"]) in ours)}


def merged_tokens(body, items, lo, hi):
    """Tokens of our accepted results from lo to hi, split into those already in the model (the server
    merged them) and those waiting for its next merge. The server's result for a pool carries the
    tokens and the same timestamp as the outcome the coordinator sent us, so they are matched on that.
    None until the server's list is in."""
    if not isinstance(body, dict):
        return None
    merged_at = max((r["ts"] for r in body.get("rounds") or []
                     if isinstance(r, dict) and isinstance(r.get("ts"), (int, float))), default=None)
    tok = {int(p["ts"]): p["tokens"] for p in body.get("pools") or []
           if isinstance(p, dict) and isinstance(p.get("ts"), (int, float)) and isinstance(p.get("tokens"), int)}
    out = {"merged": 0, "waiting": 0}
    for e in items:
        if e.get("kind") != "outcome" or not isinstance(e.get("ts"), (int, float)) or not lo <= e["ts"] <= hi:
            continue
        if outcome_kind(e) != "ok" or int(e["ts"]) not in tok:
            continue
        out["merged" if merged_at is not None and e["ts"] <= merged_at else "waiting"] += tok[int(e["ts"])]
    return out


def build_streak(per_day, today):
    """per_day: {'YYYY-MM-DD': submissions}; days without data count as 0."""
    days = [(today - dt.timedelta(days=i)).isoformat() for i in range(STREAK_DAYS - 1, -1, -1)]
    seq = [{"d": d, "n": int(per_day.get(d) or 0)} for d in days]
    cur = 0
    i = len(seq) - 1
    if seq[i]["n"] == 0:
        i -= 1                                  # today isn't over: yesterday's streak is still alive
    while i >= 0 and seq[i]["n"] > 0:
        cur += 1
        i -= 1
    best, run, best_end = 0, 0, None
    for d in seq:
        run = run + 1 if d["n"] > 0 else 0
        if run > best:
            best, best_end = run, d["d"]
    month = dt.date.fromisoformat(best_end).strftime("%B") if best_end else None
    return {"days": seq, "cur": cur, "best": best, "bestMonth": month, "today": seq[-1]["n"]}


def parse_gpu_query(text, uuid=None, index=0):
    """Memory in use and temperature of one GPU from
    `nvidia-smi --query-gpu=uuid,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits`.

    The card is found by `uuid` (torch's, with or without the "GPU-" prefix) because nvidia-smi may list
    the cards in another order than CUDA does; with no uuid, `index` picks it. Fields the driver does
    not report ("[N/A]") are left out. None when nothing usable is there, never another card's numbers."""
    rows = [[c.strip() for c in line.split(",")] for line in (text or "").splitlines()]
    rows = [r for r in rows if len(r) >= 4 and r[0].upper().startswith("GPU-")]
    if not rows:
        return None
    if uuid:
        want = str(uuid).lower().removeprefix("gpu-")
        row = next((r for r in rows if r[0].lower().removeprefix("gpu-") == want), None)
        if row is None and len(rows) > 1:
            return None
        row = row or rows[0]
    elif len(rows) == 1:
        row = rows[0]
    elif 0 <= index < len(rows):
        row = rows[index]
    else:
        return None

    def num(x):
        try:
            return float(x)
        except ValueError:
            return None
    used, total, temp = num(row[1]), num(row[2]), num(row[3])
    out = {}
    if used is not None and total:
        out["used_gb"] = round(used / 1024, 1)
        out["total_gb"] = round(total / 1024, 1)
    if temp is not None:
        out["temp_c"] = round(temp)
    return out or None


def parse_rocm_temp(text, index=0):
    """Edge temperature of one GPU from `rocm-smi --showtemp`, whose lines look like
    `GPU[0]          : Management temperature (Sensor edge): 42.0°C` (junction and mem follow),
    or the older `GPU[0] : Temperature (Sensor edge) (C): 42.0 c` (unit in the label, number after
    the last colon). The edge sensor is the headline figure, the counterpart of nvidia-smi's
    temperature.gpu; with no edge line, the first reading for that GPU. None when nothing usable
    is there."""
    edge, first = None, None
    prefix = re.compile(rf"\s*GPU\[{int(index)}\]\s*:")
    for line in (text or "").splitlines():
        if not prefix.match(line):
            continue
        tail = line.rsplit(":", 1)[-1]
        m = re.search(r"-?\d+(?:\.\d+)?", tail)
        if not m:
            continue
        val = round(float(m.group()))
        if first is None:
            first = val
        if "edge" in line.lower():
            edge = val
            break
    temp = edge if edge is not None else first
    return {"temp_c": temp} if temp is not None else None


def parse_hwmon_temp(pairs):
    """Temperature from hwmon sensors as (label, millidegrees) pairs, the shape the Linux
    i915/xe driver exposes for Intel GPUs under /sys/class/drm/cardN/device/hwmon. An edge/core/
    gpu/package sensor is the headline figure; with none of those labels, the first reading.
    None when there is no usable reading."""
    vals = []
    for label, milli in pairs or []:
        try: vals.append((str(label), float(milli) / 1000))
        except (TypeError, ValueError): pass
    for want in ("edge", "core", "gpu", "package"):
        for label, v in vals:
            if want in label.lower(): return {"temp_c": round(v)}
    return {"temp_c": round(vals[0][1])} if vals else None


def build_preds(items, today):
    by_day = {}
    for e in items:
        if e.get("kind") == "pred" and e.get("total"):
            d = dt.date.fromtimestamp(e["ts"]).isoformat()
            r, t = by_day.get(d, (0, 0))
            by_day[d] = (r + e.get("right", 0), t + e["total"])
    if not by_day:
        return None
    first = min(by_day)
    td = by_day.get(today.isoformat())
    return {"today": round(td[0] / td[1], 3) if td else None,
            "first": round(by_day[first][0] / by_day[first][1], 3) if first != today.isoformat() else None,
            "firstDay": first}


# ---------- live object ----------

class Dash:
    def __init__(self, ckpt_dir, push, server_fn, user_fn):
        self.dir = Path(ckpt_dir)
        self.journal = Journal(self.dir / "dash_journal.jsonl")
        self.journal.add("start")
        self.cache_path = self.dir / "dash_cache.json"
        self.cache = self._load_cache()
        self.push, self.server_fn, self.user_fn = push, server_fn, user_fn
        self.cur = None
        self.status = None
        self.net = self.epoch_ds = None
        self.daily_rows = None
        self.alltime_rows = None
        self.week_rows = None
        self.week_total = None
        self.daily_at = self.week_at = None     # when those rows were fetched: their periods end then
        self.week_limit = None                  # rows asked for last time: 1 without an account
        self.rounds = []
        self.loss_body = None           # full /api/loss_history as last fetched, for merged-token totals
        self.pending_body = None        # short /api/loss_history refreshed every minute, for the activity grid
        self._stop = threading.Event()
        self._kick = threading.Event()
        self._poll_now = False
        self._state_lock = threading.Lock()     # guards observe() / snapshot() state (cur, status, _dl, ...)
        self._cache_lock = threading.Lock()     # the history thread and the poller both write the cache
        self._past_thread = None
        self._thread = None
        self._last_pred = 0.0
        self._dl = None                 # the current or last weight download: {from, bytes} then {s, bytes, at}
        self._last_waitnote = None
        self._last_push = 0.0
        self._t = {"daily": 0.0, "alltime": 0.0, "past": 0.0, "rounds": 0.0, "week": 0.0, "pending": 0.0}
        self._fails = {}                # consecutive poll failures per endpoint, for retry backoff

    def _load_cache(self):
        try:
            with open(self.cache_path, encoding="utf-8") as f:
                c = json.load(f)
                return c if isinstance(c, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_cache(self):
        """Call with _cache_lock held."""
        try:
            tmp = self.cache_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.cache, f)
            tmp.replace(self.cache_path)
        except OSError:
            pass

    # events from the client (any thread)
    def observe(self, ev, data):
        try:
            if ev == "status":
                with self._state_lock:
                    if data == self.status:
                        return
                    self.status = data
                    self._last_waitnote = None
                    now = time.time()
                    if data == "downloading":
                        self._dl = {"from": now, "bytes": None}
                    elif self._dl and "s" not in self._dl:
                        # the download ends at the first other status; the 'task' event that follows takes it
                        self._dl = {"s": round(now - self._dl["from"]), "bytes": self._dl.get("bytes"), "at": now}
                self.journal.add("status", s=data)
                self._soon()
            elif ev == "overlay_progress" and isinstance(data, dict):
                total = data.get("total")
                if isinstance(total, (int, float)) and total > 0:
                    with self._state_lock:
                        if self._dl and "s" not in self._dl:
                            self._dl["bytes"] = total
            elif ev == "task" and isinstance(data, dict):
                cur = {k: data.get(k) for k in ("taskId", "pool", "chunk", "steps", "round", "epoch", "poolSize", "peers")}
                if data.get("canaryTrackId"):
                    cur["canaryTrackId"] = data.get("canaryTrackId")
                with self._state_lock:
                    now = time.time()
                    cur["since"] = now
                    dl = self._dl if self._dl and "s" in self._dl and now - self._dl["at"] < 300 else None
                    if dl is not None:
                        cur["dl_s"] = dl["s"]
                        if dl.get("bytes"):
                            cur["dl_mb"] = round(dl["bytes"] / 1e6)
                        self._dl = None
                    self.cur = cur
                    cur_entry = dict(cur)
                self.journal.add("task", **cur_entry)
                self._soon()
            elif ev == "task_end" and isinstance(data, dict):
                self.journal.add("task_end", taskId=data.get("taskId"), result=data.get("result"),
                                 detail=str(data.get("detail") or "")[:160],
                                 **({"canaryTrackId": data.get("canaryTrackId")} if data.get("canaryTrackId") else {}))
                self._soon()
            elif ev in ("stats", "cal_stats") and isinstance(data, dict):
                eta_entry = None
                with self._state_lock:
                    if self.cur is not None:
                        for k in ("step", "target", "time_left", "tps", "loss"):
                            if k in data:
                                self.cur[k] = data[k]
                        step, target, left = data.get("step"), data.get("target"), data.get("time_left")
                        if (ev == "stats" and not self.cur.get("eta") and isinstance(step, (int, float)) and isinstance(target, (int, float))
                                and target > 0 and step >= max(5, 0.05 * target) and isinstance(left, (int, float)) and left > 0):
                            # once the first steps are behind it, the client's own estimate is good enough to show
                            self.cur["eta"] = round((time.time() - self.cur["since"]) / 60 + left)
                            eta_entry = (self.cur.get("taskId"), self.cur["eta"])
                if eta_entry is not None:
                    self.journal.add("eta", taskId=eta_entry[0], min=eta_entry[1])
            elif ev == "login_success":
                with self._state_lock:
                    self._poll_now = True
                self._soon()
            elif ev == "log" and classify_retry(data):
                self.journal.add("net", why=classify_retry(data))
                self._soon()
            elif ev == "log" and str(data).startswith("⏳"):
                text = str(data)[:160]
                changed = False
                with self._state_lock:
                    if text != self._last_waitnote:
                        self._last_waitnote = text
                        changed = True
                if changed:
                    self.journal.add("waitnote", text=text)
            elif ev == "log":
                kind = classify_log(data)
                if kind:
                    self.journal.add("log", k=kind, text=str(data)[:200])
                    self._soon()
            elif ev == "model_preview" and isinstance(data, dict):
                cards = data.get("cards") or []
                if cards:
                    should_add = False
                    with self._state_lock:
                        now = time.time()
                        if now - self._last_pred > 900:
                            self._last_pred = now
                            should_add = True
                    if should_add:
                        self.journal.add("pred", right=sum(1 for c in cards if c.get("match")), total=len(cards))
        except Exception:
            pass

    def _soon(self):
        self._kick.set()

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True, name="crowdgpt-dash")
            self._thread.start()

    def stop(self):
        self._stop.set()
        self._kick.set()

    def _run(self):
        next_poll = 0.0
        while not self._stop.is_set():
            with self._state_lock:
                poll_now = self._poll_now
                if poll_now:
                    self._poll_now = False
            if time.time() >= next_poll or poll_now:
                try:
                    self.poll()
                except Exception:
                    pass
                if self._stop.is_set():
                    break
                next_poll = time.time() + POLL_S
                me = self.user_fn()
                if me and me != "anonymous" and time.time() - self._t["past"] >= PAST_DAYS_EVERY_S:
                    self._start_past_days(me)
            if self._stop.is_set():
                break
            self._push()
            self._kick.wait(timeout=max(1.0, min(POLL_S, next_poll - time.time())))
            self._kick.clear()
            if self._stop.wait(1.0):             # coalesce bursts of events, but exit promptly on stop()
                break

    def _push(self):
        try:
            self.push("dash", self.snapshot())
        except Exception:
            pass

    def _get(self, path, **params):
        srv = (self.server_fn() or "").rstrip("/")
        if not srv or requests is None:
            return None
        r = requests.get(srv + path, params=params or None, timeout=15)
        return r.json() if r.ok else None

    def _mark_poll(self, key, ok, every, now):
        """Record a poll attempt: success starts the normal cooldown, failures back off exponentially up to `every`."""
        if ok:
            self._fails.pop(key, None)
            self._t[key] = now
        else:
            n = min(self._fails.get(key, 0) + 1, 16)
            self._fails[key] = n
            wait = min(every, POLL_S * (2 ** (n - 1)))
            self._t[key] = now - every + wait

    def poll(self):
        if self._stop.is_set():
            return
        now = time.time()
        try:
            stats = self._get("/api/stats")
        except Exception:
            stats = None
        if isinstance(stats, dict):
            mm = stats.get("matchmaking") or {}
            gpus = stats.get("activeGpus")
            tok = stats.get("totalTokens")
            if isinstance(tok, bool) or not isinstance(tok, (int, float)):
                tok = None
            self.net = {"gpus": gpus, "pools": mm.get("trainingPools"), "forming": mm.get("formingPools"),
                        "round": stats.get("currentRound"), "tokens": tok,
                        "step": stats.get("globalStep"), "users": stats.get("totalUsers"),
                        "loss": stats.get("lastLoss"), "hardware": build_hardware(mm.get("poolBreakdown")),
                        "repo": (stats.get("huggingface") or {}).get("repoId")}
            self.epoch_ds = stats.get("datasetStats")
            with self._cache_lock:
                best = self.cache.get("bestGpus") or {}
                if isinstance(gpus, int) and gpus > (best.get("n") or 0):
                    self.cache["bestGpus"] = {"n": gpus, "d": dt.date.today().isoformat()}
                    self._save_cache()
        if self._stop.is_set():
            return
        try:
            self._poll_outcomes()
        except Exception:
            pass
        if self._stop.is_set():
            return
        if now - self._t["rounds"] >= ALLTIME_EVERY_S:
            try:
                body = self._get("/api/loss_history", rounds=20000)
            except Exception:
                body = None
            ok = isinstance(body, (dict, list))
            if ok:
                self.rounds = build_rounds(body)
                if isinstance(body, dict):
                    self.loss_body = {"rounds": body.get("rounds"), "pools": body.get("pools")}
            self._mark_poll("rounds", ok, ALLTIME_EVERY_S, now)
        if self._stop.is_set():
            return
        if now - self._t["pending"] >= PENDING_EVERY_S:
            try:
                pbody = self._get("/api/loss_history", rounds=6, pools=600)
            except Exception:
                pbody = None
            ok = isinstance(pbody, dict)
            if ok:
                self.pending_body = {"rounds": pbody.get("rounds"), "pools": pbody.get("pools")}
            self._mark_poll("pending", ok, PENDING_EVERY_S, now)
        if self._stop.is_set():
            return
        me = self.user_fn()
        personal = bool(me and me != "anonymous")
        limit = 1000 if personal else 1
        if now - self._t["week"] >= ALLTIME_EVERY_S or (personal and self.week_limit != limit and not self._fails.get("week")):
            # the website's Weekly tab, and the pace for the goal date, which needs no account: then
            # one row is enough for the total, and the whole week comes as soon as someone signs in.
            # A failure here must not hold back the signed-in numbers below.
            try:
                week = self._get("/api/leaderboard/daily", days=7, limit=limit)
            except Exception:
                week = None
            ok = isinstance(week, dict)
            if ok:
                if personal and isinstance(week.get("leaderboard"), list):
                    self.week_rows = week["leaderboard"]
                tot = week.get("totalTokens")
                self.week_total = tot if isinstance(tot, (int, float)) and not isinstance(tot, bool) else None
                self.week_at = now
                self.week_limit = limit
            self._mark_poll("week", ok, ALLTIME_EVERY_S, now)
        if not personal or self._stop.is_set():
            return
        self._cache_for(me)
        key = me.lower()
        if now - self._t["daily"] >= DAILY_EVERY_S:
            try:
                rows = self._get("/api/leaderboard/daily", limit=1000)
            except Exception:
                rows = None
            if isinstance(rows, dict):
                rows = rows.get("leaderboard")
            if isinstance(rows, list):
                self.daily_rows = rows
                self.daily_at = now
                mine = next((r for r in rows if same_user(r.get("username"), me)), None)
                with self._cache_lock:
                    if self.cache.get("account") == key:
                        per = self.cache.setdefault("perDay", {})
                        per[dt.datetime.now(dt.timezone.utc).date().isoformat()] = int((mine or {}).get("submissions") or 0)
                        self._save_cache()
                        self._mark_poll("daily", True, DAILY_EVERY_S, now)
            else:
                with self._cache_lock:
                    if self.cache.get("account") == key:
                        self._mark_poll("daily", False, DAILY_EVERY_S, now)
        if self._stop.is_set():
            return
        if now - self._t["alltime"] >= ALLTIME_EVERY_S:
            try:
                rows = self._get("/api/leaderboard")
            except Exception:
                rows = None
            if isinstance(rows, list):
                self.alltime_rows = rows
                mine = next((r for r in rows if same_user(r.get("username"), me)), None)
                with self._cache_lock:
                    if self.cache.get("account") == key:
                        if mine is not None:
                            self.cache["contributions"] = int(mine.get("contributions") or 0)
                            self._save_cache()
                        self._mark_poll("alltime", True, ALLTIME_EVERY_S, now)
            else:
                with self._cache_lock:
                    if self.cache.get("account") == key:
                        self._mark_poll("alltime", False, ALLTIME_EVERY_S, now)

    def _cache_for(self, me):
        """The per-day counts and the total belong to one account, so they go when another one signs in.
        A cache with no account yet is kept if it has a total: without one the name never matched a row,
        and its days are zeros that would never be asked again."""
        key = me.lower()
        with self._cache_lock:
            had = self.cache.get("account")
            if had == key:
                return
            if had is not None or self.cache.get("contributions") is None:
                self.cache.pop("perDay", None); self.cache.pop("contributions", None)
                for k in ("daily", "alltime", "past"):
                    self._t[k] = 0
                    self._fails.pop(k, None)
            self.cache["account"] = key
            self._save_cache()

    def _start_past_days(self, me):
        """Fetch the per-day history on its own thread: ~40 requests must not hold back the pushes."""
        if self._past_thread is not None and self._past_thread.is_alive():
            return
        self._t["past"] = time.time()

        def job():
            try:
                self._poll_past_days(me)
            except Exception:
                pass
            self._soon()
        self._past_thread = threading.Thread(target=job, daemon=True, name="crowdgpt-dash-history")
        self._past_thread.start()

    def _poll_past_days(self, me):
        """Per-day counts, newest first. Stops at the first day the server has nobody (its daily history
        starts when the endpoint was deployed) and remembers that day, so older ones are never asked.
        Each request is slow on the server (~5 s), so results are saved and shown as they come in."""
        if self._stop.is_set() or not same_user(self.user_fn(), me):
            return
        key = me.lower()
        self._cache_for(me)
        with self._cache_lock:
            known = dict(self.cache.get("perDay") or {})
            floor = self.cache.get("historyFrom")
        today = dt.datetime.now(dt.timezone.utc).date()
        got, n = {}, 0
        for i in range(1, STREAK_DAYS):
            if self._stop.is_set():
                break
            if not same_user(self.user_fn(), me):
                return
            with self._cache_lock:
                if self.cache.get("account") != key:
                    return
            d = (today - dt.timedelta(days=i)).isoformat()
            if floor and d < floor:
                break
            if d in known and i > 1:              # finished days don't change; yesterday may still settle
                continue
            body = self._get("/api/leaderboard/daily", date=d, limit=1000)
            rows = body.get("leaderboard") if isinstance(body, dict) else body
            if not isinstance(rows, list):
                break                             # server trouble: try again on the next round
            mine = next((r for r in rows if same_user(r.get("username"), me)), None)
            got[d] = int((mine or {}).get("submissions") or 0)
            empty = isinstance(body, dict) and body.get("participants") == 0
            n += 1
            if empty or n % 5 == 0:
                with self._cache_lock:
                    if self.cache.get("account") != key:
                        return
                    self.cache.setdefault("perDay", {}).update(got)
                    if empty:
                        self.cache["historyFrom"] = (today - dt.timedelta(days=i - 1)).isoformat()
                    self._save_cache()
                got = {}
                self._soon()
            if empty or self._stop.wait(PAST_DAYS_PAUSE_S):
                break
        if got:
            with self._cache_lock:
                if self.cache.get("account") != key:
                    return
                self.cache.setdefault("perDay", {}).update(got)
                self._save_cache()

    def _poll_outcomes(self):
        items = self.journal.snapshot()
        now = time.time()
        sent = {e.get("taskId") for e in items if e.get("kind") == "task_end" and e.get("result") == "submitted"}
        mine = {}
        for e in items:
            # recent tasks, and older ones we delivered whose result came while the client was closed.
            # Skip canary solo tasks: they settle synchronously on submit and do not log to canonical /api/public_log.
            if e.get("kind") == "task" and e.get("pool") and not e.get("canaryTrackId") and (
                    e["ts"] > now - 6 * 3600 or (e.get("taskId") in sent and e["ts"] > now - OUTCOME_LOOKBACK_S)):
                mine[e["pool"]] = e
        seen = {e.get("pool") for e in items if e.get("kind") == "outcome"}
        waiting = {p: t for p, t in mine.items() if p not in seen}
        if not waiting:
            return
        since = int(min(t["ts"] for t in waiting.values())) - 60
        lim = 500 if now - since < 6 * 3600 else 2000      # the server returns the newest `limit` events after `since`
        me = self.user_fn()
        subs = {}
        try:
            body = self._get("/api/public_log", type="submission", since=since, limit=lim)
        except Exception:
            body = None
        for ev in (body or {}).get("events", []) if isinstance(body, dict) else []:
            if ev.get("pool") in waiting and ev.get("user") and not same_user(ev["user"], me):
                subs.setdefault(ev["pool"], [])
                if ev["user"] not in subs[ev["pool"]]:
                    subs[ev["pool"]].append(ev["user"])
        for etype in ("pool_passed", "pool_discarded"):
            if self._stop.is_set():
                return
            try:
                body = self._get("/api/public_log", type=etype, since=since, limit=lim)
            except Exception:
                body = None
            for ev in (body or {}).get("events", []) if isinstance(body, dict) else []:
                p = ev.get("pool")
                if p in waiting and p not in seen:
                    t = waiting[p]
                    self.journal.add("outcome", ts=ev.get("ts") or time.time(), pool=p, chunk=t.get("chunk"),
                                     epoch=t.get("epoch"), round=t.get("round"), passed=etype == "pool_passed",
                                     clients=ev.get("clients") or t.get("poolSize"), submitted=ev.get("submitted"),
                                     survivors=ev.get("survivors"), partners=subs.get(p, []),
                                     **({"reason": ev["reason"]} if ev.get("reason") else {}),
                                     **({"closed_by": ev["closed_by"]} if ev.get("closed_by") else {}),
                                     **({"rescued": bool(ev["rescued"])} if ev.get("rescued") is not None else {}))
                    seen.add(p)

    def snapshot(self):
        now = time.time()
        items = with_sessions(self.journal.snapshot())
        recent = [e for e in items if e.get("ts", 0) >= now - RECENT_S]
        items_idx = _JournalIndex(items)
        recent_idx = _JournalIndex(recent)
        strip = build_strip(recent, now, _idx=recent_idx)
        if strip:
            strip["tokens"] = merged_tokens(self.loss_body, items, strip["from"], now)
        today_utc = dt.datetime.now(dt.timezone.utc).date()
        me = self.user_fn()
        personal = bool(me and me != "anonymous")
        with self._cache_lock:
            per_day = dict(self.cache.get("perDay") or {})
            contributions = self.cache.get("contributions")
            best = dict(self.cache.get("bestGpus") or {})
        streak = build_streak(per_day, today_utc) if personal and per_day else None
        with self._state_lock:
            cur = dict(self.cur) if self.cur else None
            status = self.status
        cur_task_id = cur.get("taskId") if cur else None
        if cur is not None:
            entry = next((e for e in reversed(recent_idx.tasks) if e.get("taskId") == cur_task_id), None)
            result = task_result(entry, recent, now, _idx=recent_idx) if entry is not None else "abort"
            if status == "idle":
                # stopped: the cross-check bar still follows this task's pool outcome, which usually
                # lands after the stop (the client polls it while idle), so keep just its id and result
                cur = {"taskId": cur_task_id, "result": result}
            else:
                cur["paired"] = paired_with(cur.get("peers"), cur.get("poolSize"))
                cur["result"] = result
        return {
            "v": 1, "now": now, "user": me, "since": items[0]["ts"] if items else None,
            "status": status,
            "cur": cur,
            "prev": build_prev(recent, now, cur_task_id, _idx=recent_idx),
            "strip": strip,
            "activity": build_activity(recent, now, _idx=recent_idx),
            "last": build_last(items, now, _idx=items_idx),
            "net": ({**self.net, "best": best.get("n"), "bestAt": best.get("d")} if self.net else None),
            "epoch": build_epoch(self.epoch_ds, items),
            "rank": build_rank(self.daily_rows, me) if personal else None,
            "streak": streak,
            "preds": build_preds(items, dt.date.today()),
            # each period ends when its rows were fetched: just after midnight they still hold yesterday
            "board": ({"today": build_board(self.daily_rows, me, "tokens", "submissions",
                                            seconds=period_seconds("today", self.daily_at or now)),
                       "week": build_board(self.week_rows, me, "tokens", "submissions",
                                           seconds=period_seconds("week", self.week_at or now)),
                       "all": build_board(self.alltime_rows, me, "totalTokens", "contributions")}
                      if personal else None),
            "rounds": list(self.rounds),
            "pending": build_pending(self.pending_body or self.loss_body, items),
            "tasks": build_tasks(items, now, _idx=items_idx),
            "total": contributions if personal else None,
            "goal": build_goal((self.net or {}).get("tokens"), self.week_total, self.week_at or now),
        }
