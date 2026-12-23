"""A coordinator and a Hugging Face stand-in on localhost, for running the client offline.

`FakeCoordinator` answers every request the client makes during a round: round status, task,
heartbeat, the weight and shard files (with `HEAD` and `Range`), and the upload, direct or in
chunks; a chunked upload is finalized the way the client asks (`async`: 202, then `GET
/fl/submit/status` until the result), or at once for an older coordinator. It records each request, and checks an uploaded delta against the task it handed out
(`check_delta`). It is written from what the client expects, not from the real coordinator, whose
code is not in this repository: it shows that the client's whole path works, not that the real
coordinator would accept the result.

The server itself needs only the standard library; `check_delta` needs numpy, and torch for the
sparse codecs. scripts/offline_round.py is the launcher that uses it.
"""

import gzip
import hashlib
import json
import math
import struct
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

# name: what the coordinator does differently from a normal round.
SCENARIOS = {
    "ok": "a normal round",
    "wait": "the first task request is answered with 'wait for peers'",
    "wait-header": "the first task request is answered with X-Status: wait headers",
    "submit-503": "the direct upload is answered 503 once; the client falls back to chunks",
    "submit-422": "the direct upload is rejected with 422",
    "slow-submit": "the direct upload pauses until submit_release is set (for SIGTERM-during-upload tests)",
    "bad-chunk": "the first chunk is answered 500 once; the client sends it again",
    "sync-finalize": "chunked upload, and the finalize is answered at once (200), as a coordinator that ignores 'async' does",
    "refused": "the task request is answered 403; the client stops without training",
    "update-required": "the task request is answered 426; the client stops without training",
    "hf-fallback": "Hugging Face weight downloads fail 500; the client falls back to the coordinator inline stream",
    "inline-truncated": "HF downloads fail 500 and the inline coordinator stream is truncated",
    "auth-hiccup": "the first task request returns 401 while /auth/me returns 200; the client retries without logging out",
    "auth-rejected": "task requests and /auth/me both return 401",
    "task-503": "the first task request returns 503; the client retries and succeeds",
    "task-400": "task requests return 400 (bad request)",
    "round-ended": "heartbeat signals round_ended once training starts",
}


def sha256_file(path, piece=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(piece), b""):
            h.update(block)
    return h.hexdigest()


def _bf16_to_float(raw):
    """bf16 values (the upper half of a float32) as float32."""
    import numpy as np

    return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def check_delta(raw_gz, task, model_size, engram_rows, dim):
    """Decode an uploaded delta and compare it with the task. Returns (report, problems)."""
    import numpy as np

    problems = []
    report = {"bytes": len(raw_gz)}
    try:
        raw = gzip.decompress(raw_gz)
    except Exception as e:
        return report, [f"not a gzip file: {e}"]
    if len(raw) < 4:
        return report, ["shorter than its header length"]
    header_len = struct.unpack("<I", raw[:4])[0]
    try:
        meta = json.loads(raw[4 : 4 + header_len].decode())
    except Exception as e:
        return report, [f"unreadable header: {e}"]
    body = raw[4 + header_len :]
    report.update(meta=meta, payload_sha256=hashlib.sha256(body).hexdigest(), payload_bytes=len(body))

    cc = task.get("crossCheck") or {}
    steps = int(cc.get("targetLocalSteps") or 0)
    accum = int(cc.get("targetAccumSteps") or 1)
    for field, want in (
        ("taskId", task.get("taskId")),
        ("actualSeed", cc.get("targetSeed")),
        ("actualSteps", steps),
        ("localSteps", steps),
        ("actualBatchSize", cc.get("targetBatchSize")),
        ("accum", accum),
        ("optimizerSteps", math.ceil(steps / accum)),
        ("lossSamples", steps),
        ("crossCheckUsed", True),
        ("deltaCodec", cc.get("targetDeltaCodec") or "off"),
        ("isDelta", True),
        ("weightFormat", "bf16"),
    ):
        if meta.get(field) != want:
            problems.append(f"header {field} is {meta.get(field)!r}, the task implies {want!r}")
    for field in ("loss", "lastLoss", "lossStd"):
        v = meta.get(field)
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            problems.append(f"header {field} is not a finite number: {v!r}")

    codec = meta.get("deltaCodec")
    if codec == "sparse":
        base_bytes = int(meta.get("baseBytes") or 0)
        block = body[:base_bytes]
        tail = body[base_bytes:]
        try:
            if block[:4] == b"SPK2":
                from crowdgpt.client.transfer import spk2

                idx, values = spk2.decode_spk2(block, model_size)
            else:
                from crowdgpt.client.transfer import sparse

                idx, values, total = sparse.decode_block(block)
                if total != model_size:
                    problems.append(f"sparse block covers {total} values, the model has {model_size}")
            report["base"] = {"container": block[:4].decode("ascii", "replace"), "entries": len(idx)}
            idx = np.asarray(idx)
            if len(idx) != int(meta.get("baseCount") or -1):
                problems.append(f"sparse block holds {len(idx)} entries, the header says {meta.get('baseCount')}")
            if len(idx) and (int(idx.min()) < 0 or int(idx.max()) >= model_size):
                problems.append("sparse block has an index outside the model")
            if len(np.unique(idx)) != len(idx):
                problems.append("sparse block repeats an index")
        except Exception as e:
            problems.append(f"sparse block does not decode: {e}")
            values = np.zeros(0, np.float32)
    elif codec == "off":
        block = body[: model_size * 2]
        tail = body[model_size * 2 :]
        if len(block) != model_size * 2:
            problems.append(f"dense block is {len(block)} bytes, expected {model_size * 2}")
        values = _bf16_to_float(block[: len(block) // 2 * 2])
        report["base"] = {"container": "dense bf16", "entries": len(values)}
    else:
        return report, problems + [f"codec {codec!r} is not checked by the fake coordinator"]
    values = np.asarray(values, dtype=np.float32)
    if len(values) and not np.isfinite(values).all():
        problems.append("the base delta holds NaN or Inf")
    if not np.any(values):
        problems.append("the base delta is all zeros: training changed nothing")
    report["base"]["abs_sum"] = float(np.abs(values, dtype=np.float64).sum()) if len(values) else 0.0

    rows = int(meta.get("engramSparseCount") or 0)
    want_tail = rows * 4 + rows * dim * 2
    if len(tail) != want_tail:
        problems.append(f"engram tail is {len(tail)} bytes, {rows} rows need {want_tail}")
    else:
        row_idx = np.frombuffer(tail[: rows * 4], dtype=np.uint32)
        row_values = _bf16_to_float(tail[rows * 4 :])
        if rows and int(row_idx.max()) >= engram_rows:
            problems.append("engram tail names a row outside the table")
        if len(np.unique(row_idx)) != rows:
            problems.append("engram tail repeats a row")
        if rows and not np.isfinite(row_values).all():
            problems.append("the engram delta holds NaN or Inf")
    report["engram_rows"] = rows
    if bool(meta.get("hasEngram")) != (rows > 0):
        problems.append("header hasEngram disagrees with engramSparseCount")
    return report, problems


class FakeCoordinator:
    """Serves one task. `files` maps a URL path to a local file; `geometry` is (model_size, engram_rows, dim)."""

    def __init__(
        self,
        task,
        files,
        geometry,
        scenario="ok",
        round_number=1,
        revision="offline",
        auth=None,
        inline_weights=None,
    ):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; one of {', '.join(SCENARIOS)}")
        self.task = task
        self.files = {k: Path(v) for k, v in files.items()}
        self.geometry = geometry
        self.scenario = scenario
        self.round_number = round_number
        self.revision = revision
        self.auth = auth  # None, or dict(users={u: {password, email, token}}, require_auth=bool, register_mode=str)
        self._inline_weights = inline_weights
        self.requests = []  # (method, path without query, status), in order
        self.auth_headers = []  # (method, path, Authorization header or None) for /fl/* requests
        self.submissions = []  # {"via", "report", "problems"}
        self.problems = []  # protocol problems seen outside a delta's content
        self.heartbeats = 0
        self.heartbeat_event = threading.Event()
        self.submit_started = threading.Event()
        self.submit_release = threading.Event()
        self._uploads = {}
        self._finalized = {}
        self._once = set()
        self._etags = {}
        self._lock = threading.Lock()
        self._httpd = None
        self._thread = None
        self.url = None

    def _valid_tokens(self):
        if not self.auth:
            return set()
        return {u["token"] for u in self.auth.get("users", {}).values() if u.get("token")}

    def _build_inline_weights(self):
        if self._inline_weights is not None:
            return self._inline_weights
        # Assemble flat bf16 bytes from the safetensors weight files registered in self.files.
        from safetensors.torch import load_file

        model_raw = b""
        engram_raw = b""
        for url_path, file_path in self.files.items():
            if url_path.endswith("model_bf16.safetensors"):
                t = load_file(str(file_path))["weights"].contiguous()
                model_raw = bytes(t.untyped_storage().tolist())
            elif url_path.endswith("engram_bf16.safetensors"):
                t = load_file(str(file_path))["weights"].contiguous()
                engram_raw = bytes(t.untyped_storage().tolist())
        self._inline_weights = model_raw + engram_raw
        return self._inline_weights

    def start(self):
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True, name="fake-coordinator")
        self._thread.start()
        return self.url

    def stop(self):
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def paths(self, prefix=""):
        """The distinct request lines seen, in order of first appearance."""
        seen = []
        for method, path, _status in self.requests:
            line = f"{method} {path}"
            if path.startswith(prefix) and line not in seen:
                seen.append(line)
        return seen

    def _first_time(self, key):
        with self._lock:
            if key in self._once:
                return False
            self._once.add(key)
            return True

    def _etag(self, path):
        with self._lock:
            if path not in self._etags:
                self._etags[path] = sha256_file(path)
            return self._etags[path]

    def _accept(self, raw, via, declared=None, finalize=None):
        try:
            report, problems = check_delta(raw, self.task, *self.geometry)
        except Exception as e:
            report, problems = {"bytes": len(raw)}, [f"the check itself failed: {type(e).__name__}: {e}"]
        if declared is not None and report.get("meta") is not None:
            for k, v in report["meta"].items():
                if declared.get(k) != v:
                    problems.append(
                        f"chunked upload: init declared {k}={declared.get(k)!r}, the file's header says {v!r}"
                    )
        sub = {"via": via, "report": report, "problems": problems}
        if finalize:
            sub["finalize"] = finalize
            sub["collected"] = finalize != "async"  # async: until a status poll returns it
        with self._lock:
            self.submissions.append(sub)
        return {"status": "ok", "accepted": not problems}, sub

    def _handler(self):
        coordinator = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _send(self, status, body=b"", content_type="application/json", headers=None, head=False):
                if isinstance(body, (dict, list)):
                    body = json.dumps(body).encode()
                path = urlsplit(self.path).path
                with coordinator._lock:
                    coordinator.requests.append((self.command, path, status))
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                for k, v in (headers or {}).items():
                    self.send_header(k, str(v))
                if "Content-Length" not in (headers or {}):
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not head:
                    self.wfile.write(body)

            def _body(self):
                return self.rfile.read(int(self.headers.get("Content-Length") or 0))

            def _file(self, path, head):
                size = path.stat().st_size
                start, end = 0, size - 1
                status = 200
                headers = {"ETag": f'"{coordinator._etag(path)}"', "Accept-Ranges": "bytes"}
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes=") and not head:
                    lo, _, hi = rng[6:].partition("-")
                    start = int(lo or 0)
                    end = min(int(hi), size - 1) if hi else size - 1
                    if start >= size:
                        return self._send(416, b"", headers={"Content-Range": f"bytes */{size}"})
                    status = 206
                    headers["Content-Range"] = f"bytes {start}-{end}/{size}"
                headers["Content-Length"] = end - start + 1
                with coordinator._lock:
                    coordinator.requests.append((self.command, urlsplit(self.path).path, status))
                self.send_response(status)
                self.send_header("Content-Type", "application/octet-stream")
                for k, v in headers.items():
                    self.send_header(k, str(v))
                self.end_headers()
                if head:
                    return
                with open(path, "rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0:
                        block = f.read(min(left, 1024 * 1024))
                        if not block:
                            break
                        self.wfile.write(block)
                        left -= len(block)

            def _status(self, query, head):
                """The result of an async finalize: 202 on the first poll, then the result."""
                upload_id = (query.get("uploadId") or [""])[0]
                task_id = (query.get("taskId") or [""])[0]
                with coordinator._lock:
                    done = coordinator._finalized.get(upload_id)
                if done is None:
                    return self._send(404, {"detail": "unknown uploadId"}, head=head)
                if task_id != coordinator.task.get("taskId"):
                    with coordinator._lock:
                        coordinator.problems.append(
                            f"status poll names taskId {task_id!r}, the task is {coordinator.task.get('taskId')!r}"
                        )
                    return self._send(409, {"detail": "taskId does not match the upload"}, head=head)
                with coordinator._lock:
                    done["polls"] += 1
                    first = done["polls"] == 1
                    if not first:
                        done["submission"]["collected"] = True
                if first:
                    return self._send(202, {"status": "finalizing"}, head=head)
                return self._send(200, done["result"], head=head)

            def do_HEAD(self):
                self._get(head=True)

            def do_GET(self):
                self._get(head=False)

            def _check_fl_auth(self, path):
                hdr = self.headers.get("Authorization")
                with coordinator._lock:
                    coordinator.auth_headers.append((self.command, path, hdr))
                if not coordinator.auth or not coordinator.auth.get("require_auth"):
                    return True
                if not hdr or not hdr.startswith("Bearer "):
                    return False
                return hdr[7:].strip() in coordinator._valid_tokens()

            def _get(self, head):
                parsed = urlsplit(self.path)
                path = parsed.path
                query = parse_qs(parsed.query)
                if path in coordinator.files:
                    if coordinator.scenario in ("hf-fallback", "inline-truncated") and path.endswith(".safetensors"):
                        return self._send(500, {"detail": "offline test: HF weight unavailable"}, head=head)
                    return self._file(coordinator.files[path], head)
                if path.startswith("/fl/") and not self._check_fl_auth(path):
                    return self._send(401, {"detail": "unauthorized"}, head=head)
                if path == "/api/stats":
                    return self._send(
                        200,
                        {
                            "round": coordinator.round_number,
                            "active_clients": 3,
                            "total_tokens": 1_000_000,
                            "hardware": [],
                        },
                        head=head,
                    )
                if path == "/api/loss_history":
                    now_ts = int(time.time())
                    return self._send(
                        200,
                        {
                            "rounds": [
                                {"round": max(1, coordinator.round_number - 1), "loss": 3.4, "ts": now_ts - 3600},
                                {"round": coordinator.round_number, "loss": 2.9, "ts": now_ts - 60},
                            ],
                            "pending": {"n": 0, "since": now_ts - 60, "results": []},
                        },
                        head=head,
                    )
                if path in ("/api/leaderboard", "/api/leaderboard/daily"):
                    return self._send(200, {"entries": []}, head=head)
                if path == "/api/public_log":
                    return self._send(200, {"events": []}, head=head)
                if path == "/fl/round_status":
                    return self._send(
                        200,
                        {
                            "current_round": coordinator.round_number,
                            "is_aggregating": False,
                            "in_cooldown": False,
                            "max_round_hours": 3.0,
                            "round_elapsed_hours": 0.1,
                        },
                        head=head,
                    )
                if path == "/fl/task":
                    if coordinator.scenario == "refused":
                        return self._send(403, {"detail": "offline test: client refused"}, head=head)
                    if coordinator.scenario == "update-required":
                        return self._send(426, {"detail": "offline test: update required"}, head=head)
                    if coordinator.scenario == "auth-rejected":
                        return self._send(401, {"detail": "offline test: token rejected"}, head=head)
                    if coordinator.scenario == "auth-hiccup" and coordinator._first_time("auth-hiccup"):
                        return self._send(401, {"detail": "offline test: transient proxy 401"}, head=head)
                    if coordinator.scenario == "task-503" and coordinator._first_time("task-503"):
                        return self._send(503, {"detail": "offline test: coordinator busy"}, head=head)
                    if coordinator.scenario == "task-400":
                        return self._send(400, {"detail": "offline test: bad request"}, head=head)
                    if coordinator.scenario == "wait" and coordinator._first_time("wait"):
                        return self._send(200, {"status": "wait", "poolFill": 1, "poolSize": 2}, head=head)
                    if coordinator.scenario == "wait-header" and coordinator._first_time("wait-header"):
                        return self._send(
                            200,
                            b"",
                            content_type="application/octet-stream",
                            headers={"X-Status": "wait", "X-Pool-Fill": "1", "X-Pool-Size": "2"},
                            head=head,
                        )
                    skip_weights = (query.get("skip_weights") or [""])[0].lower() == "true"
                    if not skip_weights and coordinator.scenario in ("hf-fallback", "inline-truncated"):
                        meta_bytes = json.dumps(coordinator.task).encode()
                        if coordinator.scenario == "inline-truncated":
                            payload = struct.pack("<I", len(meta_bytes)) + meta_bytes + b"\x00" * 16
                        else:
                            payload = (
                                struct.pack("<I", len(meta_bytes)) + meta_bytes + coordinator._build_inline_weights()
                            )
                        return self._send(200, payload, content_type="application/octet-stream", head=head)
                    return self._send(200, coordinator.task, head=head)
                if path == "/fl/submit/status":
                    return self._status(query, head)
                if path == "/fl/heartbeat":
                    with coordinator._lock:
                        coordinator.heartbeats += 1
                    coordinator.heartbeat_event.set()
                    if coordinator.scenario == "round-ended":
                        return self._send(200, {"status": "round_ended"}, head=head)
                    return self._send(200, {"status": "ok"}, head=head)
                if path == "/auth/me":
                    if coordinator.scenario == "auth-rejected":
                        return self._send(401, {"detail": "offline test: token rejected"}, head=head)
                    if coordinator.auth:
                        hdr = self.headers.get("Authorization") or ""
                        if not hdr.startswith("Bearer "):
                            return self._send(401, {"detail": "missing token"}, head=head)
                        tok = hdr[7:].strip()
                        for uname, info in coordinator.auth.get("users", {}).items():
                            if info.get("token") == tok:
                                return self._send(200, {"username": uname}, head=head)
                        return self._send(401, {"detail": "invalid token"}, head=head)
                    return self._send(200, {"username": "offline"}, head=head)
                if path.startswith("/api/models/"):
                    return self._send(200, {"sha": coordinator.revision}, head=head)
                with coordinator._lock:
                    coordinator.problems.append(f"unexpected request: {self.command} {path}")
                self._send(404, {"detail": "not served by the fake coordinator"}, head=head)

            def do_POST(self):
                url = urlsplit(self.path)
                path = url.path
                query = parse_qs(url.query)
                body = self._body()
                if path == "/auth/login":
                    data = json.loads(body.decode() or "{}")
                    uname = data.get("username", "")
                    pw = data.get("password", "")
                    users = (coordinator.auth or {}).get("users", {})
                    info = users.get(uname)
                    if info and info.get("password") == pw:
                        return self._send(200, {"token": info["token"], "username": uname})
                    return self._send(401, {"detail": "invalid credentials"})
                if path == "/auth/register":
                    data = json.loads(body.decode() or "{}")
                    mode = (coordinator.auth or {}).get("register_mode")
                    if mode == "rate_limited":
                        return self._send(429, {"detail": "too many requests"})
                    if mode == "server_error":
                        return self._send(500, {"detail": "internal error"})
                    if mode == "invalid_input":
                        return self._send(400, {"detail": "invalid fields"})
                    uname = (data.get("username") or "").strip()
                    email = (data.get("email") or "").strip()
                    pw = data.get("password") or ""
                    if len(pw) < 6:
                        return self._send(400, {"detail": "password too short (minimum 6)"})
                    users = (coordinator.auth or {}).setdefault("users", {})
                    if uname in users:
                        return self._send(409, {"detail": "username already exists"})
                    if any(u.get("email") == email for u in users.values()):
                        return self._send(409, {"detail": "email already registered"})
                    tok = f"tok_{uname}_{uuid.uuid4().hex[:8]}"
                    users[uname] = {"password": pw, "email": email, "token": tok}
                    return self._send(200, {"token": tok, "username": uname})
                if path.startswith("/fl/") and not self._check_fl_auth(path):
                    return self._send(401, {"detail": "unauthorized"})
                if path == "/fl/submit":
                    if coordinator.scenario == "submit-503" and coordinator._first_time("submit-503"):
                        return self._send(503, {"detail": "offline test: try again"})
                    if coordinator.scenario == "submit-422":
                        return self._send(422, {"detail": "offline test: delta rejected"})
                    if coordinator.scenario == "slow-submit":
                        coordinator.submit_started.set()
                        coordinator.submit_release.wait(timeout=10.0)
                    if self.headers.get("Content-Encoding") != "gzip":
                        with coordinator._lock:
                            coordinator.problems.append("direct upload without Content-Encoding: gzip")
                    return self._send(200, coordinator._accept(body, "direct")[0])
                if path == "/fl/submit/init":
                    declared = json.loads(body.decode())
                    upload_id = uuid.uuid4().hex
                    with coordinator._lock:
                        coordinator._uploads[upload_id] = {"declared": declared, "parts": {}}
                    return self._send(200, {"uploadId": upload_id})
                if path == "/fl/submit/chunk":
                    upload = coordinator._uploads.get((query.get("uploadId") or [""])[0])
                    if upload is None:
                        return self._send(404, {"detail": "unknown uploadId"})
                    if coordinator.scenario == "bad-chunk" and coordinator._first_time("bad-chunk"):
                        return self._send(500, {"detail": "offline test: chunk lost"})
                    if hashlib.sha256(body).hexdigest() != self.headers.get("X-Chunk-Sha256"):
                        return self._send(400, {"detail": "chunk hash mismatch"})
                    upload["parts"][int((query.get("index") or ["0"])[0])] = body
                    return self._send(200, {"status": "ok"})
                if path == "/fl/submit/finalize":
                    request = json.loads(body.decode())
                    upload_id = request.get("uploadId")
                    upload = coordinator._uploads.pop(upload_id, None)
                    if upload is None:
                        return self._send(404, {"detail": "unknown uploadId"})
                    declared = upload["declared"]
                    parts = upload["parts"]
                    if sorted(parts) != list(range(int(declared.get("chunks") or 0))):
                        return self._send(
                            400, {"detail": f"chunks received: {sorted(parts)}, declared: {declared.get('chunks')}"}
                        )
                    raw = b"".join(parts[i] for i in sorted(parts))
                    if len(raw) != declared.get("totalBytes") or hashlib.sha256(raw).hexdigest() != declared.get(
                        "checksum"
                    ):
                        return self._send(
                            400, {"detail": "assembled file does not match the declared size and checksum"}
                        )
                    extra = ("totalBytes", "chunkSize", "chunks", "checksum")
                    deferred = bool(request.get("async")) and coordinator.scenario != "sync-finalize"
                    if request.get("async") and request.get("taskId") != coordinator.task.get("taskId"):
                        with coordinator._lock:
                            coordinator.problems.append(
                                f"async finalize names taskId {request.get('taskId')!r}, the task is {coordinator.task.get('taskId')!r}"
                            )
                    result, sub = coordinator._accept(
                        raw,
                        f"chunked ({len(parts)} chunks)",
                        {k: v for k, v in declared.items() if k not in extra},
                        finalize="async" if deferred else "sync",
                    )
                    if not deferred:
                        return self._send(200, result)
                    with coordinator._lock:
                        coordinator._finalized[upload_id] = {"result": result, "submission": sub, "polls": 0}
                    return self._send(202, {"status": "finalizing", "uploadId": upload_id})
                with coordinator._lock:
                    coordinator.problems.append(f"unexpected request: POST {path}")
                self._send(404, {"detail": "not served by the fake coordinator"})

        return Handler
