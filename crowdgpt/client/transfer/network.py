"""Coordinator HTTP API: login, registration, heartbeat, round and task metadata, request retry and failover."""
import hashlib, json, math, os, re, struct, threading, time
from html import unescape as _html_unescape
import requests
import torch

from ..core import launcher, errors, config, storage, telemetry
from ..device import hardware, placement
from ..model import transformer


def _http_detail(response, limit=180):
    """Return a short, redacted error detail for a coordinator response."""
    detail = ""
    try:
        body = response.json()
        if isinstance(body, dict):
            detail = str(body.get("detail") or body.get("message") or body.get("status") or "")
        else:
            detail = str(body)
    except Exception:
        try: detail = response.text or ""
        except Exception: detail = ""
        if re.match(r"\s*<(?:!doctype|html)", detail, re.I):  # proxy error page: keep only its title
            title = re.search(r"<title[^>]*>(.*?)</title>", detail, re.I | re.S)
            detail = _html_unescape(title.group(1)) if title else ""
    detail = re.sub(r"[0-9a-fA-F]{8}-[0-9a-fA-F-]{27,}", "<id>", detail)
    detail = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "<ip>", detail)
    detail = " ".join(detail.split())
    return detail[:limit]

def _clear_saved_token_if_matches(h):
    """Delete the saved session only when this request actually used it."""
    auth = (h or {}).get("Authorization", "")
    if not auth.startswith("Bearer "): return
    token = auth[7:].strip()
    if not token: return
    try:
        saved = json.loads(storage.AUTH_TOKEN_FILE.read_text()).get("token")
    except Exception:
        return
    if saved and saved == token:
        try: storage.AUTH_TOKEN_FILE.unlink(missing_ok=True)
        except OSError: pass

def _hardware_headers(force_mode=None):
    try: bs = placement.recommend_batch_size(config.MAX_SEQ_LEN, force_mode=force_mode)
    except Exception: bs = 1
    gpu = hardware._accel_name()
    try:
        _ua, _ad = hardware._pick_autocast(hardware.train_backend); autocast_str = "bf16" if _ua else "fp32"
    except Exception: autocast_str = "fp32"
    native, can_fp32, can_8bit = placement._detect_optim_capability()
    if hardware._multi_gpu_heterogeneous():
        autocast_str = "fp32"

    # NEW in v2.5: report CUDA compute capability so the coordinator can pool
    # same-arch GPUs together in bf16 and fall back to fp32 only for mixed pools.
    # Only populated for CUDA — ROCm/XPU/MPS/DirectML/CPU leave this empty so the
    # server's name-based inference produces consistent values across old and new
    # clients (all ROCm clients resolve to "gfx_unknown", etc.).
    _cc = ""
    if hardware.train_backend == "CUDA" and torch.cuda.is_available():
        try:
            _dev_idx = hardware.train_device.index if (hardware.train_device is not None and hardware.train_device.index is not None) else 0
            _cap = torch.cuda.get_device_capability(_dev_idx)
            _cc = f"sm_{_cap[0]}{_cap[1]}"
        except Exception:
            _cc = ""

    headers = {
        "X-Client-Backend":   (hardware.train_backend or "UNKNOWN").upper(),
        "X-Client-Batch-Size": str(bs),
        "X-Client-Batch-Size-Declared": str(int(placement._BS_STATE["declared"] or bs)),
        "X-Client-Oom-Downscales": str(int(placement._BS_STATE["downscales"])),
        "X-Client-Vram-Gb":   f"{hardware.memory_config.get('ram_gb', 0.0):.2f}",
        "X-Client-Gpu-Name":  gpu,
        "X-Client-Autocast":  autocast_str,
        "X-Client-Optim":     native,
        "X-Client-Optim-Can-Fp32": "1" if can_fp32 else "0",
        "X-Client-Optim-Can-8bit": "1" if can_8bit else "0",
        "X-Client-Engram":    "1" if config.ENGRAM_ACTIVE else "0",
        # Tells the coordinator this client can ship a sparse base block. A deployment that
        # requires sparse refuses clients that do not advertise it, at /fl/task time, rather
        # than after a 1.3 GB upload it would throw away.
        "X-Client-Delta-Codec": config.CODEC_CAPABILITY,
        # Tells the coordinator this client honors crossCheck.targetLr (so mixed rolling-upgrade
        # cohorts with older clients automatically stay on 1e-4 instead of failing cross-check).
        "X-Client-Target-Lr": "1",
        # Tells the coordinator this client honors crossCheck.targetWarmupSteps (linear warmup
        # across the first N optimizer steps of each cold-start pool).
        "X-Client-Target-Warmup": "1",
        # Tells the coordinator whether this client runs compiled blocks or eager fallback
        # (DirectML / unsupported torch / compile failure) so strict matchmaking groups like peers.
        "X-Client-Compiled": "1" if transformer._predict_compiled() else "0",
        "X-Client-Device":    storage.DEVICE_ID,
        "X-Client-Compute-Cap": _cc,   # NEW
        "X-Client-Version":   launcher.CLIENT_VERSION,
    }
    # Measured on this device's own finished tasks; absent until the first one, so a fresh
    # install keeps today's memory-based sizing.
    tok_s = telemetry._reported_tokens_per_sec(telemetry._throughput_key(gpu=gpu))
    if tok_s: headers["X-Client-Tokens-Per-Sec"] = f"{tok_s:.0f}"
    return headers

def do_login(srv, u, p):
    try:
        r = requests.post(f"{srv}/auth/login", json={"username": u, "password": p}, timeout=30)
        if r.status_code == 200: return r.json().get("token"), None
        return None, "invalid_credentials"
    except Exception: return None, "network"

def _register_error_code(r):
    """Map coordinator responses to stable codes the GUI and CLI can share."""
    detail = ""
    try:
        body = r.json()
        if isinstance(body, dict):
            detail = " ".join(str(body.get(k, "")) for k in ("detail", "error", "code", "message")).lower()
    except Exception:
        pass
    if "username" in detail and any(w in detail for w in ("exist", "taken", "already")): return "username_taken"
    if "email" in detail and any(w in detail for w in ("exist", "taken", "already", "registered")): return "email_taken"
    if "password" in detail and any(w in detail for w in ("weak", "short", "6", "length")): return "weak_password"
    if r.status_code == 429: return "rate_limited"
    if r.status_code == 409: return "account_conflict"
    if r.status_code == 400: return "invalid_input"
    if r.status_code >= 500: return "server_error"
    return "register_failed"

def do_register(srv, u, email, p):
    try:
        r = requests.post(f"{srv}/auth/register", json={"username": u, "password": p, "email": email}, timeout=30)
        if r.status_code == 200:
            try:
                tok = r.json().get("token")
            except Exception:
                return None, "server_error"
            return (tok, None) if tok else (None, "register_failed")
        return None, _register_error_code(r)
    except Exception: return None, "network"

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
    def _reject(self, reason):
        """Heartbeat thread: record a refusal, unless the round was already closed (then the next round's
        wait_for_round reports it). A refusal after the hand-over is still recorded. Returns whether it was."""
        with self._lock:
            if self._closed: return False
            self.rejected = reason; self.stop_training.set(); return True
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
                r = _get_with_failover(self.srv, "/fl/heartbeat", headers=self.h, timeout=10,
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
                        r = requests.get(f"{self.srv}/fl/round_status", headers=self.h, timeout=10)
                        if r.status_code == 403 and _http_detail(r) and self._reject(f"coordinator rejected: HTTP 403 — {_http_detail(r)}"):
                            detail = _http_detail(r)
                    except Exception: pass
                    if recorded: self._log_refusal(detail)
                    return
                r = requests.get(f"{self.srv}/fl/round_status", headers=self.h, timeout=10)
                if r.status_code == 403:
                    detail = _http_detail(r) or "forbidden"
                    if self._reject(f"coordinator rejected: HTTP 403 — {detail}"): self._log_refusal(detail)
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

def wait_for_round(srv, h, se, emit):
    overlay_on = False
    last_error = None
    last_cutoff_round = None
    next_error_log = 0.0
    def show_wait():
        nonlocal overlay_on
        if not overlay_on: emit('overlay_show', {'title_key': 'wait_coord', 'subtitle_key': 'wait_coord_sub', 'indeterminate': True}); overlay_on = True
    def hide():
        nonlocal overlay_on
        if overlay_on: emit('overlay_hide', {}); overlay_on = False
    while not se.is_set():
        try:
            r = _get_with_failover(srv, "/fl/round_status", headers=h, timeout=30,
                                   emit=emit, se=se)
            if r.status_code == 200:
                last_error = None
                st = r.json()
                if not (st.get("is_aggregating") or st.get("in_cooldown")):
                    if not _round_at_upload_cutoff(st):
                        hide()
                        return st
                    round_number = st.get("current_round", "—")
                    if round_number != last_cutoff_round:
                        emit("log", f"Round {round_number} reached the upload cutoff. Waiting for the next round.")
                        last_cutoff_round = round_number
                emit('status', 'waiting'); show_wait()
                for _ in range(30):
                    if se.is_set(): hide(); return None
                    time.sleep(1)
            elif r.status_code == 403:
                detail = _http_detail(r); hide()
                emit('log', f"⛔ coordinator refused the round status request (403): {detail or 'forbidden'}")
                raise errors.CoordinatorRejected(f"coordinator rejected: HTTP 403{' — ' + detail if detail else ''}", status=403)
            else:
                now = time.time()
                detail = _http_detail(r)
                key = (r.status_code, detail)
                if key != last_error or now >= next_error_log:
                    msg = f"[wait] coordinator status HTTP {r.status_code}"
                    if detail: msg += f": {detail}"
                    emit('log', msg + " — retrying in 10s")
                    next_error_log = now + 30
                last_error = key
                time.sleep(10)
        except errors.CoordinatorRejected: raise
        except Exception as exc:
            now = time.time()
            detail = f"{type(exc).__name__}: {exc}"[:180]
            key = ("exception", detail)
            if key != last_error or now >= next_error_log:
                emit('log', f"[wait] coordinator status request failed: {detail} — retrying in 10s")
                next_error_log = now + 30
            last_error = key
            time.sleep(10)
    hide(); return None

def _auth_really_rejected(srv, h, emit=None):
    """A 401 on /fl/* can come from a proxy, a tunnel hiccup or a stale node, and used to log the user out and delete the
    saved session. Only three 401s in a row from the primary /auth/me count as a real rejection; a 200, a network
    error or a 5xx/429 means the session is fine."""
    token = ((h or {}).get("Authorization") or "")
    if not token.startswith("Bearer "): return True
    base = str(srv or config.DEFAULT_SERVER).rstrip("/")
    for i in range(3):
        try:
            r = requests.get(f"{base}/auth/me", headers={"Authorization": token}, timeout=15)
        except Exception:
            return False
        if r.status_code != 401: return False
        if i < 2: time.sleep(3)
    return True

def _wait_auth_rejected(se, emit, state=[0.0, 30.0]):
    """The coordinator really refuses this session (three 401s from /auth/me). The user is never logged out for it:
    the saved session stays on disk and the dashboard stays up; the client keeps asking, backing off from 30 s to 5 min,
    so it resumes by itself once the server accepts the token again. Only the Logout button signs out."""
    now = time.time()
    if now - state[0] > 600: state[1] = 30.0           # a quiet spell resets the backoff
    state[0] = now
    emit('status', 'waiting')
    emit('log', f"⚠️ The server is not accepting your session right now (401). Staying signed in and retrying in {int(state[1])}s. "
                "If this persists, press Logout and sign in again.")
    se.wait(state[1]); state[1] = min(300.0, state[1] * 2)

def fetch_task_metadata(srv, h, se, emit, hb=None):
    bad_4xx = 0
    while not se.is_set() and (not hb or not hb.should_stop()):
        try:
            r = _get_with_failover(srv, "/fl/task?format=bf16&skip_weights=true",
                                   headers={**(h or {}), **_hardware_headers()},
                                   timeout=30, emit=emit, se=se)
            if r.status_code == 401:
                if not _auth_really_rejected(srv, h, emit):
                    emit('log', "⚠️ HTTP 401 on the task request, but your session is still valid on the server (proxy hiccup?). Retrying...")
                    se.wait(10); continue
                _wait_auth_rejected(se, emit); continue
            if r.status_code == 403:
                detail = _http_detail(r)
                emit('log', f"⛔ coordinator rejected the task request (403): {detail or 'forbidden'}")
                emit('login_error', {'code': 'forbidden'})
                raise errors.CoordinatorRejected(f"coordinator rejected: HTTP 403{' — ' + detail if detail else ''}", status=403)
            if r.status_code == 426:
                detail = _http_detail(r)
                emit('log', f"⬆️ update required by the coordinator: {detail or 'install a newer client'}")
                raise errors.CoordinatorRejected(f"update required: HTTP 426{' — ' + detail if detail else ''}", status=426)
            if r.headers.get("X-Status") == "wait":
                pool_fill = r.headers.get("X-Pool-Fill"); pool_size_hdr = r.headers.get("X-Pool-Size")
                if pool_fill:
                    msg = f"⏳ Pool matchmaking {pool_fill}"
                    if pool_size_hdr: msg += f"/{pool_size_hdr}"
                    emit('log', msg + " (waiting for peers)")
                else:
                    emit('log', f"⏳ {_http_detail(r) or 'waiting for available work'}")
                try: r.close()
                except Exception: pass
                for _ in range(10):
                    if se.is_set() or (hb and hb.should_stop()): return None
                    time.sleep(1)
                continue
            if r.status_code == 200:
                bad_4xx = 0
                ct = (r.headers.get("content-type") or "").lower()
                if "json" in ct:
                    md = r.json()
                    if md.get("status") == "wait":
                        fill = md.get("poolFill"); total = md.get("poolSize")
                        if fill and total: emit('log', f"⏳ Pool matchmaking {fill}/{total} (waiting for peers)")
                        elif md.get("message"): emit('log', f"⏳ {md.get('message')}")
                        for _ in range(10):
                            if se.is_set() or (hb and hb.should_stop()): return None
                            time.sleep(1)
                        continue
                    return md
                raw = r.content
                if len(raw) >= 4:
                    ml = struct.unpack('<I', raw[:4])[0]
                    if len(raw) >= 4 + ml: return json.loads(raw[4:4 + ml].decode())
                raise RuntimeError("Invalid task metadata response")
            if r.status_code in (429, 503, 504):
                detail = _http_detail(r)
                emit('log', f"[wait] /fl/task HTTP {r.status_code}{': ' + detail if detail else ''} — retrying in 10s")
                time.sleep(10); continue
            if 400 <= r.status_code < 500:
                bad_4xx += 1
                detail = _http_detail(r)
                emit('log', f"[wait] /fl/task HTTP {r.status_code}{': ' + detail if detail else ''} (attempt {bad_4xx}/3)")
                if bad_4xx >= 3:
                    return None
                time.sleep(5); continue
            detail = _http_detail(r)
            emit('log', f"[wait] /fl/task HTTP {r.status_code}{': ' + detail if detail else ''} — retrying in 10s")
            time.sleep(10)
        except (errors.AuthRejected, errors.CoordinatorRejected): raise
        except Exception as e:
            if se.is_set() or (hb and hb.should_stop()): return None
            emit('log', f"Task metadata fetch failed: {e}"); time.sleep(10)
    return None

def _sha256_hex(data): return hashlib.sha256(data).hexdigest()

def _sha256_file(path, piece=8 * 1024 * 1024):
    hs = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(piece), b''): hs.update(b)
    return hs.hexdigest()

def orchestrator_urls(default=None):
    """The primary URL plus CROWDGPT_ORCHESTRATORS (comma-separated), in order, without duplicates."""
    urls = [str(default or config.DEFAULT_SERVER).rstrip("/")]
    for item in (os.environ.get("CROWDGPT_ORCHESTRATORS") or "").split(","):
        item = item.strip().rstrip("/")
        if item and item not in urls: urls.append(item)
    return urls

def _failover_url(url, urls):
    """The URL that follows `url` in the ring of orchestrators, or `url` itself when no base matches."""
    for i, base in enumerate(urls):
        if url.startswith(base):
            rest = url[len(base):]
            return urls[(i + 1) % len(urls)] + rest
    return url

def _post_json_with_retry(url, payload, h, emit, se, timeout=60, retries=4, max_total_wait_s=7200, srv=None):
    last_err = None; real_attempts = 0; total_waited = 0.0
    urls = orchestrator_urls(srv)
    current = url
    while True:
        if se.is_set(): raise KeyboardInterrupt("Stop requested")
        try:
            r = requests.post(current, json=payload, headers=h, timeout=timeout)
            if r.status_code in (429, 503):
                try: retry_after = max(1, int(r.headers.get("Retry-After", "60")))
                except ValueError: retry_after = 60
                if total_waited + retry_after > max_total_wait_s: return r
                emit("log", f"⏳ {r.status_code} {current}; waiting {retry_after}s")
                if se.wait(min(retry_after, 3600)): raise KeyboardInterrupt("Stop requested")
                total_waited += retry_after; continue
            if 400 <= r.status_code < 500:
                # A refused submit explains itself in the body, and raise_for_status() throws
                # that away: the operator then sees only "400 Client Error: Bad Request" and
                # cannot tell which server-side check failed. Cost of not doing this: a full
                # night where every round was discarded as "Invalid sparse delta" with no
                # visible reason.
                try:
                    detail = r.json().get("detail")
                except Exception:
                    detail = None
                emit("log", f"❌ {r.status_code} refused by {current}: "
                            f"{detail if detail is not None else r.text[:300]}")
                if r.status_code not in (408, 425):
                    return r  # The caller needs the coordinator's rejection and its response body.
            r.raise_for_status(); return r
        except KeyboardInterrupt: raise
        except Exception as e:
            last_err = e; real_attempts += 1
            if real_attempts >= retries: break
            nxt = _failover_url(current, urls)
            if nxt != current:
                emit("log", f"POST retry {real_attempts}/{retries} on {nxt}: {e}"); current = nxt
            else:
                emit("log", f"POST retry {real_attempts}/{retries}: {e}")
            if se.wait(min(20, 2 ** real_attempts)):
                raise KeyboardInterrupt("Stop requested")
    raise RuntimeError(f"POST {url} failed: {last_err}")

def _get_with_failover(srv, path, *, headers=None, timeout=30, emit=None, se=None,
                       stream=False, params=None, retries=4):
    """GET through the rotating orchestrator list.

    A connection error or timeout moves to the next base URL; an HTTP response
    (including 4xx/5xx) is returned unchanged so the caller keeps its existing
    refusal handling. This is what lets a client waiting on a dead node move to
    a live one instead of polling the dead address forever.
    """
    urls = orchestrator_urls(srv)
    current = urls[0]
    last = None
    for attempt in range(max(1, int(retries))):
        if se is not None and se.is_set():
            raise KeyboardInterrupt("Stop requested")
        try:
            return requests.get(f"{current}{path}", headers=headers, timeout=timeout,
                                params=params, stream=stream)
        except Exception as exc:
            last = exc
            nxt = _failover_url(current, urls)
            if nxt != current:
                if emit is not None:
                    emit('log', f"GET retry {attempt + 1}/{retries} on {nxt}: {exc}")
                current = nxt
            elif emit is not None:
                emit('log', f"GET retry {attempt + 1}/{retries}: {exc}")
            if se is not None and se.is_set():
                raise KeyboardInterrupt("Stop requested")
            time.sleep(min(2, 2 ** attempt))
    raise RuntimeError(f"GET {path} failed on every orchestrator: {last}")
