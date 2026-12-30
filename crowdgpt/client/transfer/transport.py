"""HTTP plumbing: retries, orchestrator failover, error detail, file hashes."""
import hashlib, os, re, time
from html import unescape as _html_unescape
import http.client
import requests
from requests.exceptions import ChunkedEncodingError

from crowdgpt.client.core import config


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

def _fetch_with_retry(url, headers=None, timeout=60, retries=5):
    for a in range(retries):
        try:
            r = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True); r.raise_for_status(); return r
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout, ChunkedEncodingError, http.client.IncompleteRead,
                requests.exceptions.HTTPError) as e:
            # A 5xx or 429 from the CDN is usually gone a moment later. Any other HTTP error is final.
            status = getattr(getattr(e, "response", None), "status_code", None)
            if isinstance(e, requests.exceptions.HTTPError) and not (status == 429 or (status or 0) >= 500): raise
            if a < retries - 1:
                # Free the connection of the failed reply before the next try.
                try:
                    if getattr(e, "response", None) is not None: e.response.close()
                except Exception: pass
                time.sleep(2 ** (a + 1))
            else: raise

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

def _post_json_with_retry(url, payload, h, emit, se, timeout=60, retries=4, max_total_wait_s=7200, srv=None, budget_s=None, quiet=()):
    # Transient proxy/server statuses (502/524 while the origin is down or still
    # processing, 503 busy, 409 upload-finalizing) are not refusals. With budget_s
    # (submit init/finalize pass SUBMIT_TRANSIENT_BUDGET_S) they are waited out —
    # responses and network errors alike — until the budget is spent, instead of
    # discarding a finished round after a handful of seconds of retries.
    last_err = None; real_attempts = 0; total_waited = 0.0; transient_waits = 0
    limit_s = budget_s if budget_s is not None else max_total_wait_s
    urls = orchestrator_urls(srv)
    current = url
    while True:
        if se.is_set(): raise KeyboardInterrupt("Stop requested")
        try:
            r = requests.post(current, json=payload, headers=h, timeout=timeout)
            # Only a caller with a budget (submit init) waits out the 5xx/409 family; without one (finalize,
            # which has its own wait for "unanswered, then 409") they keep raising and retrying as before.
            if r.status_code in ((409, 429, 500, 502, 503, 504, 524) if budget_s is not None else (429, 503)):
                wait_s = None
                _ra = r.headers.get("Retry-After") if getattr(r, "headers", None) else None
                if _ra is not None:
                    try: wait_s = max(1, int(_ra))
                    except (TypeError, ValueError): wait_s = None
                if wait_s is None: wait_s = min(60, 5 * (2 ** min(transient_waits, 4)))
                if total_waited + wait_s > limit_s: return r
                emit("log", f"⏳ {r.status_code} {current}; waiting {wait_s}s")
                if se.wait(min(wait_s, 3600)): raise KeyboardInterrupt("Stop requested")
                total_waited += wait_s; transient_waits += 1; continue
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
                if r.status_code not in quiet:   # statuses the caller explains itself
                    emit("log", f"❌ {r.status_code} refused by {current}: "
                                f"{detail if detail is not None else r.text[:300]}")
                if r.status_code not in (408, 425):
                    return r  # The caller needs the coordinator's rejection and its response body.
            r.raise_for_status(); return r
        except KeyboardInterrupt: raise
        except Exception as e:
            last_err = e; real_attempts += 1
            if budget_s is None and real_attempts >= retries: break
            if budget_s is not None and total_waited >= budget_s: break
            wait_s = min(60, 2 ** min(real_attempts, 6)) if budget_s is not None else min(20, 2 ** min(real_attempts, 5))
            nxt = _failover_url(current, urls)
            if nxt != current:
                emit("log", f"POST retry {real_attempts}/{retries} on {nxt}: {e}"); current = nxt
            else:
                emit("log", f"POST retry {real_attempts}/{retries}: {e}")
            if se.wait(min(wait_s, 3600)):
                raise KeyboardInterrupt("Stop requested")
            total_waited += wait_s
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
    attempts = max(1, int(retries))
    for attempt in range(attempts):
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
                    emit('log', f"GET retry {attempt + 1}/{attempts} on {nxt}: {exc}")
                current = nxt
            elif emit is not None:
                emit('log', f"GET retry {attempt + 1}/{attempts}: {exc}")
            if se is not None and se.is_set():
                raise KeyboardInterrupt("Stop requested")
            if attempt + 1 < attempts:
                delay = min(2, 2 ** min(attempt, 2))
                if se is not None:
                    if se.wait(delay):
                        raise KeyboardInterrupt("Stop requested")
                else:
                    time.sleep(delay)
    raise RuntimeError(f"GET {path} failed on every orchestrator: {last}")


def _release_task_on_coordinator(srv, h, tid, emit=None, se=None):
    """Return an incompatible assignment. Only a confirmed release counts as success."""
    if not srv or not tid:
        return False
    urls = orchestrator_urls(srv)
    for attempt in range(3):
        if attempt:
            delay = 2 ** (attempt - 1)
            if se is None:
                time.sleep(delay)
            elif se.wait(delay):
                return False
        if se is not None and se.is_set():
            return False
        current = urls[attempt % len(urls)]
        try:
            r = requests.post(
                f"{current}/fl/task/release",
                params={"taskId": tid},
                headers=h,
                timeout=5,
            )
            if r.status_code == 200:
                body = r.json()
                if isinstance(body, dict) and isinstance(body.get("released"), bool):
                    if emit is not None:
                        emit('log', f"↩️ Task {tid}: " + ("released." if body["released"] else "no longer assigned."))
                    return body["released"]
                reason = "invalid release response"
            elif r.status_code == 409:
                # The coordinator already has our delta.
                return False
            else:
                reason = f"HTTP {r.status_code}"
                if r.status_code not in (408, 429) and r.status_code < 500:
                    break
        except Exception as exc:
            # A timeout or non-JSON proxy response can follow a successful POST.
            # Repeating the same task ID cannot release a newer assignment.
            reason = type(exc).__name__
    if emit is not None:
        emit('log', f"⚠️ Could not confirm release of task {tid} ({reason}).")
    return False
