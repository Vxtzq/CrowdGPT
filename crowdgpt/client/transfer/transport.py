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
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout, ChunkedEncodingError, http.client.IncompleteRead):
            if a < retries - 1: time.sleep(2 ** (a + 1))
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
