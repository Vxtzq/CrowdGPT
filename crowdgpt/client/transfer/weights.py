"""Base weights from Hugging Face: content-addressed cache, safetensors loading, prefetch."""
import gc, logging, os, re
import requests
import torch

from crowdgpt.client.core import storage, config
from crowdgpt.client.transfer import download, task_fetch, transport, upload

log = logging.getLogger("client")


def _weight_cache_path(revision, filename):
    rev = str(revision or "main").strip().replace("/", "_").replace("\\", "_")
    d = storage.CHECKPOINT_DIR / "hf_weights" / rev; d.mkdir(parents=True, exist_ok=True); return d / filename

def _load_safetensors_flat(path, expected_numel, label="weights"):
    try: from safetensors.torch import load_file
    except ImportError as e: raise RuntimeError("Missing dependency: safetensors.") from e
    tensors = load_file(str(path))
    if "weights" in tensors: t = tensors["weights"]
    elif "flat" in tensors: t = tensors["flat"]
    elif len(tensors) == 1: t = next(iter(tensors.values()))
    else: raise RuntimeError(f"{label}: cannot identify tensor key.")
    t = t.contiguous().reshape(-1)
    if t.dtype not in (torch.bfloat16, torch.float32): t = t.to(torch.float32)
    del tensors; gc.collect()
    if t.numel() != int(expected_numel): raise RuntimeError(f"{label} size mismatch: got {t.numel()}, expected {expected_numel}.")
    return t


# =================== LOSS / TRAINING ===================

def _hf_head_identity(url):
    """(content_id, size) of a Hugging Face file WITHOUT following the CDN redirect.
    HF answers the resolve URL with X-Linked-Etag (= sha256 of the LFS file) and X-Linked-Size, so this
    is a tiny request that tells us whether the bytes changed, whatever the commit sha says."""
    try:
        r = requests.head(url, allow_redirects=False, timeout=15)
        cid = r.headers.get("X-Linked-Etag") or r.headers.get("ETag") or ""
        cid = re.sub(r"[^0-9A-Za-z]", "", cid.replace("W/", ""))[:64] or None
        sz = r.headers.get("X-Linked-Size") or (r.headers.get("Content-Length") if r.status_code == 200 else None)
        return cid, (int(sz) if sz and str(sz).isdigit() else None)
    except Exception: return None, None

def _etag_sha256(cid):
    """The X-Linked-Etag Hugging Face sends for an LFS file is its SHA-256. Any other ETag is not."""
    return cid.lower() if cid and re.fullmatch(r"[0-9A-Fa-f]{64}", cid) else None

def _weight_blob_path(role, cid, size, revision):
    d = storage.CHECKPOINT_DIR / "hf_weights" / "blobs"; d.mkdir(parents=True, exist_ok=True)
    key = cid or ("rev-" + re.sub(r"[^0-9A-Za-z]", "", str(revision or "main"))[:40])
    return d / f"{role}__{key}__{int(size or 0)}.safetensors"

def _require_hf_url(url, label):
    """The coordinator names the weight URLs. Only https://huggingface.co is accepted, so a wrong or
    hostile coordinator cannot point the client at another host (one on the user's LAN, say).
    The origin the user set in CROWDGPT_MODELDATA_ENDPOINT (config.MODELDATA_ENDPOINT), if any, is accepted as well."""
    from urllib.parse import urlsplit
    def same_origin(u, base):
        port = {"https": 443, "http": 80}.get(base.scheme)
        return (u.scheme == base.scheme and u.hostname == base.hostname
                and (u.port or port) == (base.port or port) and not u.username)
    allowed = ["https://huggingface.co"] + ([config.MODELDATA_ENDPOINT] if config.MODELDATA_ENDPOINT.rstrip("/") != "https://huggingface.co" else [])
    try: u = urlsplit(str(url)); ok = any(same_origin(u, urlsplit(o)) for o in allowed)
    except ValueError: ok = False
    if not ok: raise RuntimeError(f"{label}: weight URL is not on {' or '.join(allowed)}, refused: {str(url)[:120]}")
    return url

def fetch_weights_from_hf(md, se, emit):
    wcfg = md.get("weights") or {}
    if wcfg.get("source") != "huggingface": raise RuntimeError("Task metadata does not advertise Hugging Face weights.")
    revision = wcfg.get("revision") or "main"; files = wcfg.get("files") or {}
    repo_id = wcfg.get("repo") or config.HF_MODEL_REPO_ID
    model_info = files.get("model") or {}; engram_info = files.get("engram") or {}
    exp_model, exp_engram = task_fetch._expected_weight_params(md)
    need_engram = bool(config.ENGRAM_ACTIVE and exp_engram > 0)
    model_url = model_info.get("url") or f"{config.MODELDATA_ENDPOINT}/{repo_id}/resolve/{revision}/model_bf16.safetensors"
    engram_url = engram_info.get("url") or f"{config.MODELDATA_ENDPOINT}/{repo_id}/resolve/{revision}/engram_bf16.safetensors"
    _require_hf_url(model_url, "model_bf16.safetensors")
    if need_engram: _require_hf_url(engram_url, "engram_bf16.safetensors")
    # SHA-256 published by the coordinator (from the HF LFS listing). When it sends none, the
    # X-Linked-Etag of the file is that same hash. A download with neither is never used.
    expected_sha = {"model": (model_info.get("sha256") or "").lower() or None,
                    "engram": (engram_info.get("sha256") or "").lower() or None}
    jobs = []     # (role, url, path, size, label, cached)
    for role, url, info, label, active in (("model", model_url, model_info, "model_bf16.safetensors", True),
                                           ("engram", engram_url, engram_info, "engram_bf16.safetensors", need_engram)):
        if not active: continue
        cid, hsize = _hf_head_identity(url)
        size = info.get("size") or hsize
        if not size:
            try: size = int(requests.head(url, allow_redirects=True, timeout=30).headers.get("content-length", 0) or 0) or None
            except Exception: pass
        path = _weight_blob_path(role, cid, size, revision)
        cached = path.exists() and ((size is not None and path.stat().st_size == int(size)) or (size is None and path.stat().st_size > 10_000_000))
        jobs.append((role, url, path, size, label, cached, cid))
    need = [j for j in jobs if not j[5]]
    for role, url, path, size, label, cached, cid in need:
        if not (expected_sha.get(role) or _etag_sha256(cid)):
            raise RuntimeError(f"{label}: no SHA-256 to check a download against, so it was not downloaded")
    if need:
        emit("status", "downloading"); emit("overlay_show", {"title_key": "dl_weights", "indeterminate": False})
        emit("log", f"Downloading {', '.join(j[4] for j in need)} from Hugging Face...")
        for role, url, path, size, label, cached, cid in need:
            download._download_file_with_progress(url, path, emit, se, expected_size=size, label=label)
            want = expected_sha.get(role) or _etag_sha256(cid)
            got = transport._sha256_file(path)
            if got != want:
                try: path.unlink()
                except OSError: pass
                raise RuntimeError(f"{label} SHA-256 mismatch: expected {want}, got {got}")
    hits = sum(1 for j in jobs if j[5])
    emit("log", f"Weight cache: {hits}/{len(jobs)} hit ({100 * hits // max(1, len(jobs))}%)")
    for role, url, path, size, label, cached, cid in jobs:
        if cached:
            emit("log", f"♻️ {label} unchanged on Hugging Face ({(cid or 'rev ' + str(revision))[:10]}…): using cached copy, no download")
        try: os.utime(path, None)            # mark as the one in use for pruning
        except Exception: pass
    emit("overlay_hide", {}); emit("status", "preparing")
    paths = {j[0]: j[2] for j in jobs}
    iw = _load_safetensors_flat(paths["model"], exp_model, "model weights")
    ie = _load_safetensors_flat(paths["engram"], exp_engram, "engram weights") if need_engram else None
    try:
        for p in storage.CHECKPOINT_DIR.rglob("*" + storage._PART_SUFFIX):
            if storage._PART_SUFFIX == ".part" and re.search(r"\.gpu-[0-9a-f]{8}\.part$", p.name): continue   # a --gpu worker's
            busy = download._DOWNLOAD_LOCKS.get(p.with_name(p.name[:-len(storage._PART_SUFFIX)]))
            if busy is not None and busy.locked(): continue   # another thread is still downloading it
            try: p.unlink()
            except Exception: pass
    except Exception: pass
    return iw, ie

def prefetch_latest_hf_weights(se=None, emit=None, repo_id=None, need_engram=None):
    """Warm the content-addressed cache for the model repo's latest revision.

    Runs after an upload has been handed off. It never asks the coordinator for
    a task, so it cannot reserve a pool slot that this client will not train.
    """
    try:
        if os.environ.get("CROWDGPT_PREFETCH", "1") == "0": return
        if se is not None and not upload._wait_for_upload(se): return     # let the delta upload finish first
        repo = repo_id or config.HF_MODEL_REPO_ID
        r = requests.get(f"{config.MODELDATA_ENDPOINT}/api/models/{repo}", timeout=15)
        if not r.ok: return
        revision = r.json().get("sha")
        if not revision: return
        want_engram = bool(config.ENGRAM_ACTIVE) if need_engram is None else bool(config.ENGRAM_ACTIVE and need_engram)
        for role, fn, active in (("model", "model_bf16.safetensors", True),
                                 ("engram", "engram_bf16.safetensors", want_engram)):
            if not active or (se is not None and se.is_set()): continue
            url = f"{config.MODELDATA_ENDPOINT}/{repo}/resolve/{revision}/{fn}"
            cid, size = _hf_head_identity(url)
            path = _weight_blob_path(role, cid, size, revision)
            if path.exists() and (size is None or path.stat().st_size == int(size)): continue
            want = _etag_sha256(cid)
            if not want: continue   # a file kept here counts as cached later, so only a checked one is kept
            download._download_file_with_progress(url, path, emit or (lambda *a, **k: None), se,
                                         expected_size=size, label=fn)
            if transport._sha256_file(path) != want:
                try: path.unlink()
                except OSError: pass
    except Exception as e:
        log.debug(f"prefetch skipped: {e}")
