"""Pruning old weight revisions and stale partial files."""
import json, logging, os, shutil, time
from pathlib import Path

from crowdgpt.client.core import launcher, storage
from crowdgpt.client.transfer import download, upload

log = logging.getLogger("client")


MAX_CACHED_REVISIONS = 2; MAX_HF_CACHE_GB = 8.0; STALE_PART_AGE_SEC = 60 * 60; STALE_BAK_AGE_SEC = 24 * 60 * 60


def _write_text_atomic(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        tmp.write_text(text, encoding=encoding)
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _load_role_anchors(blobs: Path, role: str) -> dict:
    """Return ``{target_filename: anchor_filename}`` for ``role`` (with legacy ``.anchor`` fallback)."""
    anchors = {}
    multi = blobs / f"{role}.anchors.json"
    if multi.is_file():
        try:
            raw = json.loads(multi.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(k, str) and isinstance(v, str) and k and v:
                        anchors[k] = v
        except (OSError, ValueError):
            pass
        return anchors
    legacy = blobs / f"{role}.anchor"
    if legacy.is_file():
        try:
            target, anchor = legacy.read_text(encoding="ascii").splitlines()
            if target and anchor:
                anchors[target] = anchor
        except (OSError, ValueError):
            pass
    return anchors


def record_role_anchor(blobs: Path, role: str, target_name: str, anchor_name: str) -> None:
    """Persist ``target_name -> anchor_name`` atomically so concurrent tracks do not overwrite each other's anchor."""
    anchors = _load_role_anchors(blobs, role)
    anchors[str(target_name)] = str(anchor_name)
    _write_text_atomic(blobs / f"{role}.anchors.json", json.dumps(anchors, sort_keys=True), encoding="utf-8")
    _write_text_atomic(blobs / f"{role}.anchor", f"{target_name}\n{anchor_name}", encoding="ascii")

def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                try: total += p.stat().st_size
                except Exception: pass
    except Exception: pass
    return total

def _safe_stat(path: Path):
    try: return path.stat()
    except OSError: return None

def _safe_rmtree(path: Path):
    try:
        if path.is_dir(): shutil.rmtree(path, ignore_errors=True)
    except Exception: pass

def prune_hf_cache(keep_revision: str = None, log_fn=None):
    """v2.9: weights live in hf_weights/blobs/<role>__<sha256>__<size>.safetensors (content-addressed).
    Keep the newest MAX_CACHED_REVISIONS file per role; legacy per-revision folders (<= v2.8) are removed."""
    def _log(msg):
        if log_fn is not None:
            try: log_fn(msg)
            except Exception: pass
        log.info(msg)
    try:
        hf_root = storage.CHECKPOINT_DIR / "hf_weights"
        if hf_root.is_dir():
            for p in list(hf_root.iterdir()):
                if p.is_dir() and p.name != "blobs":
                    sz = _dir_size_bytes(p); _safe_rmtree(p); _log(f"[cache] removed legacy revision folder {p.name} ({sz/1024**2:.0f} MB)")
            blobs = hf_root / "blobs"
            if blobs.is_dir():
                groups = {}
                for f in blobs.glob("*.safetensors"): groups.setdefault(f.name.split("__", 1)[0], []).append(f)
                for role, fs in groups.items():
                    dated = []
                    for p in fs:
                        st = _safe_stat(p)
                        if st is not None: dated.append((st.st_mtime, st.st_size, p))
                    dated.sort(key=lambda item: item[0], reverse=True)
                    # Several intermediate commits (and separate tracks such as canonical + canary)
                    # can each rely on a full anchor. Retain every anchor whose target stays within
                    # the newest MAX_CACHED_REVISIONS window, subject to the overall size cap.
                    anchors = _load_role_anchors(blobs, role)
                    kept_targets = {f.name for _, _, f in dated[:MAX_CACHED_REVISIONS]}
                    protected_anchors = {anchors[t] for t in kept_targets if t in anchors}
                    for _, sz, f in dated[MAX_CACHED_REVISIONS:]:
                        if f.name in protected_anchors: continue
                        try: f.unlink(); _log(f"[cache] pruned old {role} weights ({sz/1024**2:.0f} MB)")
                        except Exception: pass
                    if anchors:
                        pruned_map = {t: a for t, a in anchors.items() if t in kept_targets}
                        if pruned_map != anchors:
                            if pruned_map:
                                _write_text_atomic(blobs / f"{role}.anchors.json", json.dumps(pruned_map, sort_keys=True), encoding="utf-8")
                                newest_t = next((f.name for _, _, f in dated[:MAX_CACHED_REVISIONS] if f.name in pruned_map), None)
                                if newest_t:
                                    _write_text_atomic(blobs / f"{role}.anchor", f"{newest_t}\n{pruned_map[newest_t]}", encoding="ascii")
                            else:
                                try:
                                    (blobs / f"{role}.anchors.json").unlink(missing_ok=True)
                                except OSError:
                                    pass
                                try:
                                    (blobs / f"{role}.anchor").unlink(missing_ok=True)
                                except OSError:
                                    pass
                files = []
                for f in blobs.glob("*.safetensors"):
                    st = _safe_stat(f)
                    if st is not None: files.append((st.st_mtime, st.st_size, f))
                files.sort(key=lambda item: item[0])
                total = sum(sz for _, sz, _ in files); cap = int(MAX_HF_CACHE_GB * 1024**3)
                while total > cap and len(files) > 1:
                    _, sz, victim = files.pop(0)
                    try: victim.unlink(); total -= sz; _log(f"[cache] pruned {victim.name} for size cap ({sz/1024**2:.0f} MB)")
                    except FileNotFoundError: total -= sz
                    except Exception: pass
            try:
                if hf_root.is_dir() and not any(hf_root.iterdir()): hf_root.rmdir()
            except Exception: pass
        now = time.time()
        try:
            with download._DOWNLOAD_LOCKS_GUARD:
                active_dests = [dest.resolve() for dest, lock in download._DOWNLOAD_LOCKS.items() if lock.locked()]
            for part in storage.CHECKPOINT_DIR.rglob("*.part"):
                try:
                    part_resolved = part.resolve()
                    if any(part_resolved.parent == dest.parent and part_resolved.name.startswith(dest.name + ".") for dest in active_dests):
                        continue
                    if now - part.stat().st_mtime > STALE_PART_AGE_SEC: part.unlink(); _log(f"[cache] removed stale {part.name}")
                except Exception: pass
        except Exception: pass
        try:
            if not upload._upload_active():
                for f in storage._state_dir().glob("delta-*.gz"):       # a --gpu worker's deltas live in its own folder
                    try:
                        if now - f.stat().st_mtime > STALE_PART_AGE_SEC: f.unlink(); _log(f"[cache] removed stale {f.name}")
                    except Exception: pass
        except Exception: pass
        try:
            here = launcher.CLIENT_FILE.resolve().parent
            # next to client.py (an update's copies), and in the release's own folder, recursively (those of `--repair`);
            # a developer's *.bak elsewhere under crowdgpt/ (hivemind/, ng/, research/) is theirs
            copies = [f for pat in ("*.bak", "*.new") for f in (*here.glob(pat), *(here / "crowdgpt" / "client").rglob(pat))]
            for f in copies:
                try:
                    if now - f.stat().st_mtime > STALE_BAK_AGE_SEC: f.unlink(); _log(f"[cache] removed stale {f.relative_to(here).as_posix()}")
                except Exception: pass
        except Exception: pass
    except Exception as e: log.warning(f"[cache] prune failed: {e}")
