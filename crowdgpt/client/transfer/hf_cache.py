"""Pruning old weight revisions and stale partial files."""

import logging
import shutil
import time
from pathlib import Path

from crowdgpt.client.core import launcher, storage
from crowdgpt.client.transfer import upload

log = logging.getLogger("client")


MAX_CACHED_REVISIONS = 1
MAX_HF_CACHE_GB = 6.0
STALE_PART_AGE_SEC = 60 * 60
STALE_BAK_AGE_SEC = 24 * 60 * 60


def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except Exception:
                    pass
    except Exception:
        pass
    return total


def _safe_rmtree(path: Path):
    try:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
    except Exception:
        pass


def prune_hf_cache(keep_revision: str = None, log_fn=None):
    """v2.9: weights live in hf_weights/blobs/<role>__<sha256>__<size>.safetensors (content-addressed).
    Keep the newest MAX_CACHED_REVISIONS file per role; legacy per-revision folders (<= v2.8) are removed."""

    def _log(msg):
        if log_fn is not None:
            try:
                log_fn(msg)
            except Exception:
                pass
        log.info(msg)

    try:
        hf_root = storage.CHECKPOINT_DIR / "hf_weights"
        if hf_root.is_dir():
            for p in list(hf_root.iterdir()):
                if p.is_dir() and p.name != "blobs":
                    sz = _dir_size_bytes(p)
                    _safe_rmtree(p)
                    _log(f"[cache] removed legacy revision folder {p.name} ({sz / 1024**2:.0f} MB)")
            blobs = hf_root / "blobs"
            if blobs.is_dir():
                groups = {}
                for f in blobs.glob("*.safetensors"):
                    groups.setdefault(f.name.split("__", 1)[0], []).append(f)
                for role, fs in groups.items():
                    fs.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
                    for f in fs[MAX_CACHED_REVISIONS:]:
                        try:
                            sz = f.stat().st_size
                            f.unlink()
                            _log(f"[cache] pruned old {role} weights ({sz / 1024**2:.0f} MB)")
                        except Exception:
                            pass
                files = sorted(blobs.glob("*.safetensors"), key=lambda p: p.stat().st_mtime if p.exists() else 0)
                total = sum(f.stat().st_size for f in files if f.exists())
                cap = int(MAX_HF_CACHE_GB * 1024**3)
                while total > cap and len(files) > 1:
                    victim = files.pop(0)
                    try:
                        sz = victim.stat().st_size
                        victim.unlink()
                        total -= sz
                        _log(f"[cache] pruned {victim.name} for size cap ({sz / 1024**2:.0f} MB)")
                    except Exception:
                        pass
            try:
                if hf_root.is_dir() and not any(hf_root.iterdir()):
                    hf_root.rmdir()
            except Exception:
                pass
        now = time.time()
        try:
            for part in storage.CHECKPOINT_DIR.rglob("*.part"):
                try:
                    if now - part.stat().st_mtime > STALE_PART_AGE_SEC:
                        part.unlink()
                        _log(f"[cache] removed stale {part.name}")
                except Exception:
                    pass
        except Exception:
            pass
        try:
            if not upload._upload_active():
                for f in storage._state_dir().glob("delta-*.gz"):  # a --gpu worker's deltas live in its own folder
                    try:
                        if now - f.stat().st_mtime > STALE_PART_AGE_SEC:
                            f.unlink()
                            _log(f"[cache] removed stale {f.name}")
                    except Exception:
                        pass
        except Exception:
            pass
        try:
            here = launcher.CLIENT_FILE.resolve().parent
            # next to client.py (an update's copies), and in the release's own folder, recursively (those of `--repair`);
            # a developer's *.bak elsewhere under crowdgpt/ (hivemind/, ng/, research/) is theirs
            copies = [
                f for pat in ("*.bak", "*.new") for f in (*here.glob(pat), *(here / "crowdgpt" / "client").rglob(pat))
            ]
            for f in copies:
                try:
                    if now - f.stat().st_mtime > STALE_BAK_AGE_SEC:
                        f.unlink()
                        _log(f"[cache] removed stale {f.relative_to(here).as_posix()}")
                except Exception:
                    pass
        except Exception:
            pass
    except Exception as e:
        log.warning(f"[cache] prune failed: {e}")
