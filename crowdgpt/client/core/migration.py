"""One-time move of a checkpoints folder left in the working directory by old versions."""

import logging
import os
import shutil
from pathlib import Path

from crowdgpt.client.core import launcher, storage

log = logging.getLogger("client")


def _migrate_cwd_checkpoints():
    old = Path.cwd() / "checkpoints"
    try:
        if not old.is_dir() or old.resolve() == storage.CHECKPOINT_DIR:
            return
    except OSError:
        return
    for name in ("hf_weights", "auth_token.json", "selected_backend.json", "selected_vram.json"):
        src, dst = old / name, storage.CHECKPOINT_DIR / name
        if src.exists() and not dst.exists():
            try:
                shutil.move(str(src), str(dst))
                log.info(f"[cache] moved {src} -> {dst}")
            except Exception as e:
                log.warning(f"[cache] could not move {src}: {e}")
    try:
        old.rmdir()
    except OSError:
        pass


if not launcher._DOCTOR_ONLY:
    try:
        _migrate_cwd_checkpoints()
    except Exception:
        pass
    if storage.AUTH_TOKEN_FILE.exists():
        try:
            os.chmod(str(storage.AUTH_TOKEN_FILE), 0o600)
        except OSError:
            pass
