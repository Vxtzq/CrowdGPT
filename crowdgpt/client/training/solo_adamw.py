"""Persist inner AdamW state across consecutive solo tasks (DiLoCo warm-start).

Solo tasks (``cohortSize == 1`` or non-cohort rounds) have no cross-check partner, so
keeping the dense base optimizer's ``(m, v, step)`` state on disk between consecutive
solo tasks avoids cold-start AdamW re-estimation and lets warm-started tasks skip
redundant LR warmup.

Paired cross-check tasks (``cohortSize >= 2``) never load or overwrite the persisted
state and always run cold-start AdamW with the server's ``targetWarmupSteps`` so cohort
partners remain aligned.
"""
import gc
import json
import logging
import math
import os
import secrets
import shutil
import time
from pathlib import Path

import torch

from crowdgpt.client.core import storage
from crowdgpt.client.training import adamw

log = logging.getLogger("client")

SCHEMA = "solo-adamw-1"


def _config():
    """Parse solo AdamW persistence settings from the environment."""
    raw_en = os.environ.get("CROWDGPT_SOLO_ADAMW_PERSIST", "1").strip().lower()
    enabled = raw_en not in ("0", "false", "no", "off")

    raw_skip = os.environ.get("CROWDGPT_SOLO_ADAMW_SKIP_WARMUP", "1").strip().lower()
    skip_warmup = raw_skip not in ("0", "false", "no", "off")

    try:
        max_gap = int(float(os.environ.get("CROWDGPT_SOLO_ADAMW_MAX_STEP_GAP", "64").strip()))
    except ValueError:
        max_gap = 64
    max_gap = max(0, max_gap)

    try:
        max_age_s = float(os.environ.get("CROWDGPT_SOLO_ADAMW_MAX_AGE_S", "14400").strip())
        if not math.isfinite(max_age_s):
            max_age_s = 14400.0
    except ValueError:
        max_age_s = 14400.0
    max_age_s = max(0.0, max_age_s)

    try:
        min_avail_gb = float(os.environ.get("CROWDGPT_SOLO_ADAMW_MIN_AVAIL_GB", "3.0").strip())
        if not math.isfinite(min_avail_gb):
            min_avail_gb = 3.0
    except ValueError:
        min_avail_gb = 3.0
    min_avail_gb = max(0.0, min_avail_gb)

    try:
        min_disk_gb = float(os.environ.get("CROWDGPT_SOLO_ADAMW_MIN_DISK_GB", "4.0").strip())
        if not math.isfinite(min_disk_gb):
            min_disk_gb = 4.0
    except ValueError:
        min_disk_gb = 4.0
    min_disk_gb = max(0.0, min_disk_gb)

    return {
        "enabled": enabled,
        "skip_warmup": skip_warmup,
        "max_step_gap": max_gap,
        "max_age_s": max_age_s,
        "min_avail_gb": min_avail_gb,
        "min_disk_gb": min_disk_gb,
    }


def is_solo_task(md, cohort_mode: bool) -> bool:
    """Return True when the task has no cross-check partner (solo / power / legacy non-cohort)."""
    cc = (md or {}).get("crossCheck") or {}
    if cc.get("isSolo") is not None:
        return bool(cc.get("isSolo"))
    cohort_size = cc.get("cohortSize")
    if cohort_size is not None:
        try:
            return int(cohort_size) == 1
        except (TypeError, ValueError):
            return False
    return not bool(cohort_mode)


def _store_dir() -> Path:
    return storage._state_dir() / "solo_adamw"


def _paths():
    root = _store_dir()
    return root / "meta.json", root / "state.pt"


def clear() -> None:
    """Remove any persisted solo AdamW state and temporary files from disk."""
    root = _store_dir()
    for name in ("meta.json", "meta.json.tmp", "state.pt", "state.pt.tmp"):
        try:
            (root / name).unlink(missing_ok=True)
        except OSError as e:
            log.warning(f"Could not delete solo AdamW file {name}: {e}")


def _available_ram_bytes():
    """Return available host RAM in bytes (cgroup-aware), or None when unavailable."""
    try:
        from crowdgpt.client.device import offload_plan
        val = offload_plan._available_training_ram()
        if val is not None:
            return int(val)
    except Exception:
        pass
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def _host_copy_multiplier(ob) -> int:
    """Host-resident / unified-memory optimizers transiently hold 2x state during load_state_dict."""
    for o in getattr(ob, "opts", ()) or ():
        if hasattr(o, "host") and hasattr(o, "opt"):
            return 2
        for g in getattr(o, "param_groups", ()) or ():
            for p in g.get("params") or ():
                if getattr(getattr(p, "device", None), "type", None) in ("cpu", "mps"):
                    return 2
    return 1


def _has_ram_for_state(need_bytes: int, min_avail_gb: float) -> bool:
    """Guard against loading a multi-GB optimizer state dict on tight-RAM machines."""
    if need_bytes <= 0 or min_avail_gb <= 0.0:
        return True
    avail = _available_ram_bytes()
    if avail is None:
        return False
    return avail >= int(need_bytes) + int(min_avail_gb * (1024 ** 3))


def _has_disk_for_state(target_dir: Path, need_bytes: int, min_disk_gb: float) -> bool:
    """Guard against writing a multi-GB optimizer state file when disk space is tight."""
    if need_bytes <= 0 or min_disk_gb <= 0.0:
        return True
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        free = int(shutil.disk_usage(probe).free)
    except OSError:
        return False
    return free >= int(need_bytes) + int(min_disk_gb * (1024 ** 3))


def _layout_json(ob):
    """JSON-serializable optimizer layout matching ``_MultiOpt._layout()``."""
    return [[kind, [list(s) for s in shapes]] for kind, shapes in ob._layout()]


def _is_supported_optimizer(ob, model=None) -> bool:
    if getattr(torch, "__crowdgpt_stub__", False) is True:
        return False
    if not isinstance(getattr(torch, "Tensor", None), type):
        return False
    if model is not None and getattr(model, "_mx250_stream_reported", False):
        return False
    if not isinstance(ob, adamw._MultiOpt) or not getattr(ob, "opts", None):
        return False
    return True


def _estimate_state_bytes(ob) -> int:
    total = 0
    for o in getattr(ob, "opts", ()) or ():
        inner = getattr(o, "opt", o)
        st = getattr(inner, "state", None) or {}
        for entry in st.values():
            if isinstance(entry, dict):
                for val in entry.values():
                    if isinstance(val, torch.Tensor):
                        total += int(val.numel()) * int(val.element_size())
    return total


def _state_tensors_finite(optim_state) -> bool:
    """Return False if any floating-point tensor inside a serialized ``_MultiOpt`` state is non-finite."""
    opts = (optim_state or {}).get("optimizers") or ()
    for opt_sd in opts:
        state_map = (opt_sd or {}).get("state") or {}
        for entry in state_map.values():
            if not isinstance(entry, dict):
                continue
            for val in entry.values():
                if isinstance(val, torch.Tensor) and val.is_floating_point():
                    if not bool(torch.isfinite(val).all()):
                        return False
    return True


def _capture_hparams(ob):
    saved = []
    for o in ob.opts:
        saved.append([{k: v for k, v in g.items() if k != "params"} for g in o.param_groups])
    return saved


def _restore_hparams(ob, saved) -> None:
    for o, groups_hp in zip(ob.opts, saved):
        for g, hp in zip(o.param_groups, groups_hp):
            for k, v in hp.items():
                g[k] = v


def _clear_optimizer_states(ob) -> None:
    for o in getattr(ob, "opts", ()) or ():
        inner = getattr(o, "opt", o)
        st = getattr(inner, "state", None)
        if hasattr(st, "clear"):
            st.clear()


def _read_meta(meta_path: Path):
    if not meta_path.exists():
        return None
    try:
        with open(meta_path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _compute_step_gap(meta, global_step):
    if not isinstance(meta, dict):
        return None
    prev = meta.get("global_step")
    if (isinstance(global_step, int) and not isinstance(global_step, bool)
            and isinstance(prev, int) and not isinstance(prev, bool)):
        return int(global_step) - int(prev)
    return None


def _meta_expiry_reason(meta, *, model_version: str, global_step, now_ts: float, cfg: dict, track_id: str = ""):
    """Return a non-None reset reason if saved metadata is invalid or expired."""
    if not isinstance(meta, dict) or meta.get("schema") != SCHEMA or not meta.get("token"):
        return "reset_corrupt"
    if str(meta.get("model_version") or "") != str(model_version or ""):
        return "reset_model"
    if str(meta.get("track_id") or "") != str(track_id or ""):
        return "reset_track"
    gap = _compute_step_gap(meta, global_step)
    if gap is not None and gap < 0:
        return "reset_rollback"
    if gap is not None and gap > cfg["max_step_gap"]:
        return "reset_stale"
    saved_at = meta.get("saved_at")
    if cfg["max_age_s"] > 0.0 and isinstance(saved_at, (int, float)):
        age = max(0.0, float(now_ts) - float(saved_at))
        if age > cfg["max_age_s"]:
            return "reset_expired"
    return None


def _should_skip_warmup(*, cfg: dict, warmup_steps: int, expected_opt_steps) -> bool:
    """Skip cold-start LR warmup on warm-started solo tasks unless the task is shorter than warmup.

    A tiny round-end task (``expected_opt_steps < warmup_steps``) would otherwise jump up
    to ~3-4x larger delta norm than a cold-started peer under linear warmup, risking the
    server's ``adaptive_solo:norm_envelope`` upper bound.
    """
    if not cfg["skip_warmup"]:
        return False
    ws = max(0, int(warmup_steps or 0))
    if ws <= 0:
        return False
    if expected_opt_steps is not None and int(expected_opt_steps) < ws:
        return False
    return True


def maybe_restore(
    ob,
    *,
    model=None,
    is_solo: bool,
    resumed_unit: bool = False,
    global_step=None,
    model_version: str = "",
    track_id: str = "",
    warmup_steps: int = 0,
    expected_opt_steps=None,
    emit=None,
    now_ts=None,
):
    """Restore persisted solo AdamW state into ``ob`` when eligible.

    Always returns a status dict with keys ``warm`` (bool), ``skip_warmup`` (bool),
    ``status`` (str), ``tasks`` (int), and ``step_gap`` (int or None).
    Never raises on corrupt/incompatible disk state; falls back to fresh cold-start AdamW.
    """
    cfg = _config()
    now = time.time() if now_ts is None else float(now_ts)
    meta_path, state_path = _paths()

    if not cfg["enabled"]:
        if meta_path.exists() or state_path.exists():
            clear()
        return {"warm": False, "skip_warmup": False, "status": "disabled", "tasks": 0, "step_gap": None}

    if not _is_supported_optimizer(ob, model=model):
        return {"warm": False, "skip_warmup": False, "status": "unsupported", "tasks": 0, "step_gap": None}

    if resumed_unit:
        return {"warm": False, "skip_warmup": False, "status": "unit_resumed", "tasks": 0, "step_gap": None}

    meta = _read_meta(meta_path)
    gap = _compute_step_gap(meta, global_step)

    if not is_solo:
        # Paired cross-check tasks always cold-start; prune any already-expired solo state.
        if meta is not None:
            expired = _meta_expiry_reason(
                meta, model_version=model_version, global_step=global_step, now_ts=now, cfg=cfg, track_id=track_id
            )
            if expired is not None or not state_path.exists():
                clear()
                return {"warm": False, "skip_warmup": False, "status": "paused_expired", "tasks": 0, "step_gap": gap}
            return {"warm": False, "skip_warmup": False, "status": "paused", "tasks": int(meta.get("tasks", 0)), "step_gap": gap}
        if state_path.exists():
            clear()
        return {"warm": False, "skip_warmup": False, "status": "paired", "tasks": 0, "step_gap": None}

    if meta is None or not state_path.exists():
        if meta_path.exists() or state_path.exists():
            clear()
        return {"warm": False, "skip_warmup": False, "status": "fresh", "tasks": 0, "step_gap": None}

    reason = _meta_expiry_reason(
        meta, model_version=model_version, global_step=global_step, now_ts=now, cfg=cfg, track_id=track_id
    )
    if reason is not None:
        clear()
        return {"warm": False, "skip_warmup": False, "status": reason, "tasks": 0, "step_gap": gap}

    cur_layout = _layout_json(ob)
    if meta.get("layout") != cur_layout:
        clear()
        return {"warm": False, "skip_warmup": False, "status": "reset_layout", "tasks": 0, "step_gap": gap}

    try:
        file_bytes = int(state_path.stat().st_size)
    except OSError:
        clear()
        return {"warm": False, "skip_warmup": False, "status": "reset_corrupt", "tasks": 0, "step_gap": gap}

    need_ram = file_bytes * _host_copy_multiplier(ob)
    if not _has_ram_for_state(need_ram, cfg["min_avail_gb"]):
        if callable(emit):
            emit("log", f"[ADAMW] solo optimizer restore skipped (low RAM for {file_bytes / (1024 ** 3):.2f} GiB state)")
        return {"warm": False, "skip_warmup": False, "status": "low_ram", "tasks": 0, "step_gap": gap}

    saved_hparams = _capture_hparams(ob)
    payload = optim_state = None
    try:
        payload = torch.load(state_path, map_location="cpu", weights_only=False)
        if (not isinstance(payload, dict)
                or payload.get("schema") != SCHEMA
                or payload.get("token") != meta.get("token")
                or "optim_base" not in payload):
            raise ValueError("solo AdamW state token/schema mismatch")
        optim_state = payload["optim_base"]
        ob.check_state_dict(optim_state)
        if not _state_tensors_finite(optim_state):
            raise ValueError("solo AdamW state contains non-finite values")
        ob.load_state_dict(optim_state)
        _restore_hparams(ob, saved_hparams)
    except Exception as e:
        _clear_optimizer_states(ob)
        _restore_hparams(ob, saved_hparams)
        clear()
        log.warning(f"Solo AdamW state restore failed ({e}); starting fresh")
        return {"warm": False, "skip_warmup": False, "status": "load_error", "tasks": 0, "step_gap": gap}
    finally:
        payload = optim_state = None
        gc.collect()

    tasks = int(meta.get("tasks", 0))
    skip_w = _should_skip_warmup(cfg=cfg, warmup_steps=warmup_steps, expected_opt_steps=expected_opt_steps)
    if callable(emit):
        gap_txt = f", step_gap={gap}" if gap is not None else ""
        w_txt = ", warmup=0" if skip_w else (f", warmup={int(warmup_steps)}" if int(warmup_steps or 0) > 0 else "")
        emit("log", f"[ADAMW] restored solo optimizer state ({file_bytes / (1024 ** 3):.2f} GiB, tasks={tasks}{gap_txt}{w_txt})")
    return {"warm": True, "skip_warmup": skip_w, "status": "restored", "tasks": tasks, "step_gap": gap}


def maybe_save(
    ob,
    *,
    model=None,
    global_step=None,
    model_version: str = "",
    track_id: str = "",
    opt_steps: int = 0,
    prev_tasks: int = 0,
    emit=None,
    now_ts=None,
):
    """Persist ``ob``'s AdamW state atomically to disk after a completed finite solo task."""
    cfg = _config()
    if not cfg["enabled"] or int(opt_steps or 0) <= 0:
        return {"saved": False, "status": "disabled" if not cfg["enabled"] else "no_steps"}
    if not _is_supported_optimizer(ob, model=model):
        return {"saved": False, "status": "unsupported"}

    est_bytes = _estimate_state_bytes(ob)
    if est_bytes <= 0:
        return {"saved": False, "status": "empty"}

    root = _store_dir()
    meta_path, state_path = _paths()
    # The existing state.pt is already reflected in disk_usage().free while state.pt.tmp
    # is written alongside it before atomic os.replace, so est_bytes of additional space is needed.
    if not _has_disk_for_state(root, est_bytes, cfg["min_disk_gb"]):
        clear()
        if callable(emit):
            emit("log", f"[ADAMW] solo optimizer save skipped (low disk space for {est_bytes / (1024 ** 3):.2f} GiB state)")
        return {"saved": False, "status": "low_disk"}

    optim_state = ob.state_dict()
    if not _state_tensors_finite(optim_state):
        clear()
        return {"saved": False, "status": "nonfinite"}

    token = secrets.token_hex(16)
    step_now = int(global_step) if isinstance(global_step, int) and not isinstance(global_step, bool) else None
    now = time.time() if now_ts is None else float(now_ts)
    tasks = int(prev_tasks) + 1

    root.mkdir(parents=True, exist_ok=True)
    state_tmp = state_path.with_suffix(".pt.tmp")
    meta_tmp = meta_path.with_suffix(".json.tmp")
    try:
        torch.save({"schema": SCHEMA, "token": token, "optim_base": optim_state}, state_tmp)
        os.replace(state_tmp, state_path)
        actual_bytes = int(state_path.stat().st_size)
        meta = {
            "schema": SCHEMA,
            "token": token,
            "model_version": str(model_version or ""),
            "track_id": str(track_id or ""),
            "global_step": step_now,
            "saved_at": now,
            "layout": _layout_json(ob),
            "state_bytes": actual_bytes,
            "tasks": tasks,
            "opt_steps": int(opt_steps),
        }
        with open(meta_tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f, separators=(",", ":"))
        os.replace(meta_tmp, meta_path)
    except Exception as e:
        log.warning(f"Solo AdamW state save failed: {e}")
        for p in (state_tmp, meta_tmp):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        return {"saved": False, "status": "save_error"}
    finally:
        optim_state = None

    if callable(emit):
        emit("log", f"[ADAMW] saved solo optimizer state ({actual_bytes / (1024 ** 3):.2f} GiB, tasks={tasks})")
    return {"saved": True, "status": "saved", "tasks": tasks, "bytes": actual_bytes}
