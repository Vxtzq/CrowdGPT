"""Reads a task's cross-check settings: seed, steps, batch size, optimizer, autocast."""
import os

from crowdgpt.client.core import errors, config
from crowdgpt.client.transfer import delta_codec
from crowdgpt.client.device import device_state, optim_capability
from crowdgpt.client.training import learning_rate


def _cohort_batch_layout(md, steps, batch, accum, recommended, requested):
    """Repack the same ordered samples into the same optimizer windows."""
    if (md.get("crossCheck") or {}).get("flexibleMicrobatch") is not True:
        return steps, batch, accum
    if not all(type(value) is int and value > 0 for value in (steps, batch, accum)):
        return steps, batch, accum
    samples_per_update = batch * accum
    total_samples = batch * steps
    if requested == "auto":
        candidates = [size for size in config.ALLOWED_BATCH_SIZES if size <= recommended]
    else:
        candidates = [int(requested)] if requested in {str(size) for size in config.ALLOWED_BATCH_SIZES} else []
    for size in reversed(candidates):
        if samples_per_update % size == 0 and total_samples % size == 0:
            return total_samples // size, size, samples_per_update // size
    return steps, batch, accum


def _cpu_calibration_batch(x, y, full_sl):
    try: limit = int(os.environ.get("CROWDGPT_CPU_CAL_TOKENS", "32"))
    except (TypeError, ValueError): limit = 32
    limit = max(8, min(128, limit)); step_sl = max(1, min(int(full_sl), int(x.shape[1]), int(y.shape[1]), limit))
    return x[:, :step_sl].contiguous(), y[:, :step_sl].contiguous(), step_sl

def _cohort_optimizer(target, emit):
    if target in ("adamw_fp32", "adamw32"):
        if optim_capability._predict_optim(device_state.train_backend) == "adamw8bit":
            emit('log', "[COHORT] pool forces fp32 (client native=adamw8bit, downgrading)")
        return "adamw32"
    if target in ("adamw8bit", "adamw8"):
        if not optim_capability._optimizer_8bit_available(device_state.train_backend):
            raise errors.CohortAbort(f"This task requires AdamW8bit. The selected {device_state.train_backend} backend cannot run it.")
        return "adamw8bit"
    if target and target != "any":
        emit('log', f"[COHORT] unknown targetOptimizer={target!r} — using native")
    return None

def _parse_task_meta(md, emit):
    mc = md.get("modelConfig") or {}
    tid = md.get("taskId"); gs = md.get("globalStep"); sl = int(mc.get("maxSeqLen") or config.MAX_SEQ_LEN); cc_cfg = md.get("crossCheck") or {}
    # The coordinator's codec instruction, recorded before the cohort checks below so it
    # applies even in a solo/power pool. It is what makes 100 volunteers go sparse without a
    # per-machine env var; `_effective_codec()` still lets a local CROWDGPT_DELTA_CODEC win.
    _srv_codec = str(cc_cfg.get("targetDeltaCodec") or "").strip().lower() or None
    _srv_engram_codec = str(cc_cfg.get("targetEngramCodec") or "").strip().lower() or None
    if (_srv_codec != delta_codec._SERVER_CODEC.get("codec")
            or cc_cfg.get("targetSparseFrac") != delta_codec._SERVER_CODEC.get("frac")
            or _srv_engram_codec != delta_codec._SERVER_CODEC.get("engram_codec")):
        delta_codec._SERVER_CODEC["codec"] = _srv_codec
        delta_codec._SERVER_CODEC["frac"] = cc_cfg.get("targetSparseFrac")
        delta_codec._SERVER_CODEC["engram_codec"] = _srv_engram_codec
        if _srv_codec or _srv_engram_codec:
            emit('log', f"[CODEC] server asks for {_srv_codec or 'default'}"
                        + (f" at {cc_cfg.get('targetSparseFrac'):.1%}" if cc_cfg.get("targetSparseFrac") else "")
                        + (f", engram {_srv_engram_codec}" if _srv_engram_codec else ""))
    cohort_mode = bool(cc_cfg.get("enabled", False))
    cc_seed = cc_cfg.get("targetSeed") if cohort_mode else None
    cc_steps = cc_cfg.get("targetLocalSteps") if cohort_mode else None
    cc_bs = cc_cfg.get("targetBatchSize") if cohort_mode else None
    cc_accum = cc_cfg.get("targetAccumSteps") if cohort_mode else None
    cc_autocast = cc_cfg.get("targetAutocast") if cohort_mode else None
    cc_optim = (cc_cfg.get("targetOptimizer") if cohort_mode else None) or "any"
    if cohort_mode and (cc_seed is None or cc_steps is None or cc_bs is None or cc_accum is None or cc_autocast is None):
        emit('log', "⚠️ Cross-check metadata incomplete; disabling cohort mode for this round")
        cohort_mode = False; cc_seed = cc_steps = cc_bs = cc_accum = cc_autocast = None
    _cc_lr, _cc_lr_from_srv = learning_rate._parse_target_lr(md, emit=None)
    _cc_warmup, _ = learning_rate._parse_target_warmup_steps(md, emit=None)
    if cohort_mode: emit('log', f"[COHORT] ENABLED: seed={cc_seed} steps={cc_steps} bs_target={cc_bs} accum={cc_accum} autocast={cc_autocast} optim={cc_optim} lr={_cc_lr:g} warmup={_cc_warmup}")
    else: emit('log', "[COHORT] disabled (server will use Krum for this shard)")
    return tid, gs, sl, cohort_mode, cc_seed, cc_steps, cc_bs, cc_accum, cc_autocast, cc_optim


def extract_canary_info(md=None, rs=None):
    """Extract normalized canary metadata ``{trackId, label, routeReason}`` or ``None`` for canonical."""
    md = md if isinstance(md, dict) else {}
    rs = rs if isinstance(rs, dict) else {}
    c = md.get("canary")
    track_id = ""
    label = ""
    route_reason = ""
    if isinstance(c, dict):
        track_id = str(c.get("trackId") or "").strip()
        label = str(c.get("label") or "").strip()
        route_reason = str(c.get("routeReason") or "").strip()
    if not track_id:
        track_id = str(md.get("canaryTrackId") or "").strip()
    if not track_id and rs.get("canary"):
        track_id = str(rs.get("canaryTrackId") or "").strip()
        if not route_reason:
            route_reason = str(rs.get("canaryRouteReason") or "").strip()
    if not track_id:
        return None
    return {
        "trackId": track_id,
        "label": label or track_id,
        "routeReason": route_reason,
    }


def _task_event(md, tid, steps, rnd):
    """What the overview shows about a task, from its metadata. peerGpus comes only from
    coordinators that send it (the GPU names of the other pool members)."""
    sc = md.get("shardConfig") or {}
    dc = md.get("datasetConfig") or {}
    peers = sc.get("peerGpus")
    ev = {"taskId": tid, "pool": sc.get("shardId"), "chunk": dc.get("chunkIdx"), "steps": steps, "round": rnd,
          "epoch": dc.get("epoch"), "poolSize": sc.get("total"),
          "peers": [str(p)[:64] for p in peers][:8] if isinstance(peers, list) else None}
    cinfo = extract_canary_info(md)
    if cinfo is not None:
        ev["canaryTrackId"] = cinfo["trackId"]
    return ev
