"""One training round end to end: task, model build, calibration, training loop, delta, upload hand-off."""
import gc, json, logging, math, os, struct, tempfile, threading, time
import numpy as np
import torch

from . import (
    launcher, errors, config, storage, tokenizer, hardware, telemetry, placement, attention, network,
    dataset, upload, weights, optim, train, multigpu, deltas,
)

log = logging.getLogger("client")


def _cpu_calibration_batch(x, y, full_sl):
    try: limit = int(os.environ.get("CROWDGPT_CPU_CAL_TOKENS", "32"))
    except (TypeError, ValueError): limit = 32
    limit = max(8, min(128, limit)); step_sl = max(1, min(int(full_sl), int(x.shape[1]), int(y.shape[1]), limit))
    return x[:, :step_sl].contiguous(), y[:, :step_sl].contiguous(), step_sl

def _cohort_optimizer(target, emit):
    if target in ("adamw_fp32", "adamw32"):
        if placement._predict_optim(hardware.train_backend) == "adamw8bit":
            emit('log', "[COHORT] pool forces fp32 (client native=adamw8bit, downgrading)")
        return "adamw32"
    if target in ("adamw8bit", "adamw8"):
        if not placement._optimizer_8bit_available(hardware.train_backend):
            raise errors.CohortAbort(f"This task requires AdamW8bit. The selected {hardware.train_backend} backend cannot run it.")
        return "adamw8bit"
    if target and target != "any":
        emit('log', f"[COHORT] unknown targetOptimizer={target!r} — using native")
    return None

DEFAULT_CLIENT_LR = 1e-4
MAX_TARGET_LR = 1e-2
MAX_TARGET_WARMUP_STEPS = 32

def _parse_target_warmup_steps(md, default=0, emit=None):
    """Parse and validate `crossCheck.targetWarmupSteps` from task metadata.

    Returns `(warmup_steps, from_server)`. Missing (legacy coordinator) or invalid
    values fall back cleanly to `(default, False)`.
    """
    cc_cfg = (md or {}).get("crossCheck") or {}
    raw = cc_cfg.get("targetWarmupSteps")
    if raw is None:
        return int(default), False
    if isinstance(raw, bool):
        if emit is not None:
            emit('log', f"[COHORT] ignoring invalid targetWarmupSteps={raw!r} — using {default}")
        return int(default), False
    try:
        if isinstance(raw, float) and (not math.isfinite(raw) or not raw.is_integer()):
            raise ValueError("non-integer")
        val = int(raw)
    except (TypeError, ValueError):
        if emit is not None:
            emit('log', f"[COHORT] ignoring invalid targetWarmupSteps={raw!r} — using {default}")
        return int(default), False
    if val < 0 or val > MAX_TARGET_WARMUP_STEPS:
        if emit is not None:
            emit('log', f"[COHORT] ignoring out-of-range targetWarmupSteps={raw!r} — using {default}")
        return int(default), False
    return val, True

def _parse_target_lr(md, default=DEFAULT_CLIENT_LR, emit=None):
    """Parse and validate `crossCheck.targetLr` from task metadata.

    Returns `(lr, from_server)`. Missing (legacy coordinator) or out-of-range
    values fall back cleanly to `(default, False)`.
    """
    cc_cfg = (md or {}).get("crossCheck") or {}
    raw = cc_cfg.get("targetLr")
    if raw is None:
        return float(default), False
    if isinstance(raw, bool):
        if emit is not None:
            emit('log', f"[COHORT] ignoring invalid targetLr={raw!r} — using {default:g}")
        return float(default), False
    try:
        val = float(raw)
    except (TypeError, ValueError):
        if emit is not None:
            emit('log', f"[COHORT] ignoring invalid targetLr={raw!r} — using {default:g}")
        return float(default), False
    if not math.isfinite(val) or val <= 0.0 or val > MAX_TARGET_LR:
        if emit is not None:
            emit('log', f"[COHORT] ignoring out-of-range targetLr={raw!r} — using {default:g}")
        return float(default), False
    return val, True

def _parse_task_meta(md, emit):
    tid = md.get("taskId"); gs = md.get("globalStep"); sl = config.MAX_SEQ_LEN; cc_cfg = md.get("crossCheck") or {}
    # The coordinator's codec instruction, recorded before the cohort checks below so it
    # applies even in a solo/power pool. It is what makes 100 volunteers go sparse without a
    # per-machine env var; `_effective_codec()` still lets a local CROWDGPT_DELTA_CODEC win.
    _srv_codec = str(cc_cfg.get("targetDeltaCodec") or "").strip().lower() or None
    if _srv_codec != config._SERVER_CODEC.get("codec") or cc_cfg.get("targetSparseFrac") != config._SERVER_CODEC.get("frac"):
        config._SERVER_CODEC["codec"] = _srv_codec
        config._SERVER_CODEC["frac"] = cc_cfg.get("targetSparseFrac")
        if _srv_codec:
            emit('log', f"[CODEC] server asks for {_srv_codec}"
                        + (f" at {cc_cfg.get('targetSparseFrac'):.1%}" if cc_cfg.get("targetSparseFrac") else ""))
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
    _cc_lr, _cc_lr_from_srv = _parse_target_lr(md, emit=None)
    _cc_warmup, _ = _parse_target_warmup_steps(md, emit=None)
    if cohort_mode: emit('log', f"[COHORT] ENABLED: seed={cc_seed} steps={cc_steps} bs_target={cc_bs} accum={cc_accum} autocast={cc_autocast} optim={cc_optim} lr={_cc_lr:g} warmup={_cc_warmup}")
    else: emit('log', "[COHORT] disabled (server will use Krum for this shard)")
    return tid, gs, sl, cohort_mode, cc_seed, cc_steps, cc_bs, cc_accum, cc_autocast, cc_optim

def run_single_round_wrapper(srv, at, se, emit):
    timing = telemetry.TimingRecorder.from_env()
    round_started = time.monotonic()
    timing_handoff = False
    h = {"Authorization": f"Bearer {at}"} if at else {}
    if storage.DEVICE_ID: h["X-Client-Device"] = storage.DEVICE_ID
    h["X-Client-Version"] = launcher.CLIENT_VERSION   # the server version-gates /fl/submit too
    emit('status', 'waiting'); rs = network.wait_for_round(srv, h, se, emit)
    if not rs:
        timing.finish(ok=False, error="no_round")
        return
    emit("round_note", "")
    cr = rs["current_round"]; timing.set_round(cr)
    timing.phase("queue", time.monotonic() - round_started)
    hb = network.HeartbeatManager(srv, h, cr, se, emit); hb.start()
    model = ob = oe = x = y = lo = iw = ie = iew = ds = ladder = multi_runner = None
    micro_step = 0; lval = 10.0; tt = 0; tid = ""; tried_cpu_fallback = False
    cohort_mode = False; cc_seed = cc_steps = cc_bs = cc_accum = cc_autocast = None; cc_optim = "any"
    cc_lr = DEFAULT_CLIENT_LR; cc_lr_from_srv = False
    cc_warmup = 0; cc_warmup_from_srv = False
    optim_mode = None
    round_loss_sum = 0.0; round_loss_sq_sum = 0.0; round_loss_count = 0
    last_step_loss = None
    exc_type = None; exc_text = ""
    try:
        emit('log', "Fetching task metadata..."); md = network.fetch_task_metadata(srv, h, se, emit, hb=hb)
        if md is None: return
        tid, gs, sl, cohort_mode, cc_seed, cc_steps, cc_bs, cc_accum, cc_autocast, cc_optim = _parse_task_meta(md, emit)
        cc_lr, cc_lr_from_srv = _parse_target_lr(md, emit=emit)
        cc_warmup, cc_warmup_from_srv = _parse_target_warmup_steps(md, emit=emit)
        if not tid: return
        if tid == upload._inflight_task_id and upload._upload_active():
            emit('log', f"⏳ Task {tid} is the one whose delta is still uploading; waiting for it to land before taking new work.")
            upload._wait_for_upload(se)
            return
        hb.tid = tid; iw = ie = None
        deltas._sparse_reset_feedback()

        # Fail fast if selected GPU has no matching kernels in installed PyTorch
        if hardware.train_backend in ("CUDA", "ROCM") and torch.cuda.is_available():
            _dev_idx = hardware.train_device.index if (hardware.train_device is not None and hardware.train_device.index is not None) else 0
            if not hardware._check_arch_and_warn(emit, _dev_idx):
                raise errors.ArchIncompatible(f"GPU {_dev_idx} has no matching kernels in installed PyTorch")

        optim_mode = _cohort_optimizer(cc_optim, emit)
        _weights_t0 = time.monotonic()
        if config.USE_HF_WEIGHTS:
            wcfg = md.get("weights") or {}
            if wcfg.get("source") == "huggingface":
                try:
                    emit('log', "Checking weights on Hugging Face..."); iw, ie = weights.fetch_weights_from_hf(md, se, emit)
                    weights.prune_hf_cache(log_fn=lambda m: emit('log', m))
                except (KeyboardInterrupt, errors.AuthRejected): raise
                except Exception as e:
                    emit('log', f"Hugging Face weight download failed: {e}"); emit('log', "Falling back to coordinator weight stream..."); iw = ie = None
        if iw is None or (config.ENGRAM_ACTIVE and ie is None):
            emit('log', "Downloading weights from coordinator...")
            md, wb = weights.fetch_task(srv, h, "bf16", se, emit, hb=hb)
            if md is None: return
            tid, gs, sl, cohort_mode, cc_seed, cc_steps, cc_bs, cc_accum, cc_autocast, cc_optim = _parse_task_meta(md, emit)
            cc_lr, cc_lr_from_srv = _parse_target_lr(md, emit=emit)
            cc_warmup, cc_warmup_from_srv = _parse_target_warmup_steps(md, emit=emit)
            hb.tid = tid
            if not tid: emit('log', "Coordinator task metadata missing taskId."); return
            optim_mode = _cohort_optimizer(cc_optim, emit)
            bbl = config.EXPECTED_MODEL_SIZE * 2; ebl = config.EXPECTED_ENGRAM_SIZE * 2
            needed = bbl + (ebl if config.ENGRAM_ACTIVE else 0)
            if len(wb) < needed: raise RuntimeError(f"Incomplete coordinator payload: got {len(wb)}, expected {needed}")
            iw = deltas._bf16_from_bytes(wb, 0, bbl); ie = deltas._bf16_from_bytes(wb, bbl, ebl) if config.ENGRAM_ACTIVE else None
            del wb; gc.collect()

        _weight_bytes = int(iw.numel() * 2) if iw is not None else 0
        if ie is not None:
            _weight_bytes += int(ie.numel() * 2)
        timing.phase("weights", time.monotonic() - _weights_t0, bytes=_weight_bytes)

        # Resolve autocast BEFORE model build so the VRAM planner sees the
        # ACTUAL activation dtype, not the client's native one.
        _ua, _ad = hardware._pick_autocast(hardware.train_backend)
        if cohort_mode and cc_autocast and cc_autocast != "any":
            wants_bf16 = (cc_autocast == "bf16")
            if wants_bf16 and not _ua:
                emit('log', f"[COHORT] cannot reach bf16 on {hardware.train_backend} — aborting round"); return
            elif not wants_bf16 and _ua:
                emit('log', f"[COHORT] server requires fp32 — disabling autocast"); _ua, _ad = False, None
        ua, ad = _ua, _ad

        # Planner overrides from the ACTUAL (post-cohort) plan.
        _u8_override = True if optim_mode == "adamw8bit" else (False if optim_mode == "adamw32" else None)
        _act_bytes_override = 2 if ua else 4

        emit('status', 'preparing'); emit('log', "Preparing model...")
        _beta_step = optim._emb_shared_beta(md.get("createdAt"))
        dc = md.get("datasetConfig", {}); sc = md.get("shardConfig", {}); slot = sc.get("slot", 0)
        if cohort_mode: slot = int(cc_seed or 0)   # same for every pool member (identical shard), different for every pool
        ds = dataset.StreamingShardDataset(dc.get("repoId", config.DATASET_REPO_ID), dc.get("chunkIdx", 0), dc.get("subChunkSize", 10 * 1024 * 1024), dc.get("tokensPerSample", sl + 1), slot, at, cohort_mode=cohort_mode,
                                   steps=cc_steps or 0, bs=cc_bs or 0)   # the pool's targets, not a local bs: every member must size the slice alike
        if cohort_mode: emit('log', f"[COHORT] chunk {ds.ci}: reading bytes {ds.off:,}-{min(ds.off + ds.sub_size, ds.chunk_size) - 1:,} of {ds.chunk_size:,} ({ds.n:,} windows for {cc_steps} steps x bs {cc_bs}, none repeated until all are read; same slice and order for all members)")

        _bs_est = placement.recommend_batch_size(sl, force_mode=optim_mode)
        placement._BS_STATE["declared"] = int(_bs_est)
        placement._BS_STATE["downscales"] = 0
        bs = _bs_est
        predegrade = False
        if cohort_mode and cc_bs and int(cc_bs) > 0:
            predegrade = placement._cohort_predegrade(cc_bs, _bs_est)
            if predegrade:
                emit('log', f"[COHORT] target bs={cc_bs} exceeds local estimate (bs={_bs_est}); pre-degrading the head placement")
            bs = int(cc_bs)

        offload = False
        if placement._optim_offload_ok(hardware.train_backend, hardware.train_device, optim_mode, emit):
            gain = placement._offload_placement_gain(hardware.train_device, hardware.train_backend, bs, sl, _act_bytes_override)
            if placement._optim_offload_mode() == "1" or gain:
                offload = True
                if gain:
                    (sh, sn), (oh, on) = gain
                    emit('log', f"[OFFLOAD] optimizer state → host RAM: {on}/{config.N_LAYERS} blocks{' + head' if oh else ''} on GPU "
                                f"instead of {sn}/{config.N_LAYERS}{' + head' if sh else ''}")

        model = None
        while bs >= 1:
            try:
                hardware._clear_accel_cache(hardware.train_device)
                model = train._build_model(
                    hardware.train_backend, hardware.train_device, iw, ie, emit, bs=bs, sl=sl,
                    u8_override=_u8_override, act_bytes_override=_act_bytes_override,
                    force_head_cpu=predegrade, optim_offload=offload,
                )
                break
            except RuntimeError as e:
                if not hardware._is_oom(e): raise
                if model: del model; model = None
                hardware._clear_accel_cache(hardware.train_device)
                if offload:
                    offload = False; emit('log', "[OFFLOAD] model build OOM; retrying with the standard placement"); continue
                if bs == 1 or (cohort_mode and cc_bs and bs <= int(cc_bs)):
                    emit('log', f"Model build OOM at bs={bs}; skipping this round (try a lower --vram-gb)"); break
                placement._BS_STATE["downscales"] += 1
                bs = max(1, bs // 2); emit('log', f"Model build OOM → bs={bs}")
        if model is None:
            if cohort_mode:
                raise errors.CohortAbort(f"Insufficient memory to build the model at cohort batch size {bs}.")
            return
        if cohort_mode and cc_bs and bs < int(cc_bs):
            raise errors.CohortAbort(f"Insufficient memory for the required cohort batch size {cc_bs}.")

        iew = ie.view(model.engram.table.weight.shape) if (config.ENGRAM_ACTIVE and ie is not None) else None; ie = None; train._trim_heap()
        mbt = bs * sl; as_ = int(cc_accum) if (cohort_mode and cc_accum) else max(1, round(131072 / mbt))
        _force_lr = bool(cohort_mode and cc_lr_from_srv)
        if _force_lr and (os.environ.get("CROWDGPT_CLIENT_LR") or os.environ.get("CROWDGPT_CLIENT_ENGRAM_LR")):
            emit('log', f"[COHORT] honoring server targetLr={cc_lr:g} (ignoring local CROWDGPT_CLIENT_*LR override)")
        ls = 1.0 / as_; ob, oe = optim._build_optimizers(model, lr=cc_lr, force_mode=optim_mode, force_lr=_force_lr)
        # Capture peak LRs BEFORE UnitCheckpoint.load (which may restore a mid-warmup lr into param_groups)
        _peak_base_lr = (ob.opts[0].param_groups[0]["lr"]
                         if getattr(ob, "opts", None) and getattr(ob.opts[0], "param_groups", None)
                         else cc_lr)
        _peak_eng_lr = (float(oe.lr) if hasattr(oe, "lr")
                        else (oe.param_groups[0]["lr"] if getattr(oe, "param_groups", None) else _peak_base_lr))
        if any(isinstance(o, optim._OffloadAdamW) and not o.pinned for o in ob.opts):
            emit('log', "[OFFLOAD] page-locked RAM unavailable; using plain RAM (slower optimizer step)")
        uck = train.UnitCheckpoint.from_env(tid)
        _resumed = uck.load(model, [ob, oe])
        if _resumed:
            micro_step = int(_resumed.get("micro_step", 0))
            tt = int(_resumed.get("tokens", 0))
            round_loss_sum = float(_resumed.get("loss_sum", 0.0))
            round_loss_sq_sum = float(_resumed.get("loss_sq", 0.0))
            round_loss_count = int(_resumed.get("loss_count", 0))
            emit('log', f"♻️ Resumed unit {tid} at step {micro_step} from {uck.path.name}")

        def _on_step_down(_ladder):
            nonlocal ob, oe
            if not train._oom_rung_changes_placement(_ladder.stage):
                emit('log', "   reduced loss chunk; keeping optimizer state")
                return
            # Preserve optim_mode and targetLr: flipping back to native/1e-4 mid-round would
            # submit a delta trained with wrong hyperparameters, silently failing cross-check
            ob, oe = optim._build_optimizers(model, lr=cc_lr, force_mode=optim_mode, force_lr=_force_lr); emit('log', "   rebuilt optimizers for new placement")

        ladder = train.DegradeLadder(model, on_step_down=_on_step_down, allow_cpu_fallback=not cohort_mode)
        if (len(storage._MULTI_GPU_INDICES) >= 2 and getattr(model, "paradigm_obj", None) is None
                and as_ >= 2 and hardware.train_backend in ("CUDA", "ROCM", "XPU")):
            multi_runner = multigpu._MultiGpuMicrobatchRunner(
                model, ladder, storage._MULTI_GPU_INDICES, hardware.train_backend, bs, sl,
                _u8_override, _act_bytes_override, predegrade, emit,
            )
            if not multi_runner.active:
                multi_runner.close(); multi_runner = None
        nfg = optim._NonFiniteGuard(warmup_steps=cc_warmup, base_lr=_peak_base_lr, eng_lr=_peak_eng_lr)
        if _resumed:
            nfg.applied = int(_resumed.get("opt_steps", 0))
        def _abandon_nonfinite():
            emit('log', f"Training produced non-finite gradients {nfg.skipped} times; abandoning this task "
                        f"without uploading (a NaN/Inf delta gets the whole subnet banned for 24 h).")
            uck.clear()
        emit('log', f"Backend: {hardware.train_backend} | autocast: {ua} | bs={bs} | accum={as_} | lr={_peak_base_lr:g} | warmup={cc_warmup} | dtype={'bf16' if ua else 'fp32'} | engram={'on' if config.ENGRAM_ACTIVE else 'off'} | optim={placement._predict_optim(hardware.train_backend, force_mode=optim_mode)}{'+offload' if getattr(model, 'optim_offload', False) else ''}")
        cs_ = time.time(); _train_t0 = time.monotonic(); _train_tt0 = tt; target_micro_steps = 100
        if cohort_mode: target_micro_steps = int(cc_steps); emit('status', 'training')
        else:
            CAL_MAX_MICRO = max(config.CAL_MIN_MICRO, min(as_, config.CAL_MAX_MICRO_HARD))
            if model.main_device.type == 'cpu': CAL_MAX_MICRO = 1
            emit('status', 'calibrating'); ob.zero_grad(set_to_none=True); cal_count = 0
            while (micro_step < CAL_MAX_MICRO) and ((time.time() - cs_) < config.CAL_TIME_BUDGET):
                if hb.should_stop() or se.is_set(): return
                if ds.needs_new_subchunk(bs): ds.advance(srv, "bf16")
                x, y = ds.get_batch(bs, seed=(abs(hash("cal")) % 10000) + micro_step)
                step_x, step_y, step_sl = _cpu_calibration_batch(x, y, sl) if model.main_device.type == 'cpu' else (x, y, sl)
                want_preview = ((micro_step + 1) % tokenizer.PREVIEW_EVERY == 0) if hardware.train_backend == 'ROCM' else ((micro_step == 0) or ((micro_step + 1) % tokenizer.PREVIEW_EVERY == 0))
                lo, cards = train._train_step(model, step_x, step_y, step_sl, ua, ad, ls, preview=want_preview, ladder=ladder, emit=emit)
                lval = float(lo.item()); micro_step += 1; cal_count += 1
                _unscaled = lval * as_
                if math.isfinite(_unscaled):   # a NaN would poison the mean the coordinator is sent
                    last_step_loss = _unscaled
                    round_loss_sum += _unscaled; round_loss_sq_sum += _unscaled * _unscaled; round_loss_count += 1
                if cards: emit('model_preview', {'step': micro_step, 'cards': cards})
                elapsed_cal = max(0.001, time.time() - cs_); current_tps = (tt + step_x.numel()) / elapsed_cal
                if micro_step >= config.CAL_MIN_MICRO:
                    eta_elapsed = elapsed_cal * (sl / max(1, step_sl)) if model.main_device.type == 'cpu' and step_sl < sl else elapsed_cal
                    sps_micro = eta_elapsed / micro_step; rh = max(0.1, rs.get("max_round_hours", 2.0) - rs.get("round_elapsed_hours", 0))
                    remaining = max(60, (rh * 3600) - eta_elapsed - (config.UPLOAD_BUFFER_MIN * 60))
                    target_micro_steps = micro_step + int(remaining / sps_micro)
                emit('cal_stats', {'step': micro_step, 'total': target_micro_steps, 'loss': config.safe_float(lval * as_, 10.0), 'tps': config.safe_float(current_tps), 'time_left': config.safe_float((remaining if micro_step >= config.CAL_MIN_MICRO else 0) / 60.0)})
                tt += step_x.numel(); del lo, x, y, step_x, step_y
            if hb.should_stop() or se.is_set(): return
            if cal_count > 0:
                optim._rescale_partial_grads(model, as_, cal_count)
                if not nfg.step(model, ob, oe, emit, micro_step, _beta_step): _abandon_nonfinite(); return
                uck.maybe_save(model, [ob, oe], micro_step=micro_step, tt=tt,
                               loss_sum=round_loss_sum, loss_sq=round_loss_sq_sum,
                               loss_count=round_loss_count, opt_steps=nfg.applied); gc.collect()

        if se.is_set(): return
        if cohort_mode: dl = float('inf'); target_micro_steps = int(cc_steps)
        else:
            rh = max(0.1, rs.get("max_round_hours", 2.0) - rs.get("round_elapsed_hours", 0))
            eta_elapsed = time.time() - cs_
            if model.main_device.type == 'cpu': eta_elapsed *= (sl / max(1, min(sl, int(os.environ.get("CROWDGPT_CPU_CAL_TOKENS", "32")))))
            remaining = max(60, (rh * 3600) - eta_elapsed - (config.UPLOAD_BUFFER_MIN * 60)); dl = time.time() + remaining
            target_micro_steps = micro_step + int(remaining / max(eta_elapsed / max(1, micro_step), 0.001)) if micro_step > 0 else 1000
        emit('status', 'training'); last_stats_emit = 0.0

        cc_step_cap = int(cc_steps) if cohort_mode else 0
        def _outer_continue(): return (not hb.should_stop()) and (not se.is_set()) and ((micro_step < cc_step_cap) if cohort_mode else (time.time() < dl))
        def _inner_continue(): return (not hb.should_stop()) and (not se.is_set()) and ((micro_step < cc_step_cap) if cohort_mode else (time.time() < dl))

        def _record_step(raw_lo, numel, cards):
            nonlocal tt, accum_count, micro_step, als, round_loss_sum, round_loss_sq_sum, round_loss_count, last_step_loss, target_micro_steps, last_stats_emit
            lval = float(raw_lo) * as_
            tt += numel; accum_count += 1; micro_step += 1
            if math.isfinite(lval):   # a NaN would poison the mean the coordinator is sent
                als += lval; round_loss_sum += lval; round_loss_sq_sum += lval * lval; round_loss_count += 1
                last_step_loss = lval
            if cards: emit('model_preview', {'step': micro_step, 'cards': cards})
            elapsed_total = time.time() - cs_
            rem_time = (max(0, int(cc_steps) - micro_step) * max(1e-6, elapsed_total / max(1, micro_step))) if cohort_mode else max(1, dl - time.time())
            if not cohort_mode and micro_step > 5:
                target_micro_steps = max(target_micro_steps, micro_step + int(rem_time / max(elapsed_total / micro_step, 0.001)))
            at_cohort_end = cohort_mode and micro_step >= int(cc_steps)
            if time.time() - last_stats_emit > 0.25 or at_cohort_end or (not cohort_mode and time.time() >= dl):
                last_stats_emit = time.time()
                emit('stats', {'step': micro_step, 'target': target_micro_steps, 'loss': config.safe_float(als / max(1, accum_count), 10.0), 'tps': config.safe_float(tt / max(elapsed_total, 1)), 'global_step': gs, 'round': cr, 'time_left': config.safe_float(max(0, rem_time / 60))})

        while _outer_continue():
            ob.zero_grad(set_to_none=True); als = 0.0; accum_count = 0
            if multi_runner is not None and multi_runner.active:
                window_batches = []
                for mi in range(as_):
                    step_num = micro_step + mi
                    if hb.should_stop() or se.is_set(): break
                    if cohort_mode:
                        if step_num >= cc_step_cap: break
                    elif time.time() >= dl:
                        break
                    if ds.needs_new_subchunk(bs): ds.advance(srv, "bf16")
                    sd = None if cohort_mode else (abs(hash("t")) % 10000) + step_num * 1000 + mi
                    x_b, y_b = ds.get_batch(bs, seed=sd, step=step_num)
                    want_preview = (model.main_device.type != 'cpu') and ((step_num == 0) or ((step_num + 1) % tokenizer.PREVIEW_EVERY == 0))
                    window_batches.append((mi, x_b, y_b, want_preview))
                if not window_batches:
                    break
                try:
                    window_results = multi_runner.run_window(window_batches, sl, ua, ad, ls, emit)
                finally:
                    del window_batches
                for _mi, raw_lo, numel, cards in window_results:
                    _record_step(raw_lo, numel, cards)
            else:
                for mi in range(as_):
                    if not _inner_continue(): break
                    if ds.needs_new_subchunk(bs): ds.advance(srv, "bf16")
                    sd = None if cohort_mode else (abs(hash("t")) % 10000) + micro_step * 1000 + mi   # a cohort's order comes from its seed (the slot) and the step
                    x, y = ds.get_batch(bs, seed=sd, step=micro_step)
                    want_preview = (model.main_device.type != 'cpu') and ((micro_step == 0) or ((micro_step + 1) % tokenizer.PREVIEW_EVERY == 0))
                    lo, cards = train._train_step(model, x, y, sl, ua, ad, ls, preview=want_preview, ladder=ladder, emit=emit)
                    _record_step(lo.item(), x.numel(), cards)
                    del lo, x, y
            if hb.should_stop() or se.is_set() or accum_count == 0: break
            optim._rescale_partial_grads(model, as_, accum_count)
            if not nfg.step(model, ob, oe, emit, micro_step, _beta_step): _abandon_nonfinite(); return
            if multi_runner is not None and multi_runner.active:
                multi_runner.sync()
            uck.maybe_save(model, [ob, oe], micro_step=micro_step, tt=tt,
                           loss_sum=round_loss_sum, loss_sq=round_loss_sq_sum,
                           loss_count=round_loss_count, opt_steps=nfg.applied)

        _train_s = time.monotonic() - _train_t0
        timing.phase("train", _train_s, tokens=tt, steps=micro_step)
        # Also when the round ended or the pool timed out mid-task: those tokens were trained at
        # this device's real speed, and a slow device cut off at the deadline is exactly the one
        # whose next pool needs fewer steps. Not after a Stop/activity pause (another app may have
        # been competing for the device) nor for runs under THROUGHPUT_MIN_TRAIN_S.
        _tps = None if se.is_set() else telemetry._record_throughput(
            telemetry._throughput_key(), "bf16" if ua else "fp32", tt - _train_tt0, _train_s)
        if _tps: emit('log', f"[THROUGHPUT] {(tt - _train_tt0) / _train_s:,.0f} tok/s this task ({'bf16' if ua else 'fp32'}); "
                             f"reporting {(telemetry._reported_tokens_per_sec() or _tps):,.0f} tok/s to the coordinator")

        if se.is_set():
            emit('log', "Training interrupted. Partial progress was not submitted.")
            return
        if hb.should_stop():
            emit('log', f"Round {cr} ended before local training finished. Partial progress was not submitted.")
            return
        hb.tid = None
        if cohort_mode and int(micro_step) != int(cc_steps): emit('log', f"[COHORT] only completed {micro_step}/{cc_steps} steps; aborting upload"); return
        if round_loss_count > 0:
            fl = round_loss_sum / round_loss_count
            _var = max(0.0, round_loss_sq_sum / round_loss_count - fl * fl)
            fl_std = math.sqrt(_var)
        else:
            fl = float(last_step_loss) if last_step_loss is not None else 10.0
            fl_std = 0.0
        _last_str = f"{last_step_loss:.4f}" if last_step_loss is not None else "n/a"
        emit('log', f"Done: {micro_step} micro-steps, loss {fl:.4f} ± {fl_std:.4f} "
                    f"(mean of {round_loss_count}, last {_last_str})")
        if nfg.skipped: emit('log', f"   {nfg.skipped} optimizer step(s) skipped for non-finite gradients")
        if not train._weights_finite(model):
            emit('log', "The trained weights contain NaN/Inf; discarding this task without uploading "
                        "(the coordinator bans the whole subnet for 24 h on a non-finite delta).")
            uck.clear(); return
        emit('status', 'uploading')
        for _o in (ob, oe):
            try: _o.zero_grad(set_to_none=True)
            except Exception: pass
        if multi_runner is not None:
            try: multi_runner.close()
            except Exception: pass
            multi_runner = None
        ob = oe = ladder = None
        for _p in model.parameters(): _p.grad = None
        hardware._clear_accel_cache(hardware.train_device); train._trim_heap()

        if config.ENGRAM_ACTIVE and iew is not None:
            si, sv = deltas._engram_sparse_delta(model.engram.table.weight.data, iew)
            if len(si) > 0: emit('log', f"[ENGRAM] uploading {len(si):,} sparse row updates")
        else: si, sv = np.array([], dtype=np.uint32), np.array([], dtype=np.uint16)
        iew = None; has_engram = bool(len(si) > 0); engram_sparse_count = int(len(si))

        submit_extra = {
            "paradigm": config._paradigm_name() or "backprop",
            "deltaSchema": "embproj1" if _beta_step < 1.0 else "plain",
            "dilocoInner": int(os.environ.get("CROWDGPT_DILOCO_INNER", "0") or 0),
            "optimizerSteps": int(nfg.applied),
            "accum": int(as_),
            "crossCheckUsed": cohort_mode,
            "actualSeed": int(cc_seed) if (cohort_mode and cc_seed is not None) else None,
            "actualSteps": int(micro_step),
            "actualBatchSize": int(bs),
            "declaredBatchSize": int(placement._BS_STATE["declared"] or bs),
            "oomDownscales": int(placement._BS_STATE["downscales"]),
            "lastLoss": float(last_step_loss) if last_step_loss is not None else None,
            "lossStd": float(fl_std),
            "lossSamples": int(round_loss_count),
        }
        _codec_want = config._effective_codec()
        # A local CROWDGPT_DELTA_CODEC decides everything, including the fraction; otherwise the
        # server's sparsity applies. Passing None here is "no fraction given", not "no sparse".
        _frac = None if os.environ.get("CROWDGPT_DELTA_CODEC") else config._SERVER_CODEC.get("frac")
        _sparse_cfg = deltas._sparse_config(_frac) if _codec_want == "sparse" else None
        _codec = ("sparse" if _sparse_cfg is not None
                  else ("ngd1" if (_codec_want == "ngd1" and not has_engram) else "off"))
        _block = None; _sparse_stats = None; _base_meta = {}
        if _codec == "sparse":
            # Built before the header: the server needs `baseBytes` to find the engram tail,
            # and the length is only known once the entries exist.
            if config.SPARSE_CONTAINER == "sk2":
                _block, _sparse_stats = deltas._spk2_base_block(model, iw, _sparse_cfg,
                                                         deltas._spk2_residual(int(iw.numel())))
            else:
                _block, _sparse_stats = deltas._sparse_base_block(model, iw, _sparse_cfg,
                                                           deltas._SPARSE["feedback"])
            _base_meta = {"baseCodec": "sparse", "baseBytes": len(_block),
                          "baseCount": _sparse_stats["emitted"]}
        pl = json.dumps({"taskId": tid, "loss": fl, "localSteps": micro_step, "tokensProcessed": tt, "loraRank": 0, "isDelta": True, "weightFormat": "bf16", "hasEngram": has_engram, "engramSparseCount": engram_sparse_count, "deltaCodec": _codec, **_base_meta, **submit_extra}).encode()
        delta_fd, delta_path = tempfile.mkstemp(prefix="delta-", suffix=".gz", dir=str(storage._state_dir())); os.close(delta_fd)
        try:
            if _codec == "sparse":
                delta_size = deltas._write_delta_file_sparse(delta_path, struct.pack('<I', len(pl)) + pl,
                                                      _block, (si, sv))
                _m = (_sparse_stats["massSent"] / _sparse_stats["mass"]) if _sparse_stats["mass"] > 0 else 0.0
                _res = _sparse_stats.get("feedbackBytes"); _qe = _sparse_stats.get("quantErr")
                emit('log', f"[CODEC] {config.SPARSE_CONTAINER} {_sparse_cfg.frac:.1%}: "
                            f"{_sparse_stats['emitted']:,}/{_sparse_stats['coords']:,} entries "
                            f"({_m:.1%} of |delta|), {delta_size / (1024 * 1024):.1f} MB"
                            + (f", 2-bit error {_qe:.1%} of sent values" if _qe is not None else "")
                            + (f", residual {_res / (1024 * 1024):.0f} MB" if _res is not None else ""))
            elif _codec == "ngd1":
                delta_size = deltas._write_delta_file_ngd1(delta_path, struct.pack('<I', len(pl)) + pl, model, iw)
                emit('log', f"[CODEC] ngd1 payload {delta_size / (1024 * 1024):.1f} MB")
            else:
                delta_size = deltas._write_delta_file(delta_path, struct.pack('<I', len(pl)) + pl, model, iw, (si, sv))
        except BaseException:
            try: os.unlink(delta_path)
            except OSError: pass
            raise
        finally: iw = None; model = None; del si, sv, pl, _block; hardware._clear_accel_cache(hardware.train_device)
        
        upload_size_mb = delta_size / (1024 * 1024); meta = {"taskId": tid, "loss": fl, "localSteps": micro_step, "tokensProcessed": tt, "loraRank": 0, "isDelta": True, "weightFormat": "bf16", "hasEngram": has_engram, "engramSparseCount": engram_sparse_count, "deltaCodec": _codec, **_base_meta, **submit_extra}
        timing_handoff = upload._submit_delta_background(srv, h, delta_path, delta_size, meta, emit, se, hb=hb, timing=timing)   # discards the delta if refused
        uck.clear()
        threading.Thread(target=weights.prefetch_latest_hf_weights, args=(se, emit), daemon=True).start()
        if not timing_handoff:
            timing.finish(ok=False, error="upload_not_started")
    except KeyboardInterrupt:
        exc_type = KeyboardInterrupt
        if not se.is_set() and hb.should_stop():
            return False   # A coordinator cutoff ends this attempt, not the training session.
        raise
    except BaseException as e:
        exc_type = type(e); exc_text = f"{type(e).__name__}: {e}"[:200] if isinstance(e, Exception) else ""; raise
    finally:
        if multi_runner is not None:
            try: multi_runner.close()
            except Exception: pass
            multi_runner = None
        rejected = hb.close(); model = ob = oe = x = y = lo = iw = ie = iew = ds = ladder = None
        # Trim only once the model and both optimizers are unreachable: the engram optimizer
        # owns two full-size moment tensors (2.8 GB for a 350M-parameter table), and trimming
        # while it was still referenced left that memory resident for the next task to inherit.
        _rss_before = train._rss_gb()
        train._trim_heap()
        if _rss_before >= 1.0:
            log.info(f"[MEM] task end: rss {_rss_before:.1f} → {train._rss_gb():.1f} GB after trim")
        emit("overlay_hide", {})
        hardware._clear_accel_cache(hardware.train_device)
        try: weights.prune_hf_cache()
        except Exception: pass
        if not timing_handoff:
            timing.finish(ok=False, error=(exc_type.__name__ if exc_type else "aborted"))
        # The heartbeat thread can't raise into this thread: turn the refusal recorded before close() into the
        # exception the GUI/CLI loops handle (stop, keep the session, CLI exit 7). A user stop (se) and a login
        # error still win. A KeyboardInterrupt without se is fetch_task aborting its download for hb.should_stop().
        # Another round error is named in the message and stays chained as __context__.
        if rejected is not None and not se.is_set():
            if exc_type is None or issubclass(exc_type, KeyboardInterrupt) or (issubclass(exc_type, Exception) and not issubclass(exc_type, (errors.AuthRejected, errors.CoordinatorRejected))):
                raise errors.CoordinatorRejected(rejected + (f" (the round had also failed: {exc_text})" if exc_text else ""), status=403)

def _gpu_preflight(vram_gb, se, emit):
    """Run before taking a task. Re-measures free VRAM; while the GPU is occupied by another process, wait instead of
    taking a task, downloading ~2 GB of weights and failing (a full GPU cannot even create a cuBLAS handle).
    Also refreshes the auto placement budget, which was measured once at Start and stayed tiny after the other
    process exited. CROWDGPT_MIN_FREE_VRAM_GB sets the floor (default 1.0, 0 disables). Returns False only if stopped."""
    if hardware.train_backend not in ("CUDA", "ROCM"): return True
    try:
        if not torch.cuda.is_available(): return True
        need = float(os.environ.get("CROWDGPT_MIN_FREE_VRAM_GB", "1.0") or 1.0)
    except Exception: return True
    if need <= 0: return True
    waited = False; last_log = 0.0
    while not se.is_set():
        try:
            idx = hardware.train_device.index if hardware.train_device is not None and hardware.train_device.index is not None else 0
            hardware._clear_accel_cache(hardware.train_device)
            free, total = torch.cuda.mem_get_info(idx)
        except Exception: return True
        free_gb = free / 1024**3
        if free_gb >= need:
            if waited: emit('log', f"✅ GPU memory is free again ({free_gb:.1f} GB) — resuming.")
            if "auto_gb" in hardware.memory_config:
                before = hardware.memory_config.get("ram_gb")
                try:
                    placement.auto_detect_vram_budget(); hardware.memory_config["auto_gb"] = hardware.memory_config["ram_gb"]; placement.apply_vram_override(vram_gb)
                    if before != hardware.memory_config.get("ram_gb"):
                        emit('log', f"Placement budget updated: {before} → {hardware.memory_config['ram_gb']:.2f} GB")
                except Exception: pass
            return True
        waited = True
        if time.monotonic() - last_log > 120 or last_log == 0.0:
            last_log = time.monotonic()
            emit('log', f"⏸️ Only {free_gb:.1f} GB of GPU memory is free ({(total - free) / 1024**3:.1f} of {total / 1024**3:.1f} GB in use "
                        f"by other programs — a game, another AI app, or an old CrowdGPT window still running). "
                        f"Waiting for it to free up; check `nvidia-smi`. Set CROWDGPT_MIN_FREE_VRAM_GB=0 to try anyway.")
            emit('status', 'waiting')
        for _ in range(15):
            if se.is_set(): break
            time.sleep(1)
    return False

def _do_backend_setup(selected_backend, vram_gb, emit):
    hardware.train_device, hardware.train_backend = hardware.detect_training_backend(selected_backend)
    emit('meta', {'backend': hardware.train_backend}); emit('log', f"Backend: {hardware.train_backend} ({hardware.train_device})")
    placement.auto_detect_vram_budget(); hardware.memory_config["auto_gb"] = hardware.memory_config["ram_gb"]; placement.apply_vram_override(vram_gb)
    emit('log', f"Placement budget: {hardware.memory_config['ram_gb']:.2f} GB"); placement.install_hard_vram_cap(hardware.train_device, config.SAFETY_MARGIN_GB)
    attention._MX250_ATTN_DEVICE = None
    attention._reset_attention_choice()      # a new backend gets a fresh kernel pick at model build
    if (os.environ.get("CROWDGPT_MX250_ATTN64") == "1" and hardware.train_backend == "CUDA"
            and "MX250" in torch.cuda.get_device_name(hardware.train_device).upper()):
        launcher._ensure_extra_modules()      # the four mx250_*.py modules, pinned by the signed release
        from mx250_tiled import verify
        device = torch.device("cuda", hardware.train_device.index if hardware.train_device.index is not None else torch.cuda.current_device())
        phase = "attention-64"
        try:
            verify(device)
            phase = "vocabulary"
            from mx250_head import verify as verify_head
            verify_head(device)
            phase = "CPU AdamW"
            from mx250_budget import verify as verify_cpu_adam
            verify_cpu_adam()
            phase = "Engram file pages"
            from mx250_engram_pages import verify as verify_pages
            verify_pages(optim._EngramAdam)
            emit("log", "MX250 Engram file-page test OK: four updates matched the reference.")
            emit("log", "MX250 CPU AdamW test OK: three updates in RAM and on file matched PyTorch.")
        except Exception as exc:
            emit('log', f"MX250 self-test {phase} failed: {exc}")
            raise
        attention._MX250_ATTN_DEVICE = device
        torch.cuda.empty_cache()
        emit('log', "MX250 attention-64 test OK: output and Q/K/V gradients checked.")
        emit('log', "MX250 vocabulary test OK: loss and tied-weight gradients checked.")
    if hardware.train_backend == "ROCM":
        prof = placement._rocm_profile()
        emit('log', "ROCm profile: gfx=%s arch_supported=%s bf16=%s bnb8=%s budget=%.2f GB" % (
            prof.get("gfx") or "?", prof.get("arch_supported"), prof.get("bf16"), prof.get("bnb8"), hardware.memory_config["ram_gb"]))
