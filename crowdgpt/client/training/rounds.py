"""Runs one training round: sequences the steps of a task, with the calibration and accumulation loops."""
import gc, logging, math, os, threading, time
import torch

from crowdgpt.client.core import launcher, phase_timing, profiler, errors, storage, device_id, config, jsonsafe, throughput, envvars
from crowdgpt.client.transfer import (
    client_headers, dataset, heartbeat, round_wait, task_fetch, delta_codec, dense_delta, sparse_delta, delta_encode, upload, hf_cache, weights, transport,
)
from crowdgpt.client.device import device_state, memory_probe, accel, hardware, optim_capability, batch_sizing, placement, offload_plan
from crowdgpt.client.model import tokenizer, crowd_v17, registry
from crowdgpt.client.training import (
    degrade_ladder, trainstep, model_build, multigpu, offload_adamw, adamw, solo_adamw, unit_checkpoint, gradients,
    projection, guard, heap, learning_rate, task_meta, round_autocast, loss_summary, r9700,
)

log = logging.getLogger("client")


def run_single_round_wrapper(srv, at, se, emit, stop_after=None):
    timing = phase_timing.TimingRecorder.from_env()
    prof = profiler.begin(memory=lambda: memory_probe.snapshot(device_state.train_device), sync=lambda: memory_probe.sync(device_state.train_device), emit=emit)
    round_started = time.monotonic()
    timing_handoff = False
    h = {"Authorization": f"Bearer {at}"} if at else {}
    if device_id.DEVICE_ID: h["X-Client-Device"] = device_id.DEVICE_ID
    h["X-Client-Version"] = launcher.CLIENT_VERSION   # the server version-gates /fl/submit too
    h["X-Client-Engram-Codec"] = delta_codec.ENGRAM_CODEC_CAPABILITY
    h.update(client_headers._protocol_headers())
    emit('status', 'waiting'); rs = round_wait.wait_for_round(srv, h, se, emit, stop_after=stop_after)
    if not rs:
        timing.finish(ok=False, error="no_round")
        return
    emit("round_note", "")
    cr = rs["current_round"]; timing.set_round(cr)
    timing.phase("queue", time.monotonic() - round_started)
    hb = heartbeat.HeartbeatManager(srv, h, cr, se, emit); hb.start()
    model = ob = oe = x = y = lo = iw = ie = iew = ds = ladder = multi_runner = None
    micro_step = 0; lval = 10.0; tt = 0; tid = ""; tried_cpu_fallback = False
    cohort_mode = False; cc_seed = cc_steps = cc_bs = cc_accum = cc_autocast = None; cc_optim = "any"
    cc_lr = learning_rate.DEFAULT_CLIENT_LR; cc_lr_from_srv = False
    cc_warmup = 0; cc_warmup_from_srv = False
    optim_mode = None
    round_loss_sum = 0.0; round_loss_sq_sum = 0.0; round_loss_count = 0
    last_step_loss = None
    exc_type = None; exc_text = ""
    try:
        emit('log', "Fetching task metadata..."); md = task_fetch.fetch_task_metadata(srv, h, se, emit, hb=hb, stop_after=stop_after)
        if md is None: return
        tid, gs, sl, cohort_mode, cc_seed, cc_steps, cc_bs, cc_accum, cc_autocast, cc_optim = task_meta._parse_task_meta(md, emit)
        cc_lr, cc_lr_from_srv = learning_rate._parse_target_lr(md, emit=emit)
        cc_warmup, cc_warmup_from_srv = learning_rate._parse_target_warmup_steps(md, emit=emit)
        if not tid: return
        # Defensive round-match check (e.g. canary lease ended between /fl/round_status and /fl/task).
        _md_round = md.get("currentRound")
        if _md_round is not None:
            try:
                if int(_md_round) != int(cr):
                    emit('log', f"Task {tid} belongs to round {_md_round} (expected {cr}); releasing to resync.")
                    transport._release_task_on_coordinator(srv, h, tid, emit=emit, se=se)
                    return
            except (TypeError, ValueError):
                pass
        canary_info = task_meta.extract_canary_info(md, rs)
        canary_track_id = canary_info["trackId"] if canary_info else ""
        if canary_info:
            emit('log', f"[CANARY] track={canary_track_id} round={cr} model={md.get('modelVersion') or 'unknown'}"
                        + (f" reason={canary_info['routeReason']}" if canary_info.get("routeReason") else ""))
        try:
            model_spec = registry.resolve_model_spec(md.get("modelVersion"), md.get("modelConfig"))
            opt_spec = registry.resolve_optimizer_spec(md.get("modelConfig"), cc_optim)
        except (registry.UnsupportedModelError, registry.UnsupportedOptimizerError) as exc:
            raise errors.CohortAbort(str(exc)) from exc
        if tid == upload._inflight_task_id and upload._upload_active():
            emit('log', f"⏳ Task {tid} is the one whose delta is still uploading; waiting for it to land before taking new work.")
            upload._wait_for_upload(se)
            return
        # Older coordinators can reissue a task after a lost release. Reject it
        # before fetching the same weights again, using the normal release path.
        if (cohort_mode and crowd_v17._FLA_DELTANET_FAILED and model_spec.uses_deltanet_kernel
                and (md.get("crossCheck") or {}).get("targetDeltaNetKernel") == "fla"):
            raise errors.CohortKernelAbort(f"Task {tid} still requires FLA after a kernel failure. Requesting a Torch task.")
        hb.tid = tid; iw = ie = None

        # Fail fast if selected GPU has no matching kernels in installed PyTorch
        if device_state.train_backend in ("CUDA", "ROCM") and torch.cuda.is_available():
            _dev_idx = device_state.train_device.index if (device_state.train_device is not None and device_state.train_device.index is not None) else 0
            if not hardware._check_arch_and_warn(emit, _dev_idx):
                # Hand the seat back so the pool can offer it to someone else.
                transport._release_task_on_coordinator(srv, h, tid, emit=emit, se=se)
                raise errors.ArchIncompatible(f"GPU {_dev_idx} has no matching kernels in installed PyTorch")

        optim_mode = task_meta._cohort_optimizer(cc_optim, emit)
        # Resolve autocast BEFORE downloading ~2 GB of weights so an incompatible
        # bf16 cohort releases the task immediately without wasting bandwidth.
        ua, ad, _autocast_ok = round_autocast.resolve(device_state.train_backend, cohort_mode, cc_autocast, emit)
        if not _autocast_ok:
            transport._release_task_on_coordinator(srv, h, tid, emit=emit, se=se)
            return
        _weights_t0 = time.monotonic()
        need_engram = bool(config.ENGRAM_ACTIVE and task_fetch._expected_weight_params(md)[1] > 0)
        if config.USE_HF_WEIGHTS:
            wcfg = md.get("weights") or {}
            v17_task = bool(model_spec.hf_no_stream_fallback)
            if wcfg.get("source") == "huggingface":
                try:
                    emit('log', "Checking weights on Hugging Face..."); iw, ie = weights.fetch_weights_from_hf(md, se, emit)
                    if iw is None or (need_engram and ie is None):
                        raise RuntimeError("Incomplete Hugging Face weights")
                except (KeyboardInterrupt, errors.AuthRejected, errors.CoordinatorRejected): raise
                except Exception as e:
                    if v17_task:
                        # The HF downloader already retries and resumes. Do not
                        # turn a failed pinned revision into a second /fl/task
                        # request streaming ~2 GB per peer from the coordinator.
                        transport._release_task_on_coordinator(srv, h, tid, emit=emit, se=se)
                        detail = str(e).split("https://", 1)[0].split("http://", 1)[0][:180]
                        raise RuntimeError(
                            f"{model_spec.version} Hugging Face weights failed ({type(e).__name__}: {detail}). "
                            "Skipping coordinator download for this task."
                        ) from None
                    emit('log', f"Hugging Face weight download failed: {e}"); emit('log', "Falling back to coordinator weight stream..."); iw = ie = None
                else:
                    hf_cache.prune_hf_cache(log_fn=lambda m: emit('log', m))
            elif v17_task:
                emit("log", f"[{model_spec.version}] Task has no Hugging Face weights. Coordinator stream required.")
        if iw is None or (need_engram and ie is None):
            emit('log', "Downloading weights from coordinator...")
            md, wb = task_fetch.fetch_task(srv, h, "bf16", se, emit, hb=hb)
            if md is None: return
            tid, gs, sl, cohort_mode, cc_seed, cc_steps, cc_bs, cc_accum, cc_autocast, cc_optim = task_meta._parse_task_meta(md, emit)
            cc_lr, cc_lr_from_srv = learning_rate._parse_target_lr(md, emit=emit)
            cc_warmup, cc_warmup_from_srv = learning_rate._parse_target_warmup_steps(md, emit=emit)
            if not tid: emit('log', "Coordinator task metadata missing taskId."); return
            _md_round = md.get("currentRound")
            if _md_round is not None:
                try:
                    if int(_md_round) != int(cr):
                        emit('log', f"Task {tid} belongs to round {_md_round} (expected {cr}); releasing to resync.")
                        transport._release_task_on_coordinator(srv, h, tid, emit=emit, se=se)
                        return
                except (TypeError, ValueError):
                    pass
            if tid == upload._inflight_task_id and upload._upload_active():
                emit('log', f"⏳ Task {tid} is the one whose delta is still uploading; waiting for it to land before taking new work.")
                upload._wait_for_upload(se)
                return
            hb.tid = tid
            canary_info = task_meta.extract_canary_info(md, rs)
            canary_track_id = canary_info["trackId"] if canary_info else ""
            try:
                model_spec = registry.resolve_model_spec(md.get("modelVersion"), md.get("modelConfig"))
                opt_spec = registry.resolve_optimizer_spec(md.get("modelConfig"), cc_optim)
            except (registry.UnsupportedModelError, registry.UnsupportedOptimizerError) as exc:
                raise errors.CohortAbort(str(exc)) from exc
            optim_mode = task_meta._cohort_optimizer(cc_optim, emit)
            ua, ad, _autocast_ok = round_autocast.resolve(device_state.train_backend, cohort_mode, cc_autocast, emit)
            if not _autocast_ok:
                transport._release_task_on_coordinator(srv, h, tid, emit=emit, se=se)
                return
            bbl, ebl, needed = task_fetch._inline_weight_sizes(md)
            if len(wb) < needed: raise RuntimeError(f"Incomplete coordinator payload: got {len(wb)}, expected {needed}")
            iw = dense_delta._bf16_from_bytes(wb, 0, bbl); ie = dense_delta._bf16_from_bytes(wb, bbl, ebl) if (config.ENGRAM_ACTIVE and ebl > 0) else None
            del wb; gc.collect()

        _weight_bytes = int(iw.numel() * 2) if iw is not None else 0
        if ie is not None:
            _weight_bytes += int(ie.numel() * 2)
        timing.phase("weights", time.monotonic() - _weights_t0, bytes=_weight_bytes)

        # Planner overrides from the ACTUAL (post-cohort) plan.
        _u8_override = True if optim_mode == "adamw8bit" else (False if optim_mode == "adamw32" else None)
        _act_bytes_override = 2 if ua else 4

        emit('task', task_meta._task_event(md, tid, cc_steps, cr))
        emit('status', 'preparing'); emit('log', "Preparing model...")
        model_cfg = md.get("modelConfig") or None
        is_v17 = bool(model_spec.is_v17_family)
        tokenizer._ACTIVE_PREVIEW_VERSION = model_spec.preview_tokenizer_version
        if model_spec.preview_tokenizer_version == "v1.7":
            tokenizer.start_v17_tokenizer_loader()
        cc_dn_kernel = ((md.get("crossCheck") or {}).get("targetDeltaNetKernel") if cohort_mode else "auto") if model_spec.uses_deltanet_kernel else None
        if model_spec.uses_deltanet_kernel and cohort_mode and cc_dn_kernel == "fla" and (not ua or not crowd_v17._v17_fla_compatible_for_device(device_state.train_device)):
            if ua:
                crowd_v17._FLA_DELTANET_FAILED = True
            raise errors.CohortKernelAbort("server assigned 'fla' DeltaNet kernel, but fla is unavailable on this device/dtype; rejoining next round as 'torch'.")
        _beta_step = projection._emb_shared_beta(md.get("createdAt"), override=(model_cfg or {}).get("embShared"))
        _bs_est = (
            model_spec.recommend_batch_size(sl, force_mode=optim_mode, model_cfg=model_cfg)
            if model_spec.recommend_batch_size is not None
            else (batch_sizing.recommend_batch_size_v17(sl, force_mode=optim_mode, model_cfg=model_cfg)
                  if is_v17 else batch_sizing.recommend_batch_size(sl, force_mode=optim_mode))
        )
        batch_sizing._BS_STATE["declared"] = int(_bs_est)
        if is_v17:
            batch_sizing._BS_STATE["declared_v17"] = int(_bs_est)
        batch_sizing._BS_STATE["downscales"] = 0
        canonical_layout = (cc_steps, cc_bs, cc_accum)
        if cohort_mode and not envvars._paradigm_name():
            cc_steps, cc_bs, cc_accum = task_meta._cohort_batch_layout(
                md, *canonical_layout, _bs_est, os.getenv("CROWDGPT_COHORT_MICROBATCH", ""))
        repacked = (cc_steps, cc_bs, cc_accum) != canonical_layout
        if repacked:
            emit('log', f"[COHORT] Local layout: bs={cc_bs} accum={cc_accum} micro-steps={cc_steps}")
        bs = int(cc_bs) if (cohort_mode and cc_bs and int(cc_bs) > 0) else _bs_est

        dc = md.get("datasetConfig", {}); sc = md.get("shardConfig", {}); slot = sc.get("slot", 0)
        if cohort_mode: slot = int(cc_seed or 0)   # same for every pool member (identical shard), different for every pool
        _ds_bs = int(cc_bs) if (cohort_mode and cc_bs and int(cc_bs) > 0) else int(bs)
        _def_tb = int(model_spec.default_token_bytes)
        ds = dataset.StreamingShardDataset(dc.get("repoId", config.DATASET_REPO_ID), dc.get("chunkIdx", 0), dc.get("subChunkSize", 10 * 1024 * 1024), dc.get("tokensPerSample", sl + 1), slot, at, cohort_mode=cohort_mode,
                                   steps=cc_steps or 0, bs=_ds_bs,
                                   token_bytes=int(dc.get("tokenBytes", _def_tb) or _def_tb))   # the pool's targets, not a local bs: every member must size the slice alike
        if cohort_mode: emit('log', f"[COHORT] chunk {ds.ci}: reading bytes {ds.off:,}-{min(ds.off + ds.sub_size, ds.chunk_size) - 1:,} of {ds.chunk_size:,} ({ds.n:,} windows for {cc_steps} steps x bs {_ds_bs}, none repeated until all are read; same slice and order for all members)")

        offload = (
            offload_plan.decide(device_state.train_backend, device_state.train_device, optim_mode, bs, sl, _act_bytes_override, emit, model_cfg=model_cfg)
            if opt_spec.supports_optim_offload
            else False
        )

        std_predegrade = False
        predegrade = False
        if cohort_mode and cc_bs and int(cc_bs) > 0:
            std_predegrade = placement._cohort_predegrade(cc_bs, _bs_est)
            predegrade = std_predegrade
            if predegrade and offload:
                _bs_est_offload = (
                    model_spec.recommend_batch_size(sl, force_mode=optim_mode, model_cfg=model_cfg, offload=True)
                    if model_spec.recommend_batch_size is not None
                    else (batch_sizing.recommend_batch_size_v17(sl, force_mode=optim_mode, model_cfg=model_cfg, offload=True)
                          if is_v17 else batch_sizing.recommend_batch_size(sl, force_mode=optim_mode, offload=True))
                )
                predegrade = placement._cohort_predegrade(cc_bs, _bs_est_offload)
                if predegrade:
                    emit('log', f"[COHORT] target bs={cc_bs} exceeds local estimate (bs={_bs_est_offload} with offload); pre-degrading the head placement")
            elif predegrade:
                emit('log', f"[COHORT] target bs={cc_bs} exceeds local estimate (bs={_bs_est}); pre-degrading the head placement")

        _allow_bf16_saved_acts = not (cohort_mode and cc_autocast == "fp32")
        with profiler.section("build"):
            model, bs = model_build.build_with_oom_retry(iw, ie, emit, bs, sl, _u8_override, _act_bytes_override,
                                                         predegrade, offload, cohort_mode, cc_bs, autocast=(ua, ad),
                                                         model_cfg=model_cfg, deltanet_kernel=cc_dn_kernel,
                                                         allow_bf16_saved_acts=_allow_bf16_saved_acts,
                                                         fallback_predegrade=std_predegrade,
                                                         model_version=md.get("modelVersion"))
        if model is None: return
        if repacked and (bs != cc_bs or getattr(model, "paradigm_obj", None) is not None):
            raise errors.CohortAbort("The model could not preserve the selected cohort batch layout.")
        r9700.configure(model, bs, sl, (ua, ad), optim_mode, emit)
        # Host-RAM guard (dde7e3f; its call sites were lost in upstream's merge c78fea1). Release the
        # model-build transient (CPU-side construction copies freed by the device moves) before
        # measuring, or the guard reads the spike, not steady state. Non-fatal here (#281): the model is
        # already built, so the guard only warns; the placement ladder's guard still refuses the rungs.
        heap._trim_heap()
        _host_total = offload_plan._model_host_ram_bytes(model)
        _host_now = offload_plan._host_ram_allocated_now_bytes(
            model.head_on_gpu, model.gpu_layers,
            engram_on_gpu=bool(getattr(model, "engram_on_gpu", False)),
            unified=offload_plan._model_on_unified_memory(model),
            model_cfg=offload_plan._model_cfg_for(model))
        try: _host_avail = offload_plan._available_training_ram()
        except Exception: _host_avail = None
        if _host_avail is not None and not offload_plan._host_ram_fits(_host_total, allocated_now=_host_now, avail=_host_avail):
            emit('log', f"⚠️ Host RAM guard: estimated need ~{(_host_total - _host_now) / 1024**3:.1f} GiB more "
                        f"(~{_host_total / 1024**3:.1f} GiB total), available {_host_avail / 1024**3:.1f} GiB with a "
                        f"{offload_plan._host_ram_reserve_bytes() / 1024**3:.1f} GiB reserve; continuing because the model is already built.")
            heap._trim_heap()
        if prof is not None:
            _on_cpu = model.main_device.type == 'cpu'
            profiler.note(blocks=len(model.blocks), blocks_on_device=len(model.blocks) if _on_cpu else len(model.gpu_layer_set),
                          head_on_device=True if _on_cpu else bool(model.head_on_gpu), device_type=model.main_device.type,
                          backend=device_state.train_backend, precision="bf16" if ua else "fp32", precision_required=cc_autocast,
                          bf16_available=bool(accel._pick_autocast(device_state.train_backend)[0]), batch_size=int(bs), sequence=int(sl),
                          budget_gb=device_state.memory_config.get("ram_gb"), auto_budget_gb=device_state.memory_config.get("auto_gb"),
                          compiled=bool(getattr(model, "_compiled_blocks", None)) if hasattr(model, "_compiled_blocks") else None)

        _has_engram = (
            config.ENGRAM_ACTIVE and ie is not None
            and getattr(model, "engram", None) is not None
            and hasattr(model.engram, "table")
        )
        iew = ie.view(model.engram.table.weight.shape) if _has_engram else None; ie = None; heap._trim_heap()
        mbt = bs * sl; as_ = int(cc_accum) if (cohort_mode and cc_accum) else max(1, round(131072 / mbt))
        _force_lr = bool(cohort_mode and cc_lr_from_srv)
        if _force_lr and (os.environ.get("CROWDGPT_CLIENT_LR") or os.environ.get("CROWDGPT_CLIENT_ENGRAM_LR")):
            emit('log', f"[COHORT] honoring server targetLr={cc_lr:g} (ignoring local CROWDGPT_CLIENT_*LR override)")
        ls = 1.0 / as_
        if opt_spec.build_optimizers is not None:
            ob, oe = opt_spec.build_optimizers(model, lr=cc_lr, force_mode=optim_mode, force_lr=_force_lr, model_cfg=model_cfg)
        else:
            ob, oe = adamw._build_optimizers(model, lr=cc_lr, force_mode=optim_mode, force_lr=_force_lr)
        # Capture peak LRs BEFORE UnitCheckpoint.load (which may restore a mid-warmup lr into param_groups)
        _opt0_grp0 = (ob.opts[0].param_groups[0]
                      if getattr(ob, "opts", None) and getattr(ob.opts[0], "param_groups", None)
                      else None)
        _peak_base_lr = (float(_opt0_grp0["lr"]) / max(1e-12, float(_opt0_grp0.get("lr_scale", 1.0)))
                         if _opt0_grp0 is not None else cc_lr)
        _peak_eng_lr = (float(oe.lr) if hasattr(oe, "lr")
                        else (oe.param_groups[0]["lr"] if getattr(oe, "param_groups", None) else _peak_base_lr))
        if any(isinstance(o, offload_adamw._OffloadAdamW) and not o.pinned for o in (getattr(ob, "opts", ()) or ())):
            emit('log', "[OFFLOAD] page-locked RAM unavailable; using plain RAM (slower optimizer step)")
        # A checkpoint's micro-step cursor is only meaningful with its original layout.
        resume_id = f"{tid}-bs{cc_bs}-accum{cc_accum}" if repacked else tid
        uck = unit_checkpoint.UnitCheckpoint.from_env(resume_id)
        _resumed = uck.load(model, [ob, oe])
        if _resumed:
            micro_step = int(_resumed.get("micro_step", 0))
            tt = int(_resumed.get("tokens", 0))
            round_loss_sum = float(_resumed.get("loss_sum", 0.0))
            round_loss_sq_sum = float(_resumed.get("loss_sq", 0.0))
            round_loss_count = int(_resumed.get("loss_count", 0))
            emit('log', f"♻️ Resumed unit {tid} at step {micro_step} from {uck.path.name}")
        _is_solo_task = solo_adamw.is_solo_task(md, cohort_mode)
        _expected_opt_steps = max(1, math.ceil(int(cc_steps) / max(1, int(as_)))) if (cohort_mode and cc_steps) else None
        _solo_adamw_info = (
            solo_adamw.maybe_restore(
                ob,
                model=model,
                is_solo=_is_solo_task,
                resumed_unit=bool(_resumed),
                global_step=gs,
                model_version=str(md.get("modelVersion") or ""),
                track_id=canary_track_id,
                warmup_steps=cc_warmup,
                expected_opt_steps=_expected_opt_steps,
                emit=emit,
            )
            if opt_spec.supports_solo_persist
            else {"warm": False, "skip_warmup": False, "status": "unsupported", "tasks": 0, "step_gap": None}
        )
        _oom_placement_changed = False

        nfg = guard._NonFiniteGuard(warmup_steps=cc_warmup, base_lr=_peak_base_lr, eng_lr=_peak_eng_lr)
        if _solo_adamw_info.get("skip_warmup"):
            nfg.warmup_steps = 0
        if cohort_mode:
            nfg.limit = 1
        if _resumed:
            nfg.applied = int(_resumed.get("opt_steps", 0))

        _bc_ctrl = None
        _bc_probe = None

        def _on_step_down(_ladder):
            nonlocal ob, oe, _oom_placement_changed
            if _bc_probe is not None:
                _bc_probe.invalidate()
            if not degrade_ladder._oom_rung_changes_placement(_ladder.stage):
                emit('log', "   reduced loss chunk; keeping optimizer state")
                return
            if cohort_mode and (nfg.applied > 0 or optim_mode == "adamw8bit"):
                raise errors.CohortMemoryAbort(
                    "Out of memory in a cross-checked cohort; rebuilding optimizers or moving "
                    "8-bit parameters to CPU would diverge from pool peers."
                )
            _oom_placement_changed = True
            solo_adamw.clear()
            sparse_delta._sparse_reset_feedback()
            # Preserve optim_mode and targetLr: flipping back to native/1e-4 mid-round would
            # submit a delta trained with wrong hyperparameters, silently failing cross-check
            if opt_spec.build_optimizers is not None:
                ob, oe = opt_spec.build_optimizers(model, lr=cc_lr, force_mode=optim_mode, force_lr=_force_lr, model_cfg=model_cfg)
            else:
                ob, oe = adamw._build_optimizers(model, lr=cc_lr, force_mode=optim_mode, force_lr=_force_lr)
            emit('log', "   rebuilt optimizers for new placement")

        ladder = degrade_ladder.DegradeLadder(model, on_step_down=_on_step_down, allow_cpu_fallback=not cohort_mode)
        if (len(storage._MULTI_GPU_INDICES) >= 2 and getattr(model, "paradigm_obj", None) is None
                and as_ >= 2 and device_state.train_backend in ("CUDA", "ROCM", "XPU")):
            multi_runner = multigpu._MultiGpuMicrobatchRunner(
                model, ladder, storage._MULTI_GPU_INDICES, device_state.train_backend, bs, sl,
                _u8_override, _act_bytes_override,
                predegrade if getattr(model, "optim_offload", False) else std_predegrade, emit,
                allow_bf16_saved_acts=_allow_bf16_saved_acts,
            )
            if not multi_runner.active:
                multi_runner.close(); multi_runner = None
        def _abandon_nonfinite():
            if cohort_mode:
                emit('log', "Training produced non-finite gradients in a cross-checked cohort; "
                            "releasing this task without uploading to avoid diverging from pool peers.")
            else:
                emit('log', f"Training produced non-finite gradients {nfg.skipped} times; abandoning this task "
                            f"without uploading (a NaN/Inf delta gets the whole subnet banned for 24 h).")
            uck.clear()
            solo_adamw.clear()
            if tid:
                transport._release_task_on_coordinator(srv, h, tid, emit=emit, se=se)
        reported_optim = (
            opt_spec.name if opt_spec.build_optimizers is not None
            else ("adamw32" if getattr(model, "_r9700_fp32_moments", False) is True
                  else optim_capability._predict_optim(device_state.train_backend, force_mode=optim_mode))
        )
        emit('log', f"Backend: {device_state.train_backend} | autocast: {ua} | bs={bs} | accum={as_} | lr={_peak_base_lr:g} | warmup={getattr(nfg, 'warmup_steps', cc_warmup)} | dtype={'bf16' if ua else 'fp32'} | engram={'on' if config.ENGRAM_ACTIVE else 'off'} | optim={reported_optim}{'+offload' if getattr(model, 'optim_offload', False) else ''}")
        cs_ = time.time(); _train_t0 = time.monotonic(); _train_tt0 = tt; target_micro_steps = 100
        task_ce = loss_summary.NextTokenCE((_resumed or {}).get("next_token_ce"))
        if cohort_mode: target_micro_steps = int(cc_steps); emit('status', 'training')
        else:
            CAL_MAX_MICRO = max(config.CAL_MIN_MICRO, min(as_, config.CAL_MAX_MICRO_HARD))
            if model.main_device.type == 'cpu': CAL_MAX_MICRO = 1
            emit('status', 'calibrating'); ob.zero_grad(set_to_none=True); cal_count = 0
            window = []
            while (micro_step < CAL_MAX_MICRO) and ((time.time() - cs_) < config.CAL_TIME_BUDGET):
                if hb.should_stop() or se.is_set(): return
                if ds.needs_new_subchunk(bs): ds.advance(srv, "bf16")
                x, y = ds.get_batch(bs, seed=(abs(hash("cal")) % 10000) + micro_step)
                step_x, step_y, step_sl = task_meta._cpu_calibration_batch(x, y, sl) if model.main_device.type == 'cpu' else (x, y, sl)
                want_preview = ((micro_step + 1) % tokenizer.PREVIEW_EVERY == 0) if device_state.train_backend == 'ROCM' else ((micro_step == 0) or ((micro_step + 1) % tokenizer.PREVIEW_EVERY == 0))
                lo, cards = trainstep._train_step(model, step_x, step_y, step_sl, ua, ad, ls, preview=want_preview, ladder=ladder, emit=emit, window=window)
                lval, ce = trainstep._step_metrics(model, lo)
                micro_step += 1; cal_count += 1
                _unscaled = lval * as_
                if math.isfinite(_unscaled):   # a NaN would poison the mean the coordinator is sent
                    task_ce.add(ce)
                    last_step_loss = _unscaled
                    round_loss_sum += _unscaled; round_loss_sq_sum += _unscaled * _unscaled; round_loss_count += 1
                if cards: emit('model_preview', {'step': micro_step, 'cards': cards})
                elapsed_cal = max(0.001, time.time() - cs_); current_tps = (tt + step_x.numel()) / elapsed_cal
                if micro_step >= config.CAL_MIN_MICRO:
                    eta_elapsed = elapsed_cal * (sl / max(1, step_sl)) if model.main_device.type == 'cpu' and step_sl < sl else elapsed_cal
                    sps_micro = eta_elapsed / micro_step; rh = max(0.1, rs.get("max_round_hours", 2.0) - rs.get("round_elapsed_hours", 0))
                    remaining = max(60, (rh * 3600) - eta_elapsed - (config.UPLOAD_BUFFER_MIN * 60))
                    target_micro_steps = micro_step + int(remaining / sps_micro)
                emit('cal_stats', {'step': micro_step, 'total': target_micro_steps, 'loss': jsonsafe.safe_float(lval * as_, 10.0),
                                   **({'next_token_ce': ce} if ce is not None and math.isfinite(ce) else {}),
                                   'tps': jsonsafe.safe_float(current_tps), 'time_left': jsonsafe.safe_float((remaining if micro_step >= config.CAL_MIN_MICRO else 0) / 60.0)})
                tt += step_x.numel(); del lo, x, y, step_x, step_y
            if hb.should_stop() or se.is_set(): return
            window.clear()
            if cal_count > 0:
                gradients._rescale_partial_grads(model, as_, cal_count)
                if not nfg.step(model, ob, oe, emit, micro_step, _beta_step): _abandon_nonfinite(); return
                if multi_runner is not None and multi_runner.active:
                    multi_runner.sync()
                uck.maybe_save(model, [ob, oe], micro_step=micro_step, tt=tt,
                               loss_sum=round_loss_sum, loss_sq=round_loss_sq_sum,
                               loss_count=round_loss_count, opt_steps=nfg.applied, next_token_ce=task_ce.state()); gc.collect()

        if se.is_set(): return
        if cohort_mode: dl = float('inf'); target_micro_steps = int(cc_steps)
        else:
            rh = max(0.1, rs.get("max_round_hours", 2.0) - rs.get("round_elapsed_hours", 0))
            eta_elapsed = time.time() - cs_
            if model.main_device.type == 'cpu':
                try: _cal_tok = int(os.environ.get("CROWDGPT_CPU_CAL_TOKENS", "32"))
                except (TypeError, ValueError): _cal_tok = 32
                eta_elapsed *= (sl / max(1, min(sl, max(8, min(128, _cal_tok)))))
            remaining = max(60, (rh * 3600) - eta_elapsed - (config.UPLOAD_BUFFER_MIN * 60)); dl = time.time() + remaining
            target_micro_steps = micro_step + int(remaining / max(eta_elapsed / max(1, micro_step), 0.001)) if micro_step > 0 else 1000
        emit('status', 'training'); last_stats_emit = 0.0

        cc_step_cap = int(cc_steps) if cohort_mode else 0
        def _outer_continue(): return (not hb.should_stop()) and (not se.is_set()) and ((micro_step < cc_step_cap) if cohort_mode else (time.time() < dl))
        def _inner_continue(): return (not hb.should_stop()) and (not se.is_set()) and ((micro_step < cc_step_cap) if cohort_mode else (time.time() < dl))

        def _record_step(raw_lo, numel, cards, ce):
            nonlocal tt, accum_count, micro_step, als, round_loss_sum, round_loss_sq_sum, round_loss_count, last_step_loss, target_micro_steps, last_stats_emit
            lval = float(raw_lo) * as_
            tt += numel; accum_count += 1; micro_step += 1
            if math.isfinite(lval):   # a NaN would poison the mean the coordinator is sent
                als += lval; round_loss_sum += lval; round_loss_sq_sum += lval * lval; round_loss_count += 1
                window_ce.add(ce)
                task_ce.add(ce)
                last_step_loss = lval
            if cards: emit('model_preview', {'step': micro_step, 'cards': cards})
            elapsed_total = time.time() - cs_
            rem_time = (max(0, int(cc_steps) - micro_step) * max(1e-6, elapsed_total / max(1, micro_step))) if cohort_mode else max(1, dl - time.time())
            if not cohort_mode and micro_step > 5:
                target_micro_steps = max(target_micro_steps, micro_step + int(rem_time / max(elapsed_total / micro_step, 0.001)))
            at_cohort_end = cohort_mode and micro_step >= int(cc_steps)
            if time.time() - last_stats_emit > 0.25 or at_cohort_end or (not cohort_mode and time.time() >= dl):
                last_stats_emit = time.time()
                emit('stats', {'step': micro_step, 'target': target_micro_steps, 'loss': jsonsafe.safe_float(als / max(1, accum_count), 10.0),
                               **window_ce.fields(accum_count), 'tps': jsonsafe.safe_float(tt / max(elapsed_total, 1)),
                               'global_step': gs, 'round': cr, 'time_left': jsonsafe.safe_float(max(0, rem_time / 60))})

        if (_is_solo_task and int(as_) >= 2
                and bool((model_cfg or {}).get("batchCtrlMonotonic", False))
                and (multi_runner is None or not multi_runner.active)):
            from crowdgpt.client.training import batch_ctrl
            _bc_hi = max(int(as_), int((model_cfg or {}).get("batchCtrlMaxAccum", max(as_, 16))))
            _bc_ctrl = batch_ctrl.MonotonicNoiseBatch(
                tok_micro=mbt, start=int(as_), lo=int(as_), hi=_bc_hi,
                ema=float((model_cfg or {}).get("batchCtrlEma", 0.8)),
                warm=int((model_cfg or {}).get("batchCtrlWarm", 5)),
                mult=float((model_cfg or {}).get("batchCtrlMult", 1.0)),
                rate=float((model_cfg or {}).get("batchCtrlRate", 1.5)),
                monotonic=True,
            )
            _bc_probe = batch_ctrl.MicroNoiseProbe(model)
            model._on_oom_retry = _bc_probe.invalidate
            emit('log', f"[BATCH_CTRL] monotonic noise-scale ramp enabled (start accum={as_}, max={_bc_hi})")

        while _outer_continue():
            ls = 1.0 / max(1, int(as_))
            ob.zero_grad(set_to_none=True); als = 0.0; accum_count = 0
            window_ce = loss_summary.NextTokenCE()
            if _bc_probe is not None:
                _bc_probe.reset()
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
                for _mi, raw_lo, numel, cards, ce in window_results:
                    _record_step(raw_lo, numel, cards, ce)
            else:
                window = []
                for mi in range(as_):
                    if not _inner_continue(): break
                    if ds.needs_new_subchunk(bs): ds.advance(srv, "bf16")
                    sd = None if cohort_mode else (abs(hash("t")) % 10000) + micro_step * 1000 + mi   # a cohort's order comes from its seed (the slot) and the step
                    with profiler.section("data"): x, y = ds.get_batch(bs, seed=sd, step=micro_step)
                    want_preview = (model.main_device.type != 'cpu') and ((micro_step == 0) or ((micro_step + 1) % tokenizer.PREVIEW_EVERY == 0))
                    with profiler.section("step"): lo, cards = trainstep._train_step(model, x, y, sl, ua, ad, ls, preview=want_preview, ladder=ladder, emit=emit, window=window)
                    if _bc_probe is not None and as_ >= 2:
                        _bc_probe.after_microbatch(ls)
                    raw_lo, ce = trainstep._step_metrics(model, lo)
                    _record_step(raw_lo, x.numel(), cards, ce)
                    del lo, x, y
                window.clear()
            if hb.should_stop() or se.is_set() or accum_count == 0: break
            gradients._rescale_partial_grads(model, as_, accum_count)
            if _bc_ctrl is not None and _bc_probe is not None and accum_count >= 2:
                _sm_sq, _bg_sq = _bc_probe.parts(accum_count)
                _next_as = _bc_ctrl.observe(_sm_sq, _bg_sq, accum_count)
                if _next_as != as_:
                    emit('log', f"[BATCH_CTRL] monotonic accum ramp {as_} -> {_next_as}")
                    as_ = _next_as
            with profiler.section("optimizer"):
                if not nfg.step(model, ob, oe, emit, micro_step, _beta_step): _abandon_nonfinite(); return
            if multi_runner is not None and multi_runner.active:
                multi_runner.sync()
            with profiler.section("checkpoint"):
                uck.maybe_save(model, [ob, oe], micro_step=micro_step, tt=tt,
                               loss_sum=round_loss_sum, loss_sq=round_loss_sq_sum,
                               loss_count=round_loss_count, opt_steps=nfg.applied, next_token_ce=task_ce.state())

        model._on_oom_retry = None
        _train_s = time.monotonic() - _train_t0
        timing.phase("train", _train_s, tokens=tt, steps=micro_step)
        # Also when the round ended or the pool timed out mid-task: those tokens were trained at
        # this device's real speed, and a slow device cut off at the deadline is exactly the one
        # whose next pool needs fewer steps. Not after a Stop/activity pause (another app may have
        # been competing for the device) nor for runs under THROUGHPUT_MIN_TRAIN_S.
        _tps = None if se.is_set() else throughput._record_throughput(
            throughput._throughput_key(), "bf16" if ua else "fp32", tt - _train_tt0, _train_s)
        if _tps:
            _mode = "bf16" if ua else "fp32"
            _by_prec = throughput._reported_tokens_per_sec_by_precision()
            _legacy = (_by_prec.get("fp32") if _mode == "fp32"
                       else (min(_by_prec.values()) if _by_prec else None))
            _rep = f"{(_legacy or _tps):,.0f} tok/s"
            _parts = [f"{p}={_by_prec[p]:,.0f}" for p in ("bf16", "fp32") if p in _by_prec]
            if _parts: _rep += f" ({', '.join(_parts)})"
            emit('log', f"[THROUGHPUT] {(tt - _train_tt0) / _train_s:,.0f} tok/s this task ({_mode}); "
                        f"reporting {_rep} to the coordinator")

        if se.is_set():
            emit('log', "Training interrupted. Partial progress was not submitted.")
            return
        if hb.should_stop():
            emit('log', f"Round {cr} ended before local training finished. Partial progress was not submitted.")
            return
        hb.tid = None
        if cohort_mode and int(micro_step) != int(cc_steps): emit('log', f"[COHORT] only completed {micro_step}/{cc_steps} steps; aborting upload"); return
        fl, fl_std = loss_summary.loss_summary(round_loss_sum, round_loss_sq_sum, round_loss_count, last_step_loss)
        _last_str = f"{last_step_loss:.4f}" if last_step_loss is not None else "n/a"
        report_loss, report_stats = task_ce.submission(fl, last_step_loss, fl_std, round_loss_count)
        ce_text = f" · reporting next-token CE {report_loss:.4f} ({task_ce.count} samples)" if task_ce.count else ""
        emit('log', f"Done: {micro_step} micro-steps, loss {fl:.4f} ± {fl_std:.4f} "
                    f"(mean of {round_loss_count}, last {_last_str}){ce_text}")
        if nfg.skipped: emit('log', f"   {nfg.skipped} optimizer step(s) skipped for non-finite gradients")
        if not guard._weights_finite(model):
            emit('log', "The trained weights contain NaN/Inf; discarding this task without uploading "
                        "(the coordinator bans the whole subnet for 24 h on a non-finite delta).")
            uck.clear(); solo_adamw.clear()
            transport._release_task_on_coordinator(srv, h, tid, emit=emit, se=se)
            return
        emit('status', 'uploading')
        for _o in (ob, oe):
            try: _o.zero_grad(set_to_none=True)
            except Exception: pass
        if _is_solo_task and opt_spec.supports_solo_persist and nfg.applied > 0 and not _oom_placement_changed:
            solo_adamw.maybe_save(
                ob,
                model=model,
                global_step=gs,
                model_version=str(md.get("modelVersion") or ""),
                track_id=canary_track_id,
                opt_steps=int(nfg.applied),
                prev_tasks=int(_solo_adamw_info.get("tasks", 0)),
                emit=emit,
            )
        if multi_runner is not None:
            try: multi_runner.close()
            except Exception: pass
            multi_runner = None
        ob = oe = ladder = None
        for _p in model.parameters(): _p.grad = None
        accel._clear_accel_cache(device_state.train_device); heap._trim_heap()

        _ticket_id = (md.get("ticket") or {}).get("ticketId") if isinstance(md.get("ticket"), dict) else None
        submit_extra = {
            **({"ticketId": _ticket_id} if _ticket_id else {}),
            **({"canaryTrackId": canary_track_id} if canary_track_id else {}),
            **({"controlCodec": md["crossCheck"]["controlCodec"]}
               if (md.get("crossCheck") or {}).get("controlCodec") else {}),
            "paradigm": envvars._paradigm_name() or "backprop",
            "deltaSchema": "embproj1" if _beta_step < 1.0 else "plain",
            "dilocoInner": int(os.environ.get("CROWDGPT_DILOCO_INNER", "0") or 0),
            "optimizerSteps": int(nfg.applied),
            "accum": int(as_),
            "crossCheckUsed": cohort_mode,
            "actualSeed": int(cc_seed) if (cohort_mode and cc_seed is not None) else None,
            "actualSteps": int(micro_step),
            "actualBatchSize": int(bs),
            "declaredBatchSize": int(batch_sizing._BS_STATE["declared"] or bs),
            "oomDownscales": int(batch_sizing._BS_STATE["downscales"]),
            **report_stats,
        }
        _cc_obj = md.get("crossCheck") or {}
        if _cc_obj.get("isSolo") is not None:
            _is_solo_task = bool(_cc_obj.get("isSolo"))
        else:
            _cc_cohort_size = _cc_obj.get("cohortSize")
            _is_solo_task = (int(_cc_cohort_size) == 1) if _cc_cohort_size is not None else (not cohort_mode)
        _ef_ctx = {
            "is_solo": _is_solo_task,
            "global_step": gs,
            "model_version": str(md.get("modelVersion") or ""),
            "track_id": canary_track_id,
            "opt_steps": int(nfg.applied),
            "warmup_steps": int(cc_warmup or 0),
            "target_lr": float(_peak_base_lr),
        }
        try:
            with profiler.section("encode"):
                delta_path, delta_size, meta = delta_encode.encode(
                    model, iw, iew, {"taskId": tid, "loss": report_loss, "localSteps": micro_step, "tokensProcessed": tt}, submit_extra, emit,
                    error_feedback_ctx=_ef_ctx)
        finally: iw = None; model = None; iew = None; accel._clear_accel_cache(device_state.train_device)

        timing_handoff = upload._submit_delta_background(srv, h, delta_path, delta_size, meta, emit, se, hb=hb, timing=timing)   # discards the delta if refused
        uck.clear()
        prefetch_engram = bool(config.ENGRAM_ACTIVE and task_fetch._expected_weight_params(md)[1] > 0)
        threading.Thread(
            target=weights.prefetch_latest_hf_weights,
            args=(se, emit, (md.get("weights") or {}).get("repo")),
            kwargs={"need_engram": prefetch_engram},
            daemon=True,
        ).start()
        if not timing_handoff:
            timing.finish(ok=False, error="upload_not_started")
    except KeyboardInterrupt:
        exc_type = KeyboardInterrupt
        if not se.is_set() and hb.should_stop():
            return False   # A coordinator cutoff ends this attempt, not the training session.
        raise
    except errors.CohortAbort as e:
        exc_type = type(e); exc_text = f"{type(e).__name__}: {e}"[:200]
        if tid:
            transport._release_task_on_coordinator(srv, h, tid, emit=emit, se=se)
        raise
    except BaseException as e:
        exc_type = type(e); exc_text = f"{type(e).__name__}: {e}"[:200] if isinstance(e, Exception) else ""; raise
    finally:
        if multi_runner is not None:
            try: multi_runner.close()
            except Exception: pass
            multi_runner = None
        profiler.end(prof, emit)
        rejected = hb.close(); model = ob = oe = x = y = lo = iw = ie = iew = ds = ladder = None
        if se.is_set():
            sparse_delta._sparse_reset_feedback()
        # Trim only once the model and both optimizers are unreachable: the engram optimizer
        # owns two full-size moment tensors (2.8 GB for a 350M-parameter table), and trimming
        # while it was still referenced left that memory resident for the next task to inherit.
        _rss_before = heap._rss_gb()
        heap._trim_heap()
        if _rss_before >= 1.0:
            log.info(f"[MEM] task end: rss {_rss_before:.1f} → {heap._rss_gb():.1f} GB after trim")
        emit("overlay_hide", {})
        accel._clear_accel_cache(device_state.train_device)
        try: hf_cache.prune_hf_cache()
        except Exception: pass
        if not timing_handoff:
            timing.finish(ok=False, error=(exc_type.__name__ if exc_type else "aborted"))
        # The heartbeat thread can't raise into this thread: turn the refusal recorded before close() into the
        # exception the GUI/CLI loops handle (stop, keep the session, CLI exit 7). A user stop (se) and a login
        # error still win. A KeyboardInterrupt without se is fetch_task aborting its download for hb.should_stop().
        # Another round error is named in the message and stays chained as __context__.
        if rejected is not None and not se.is_set():
            if exc_type is None or issubclass(exc_type, KeyboardInterrupt) or (issubclass(exc_type, Exception) and not issubclass(exc_type, (errors.AuthRejected, errors.CoordinatorRejected))):
                raise errors.CoordinatorRejected(
                    rejected + (f" (the round had also failed: {exc_text})" if exc_text else ""),
                    status=int(getattr(hb, "rejected_status", 403)),
                )
