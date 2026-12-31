"""Replica runner that spreads the micro-batches of one accumulation window over several GPUs."""
import torch

from crowdgpt.client.core import config
from crowdgpt.client.device import accel, hardware, vram_budget, offload_plan
from crowdgpt.client.model import transformer, crowd_v17, kernel_select, registry
from crowdgpt.client.training import degrade_ladder, trainstep


@torch.no_grad()
def _sync_replica_weights(primary, replicas):
    """Broadcast primary model weights to secondary local GPU replicas."""
    src_params = list(primary.parameters())
    devs = set()
    for rep in replicas:
        for sp, rp in zip(src_params, rep.parameters()):
            rp.data.copy_(sp.data, non_blocking=True)
            if rp.device.type in ("cuda", "xpu"):
                devs.add(rp.device)
    for dev in devs:
        try:
            if dev.type == "cuda": torch.cuda.synchronize(dev)
            elif dev.type == "xpu": torch.xpu.synchronize(dev)
        except Exception:
            pass


@torch.no_grad()
def _reduce_replica_grads(primary, replicas):
    """Sum gradients accumulated on secondary local GPU replicas onto the primary model
    (handling both dense parameters and sparse engram tables), then clear replica grads."""
    prim_params = list(primary.parameters())
    for rep in replicas:
        dev = getattr(rep, "main_device", None)
        try:
            if dev is not None and dev.type == "cuda": torch.cuda.synchronize(dev)
            elif dev is not None and dev.type == "xpu": torch.xpu.synchronize(dev)
        except Exception:
            pass
        for pp, rp in zip(prim_params, rep.parameters()):
            rg = rp.grad
            if rg is None:
                continue
            rg_t = rg.to(pp.device)
            if rg_t.is_sparse or (pp.grad is not None and pp.grad.is_sparse):
                if pp.grad is None:
                    pp.grad = rg_t.coalesce()
                else:
                    pp.grad = (pp.grad + rg_t).coalesce()
            else:
                if pp.grad is None:
                    pp.grad = rg_t.clone() if rg_t is rg else rg_t
                else:
                    pp.grad.add_(rg_t)
            rp.grad = None


def _partition_microbatches(batches, num_workers):
    """Round-robin split of micro-batches across `num_workers` devices."""
    buckets = [[] for _ in range(max(1, int(num_workers)))]
    for pos, item in enumerate(batches):
        buckets[pos % len(buckets)].append(item)
    return buckets


class _MultiGpuMicrobatchRunner:
    """Runs the micro-batches of one optimizer accumulation window in parallel across multiple
    local GPUs inside ONE client and ONE pool slot.

    Each GPU processes a disjoint subset of the `TARGET_ACCUM_STEPS` micro-batches on identical
    weights, then gradients are summed onto the primary GPU before the single AdamW step. This
    produces the same update as a single-GPU peer while utilizing all local GPUs at once and
    preserving independent external cross-checking.
    """
    def __init__(self, primary, primary_ladder, gpu_indices, bn, bs, sl,
                 u8_override, act_bytes_override, force_head_cpu, emit,
                 allow_bf16_saved_acts=True):
        from concurrent.futures import ThreadPoolExecutor
        self.primary = primary
        allow_bf16_saved_acts = bool(allow_bf16_saved_acts) and getattr(primary, "_allow_bf16_saved_acts", True)
        self.replicas = []
        self._workers = [(primary, primary_ladder)]
        self._pool = None
        dev_type = primary.main_device.type
        for idx in gpu_indices[1:]:
            if bn in ("CUDA", "ROCM") and not hardware._check_arch_and_warn(emit, idx):
                emit('log', f"[MULTI-GPU] skipping GPU {idx} (incompatible arch)")
                continue
            try:
                if offload_plan._host_ram_guard_enabled():
                    # Conservative: upper-bounds a replica by the primary's footprint
                    # minus the shared flat weights (replicas have no optimizer of their own).
                    _spec = offload_plan._host_ram_spec(offload_plan._model_cfg_for(primary))
                    _flats = _spec["model_flat_bytes"] + (_spec["engram_flat_bytes"] if config.ENGRAM_ACTIVE else 0)
                    _need = offload_plan._model_host_ram_bytes(primary) - _flats + offload_plan._host_ram_reserve_bytes()
                    if offload_plan._available_training_ram() < _need:
                        emit('log', f"[MULTI-GPU] low host RAM — stopping replica setup before GPU {idx} (needs ~{_need / 1024**3:.1f} GiB available)")
                        break
            except Exception:
                pass
            dev = torch.device(f"{dev_type}:{idx}")
            try:
                vram_budget.install_hard_vram_cap(dev, config.SAFETY_MARGIN_GB)
                accel._clear_accel_cache(dev)
                with vram_budget._card_budget(dev):
                    _p_ver = getattr(primary, "model_version", None)
                    _p_ver = _p_ver if isinstance(_p_ver, str) else None
                    _p_cfg = getattr(primary, "model_cfg", None)
                    _p_cfg = _p_cfg if isinstance(_p_cfg, dict) else None
                    spec = registry.resolve_model_spec(
                        model_version=_p_ver,
                        model_cfg=_p_cfg or (
                            {"modelVersion": "v1.7"} if getattr(primary, "_is_crowd_v17", False) else None
                        ),
                    )
                    if bn in ("CUDA", "ROCM") and act_bytes_override in (2, 4):
                        autocast = (True, torch.bfloat16) if act_bytes_override == 2 else (False, None)
                        has_custom_attn = isinstance(_p_cfg, dict) and all(k in _p_cfg for k in ("nHeads", "nKvHeads", "headDim"))
                        shape = (crowd_v17._v17_attn_shape(_p_cfg)
                                 if (getattr(primary, "_is_crowd_v17", False) or spec.is_v17_family or has_custom_attn) else None)
                        kernel_select._select_attention(dev, sl, autocast, emit, shape=shape)
                    if spec.build_replica is not None:
                        rep = spec.build_replica(
                            bn, dev, primary, bs=bs, sl=sl,
                            u8_override=u8_override, act_bytes_override=act_bytes_override,
                            force_head_cpu=force_head_cpu, allow_bf16_saved_acts=allow_bf16_saved_acts,
                        )
                    elif getattr(primary, "_is_crowd_v17", False) or spec.is_v17_family:
                        rep = crowd_v17.CrowdV17(
                            bn, dev, model_cfg=_p_cfg,
                            gpu_layers=None, bs=bs, sl=sl,
                            u8_override=u8_override, act_bytes_override=act_bytes_override,
                            force_head_cpu=force_head_cpu, optim_offload=True,
                            deltanet_kernel=getattr(primary, "deltanet_kernel", None),
                            allow_bf16_saved_acts=allow_bf16_saved_acts,
                        )
                    else:
                        rep = transformer.SotaGPT(
                            bn, dev, gpu_layers=None, bs=bs, sl=sl,
                            u8_override=u8_override, act_bytes_override=act_bytes_override,
                            force_head_cpu=force_head_cpu, optim_offload=True,
                        )
                    if not isinstance(getattr(rep, "model_version", None), str):
                        rep.model_version = spec.version
                # Replicas never build a GPU or host-RAM optimizer: optim_offload=True above avoids
                # reserving phantom GPU optimizer VRAM during placement, while clearing the flag
                # afterwards keeps DegradeLadder host-RAM delta checks accurate.
                rep.optim_offload = False
                if getattr(rep, "engram", None) is not None:
                    rep.engram.table.to(rep.engram_device)
                _sync_replica_weights(primary, [rep])
                rep.train()
                self.replicas.append(rep)
                self._workers.append((rep, degrade_ladder.DegradeLadder(rep, allow_cpu_fallback=primary_ladder.allow_cpu_fallback)))
            except Exception as e:
                emit('log', f"[MULTI-GPU] could not initialize replica on {dev}: {e}; continuing without it")
                accel._clear_accel_cache(dev)
        if self.replicas:
            self._pool = ThreadPoolExecutor(max_workers=len(self._workers), thread_name_prefix="crowdgpt-mgpu")
            used = [getattr(m.main_device, "index", 0) for m, _ in self._workers]
            emit('log', f"[MULTI-GPU] micro-batch parallelism active across {len(self._workers)} GPUs ({used}) in 1 pool slot")

    @property
    def active(self):
        return bool(self.replicas) and self._pool is not None

    def sync(self):
        if self.replicas:
            _sync_replica_weights(self.primary, self.replicas)

    def run_window(self, batches, sl, ua, ad, ls, emit, step_fn=None):
        """Execute `batches` = [(mi, x, y, want_preview), ...] in parallel across all GPUs,
        reduce grads onto primary, and return [(mi, loss_scalar, numel, cards, ce), ...] sorted by mi."""
        if not batches:
            return []
        buckets = _partition_microbatches(batches, len(self._workers))

        def _worker(w_idx, items):
            if not items:
                return []
            m, lad = self._workers[w_idx]
            dev = getattr(m, "main_device", None)
            if dev is not None and dev.type == "cuda" and dev.index is not None:
                try: torch.cuda.set_device(dev.index)
                except Exception: pass
            elif dev is not None and dev.type == "xpu" and dev.index is not None:
                try: torch.xpu.set_device(dev.index)
                except Exception: pass
            if w_idx > 0:
                for p in m.parameters():
                    p.grad = None
            out = []
            window = []
            for mi, xb, yb, want_prev in items:
                if step_fn is None:
                    lo, cards = trainstep._train_step(m, xb, yb, sl, ua, ad, ls, want_prev, lad, emit, window=window)
                else:
                    lo, cards = step_fn(m, xb, yb, sl, ua, ad, ls, want_prev, lad, emit)
                raw_lo, ce = trainstep._step_metrics(m, lo)
                out.append((mi, raw_lo, int(xb.numel()), cards, ce))
                del lo
            return out

        futs = [self._pool.submit(_worker, idx, b) for idx, b in enumerate(buckets) if b]
        merged = []
        err = None
        for f in futs:
            try:
                merged.extend(f.result())
            except Exception as e:
                if err is None:
                    err = e
        if err is not None:
            for m, _ in self._workers:
                for p in m.parameters():
                    p.grad = None
            raise err
        _reduce_replica_grads(self.primary, self.replicas)
        merged.sort(key=lambda item: item[0])
        return merged

    def close(self):
        if self._pool is not None:
            try: self._pool.shutdown(wait=True, cancel_futures=True)
            except Exception: pass
            self._pool = None
        devs = [getattr(r, "main_device", None) for r in self.replicas]
        self.replicas.clear()
        self._workers = self._workers[:1]
        for dev in devs:
            accel._clear_accel_cache(dev)
