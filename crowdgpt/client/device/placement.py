"""Memory budget: VRAM detection, optimizer capability, batch-size sizing and which layers fit on the GPU."""
import logging, os, subprocess, sys
from pathlib import Path
import torch

from ..core import config
from . import hardware

log = logging.getLogger("client")


def install_hard_vram_cap(device, safety_gb=config.SAFETY_MARGIN_GB):
    if device is not None and device.type == "mps":
        # torch's default MPS limit is 1.7x Metal's recommended working set (above physical RAM on
        # most Macs), so an oversized batch swaps instead of raising the OOM that the degrade ladder catches.
        try:
            torch.mps.set_per_process_memory_fraction(1.0)
            return torch.mps.recommended_max_memory() / 1024**3
        except Exception as e:
            log.warning("MPS memory cap not set: %s", e); return None
    if device is None or device.type != "cuda": return None
    try:
        idx = device.index if device.index is not None else 0
        props = torch.cuda.get_device_properties(idx); total = int(props.total_memory)
        mx250_trial = os.environ.get("CROWDGPT_MX250_RESERVE075") == "1" and "MX250" in props.name.upper()
        if mx250_trial:
            safety_gb = 0.75
        cap_bytes = max(int(config.MIN_HEADROOM_GB * 1024**3), total - int(safety_gb * 1024**3))
        frac = max(0.05, min(1.0, cap_bytes / total))
        torch.cuda.set_per_process_memory_fraction(frac, idx)
        if mx250_trial:
            log.info("MX250: CUDA limit %.0f MiB (768 MiB reserve)", cap_bytes / 1024**2)
        return cap_bytes / 1024**3
    except Exception: return None

UMA_VRAM_SHARE_DEFAULT = 0.75

def _uma_ram_ceiling_gb(idx, total_bytes):
    """System-RAM ceiling for a unified-memory GPU, or None for discrete cards.

    On an APU the VRAM pool *is* system RAM, so `mem_get_info` reports the whole
    machine as free VRAM. Measured on a 30.5 GB Strix Halo (gfx1150): the naive
    budget was 30.34 GB of 32 GB and `recommend_batch_size` picked 16, leaving
    nothing for the compositor. Cap the budget by a share of physical RAM.
    """
    integrated = False
    try: integrated = bool(getattr(torch.cuda.get_device_properties(idx), "is_integrated", False))
    except Exception: pass
    try:
        import psutil
        total_ram = float(psutil.virtual_memory().total)
    except Exception: return None
    if not integrated:
        # Only treat a card as unified-memory when torch says so, or it is a known gfx115x APU.
        # A size heuristic (VRAM >= 0.9 x RAM) wrongly capped discrete cards on low-RAM PCs.
        try: integrated = str(torch.cuda.get_device_properties(idx).gcnArchName or "").startswith("gfx115")
        except Exception: pass
    if not integrated: return None
    share = UMA_VRAM_SHARE_DEFAULT
    try: share = float(os.environ.get("CROWDGPT_UMA_VRAM_SHARE", share) or share)
    except Exception: pass
    share = max(0.4, min(1.0, share))
    return total_ram * share / 1024**3

def auto_detect_vram_budget():
    if hardware.train_backend in ("CUDA", "ROCM") and torch.cuda.is_available():
        try:
            idx = hardware.train_device.index if hardware.train_device is not None and hardware.train_device.index is not None else 0
            fb, tb = torch.cuda.mem_get_info(idx)
            total_gb = tb / 1024**3; free_gb = fb / 1024**3
            usable = max(0.25, min(total_gb, free_gb) - config.SAFETY_MARGIN_GB - config.ALLOCATOR_RESERVE_GB)
            ceiling = _uma_ram_ceiling_gb(idx, tb)
            if ceiling is not None: usable = max(0.25, min(usable, ceiling - config.SAFETY_MARGIN_GB))
            hardware.memory_config.update({"ram_gb": round(usable, 2), "is_auto_detected": True,
                                  "unified": ceiling is not None}); return
        except Exception: pass
    if hardware.train_backend == "MPS":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"]).decode().strip()
            total_gb = int(out) / 1024**3
            share = UMA_VRAM_SHARE_DEFAULT
            try: share = max(0.4, min(1.0, float(os.environ.get("CROWDGPT_UMA_VRAM_SHARE", share) or share)))
            except ValueError: pass
            ceiling_gb = total_gb * share
            # Metal's recommended working set is the most the GPU can hold without paging (~78% of RAM).
            try: ceiling_gb = min(ceiling_gb, torch.mps.recommended_max_memory() / 1024**3)
            except Exception as e: log.warning("MPS recommended_max_memory unavailable: %s", e)
            usable = max(0.5, ceiling_gb - config.SAFETY_MARGIN_GB)
            hardware.memory_config.update({"ram_gb": round(usable, 2), "is_auto_detected": True}); return
        except Exception: pass
    if hardware.train_backend == "XPU":
        try:
            idx = hardware.train_device.index if hardware.train_device is not None and hardware.train_device.index is not None else 0
            total = int(torch.xpu.get_device_properties(idx).total_memory); free = total
            try: free, _t = torch.xpu.mem_get_info(idx)
            except Exception: pass
            total_gb, free_gb = total / 1024**3, int(free) / 1024**3
            usable = max(0.25, min(total_gb, free_gb) - config.SAFETY_MARGIN_GB - config.ALLOCATOR_RESERVE_GB)
            hardware.memory_config.update({"ram_gb": round(usable, 2), "is_auto_detected": True}); return
        except Exception: pass
    if hardware.train_backend == "DIRECTML": hardware.memory_config.update({"ram_gb": 1.5, "is_auto_detected": True}); return
    try:
        import psutil
        usable = max(0.5, psutil.virtual_memory().available / 1024**3 - config.SAFETY_MARGIN_GB)
        hardware.memory_config.update({"ram_gb": round(usable, 2), "is_auto_detected": True})
    except Exception: pass

def apply_vram_override(user_gb=0.0):
    if "auto_gb" not in hardware.memory_config: return
    auto = float(hardware.memory_config["auto_gb"]); cap, src = 0.0, ""
    try:
        if user_gb and float(user_gb) > 0: cap, src = float(user_gb), "UI"
        else:
            v = os.environ.get("CROWDGPT_VRAM_GB", "").strip()
            if v: src = "CROWDGPT_VRAM_GB"
            else:
                v = os.environ.get("CROWDBPT_VRAM_GB", "").strip()
                if v: src = "CROWDBPT_VRAM_GB (deprecated)"
            if v and float(v) > 0: cap = float(v)
    except ValueError: pass
    new = min(auto, cap) if cap > 0 else auto
    hardware.memory_config["ram_gb"] = round(new, 2)
    if cap > 0: hardware.memory_config["is_auto_detected"] = False

def has_bitsandbytes():
    """`import bitsandbytes` loads native CUDA libs and holds the GIL for
    seconds; in GUI mode the child process already answered this."""
    d = hardware._HW_PROBE.get("data")
    if d is not None and isinstance(d.get("bnb"), bool):
        return bool(d["bnb"])
    if hardware._GUI_MODE:
        # No verdict yet: report the conservative answer instead of importing here, so the
        # header cannot claim 8bit in one environment and the probe deny it in another.
        return False
    try:
        import bitsandbytes
        return True
    except Exception:
        return False


_BNB_SELFTEST = None

def _bnb_optimizer_works():
    """Import is not enough on ROCm: AdamW8bit must actually update a tensor.
    The child process runs that self-test; only fall back inline without it."""
    global _BNB_SELFTEST
    if _BNB_SELFTEST is not None:
        return _BNB_SELFTEST
    if os.environ.get("CROWDGPT_DISABLE_BNB") == "1":
        _BNB_SELFTEST = False; return False
    d = hardware._HW_PROBE.get("data")
    if d is not None and isinstance(d.get("bnb8"), bool):
        _BNB_SELFTEST = bool(d["bnb8"])
        return _BNB_SELFTEST
    if hardware._GUI_MODE:
        # The child probe owns this verdict; until it lands, do not run a CUDA self-test in
        # the window process and do not cache an answer that may contradict the probe.
        return False
    try:
        import bitsandbytes as bnb
        if not hasattr(bnb, "optim") or not hasattr(bnb.optim, "AdamW8bit"):
            _BNB_SELFTEST = False; return False
        if not torch.cuda.is_available():
            _BNB_SELFTEST = False; return False
        p = torch.nn.Parameter(torch.ones(8, device="cuda"))
        before = p.detach().clone()
        opt = bnb.optim.AdamW8bit([p], lr=0.1)
        p.grad = torch.ones_like(p)
        opt.step()
        _BNB_SELFTEST = not torch.allclose(before, p.detach())
    except Exception:
        _BNB_SELFTEST = False
    return bool(_BNB_SELFTEST)


def _optimizer_8bit_available(backend):
    if backend not in ("CUDA", "ROCM"):
        return False
    # Both backends go through the same verdict: an importable bitsandbytes whose AdamW8bit
    # actually updates a tensor. Import-only on CUDA is what let the header claim 8bit while
    # the probe (or the first real step) disagreed.
    return _bnb_optimizer_works()

def _rocm_profile():
    if hardware.train_backend != "ROCM":
        return {}
    info = {"gfx": "", "arch_supported": None, "bf16": False, "bnb8": False,
            "budget_gb": hardware.memory_config.get("ram_gb")}
    try:
        props = torch.cuda.get_device_properties(0)
        info["gfx"] = str(getattr(props, "gcnArchName", "") or "")
        archs = [str(a) for a in torch.cuda.get_arch_list()]
        gfx_base = info["gfx"].split(":")[0]
        info["arch_supported"] = (not archs) or (not gfx_base) or any(
            a == gfx_base or a.startswith(gfx_base) for a in archs)
    except Exception:
        pass
    try: info["bf16"] = bool(torch.cuda.is_bf16_supported())
    except Exception: pass
    info["bnb8"] = bool(_bnb_optimizer_works())
    return info

def _engram_gpu_enabled(backend, device, bs, sl, u8):
    if os.environ.get("CROWDGPT_ENGRAM_GPU") != "1":
        return False
    if backend != "ROCM" or device is None or getattr(device, "type", None) != "cuda":
        return False
    try:
        spare = hardware.memory_config["ram_gb"] * 1024 ** 3 - estimate_vram_bytes(bs, sl, u8)
        return spare > 2.0 * 1024 ** 3
    except Exception:
        return False

def _bytes_per_block_params():
    return (config.DIM * 2 + config.DIM * (config.N_HEADS * config.HEAD_DIM) + config.DIM * (config.N_KV_HEADS * config.HEAD_DIM)
            + config.DIM * (config.N_KV_HEADS * config.HEAD_DIM) + config.DIM * config.DIM + config.DIM * 2
            + config.DIM * config.MLP_HIDDEN + config.DIM * config.MLP_HIDDEN + config.MLP_HIDDEN * config.DIM)

def estimate_vram_bytes(bs, sl, u8):
    per_block = _bytes_per_block_params(); head_params = config.VOCAB_SIZE * config.DIM
    head_bytes  = head_params * (4 + 4 + (2 if u8 else 8))
    blocks = config.N_LAYERS * per_block; opt_state_per_param = 2 if u8 else 8
    block_bytes = blocks * (4 + 4 + opt_state_per_param)
    act = config.N_LAYERS * bs * sl * config.DIM * 4 + bs * sl * (config.DIM * 12 + config.MLP_HIDDEN * 3) * 4; loss = bs * config.LOSS_CHUNK * config.VOCAB_SIZE * 4
    workspace = int(config.ALLOCATOR_RESERVE_GB * 1024**3)
    return int(head_bytes + block_bytes + act + loss + workspace)

def _checkpoint_extra_bytes(bs, sl):
    """Extra activation memory if checkpointing is disabled.

    Checkpointing retains one block input per layer plus one layer's transient
    working set. Without it every layer's working set stays live until backward.
    The loss term is not included because `_chunk_ce` remains checkpointed.
    """
    per_layer = bs * sl * (config.DIM * 12 + config.MLP_HIDDEN * 3) * 4
    return max(0, (config.N_LAYERS - 1) * per_layer)

def _can_disable_checkpoint(bs, sl, u8, budget_gb, margin=1.25):
    budget = int(max(0.0, float(budget_gb)) * 1024 ** 3)
    spare = budget - estimate_vram_bytes(bs, sl, u8)
    return spare > margin * _checkpoint_extra_bytes(bs, sl)

def _initial_use_ckpt(is_cpu, gpu_layers, head_on_gpu, engram_on_gpu, bs, sl, u8):
    """Activation checkpointing for a freshly built model.

    efa77ee made this VRAM-aware; the line that applied it was lost in merge a459833, so every
    model since has recomputed every block. Only a fully resident model is a candidate (all
    blocks and the head on the accelerator, engram table on the host, so nothing else is
    spending the same spare VRAM), and only when the conservative estimate leaves room for
    every layer's activations. If it is ever wrong, the first rung of `_train_step_safe`'s OOM
    ladder turns checkpointing back on and retries the same batch.
    """
    if is_cpu or int(gpu_layers) < config.N_LAYERS or not head_on_gpu or engram_on_gpu: return True
    try: return not _can_disable_checkpoint(bs, sl, u8, hardware.memory_config["ram_gb"])
    except Exception: return True

def _loss_head_extra_bytes(bs, sl):
    """Conservative extra memory for skipping loss-head checkpointing.

    Without checkpointing `_chunk_ce`, all `sl // loss_chunk` chunks' logits/log-softmax
    tensors stay live until `lo.backward()` (~`bs * sl * VOCAB_SIZE * 4` bytes worst case;
    measured +0.90 GB peak on M1 Max at bs=2, sl=2048).
    """
    return max(0, int(bs) * int(sl) * config.VOCAB_SIZE * 4)

def _can_disable_loss_checkpoint(bs, sl, u8, budget_gb, margin=1.25):
    budget = int(max(0.0, float(budget_gb)) * 1024 ** 3)
    spare = budget - estimate_vram_bytes(bs, sl, u8)
    return spare > margin * _loss_head_extra_bytes(bs, sl)

def _initial_use_loss_ckpt(is_cpu, gpu_layers, head_on_gpu, engram_on_gpu, bs, sl, u8):
    """Decoupled loss-head checkpointing: lets 24–32 GB unified-memory Macs and 16–24 GB
    fp32 cards skip the expensive vocab-head recompute (and use `pos_step=loss_chunk`) even
    when the 24 transformer blocks still need checkpointing.
    """
    if is_cpu or int(gpu_layers) < config.N_LAYERS or not head_on_gpu or engram_on_gpu: return True
    try: return not _can_disable_loss_checkpoint(bs, sl, u8, hardware.memory_config["ram_gb"])
    except Exception: return True

def recommend_batch_size(sl=config.MAX_SEQ_LEN, force_mode=None):
    """force_mode: None = native (8bit if available, else 32); "adamw8bit" = force 8bit (2 bytes/param);
    "adamw32" = force fp32 (8 bytes/param). Forcing matters because 8bit<->fp32 changes the VRAM
    estimate by ~6 bytes per param on the optimizer state, which can be the difference between
    fitting and OOMing at model build."""
    if force_mode == "adamw8bit":
        u8 = True
    elif force_mode == "adamw32":
        u8 = False
    else:
        u8 = _optimizer_8bit_available(hardware.train_backend)
    budget_gb = float(hardware.memory_config["ram_gb"])
    rocm_cap = 0
    if hardware.train_backend == "ROCM":
        try:
            frac = float(os.environ.get("CROWDGPT_ROCM_VRAM_FRACTION", "0.85"))
            # On unified memory the budget already came from the UMA ceiling
            # (total RAM x CROWDGPT_UMA_VRAM_SHARE, 0.75 by default), so applying the
            # ROCm fraction on top charges the share twice: 0.75 x 0.85 = 0.64 of RAM.
            # Measured on a 30.5 GB Strix Halo: 21.9 GB budget became 18.6 GB, which
            # rejected batch 32 by 0.19 GB while the run peaked at 13.2 GB.
            if 0.5 <= frac <= 1.0 and not hardware.memory_config.get("unified"):
                budget_gb *= frac
        except (TypeError, ValueError): pass
        raw_cap = os.environ.get("CROWDGPT_ROCM_BATCH", "").strip()
        if raw_cap:
            try: rocm_cap = max(1, min(8, int(raw_cap)))
            except ValueError: rocm_cap = 0
    budget = int(budget_gb * 1024**3); best = 1
    for bs in config.ALLOWED_BATCH_SIZES:
        if estimate_vram_bytes(bs, sl, u8) <= budget: best = bs
        else: break
    if rocm_cap: best = min(best, rocm_cap)
    if hardware.train_backend == "CPU": best = min(best, 2)
    return best

def _predict_optim(backend, force_mode=None):
    """Returns the effective optimizer name. force_mode overrides native preference.
    - force_mode=None → native (8bit if available, else 32)
    - force_mode="adamw32" → fp32 always
    - force_mode="adamw8bit" → 8bit if available, else gracefully 32 (caller is expected to have already aborted)"""
    if force_mode == "adamw32": return "adamw32"
    if force_mode == "adamw8bit":
        return "adamw8bit" if _optimizer_8bit_available(backend) else "adamw32"
    # native
    return "adamw8bit" if _optimizer_8bit_available(backend) else "adamw32"

def _detect_optim_capability():
    """Returns (native, can_fp32, can_8bit). can_fp32 is always True (every backend supports fp32 AdamW).
    can_8bit is True only on CUDA/ROCm with a bitsandbytes that ships AdamW8bit."""
    native = _predict_optim(hardware.train_backend)
    can_8bit = (native == "adamw8bit")
    return native, True, can_8bit

def _placement_budget_gb():
    return max(0.25, float(hardware.memory_config["ram_gb"]) - config.PLACEMENT_SAFETY_GB)

def _cohort_predegrade(cc_bs, bs_est):
    try: return bool(cc_bs and int(cc_bs) > int(bs_est))
    except (TypeError, ValueError): return False

def _optim_offload_mode():
    v = (os.environ.get("CROWDGPT_OPTIM_OFFLOAD", "auto") or "auto").strip().lower()
    return v if v in ("auto", "0", "1") else "auto"

def _optim_offload_host_bytes():
    """Upper bound for the host RAM the offload optimizer allocates if every dense parameter
    ends up on the GPU: fp32 master copy + grad buffer + two Adam moments = 16 bytes/param."""
    return (config.VOCAB_SIZE * config.DIM + config.N_LAYERS * _bytes_per_block_params()) * 16

def _offload_placement_gain(device, backend_name, bs, sl, act_bytes):
    """(standard plan, offload plan) as (head_on_gpu, gpu_layers), or None if offload keeps
    nothing extra on the GPU. Both plans use fp32 AdamW (offload is only used with adamw32)."""
    budget = _placement_budget_gb()
    std = _plan_placement(device, backend_name, budget, bs=bs, sl=sl, u8=False, act_bytes=act_bytes)[:2]
    off = _plan_placement(device, backend_name, budget, bs=bs, sl=sl, u8=False, act_bytes=act_bytes, offload=True)[:2]
    if (off[0], off[1]) <= (std[0], std[1]): return None
    return std, off

def _cgroup_memory_headroom(root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    """Find the tightest visible memory limit in the process's cgroup v2 hierarchy."""
    current = root
    try:
        for line in membership.read_text().splitlines():
            if line.startswith("0::"):
                relative = Path(line[3:].lstrip("/"))
                if ".." not in relative.parts and (root / relative).is_dir():
                    current = root / relative
                break
    except OSError:
        pass

    available = None
    for group in (current, *current.parents):
        try:
            limit = int((group / "memory.max").read_text().strip())
            used = int((group / "memory.current").read_text().strip())
        except (OSError, ValueError):
            pass
        else:
            inactive = 0
            try:
                for line in (group / "memory.stat").read_text().splitlines():
                    if line.startswith("inactive_file "):
                        inactive = max(0, int(line.split()[1]))
                        break
            except (OSError, ValueError, IndexError):
                pass
            headroom = max(0, min(limit, limit - used + inactive))
            available = headroom if available is None else min(available, headroom)
        if group == root:
            break
    return available


def _available_training_ram():
    """Available host RAM, bounded by the cgroup's reclaimable headroom on Linux."""
    import psutil

    available = int(psutil.virtual_memory().available)
    if not sys.platform.startswith("linux"):
        return available
    headroom = _cgroup_memory_headroom()
    return available if headroom is None else min(available, headroom)


def _optim_offload_ok(backend_name, device, optim_mode, emit=None):
    """Rung 0 is only used where it was validated: CUDA, fp32 AdamW, stock backprop."""
    if _optim_offload_mode() == "0": return False
    if backend_name != "CUDA" or device is None or device.type != "cuda": return False
    if _predict_optim(backend_name, force_mode=optim_mode) != "adamw32": return False
    if config._paradigm_name() not in ("", "backprop"): return False
    try:
        avail = _available_training_ram()
    except Exception:
        avail = 0
    need = _optim_offload_host_bytes() + int(config.OFFLOAD_HOST_MARGIN_GB * 1024 ** 3)
    if avail < need:
        if emit: emit('log', f"[OFFLOAD] skipped: {avail / 1024**3:.1f} GB system RAM available, needs ~{need / 1024**3:.1f} GB")
        return False
    return True

def _plan_placement(device, backend_name, budget_gb, bs=1, sl=config.MAX_SEQ_LEN,
                    u8=False, loss_chunk=config.LOSS_CHUNK, act_bytes=None, offload=False):
    if backend_name == "ROCM":
        try: rocm_chunk = max(64, min(512, int(os.environ.get("CROWDGPT_ROCM_LOSS_CHUNK", "128"))))
        except ValueError: rocm_chunk = 128
        loss_chunk = min(loss_chunk, rocm_chunk)
    if device is None or device.type == "cpu": return False, 0, loss_chunk
    GB = 1024 ** 3
    cd = act_bytes if act_bytes is not None else (2 if device.type in ("cuda", "xpu") else 4)
    budget = int(max(0.0, budget_gb) * GB); per_block = _bytes_per_block_params(); head_params = config.VOCAB_SIZE * config.DIM
    opt_b = 0 if offload else (2 if u8 else 8)   # offload: Adam state lives in host RAM
    def fixed_cost(lc):
        return (config.N_LAYERS * bs * sl * config.DIM * 4 + bs * sl * (config.DIM * 12 + config.MLP_HIDDEN * 3) * 4
                + per_block * cd * 2 + bs * lc * config.VOCAB_SIZE * 4 * 3 + int(config.ALLOCATOR_RESERVE_GB * GB))
    blk_res = per_block * (4 + 4 + opt_b); head_res = head_params * (4 + 4 + opt_b); head_stream = head_params * cd * 2
    lc = loss_chunk
    while lc > 32 and budget - fixed_cost(lc) <= head_stream: lc //= 2
    fixed = fixed_cost(lc); remaining = budget - fixed; head_gpu, n = False, 0
    if remaining > head_stream:
        n = int((remaining - head_stream) // blk_res); n = max(0, min(config.N_LAYERS, n))
        if n == config.N_LAYERS and remaining >= config.N_LAYERS * blk_res + head_res:
            head_gpu = True
        elif remaining >= head_res + blk_res:
            # Keeping the head on the GPU is cheaper than offloading it and
            # copying it back every step; stream the blocks that do not fit.
            n = max(0, min(config.N_LAYERS - 1, int((remaining - head_res) // blk_res)))
            head_gpu = True
    if backend_name == "DIRECTML": head_gpu, n = False, min(n, 2)
    return head_gpu, n, lc

# Batch-size state shared between the sizing call, the OOM ladder and the
# request headers. An OOM downscale is legitimate on a small card, but the
# server keys a peer's identity off the batch size it declared, so a silent
# halving used to look like a different machine and the delta got flagged as a
# cross-check outlier. Declared is what we sized for; downscales count the
# reductions, so the coordinator can tell "small card" from "claiming to be big".
_BS_STATE = {"declared": 0, "downscales": 0}
