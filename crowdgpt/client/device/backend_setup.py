"""Selects and prepares the training backend before a round (and the MX250 self-tests)."""
import os, time
import torch

from crowdgpt.client.core import launcher, config
from crowdgpt.client.device import device_state, accel, gpu_pin, hardware, hwprobe, vram_budget, memory_estimate, placement, low_vram, rocm_blas, burn_backend, v2_release
from crowdgpt.client.model import kernels, kernel_select
from crowdgpt.client.training import engram_adam


def _gpu_preflight(vram_gb, se, emit):
    """Run before taking a task. Re-measures free VRAM; while the GPU is occupied by another process, wait instead of
    taking a task, downloading ~2 GB of weights and failing (a full GPU cannot even create a cuBLAS handle).
    Also refreshes the auto placement budget, which was measured once at Start and stayed tiny after the other
    process exited. The floor is the smallest placement a round can use (_min_round_vram_gb) plus SAFETY_MARGIN_GB,
    the margin the auto budget keeps below free memory: with less free, the round would join a pool and abort at
    its first step, and the pool's other member would lose its round too. Cards whose total memory can't hold that
    floor keep 1.0 GB, and the MX250 path keeps 1.0 GB.
    CROWDGPT_MIN_FREE_VRAM_GB sets the floor (0 disables). Returns False only if stopped."""
    if device_state.train_backend == "MPS":
        accel._clear_accel_cache(device_state.train_device)
        if "auto_gb" in device_state.memory_config:
            before = device_state.memory_config.get("ram_gb")
            try:
                vram_budget.auto_detect_vram_budget()
                device_state.memory_config["auto_gb"] = device_state.memory_config["ram_gb"]
                vram_budget.apply_vram_override(vram_gb)
                after = device_state.memory_config.get("ram_gb")
                if before is not None and after is not None and abs(float(after) - float(before)) >= 0.25:
                    emit('log', f"Placement budget updated: {float(before):.2f} → {float(after):.2f} GB")
            except Exception:
                pass
        return True
    if device_state.train_backend not in ("CUDA", "ROCM"): return True
    try:
        if not torch.cuda.is_available(): return True
        raw = os.environ.get("CROWDGPT_MIN_FREE_VRAM_GB")
        need = float(raw) if raw else 1.0
    except Exception: return True
    if need <= 0: return True
    model_floor = None if (raw or kernels._MX250_ATTN_DEVICE is not None) else placement._min_round_vram_gb() + config.SAFETY_MARGIN_GB
    waited = False; last_log = 0.0
    while not se.is_set():
        try:
            idx = device_state.train_device.index if device_state.train_device is not None and device_state.train_device.index is not None else 0
            accel._clear_accel_cache(device_state.train_device)
            free, total = torch.cuda.mem_get_info(idx)
        except Exception: return True
        free_gb = free / 1024**3
        if model_floor is not None and model_floor <= total / 1024**3:
            need = max(need, model_floor)
        if free_gb >= need:
            if waited: emit('log', f"✅ GPU memory is free again ({free_gb:.1f} GB) — resuming.")
            if "auto_gb" in device_state.memory_config:
                before = device_state.memory_config.get("ram_gb")
                try:
                    vram_budget.auto_detect_vram_budget(); device_state.memory_config["auto_gb"] = device_state.memory_config["ram_gb"]; vram_budget.apply_vram_override(vram_gb)
                    if before != device_state.memory_config.get("ram_gb"):
                        emit('log', f"Placement budget updated: {before} → {device_state.memory_config['ram_gb']:.2f} GB")
                except Exception: pass
            return True
        waited = True
        if time.monotonic() - last_log > 120 or last_log == 0.0:
            last_log = time.monotonic()
            emit('log', f"⏸️ Only {free_gb:.1f} GB of GPU memory is free, a round needs {need:.1f} GB ({(total - free) / 1024**3:.1f} of {total / 1024**3:.1f} GB in use "
                        f"by other programs — a game, another AI app, or an old CrowdGPT window still running). "
                        f"Waiting for it to free up; check `nvidia-smi`. Set CROWDGPT_MIN_FREE_VRAM_GB=0 to try anyway.")
            emit('status', 'waiting')
        for _ in range(15):
            if se.is_set(): break
            time.sleep(1)
    return False

def _do_backend_setup(selected_backend, vram_gb, emit):
    if burn_backend.is_burn_backend(selected_backend):
        device_state.train_backend = burn_backend.runtime_name(selected_backend)
        device_state.train_device = None
        emit('meta', {'backend': device_state.train_backend})
        emit('log', f"Backend: {device_state.train_backend} ({selected_backend})")
        if burn_backend.is_v2_backend(selected_backend) and not burn_backend.engine_bin(selected_backend):
            v2_release.ensure_binary(selected_backend, emit=emit)
        if not burn_backend.engine_bin(selected_backend):
            emit('log', burn_backend.missing_bin_message(selected_backend))
        return
    device_state.train_device, device_state.train_backend = hardware.detect_training_backend(selected_backend)
    emit('meta', {'backend': device_state.train_backend}); emit('log', f"Backend: {device_state.train_backend} ({device_state.train_device})")
    note = hwprobe._rocm_skip_note() if device_state.train_backend != "ROCM" else None
    if note: emit('log', f"⚠️ {note}")
    gpu_pin._use_ticked_gpus()
    vram_budget.auto_detect_vram_budget(); device_state.memory_config["auto_gb"] = device_state.memory_config["ram_gb"]; vram_budget.apply_vram_override(vram_gb)
    kernels._MX250_ATTN_DEVICE = None; low_vram._LOW_VRAM_INDEX = None
    low_vram_why = None
    if device_state.train_backend == "CUDA":
        low_vram_why = low_vram._low_vram_reason(vram_gb, torch.cuda.get_device_name(device_state.train_device))
        if low_vram_why:
            low_vram._LOW_VRAM_INDEX = device_state.train_device.index if device_state.train_device.index is not None else torch.cuda.current_device()
    emit('log', f"Placement budget: {device_state.memory_config['ram_gb']:.2f} GB"); vram_budget.install_hard_vram_cap(device_state.train_device, config.SAFETY_MARGIN_GB)
    kernel_select._reset_attention_choice()      # a new backend gets a fresh kernel pick at model build
    if low_vram_why:
        emit('log', f"Low-VRAM mode on ({low_vram_why}); set CROWDGPT_LOW_VRAM=0 to turn it off.")
        from crowdgpt.client.training.lowmem.mx250.tiled import verify
        device = torch.device("cuda", device_state.train_device.index if device_state.train_device.index is not None else torch.cuda.current_device())
        phase = "attention-64"
        try:
            verify(device)
            phase = "vocabulary"
            from crowdgpt.client.training.lowmem.mx250.head import verify as verify_head
            verify_head(device)
            phase = "CPU AdamW"
            from crowdgpt.client.training.lowmem.mx250.budget import verify as verify_cpu_adam
            verify_cpu_adam()
            phase = "Engram file pages"
            from crowdgpt.client.training.lowmem.mx250.engram_pages import verify as verify_pages
            verify_pages(engram_adam._EngramAdam)
            emit("log", "MX250 Engram file-page test OK: four updates matched the reference.")
            emit("log", "MX250 CPU AdamW test OK: three updates in RAM and on file matched PyTorch.")
        except Exception as exc:
            emit('log', f"MX250 self-test {phase} failed: {exc}")
            raise
        kernels._MX250_ATTN_DEVICE = device
        torch.cuda.empty_cache()
        emit('log', "MX250 attention-64 test OK: output and Q/K/V gradients checked.")
        emit('log', "MX250 vocabulary test OK: loss and tied-weight gradients checked.")
    if device_state.train_backend == "ROCM":
        prof = memory_estimate._rocm_profile()
        emit('log', "ROCm profile: gfx=%s arch_supported=%s bf16=%s%s bnb8=%s budget=%.2f GB" % (
            prof.get("gfx") or "?", prof.get("arch_supported"), prof.get("bf16"),
            " (emulated - preferring fp32)" if prof.get("bf16_emulated") else "",
            prof.get("bnb8"), device_state.memory_config["ram_gb"]))
    rocm_blas._configure_rocm_blas(device_state.train_device, emit=emit)
