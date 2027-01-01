"""Byte estimates for a batch, and whether activation and loss-head checkpointing can be turned off."""
from dataclasses import dataclass
import os
import torch

from crowdgpt.client.core import config
from crowdgpt.client.device import device_state, optim_capability, accel


def _is_v17_cfg(model_cfg, model_version=None):
    if not isinstance(model_cfg, dict):
        return False
    arch = str(model_cfg.get("architecture") or "").strip()
    ver = str(model_version or model_cfg.get("modelVersion") or "").strip().lower()
    if arch == "CrowdV17" or ver in ("v1.7", "1.7"):
        return True
    try:
        from crowdgpt.client.model import registry
    except Exception:
        return "numCoreLayers" in model_cfg
    try:
        return bool(registry.resolve_model_spec(model_version=model_version, model_cfg=model_cfg).is_v17_family)
    except registry.UnsupportedModelError:
        if arch:
            try:
                return bool(registry.resolve_model_spec(model_cfg={"architecture": arch}).is_v17_family)
            except registry.UnsupportedModelError:
                pass
        return "numCoreLayers" in model_cfg


def _rocm_profile():
    if device_state.train_backend != "ROCM":
        return {}
    info = {"gfx": "", "arch_supported": None, "bf16": False, "bnb8": False,
            "budget_gb": device_state.memory_config.get("ram_gb")}
    try:
        props = torch.cuda.get_device_properties(accel._cuda_device_index())
        info["gfx"] = str(getattr(props, "gcnArchName", "") or "")
        archs = [str(a) for a in torch.cuda.get_arch_list()]
        info["arch_supported"] = accel._rocm_arch_supported(info["gfx"], archs)
    except Exception:
        pass
    try: info["bf16"] = bool(torch.cuda.is_bf16_supported())
    except Exception: pass
    info["bf16_emulated"] = bool(info["bf16"] and accel._bf16_emulated_rocm())
    info["bnb8"] = bool(optim_capability._bnb_optimizer_works())
    return info

def _engram_gpu_enabled(backend, device, bs, sl, u8, offload=False, model_cfg=None):
    if os.environ.get("CROWDGPT_ENGRAM_GPU") != "1":
        return False
    if backend != "ROCM" or device is None or getattr(device, "type", None) != "cuda":
        return False
    try:
        if _is_v17_cfg(model_cfg):
            needed = estimate_vram_bytes_for_spec(ModelSpec.from_config(model_cfg), bs, sl, u8, offload=offload)
        else:
            needed = estimate_vram_bytes(bs, sl, u8, offload=offload)
        spare = device_state.memory_config["ram_gb"] * 1024 ** 3 - needed
        return spare > 2.0 * 1024 ** 3
    except Exception:
        return False

def _bytes_per_block_params():
    return (config.DIM * 2 + config.DIM * (config.N_HEADS * config.HEAD_DIM) + config.DIM * (config.N_KV_HEADS * config.HEAD_DIM)
            + config.DIM * (config.N_KV_HEADS * config.HEAD_DIM) + config.DIM * config.DIM + config.DIM * 2
            + config.DIM * config.MLP_HIDDEN + config.DIM * config.MLP_HIDDEN + config.MLP_HIDDEN * config.DIM)


@dataclass(frozen=True)
class ModelSpec:
    """Architecture geometry and flat-weight byte counts shared by VRAM, placement and host-RAM planners."""
    is_v17: bool
    dim: int
    vocab_size: int
    mlp_hidden: int
    n_phys_layers: int
    n_eff_layers: int
    head_params: int
    per_block_params: int
    extra_params: int
    dense_params: int
    model_flat_bytes: int
    engram_size: int
    engram_flat_bytes: int
    default_ce_chunk: int

    @classmethod
    def from_config(cls, model_cfg=None) -> "ModelSpec":
        if _is_v17_cfg(model_cfg):
            dim = int(model_cfg.get("dim", 1536))
            vocab_size = int(model_cfg.get("vocabSize", 65536))
            mlp_hidden = int(model_cfg.get("mlpHidden", 4352))
            n_entry = int(model_cfg.get("numEntryLayers", 6))
            n_core = int(model_cfg.get("numCoreLayers", 8))
            n_exit = int(model_cfg.get("numExitLayers", 6))
            n_loops = int(model_cfg.get("numLoops", 2))
            max_loops = int(model_cfg.get("maxLoops", 3))
            n_heads = int(model_cfg.get("nHeads", 16))
            n_kv_heads = int(model_cfg.get("nKvHeads", 4))
            head_dim = int(model_cfg.get("headDim", 96))
            qk_norm = bool(model_cfg.get("qkNorm", True))
            use_loop_film = bool(model_cfg.get("useLoopFilm", True))
            use_value_residual = bool(model_cfg.get("useValueResidual", True))
            use_deltanet = bool(model_cfg.get("useDeltanet", True))
            dn_every = max(1, int(model_cfg.get("deltanetFullEvery", 4)))
            n_phys_layers = n_entry + n_core + n_exit
            raw_eff = model_cfg.get("effectiveLayers")
            n_eff_layers = int(raw_eff) if raw_eff else (n_entry + n_core * n_loops + n_exit)
            q_dim = n_heads * head_dim
            kv_dim = n_kv_heads * head_dim
            attn_base = (
                2 * dim
                + 2 * dim * (q_dim + kv_dim)
                + (2 * head_dim if qk_norm else 0)
                + 3 * dim * mlp_hidden
            )
            dn_base = (
                2 * dim
                + 5 * dim * q_dim
                + 2 * (dim * n_heads + n_heads)
                + head_dim
                + 3 * dim * mlp_hidden
            )
            n_core_dn = sum(1 for i in range(n_core) if use_deltanet and ((i + 1) % dn_every != 0))
            n_core_attn = n_core - n_core_dn
            n_attn_vres = (max(0, n_entry - 1) + n_core_attn + n_exit) if use_value_residual else 0
            film_params = (n_core * 2 * max_loops * dim) if use_loop_film else 0
            total_block_params = (
                (n_entry + n_core_attn + n_exit) * attn_base
                + n_core_dn * dn_base
                + film_params
                + n_attn_vres
            )
            per_block_params = (total_block_params // n_phys_layers) if n_phys_layers > 0 else 0
            block_rem = total_block_params - n_phys_layers * per_block_params
            head_params = vocab_size * dim * (1 if model_cfg.get("weightTying", True) else 2)
            loop_cond_params = max_loops * dim + dim + max_loops
            final_norm_params = dim
            mtp_params = (2 * dim * dim + 3 * dim) if float(model_cfg.get("mtpWeight", 0.2) or 0.0) > 0.0 else 0
            eng_buckets = max(0, int(model_cfg.get("engramBuckets", 683593) or 0))
            eng_dim = max(0, int(model_cfg.get("engramDim", 512) or 0)) if eng_buckets > 0 else 0
            eng_dense_params = (eng_dim + eng_dim * dim + 1) if eng_buckets > 0 else 0
            extra_params = block_rem + loop_cond_params + final_norm_params + mtp_params + eng_dense_params
            dense_params = head_params + n_phys_layers * per_block_params + extra_params
            engram_size = eng_buckets * eng_dim
            default_ce_chunk = max(32, int(model_cfg.get("chunkedCeTokens") or 1024))
            return cls(
                is_v17=True,
                dim=dim,
                vocab_size=vocab_size,
                mlp_hidden=mlp_hidden,
                n_phys_layers=n_phys_layers,
                n_eff_layers=n_eff_layers,
                head_params=head_params,
                per_block_params=per_block_params,
                extra_params=extra_params,
                dense_params=dense_params,
                model_flat_bytes=dense_params * 2,
                engram_size=engram_size,
                engram_flat_bytes=engram_size * 2,
                default_ce_chunk=default_ce_chunk,
            )
        per_block_params = _bytes_per_block_params()
        head_params = config.VOCAB_SIZE * config.DIM
        dense_params = head_params + config.N_LAYERS * per_block_params
        return cls(
            is_v17=False,
            dim=config.DIM,
            vocab_size=config.VOCAB_SIZE,
            mlp_hidden=config.MLP_HIDDEN,
            n_phys_layers=config.N_LAYERS,
            n_eff_layers=config.N_LAYERS,
            head_params=head_params,
            per_block_params=per_block_params,
            extra_params=0,
            dense_params=dense_params,
            model_flat_bytes=config.EXPECTED_MODEL_BYTES,
            engram_size=config.EXPECTED_ENGRAM_SIZE,
            engram_flat_bytes=config.EXPECTED_ENGRAM_BYTES,
            default_ce_chunk=config.LOSS_CHUNK,
        )


def estimate_vram_bytes_for_spec(spec, bs, sl, u8, offload=False, act_bytes=4):
    cd = int(act_bytes or 4)
    opt_b = 0 if offload else (2 if u8 else 8)
    param_bytes = spec.dense_params * (4 + 4 + opt_b)
    if spec.is_v17:
        # The residual stream saved across checkpoint boundaries stays fp32 in CrowdV17
        # (matching _v17_initial_ckpt_plan); only the per-block working set scales with act_bytes.
        act = spec.n_eff_layers * bs * sl * spec.dim * 4 + bs * sl * (spec.dim * 14 + spec.mlp_hidden * 3) * cd
        loss = min(bs * sl, spec.default_ce_chunk) * spec.vocab_size * 4 * 2
    else:
        act = spec.n_eff_layers * bs * sl * spec.dim * 4 + bs * sl * (spec.dim * 12 + spec.mlp_hidden * 3) * cd
        loss = bs * spec.default_ce_chunk * spec.vocab_size * 4
    workspace = int(config.ALLOCATOR_RESERVE_GB * 1024 ** 3)
    return int(param_bytes + act + loss + workspace)


def estimate_vram_bytes(bs, sl, u8, offload=False, act_bytes=4):
    return estimate_vram_bytes_for_spec(ModelSpec.from_config(None), bs, sl, u8, offload=offload, act_bytes=act_bytes)


def estimate_vram_bytes_v17(bs, sl=4096, u8=True, model_cfg=None, offload=False, act_bytes=4):
    """Conservative VRAM estimate for Crowd-v1.7 (6+8x2+6, 661M core, 65k vocab, 4096 ctx)."""
    cfg = {**(model_cfg if isinstance(model_cfg, dict) else {}), "architecture": "CrowdV17"}
    return estimate_vram_bytes_for_spec(ModelSpec.from_config(cfg), bs, sl, u8, offload=offload, act_bytes=act_bytes)

def _checkpoint_extra_bytes(bs, sl):
    """Extra activation memory if checkpointing is disabled.

    Checkpointing retains one block input per layer plus one layer's transient
    working set. Without it every layer's working set stays live until backward.
    The loss term is not included: the loss head has its own switch (`use_loss_ckpt`).
    """
    per_layer = bs * sl * (config.DIM * 12 + config.MLP_HIDDEN * 3) * 4
    return max(0, (config.N_LAYERS - 1) * per_layer)

def _can_disable_checkpoint(bs, sl, u8, budget_gb, margin=1.25, offload=False):
    budget = int(max(0.0, float(budget_gb)) * 1024 ** 3)
    spare = budget - estimate_vram_bytes(bs, sl, u8, offload=offload)
    return spare > margin * _checkpoint_extra_bytes(bs, sl)

def _initial_use_ckpt(is_cpu, gpu_layers, head_on_gpu, engram_on_gpu, bs, sl, u8, offload=False):
    """Activation checkpointing for a freshly built model.

    efa77ee made this VRAM-aware; the line that applied it was lost in merge a459833, so every
    model since has recomputed every block. Only a fully resident model is a candidate (all
    blocks and the head on the accelerator, engram table on the host, so nothing else is
    spending the same spare VRAM), and only when the conservative estimate leaves room for
    every layer's activations. If it is ever wrong, the first rung of `_train_step_safe`'s OOM
    ladder turns checkpointing back on and retries the same batch.
    """
    if is_cpu or int(gpu_layers) < config.N_LAYERS or not head_on_gpu or engram_on_gpu: return True
    try: return not _can_disable_checkpoint(bs, sl, u8, device_state.memory_config["ram_gb"], offload=offload)
    except Exception: return True

def _loss_head_extra_bytes(bs, sl):
    """Conservative extra memory for skipping loss-head checkpointing.

    Without the fused head (`_fused_head_loss`), all `sl // loss_chunk` chunks' logits/log-softmax
    tensors stay live until `lo.backward()` (~`bs * sl * VOCAB_SIZE * 4` bytes worst case;
    measured +0.90 GB peak on M1 Max at bs=2, sl=2048).
    """
    return max(0, int(bs) * int(sl) * config.VOCAB_SIZE * 4)

def _can_disable_loss_checkpoint(bs, sl, u8, budget_gb, margin=1.25, offload=False):
    budget = int(max(0.0, float(budget_gb)) * 1024 ** 3)
    spare = budget - estimate_vram_bytes(bs, sl, u8, offload=offload)
    return spare > margin * _loss_head_extra_bytes(bs, sl)

def _initial_use_loss_ckpt(is_cpu, gpu_layers, head_on_gpu, engram_on_gpu, bs, sl, u8, offload=False):
    """Decoupled loss-head memory saving: True runs the fused head (`_fused_head_loss`, one
    chunk of logits live); False lets 24–32 GB unified-memory Macs and 16–24 GB fp32 cards
    keep every chunk's logits for a slightly faster head even when the 24 transformer
    blocks still need checkpointing.
    """
    if is_cpu or int(gpu_layers) < config.N_LAYERS or not head_on_gpu or engram_on_gpu: return True
    try: return not _can_disable_loss_checkpoint(bs, sl, u8, device_state.memory_config["ram_gb"], offload=offload)
    except Exception: return True
