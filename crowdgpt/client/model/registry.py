"""Central registry of supported model versions, inner optimizers, and client capabilities.

Keeps model/optimizer dispatch out of ``rounds.py`` so future experimental canary
candidates (e.g. Crowd-v1.8 architectures or inner optimizers) can register
themselves in one place without modifying the round loop or header plumbing.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import sys
import threading
from typing import Callable, Dict, Iterable, List, Optional, Tuple


class UnsupportedModelError(ValueError):
    """Raised when a coordinator task names a modelVersion/architecture not registered here."""


class UnsupportedOptimizerError(ValueError):
    """Raised when a coordinator task names an innerOptimizer not registered here."""


@dataclass(frozen=True)
class ModelSpec:
    """Registered model version/architecture dispatch spec (distinct from ``memory_estimate.ModelSpec``)."""
    version: str
    aliases: Tuple[str, ...]
    architectures: Tuple[str, ...]
    build_model: Optional[Callable] = None
    build_replica: Optional[Callable] = None
    recommend_batch_size: Optional[Callable] = None
    uses_deltanet_kernel: bool = False
    preview_tokenizer_version: str = "v1.6"
    default_token_bytes: int = 4
    hf_no_stream_fallback: bool = False
    is_v17_family: bool = False
    capabilities: Tuple[str, ...] = ()


@dataclass(frozen=True)
class OptimizerSpec:
    name: str
    aliases: Tuple[str, ...]
    build_optimizers: Optional[Callable] = None
    supports_solo_persist: bool = True
    supports_optim_offload: bool = False
    capabilities: Tuple[str, ...] = ()


_LOCK = threading.RLock()
_MODELS_BY_VERSION: Dict[str, ModelSpec] = {}
_MODEL_ORDER: List[str] = []
_OPTIMIZERS_BY_NAME: Dict[str, OptimizerSpec] = {}
_STATIC_CAPABILITIES: List[str] = []
_CAPABILITY_PROVIDERS: List[Callable[[], Iterable[str]]] = []
_DEFAULTS_INITIALIZED = False


def _norm_token(value) -> str:
    return str(value or "").strip().lower()


def _spk3_capability_provider() -> Iterable[str]:
    dc = sys.modules.get("crowdgpt.client.transfer.delta_codec")
    if dc is not None:
        if getattr(dc, "SPARSE_CONTAINER", "") == "sk2" and not os.getenv("CROWDGPT_DELTA_CODEC"):
            return ("spk3",)
        return ()
    if not os.getenv("CROWDGPT_DELTA_CODEC"):
        return ("spk3",)
    return ()


def _build_v18_model(*args, **kwargs):
    from crowdgpt.client.model import crowd_v18
    return crowd_v18.build_crowd_v18_model(*args, **kwargs)


def _build_v18_replica(*args, **kwargs):
    from crowdgpt.client.model import crowd_v18
    return crowd_v18.build_crowd_v18_replica(*args, **kwargs)


def _build_normuon_optimizers(*args, **kwargs):
    from crowdgpt.client.training import normuon
    return normuon.build_normuon_optimizers(*args, **kwargs)


def _ensure_defaults() -> None:
    global _DEFAULTS_INITIALIZED
    if _DEFAULTS_INITIALIZED:
        return
    with _LOCK:
        if _DEFAULTS_INITIALIZED:
            return
        _DEFAULTS_INITIALIZED = True
        register_model(ModelSpec(
            version="v1.6",
            aliases=("1.6",),
            architectures=("SotaGPT", "gpt", "crowd_v16", "CrowdV16"),
            uses_deltanet_kernel=False,
            preview_tokenizer_version="v1.6",
            default_token_bytes=4,
            hf_no_stream_fallback=False,
            is_v17_family=False,
        ))
        register_model(ModelSpec(
            version="v1.7",
            aliases=("1.7",),
            architectures=("CrowdV17", "crowd_v17"),
            uses_deltanet_kernel=True,
            preview_tokenizer_version="v1.7",
            default_token_bytes=2,
            hf_no_stream_fallback=True,
            is_v17_family=True,
        ))
        register_model(ModelSpec(
            version="v1.8",
            aliases=("1.8",),
            architectures=("CrowdV18", "crowd_v18"),
            build_model=_build_v18_model,
            build_replica=_build_v18_replica,
            uses_deltanet_kernel=False,
            preview_tokenizer_version="v1.7",
            default_token_bytes=2,
            hf_no_stream_fallback=True,
            is_v17_family=True,
            capabilities=("v18_cand1", "relu2", "mudd_boundaries", "engram_2only", "gdn_momentum"),
        ))
        register_optimizer(OptimizerSpec(
            name="adamw",
            aliases=("adamw_fp32", "adamw32", "adamw8bit", "adamw8", "any"),
            supports_solo_persist=True,
            supports_optim_offload=True,
        ))
        register_optimizer(OptimizerSpec(
            name="normuon",
            aliases=("normuon_polar_cwd", "normuon_polar", "muon"),
            build_optimizers=_build_normuon_optimizers,
            supports_solo_persist=True,
            supports_optim_offload=False,
            capabilities=("normuon", "polar_express", "cwd"),
        ))
        register_capability_provider(_spk3_capability_provider)


def register_model(spec: ModelSpec) -> ModelSpec:
    _ensure_defaults()
    ver = str(spec.version or "").strip()
    if not ver:
        raise ValueError("ModelSpec.version must be non-empty")
    ver_low = ver.lower()
    with _LOCK:
        existing_key = next((k for k in _MODELS_BY_VERSION if k.lower() == ver_low), None)
        if existing_key is not None and existing_key != ver:
            _MODELS_BY_VERSION.pop(existing_key, None)
            idx = _MODEL_ORDER.index(existing_key)
            _MODEL_ORDER[idx] = ver
        elif ver not in _MODELS_BY_VERSION:
            _MODEL_ORDER.append(ver)
        _MODELS_BY_VERSION[ver] = spec
    return spec


def unregister_model(version: str) -> Optional[ModelSpec]:
    _ensure_defaults()
    ver_low = str(version or "").strip().lower()
    with _LOCK:
        existing_key = next((k for k in _MODELS_BY_VERSION if k.lower() == ver_low), None)
        if existing_key is None:
            return None
        spec = _MODELS_BY_VERSION.pop(existing_key, None)
        if existing_key in _MODEL_ORDER:
            _MODEL_ORDER.remove(existing_key)
        return spec


def register_optimizer(spec: OptimizerSpec) -> OptimizerSpec:
    _ensure_defaults()
    name = _norm_token(spec.name)
    if not name:
        raise ValueError("OptimizerSpec.name must be non-empty")
    with _LOCK:
        _OPTIMIZERS_BY_NAME[name] = spec
    return spec


def unregister_optimizer(name: str) -> Optional[OptimizerSpec]:
    _ensure_defaults()
    with _LOCK:
        return _OPTIMIZERS_BY_NAME.pop(_norm_token(name), None)


def register_capability(cap: str) -> None:
    _ensure_defaults()
    tok = _norm_token(cap)
    if not tok:
        return
    with _LOCK:
        if tok not in _STATIC_CAPABILITIES:
            _STATIC_CAPABILITIES.append(tok)


def register_capability_provider(fn: Callable[[], Iterable[str]]) -> None:
    _ensure_defaults()
    with _LOCK:
        if fn not in _CAPABILITY_PROVIDERS:
            _CAPABILITY_PROVIDERS.append(fn)


def supported_model_versions() -> Tuple[str, ...]:
    _ensure_defaults()
    with _LOCK:
        return tuple(_MODEL_ORDER)


def client_capabilities() -> Tuple[str, ...]:
    """Return ordered, deduplicated lowercase capability tokens for ``X-Client-Capabilities``."""
    _ensure_defaults()
    seen = set()
    out: List[str] = []

    def _add(raw):
        tok = _norm_token(raw)
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)

    with _LOCK:
        models = list(_MODELS_BY_VERSION.values())
        optims = list(_OPTIMIZERS_BY_NAME.values())
        static = list(_STATIC_CAPABILITIES)
        providers = list(_CAPABILITY_PROVIDERS)

    for m in models:
        for c in m.capabilities:
            _add(c)
    for o in optims:
        for c in o.capabilities:
            _add(c)
    for c in static:
        _add(c)
    for fn in providers:
        try:
            for c in fn() or ():
                _add(c)
        except Exception:
            pass
    return tuple(out)


def resolve_model_spec(model_version: Optional[str] = None,
                       model_cfg: Optional[dict] = None) -> ModelSpec:
    """Resolve the registered ``ModelSpec`` for ``(model_version, model_cfg)``.

    Legacy payloads with neither ``modelVersion`` nor ``architecture`` default to ``v1.6``.
    Any explicitly named unknown version or architecture raises ``UnsupportedModelError``.
    """
    _ensure_defaults()
    cfg = model_cfg if isinstance(model_cfg, dict) else {}
    raw_ver = str(model_version or cfg.get("modelVersion") or "").strip()
    raw_arch = str(cfg.get("architecture") or "").strip()

    with _LOCK:
        specs = list(_MODELS_BY_VERSION.values())

    ver_low = raw_ver.lower()
    arch_low = raw_arch.lower()

    if raw_ver:
        for spec in specs:
            if ver_low == spec.version.lower() or ver_low in {a.lower() for a in spec.aliases}:
                if raw_arch:
                    arch_match = any(arch_low == a.lower() for a in spec.architectures)
                    if not arch_match:
                        raise UnsupportedModelError(
                            f"Unsupported architecture {raw_arch!r} for modelVersion {raw_ver!r}"
                        )
                return spec
        raise UnsupportedModelError(
            f"Unsupported modelVersion {raw_ver!r} (this client supports {', '.join(supported_model_versions())})"
        )

    if raw_arch:
        for spec in specs:
            if any(arch_low == a.lower() for a in spec.architectures):
                return spec
        raise UnsupportedModelError(f"Unsupported architecture {raw_arch!r}")

    # Legacy heuristic: v1.7 configs without explicit modelVersion/architecture carried numCoreLayers.
    fallback_key = "v1.7" if "numCoreLayers" in cfg else "v1.6"
    with _LOCK:
        fallback = _MODELS_BY_VERSION.get(fallback_key)
    if fallback is None:
        raise UnsupportedModelError(f"Default modelVersion {fallback_key!r} is not registered")
    return fallback


def resolve_optimizer_spec(model_cfg: Optional[dict] = None,
                           cc_optim: Optional[str] = None) -> OptimizerSpec:
    """Resolve the registered ``OptimizerSpec`` from ``modelConfig.innerOptimizer`` / ``cc_optim``.

    An explicit unknown ``modelConfig.innerOptimizer`` raises ``UnsupportedOptimizerError``
    so the client releases the task instead of silently training with AdamW.
    """
    _ensure_defaults()
    cfg = model_cfg if isinstance(model_cfg, dict) else {}
    raw_inner = _norm_token(cfg.get("innerOptimizer"))

    with _LOCK:
        specs = list(_OPTIMIZERS_BY_NAME.values())

    if raw_inner:
        for spec in specs:
            if raw_inner == spec.name.lower() or raw_inner in {a.lower() for a in spec.aliases}:
                return spec
        raise UnsupportedOptimizerError(
            f"Unsupported innerOptimizer {cfg.get('innerOptimizer')!r} "
            f"(this client supports {', '.join(sorted(_OPTIMIZERS_BY_NAME))})"
        )

    raw_cc = _norm_token(cc_optim)
    if raw_cc and raw_cc != "any":
        for spec in specs:
            if raw_cc == spec.name.lower() or raw_cc in {a.lower() for a in spec.aliases}:
                return spec

    with _LOCK:
        fallback = _OPTIMIZERS_BY_NAME.get("adamw")
    if fallback is None:
        raise UnsupportedOptimizerError("Default innerOptimizer 'adamw' is not registered")
    return fallback
