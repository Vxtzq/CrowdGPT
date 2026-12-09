"""Model hyperparameters, repository names, tunables and delta-codec selection."""
import math, os
import numpy as np


DEFAULT_SERVER ="https://server.crowdgpt.net"
DATASET_REPO_ID = "Vxtzq/CrowdGPT"
TOKENIZER_REPO = "Qwen/Qwen3-0.6B"
HF_MODEL_REPO_ID = "Vxtzq/Crowd-v1.6"
USE_HF_WEIGHTS = True
UPLOAD_CHUNK_BYTES = 64 * 1024 * 1024
MAX_DIRECT_UPLOAD_BYTES = 80 * 1024 * 1024
MAX_CHUNK_RETRY = 4

MODEL_CONFIG = {
    "vocabSize": 151669, "dim": 1536, "nLayers": 24, "nHeads": 16, "nKvHeads": 4,
    "headDim": 96, "maxSeqLen": 2048, "mlpHidden": 2560, "weightTying": True,
}
VOCAB_SIZE = MODEL_CONFIG["vocabSize"]; DIM = MODEL_CONFIG["dim"]; N_LAYERS = MODEL_CONFIG["nLayers"]
N_HEADS = MODEL_CONFIG["nHeads"]; N_KV_HEADS = MODEL_CONFIG["nKvHeads"]; HEAD_DIM = MODEL_CONFIG["headDim"]
MAX_SEQ_LEN = MODEL_CONFIG["maxSeqLen"]; MLP_HIDDEN = MODEL_CONFIG["mlpHidden"]
ENG_NUM_BUCKETS = 227865

ENGRAM_ACTIVE = os.environ.get("CROWDGPT_ENGRAM", "1") == "1"
# Opt-in 1-bit delta container (see _ngd1_compress). "off" keeps the dense gzip path; a
# coordinator only accepts "ngd1" once it ships the decoder, so this stays opt-in.
DELTA_CODEC = (os.environ.get("CROWDGPT_DELTA_CODEC", "off") or "off").strip().lower()

# The coordinator can dictate the base codec for a round in the task payload
# (`crossCheck.targetDeltaCodec`), so a fleet of 100 volunteers converges on sparse without
# CROWDGPT_DELTA_CODEC being set on every machine.  An explicit local value still wins: the
# person running the box is the one who knows its uplink.  `_effective_codec()` reads this.
_SERVER_CODEC = {"codec": None, "frac": None}
CODEC_CAPABILITY = "sparse"          # advertised as X-Client-Delta-Codec
# Which sparse container to write. "sk2" is the SparseLoCo configuration (chunk-wise top-k
# plus 2-bit values, ~2.25 B/entry); "sk1" is the older global top-k at bf16 (6 B/entry).
# The coordinator picks the decoder from the block magic, so the two sides need no agreement
# in advance and either can be upgraded first.
SPARSE_CONTAINER = (os.environ.get("CROWDGPT_SPARSE_CONTAINER", "sk2") or "sk2").strip().lower()
if SPARSE_CONTAINER not in ("sk1", "sk2"): SPARSE_CONTAINER = "sk2"


def _effective_codec():
    """Which base codec this round uses: explicit local env > server instruction > dense."""
    if os.environ.get("CROWDGPT_DELTA_CODEC"):
        return DELTA_CODEC
    srv = _SERVER_CODEC.get("codec")
    return srv if srv in ("off", "sparse", "ngd1") else "off"

LOSS_CHUNK = 256; UPLOAD_BUFFER_MIN = 25; ALLOWED_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
SAFETY_MARGIN_GB = 1.0; ALLOCATOR_RESERVE_GB = 0.5; MIN_HEADROOM_GB = 0.25
# The planner's byte estimate is tight enough that a 512 MiB allocation can
# still fail on a 12 GB card. Keep a full gigabyte out of placement decisions.
PLACEMENT_SAFETY_GB = 1.0
# Optimizer offload ("rung 0"): AdamW moments plus an fp32 master copy of every GPU-resident
# dense parameter live in (pinned) host RAM; weights and grads stay on the GPU. That halves the
# resident cost per parameter (8 instead of 16 bytes), so a small card can keep the head and
# more blocks on the GPU instead of pre-degrading them to system RAM. Same AdamW update, so the
# delta matches the on-device optimizer within normal run-to-run noise.
# CROWDGPT_OPTIM_OFFLOAD: "auto" (default: when the planner keeps more on the GPU with it and
# enough system RAM is free), "1" (whenever the optimizer is fp32 AdamW on CUDA), "0" (off).
OFFLOAD_HOST_MARGIN_GB = 2.0
CAL_TIME_BUDGET = 90.0; CAL_MIN_MICRO = 3; CAL_MAX_MICRO_HARD = 20

def _calc_model_size():
    size = VOCAB_SIZE * DIM
    for _ in range(N_LAYERS):
        size += DIM * 2 + DIM * (N_HEADS * HEAD_DIM) + DIM * (N_KV_HEADS * HEAD_DIM) * 2 + DIM * DIM + DIM * 2
        size += DIM * MLP_HIDDEN * 2 + MLP_HIDDEN * DIM
    size += DIM * 2
    return size

EXPECTED_MODEL_SIZE = _calc_model_size()
EXPECTED_ENGRAM_SIZE = ENG_NUM_BUCKETS * DIM
EXPECTED_MODEL_BYTES = EXPECTED_MODEL_SIZE * 2
EXPECTED_ENGRAM_BYTES = EXPECTED_ENGRAM_SIZE * 2
EXPECTED_WEIGHT_BYTES = EXPECTED_MODEL_BYTES + EXPECTED_ENGRAM_BYTES

def safe_float(v, default=0.0):
    try:
        if v is None or math.isnan(v) or math.isinf(v): return default
        return float(v)
    except Exception: return default

def sanitize_for_json(obj):
    if isinstance(obj, dict): return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (int, float, str, bool, type(None))):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)): return 0.0
        return obj
    try:
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating):
            v = float(obj); return 0.0 if math.isnan(v) or math.isinf(v) else v
        if isinstance(obj, np.bool_): return bool(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
    except ImportError: pass
    return str(obj)

def _paradigm_name():
    """The v2 paradigm this run selected, or "" for the stock backprop path."""
    return (os.environ.get("CROWDGPT_PARADIGM", "") or "").strip().lower()

def _env_float_client(name, default):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip(): return float(default)
    try:
        v = float(raw)
        return v if math.isfinite(v) and v > 0 else float(default)
    except (TypeError, ValueError):
        return float(default)
