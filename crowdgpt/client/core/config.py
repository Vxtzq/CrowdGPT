"""Model hyperparameters, repository names and numeric tunables."""
import os

from crowdgpt.client.core import envvars


DEFAULT_SERVER ="https://server.crowdgpt.net"
DATASET_REPO_ID = "Vxtzq/CrowdGPT"
TOKENIZER_REPO = "Qwen/Qwen3-0.6B"
HF_MODEL_REPO_ID = "Vxtzq/Crowd-v1.6"
HF_DEFAULT_ENDPOINT = "https://huggingface.co"

def _parse_modeldata_endpoint(raw):
    """(origin, warning) for the value of CROWDGPT_MODELDATA_ENDPOINT. Only `http(s)://host[:port]` (a path of `/` at most,
    no userinfo, query or fragment) is used; anything else, `hf-mirror.com` without a scheme for one,
    gives the default and a warning. Unset or blank gives the default and no warning."""
    from urllib.parse import urlsplit
    text = (raw or "").strip()
    if not text: return HF_DEFAULT_ENDPOINT, None
    try:
        u = urlsplit(text); u.port                       # .port raises ValueError for a bad port
        ok = (u.scheme in ("http", "https") and bool(u.hostname) and u.path in ("", "/") and not u.query and not u.fragment
              and u.username is None and u.password is None and "?" not in text and "#" not in text)
    except ValueError: ok = False
    if not ok:
        return HF_DEFAULT_ENDPOINT, (f"CROWDGPT_MODELDATA_ENDPOINT={text[:80]!r} is not an origin like https://host[:port]: "
                                     f"ignored, weights and shards come from {HF_DEFAULT_ENDPOINT}")
    return f"{u.scheme}://{u.netloc}", None

# Where the weights and the token shards are fetched from (default: Hugging Face). Its own name, not Hugging
# Face's HF_ENDPOINT, so a mirror set for other tools never changes where the client downloads from;
# scripts/offline_round.py points it at localhost.
# An invalid value falls back to the default; MODELDATA_ENDPOINT_WARNING says why, and the client logs it at start-up
# (importing this module logs nothing).
MODELDATA_ENDPOINT, MODELDATA_ENDPOINT_WARNING = _parse_modeldata_endpoint(os.environ.get("CROWDGPT_MODELDATA_ENDPOINT"))
USE_HF_WEIGHTS = True
# Upload bodies go to requests as file objects, not bytes. A bytes body is sent in one write and the
# timeout then covers all of it, so a 64 MiB chunk with timeout=300 needed ~1.8 Mbit/s up or failed on
# every retry. A file object goes out in small blocks and the timeout only fires when nothing moves.
UPLOAD_CHUNK_BYTES = 64 * 1024 * 1024
MAX_DIRECT_UPLOAD_BYTES = 80 * 1024 * 1024
# How long a submit (init / chunk / finalize) waits out a transient server or
# proxy outage before the round is given up. Observed origin outages run
# 3-7 minutes (Cloudflare 502s); the old fixed counts gave up after ~20s.
SUBMIT_TRANSIENT_BUDGET_S = 900
MAX_CHUNK_RETRY = 4
# A finalize the proxy gives up on (Cloudflare answers 524 after 100 s) keeps running on the
# coordinator. A retry meanwhile gets 409 "Upload not open"; once the first call is done the
# server replays its result, or 404s if it kept none. How long to keep asking, and how often:
FINALIZE_PENDING_WAIT_S = 900
FINALIZE_PENDING_POLL_S = 30

MODEL_CONFIG = {
    "vocabSize": 151669, "dim": 1536, "nLayers": 24, "nHeads": 16, "nKvHeads": 4,
    "headDim": 96, "maxSeqLen": 2048, "mlpHidden": 2560, "weightTying": True,
}
VOCAB_SIZE = MODEL_CONFIG["vocabSize"]; DIM = MODEL_CONFIG["dim"]; N_LAYERS = MODEL_CONFIG["nLayers"]
N_HEADS = MODEL_CONFIG["nHeads"]; N_KV_HEADS = MODEL_CONFIG["nKvHeads"]; HEAD_DIM = MODEL_CONFIG["headDim"]
MAX_SEQ_LEN = MODEL_CONFIG["maxSeqLen"]; MLP_HIDDEN = MODEL_CONFIG["mlpHidden"]
ENG_NUM_BUCKETS = 227865

ENGRAM_ACTIVE = envvars.env_flag("CROWDGPT_ENGRAM", True)

LOSS_CHUNK = 256; UPLOAD_BUFFER_MIN = 25; ALLOWED_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
SAFETY_MARGIN_GB = 1.0; ALLOCATOR_RESERVE_GB = 0.5; MIN_HEADROOM_GB = 0.25
# Every estimate of what a model needs already includes ALLOCATOR_RESERVE_GB, so a budget must not take it
# off again. CUDA, ROCm and XPU cards keep this much more free, 0.75 GB in all with the reserve.
CARD_EXTRA_RESERVE_GB = 0.25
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
# Host-RAM guardrail (see _host_ram_footprint_bytes): the VRAM planner budgets only
# accelerator memory, so anything streamed, offloaded or CPU-fallback lands in system
# RAM. Keep this much available RAM untouched as reserve for the OS/GUI/allocator
# slack; CROWDGPT_HOST_RAM_RESERVE_GB overrides it, CROWDGPT_HOST_RAM_GUARD=0 disables
# the guard (legacy behavior).
HOST_RAM_RESERVE_GB = 2.0
RAM_CRITICAL_GB = 0.5   # with less free than this the activity monitor pauses at once, without waiting for more readings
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
