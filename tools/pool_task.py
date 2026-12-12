#!/usr/bin/env python3
"""Write the task a pool of crowdgpt-burn clients would get, as a file.

The coordinator's ``_activate_pool`` and ``_build_task_payload`` (CrowdGPT-Server)
with its default settings, for clients that declare what crowdgpt-burn declares:
fp32, no AdamW8bit, the server's learning rate and warmup, the sparse codec and q4
engram rows.
The weights are the newest checkpoint on Hugging Face; the text is a chunk of the
dataset picked at random, as the coordinator's shuffled order would.

    python -m tools.pool_task --vram-gb 22.31 --out task.json

``--vram-gb`` is what the client reports as X-Client-Vram-Gb: the "Placement
budget" that ``crowdgpt-burn bench --preset tiny`` prints on the machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
import sys
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.bench_throughput import load_client_module  # noqa: E402

API = "https://huggingface.co/api"

# The coordinator's defaults.
BASE_STEPS = 500
BATCH_SIZE = 2
ACCUM_STEPS = 8
TARGET_LR = 1e-4
# Granted when every member sends X-Client-Target-Warmup.
WARMUP_STEPS = 10
SPARSE_FRAC = 0.0625
SUB_CHUNK_MB = 10
ROUND = 1
ROUND_HOURS = 4.0


def target_steps(vram_gb: float) -> int:
    """The step count of a pool whose smallest member reports ``vram_gb``.

    A client without a finished task has no measured throughput, so no throughput cap
    applies; the round cap does not either, the round having just started.
    """
    scaled = int(BASE_STEPS * max(0.25, vram_gb / 8.0))
    return max(max(1, BASE_STEPS // 5), min(BASE_STEPS * 5, scaled))


def cohort_seed(pool_id: str) -> int:
    digest = hashlib.sha256(f"crowdgpt_cohort:{pool_id}".encode()).hexdigest()
    return int(digest[:8], 16) % (2**31)


def pages(url: str, params: dict | None = None):
    """Every entry of a paginated Hugging Face listing."""
    while url:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        yield from response.json()
        url, params = response.links.get("next", {}).get("url"), None


def checkpoint(repo: str) -> tuple[str, int]:
    """The newest commit the coordinator made to upload weights, and its step."""
    for commit in pages(f"{API}/models/{repo}/commits/main"):
        found = re.fullmatch(r"Update step (\d+) round \d+", commit.get("title", "").strip())
        if found:
            return commit["id"], int(found.group(1))
    raise SystemExit(f"no weight upload in the history of {repo}")


def weights(repo: str, revision: str, step: int) -> dict:
    listing = pages(f"{API}/models/{repo}/tree/{revision}", {"recursive": "true"})
    tree = {e["path"]: e for e in listing}
    files = {}
    for role, name in (("model", "model_bf16.safetensors"), ("engram", "engram_bf16.safetensors")):
        lfs = tree[name]["lfs"]
        files[role] = {
            "path": name,
            "url": f"https://huggingface.co/{repo}/resolve/{revision}/{name}",
            "size": int(lfs["size"]),
            "dtype": "bf16",
            "layout": "flat",
            "tensorKey": "weights",
            "sha256": lfs["oid"].lower(),
        }
    return {"source": "huggingface", "repo": repo, "revision": revision, "step": step,
            "format": "bf16", "files": files}


def chunks(repo: str) -> list[int]:
    """The dataset's chunk indices, as the coordinator reconciles them with the files."""
    names = (e["path"] for e in pages(f"{API}/datasets/{repo}/tree/main/chunks"))
    found = (re.fullmatch(r"chunks/chunk_(\d+)\.bin", n) for n in names)
    return sorted(int(m.group(1)) for m in found if m)


def task(client, vram_gb: float) -> dict:
    pool_id = f"p{int(time.time() * 1000)}_{secrets.token_hex(3)}"
    revision, step = checkpoint(client.HF_MODEL_REPO_ID)
    available = chunks(client.DATASET_REPO_ID)
    return {
        "taskId": f"round_{ROUND}_{pool_id}",
        "globalStep": step,
        "currentRound": ROUND,
        "createdAt": int(time.time() * 1000),
        "modelSize": client.EXPECTED_MODEL_SIZE,
        "engramParams": client.EXPECTED_ENGRAM_SIZE,
        "modelConfig": client.MODEL_CONFIG,
        "weightFormat": "bf16",
        "datasetConfig": {
            "repoId": client.DATASET_REPO_ID,
            "chunkIdx": secrets.choice(available),
            "totalChunks": len(available),
            "subChunkSize": SUB_CHUNK_MB * 1024 * 1024,
            "epoch": 0,
            "tokensPerSample": client.MAX_SEQ_LEN + 1,
            "tokenBytes": 4,
        },
        "shardConfig": {"shardId": pool_id, "slot": 0, "total": 2},
        "roundConfig": {"maxHours": ROUND_HOURS, "targetDurationHours": ROUND_HOURS},
        "crossCheck": {
            "enabled": True,
            "cohortSize": 2,
            "cohortPosition": 0,
            "targetSeed": cohort_seed(pool_id),
            "targetLocalSteps": target_steps(vram_gb),
            "targetBatchSize": BATCH_SIZE,
            "targetAccumSteps": ACCUM_STEPS,
            "targetAutocast": "fp32",
            "targetOptimizer": "adamw_fp32",
            "targetLr": TARGET_LR,
            "targetWarmupSteps": WARMUP_STEPS,
            "targetDeltaCodec": "sparse",
            "targetSparseFrac": SPARSE_FRAC,
            "targetEngramCodec": "q4",
            "harmonizeMode": "strict",
        },
        "weights": weights(client.HF_MODEL_REPO_ID, revision, step),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--vram-gb", type=float, required=True,
                        help="the client's X-Client-Vram-Gb (its Placement budget)")
    parser.add_argument("--out", type=Path, required=True, help="where to write the task")
    args = parser.parse_args(argv)

    made = task(load_client_module(), args.vram_gb)
    args.out.write_text(json.dumps(made, indent=2) + "\n")
    cross, data = made["crossCheck"], made["datasetConfig"]
    print(f"{args.out}: {made['taskId']}, {cross['targetLocalSteps']} steps, "
          f"seed {cross['targetSeed']}, chunk {data['chunkIdx']} of {data['totalChunks']}, "
          f"weights {made['weights']['revision'][:12]} (step {made['globalStep']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
