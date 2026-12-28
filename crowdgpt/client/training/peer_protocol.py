"""Wire contract for optional asynchronous Crowd-v1.7 tasks (stdlib only).

The digest identifies the pinned task shared by trainer and verifier. It does
not authenticate a client or replace ticket checks or SPK3 verification.
"""
import hashlib
import json
import re

PROTOCOL = "spk3-peer-v1"
HEADER = "X-Client-Async-Peer"


def _uint(value, minimum=0):
    return type(value) is int and value >= minimum


def _check(ok):
    if not ok:
        raise ValueError("invalid or inconsistent async peer task")


def checkpoint_pins(weights):
    """Validate an immutable publication before the scheduler consumes a data chunk."""
    try:
        _check(weights["source"] == "huggingface" and weights["format"] == "bf16")
        _check(_uint(weights["step"]))
        _check(re.fullmatch("[0-9a-f]{40}", weights["revision"]))
        _check(isinstance(weights["repo"], str) and weights["repo"])
        pins = {}
        for role in ("model", "engram"):
            info = weights["files"][role]
            _check(re.fullmatch("[0-9a-f]{64}", info["sha256"]) and _uint(info["size"], 1))
            pins[role] = [info["sha256"], info["size"]]
        return pins
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("incomplete async checkpoint metadata") from exc


def recipe(md):
    """Fingerprint immutable inputs. Slot, ticket, deadline and URLs may vary."""
    try:
        weights, data, cc = md["weights"], md["datasetConfig"], md["crossCheck"]
        model = md["modelConfig"]
        _check(md["modelVersion"] == "v1.7" and md["weightFormat"] == "bf16")
        _check(model["architecture"] == "CrowdV17" and model["maxSeqLen"] == 4096)
        _check(_uint(md["globalStep"]) and _uint(md["currentRound"]) and _uint(md["createdAt"], 1))
        _check(isinstance(md["taskId"], str) and md["taskId"])
        pins = checkpoint_pins(weights)
        _check(weights["step"] == md["globalStep"])
        _check(isinstance(data["repoId"], str) and data["repoId"])
        _check(_uint(data["chunkIdx"]) and _uint(data["subChunkSize"], 1))
        _check(data["tokensPerSample"] == 4097 and data["tokenBytes"] == 2)
        _check(cc["enabled"] is True and cc["isSolo"] is False and cc["cohortSize"] == 2)
        _check(cc["controlCodec"] == "v17-fp32-1" and cc["targetDeltaCodec"] == "sparse")
        _check(cc["targetEngramCodec"] == "q4" and cc["targetSparseFrac"] == 0.0625)
        _check(cc["harmonizeMode"] == "strict")
        _check(cc["targetOptimizer"] in ("adamw_fp32", "adamw8bit"))
        _check(cc["targetAutocast"] in ("bf16", "fp32"))
        _check(cc["targetDeltaNetKernel"] in ("fla", "torch"))
        _check(cc["targetDeltaNetKernel"] != "fla" or cc["targetAutocast"] == "bf16")
        _check(_uint(cc["targetSeed"]) and _uint(cc["targetWarmupSteps"]) and cc["targetWarmupSteps"] <= 32)
        _check(type(cc["targetLr"]) in (float, int) and 0 < cc["targetLr"] <= 0.01)
        for key in ("targetBatchSize", "targetAccumSteps", "targetLocalSteps"):
            _check(_uint(cc[key], 1))
        fields = {k: md[k] for k in ("taskId", "globalStep", "currentRound", "createdAt",
                                     "modelVersion", "modelConfig", "weightFormat", "modelSize", "engramParams")}
        fields["weights"] = [weights["repo"], weights["revision"], pins]
        fields["datasetConfig"] = data
        fields["crossCheck"] = {k: v for k, v in cc.items() if k.startswith("target") or k == "controlCodec"}
        packed = json.dumps(fields, allow_nan=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(packed.encode("utf-8")).hexdigest()
    except (KeyError, AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid async peer recipe") from exc


def assignment(md, *, opted_in):
    """Legacy tasks do not carry the extension. Never silently demote an explicit assignment."""
    if "asyncPeer" not in md:
        return None
    tag = md["asyncPeer"]
    _check(opted_in and isinstance(tag, dict) and tag.get("protocol") == PROTOCOL)
    _check(tag.get("mode") in ("shadow", "apply") and tag.get("role") in ("trainer", "verifier"))
    _check(tag.get("recipe") == recipe(md))
    slot = 0 if tag["role"] == "trainer" else 1
    shard = md.get("shardConfig")
    _check(isinstance(shard, dict) and shard.get("slot") == slot and shard.get("total") == 2)
    _check(md["crossCheck"].get("cohortPosition") == slot)
    return {k: tag[k] for k in ("protocol", "mode", "role", "recipe")}


def check_execution(cc, body):
    """Reject partial work, OOM downscales and divergent training settings."""
    steps, accum = cc["targetLocalSteps"], cc["targetAccumSteps"]
    expected = {
        "crossCheckUsed": True, "actualSteps": steps, "actualSeed": cc["targetSeed"],
        "actualBatchSize": cc["targetBatchSize"], "accum": accum,
        "optimizerSteps": (steps + accum - 1) // accum,
        "actualOptimizer": cc["targetOptimizer"], "actualAutocast": cc["targetAutocast"],
        "actualDeltaNetKernel": cc["targetDeltaNetKernel"], "actualLr": cc["targetLr"],
        "actualWarmupSteps": cc["targetWarmupSteps"], "controlCodec": cc["controlCodec"],
    }
    for k, v in expected.items():
        if type(body.get(k)) is not type(v) or body[k] != v:
            raise ValueError(f"async peer execution mismatch: {k}")
