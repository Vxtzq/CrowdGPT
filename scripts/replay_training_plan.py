"""Offline arithmetic for the proposal at the pinned revision.

Use Python 3.11+ in a trusted checkout. Reads a subset of the v1.6 memory estimator
without importing the training app. No torch, device operations, model, file writes or network.
The illustrative 18.5 GiB ceiling is local to this fixture.
"""
import ast
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median
from runpy import run_path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3


def estimates():
    package = ROOT / "crowdgpt" / "client"
    config = SimpleNamespace(**run_path(str(package / "core" / "config.py")))
    path = package / "device" / "memory_estimate.py"
    helpers = {"_is_v17_cfg", "_bytes_per_block_params", "estimate_vram_bytes_for_spec",
               "estimate_vram_bytes", "_checkpoint_extra_bytes", "_can_disable_checkpoint"}
    classes = {"ModelSpec"}
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = [
        n for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in helpers)
        or (isinstance(n, ast.ClassDef) and n.name in classes)
    ]
    ns = {"config": config, "N_LAYERS": config.N_LAYERS, "dataclass": dataclass}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    assert (helpers | classes) <= ns.keys()
    return ns


def limit_gib(*, free, reserved=0, total=22.49, auto=19.5, current=21.49,
              user=None, pilot=18.5, reserve=1.5):
    """Before model load. Only count this process's allocator reservation once."""
    ceilings = [total, auto, current]
    ceilings.extend(x for x in (user, pilot) if x is not None)
    if not all(math.isfinite(x) and x > 0 for x in ceilings + [reserve]):
        return None
    if not all(math.isfinite(x) and 0 <= x <= total for x in (free, reserved)):
        return None
    target = min(*ceilings, min(total, free + reserved) - reserve)
    if target <= 0 or reserved > target:
        return None
    return math.floor(target * GIB) / GIB


def retained(ns, mode, cap, usable, *, eligible=True, prior_oom=False):
    """Illustrative profile only. None preserves stock, 0 checkpoints every block."""
    if (not eligible or mode not in ("bf16", "fp32") or cap is None
            or not all(math.isfinite(x) and x > 0 for x in (cap, usable))):
        return None
    if mode == "fp32" or prior_oom:
        return 0
    if min(cap, usable) < 18.0 or ns["_can_disable_checkpoint"](2, 2048, True, cap):
        return None
    layers = ns["N_LAYERS"]
    extra = ns["_checkpoint_extra_bytes"](2, 2048) / (layers - 1)
    spare = min(cap, usable) * GIB - ns["estimate_vram_bytes"](2, 2048, True)
    return max(0, min(layers - 3, math.floor(spare / (1.25 * extra))))


def check_policy():
    ns = estimates()
    base = ns["estimate_vram_bytes"](2, 2048, True)
    extra = ns["_checkpoint_extra_bytes"](2, 2048)
    threshold = (base + 1.25 * extra) / GIB
    print(f"Stock base {base/GIB:.6f} GiB, skip all block checkpoints above {threshold:.6f} GiB")
    assert ns["N_LAYERS"] == 24
    assert not ns["_can_disable_checkpoint"](2, 2048, True, 18.52)
    assert not ns["_can_disable_checkpoint"](2, 2048, True, threshold)
    assert ns["_can_disable_checkpoint"](2, 2048, True, 19.50)
    cap = limit_gib(free=21)
    assert cap == 18.5 and limit_gib(free=17) == 15.5
    assert limit_gib(free=16, reserved=1) == 15.5
    assert limit_gib(free=21, user=12) == 12
    assert limit_gib(free=21, current=11) == 11
    assert limit_gib(free=21, pilot=None) == 19.5
    assert limit_gib(free=1) is None
    assert limit_gib(free=4, reserved=13, user=12) is None
    assert limit_gib(free=float("nan")) is None
    assert retained(ns, "bf16", cap, 18.43) == 21
    assert retained(ns, "bf16", cap, 18.05) == 20
    assert retained(ns, "fp32", cap, 18.43) == 0
    assert retained(ns, "bf16", cap, 18.43, prior_oom=True) == 0
    assert retained(ns, "bf16", cap, 17.99) is None
    assert retained(ns, "bf16", cap, 18.43, eligible=False) is None
    assert retained(ns, "other", cap, 18.43) is None
    print("Illustrative cap and checkpoint boundaries pass")


def check_archive():
    data = json.loads((ROOT / "docs" / "training-evidence.json").read_text(encoding="utf-8"))
    setup = data["setup"]
    for r in data["attention_and_recovery"] + data["capped_examples"]:
        assert r["tokens"] == r["steps"] * setup["accum"] * setup["batch"] * setup["sequence"]
        print(r["precision"], r["attention"], round(r["tokens"] / r["train_s"]),
              "tok/s, OOM events", r["oom_events"])
        if "verified_allocator_limit_gib" in r:
            assert r["peak_reserved_gib"] <= r["verified_allocator_limit_gib"]
            assert r["oom_events"] == 0
    pairs = data["partial_checkpoint_pairs"]

    def rate(field):
        return sum(p["tokens"] for p in pairs) / sum(p["tokens"] / p[field] for p in pairs)

    old, new = rate("old_tps"), rate("new_tps")
    gap = max(abs(p["old_val"] - p["new_val"]) for p in pairs)
    print(f"Paired BF16 {old:.1f} -> {new:.1f} tok/s ({new/old-1:+.2%}), max loss gap {gap:.7f}")
    fault = data["injected_failure"]
    print("Relative L2 by recovery path", {k: round(v["relative_l2"], 6) for k, v in fault.items()})
    runs = data["single_pass_spk2"]["runs"]
    assert len({(r["bytes"], r["sha256"]) for r in runs}) == 1
    assert sorted((r["pair"], r["mode"]) for r in runs) == [
        (i, mode) for i in (1, 2, 3) for mode in ("no_buffer", "stock")]
    a, b = (median(r["seconds"] for r in runs if r["mode"] == mode)
            for mode in ("stock", "no_buffer"))
    print(f"SPK2 median {a:.2f} -> {b:.2f} s ({b/a-1:+.1%}), identical archived hashes")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that the checks execute.")
    check_policy()
    check_archive()
