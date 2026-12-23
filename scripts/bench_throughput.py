#!/usr/bin/env python3
"""One throughput metric for every efficiency change.

Tokens per GPU per day and round wall-clock are the numbers N2.1 (ROCm
tuning) and N2.3 (delta codec) have to report, otherwise a win in one place
looks like a loss in another. This benchmark drives the production training
step (``client.py``'s ``_fwl``) and prints the same JSON on CUDA, ROCm and CPU.

    python scripts/bench_throughput.py --device cpu --seq 32 --layers 2 --steps 1
    python scripts/bench_throughput.py --device rocm --steps 50

``--preset real`` uses the shipped model configuration (658M base + 350M
engram). ``--seq``/``--batch``/``--layers`` shrink the work for a local smoke
test; a shrunk run says nothing about tokens/GPU/day. ``--overheads``
additionally measures the checkpointing cost that N2.5 asks about.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
import sys

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def load_client_module(repo_root: str | Path = REPO) -> object:
    """Import ``client.py`` once.

    Deliberately local: this tool must stay mergeable without the evaluator
    work, and it is the only thing it needs from the rest of the tree.
    """

    import importlib.util

    path = Path(repo_root) / "client.py"
    if not path.is_file():
        raise SystemExit(f"client.py not found at {path}")
    name = "crowdgpt_client_for_bench"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


# The shipped configuration. `--seq`, `--batch` and `--layers` override it for
# quick local runs; a trimmed run is a smoke test, not a throughput number.
PRESETS = {"real": {"seq": 2048, "batch": 1}}


def _sync(device: torch.device) -> None:
    # MPS queues work asynchronously too: without this, Apple-silicon timings
    # stop the clock before the GPU has finished and overstate tokens/s.
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def set_vram_budget(client, backend: str, vram: str | None) -> float:
    """The memory budget the placement planner sees, in GB.

    The client detects it at startup (`_do_backend_setup`), and it decides how many
    blocks stay on the device and whether activations and the loss head are
    checkpointed. None keeps the client's built-in default (12 GB), which is what
    this bench always used; "auto" detects it as the client does (CROWDGPT_VRAM_GB
    still caps it); a number sets it.
    """
    if vram is None:
        return float(client.device_state.memory_config["ram_gb"])
    if str(vram).strip().lower() == "auto":
        client.device_state.train_backend = backend
        client.vram_budget.auto_detect_vram_budget()
        client.device_state.memory_config["auto_gb"] = client.device_state.memory_config["ram_gb"]
        client.vram_budget.apply_vram_override(0.0)
        return float(client.device_state.memory_config["ram_gb"])
    try:
        gb = float(vram)
    except ValueError:
        gb = 0.0
    if not gb > 0:
        raise SystemExit(f"--vram must be 'auto' or a size in GB, got {vram!r}")
    client.device_state.memory_config["ram_gb"] = gb
    return gb


def build(
    preset: str,
    seq: int | None,
    batch: int | None,
    layers: int | None,
    device: str | None = None,
    vram: str | None = None,
) -> tuple[object, torch.device, str, dict]:
    client = load_client_module(REPO)
    cfg = dict(PRESETS[preset])
    dev, backend = client.hardware.detect_training_backend(device)
    budget = set_vram_budget(client, backend, vram)
    sl = seq or cfg["seq"]
    bs = batch or cfg["batch"]
    autocast = client.accel._pick_autocast(backend)
    attention = client.kernel_select._select_attention(dev, sl, autocast)
    model = client.transformer.SotaGPT(backend, dev, gpu_layers=None, bs=bs, sl=sl, u8_override=False)
    trimmed = 0
    if layers and layers < len(model.blocks):
        trimmed = len(model.blocks) - layers
        model.blocks = model.blocks[:layers]
    model.train()
    # Same call as client.model_build._build_model: compilation is always on.
    client.compiling._apply_block_compile(model, bs, sl, autocast)
    report = client.kernel_select._ATTN_REPORT.get(client.kernel_select._attn_key(dev), {})
    return (
        model,
        dev,
        backend,
        {
            "seq": sl,
            "batch": bs,
            "preset": preset,
            "layers": len(model.blocks),
            "trimmedLayers": trimmed,
            "attention": attention,
            "attentionPolicy": report.get("policy"),
            "attentionTried": report.get("tried"),
            "compile": getattr(model, "_compile_status", "off"),
            "compiledBlocks": len(getattr(model, "_compiled_blocks", ())),
            "vramBudgetGb": budget,
            "gpuLayers": model.gpu_layers,
            "headOnGpu": bool(model.head_on_gpu),
            "lossCheckpointing": bool(getattr(model, "use_loss_ckpt", True)),
        },
    )


def default_accum(bs: int, sl: int) -> int:
    """Micro-steps per optimizer step, as the client picks it outside a cohort (a cohort's
    coordinator sends ``targetAccumSteps``): 131072 tokens per optimizer step."""
    return max(1, round(131072 / (bs * sl)))


def micro_step(
    model, client, sl: int, bs: int, autocast: tuple[bool, torch.dtype], loss_chunk: int, accum: int
) -> float:
    """One micro-step as the client runs it: host batches, loss scaled by 1/accum, gradients
    accumulated, no optimizer step."""
    x = torch.randint(0, client.config.VOCAB_SIZE, (bs, sl))
    y = torch.randint(0, client.config.VOCAB_SIZE, (bs, sl))
    enabled, dtype = autocast
    loss, _ = client.cross_entropy._fwl(model, x, y, sl, enabled, dtype, 1.0 / accum, False, loss_chunk)
    loss.backward()
    return loss.item() * accum


def window_end(model, client, dev, ob, oe, guard) -> float:
    """The client's once-per-window update (clip, finite check, both optimizers); seconds."""
    _sync(dev)
    start = time.perf_counter()
    guard.step(model, ob, oe)
    ob.zero_grad(set_to_none=True)
    oe.zero_grad(set_to_none=True)
    _sync(dev)
    return time.perf_counter() - start


def run(
    model, client, dev, backend, sl: int, bs: int, steps: int, warmup: int, loss_chunk: int, accum: int = 1
) -> dict:
    """Throughput of the client's training loop.

    The client steps the optimizer once per ``accum`` micro-steps. Timing a whole window would
    take minutes, so the micro-steps and one window end are timed apart and each micro-step is
    charged 1/accum of the window end.
    """
    autocast = client.accel._pick_autocast(backend)
    ob, oe = client.adamw._build_optimizers(model, 1e-4)
    guard = client.guard._NonFiniteGuard()
    ob.zero_grad(set_to_none=True)
    oe.zero_grad(set_to_none=True)
    if warmup:
        for _ in range(warmup):
            micro_step(model, client, sl, bs, autocast, loss_chunk, accum)
        window_end(model, client, dev, ob, oe, guard)  # allocates the Adam state
    _sync(dev)
    start = time.perf_counter()
    losses = [micro_step(model, client, sl, bs, autocast, loss_chunk, accum) for _ in range(steps)]
    _sync(dev)
    micro = (time.perf_counter() - start) / steps
    end = window_end(model, client, dev, ob, oe, guard)
    per_step = micro + end / accum
    seconds = per_step * steps
    tokens = steps * bs * sl
    peak = None
    if dev.type in ("cuda", "xpu"):
        peak = round(torch.cuda.max_memory_reserved(dev) / 1024**3, 2)
    return {
        "steps": steps,
        "batch": bs,
        "seq": sl,
        "accum": accum,
        "microStepSeconds": round(micro, 6),
        "windowEndSeconds": round(end, 6),
        "seconds": round(seconds, 4),
        "tokens": tokens,
        "tokensPerSecond": round(tokens / seconds, 2),
        "tokensPerGpuDay": int(tokens / seconds * 86400),
        "peakReservedGb": peak,
        "firstLoss": round(losses[0], 6),
        "lastLoss": round(losses[-1], 6),
        "autocast": {"enabled": autocast[0], "dtype": str(autocast[1])},
        "lossChunk": loss_chunk,
    }


def parse_compare_attn(client, spec: str) -> list[str]:
    kernels = [k.strip() for k in spec.split(",") if k.strip()]
    unknown = [k for k in kernels if k not in client.kernels._ATTN_KERNELS]
    if unknown:
        raise SystemExit(
            f"--compare-attn: unknown kernel(s) {', '.join(unknown)}; "
            f"known: {', '.join(sorted(client.kernels._ATTN_KERNELS))}"
        )
    if len(kernels) < 2:
        raise SystemExit("--compare-attn needs at least two kernels, e.g. sdpa,sdpa_chunkbwd")
    return kernels


def use_attention(client, model, kernel: str) -> None:
    """Make the forward run ``kernel``: set it for the device the blocks' tensors live on."""
    dev = next(model.blocks[0].parameters()).device
    client.kernel_select._ATTN_CHOICE[client.kernel_select._attn_key(dev)] = kernel
    torch._dynamo.reset()  # compiled blocks baked in the old kernel; retrace on next call


def summarize_compare(runs: dict[str, list[float]], baseline: str) -> dict:
    """Median and spread (max - min) per arm; the change against ``baseline`` counts only
    when it is at least three times the larger of the two spreads."""
    out = {name: {"median": float(np.median(v)), "spread": float(max(v) - min(v))} for name, v in runs.items()}
    base = out[baseline]
    for name, s in out.items():
        if name == baseline:
            continue
        diff = s["median"] - base["median"]
        s["deltaPct"] = round(100 * diff / base["median"], 2)
        s["conclusive"] = abs(diff) >= 3 * max(s["spread"], base["spread"])
    return out


def compare_attention(
    model,
    client,
    dev,
    backend,
    sl: int,
    bs: int,
    kernels: list[str],
    *,
    rounds: int,
    steps: int,
    warmup: int,
    loss_chunk: int,
    accum: int = 1,
) -> dict:
    """Time each kernel ``rounds`` times, interleaved (A B A B), in one process.

    Each arm records which kernels the forward actually called; an arm that ran
    anything else is an error, not a result.
    """
    runs = {k: [] for k in kernels}
    seen = {k: set() for k in kernels}
    real = dict(client.kernels._ATTN_KERNELS)

    def tap(name, fn, calls):
        def wrapped(*a, **k):
            calls.add(name)
            return fn(*a, **k)

        return wrapped

    try:
        for _ in range(rounds):
            for kernel in kernels:
                calls = set()
                for name, fn in real.items():
                    client.kernels._ATTN_KERNELS[name] = tap(name, fn, calls)
                use_attention(client, model, kernel)
                res = run(model, client, dev, backend, sl, bs, steps, warmup, loss_chunk, accum=accum)
                if calls != {kernel}:
                    raise RuntimeError(f"--compare-attn: the {kernel} arm ran {sorted(calls) or 'no kernel'}")
                runs[kernel].append(res["tokensPerSecond"])
                seen[kernel] |= calls
    finally:
        client.kernels._ATTN_KERNELS.update(real)
        torch._dynamo.reset()
    return {
        "rounds": rounds,
        "steps": steps,
        "warmup": warmup,
        "runs": runs,
        "kernelsSeen": {k: sorted(v) for k, v in seen.items()},
        "summary": summarize_compare(runs, baseline=kernels[0]),
    }


def format_compare(cmp: dict) -> str:
    lines = [f"{'kernel':16}{'runs (tok/s)':>26}{'median':>10}{'spread':>9}  vs first"]
    for name, s in cmp["summary"].items():
        runs = ", ".join(f"{t:.1f}" for t in cmp["runs"][name])
        verdict = (
            ""
            if "deltaPct" not in s
            else f"{s['deltaPct']:+.1f}%  {'conclusive' if s['conclusive'] else 'inconclusive (within 3x the noise)'}"
        )
        lines.append(f"{name:16}{runs:>26}{s['median']:10.1f}{s['spread']:9.1f}  {verdict}")
    return "\n".join(lines)


PROFILE_PHASES = (
    ("embed.fwd", "token + engram embedding, forward"),
    ("blocks.fwd", "transformer blocks, forward"),
    ("head.fwd", "final norm, vocab projection and cross-entropy, forward (incl. the fused head's gradients)"),
    ("head.bwd", "loss, vocab projection and final norm, backward"),
    ("blocks.bwd", "transformer blocks, backward (incl. activation-checkpoint recompute)"),
    ("embed.bwd", "embedding + engram, backward"),
    ("optim.base", "AdamW step on the dense weights"),
    ("optim.engram", "engram optimizer step"),
    ("zero_grad", "clearing gradients"),
)


def timed_splitk_backward(client, dev, sink: dict):
    """``_SplitKLinear.backward`` with the input- and weight-gradient halves timed apart."""

    def backward(ctx, g):
        x, w = ctx.saved_tensors
        _sync(dev)
        t0 = time.perf_counter()
        gx = client.head_projection._splitk_grad_x(g, w) if ctx.needs_input_grad[0] else None
        _sync(dev)
        t1 = time.perf_counter()
        gw = g.reshape(-1, g.shape[-1]).t() @ x.reshape(-1, x.shape[-1]) if ctx.needs_input_grad[1] else None
        _sync(dev)
        t2 = time.perf_counter()
        sink["head.bwd.gradInput"] += t1 - t0
        sink["head.bwd.gradWeight"] += t2 - t1
        sink["calls"] += 1
        return gx, gw

    return backward


def profile(model, client, dev, backend, sl: int, bs: int, steps: int, loss_chunk: int) -> dict:
    """Where one training step's wall-clock goes, phase by phase.

    The device is synchronised at every phase boundary so each phase is charged
    for its own GPU work. That removes overlap between phases, so the phases add
    up to a little more than an unprofiled step: compare shares, not totals.
    On MPS the vocab projection's backward is split further into the input
    gradient (the split-K path) and the weight gradient.
    The fused head (used when loss checkpointing is on) computes those gradients
    in forward, so they land in head.fwd and there is no split to report.
    """
    autocast = client.accel._pick_autocast(backend)
    ob, oe = client.adamw._build_optimizers(model, 1e-4)
    acc = {name: 0.0 for name, _ in PROFILE_PHASES}
    head_split = {"head.bwd.gradInput": 0.0, "head.bwd.gradWeight": 0.0, "calls": 0}
    clock = {"t": 0.0}

    def mark(name):
        _sync(dev)
        now = time.perf_counter()
        acc[name] += now - clock["t"]
        clock["t"] = now

    orig_embed, orig_run_blocks = model.embed, model.run_blocks

    def embed(*a, **kw):
        out = orig_embed(*a, **kw)
        mark("embed.fwd")
        if out.requires_grad:
            out.register_hook(lambda g: mark("blocks.bwd"))
        return out

    def run_blocks(*a, **kw):
        out = orig_run_blocks(*a, **kw)
        mark("blocks.fwd")
        if out.requires_grad:
            out.register_hook(lambda g: mark("head.bwd"))
        return out

    split_cls = client.head_projection._SplitKLinear
    orig_backward = split_cls.backward
    timed_backward = timed_splitk_backward(client, dev, head_split)

    model.embed, model.run_blocks = embed, run_blocks
    split_cls.backward = staticmethod(timed_backward)
    try:
        for i in range(steps + 1):  # the first step is a warm-up and is not counted
            if i == 1:
                for k in acc:
                    acc[k] = 0.0
                for k in ("head.bwd.gradInput", "head.bwd.gradWeight"):
                    head_split[k] = 0.0
                head_split["calls"] = 0
            x = torch.randint(0, client.config.VOCAB_SIZE, (bs, sl), device=dev)
            y = torch.randint(0, client.config.VOCAB_SIZE, (bs, sl), device=dev)
            _sync(dev)
            clock["t"] = time.perf_counter()
            loss, _ = client.cross_entropy._fwl(model, x, y, sl, autocast[0], autocast[1], 1.0, False, loss_chunk)
            mark("head.fwd")
            loss.backward()
            mark("embed.bwd")
            ob.step()
            mark("optim.base")
            oe.step()
            mark("optim.engram")
            ob.zero_grad(set_to_none=True)
            oe.zero_grad(set_to_none=True)
            mark("zero_grad")
    finally:
        split_cls.backward = orig_backward
        del model.embed, model.run_blocks  # back to the class methods

    total = sum(acc.values()) or 1e-9
    phases = {
        name: {"msPerStep": round(1000 * acc[name] / steps, 2), "pct": round(100 * acc[name] / total, 1), "what": what}
        for name, what in PROFILE_PHASES
    }
    out = {
        "steps": steps,
        "msPerStepProfiled": round(1000 * total / steps, 2),
        "phases": phases,
        "note": "device synchronised at every boundary; shares are meaningful, totals run slightly high",
    }
    if head_split["calls"]:
        out["headBackwardSplit"] = {
            k: round(1000 * head_split[k] / steps, 2) for k in ("head.bwd.gradInput", "head.bwd.gradWeight")
        }
        out["headBackwardSplit"]["unit"] = "ms per step"
    return out


def format_profile(prof: dict) -> str:
    lines = [f"Profile ({prof['steps']} steps, {prof['msPerStepProfiled']:.0f} ms/step with syncs)"]
    for name, row in prof["phases"].items():
        bar = "#" * int(round(row["pct"] / 2))
        lines.append(f"  {name:<13} {row['msPerStep']:>9.1f} ms {row['pct']:>5.1f}%  {bar}")
    split = prof.get("headBackwardSplit")
    if split:
        lines.append(
            f"  head.bwd split: input grad (split-K) {split['head.bwd.gradInput']:.1f} ms, "
            f"weight grad {split['head.bwd.gradWeight']:.1f} ms"
        )
    return "\n".join(lines)


def overheads(model, client, dev, backend, sl: int, bs: int, steps: int, loss_chunk: int, accum: int = 1) -> dict:
    """N2.5: what checkpointing and streamed blocks cost per step."""

    original = bool(getattr(model, "use_ckpt", True))
    out: dict[str, object] = {}
    for label, flag in (("withCheckpointing", True), ("withoutCheckpointing", False)):
        model.use_ckpt = flag
        out[label] = run(model, client, dev, backend, sl, bs, steps, 0, loss_chunk, accum=accum)["tokensPerSecond"]
    model.use_ckpt = original
    if out["withoutCheckpointing"]:
        # Positive means checkpointing costs throughput (the expected sign).
        out["checkpointingCostPct"] = round(
            100.0 * (out["withoutCheckpointing"] - out["withCheckpointing"]) / out["withoutCheckpointing"], 1
        )
    return out


def project(throughput: dict, *, round_steps: int, round_seq: int, devices: int = 1) -> dict:
    seconds_per_round = round_steps * round_seq / throughput["tokensPerSecond"]
    return {
        "roundSteps": round_steps,
        "roundSeq": round_seq,
        "devices": devices,
        "roundHours": round(seconds_per_round / 3600, 2),
        "tokensPerGpuDay": throughput["tokensPerGpuDay"],
        "tokensPerDayAtThisSize": int(throughput["tokensPerSecond"] * 86400 * devices),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None, help="cpu / cuda / rocm (default: auto)")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="real")
    parser.add_argument(
        "--steps", type=int, default=None, help="timed steps (default 10; 3 per arm with --compare-attn)"
    )
    parser.add_argument(
        "--warmup", type=int, default=None, help="untimed steps first (default 2; 1 per arm with --compare-attn)"
    )
    parser.add_argument("--seq", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--loss-chunk", type=int, default=None)
    parser.add_argument(
        "--accum",
        type=int,
        default=None,
        help="micro-steps per optimizer step (default: the client's, 131072 tokens; "
        "a cohort's coordinator may set another)",
    )
    parser.add_argument("--layers", type=int, default=None, help="trim blocks after build (smoke tests only)")
    parser.add_argument("--overheads", action="store_true", help="also measure checkpointing cost")
    parser.add_argument(
        "--attn",
        default=None,
        help="attention policy: auto / fastest / legacy / sdpa / sdpa_expanded / chunked (sets CROWDGPT_ATTN)",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="also break a step into phases (embed / blocks / head / optimizer); "
        'table on stderr, numbers under "profile" in the JSON',
    )
    parser.add_argument(
        "--vram",
        default=None,
        metavar="auto|GB",
        help="memory budget for placement and checkpointing: 'auto' detects it like the "
        "client, a number sets it (default: the client's built-in 12 GB)",
    )
    parser.add_argument(
        "--no-ckpt", action="store_true", help="force activation checkpointing off (only if the model fits)"
    )
    parser.add_argument(
        "--compare-attn",
        default=None,
        metavar="K1,K2[,...]",
        help="A/B attention kernels in one process: build once, then interleave the arms "
        "(--rounds times each) and check each arm ran its kernel; the first is the baseline",
    )
    parser.add_argument("--rounds", type=int, default=2, help="runs per arm with --compare-attn")
    parser.add_argument("--round-steps", type=int, default=500)
    parser.add_argument("--round-seq", type=int, default=2048)
    parser.add_argument("--devices", type=int, default=1, help="fleet size for the round projection")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    import os

    if args.attn:
        os.environ["CROWDGPT_ATTN"] = args.attn
    client = load_client_module(REPO)
    kernels = parse_compare_attn(client, args.compare_attn) if args.compare_attn else None
    steps = args.steps if args.steps is not None else (3 if kernels else 10)
    warmup = args.warmup if args.warmup is not None else (1 if kernels else 2)

    model, dev, backend, cfg = build(args.preset, args.seq, args.batch, args.layers, args.device, args.vram)
    loss_chunk = args.loss_chunk or client.config.LOSS_CHUNK
    if args.no_ckpt:
        model.use_ckpt = False
        model.use_loss_ckpt = False
    cfg["checkpointing"] = bool(getattr(model, "use_ckpt", True))
    accum = args.accum if args.accum is not None else default_accum(cfg["batch"], cfg["seq"])
    if accum < 1:
        raise SystemExit("--accum must be >= 1")
    if kernels:
        cmp = compare_attention(
            model,
            client,
            dev,
            backend,
            cfg["seq"],
            cfg["batch"],
            kernels,
            rounds=args.rounds,
            steps=steps,
            warmup=warmup,
            loss_chunk=loss_chunk,
            accum=accum,
        )
        print(format_compare(cmp), file=sys.stderr)
        text = json.dumps(
            {
                "schema": "ng-throughput-compare-1",
                "device": str(dev),
                "backend": backend,
                "torch": torch.__version__,
                "config": cfg,
                "compare": cmp,
            },
            indent=2,
            sort_keys=True,
        )
        print(text)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        return 0
    throughput = run(model, client, dev, backend, cfg["seq"], cfg["batch"], steps, warmup, loss_chunk, accum=accum)
    result = {
        "schema": "ng-throughput-1",
        "device": str(dev),
        "backend": backend,
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "cuda": getattr(torch.version, "cuda", None),
        "config": cfg,
        "params": int(sum(p.numel() for p in model.parameters())),
        "throughput": throughput,
        "projection": project(throughput, round_steps=args.round_steps, round_seq=args.round_seq, devices=args.devices),
    }
    if args.overheads:
        result["overheads"] = overheads(model, client, dev, backend, cfg["seq"], cfg["batch"], steps, loss_chunk, accum)
    if args.profile:
        result["profile"] = profile(model, client, dev, backend, cfg["seq"], cfg["batch"], steps, loss_chunk)
        print(format_profile(result["profile"]), file=sys.stderr)
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    if not math.isfinite(throughput["tokensPerSecond"]) or throughput["tokensPerSecond"] <= 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
