#!/usr/bin/env python3
"""Compare crowdgpt-burn with client.py, number by number.

Both train on the same weights and tokens: the client through its own model,
loss and optimizers, Burn through ``crowdgpt-burn dump``. Losses, the first
update's gradients and the change in the weights must match.

    python tools/compare_burn.py
    python tools/compare_burn.py --preset real --layers 1 --seq 128
    python tools/compare_burn.py --preset real --layers 2 --seq 128 \\
        --model model.safetensors --engram engram.safetensors

The files of a real model take gigabytes; ``--work-dir`` picks where they go.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.bench_throughput import load_client_module  # noqa: E402

BINARY = REPO / "crowdgpt_burn" / "target" / "release" / "crowdgpt-burn"

# client.py's shape constants. `real` leaves them alone; `tiny` is ModelConfig::TINY.
SHAPES = {
    "real": {},
    "tiny": {"VOCAB_SIZE": 1000, "DIM": 64, "N_LAYERS": 2, "N_HEADS": 4, "N_KV_HEADS": 2,
             "HEAD_DIM": 16, "MLP_HIDDEN": 128, "MAX_SEQ_LEN": 130, "ENG_NUM_BUCKETS": 200},
}

# Relative error, as |burn - torch| / |torch| with L2 norms. A real vocabulary
# loses more digits: on the CPU, torch's log_softmax over it is off by up to 1e-4.
TOLERANCE = {
    "tiny": {"loss": 1e-6, "gradient": 1e-5, "weight change": 1e-3},
    "real": {"loss": 1e-5, "gradient": 1e-3, "weight change": 5e-3},
}


def configure(client, args) -> dict:
    """Give the client the preset's shapes; returns them as dump's config."""
    for name, value in SHAPES[args.preset].items():
        setattr(client, name, value)
    if args.layers:
        client.N_LAYERS = min(args.layers, client.N_LAYERS)
    client.ENGRAM_ACTIVE = not args.no_engram
    return {
        "vocabSize": client.VOCAB_SIZE, "dim": client.DIM, "nLayers": client.N_LAYERS,
        "nHeads": client.N_HEADS, "nKvHeads": client.N_KV_HEADS, "headDim": client.HEAD_DIM,
        "mlpHidden": client.MLP_HIDDEN, "maxSeqLen": client.MAX_SEQ_LEN,
        "engramRows": 0 if args.no_engram else client.ENG_NUM_BUCKETS,
        "batch": args.batch, "seq": args.seq or client.MAX_SEQ_LEN, "accum": args.accum, "clipNorm": args.clip_norm,
    }


def server_params(client, model) -> list[tuple[str, torch.nn.Parameter]]:
    """The base model's parameters in the server's order."""
    return [(n, p) for n, p in model.named_parameters() if client._is_server_param(n, {})]


def layout(client, model, config) -> list[tuple[str, int]]:
    """Name and size of each tensor in a flat file."""
    tensors = [(name, p.numel()) for name, p in server_params(client, model)]
    if config["engramRows"]:
        tensors.append(("engram", config["engramRows"] * config["dim"]))
    return tensors


def write(path: Path, tensors) -> None:
    with open(path, "wb") as out:
        for tensor in tensors:
            tensor.detach().float().reshape(-1).numpy().astype("<f4").tofile(out)


def checkpoint(client, args, full_layers: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The server's flat vectors, the base one cut to the layers in use."""
    flat = client._load_safetensors_flat(args.model, client.EXPECTED_MODEL_SIZE)
    head, tail = client.VOCAB_SIZE * client.DIM, 2 * client.DIM
    block = (flat.numel() - head - tail) // full_layers
    kept = head + client.N_LAYERS * block
    flat = torch.cat([flat[:kept], flat[-tail:]])
    if args.no_engram:
        return flat, None
    return flat, client._load_safetensors_flat(args.engram, client.EXPECTED_ENGRAM_SIZE)


def train(client, args, config, work: Path, full_layers: int) -> list[tuple[str, int]]:
    """The client's side of the comparison; writes its inputs and results."""
    torch.manual_seed(args.seed)
    model = client.SotaGPT("CPU", torch.device("cpu"), gpu_layers=None, bs=args.batch, sl=config["seq"], u8_override=False)
    model.train()
    params = server_params(client, model)
    table = model.engram.table.weight
    if args.model:
        flat, engram = checkpoint(client, args, full_layers)
        model.load_base_weights(flat)
        if engram is not None:
            table.data.copy_(engram.view(table.shape))
        # From the checkpoint itself, so the order Burn reads is the server's.
        write(work / "weights.f32", [flat] if engram is None else [flat, engram])
        del flat, engram
    else:
        write(work / "weights.f32", [p for _, p in params] + ([table] if config["engramRows"] else []))

    rng = np.random.default_rng(args.seed)
    shape = (args.steps, args.batch, config["seq"])
    tokens, targets = (rng.integers(0, client.VOCAB_SIZE, shape, dtype="<i8") for _ in range(2))
    tokens.tofile(work / "tokens.i64")
    targets.tofile(work / "targets.i64")
    (work / "config.json").write_text(json.dumps(config))

    base, sparse = client._build_optimizers(model, lr=1e-4)
    losses = []
    for step in range(args.steps):
        x, y = torch.from_numpy(tokens[step]), torch.from_numpy(targets[step])
        loss, _ = client._fwl(model, x, y, config["seq"], False, None, 1.0 / args.accum, False)
        loss.backward()
        losses.append(float(loss.detach()) * args.accum)
        if (step + 1) % args.accum and step + 1 < args.steps:
            continue
        if step < args.accum:
            grads = [p.grad for _, p in params]
            if config["engramRows"]:
                grads.append(table.grad.coalesce().to_dense())
            write(work / "torch_grads.f32", grads)
            del grads
        if args.clip_norm:
            client._clip_base_grads(model, args.clip_norm)
        for optimizer in (base, sparse):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    write(work / "torch_weights.f32", [p for _, p in params] + ([table] if config["engramRows"] else []))
    (work / "torch_losses.json").write_text(json.dumps(losses))
    return layout(client, model, config)


def relative_error(got: np.ndarray, want: np.ndarray) -> float:
    """L2, in chunks: a real embedding in float64 would take gigabytes."""
    error = scale = 0.0
    for i in range(0, want.size, 1 << 24):
        w = np.asarray(want[i:i + (1 << 24)], np.float64)
        error += float(np.sum((np.asarray(got[i:i + (1 << 24)], np.float64) - w) ** 2))
        scale += float(np.sum(w ** 2))
    return float(np.sqrt(error / scale)) if scale else (0.0 if error == 0.0 else float("inf"))


def compare(work: Path, tensors: list[tuple[str, int]]) -> dict[str, list[tuple[str, float]]]:
    def flat(name: str) -> np.ndarray:
        data = np.memmap(work / name, "<f4", mode="r")
        expected = sum(size for _, size in tensors)
        if data.size != expected:
            raise SystemExit(f"{name}: {data.size} values instead of {expected}")
        return data

    torch_losses, burn_losses = (json.loads((work / f"{side}_losses.json").read_text()) for side in ("torch", "burn"))
    if len(torch_losses) != len(burn_losses):
        raise SystemExit(f"{len(burn_losses)} Burn losses instead of {len(torch_losses)}")
    errors = {"loss": [(f"step {i}", abs(b - t) / abs(t)) for i, (b, t) in enumerate(zip(burn_losses, torch_losses))]}
    grads, weights = ([flat(f"{side}_{what}.f32") for side in ("burn", "torch")] for what in ("grads", "weights"))
    start = flat("weights.f32")
    errors["gradient"], errors["weight change"] = [], []
    offset = 0
    for name, size in tensors:
        part = slice(offset, offset + size)
        offset += size
        errors["gradient"].append((name, relative_error(grads[0][part], grads[1][part])))
        changes = [side[part] - start[part] for side in weights]
        errors["weight change"].append((name, relative_error(*changes)))
    return errors


def report(errors: dict[str, list[tuple[str, float]]], tolerances: dict[str, float], rows: int) -> bool:
    passed = True
    for what, entries in errors.items():
        tolerance = tolerances[what]
        # `not <=` rather than `>`, so a NaN fails.
        failed = [entry for entry in entries if not entry[1] <= tolerance]
        worst = sorted(entries, key=lambda entry: entry[1] if entry[1] == entry[1] else float("inf"), reverse=True)
        verdict = "FAIL" if failed else "ok"
        print(f"{verdict:4} {what}: {len(entries) - len(failed)}/{len(entries)} within {tolerance:g}")
        for name, error in worst[:rows]:
            print(f"       {error:.2e}  {name}")
        passed &= not failed
    return passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=sorted(SHAPES), default="tiny")
    parser.add_argument("--layers", type=int, default=None, help="keep only the first blocks")
    parser.add_argument("--seq", type=int, default=None, help="default: the preset's longest")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5, help="micro-steps")
    parser.add_argument("--accum", type=int, default=2, help="micro-steps per update")
    parser.add_argument("--clip-norm", type=float, default=1.0, help="0 turns clipping off")
    parser.add_argument("--no-engram", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", type=Path, default=None, help="base weights, as the client downloads them")
    parser.add_argument("--engram", type=Path, default=None, help="engram weights, as the client downloads them")
    parser.add_argument("--device", default="cpu", help="Burn's device; the client always runs on the CPU")
    parser.add_argument("--burn-args", default="", help="more options for `crowdgpt-burn dump`")
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--rows", type=int, default=3, help="worst tensors to print")
    args = parser.parse_args(argv)
    args.clip_norm = args.clip_norm or None
    if args.model and args.preset != "real":
        parser.error("--model needs --preset real")
    if args.model and not args.engram and not args.no_engram:
        parser.error("--model needs --engram or --no-engram")

    client = load_client_module()
    full_layers = client.N_LAYERS
    config = configure(client, args)
    if config["seq"] > client.LOSS_CHUNK and config["seq"] % client.LOSS_CHUNK:
        # The client averages the chunks' means, Burn the tokens.
        parser.error(f"--seq above {client.LOSS_CHUNK} must be a multiple of it")

    with tempfile.TemporaryDirectory(dir=args.work_dir) as folder:
        work = Path(folder)
        tensors = train(client, args, config, work, full_layers)
        gc.collect()
        command = [str(args.binary), "dump", str(work), "--device", args.device, *args.burn_args.split()]
        subprocess.run(command, check=True)
        errors = compare(work, tensors)
        losses = json.loads((work / "torch_losses.json").read_text())
        burn_losses = json.loads((work / "burn_losses.json").read_text())
    for i, (t, b) in enumerate(zip(losses, burn_losses)):
        print(f"step {i}: loss torch {t:.6f} burn {b:.6f}")
    return 0 if report(errors, TOLERANCE[args.preset], args.rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
