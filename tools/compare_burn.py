#!/usr/bin/env python3
"""Compare crowdgpt-burn with client.py, number by number.

Both train on the same weights and tokens: the client through its own model,
loss, optimizers and update step (`_NonFiniteGuard.step`, as a round runs it),
Burn through ``crowdgpt-burn dump``. Losses, the first update's gradients and
the change in the weights must match. From Burn's weights, its SPK2 delta must
be the bytes crowd_sparse.py writes, and its delta files, sparse and dense,
the ones client.py submits.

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
import math
import os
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
        "lr": args.lr, "warmupSteps": args.warmup, "embShared": args.emb_shared,
        "sparseFrac": args.sparse_frac,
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

    # As a cohort round with a server-set lr: fp32 AdamW, the same lr for the engram.
    base, sparse = client._build_optimizers(model, lr=args.lr, force_mode="adamw32", force_lr=True)
    guard = client._NonFiniteGuard(warmup_steps=args.warmup, base_lr=args.lr, eng_lr=args.lr)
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
        client._rescale_partial_grads(model, args.accum, step % args.accum + 1)
        guard.step(model, base, sparse, None, step + 1, args.emb_shared)
        if guard.skipped:
            raise SystemExit(f"step {step}: the client skipped an update for non-finite gradients")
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


def compare_spk2(work: Path, tensors: list[tuple[str, int]], frac: float) -> list[str]:
    """Burn's SPK2 block against crowd_sparse.py's for the same delta, chunk by chunk.

    Chunks must be byte-equal, except where magnitudes tie at the cut: numpy's pick
    there depends on the CPU, Burn's is the lowest offsets, and such a chunk must be
    crowd_sparse.py's encoding of that pick. Returns the report, "FAIL" first on failure.
    """
    import crowd_sparse as cs

    base = sum(size for name, size in tensors if name != "engram")
    start, final = (np.memmap(work / name, "<f4", mode="r")[:base] for name in ("weights.f32", "burn_weights.f32"))
    writer = cs.SPK2Writer(base, frac, residual=np.zeros(base, np.float16))
    for offset in range(0, base, 1 << 24):
        writer.feed(final[offset:offset + (1 << 24)] - start[offset:offset + (1 << 24)])
    want, got = writer.finish(), (work / "burn_delta.spk2").read_bytes()
    cs.decode_spk2(got, base)  # the server's decoder takes it
    if got[:cs.SPK2_HEADER] != want[:cs.SPK2_HEADER]:
        return [f"FAIL spk2: header {got[:cs.SPK2_HEADER].hex()} instead of {want[:cs.SPK2_HEADER].hex()}"]

    chunk, chunks, _, m_full, m_last = np.frombuffer(got[4:cs.SPK2_HEADER], "<u4").astype(int)

    def values(raw: bytes, m: int) -> np.ndarray:
        dense = np.zeros(chunk, np.float32)
        codes = cs.unpack_2bit(raw[2 * m:2 * m + (m + 3) // 4], m)
        dense[np.frombuffer(raw[:2 * m], "<u2")] = cs.dequantise_2bit(codes, np.frombuffer(raw[-8:], "<f2"))
        return dense

    ties, wrong, moved, pos = 0, [], 0.0, cs.SPK2_HEADER
    for c in range(chunks):
        m = m_last if c == chunks - 1 else m_full
        end = pos + 2 * m + (m + 3) // 4 + 2 * cs.SPK2_LEVELS
        if got[pos:end] != want[pos:end]:
            d = (final[c * chunk:(c + 1) * chunk] - start[c * chunk:(c + 1) * chunk]) + np.float32(0)
            size = np.sort(np.abs(d))[::-1]
            lowest = np.sort(np.argsort(-np.abs(d), kind="stable")[:m])
            codes, centroids = cs.quantise_2bit(d[lowest])
            expected = lowest.astype("<u2").tobytes() + cs.pack_2bit(codes) + np.asarray(centroids, "<f2").tobytes()
            if m < d.size and size[m - 1] == size[m] and got[pos:end] == expected:
                ties += 1
                moved += float(np.sum((values(got[pos:end], m) - values(want[pos:end], m)) ** 2))
            else:
                wrong.append(c)
        pos = end
    norm = float(np.sum(cs.decode_spk2(want, base)[1].numpy().astype(np.float64) ** 2))
    verdict = "FAIL" if wrong or pos != len(got) else "ok"
    lines = [f"{verdict:4} spk2: {chunks - ties - len(wrong)}/{chunks} chunks equal to crowd_sparse.py's, "
             f"{ties} with a tie at the cut, {len(wrong)} wrong" + (f" (first {wrong[0]})" if wrong else "")]
    if ties:
        lines.append(f"       ties move {(moved / norm) ** 0.5:.2e} of the sent delta's norm")
    return lines


def submit_report(args, config, losses: list[float]) -> dict:
    """What a submission reports besides its delta, from the client's losses as a round computes it."""
    mean = sum(losses) / len(losses)
    std = max(0.0, sum(x * x for x in losses) / len(losses) - mean * mean) ** 0.5
    steps, updates = args.steps, -(-args.steps // args.accum)
    extra = {
        "paradigm": "backprop", "deltaSchema": "embproj1" if args.emb_shared < 1.0 else "plain", "dilocoInner": 0,
        "optimizerSteps": updates, "accum": args.accum, "crossCheckUsed": True, "actualSeed": None,
        "actualSteps": steps, "actualBatchSize": args.batch, "declaredBatchSize": args.batch, "oomDownscales": 0,
        "lastLoss": losses[-1], "lossStd": std, "lossSamples": len(losses),
    }
    return {"taskId": "compare-burn", "loss": mean, "localSteps": steps,
            "tokensProcessed": steps * args.batch * config["seq"], "extra": extra}


def unpack(content: bytes) -> tuple[dict, bytes]:
    """A delta file's header and what follows it."""
    length = int.from_bytes(content[:4], "little")
    return json.loads(content[4:4 + length]), content[4 + length:]


def compare_upload(client, args, config, work: Path, tensors: list[tuple[str, int]]) -> list[str]:
    """Burn's delta files against the ones client.py writes from Burn's weights, unpacked: the
    header's values, then the bytes after it."""
    import gzip
    import struct

    base = sum(size for name, size in tensors if name != "engram")
    start, final = (np.memmap(work / name, "<f4", mode="r") for name in ("weights.f32", "burn_weights.f32"))
    model = client.SotaGPT("CPU", torch.device("cpu"), gpu_layers=None, bs=args.batch, sl=config["seq"], u8_override=False)
    offset = 0
    with torch.no_grad():
        for _, p in server_params(client, model):
            p.copy_(torch.from_numpy(np.array(final[offset:offset + p.numel()])).view(p.shape))
            offset += p.numel()
    table = model.engram.table.weight if config["engramRows"] else None
    if table is not None:
        with torch.no_grad():
            table.copy_(torch.from_numpy(np.array(final[base:])).view(table.shape))

    def engram(codec: str):
        if table is None:
            return np.array([], dtype=np.uint32), np.array([], dtype=np.uint16)
        before = torch.from_numpy(np.array(start[base:])).view(table.shape)
        return client._engram_sparse_delta(table.data, before, codec=codec)
    # The SPK2 block is Burn's, checked against crowd_sparse.py on its own.
    block = (work / "burn_delta.spk2").read_bytes()
    _, chunks, _, m_full, m_last = struct.unpack("<IIIII", block[4:24])
    submit = config["submit"]

    def header(codec: str, base_meta: dict, rows: int, engram_codec: str) -> bytes:
        # As run_single_round_wrapper builds `pl`.
        pl = json.dumps({"taskId": submit["taskId"], "loss": submit["loss"], "localSteps": submit["localSteps"],
                         "tokensProcessed": submit["tokensProcessed"], "loraRank": 0, "isDelta": True,
                         "weightFormat": "bf16", "hasEngram": rows > 0, "engramSparseCount": rows,
                         "engramCodec": engram_codec, "deltaCodec": codec, **base_meta, **submit["extra"]}).encode()
        return struct.pack("<I", len(pl)) + pl

    lines = []
    # As crowdgpt-burn dump writes them: the sparse file with q4 engram rows, the dense one with bf16.
    for codec, engram_codec in (("sparse", "q4"), ("off", "bf16")):
        si, sv = engram(engram_codec)
        path = work / f"client_upload_{codec}.gz"
        if codec == "sparse":
            meta = {"baseCodec": "sparse", "baseBytes": len(block), "baseCount": m_full * (chunks - 1) + m_last}
            client._write_delta_file_sparse(path, header(codec, meta, len(si), engram_codec), block, (si, sv))
        else:
            client._write_delta_file(path, header(codec, {}, len(si), engram_codec), model,
                                     torch.from_numpy(np.array(start[:base])), (si, sv))
        (got_meta, got), (want_meta, want) = (unpack(gzip.decompress(file.read_bytes()))
                                              for file in (work / f"burn_upload_{codec}.gz", path))
        # Floats as read back by serde_json may be an ulp off.
        off = sorted(key for key in got_meta.keys() | want_meta.keys()
                     if key not in got_meta or key not in want_meta or not (
                         math.isclose(got_meta[key], want_meta[key], rel_tol=1e-12)
                         if isinstance(want_meta[key], float) else got_meta[key] == want_meta[key]))
        if off:
            lines.append(f"FAIL upload {codec}, engram {engram_codec}: header fields unlike client.py's: "
                         f"{', '.join(off)}")
        elif got != want:
            first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            lines.append(f"FAIL upload {codec}, engram {engram_codec}: unlike client.py's from byte {first:,} "
                         f"after the header ({len(got):,} against {len(want):,})")
        else:
            lines.append(f"ok   upload {codec}, engram {engram_codec}: header and the {len(got):,} bytes after it "
                         f"as client.py's; {len(si):,} engram rows")
    return lines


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
    parser.add_argument("--lr", type=float, default=None, help="as the server's targetLr [default: the client's]")
    parser.add_argument("--warmup", type=int, default=0, help="updates of linear lr warmup, as targetWarmupSteps")
    parser.add_argument("--emb-shared", type=float, default=None,
                        help="share of the embedding's common shift each update keeps [default: the client's]")
    parser.add_argument("--sparse-frac", type=float, default=None,
                        help="share of positions SPK2 sends, as targetSparseFrac [default: the client's]")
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
    args.lr = args.lr or client.DEFAULT_CLIENT_LR
    args.emb_shared = client._EMB_SHARED if args.emb_shared is None else args.emb_shared
    if args.sparse_frac is None:
        import crowd_sparse
        args.sparse_frac = crowd_sparse.SparseConfig().frac
    # The client always clips, so "off" is a limit no gradient reaches.
    os.environ["CROWDGPT_CLIENT_GRAD_CLIP"] = str(args.clip_norm or 1e30)
    full_layers = client.N_LAYERS
    config = configure(client, args)
    if config["seq"] > client.LOSS_CHUNK and config["seq"] % client.LOSS_CHUNK:
        # The client averages the chunks' means, Burn the tokens.
        parser.error(f"--seq above {client.LOSS_CHUNK} must be a multiple of it")

    with tempfile.TemporaryDirectory(dir=args.work_dir) as folder:
        work = Path(folder)
        tensors = train(client, args, config, work, full_layers)
        gc.collect()
        config["submit"] = submit_report(args, config, json.loads((work / "torch_losses.json").read_text()))
        (work / "config.json").write_text(json.dumps(config))
        command = [str(args.binary), "dump", str(work), "--device", args.device, *args.burn_args.split()]
        subprocess.run(command, check=True)
        errors = compare(work, tensors)
        spk2 = compare_spk2(work, tensors, args.sparse_frac) + compare_upload(client, args, config, work, tensors)
        losses = json.loads((work / "torch_losses.json").read_text())
        burn_losses = json.loads((work / "burn_losses.json").read_text())
    for i, (t, b) in enumerate(zip(losses, burn_losses)):
        print(f"step {i}: loss torch {t:.6f} burn {b:.6f}")
    passed = report(errors, TOLERANCE[args.preset], args.rows)
    print("\n".join(spk2))
    return 0 if passed and not any(line.startswith("FAIL") for line in spk2) else 1


if __name__ == "__main__":
    raise SystemExit(main())
