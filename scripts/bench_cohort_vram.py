"""Compare CUDA or ROCm training peaks offline, using a fresh process per sweep candidate.

    python -m scripts.bench_cohort_vram v1.6 --budget 9
    python -m scripts.bench_cohort_vram v1.7 --budget 9
    python -m scripts.bench_cohort_vram v1.7 --budget 29 --batches 1,2,4,8
    python -m scripts.bench_cohort_vram v1.7 --budget 29 --precision bf16 --deltanet fla --checkpoint-dir ./step11 --tokens ./sample.bin

Use the same budget in GiB and an otherwise idle GPU. The budget guides
placement. The allocator cap is derived from the physical GPU and may be
higher. By default weights and inputs are synthetic. For v1.7 you can
provide a local BF16 snapshot and a flat little-endian uint16 file.
Compare memory and throughput after the warm-up window. The
objective is useful only for comparisons with the same model and seed.
Allow enough system RAM for the offloaded weights and Adam states.
No task is requested and no updates are submitted.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import torch


@torch.no_grad()
def _load_snapshot(model, directory):
    from crowdgpt.client.transfer.weights import _load_safetensors_flat

    count = sum(p.numel() for _, p in model.core_named_parameters())
    model.load_base_weights(_load_safetensors_flat(directory / "model_bf16.safetensors", count))
    table = model.engram.table.weight
    weights = _load_safetensors_flat(directory / "engram_bf16.safetensors", table.numel(), "engram")
    table.copy_(weights.view_as(table))


def _read_batches(path, batches, bs, sl):
    import numpy as np

    count = batches * bs * (sl + 1)
    if path.stat().st_size % 2:
        raise ValueError("incomplete uint16 token")
    tokens = np.fromfile(path, dtype="<u2", count=count)
    if tokens.size != count:
        raise ValueError(f"need {count} uint16 tokens, found {tokens.size}")
    return torch.from_numpy(tokens.astype(np.int64)).view(batches, bs, sl + 1)


def _run_sweep(args, batches):
    samples_per_update = args.batch * args.accum
    command = [sys.executable, "-m", "scripts.bench_cohort_vram", args.version]
    for name in ("budget", "windows", "precision", "optim", "deltanet", "checkpoint_dir", "tokens"):
        value = getattr(args, name)
        if value is not None:
            command.extend((f"--{name.replace('_', '-')}", str(value)))
    succeeded = 0
    for batch in batches:
        accum = samples_per_update // batch
        result = subprocess.run([*command, "--batch", str(batch), "--accum", str(accum)], check=False)
        print(json.dumps(dict(batch=batch, accum=accum, exitCode=result.returncode)), flush=True)
        succeeded += result.returncode == 0
    return 0 if succeeded else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("v1.6", "v1.7"))
    parser.add_argument("--budget", type=float, required=True, help="placement budget in GiB")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--batches", help="comma-separated micro-batch sizes, holding --batch * --accum fixed")
    parser.add_argument("--windows", type=int, default=2, help="first window warms up the optimiser")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--optim", choices=("adamw32", "adamw8bit"), default="adamw32")
    parser.add_argument("--deltanet", choices=("torch", "fla"), default="torch")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--tokens", type=Path)
    args = parser.parse_args()
    v17 = args.version == "v1.7"
    if not v17 and (args.checkpoint_dir or args.tokens or args.deltanet == "fla"):
        parser.error("local snapshots, uint16 tokens and FLA require v1.7")
    if args.deltanet == "fla" and args.precision != "bf16":
        parser.error("strict FLA requires --precision bf16")
    if not torch.cuda.is_available():
        parser.error("this comparison needs a CUDA or ROCm device")
    if args.windows < 2 or min(args.batch, args.accum) < 1 or not math.isfinite(args.budget) or args.budget <= 0:
        parser.error("use at least two windows and a positive budget, batch size and accumulation")
    if args.batches is not None:
        try:
            batches = list(dict.fromkeys(int(value) for value in args.batches.split(",")))
        except ValueError:
            parser.error("--batches requires a comma-separated list of integers")
        if any(size < 1 or args.batch * args.accum % size != 0 for size in batches):
            parser.error("each sweep batch size must be a positive divisor of --batch * --accum")
        return _run_sweep(args, batches)

    import client as c

    device = torch.device("cuda", 0)
    backend = "ROCM" if torch.version.hip else "CUDA"
    c.device_state.train_backend = backend
    c.device_state.train_device = device
    cap = c.vram_budget.install_hard_vram_cap(device)
    if cap is None or args.budget > cap:
        parser.error(f"choose a budget within the client limit ({cap} GiB)")
    c.device_state.memory_config["ram_gb"] = args.budget
    torch.manual_seed(7)
    bs, sl = args.batch, 4096 if v17 else c.config.MAX_SEQ_LEN
    batches = _read_batches(args.tokens, args.windows * args.accum, bs, sl) if args.tokens else None
    if args.deltanet == "fla" and not c.crowd_v17._v17_fla_compatible_for_device(device):
        parser.error("strict FLA unavailable on this device")
    estimate = c.batch_sizing.recommend_batch_size_v17 if v17 else c.batch_sizing.recommend_batch_size
    bf16 = args.precision == "bf16"
    if bf16 and not torch.cuda.is_bf16_supported():
        parser.error("this GPU does not support bf16")
    dtype = torch.bfloat16 if bf16 else None
    width = 2 if bf16 else 4
    u8 = args.optim == "adamw8bit"
    retries = 0

    def emit(kind, message):
        nonlocal retries
        if "OOM detected" in str(message):
            retries += 1
        print(message, flush=True)

    model_cfg = {"architecture": "CrowdV17"} if v17 else None
    offload = c.offload_plan.decide(backend, device, args.optim, bs, sl, width, emit, model_cfg=model_cfg)
    forced = c.placement._cohort_predegrade(bs, estimate(sl, force_mode=args.optim, offload=offload))
    attention = c.kernel_select._select_attention(device, sl, (bf16, dtype), emit)
    opts = dict(bs=bs, sl=sl, u8_override=u8, act_bytes_override=width,
                force_head_cpu=forced, optim_offload=offload)
    if v17:
        model = c.crowd_v17.CrowdV17(backend, device, deltanet_kernel=args.deltanet, **opts)
        if args.deltanet == "fla" and not any(
                isinstance(m, c.crowd_v17._v17_GatedDeltaNetAttention) and m.deltanet_kernel == "fla"
                for m in model.modules()):
            parser.error("no fused DeltaNet layers configured")
        if args.checkpoint_dir:
            _load_snapshot(model, args.checkpoint_dir)
    else:
        model = c.transformer.SotaGPT(backend, device, **opts)
    model.train()
    ob, oe = c.adamw._build_optimizers(model, lr=4e-4, force_mode=args.optim, force_lr=True)
    if u8 and not any("8bit" in type(opt).__name__ for opt in ob.opts):
        parser.error("AdamW8bit was requested but unavailable")
    guard = c.guard._NonFiniteGuard()
    class FixedPlacement(c.degrade_ladder.DegradeLadder):
        def step_down(self, emit):
            return False

    ladder = FixedPlacement(model, allow_cpu_fallback=False)
    serial = getattr(model, "serial_cohort_rows", False)
    vocab = model.vocab_size if v17 else c.config.VOCAB_SIZE
    torch.cuda.synchronize(device)
    # First update allocates optimiser state. The second runs with that state live.
    # Allow checkpoint retries but never change placement halfway through a run.
    for window in range(args.windows):
        prefix = []
        retries = 0
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        objective = 0.0
        ce_values = []
        for i in range(args.accum):
            seq = (batches[window * args.accum + i] if batches is not None
                   else torch.randint(vocab, (bs, sl + 1)))
            loss, _ = c.trainstep._train_step(model, seq[:, :-1], seq[:, 1:], sl, bf16, dtype,
                                              1 / args.accum, False, ladder, emit, window=prefix)
            scaled, ce = c.trainstep._step_metrics(model, loss)
            objective += scaled
            if ce is not None:
                ce_values.append(ce)
            del loss
        if not guard.step(model, ob, oe, emit) or guard.skipped:
            raise RuntimeError("non-finite gradient during comparison")
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        print(json.dumps(dict(version=args.version, window=window + 1, batch=bs, context=sl,
                              backend=backend, precision=args.precision, optim=args.optim,
                              deltanet=args.deltanet if v17 else None, oomRetries=retries,
                              accum=args.accum, seconds=elapsed,
                              nextTokenCE=sum(ce_values) / len(ce_values) if ce_values else None,
                              attention=attention, objective=objective, warmup=window == 0,
                              tokensPerSecond=bs * sl * args.accum / elapsed,
                              checkpointedBlocks=getattr(model, "ckpt_blocks", None),
                              lossCheckpoint=model.use_loss_ckpt,
                              serial=serial, lossChunk=ladder.loss_chunk, resident=model.gpu_layers,
                              offload=offload, budgetGiB=args.budget, capGiB=cap,
                              allocatedMiB=torch.cuda.max_memory_allocated(device) / 2**20,
                              reservedMiB=torch.cuda.max_memory_reserved(device) / 2**20)))


if __name__ == "__main__":
    raise SystemExit(main())
