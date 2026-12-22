"""Compare CUDA or ROCm training peaks offline in two fresh processes.

    python -m scripts.bench_cohort_vram v1.6 --budget 9
    python -m scripts.bench_cohort_vram v1.7 --budget 9

Use the same budget in GiB and an otherwise idle GPU. The budget guides
placement. The allocator cap is derived from the physical GPU and may be
higher. These are full-size, randomly initialised models with synthetic
inputs. Compare memory and throughput after the warm-up window. The
objective is useful only for comparisons with the same model and seed.
Allow enough system RAM for the offloaded weights and Adam states.
No task is requested and no updates are submitted.
"""
import argparse
import json
import math
import time

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("v1.6", "v1.7"))
    parser.add_argument("--budget", type=float, required=True, help="placement budget in GiB")
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--windows", type=int, default=2, help="first window warms up the optimiser")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--optim", choices=("adamw32", "adamw8bit"), default="adamw32")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("this comparison needs a CUDA or ROCm device")
    if args.windows < 2 or args.accum < 1 or not math.isfinite(args.budget) or args.budget <= 0:
        parser.error("use at least two windows and a positive budget and accumulation")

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
    v17 = args.version == "v1.7"
    bs, sl = 2, 4096 if v17 else c.config.MAX_SEQ_LEN
    estimate = c.batch_sizing.recommend_batch_size_v17 if v17 else c.batch_sizing.recommend_batch_size
    bf16 = args.precision == "bf16"
    if bf16 and not torch.cuda.is_bf16_supported():
        parser.error("this GPU does not support bf16")
    dtype = torch.bfloat16 if bf16 else None
    width = 2 if bf16 else 4
    u8 = args.optim == "adamw8bit"
    forced = c.placement._cohort_predegrade(bs, estimate(sl, force_mode=args.optim))
    def emit(kind, message):
        print(message, flush=True)

    offload = c.offload_plan.decide(backend, device, args.optim, bs, sl, width, emit)
    attention = c.kernel_select._select_attention(device, sl, (bf16, dtype), emit)
    opts = dict(bs=bs, sl=sl, u8_override=u8, act_bytes_override=width,
                force_head_cpu=forced, optim_offload=offload)
    if v17:
        model = c.crowd_v17.CrowdV17(backend, device, deltanet_kernel="torch", **opts)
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
    # Fail on OOM instead of changing placement halfway through the comparison.
    for window in range(args.windows):
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        objective = 0.0
        for _ in range(args.accum):
            seq = torch.randint(vocab, (bs, sl + 1))
            loss, _ = c.trainstep._train_step(model, seq[:, :-1], seq[:, 1:], sl, bf16, dtype,
                                              1 / args.accum, False, ladder, emit)
            objective += float(loss.detach())
            del loss
        if not guard.step(model, ob, oe, emit) or guard.skipped:
            raise RuntimeError("non-finite gradient during comparison")
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        print(json.dumps(dict(version=args.version, window=window + 1, batch=bs, context=sl,
                              backend=backend, precision=args.precision, optim=args.optim,
                              attention=attention, objective=objective, warmup=window == 0,
                              tokensPerSecond=bs * sl * args.accum / elapsed,
                              checkpointedBlocks=getattr(model, "ckpt_blocks", None),
                              lossCheckpoint=model.use_loss_ckpt,
                              serial=serial, lossChunk=ladder.loss_chunk, resident=model.gpu_layers,
                              offload=offload, budgetGiB=args.budget, capGiB=cap,
                              allocatedMiB=torch.cuda.max_memory_allocated(device) / 2**20,
                              reservedMiB=torch.cuda.max_memory_reserved(device) / 2**20)))


if __name__ == "__main__":
    main()
