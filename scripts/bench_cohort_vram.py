"""Compare CUDA training peaks offline in two fresh processes.

    python -m scripts.bench_cohort_vram v1.6 --budget 9
    python -m scripts.bench_cohort_vram v1.7 --budget 9

Use the same budget in GiB and an otherwise idle GPU. These are full-size
models with synthetic inputs. Allow enough system RAM for the offloaded
weights and Adam states. No task is requested and no updates are submitted.
"""
import argparse
import json
import math

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("v1.6", "v1.7"))
    parser.add_argument("--budget", type=float, required=True, help="placement budget in GiB")
    parser.add_argument("--accum", type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.version.hip:
        parser.error("this comparison needs an NVIDIA CUDA device")
    if args.accum < 1 or not math.isfinite(args.budget) or args.budget <= 0:
        parser.error("budget and accumulation must be positive")

    import client as c

    device = torch.device("cuda", 0)
    c.device_state.train_backend = "CUDA"
    c.device_state.train_device = device
    cap = c.vram_budget.install_hard_vram_cap(device)
    if cap is None or args.budget > cap:
        parser.error(f"choose a budget within the client CUDA limit ({cap} GiB)")
    c.device_state.memory_config["ram_gb"] = args.budget
    torch.manual_seed(7)
    v17 = args.version == "v1.7"
    bs, sl = 2, 4096 if v17 else c.config.MAX_SEQ_LEN
    estimate = c.batch_sizing.recommend_batch_size_v17 if v17 else c.batch_sizing.recommend_batch_size
    forced = c.placement._cohort_predegrade(bs, estimate(sl, force_mode="adamw32"))
    def emit(kind, message):
        print(message, flush=True)

    offload = c.offload_plan.decide("CUDA", device, "adamw32", bs, sl, 4, emit)
    c.kernel_select._select_attention(device, sl, c.accel._pick_autocast("CUDA"), emit)
    opts = dict(bs=bs, sl=sl, u8_override=False, act_bytes_override=4,
                force_head_cpu=forced, optim_offload=offload)
    if v17:
        model = c.crowd_v17.CrowdV17("CUDA", device, deltanet_kernel="torch", **opts)
    else:
        model = c.transformer.SotaGPT("CUDA", device, **opts)
    model.train()
    ob, oe = c.adamw._build_optimizers(model, lr=4e-4, force_mode="adamw32", force_lr=True)
    guard = c.guard._NonFiniteGuard()
    class FixedPlacement(c.degrade_ladder.DegradeLadder):
        def step_down(self, emit):
            return False

    ladder = FixedPlacement(model, allow_cpu_fallback=False)
    serial = getattr(model, "serial_cohort_rows", False)
    vocab = model.vocab_size if v17 else c.config.VOCAB_SIZE
    torch.cuda.reset_peak_memory_stats(device)
    # First update allocates optimiser state. The second runs with that state live.
    # Fail on OOM instead of changing placement halfway through the comparison.
    for window in range(2):
        for _ in range(args.accum):
            seq = torch.randint(vocab, (bs, sl + 1))
            c.trainstep._train_step(model, seq[:, :-1], seq[:, 1:], sl, False, None,
                                    1 / args.accum, False, ladder, emit)
        if not guard.step(model, ob, oe, emit) or guard.skipped:
            raise RuntimeError("non-finite gradient during comparison")
        torch.cuda.synchronize(device)
        print(json.dumps(dict(version=args.version, window=window + 1, batch=bs, context=sl,
                              serial=serial, lossChunk=ladder.loss_chunk, resident=model.gpu_layers,
                              offload=offload, budgetGiB=args.budget, capGiB=cap,
                              allocatedMiB=torch.cuda.max_memory_allocated(device) / 2**20,
                              reservedMiB=torch.cuda.max_memory_reserved(device) / 2**20)))


if __name__ == "__main__":
    main()
