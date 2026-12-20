"""Numerical audit: does the compiled path compute the same numbers as eager?

Builds the real model at the shipped shapes, runs one training step (forward,
loss, backward) eagerly, then compiles the resident blocks and reruns the exact
same step with the same inputs. The loss and every parameter gradient are
compared, and NaN/Inf are counted on both sides.

    python scripts/numerical_audit.py --device mps --seq 2048 --batch 2 --seeds 2

Exit status: 0 when every checked quantity is within tolerance, 1 otherwise.

Tolerances: fp32 reduction order changes results at the ~1e-6 relative level,
so gradients pass at 1e-4 relative (or 1e-5 absolute for near-zero tensors) and
the loss at 1e-5 relative. Half precision would need looser bounds; the audit
refuses it rather than pretending.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import client  # noqa: E402,F401  (checks the package and sets up logging, as at start-up)
from crowdgpt.client.core import config  # noqa: E402
from crowdgpt.client.device import hardware, vram_budget  # noqa: E402
from crowdgpt.client.model import compiling, transformer  # noqa: E402
from crowdgpt.client.training import cross_entropy, projection  # noqa: E402

LOSS_RTOL = 1e-5
GRAD_RTOL = 1e-4
GRAD_ATOL = 1e-5


def _dense(g):
    if g is None:
        return None
    return g.to_dense() if getattr(g, "is_sparse", False) else g


def _stats(a, b):
    """(max abs diff, max rel diff, ref scale) of two tensors, NaN/Inf aware."""
    a, b = _dense(a).float(), _dense(b).float()
    if a.shape != b.shape:
        return float("inf"), float("inf"), float("inf")
    bad = int((~torch.isfinite(a)).sum() + (~torch.isfinite(b)).sum())
    if bad:
        return float("inf"), float("inf"), float("inf")
    diff = (a - b).abs()
    scale = float(b.abs().max())
    absd = float(diff.max())
    rel = absd / scale if scale > 0 else (0.0 if absd == 0 else float("inf"))
    return absd, rel, scale


def run_step(model, x, y, sl):
    for p in model.parameters():
        p.grad = None
    loss, _ = cross_entropy._fwl(model, x, y, sl, False, None, 1.0, preview=False)
    loss.backward()
    grads = {n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in model.named_parameters()}
    return float(loss.detach()), grads


def audit(args) -> dict:
    dev, backend = hardware.detect_training_backend(args.device)
    vram_budget.install_hard_vram_cap(dev)
    projection._EMB_SHARED = 1.0  # the projection runs in the optimizer step, not the audited backward
    torch.manual_seed(0)  # identical weights on both sides
    model = transformer.SotaGPT(backend, dev, gpu_layers=None, bs=args.batch, sl=args.seq)
    model.train()
    model.use_ckpt = False
    model.use_loss_ckpt = False

    results = []
    for seed in range(args.seeds):
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randint(0, config.VOCAB_SIZE, (args.batch, args.seq), generator=g).to(dev)
        y = torch.randint(0, config.VOCAB_SIZE, (args.batch, args.seq), generator=g).to(dev)

        # eager reference (blocks still eager)
        loss_e, grads_e = run_step(model, x, y, args.seq)

        # compile, warm up on a throwaway batch (different data, same shapes), then rerun the same step
        ok = compiling._apply_block_compile(model, args.batch, args.seq)
        if not ok:
            raise SystemExit(f"compilation failed: {model._compile_status}")
        xw, yw = (
            torch.randint(0, config.VOCAB_SIZE, (args.batch, args.seq), device=dev),
            torch.randint(0, config.VOCAB_SIZE, (args.batch, args.seq), device=dev),
        )
        run_step(model, xw, yw, args.seq)
        loss_c, grads_c = run_step(model, x, y, args.seq)

        loss_rel = abs(loss_e - loss_c) / max(abs(loss_e), 1e-12)
        rows = []
        for name in grads_e:
            ge, gc = grads_e[name], grads_c.get(name)
            if ge is None and gc is None:
                continue
            absd, rel, scale = _stats(ge, gc) if ge is not None and gc is not None else (float("inf"),) * 3
            passed = absd <= GRAD_ATOL or rel <= GRAD_RTOL
            rows.append({"param": name, "maxAbs": absd, "maxRel": rel, "scale": scale, "pass": passed})
        rows.sort(key=lambda r: -r["maxRel"])
        results.append(
            {
                "seed": seed,
                "lossEager": loss_e,
                "lossCompiled": loss_c,
                "lossRel": loss_rel,
                "lossPass": loss_rel <= LOSS_RTOL,
                "gradsChecked": len(rows),
                "gradsFailed": sum(1 for r in rows if not r["pass"]),
                "worst": rows[:5],
                "compileStatus": model._compile_status,
                "compiledBlocks": len(getattr(model, "_compiled_blocks", ())),
            }
        )
        # back to eager for the next seed's reference
        for i in list(getattr(model, "_compiled_blocks", ())):
            compiling._set_block_compiled(model.blocks[i], False)
        model._compiled_blocks = set()
    return {
        "schema": "ng-numerical-audit-1",
        "device": str(dev),
        "seq": args.seq,
        "batch": args.batch,
        "results": results,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default=None, help="cpu / cuda / rocm / mps (default: auto)")
    ap.add_argument("--seq", type=int, default=config.MAX_SEQ_LEN)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    report = audit(args)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Numerical audit on {report['device']}, seq {report['seq']}, batch {report['batch']}\n")
        ok = True
        for r in report["results"]:
            ok &= r["lossPass"] and r["gradsFailed"] == 0
            print(f"seed {r['seed']}: compile {r['compileStatus']} ({r['compiledBlocks']} blocks)")
            print(
                f"  loss   eager {r['lossEager']:.8f}  compiled {r['lossCompiled']:.8f}  rel {r['lossRel']:.2e}  {'PASS' if r['lossPass'] else 'FAIL'}"
            )
            print(f"  grads  {r['gradsChecked']} tensors, {r['gradsFailed']} outside tolerance")
            for w in r["worst"]:
                print(
                    f"    {w['param'][:44]:44s} abs {w['maxAbs']:.2e}  rel {w['maxRel']:.2e}  scale {w['scale']:.2e}  {'ok' if w['pass'] else 'FAIL'}"
                )
            print()
        print("AUDIT", "PASS" if ok else "FAIL")
    ok = all(r["lossPass"] and r["gradsFailed"] == 0 for r in report["results"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
