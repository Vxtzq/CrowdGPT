"""Write test cases from CrowdGPT's Python v1.7 Gated DeltaNet implementation.

Use the output with crowdgpt-burn v17-check. Optional shard comparison stores
only SHA-256 digests of the 301 pairs of input and label batches.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from crowdgpt.client.core import launcher

launcher.bind(dict(CLIENT_FILE=root / "client.py", _DOCTOR_ONLY=True, CLIENT_VERSION="4.41"))
from crowdgpt.client.model.crowd_v17 import CrowdV17, _v17_GatedDeltaNetAttention


def case(batch, length, heads, width):
    dim = heads * width
    layer = _v17_GatedDeltaNetAttention(
        dict(dim=dim, nHeads=heads, headDim=width, deltanetChunkSize=64), deltanet_kernel="torch"
    )
    x = torch.randn(batch, length, dim, requires_grad=True)
    y = layer(x)
    probe = torch.randn_like(y) / y.numel() ** 0.5
    (probe * y).sum().backward()
    params = dict(layer.named_parameters(), input=x)

    def flat(t):
        return t.detach().flatten().tolist()

    return dict(
        shape=[batch, length, dim, heads, width],
        output=flat(y),
        probe=flat(probe),
        parameters={k: flat(v) for k, v in params.items()},
        gradients={k: flat(v.grad) for k, v in params.items()},
    )


def production_config():
    return dict(
        modelVersion="v1.7",
        architecture="CrowdV17",
        vocabSize=65536,
        dim=1536,
        numEntryLayers=6,
        numCoreLayers=8,
        numExitLayers=6,
        numLoops=2,
        maxLoops=3,
        nHeads=16,
        nKvHeads=4,
        headDim=96,
        maxSeqLen=4096,
        mlpHidden=4352,
        engramBuckets=683593,
        engramDim=512,
        engramLayer=2,
        effectiveLayers=28,
        ropeTheta=50000.0,
        rmsNormEps=1.0e-6,
        qkNorm=True,
        weightTying=True,
        useLoopFilm=True,
        useValueResidual=True,
        useDeltanet=True,
        deltanetFullEvery=4,
        deltanetChunkSize=64,
        mtpWeight=0.2,
        zLossWeight=0.0001,
    )


def layout():
    cfg = production_config()
    with torch.device("meta"):
        model = CrowdV17("CPU", torch.device("meta"), model_cfg=cfg, gpu_layers=0, sl=64)
    sizes = [p.numel() for _, p in model.core_named_parameters()]
    assert len(sizes) == 285 and sum(sizes) == 661_049_233
    return sizes


def data_batches(path):
    ids = np.fromfile(path, dtype="<u2")
    n = len(ids) // 4097
    if n < 602:
        raise ValueError("the slice must contain at least 602 windows")
    order = np.random.RandomState([378696, 0]).permutation(n)[:602]
    rows = ids[: n * 4097].reshape(n, 4097)[order].reshape(301, 2, 4097)
    return [[hashlib.sha256(a.tobytes()).hexdigest() for a in (b[:, :-1], b[:, 1:])] for b in rows]


def small_model():
    # Keep the physical depth and shared core of the real model. Reduce
    # widths and vocabulary so this is also a CPU reference test.
    cfg = dict(
        modelVersion="v1.7",
        architecture="CrowdV17",
        vocabSize=128,
        dim=32,
        numEntryLayers=6,
        numCoreLayers=8,
        numExitLayers=6,
        numLoops=2,
        maxLoops=3,
        nHeads=4,
        nKvHeads=2,
        headDim=8,
        maxSeqLen=64,
        mlpHidden=64,
        ropeTheta=50000.0,
        engramBuckets=128,
        engramDim=16,
        engramLayer=2,
        effectiveLayers=28,
        qkNorm=True,
        useLoopFilm=True,
        useValueResidual=True,
        useDeltanet=True,
        deltanetFullEvery=4,
        deltanetChunkSize=64,
        mtpWeight=0.2,
        zLossWeight=0.0001,
        rmsNormEps=1.0e-6,
    )
    m = CrowdV17("CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, sl=64, deltanet_kernel="torch")
    m.train()
    m.use_ckpt = m.use_loss_ckpt = False
    with torch.no_grad():
        # Exercise nonzero gates, repeated embeddings and FiLM on both loops.
        m.engram.gate.fill_(-0.21)
        for name, p in m.named_parameters():
            if "loop_film" in name or "loop_emb" in name:
                p.normal_(0, 0.04)
            if "embed_tokens" in name:
                p.normal_(0, 0.1)
    tokens = torch.randint(0, 128, (2, 18))
    tokens[:, 3:6] = 7
    loss, hidden, _ = m.forward_loss(tokens[:, :-1], tokens[:, 1:], loss_chunk=32)
    loss.backward()
    params = dict(m.named_parameters())
    assert len(params) == 286

    def flat(a):
        return a.detach().to_dense().flatten().tolist()

    result = dict(
        cfg=cfg,
        tokens=tokens.tolist(),
        loss=float(loss.detach()),
        hidden=flat(hidden),
        parameters={k: flat(v) for k, v in params.items()},
        gradients={k: flat(v.grad) for k, v in params.items()},
    )
    from crowdgpt.client.training import adamw, projection

    before = {k: v.detach().clone() for k, v in params.items()}
    lr = 4.0e-4
    base, engram = adamw._build_optimizers(m, lr=lr, force_mode="adamw32", force_lr=True)
    mean = projection._wte_row_mean(m)
    assert mean is not None
    torch.nn.utils.clip_grad_norm_([p for _, p in m.core_named_parameters()], 1.0)
    base.step()
    projection._wte_project_step(m, mean, 0.1)
    engram.step()
    result.update(lr=lr, deltas={k: flat(v.detach() - before[k]) for k, v in params.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shard", type=Path)
    args = parser.parse_args()
    torch.manual_seed(1731)
    torch.set_num_threads(3)
    cases = [case(1, n, 2, 16) for n in (1, 7, 31, 63, 64, 65, 129, 257, 4096)]
    cases += [case(2, 67, 2, 16), case(1, 129, 2, 96)]
    out = dict(cases=cases, lengths=layout(), model=small_model())
    if args.shard:
        out["shard"] = data_batches(args.shard)
    args.output.write_text(json.dumps(out, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
