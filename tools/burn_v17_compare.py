"""Replay the local full_size_v17_checkpoint test in PyTorch and compare SPK3 updates."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
from burn_v17_reference import CrowdV17, production_config
from safetensors.torch import load_file

from crowdgpt.client.training import adamw, projection
from crowdgpt.client.transfer.spk2 import SPK2Writer


def reference(folder, positions, spk3):
    model = CrowdV17(
        "CPU", torch.device("cpu"), model_cfg=production_config(), gpu_layers=0, sl=positions, deltanet_kernel="torch"
    )
    model.train()
    model.use_ckpt = model.use_loss_ckpt = False

    def flat(name):
        data = load_file(folder / f"{name}_bf16.safetensors")
        return data["weights"] if "weights" in data else data["flat"]

    original = flat("model").reshape(-1)
    model.load_base_weights(original)
    model.engram.table.weight.data.copy_(flat("engram").view(-1, 512))
    ids = np.fromfile(folder / "slice.bin", dtype="<u2", count=positions + 1)
    tokens = torch.from_numpy(ids.astype(np.int64)).view(1, -1)
    loss, _, _ = model.forward_loss(tokens[:, :-1], tokens[:, 1:], loss_chunk=256)
    loss.backward()
    base, engram = adamw._build_optimizers(model, lr=4.0e-4, force_mode="adamw32", force_lr=True)
    mean = projection._wte_row_mean(model)
    torch.nn.utils.clip_grad_norm_([p for _, p in model.core_named_parameters()], 1.0)
    base.step()
    projection._wte_project_step(model, mean, 0.1)
    engram.step()
    del base, engram

    writer = SPK2Writer(spk3.COMPACT, 0.0625, residual=None)
    spans, controls = [], []
    start = 0
    for _, param in model.core_named_parameters():
        size = param.numel()
        delta = (param.detach().reshape(-1) - original[start : start + size].float()).numpy()
        if size <= 6144:
            spans.append((start, size))
            controls.append(delta)
        else:
            writer.feed(delta)
        start += size
    return model.last_next_token_ce.item(), spk3.pack(spans, controls, writer.finish())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path, help="Local CrowdGPT-Server checkout with SPK3")
    parser.add_argument("delta", type=Path, help="Local delta-*.gz in the fixture directory")
    args = parser.parse_args()
    sys.path.insert(0, str(args.server.resolve()))
    import krum_stream
    import spk3

    with gzip.open(args.delta, "rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(4), "little")))
        if (
            header["controlCodec"] != spk3.TAG
            or header["baseBytes"] != spk3.block_bytes()
            or header["taskId"] != "t"
            or header["actualBatchSize"] != 1
            or header["actualSteps"] != 1
            or not 2 <= header["tokensProcessed"] <= 4096
        ):
            raise ValueError("Expected the offline v1.7 checkpoint test delta")
        block = f.read(header["baseBytes"])
        count = header["engramSparseCount"]
        rows = np.frombuffer(f.read(4 * count), dtype="<u4")
        if (
            header["engramCodec"] != "q4"
            or len(np.unique(rows)) != count
            or (rows >= 683593).any()
            or len(f.read()) != count * 264
        ):
            raise ValueError("Invalid Q4 trailer")
    loss, expected = reference(args.delta.parent, header["tokensProcessed"], spk3)

    def decode(raw):
        _, controls, _ = spk3.unpack(raw, spk3.MODEL)
        indices, values = krum_stream._parse_sparse(raw, spk3.MODEL)
        if not torch.isfinite(values).all() or not (indices[1:] > indices[:-1]).all():
            raise ValueError("Invalid sparse update")
        return indices.numpy(), values.numpy(), controls

    x, a, ca = decode(block)
    y, b, cb = decode(expected)
    # Missing coordinates contribute zeros to the dot product, but keep both full norms.
    p = np.searchsorted(x, y)
    common = (p < len(x)) & (x[p.clip(max=len(x) - 1)] == y)
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    cosine = (a[p[common]] @ b[common]) / (norm_a * norm_b)
    print(
        json.dumps(
            dict(
                burn_loss=header["loss"],
                python_loss=loss,
                q4_rows=count,
                overlap=float(common.mean()),
                cosine=float(cosine),
                norm_ratio=float(norm_a / norm_b),
                control_rel_l2=float(np.linalg.norm(ca - cb) / np.linalg.norm(cb)),
            )
        )
    )


if __name__ == "__main__":
    main()
