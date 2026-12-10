"""A small model in the server's flat-vector layout, and helpers to read a delta back. Needs torch."""
import contextlib
import io
import sys

import torch
import torch.nn as nn

DIM, VOCAB, LAYERS = 16, 32, 4


DEV = torch.device("cpu")


@contextlib.contextmanager
def _quiet():
    """Import/heavy calls must not touch the real stdio (the dashboard closes it)."""
    out, err = io.StringIO(), io.StringIO()
    saved = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = out, err
    try:
        yield
    finally:
        sys.stdout, sys.stderr = saved


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(DIM, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.lin(x))


class _Fake(nn.Module):
    """Only the slice of SotaGPT the delta writers and the paradigms touch."""

    def __init__(self) -> None:
        super().__init__()
        self.main_device = DEV
        self.accel_device = DEV
        self.wte = nn.Embedding(VOCAB, DIM)
        self.blocks = nn.ModuleList([_Block() for _ in range(LAYERS)])
        self.ln_f = nn.LayerNorm(DIM)
        self.lm_head = nn.Linear(DIM, VOCAB, bias=False)
        self.lm_head.weight = self.wte.weight

    def embed(self, idx, head_w=None):
        return self.wte(idx)

    def run_blocks(self, x, start=0, stop=None, use_chunked=True, use_ckpt=True, stream_dtype=None):
        stop = LAYERS if stop is None else stop
        for i in range(max(0, int(start)), stop):
            x = self.blocks[i](x)
        return x

    def head_weight(self, dtype=None):
        return self.lm_head.weight


def _server_vector(model) -> torch.Tensor:
    """The base-model flat vector, exactly as the server would hold it."""
    return torch.cat([p.detach().reshape(-1).float()
                      for n, p in model.named_parameters()
                      if not n.startswith("engram.")])


def _write(model, ref) -> bytes:
    sink = io.BytesIO()

    class _Gz:
        def write(self, mv):
            sink.write(bytes(mv))

    with _quiet():
        import client as C
    C.dense_delta._write_base_delta_bf16(_Gz(), model, ref)
    return sink.getvalue()


def _decode(blob: bytes) -> torch.Tensor:
    import numpy as np

    a = np.frombuffer(blob, dtype=np.int16).copy()
    return torch.from_numpy(a).view(torch.bfloat16).float()
