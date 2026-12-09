"""A small trunk with the attributes the paradigm code reads from SotaGPT. Needs torch."""
import torch
import torch.nn as nn

from crowdgpt.client.training.paradigms.solo import build_solo_heads, split_layers

DIM = 16
VOCAB = 32
LAYERS = 4


class _Block(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.lin(x))


class _FakeModel(nn.Module):
    """The slice of `SotaGPT` that `solo_step` touches."""

    def __init__(self, modules: int = 2, layers: int = LAYERS, tie: bool = False) -> None:
        super().__init__()
        self.main_device = torch.device("cpu")
        self.wte = nn.Embedding(VOCAB, DIM)
        self.blocks = nn.ModuleList([_Block(DIM) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(DIM)
        self.lm_head = nn.Linear(DIM, VOCAB, bias=False)
        if tie:
            self.lm_head.weight = self.wte.weight
        self.solo_splits = split_layers(layers, modules)
        self.solo_heads = build_solo_heads(DIM, VOCAB, len(self.solo_splits))
        torch.manual_seed(0)
        for p in self.parameters():
            if p.dim() > 1:
                with torch.no_grad():
                    p.mul_(0.3)

    def embed(self, idx, head_w=None):  # noqa: D401 - mirrors SotaGPT.embed
        return self.wte(idx)

    def run_blocks(self, x, start=0, stop=None, use_chunked=True, use_ckpt=True,
                   stream_dtype=None):
        stop = len(self.blocks) if stop is None else stop
        for i in range(max(0, start), stop):
            x = self.blocks[i](x)
        return x

    def head_weight(self, dtype=None):
        w = self.lm_head.weight
        return w if dtype is None else w.to(dtype)


def _batch(batch: int = 2, seq: int = 8):
    torch.manual_seed(1)
    x = torch.randint(0, VOCAB, (batch, seq))
    y = torch.randint(0, VOCAB, (batch, seq))
    return x, y
