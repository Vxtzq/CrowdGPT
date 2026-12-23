"""The SwiGLU feed-forward layer."""

import torch.nn.functional as F
from torch import nn

from crowdgpt.client.core import config
from crowdgpt.client.model import swiglu_metal


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(config.DIM, config.MLP_HIDDEN, bias=False)
        self.w2 = nn.Linear(config.DIM, config.MLP_HIDDEN, bias=False)
        self.w3 = nn.Linear(config.MLP_HIDDEN, config.DIM, bias=False)

    def forward(self, x):
        if swiglu_metal.can_use(x, self.w3):
            return swiglu_metal.forward(self.w1(x), self.w2(x), self.w3.weight)
        return self.w3(F.silu(self.w1(x)) * self.w2(x))
