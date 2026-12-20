"""Engram memory: a hashed bigram embedding table added to the token embedding."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from crowdgpt.client.core import config


class EngramMemory(nn.Module):
    def __init__(self, bn, device, table_device=None):
        super().__init__()
        self.device = device
        self.table_device = torch.device(table_device or "cpu")
        rows = config.ENG_NUM_BUCKETS if config.ENGRAM_ACTIVE else 1
        self.table = nn.Embedding(rows, config.DIM, sparse=True).to(self.table_device)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        if self.table.num_embeddings <= 1:
            return torch.zeros(idx.shape[0], idx.shape[1], config.DIM, device=self.device, dtype=torch.float32)
        idx_dev = idx.detach().to(self.table.weight.device)
        px = torch.cat([torch.zeros_like(idx_dev[:, :1]), idx_dev[:, :-1]], dim=1)
        hi = (px * 1000003 + idx_dev) % config.ENG_NUM_BUCKETS
        uq, inv = torch.unique(hi.reshape(-1), return_inverse=True)
        cr = self.table(uq)
        # Same values as cr[inv], whose backward on the CPU adds from several threads in any order,
        # so a row hit three or more times came out different from run to run.
        out = F.embedding(inv, cr).view(idx.shape[0], idx.shape[1], config.DIM)
        return out.to(self.device)
