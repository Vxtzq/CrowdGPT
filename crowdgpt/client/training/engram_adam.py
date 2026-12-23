"""Sparse Adam for the engram table, with state only for the rows it has touched."""

import numpy as np
import torch

from crowdgpt.client.core import errors
from crowdgpt.client.model import kernels


class _EngramAdam:
    """Adam for the sparse engram table, with state only for the rows it has touched.

    torch.optim.SparseAdam allocates two dense float32 tensors the size of the table on its
    first step (`exp_avg`, `exp_avg_sq`): 2 x 1.4 GB for 227,865 x 1536. A task touches
    about 10% of the rows, and the optimizer is rebuilt for every task, so that is 2.8 GB
    of resident memory per task for the 280 MB of state any row will ever read.

    The update and the step counter are the same as SparseAdam's; the moments are kept in a
    compact (rows_seen, dim) buffer plus a row -> slot array, so the footprint follows the
    work instead of the size of the n-gram vocabulary. Rows never touched have m = v = 0,
    and Adam on a zero gradient leaves the parameter unchanged, so storing only touched
    rows is exact, not an approximation.
    """

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr, self.betas, self.eps = float(lr), betas, float(eps)
        self.t = 0
        self.n = 0
        self.slot_of_row = None
        self.m = None
        self.v = None

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            if set_to_none or p.grad is None:
                p.grad = None
            elif p.grad.is_sparse:
                p.grad._values().zero_()
            else:
                p.grad.zero_()

    def _ensure_capacity(self, need, dim, device, max_rows=None):
        limit = int(max_rows) if max_rows is not None else None
        if self.m is None:
            cap = max(need, 1024)
            if limit is not None:
                cap = min(limit, cap)
            self.m = torch.zeros((cap, dim), dtype=torch.float32, device=device)
            self.v = torch.zeros((cap, dim), dtype=torch.float32, device=device)
            return
        if need <= self.m.shape[0]:
            return
        cap = max(need, int(self.m.shape[0]) * 2)
        if limit is not None:
            cap = min(limit, cap)
        m = torch.zeros((cap, dim), dtype=torch.float32, device=device)
        v = torch.zeros((cap, dim), dtype=torch.float32, device=device)
        m[: self.n] = self.m[: self.n]
        v[: self.n] = self.v[: self.n]
        self.m, self.v = m, v

    @staticmethod
    def _sqrt_(t):
        """In-place square root, right to the last bit on every processor (see _ram_adamw)."""
        if t.device.type != "cpu":
            return t.sqrt_()
        a = t.numpy()
        np.sqrt(a, out=a)
        return t

    @torch.no_grad()
    def step(self):
        if getattr(self, "_mx250_page_mode", False):
            from crowdgpt.client.training.lowmem.mx250.engram_pages import step

            return step(self)
        b1, b2 = self.betas
        self.t += 1
        bc1, bc2 = 1.0 - b1**self.t, 1.0 - b2**self.t
        lr = self.lr / bc1
        for p in self.params:
            g = p.grad
            if g is None:
                continue
            if not g.is_sparse:
                raise RuntimeError("engram optimizer got a dense gradient; the table must stay sparse=True")
            g = g.coalesce()
            rows = g.indices().reshape(-1)
            if rows.numel() == 0:
                continue
            vals = g.values().to(torch.float32)
            dev = p.device
            if self.slot_of_row is None or self.slot_of_row.numel() != p.shape[0]:
                self.slot_of_row = torch.full((p.shape[0],), -1, dtype=torch.int64, device=dev)
            slots = self.slot_of_row[rows]
            fresh = slots < 0
            if bool(fresh.any()):
                new_rows = rows[fresh]
                start, count = self.n, int(new_rows.numel())
                self._ensure_capacity(start + count, p.shape[1], dev, max_rows=p.shape[0])
                self.slot_of_row[new_rows] = torch.arange(start, start + count, dtype=torch.int64, device=dev)
                self.n = start + count
                slots = self.slot_of_row[rows]
            # Coalesced rows are unique. Tiles update disjoint rows with the same step count.
            if kernels._MX250_ATTN_DEVICE is not None:
                from crowdgpt.client.training.lowmem.mx250.budget import (
                    BudgetError,
                    choose_rows,
                    gpu_available,
                    host_available,
                )

                available = host_available() if dev.type == "cpu" else gpu_available(dev)
                try:
                    block_rows = choose_rows(available, 1024, 8 * 4 * p.shape[1])
                except BudgetError as exc:
                    raise errors.CohortAbort(str(exc)) from exc
            else:
                block_rows = len(rows)
            for start in range(0, len(rows), block_rows):
                pick = slice(start, start + block_rows)
                batch_slots, batch_rows, batch_vals = slots[pick], rows[pick], vals[pick]
                m = self.m[batch_slots]
                v = self.v[batch_slots]
                m.mul_(b1).add_(batch_vals, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(batch_vals, batch_vals, value=1.0 - b2)
                self.m[batch_slots] = m
                self.v[batch_slots] = v
                denom = self._sqrt_(v / bc2).add_(self.eps)
                p.data.index_copy_(0, batch_rows, (p.data[batch_rows] - (m / denom) * lr).to(p.dtype))

    def state_dict(self):
        pages = getattr(self, "_engram_pages", None)
        m, v = pages.state(self.n) if pages is not None else (self.m, self.v)
        return {"t": self.t, "n": self.n, "slot_of_row": self.slot_of_row, "exp_avg": m, "exp_avg_sq": v}

    def load_state_dict(self, sd):
        # A unit checkpoint written by the SparseAdam build has a torch optimizer dict here;
        # starting the moments over is harmless (they are per task anyway) and cheaper than
        # translating it.
        if not isinstance(sd, dict) or "t" not in sd:
            return
        dev = self.params[0].device if self.params else None
        self.t, self.n = int(sd["t"]), int(sd["n"])
        slot = sd.get("slot_of_row")
        m, v = sd.get("exp_avg"), sd.get("exp_avg_sq")
        if dev is not None:
            if isinstance(slot, torch.Tensor):
                slot = slot.to(dev)
            if isinstance(m, torch.Tensor):
                m = m.to(dev)
            if isinstance(v, torch.Tensor):
                v = v.to(dev)
        self._engram_pages = None
        self.slot_of_row, self.m, self.v = slot, m, v
