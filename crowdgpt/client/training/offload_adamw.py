"""AdamW whose moments and fp32 master copy live in host RAM (optimizer offload)."""

import torch


def _match_grad_layout(opt, args, kwargs):
    for group in opt.param_groups:
        for p in group["params"]:
            if p.grad is not None and not p.grad.is_sparse and p.grad.stride() != p.stride():
                p.grad = torch.empty_like(p).copy_(p.grad)


def _ram_adamw(params, **kw):
    """torch.optim.AdamW for weights in RAM, with the same result on Intel and AMD processors.

    The default one takes its square roots from MKL, which on AMD is off by one bit for about one
    value in six. The fused one uses the processor's own instruction, and is faster. It reads the
    gradient in memory order without checking the layout, hence the hook.
    """
    try:  # on a copy, because AdamW fills the groups in before it can refuse
        opt = torch.optim.AdamW([dict(p) if isinstance(p, dict) else p for p in params], fused=True, **kw)
    except (RuntimeError, TypeError):  # PyTorch before 2.4 has no fused AdamW for the CPU
        return torch.optim.AdamW(params, **kw)
    opt.register_step_pre_hook(_match_grad_layout)
    return opt


class _OffloadAdamW:
    """AdamW for GPU-resident parameters with the optimizer state in host RAM (rung 0).

    Grads accumulate and are clipped on the GPU exactly as before. step() copies them into
    (pinned) host buffers, runs torch.optim.AdamW on fp32 host master copies and copies the
    updated weights back. Same hyperparameters and update rule as the on-device AdamW; only the
    VRAM cost changes (weights + grads on the GPU, 8 instead of 16 bytes per parameter).
    """

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01):
        raw = list(params)
        self.pinned = True
        self.params, self.host, self._gbuf = [], [], []
        self._by_id = {}
        host_groups = []
        if raw and isinstance(raw[0], dict):
            for grp in raw:
                h_params = []
                for p in grp["params"]:
                    h = self._host_like(p.detach().to("cpu", dtype=torch.float32, copy=True))
                    g = self._host_like(torch.zeros_like(h))
                    h.requires_grad_(True)
                    self._by_id[id(p)] = len(self.params)
                    self.params.append(p)
                    self.host.append(h)
                    self._gbuf.append(g)
                    h_params.append(h)
                if h_params:
                    host_groups.append({**grp, "params": h_params})
        else:
            for p in raw:
                h = self._host_like(p.detach().to("cpu", dtype=torch.float32, copy=True))
                g = self._host_like(torch.zeros_like(h))
                h.requires_grad_(True)
                self._by_id[id(p)] = len(self.params)
                self.params.append(p)
                self.host.append(h)
                self._gbuf.append(g)
            host_groups = self.host
        self.device = self.params[0].device if self.params else None
        self.opt = _ram_adamw(host_groups, lr=lr, betas=betas, weight_decay=weight_decay)
        self.param_groups = self.opt.param_groups

    @torch.no_grad()
    def sync_param(self, param):
        """Copy an in-place GPU parameter mutation (e.g. `_wte_project_step`) back to the host master."""
        idx = self._by_id.get(id(param))
        if idx is not None:
            self.host[idx].copy_(param.detach().to("cpu", dtype=torch.float32))

    def _host_like(self, t):
        if not self.pinned:
            return t
        try:
            return t.pin_memory()
        except RuntimeError:
            self.pinned = False  # page-locked RAM refused: plain RAM works, copies are just slower
            return t

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self):
        for p, h, g in zip(self.params, self.host, self._gbuf):
            # A param without a grad is skipped by AdamW, as on the device.
            if p.grad is None:
                h.grad = None
            else:
                g.copy_(p.grad, non_blocking=True)
                h.grad = g
        if self.device is not None:
            torch.cuda.synchronize(self.device)
        self.opt.step()
        for p, h in zip(self.params, self.host):
            p.copy_(h, non_blocking=True)
        if self.device is not None:
            torch.cuda.synchronize(self.device)

    def state_dict(self):
        return self.opt.state_dict()

    @torch.no_grad()
    def load_state_dict(self, state):
        for p, h in zip(self.params, self.host):
            h.copy_(p.detach().to("cpu", dtype=torch.float32))
        self.opt.load_state_dict(state)
