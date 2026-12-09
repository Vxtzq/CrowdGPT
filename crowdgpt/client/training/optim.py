"""Optimizers: offloaded AdamW, sparse engram Adam, gradient clipping, non-finite guard, warmup, embedding projection."""
import datetime, logging, math, os
import torch

from ..core import errors
from ..device import hardware, placement
from ..model import attention

log = logging.getLogger("client")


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
                    self.params.append(p); self.host.append(h); self._gbuf.append(g)
                    h_params.append(h)
                if h_params:
                    host_groups.append({**grp, "params": h_params})
        else:
            for p in raw:
                h = self._host_like(p.detach().to("cpu", dtype=torch.float32, copy=True))
                g = self._host_like(torch.zeros_like(h))
                h.requires_grad_(True)
                self._by_id[id(p)] = len(self.params)
                self.params.append(p); self.host.append(h); self._gbuf.append(g)
            host_groups = self.host
        self.device = self.params[0].device if self.params else None
        self.opt = torch.optim.AdamW(host_groups, lr=lr, betas=betas, weight_decay=weight_decay)
        self.param_groups = self.opt.param_groups

    @torch.no_grad()
    def sync_param(self, param):
        """Copy an in-place GPU parameter mutation (e.g. `_wte_project_step`) back to the host master."""
        idx = self._by_id.get(id(param))
        if idx is not None:
            self.host[idx].copy_(param.detach().to("cpu", dtype=torch.float32))

    def _host_like(self, t):
        if not self.pinned: return t
        try: return t.pin_memory()
        except RuntimeError:
            self.pinned = False   # page-locked RAM refused: plain RAM works, copies are just slower
            return t

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            if set_to_none: p.grad = None
            elif p.grad is not None: p.grad.zero_()

    @torch.no_grad()
    def step(self):
        for p, h, g in zip(self.params, self.host, self._gbuf):
            # A param without a grad is skipped by AdamW, as on the device.
            if p.grad is None: h.grad = None
            else: g.copy_(p.grad, non_blocking=True); h.grad = g
        if self.device is not None: torch.cuda.synchronize(self.device)
        self.opt.step()
        for p, h in zip(self.params, self.host):
            p.copy_(h, non_blocking=True)
        if self.device is not None: torch.cuda.synchronize(self.device)

    def state_dict(self): return self.opt.state_dict()

    @torch.no_grad()
    def load_state_dict(self, state):
        for p, h in zip(self.params, self.host): h.copy_(p.detach().to("cpu", dtype=torch.float32))
        self.opt.load_state_dict(state)

class _MultiOpt:
    def __init__(self, opts): self.opts = [o for o in opts if o is not None]
    def zero_grad(self, set_to_none=True):
        for o in self.opts: o.zero_grad(set_to_none=set_to_none)
    def step(self):
        for o in self.opts: o.step()
    def sync_param(self, param):
        for o in self.opts:
            if hasattr(o, "sync_param"): o.sync_param(param)

    # Optimizer.load_state_dict maps state to parameters by position and checks only the
    # group sizes, so record each child's type and parameter shapes and refuse a change.
    def _layout(self):
        return [(type(o).__qualname__, [tuple(p.shape) for g in o.param_groups for p in g["params"]])
                for o in self.opts]
    def state_dict(self): return {"layout": self._layout(), "optimizers": [o.state_dict() for o in self.opts]}
    def check_state_dict(self, state):
        saved, now = state["layout"], self._layout()
        if saved != now:
            count = lambda layout: [(kind, len(shapes)) for kind, shapes in layout]
            raise ValueError(f"optimizer layout changed: saved {count(saved)}, now {count(now)}")
        if len(state["optimizers"]) != len(now):
            raise ValueError(f"checkpoint has optimizer state for {len(state['optimizers'])} of {len(now)} optimizers")
    def load_state_dict(self, state):
        self.check_state_dict(state)
        for o, s in zip(self.opts, state["optimizers"]): o.load_state_dict(s)

def _env_float_client(name, default):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip(): return float(default)
    try:
        v = float(raw)
        return v if math.isfinite(v) and v > 0 else float(default)
    except (TypeError, ValueError):
        return float(default)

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
        m[:self.n] = self.m[:self.n]
        v[:self.n] = self.v[:self.n]
        self.m, self.v = m, v

    @torch.no_grad()
    def step(self):
        if getattr(self, "_mx250_page_mode", False):
            from .lowmem.mx250.engram_pages import step
            return step(self)
        b1, b2 = self.betas
        self.t += 1
        bc1, bc2 = 1.0 - b1 ** self.t, 1.0 - b2 ** self.t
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
            if attention._MX250_ATTN_DEVICE is not None:
                from .lowmem.mx250.budget import host_available, gpu_available, choose_rows, BudgetError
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
                denom = (v / bc2).sqrt_().add_(self.eps)
                p.data.index_copy_(0, batch_rows, (p.data[batch_rows] - (m / denom) * lr).to(p.dtype))

    def state_dict(self):
        pages = getattr(self, "_engram_pages", None)
        m, v = pages.state(self.n) if pages is not None else (self.m, self.v)
        return {"t": self.t, "n": self.n, "slot_of_row": self.slot_of_row,
                "exp_avg": m, "exp_avg_sq": v}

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
            if isinstance(slot, torch.Tensor): slot = slot.to(dev)
            if isinstance(m, torch.Tensor): m = m.to(dev)
            if isinstance(v, torch.Tensor): v = v.to(dev)
        self._engram_pages = None
        self.slot_of_row, self.m, self.v = slot, m, v


def _build_optimizers(model, lr=1e-4, force_mode=None, force_lr=False):
    """force_mode: None = native, "adamw8bit" = force 8bit, "adamw32" = force fp32.
    force_lr: True when a cross-checked cohort receives an explicit server `targetLr`
    (prevents a local `CROWDGPT_CLIENT_*LR` env var from diverging from cohort peers).
    Both must be preserved across OOM-driven rebuilds (_on_step_down) or a client will
    silently flip back to native/1e-4 after a VRAM step-down and fail cross-check."""
    if force_lr:
        base_lr = float(lr)
        eng_lr = float(lr)
    else:
        base_lr = _env_float_client("CROWDGPT_CLIENT_LR", lr)
        eng_lr = _env_float_client("CROWDGPT_CLIENT_ENGRAM_LR", lr)
    ep = list(model.engram.parameters())
    # Exclude 1D parameters (LayerNorm weights/biases) and token embeddings (wte/lm_head)
    # from weight decay: decaying LayerNorm gains toward 0 and shrinking unseen vocab rows
    # destabilizes representation scale and amplifies embedding drift.
    groups = {}
    for n, p in model.named_parameters():
        if n.startswith('engram.'): continue
        no_decay = (p.dim() < 2) or n.endswith('wte.weight') or n.endswith('lm_head.weight')
        bucket = groups.setdefault(p.device.type, ([], []))
        bucket[1 if no_decay else 0].append(p)
    use_8bit = (placement._predict_optim(hardware.train_backend, force_mode=force_mode) == "adamw8bit"); opts = []
    offload = bool(getattr(model, "optim_offload", False)) and not use_8bit
    for dev_type, (decay_ps, nodecay_ps) in groups.items():
        pgs = []
        if decay_ps: pgs.append({"params": decay_ps, "weight_decay": 0.01})
        if nodecay_ps: pgs.append({"params": nodecay_ps, "weight_decay": 0.0})
        if not pgs: continue
        o = None
        if dev_type == 'cuda' and offload:
            o = _OffloadAdamW(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)
        elif dev_type == 'cuda' and use_8bit:
            try:
                import bitsandbytes as bnb
                o = bnb.optim.AdamW8bit(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)
            except Exception: o = None
        if o is None: o = torch.optim.AdamW(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01, **({} if dev_type in ('cpu', 'cuda') else {"foreach": False}))
        opts.append(o)
    ob = _MultiOpt(opts)
    try: oe = _EngramAdam(ep, lr=eng_lr)
    except Exception: oe = torch.optim.AdamW(ep, lr=eng_lr, weight_decay=0.0)
    return ob, oe

def _clip_base_grads(model, max_norm=None):
    """Clip only dense base-model grads; engram rows are sparse and coalesce in SparseAdam.

    Returns the total norm before clipping (a 0-d tensor), which `_NonFiniteGuard` reads.
    """
    clip = _env_float_client("CROWDGPT_CLIENT_GRAD_CLIP", 1.0) if max_norm is None else float(max_norm)
    return torch.nn.utils.clip_grad_norm_(
        [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('engram.')],
        clip,
    )

def _engram_grads_finite(model):
    """True when all present engram gradients (sparse or dense) are finite."""
    eng = getattr(model, "engram", None)
    if eng is None: return True
    for p in eng.parameters():
        g = p.grad
        if g is None: continue
        vals = g._values() if g.is_sparse else g
        if getattr(model, "_mx250_stream_reported", False) and g.is_sparse and vals.device.type == "cpu":
            if any(not bool(torch.isfinite(block).all()) for block in vals.split(128, dim=0)):
                return False
            continue
        if vals.numel() > 0 and not bool(torch.isfinite(vals).all()):
            return False
    return True

@torch.no_grad()
def _rescale_partial_grads(model, accum_target, accum_count):
    """Rescale gradients accumulated with `loss_scale = 1/accum_target` when only
    `accum_count < accum_target` micro-steps ran, so gradient clipping sees the true mean."""
    if accum_count <= 0 or accum_count >= accum_target:
        return
    factor = float(accum_target) / float(accum_count)
    for p in model.parameters():
        g = p.grad
        if g is None: continue
        if g.is_sparse:
            g._values().mul_(factor)
        else:
            g.mul_(factor)

NONFINITE_STEP_LIMIT = 3

# --- shared-mode projection ---------------------------------------------------------------
# Measured 2026-11-27 -> 2026-12-04: the wte delta is 90.8% rank-1 and ~80% a constant shift
# that every one of the 151 669 rows receives, which grew ||wte|| from 536 to 970 for 0.24 nat
# of held-out gain while the trunk tensors stayed high-rank. Adam has no restoring force on
# that one direction, so it accumulates. This keeps CROWDGPT_EMB_SHARED of each step's shared
# component and leaves the per-token part untouched: dW <- dW - (1-beta) * mean_rows(dW).
# It is a linear projector with ||P|| = 1 (beta on one direction, 1 elsewhere), applied to the
# step, never to the weights, so enabling it cannot move the model on its own.
_EMB_SHARED = 0.1
try:
    _EMB_SHARED = min(1.0, max(0.0, float(os.environ.get("CROWDGPT_EMB_SHARED", "0.1"))))
except (TypeError, ValueError):
    pass
# Grace period: the projection starts at EMB_SHARED_AT (UTC), about 6 h after the release, so
# the fleet can update first. The switch is keyed to the task's server-side `createdAt`, which
# every member of a pool receives identically; a local clock would let two members of one pool
# straddle the switch and submit one projected and one plain delta.
_EMB_SHARED_AT = os.environ.get("CROWDGPT_EMB_SHARED_AT", "2026-12-05T18:00:00Z")


def _emb_shared_beta(created_ms):
    """beta for this task, or 1.0 before the switch, when disabled, or when the task has no timestamp."""
    if _EMB_SHARED >= 1.0:
        return 1.0
    try:
        t0 = datetime.datetime.fromisoformat(
            _EMB_SHARED_AT.replace("Z", "+00:00")).timestamp() * 1000.0
        if created_ms is None or float(created_ms) < t0:
            return 1.0
    except (TypeError, ValueError):
        return 1.0
    return _EMB_SHARED


def _wte_row_mean(model, rows=8192):
    """Mean over the rows of wte.weight, chunked so no 0.9 GB temporary is built.

    Accumulated in fp64 where the device supports it: MPS has no float64, and a
    151 669-row sum in fp32 would lose the low bits the projection is meant to keep.
    """
    wte = getattr(model, "wte", None)
    if wte is None:
        return None
    w = wte.weight.detach()
    acc_dtype = torch.float32 if w.device.type == "mps" else torch.float64
    acc = torch.zeros(w.shape[1], dtype=acc_dtype, device=w.device)
    for i in range(0, w.shape[0], rows):
        acc += w[i:i + rows].float().sum(0).to(acc_dtype)
    return acc / w.shape[0]


def _wte_project_step(model, m0, beta):
    """Apply only `beta` of the step's shared component; the rest of the step is unchanged."""
    if m0 is None or beta >= 1.0:
        return
    wte = getattr(model, "wte", None)
    if wte is None:
        return
    w = wte.weight
    dm = (_wte_row_mean(model) - m0) * (1.0 - beta)
    w.data.sub_(dm.to(w.dtype))

def _warmup_lr_scale(opt_step_idx, warmup_steps):
    """Linear LR warmup factor in `(0, 1]` for cold-start AdamW pools.

    `opt_step_idx` is 0-based (number of optimizer steps already applied in this task).
    Returns `1.0` whenever `warmup_steps <= 0`.
    """
    ws = int(warmup_steps or 0)
    if ws <= 0:
        return 1.0
    return min(1.0, (max(0, int(opt_step_idx)) + 1) / float(ws))

def _set_optimizers_lr(ob, oe, base_lr, eng_lr):
    """Apply scalar learning rates to `_MultiOpt` (AdamW / AdamW8bit / _OffloadAdamW) and engram opt."""
    if ob is not None:
        for opt in getattr(ob, "opts", ()) or ():
            for g in getattr(opt, "param_groups", ()) or ():
                g["lr"] = float(base_lr)
    if oe is not None:
        if hasattr(oe, "lr"):
            oe.lr = float(eng_lr)
        for g in getattr(oe, "param_groups", ()) or ():
            g["lr"] = float(eng_lr)

class _NonFiniteGuard:
    """Never let NaN/Inf reach the weights, and never upload them.

    The coordinator answers a delta containing NaN or Inf by banning the whole sending subnet
    for 24 hours (`ban_subnet(..., "submitted NaN/Inf delta")`), so one overflow on one machine
    locks out everyone behind the same /24 or CGNAT. Before this guard a single non-finite
    micro-batch was clipped to NaN, stepped into every weight, trained on for the rest of the
    task and uploaded. The clipped norm is already computed, so checking it costs one sync per
    optimizer step: a non-finite step is skipped (grads dropped, Adam moments untouched), and
    after NONFINITE_STEP_LIMIT of them the task is abandoned instead of burning the rest of it.
    """
    def __init__(self, limit=NONFINITE_STEP_LIMIT, warmup_steps=0, base_lr=None, eng_lr=None):
        self.limit = int(limit); self.skipped = 0; self.applied = 0
        self.warmup_steps = max(0, int(warmup_steps or 0))
        self.base_lr = float(base_lr) if base_lr is not None else None
        self.eng_lr = float(eng_lr) if eng_lr is not None else self.base_lr

    def step(self, model, ob, oe, emit=None, micro_step=0, emb_shared=None):
        """Clip and step both optimizers if the gradients are finite. False → abandon the task."""
        active = getattr(model, "_mx250_stream_reported", False)
        if active:
            from .lowmem.mx250 import budget
            def phase(label):
                torch.cuda.synchronize(model.main_device)
                log.info("MX250 Update %d: %s", micro_step, label)
            phase("memory planning")
            try:
                disk, chunk = budget.plan_update(ob, oe, model.main_device)
            except budget.BudgetError as exc:
                raise errors.CohortAbort(str(exc)) from exc
            phase("gradient norm")
        gn = _clip_base_grads(model)
        if (gn is None or bool(torch.isfinite(gn))) and _engram_grads_finite(model):
            if self.warmup_steps > 0 and self.base_lr is not None:
                scale = _warmup_lr_scale(self.applied, self.warmup_steps)
                _set_optimizers_lr(ob, oe, self.base_lr * scale, self.eng_lr * scale)
            beta = _EMB_SHARED if emb_shared is None else emb_shared
            if active: phase("gradients checked, row mean before update")
            _m0 = _wte_row_mean(model) if beta < 1.0 else None
            if active:
                for opt in ob.opts:
                    if budget.is_cpu_adam(opt):
                        phase("CPU AdamW")
                        budget.step_cpu(opt, disk, chunk)
                    else:
                        phase(type(opt).__name__ + " " + str(opt.param_groups[0]["params"][0].device))
                        opt.step()
                phase("base update done")
            else:
                ob.step()
            ob.zero_grad(set_to_none=True)
            if beta < 1.0:
                _wte_project_step(model, _m0, beta)
                wte = getattr(model, "wte", None)
                if wte is not None and hasattr(ob, "sync_param"):
                    ob.sync_param(wte.weight)
            if active:
                phase("Engram update")
            oe.step(); oe.zero_grad(set_to_none=True)
            if active:
                phase("weight update complete")
            self.applied += 1
            return True
        self.skipped += 1
        ob.zero_grad(set_to_none=True); oe.zero_grad(set_to_none=True)
        if emit: emit('log', f"⚠️ Non-finite gradients at micro-step {micro_step}: optimizer step skipped "
                             f"({self.skipped}/{self.limit})")
        return self.skipped < self.limit
