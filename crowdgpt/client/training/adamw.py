"""Builds the dense and engram optimizers for a model."""
import logging
import torch

from crowdgpt.client.device import device_state, optim_capability
from crowdgpt.client.core import envvars, errors
from crowdgpt.client.training import offload_adamw, engram_adam

log = logging.getLogger("client")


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
        base_lr = envvars._env_float_client("CROWDGPT_CLIENT_LR", lr)
        eng_lr = envvars._env_float_client("CROWDGPT_CLIENT_ENGRAM_LR", lr)
    eng = getattr(model, "engram", None)
    ep = list(eng.table.parameters()) if (eng is not None and hasattr(eng, "table")) else (list(eng.parameters()) if eng is not None else [])
    # Exclude 1D parameters (LayerNorm/RMSNorm weights/biases, gates), token embeddings
    # (wte/embed_tokens/lm_head), and v1.7 Loop-FiLM/DeltaNet gate projections from weight decay:
    # decaying norm gains toward 0 and shrinking unseen vocab rows destabilizes scale & drift.
    groups = {}
    for n, p in model.named_parameters():
        if n == 'engram.table' or n.startswith('engram.table.'): continue
        no_decay = (
            (p.dim() < 2)
            or n.endswith('wte.weight')
            or n.endswith('embed_tokens.weight')
            or n.endswith('lm_head.weight')
            or ('loop_film' in n)
            or ('loop_emb' in n)
            or ('alpha_proj' in n)
            or ('beta_proj' in n)
        )
        bucket = groups.setdefault(p.device.type, ([], []))
        bucket[1 if no_decay else 0].append(p)
    use_8bit = (optim_capability._predict_optim(device_state.train_backend, force_mode=force_mode) == "adamw8bit"); opts = []
    offload = bool(getattr(model, "optim_offload", False)) and not use_8bit
    for dev_type, (decay_ps, nodecay_ps) in groups.items():
        pgs = []
        if decay_ps: pgs.append({"params": decay_ps, "weight_decay": 0.01})
        if nodecay_ps: pgs.append({"params": nodecay_ps, "weight_decay": 0.0})
        if not pgs: continue
        o = None
        if dev_type == 'cuda' and offload:
            o = offload_adamw._OffloadAdamW(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)
        elif dev_type == 'cuda' and use_8bit:
            try:
                import bitsandbytes as bnb
                o = bnb.optim.AdamW8bit(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)
            except Exception as exc:
                if force_mode == "adamw8bit":
                    raise errors.CohortAbort(
                        f"This cohort requires AdamW8bit, but bitsandbytes AdamW8bit failed to initialize: {exc}"
                    ) from exc
                log.warning(f"[OPTIM] bitsandbytes AdamW8bit failed ({exc}); falling back to FP32 AdamW")
                o = None
        elif dev_type == 'mps' and use_8bit:
            try:
                from crowdgpt.client.training import mps_adamw8bit
                o = mps_adamw8bit.MpsAdamW8bit(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)
            except Exception as exc:
                if force_mode == "adamw8bit":
                    raise errors.CohortAbort(
                        f"This cohort requires AdamW8bit, but MpsAdamW8bit failed to initialize: {exc}"
                    ) from exc
                log.warning(f"[OPTIM] MpsAdamW8bit failed ({exc}); falling back to FP32 AdamW")
                o = None
        elif dev_type == 'cpu':
            o = offload_adamw._ram_adamw(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)
        if o is None: o = torch.optim.AdamW(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01, **({} if dev_type == 'cuda' else {"foreach": False}))
        opts.append(o)
    ob = _MultiOpt(opts)
    try: oe = engram_adam._EngramAdam(ep, lr=eng_lr)
    except Exception: oe = torch.optim.AdamW(ep, lr=eng_lr, weight_decay=0.0)
    return ob, oe
