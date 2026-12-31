"""Linear learning-rate warmup."""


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
    """Apply scalar learning rates to `_MultiOpt` (AdamW / NorMuon / _OffloadAdamW) and engram opt."""
    if ob is not None:
        for opt in getattr(ob, "opts", ()) or ():
            for g in getattr(opt, "param_groups", ()) or ():
                scale = float(g.get("lr_scale", 1.0))
                g["lr"] = float(base_lr) * scale
    if oe is not None:
        if hasattr(oe, "lr"):
            oe.lr = float(eng_lr)
        for g in getattr(oe, "param_groups", ()) or ():
            g["lr"] = float(eng_lr)
