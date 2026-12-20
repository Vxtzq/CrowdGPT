"""Mean and spread of a task's per-step losses, as reported to the coordinator."""

import math


def loss_summary(loss_sum, loss_sq_sum, count, last_loss):
    """(mean, standard deviation) of the finite step losses; the last loss, or 10.0, when there were none."""
    if count > 0:
        fl = loss_sum / count
        _var = max(0.0, loss_sq_sum / count - fl * fl)
        fl_std = math.sqrt(_var)
    else:
        fl = float(last_loss) if last_loss is not None else 10.0
        fl_std = 0.0
    return fl, fl_std
