"""Mean and spread of a task's per-step losses, as reported to the coordinator."""

import math


class NextTokenCE:
    """Unscaled next-token CE, kept separate from the optimiser's loss counters."""

    def __init__(self, state=None):
        state = state or {}
        self.total = float(state.get("total", 0.0))
        self.squares = float(state.get("squares", 0.0))
        self.count = int(state.get("count", 0))
        self.last = state.get("last")

    def add(self, ce):
        if ce is not None and math.isfinite(ce):
            self.total += ce
            self.squares += ce * ce
            self.count += 1
            self.last = ce

    def state(self):
        if self.count:
            return {"total": self.total, "squares": self.squares, "count": self.count, "last": self.last}
        return None

    def submission(self, loss, last, std, count):
        # Older resumes may lack CE for the saved prefix. Never mix that
        # prefix's total losses into the CE distribution or its sample count.
        if self.count:
            loss, std = loss_summary(self.total, self.squares, self.count, self.last)
            last, count = self.last, self.count
        return loss, {"lastLoss": last, "lossStd": std, "lossSamples": count}

    def mean(self, expected):
        # A resumed task can include older steps for which no CE was saved.
        if self.count and self.count == expected:
            return self.total / self.count
        return None

    def fields(self, expected):
        mean = self.mean(expected)
        return {"next_token_ce": mean} if mean is not None else {}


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
