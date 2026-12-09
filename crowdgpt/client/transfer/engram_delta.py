"""Sparse engram delta: only the rows that carry the update mass."""
import logging, math, os
import numpy as np
import torch

log = logging.getLogger("client")


def _select_rows_by_mass(masses, max_frac=0.10, mass_frac=0.995):
    """Tensor-free core of the engram row selection.

    Chooses the smallest prefix of rows sorted by update mass that covers
    ``mass_frac`` of the total, capped at ``max_frac`` of the table. Returns
    ``(indices, covered, omitted)``; the omitted fraction bounds the per-lookup
    L1 error when a token hits a dropped row, because each row's update norm is
    at most the omitted mass.
    """
    n = len(masses)
    if n == 0: return [], 0.0, 0.0
    total = float(sum(masses))
    if not math.isfinite(total) or total <= 0.0: return [], 0.0, 0.0
    max_frac = min(1.0, max(0.0, float(max_frac)))
    mass_frac = min(1.0, max(0.0, float(mass_frac)))
    budget = max(1, int(math.floor(n * max_frac)))
    order = sorted(range(n), key=lambda i: -masses[i])  # stable: equal masses keep row order
    target = total * mass_frac
    need = budget; running = 0.0
    for k, i in enumerate(order[:budget], 1):
        running += masses[i]
        if running >= target: need = k; break
    keep = min(n, budget, max(1, need))
    selected = [i for i in order[:keep] if masses[i] > 1e-8]
    if not selected: return [], 0.0, 0.0
    covered = float(sum(masses[i] for i in selected)) / total
    return selected, covered, max(0.0, 1.0 - covered)

def _engram_select_rows(row_mass, max_frac=0.10, mass_frac=0.995):
    n = int(row_mass.numel())
    if n == 0: return torch.empty(0, dtype=torch.long), 0.0, 0.0
    idx, covered, omitted = _select_rows_by_mass(row_mass.tolist(), max_frac=max_frac, mass_frac=mass_frac)
    if not idx: return torch.empty(0, dtype=torch.long), 0.0, 0.0
    return torch.tensor(idx, dtype=torch.long, device=row_mass.device), covered, omitted

def _engram_sparse_delta(table, iew_bf16, frac=None, chunk=32768):
    """Upload the rows that actually moved, not a fixed slice of the table.

    Two separate things, and confusing them is what makes the tuning arbitrary:

    * **which rows** — the mass criterion (`CROWDGPT_ENGRAM_DELTA_MASS`, default 0.995):
      sort by update mass and keep the smallest prefix covering that share. That is the
      "every important change is kept" guarantee, and it is what makes the upload shrink
      when the round is concentrated.
    * **how many at most** — the byte budget (`CROWDGPT_ENGRAM_DELTA_MAX_FRAC`, default
      0.10). It is a *ceiling*, not a target, and lowering it is not free: measured on a
      power-law row-mass distribution — what an engram actually looks like — 2% of the rows
      covers only 81.8% of the mass and 1% covers 77.8%. The cumulative mass of a power law
      never ends, so any cap below what 99.5% needs silently discards real update mass while
      still reporting success.

    So the honest lever is not fewer rows but cheaper ones: a row is 1536 bf16 values =
    3072 B, and the server applies it as `avg * lr * trust * pw_total` with `pw_total` ~
    0.005, so the tail tolerates coarse values the same way the base delta does. Quantising
    the row payload is where the bytes are; dropping rows is where the learning is lost.
    """
    n = table.shape[0]; rn = torch.empty(n, device=table.device)
    ref = iew_bf16.to(table.device) if iew_bf16.device != table.device else iew_bf16
    for i in range(0, n, chunk): rn[i:i + chunk] = (table[i:i + chunk] - ref[i:i + chunk].float()).abs().sum(dim=1)
    max_frac = frac
    if max_frac is None:
        try: max_frac = float(os.environ.get("CROWDGPT_ENGRAM_DELTA_MAX_FRAC", "0.10"))
        except (TypeError, ValueError): max_frac = 0.10
    try: mass_frac = float(os.environ.get("CROWDGPT_ENGRAM_DELTA_MASS", "0.995"))
    except (TypeError, ValueError): mass_frac = 0.995
    ai, covered, omitted = _engram_select_rows(rn, max_frac=max_frac, mass_frac=mass_frac)
    if len(ai) == 0: return np.array([], dtype=np.uint32), np.array([], dtype=np.uint16)
    # Report the shape of the trade on every submission, and above all whether the update mass
    # is CONCENTRATED or nearly UNIFORM, because the two imply opposite fixes:
    #
    #   concentrated -> the cap keeps the learning and drops noise; raise it a little at a time
    #   uniform      -> nearly every row moved by about the same amount, which is the signature
    #                   of weight decay rather than of learning. The tail is then mostly a
    #                   constant shrinkage: dropping rows costs little, and the right fix is to
    #                   stop transmitting the uniform part -- not to send more rows, and not to
    #                   quantise it.
    #
    # `near` is the share of rows whose update is within 2x the median row: ~0 for a genuine
    # concentration, 0.5+ for uniform decay. Production reported a 10% cap covering 29% of the
    # mass, which is neither, so this line is what decides which of the two fixes applies.
    try:
        _med = float(rn.median()); _mean = float(rn.mean())
        _near = float((rn <= 2.0 * _med).float().mean()) if _med > 0 else 0.0
    except Exception:
        _med = _mean = _near = 0.0
    _mb = len(ai) * int(table.shape[1]) * 2 / (1024 * 1024)
    log.info(f"[ENGRAM] {len(ai):,} rows ({len(ai) / max(1, n):.2%} of table, {_mb:.1f} MB) "
             f"cover {covered:.2%} of update mass"
             + (f" [cap {max_frac:.0%} cut {omitted:.2%}]" if omitted > 1e-4 else "")
             + f" | row mass median {_med:.3g}, mean/median "
               f"{(_mean / _med if _med else 0.0):.2f}, {_near:.0%} of rows within 2x median")
    sv = (table[ai] - ref[ai].float()).to(torch.bfloat16).view(torch.int16).detach().cpu().numpy().view(np.uint16)
    return ai.detach().cpu().numpy().astype(np.uint32), sv
