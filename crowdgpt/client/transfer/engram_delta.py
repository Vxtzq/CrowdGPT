"""Sparse engram delta: only the rows that carry the update mass."""
import logging, math, os
import numpy as np
import torch

from crowdgpt.client.transfer.delta_codec import ENGRAM_Q4_BLOCK, ENGRAM_Q4_LEVELS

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

def _engram_q4_row_bytes(dim):
    """Wire size in bytes of one row-major q4 engram row of width ``dim``."""
    dim = int(dim)
    if dim <= 0:
        raise ValueError(f"Invalid engram dim: {dim}")
    n_blocks = (dim + ENGRAM_Q4_BLOCK - 1) // ENGRAM_Q4_BLOCK
    packed_bytes = (dim + 1) // 2
    return n_blocks * 2 + packed_bytes


def _engram_q4_encode_rows(rows_f32, chunk=4096):
    """Encode ``(n_rows, dim)`` float32 engram deltas into row-major q4 uint8 matrix.

    Wire contract shared with coordinator `_decode_engram_q4_rows`:
    Each row stores ``n_blocks`` little-endian float16 block scales (`<f2`, group size 128)
    followed by ``(dim + 1) // 2`` packed uint8 nibble bytes (low nibble = even col,
    high nibble = odd col, ``nibble = q + 8`` for ``q in [-7, +7]``).
    """
    t = rows_f32 if isinstance(rows_f32, torch.Tensor) else torch.as_tensor(rows_f32)
    if t.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tuple(t.shape)}")
    n_rows, dim = int(t.shape[0]), int(t.shape[1])
    row_bytes = _engram_q4_row_bytes(dim)
    if n_rows == 0:
        return np.empty((0, row_bytes), dtype=np.uint8)
    n_blocks = (dim + ENGRAM_Q4_BLOCK - 1) // ENGRAM_Q4_BLOCK
    pad_dim = n_blocks * ENGRAM_Q4_BLOCK
    scale_len = n_blocks * 2
    out = np.empty((n_rows, row_bytes), dtype=np.uint8)
    for start in range(0, n_rows, chunk):
        end = min(n_rows, start + chunk)
        blk = t[start:end].detach().to(device="cpu", dtype=torch.float32)
        m = end - start
        if pad_dim > dim:
            padded = torch.zeros((m, pad_dim), dtype=torch.float32)
            padded[:, :dim] = blk
        else:
            padded = blk
        grouped = padded.view(m, n_blocks, ENGRAM_Q4_BLOCK)
        max_abs = grouped.abs().amax(dim=2)
        scales_f16 = (max_abs / float(ENGRAM_Q4_LEVELS)).clamp(max=65504.0).to(torch.float16)
        scales_eff = scales_f16.float()
        inv = torch.where(scales_eff > 0.0, 1.0 / scales_eff.clamp_min(1e-30), torch.zeros_like(scales_eff))
        if dim == pad_dim:
            q = torch.round(grouped * inv.unsqueeze(2)).clamp(-ENGRAM_Q4_LEVELS, ENGRAM_Q4_LEVELS).view(m, dim)
        else:
            inv_col = inv.repeat_interleave(ENGRAM_Q4_BLOCK, dim=1)[:, :dim]
            q = torch.round(blk * inv_col).clamp(-ENGRAM_Q4_LEVELS, ENGRAM_Q4_LEVELS)
        u = (q.to(torch.int16) + 8).to(torch.uint8)
        if dim % 2 == 1:
            u_pad = torch.full((m, dim + 1), 8, dtype=torch.uint8)
            u_pad[:, :dim] = u
            u = u_pad
        packed = (u[:, 0::2] | (u[:, 1::2] << 4)).numpy()
        scale_bytes = scales_f16.numpy().astype("<f2", copy=False).view(np.uint8).reshape(m, scale_len)
        out[start:end, :scale_len] = scale_bytes
        out[start:end, scale_len:] = packed
    return out


def _engram_sparse_delta(table, iew_bf16, frac=None, chunk=32768, codec="bf16"):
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
    3072 B, and with ``codec="q4"`` (per-128-block symmetric 4-bit + fp16 scales) the same
    row shrinks to 792 B (3.88x smaller raw, ~2.2-3.8x smaller gzipped, cos ~0.994).
    """
    codec = str(codec or "bf16").strip().lower()
    if codec not in ("bf16", "q4"):
        codec = "bf16"
    n = table.shape[0]; dim = int(table.shape[1]); rn = torch.empty(n, device=table.device)
    same_dev = iew_bf16.device == table.device
    for i in range(0, n, chunk):
        end = min(n, i + chunk)
        ref_chunk = iew_bf16[i:end] if same_dev else iew_bf16[i:end].to(table.device)
        rn[i:end] = (table[i:end] - ref_chunk.float()).abs().sum(dim=1)
    max_frac = frac
    if max_frac is None:
        try: max_frac = float(os.environ.get("CROWDGPT_ENGRAM_DELTA_MAX_FRAC", "0.10"))
        except (TypeError, ValueError): max_frac = 0.10
    try: mass_frac = float(os.environ.get("CROWDGPT_ENGRAM_DELTA_MASS", "0.995"))
    except (TypeError, ValueError): mass_frac = 0.995
    ai, covered, omitted = _engram_select_rows(rn, max_frac=max_frac, mass_frac=mass_frac)
    if len(ai) == 0:
        empty_vals = np.empty((0, _engram_q4_row_bytes(dim)), dtype=np.uint8) if codec == "q4" else np.array([], dtype=np.uint16)
        return np.array([], dtype=np.uint32), empty_vals
    try:
        _med = float(rn.median()); _mean = float(rn.mean())
        _near = float((rn <= 2.0 * _med).float().mean()) if _med > 0 else 0.0
    except Exception:
        _med = _mean = _near = 0.0
    _row_b = _engram_q4_row_bytes(dim) if codec == "q4" else dim * 2
    _mb = len(ai) * _row_b / (1024 * 1024)
    log.info(f"[ENGRAM] {len(ai):,} rows ({len(ai) / max(1, n):.2%} of table, {_mb:.1f} MB {codec}) "
             f"cover {covered:.2%} of update mass"
             + (f" [cap {max_frac:.0%} cut {omitted:.2%}]" if omitted > 1e-4 else "")
             + f" | row mass median {_med:.3g}, mean/median "
               f"{(_mean / _med if _med else 0.0):.2f}, {_near:.0%} of rows within 2x median")
    idx_np = ai.detach().cpu().numpy().astype(np.uint32)
    ai_ref = ai if same_dev else ai.detach().cpu()
    if codec == "q4":
        row_bytes = _engram_q4_row_bytes(dim)
        sv = np.empty((len(ai), row_bytes), dtype=np.uint8)
        for s in range(0, len(ai), 4096):
            e = min(len(ai), s + 4096)
            sub = ai[s:e]
            sub_ref = ai_ref[s:e]
            ref_rows = iew_bf16[sub_ref] if same_dev else iew_bf16[sub_ref].to(table.device)
            sv[s:e] = _engram_q4_encode_rows(table[sub] - ref_rows.float(), chunk=4096)
        return idx_np, sv
    sv = np.empty((len(ai), dim), dtype=np.uint16)
    for s in range(0, len(ai), 4096):
        e = min(len(ai), s + 4096)
        sub = ai[s:e]
        sub_ref = ai_ref[s:e]
        ref_rows = iew_bf16[sub_ref] if same_dev else iew_bf16[sub_ref].to(table.device)
        sv[s:e] = (table[sub] - ref_rows.float()).to(torch.bfloat16).view(torch.int16).detach().cpu().numpy().view(np.uint16)
    return idx_np, sv
