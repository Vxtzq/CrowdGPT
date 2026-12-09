"""Sparse top-k deltas with error feedback — the transfer cut, client side.

Why this module exists: at 657.8 M server parameters a dense bf16 delta is
**1.3 GB per round per volunteer**. The 1-bit codec (`NGD1`) already cuts that to
~83 MB, but it keeps a nonzero value in every position, so it pays for
coordinates that barely moved. A volunteer's delta is empirically very sparse in
*relative* terms: most of what a round changes is a handful of directions, and the
rest is noise the server will average away anyway.

So: keep the largest entries, drop the rest, and — this is the part that makes it
work rather than merely smaller — carry the dropped mass forward as a residual and
add it to the next round's delta. That is error feedback (SparseLoCo, arXiv
2407.07852; the same contract as 1-bit SGD's residual). Without the residual the
method is biased: coordinates that are consistently small never get sent, and the
model develops a permanent lag along exactly those directions. With it, an entry
that was dropped twice is twice as large the third time and gets through.

The index is a position in the **flat server vector**, not in the tensor, so the
server can scatter entries into the weights it already holds with `index_add_`
and never materialises a dense delta. Client-local tensors (`engram.`,
`solo_heads.`, `mtp_projs.`) are not in the vector and are never encoded here.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
import torch

# Wire contract with the server's decoder: magic, then (count, total) as uint32,
# then `count` entries of (uint32 index into the flat vector, bf16 value).
MAGIC = b"SPK1"
ENTRY_BYTES = 6  # 4-byte index + 2-byte bf16 value

# The header carries the block length, so the engram tail starts after the
# entries rather than after `model_size * 2` bytes. A dense delta leaves both
# fields unset and the server falls back to the old arithmetic.
META_CODEC = "baseCodec"
META_BYTES = "baseBytes"
META_COUNT = "baseCount"


@dataclass(frozen=True)
class SparseConfig:
    """How much of a delta to send, and whether to carry the rest forward.

    ``frac`` is a fraction of *coordinates*, not of mass: a delta whose energy is
    concentrated sends almost all of its mass in 2% of its entries, while a
    diffuse delta still gets the same budget. ``min_entries`` keeps tiny tensors
    (LayerNorm gains, biases) from rounding down to zero entries, which would
    freeze them permanently under error feedback.
    """

    frac: float = 0.02
    min_entries: int = 1
    error_feedback: bool = True

    def __post_init__(self):
        if not (0.0 < float(self.frac) <= 1.0):
            raise ValueError(f"sparse frac must be in (0, 1], got {self.frac!r}")
        if int(self.min_entries) < 1:
            raise ValueError(f"min_entries must be >= 1, got {self.min_entries!r}")


def config_from_env(env=None):
    """Read the codec settings; ``None`` when sparsity is not requested."""
    import os

    env = os.environ if env is None else env
    if str(env.get("CROWDGPT_DELTA_CODEC", "")).strip().lower() != "sparse":
        return None
    try:
        frac = float(env.get("CROWDGPT_SPARSE_FRAC", "0.02"))
    except (TypeError, ValueError):
        frac = 0.02
    try:
        min_entries = int(env.get("CROWDGPT_SPARSE_MIN_ENTRIES", "1"))
    except (TypeError, ValueError):
        min_entries = 1
    feedback = str(env.get("CROWDGPT_SPARSE_FEEDBACK", "1")).strip().lower() not in ("0", "false", "no", "off")
    try:
        return SparseConfig(frac=frac, min_entries=min_entries, error_feedback=feedback)
    except ValueError:
        return SparseConfig(error_feedback=feedback)


HEADER_BYTES = 12  # magic(4) + uint32 entry count + uint32 flat-vector length


def block_bytes(count: int) -> int:
    """Bytes the base block occupies for ``count`` entries (header included)."""
    return HEADER_BYTES + int(count) * ENTRY_BYTES


def entry_count(numel: int, cfg: SparseConfig) -> int:
    """How many entries a tensor of ``numel`` coordinates gets."""
    k = int(round(float(cfg.frac) * int(numel)))
    return max(int(cfg.min_entries), min(int(numel), k))


def select(delta: torch.Tensor, cfg: SparseConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-|value| entries of a flat delta. Returns ``(indices, values)``.

    Sorted=False because the server scatters by index and does not care about
    order; skipping the sort is measurable on the largest tensors.
    """
    flat = delta.detach().reshape(-1).float()
    k = entry_count(flat.numel(), cfg)
    if k >= flat.numel():
        idx = torch.arange(flat.numel(), dtype=torch.int64, device=flat.device)
        return idx, flat
    _, idx = torch.topk(flat.abs(), k, sorted=False)
    return idx, flat[idx]


def encode_block(pairs, total: int) -> bytes:
    """Serialise ``pairs`` (an iterable of (index tensor, value tensor)) to bytes.

    Indices are **global** positions in the flat server vector, so the caller adds
    each tensor's offset before handing them over.
    """
    idx_parts, val_parts, count = [], [], 0
    for idx, val in pairs:
        idx = idx.detach().reshape(-1).to("cpu", torch.int64)
        val = val.detach().reshape(-1).to("cpu", torch.bfloat16)
        idx_parts.append(idx.numpy().astype(np.uint32))
        val_parts.append(val.view(torch.int16).numpy().astype(np.uint16))
        count += int(idx.numel())
    idx_all = np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=np.uint32)
    val_all = np.concatenate(val_parts) if val_parts else np.zeros(0, dtype=np.uint16)
    return MAGIC + struct.pack("<II", count, int(total)) + idx_all.tobytes() + val_all.tobytes()


def decode_block(raw: bytes) -> tuple[np.ndarray, np.ndarray, int]:
    """Inverse of :func:`encode_block` → ``(indices, values_fp32, total)``.

    Kept here as well as on the server so the wire format has one reference
    implementation that both sides' tests point at.
    """
    if raw[:4] != MAGIC:
        raise ValueError(f"not a sparse delta block: {raw[:4]!r}")
    if len(raw) < HEADER_BYTES:
        raise ValueError("short sparse delta header")
    count, total = struct.unpack("<II", raw[4:12])
    need = block_bytes(count)
    if len(raw) < need:
        raise ValueError(f"short sparse delta: {len(raw)} < {need}")
    idx = np.frombuffer(raw[12:12 + count * 4], dtype=np.uint32)
    vals = torch.from_numpy(np.frombuffer(raw[12 + count * 4:need], dtype=np.int16).copy())
    return idx, vals.view(torch.bfloat16).to(torch.float32).numpy(), int(total)


class ErrorFeedback:
    """Residual of what a round dropped, re-added to the next round's delta.

    Stored in bf16 deliberately: the residual is a *delta*, shipped at bf16
    precision anyway, so keeping it in fp32 would only buy precision that the very
    next upload discards — at twice the memory (2.6 GB vs 1.3 GB at 657.8 M).
    """

    def __init__(self, dtype=torch.bfloat16):
        self.dtype = dtype
        self.residual: dict[str, torch.Tensor] = {}

    def correct(self, name: str, delta: torch.Tensor) -> torch.Tensor:
        """Add the carried residual for ``name`` to ``delta`` (if any)."""
        res = self.residual.get(name)
        if res is None or res.numel() != delta.numel():
            return delta
        return delta + res.to(delta.device, torch.float32)

    def keep(self, name: str, dropped: torch.Tensor) -> None:
        """Store what was not sent this round."""
        if dropped.numel() == 0:
            self.residual.pop(name, None)
            return
        self.residual[name] = dropped.detach().to("cpu", self.dtype)

    def bytes(self) -> int:
        return int(sum(t.numel() * t.element_size() for t in self.residual.values()))

    def clear(self) -> None:
        self.residual.clear()


# =====================================================================================
# SPK2 — chunk-wise top-k + 2-bit values, the SparseLoCo configuration (arXiv 2508.15706)
# =====================================================================================
#
# Why a second container rather than a flag on SPK1: they are not the same object.
#
#   SPK1  global (per-tensor) top-k, values at bf16                       6.00 B/entry
#   SPK2  top-k per 4096-param chunk, values at 2 bits, per-chunk codebook  ~2.25 B/entry
#
# The paper's settings, which this follows:
#   * TOP-k is applied **per chunk**, not globally — "avoiding inefficient global TOP-k over
#     entire parameters" (§4). Chunk 4096 (64x64 grids for 2D parameters there; the
#     coordinator only has the flat vector, so a chunk is 4096 consecutive positions).
#   * 2-bit quantization of the selected values, "all selected values from the same tensor
#     together" (§4). Per *chunk* here for the same reason as above, and a 4096-value chunk
#     is a tighter distribution to fit than a whole tensor.
#   * The quantizer transmits a per-chunk table of 4 centroids, each the mean of the values
#     assigned to it. Intellect-1's statistical binning ([-6 sigma, 6 sigma] in 4 uniform bins)
#     leaves the outer two codes empty on top-k values, so a two-signed chunk instead gives
#     each sign two levels split at a Lloyd-Max threshold; see `quantise_2bit`.
#   * Error feedback subtracts the **dequantized** value (`e = e + delta - Q(topk(e))`), so
#     the quantization error is carried too, not only the sparsification error.
#
# The paper measures, at 3.12% density on 512M, R=8, H=15: loss 2.70 against 2.76 for dense
# DiLoCo, for 17.21 MB against 512.40 MB — and 2-bit costs "almost no performance" versus
# full precision (Table 7, Figure 3).
#
# Size at 657,787,392 parameters and density 2%: 160,592 chunks x (2m + m/4 + 8) bytes with
# m = 82 -> ~31 MB, against 79 MB for SPK1 and 1.26 GB dense.

SPK2_MAGIC = b"SPK2"
SPK2_CHUNK = 4096          # parameters per chunk; part of the wire contract
SPK2_LEVELS = 4            # 2 bits
SPK2_SIGMA = 6.0           # the [-6 sigma, 6 sigma] range the paper divides into bins
SPK2_HEADER = 4 + 5 * 4   # magic(4) + chunk, n_chunks, total, m_full, m_last (5 x uint32)


def spk2_chunk_entries(chunk_len: int, frac: float) -> int:
    """Entries one chunk sends: ``frac`` of its coordinates, at least one.

    The floor matters: a chunk of all-tiny values must still contribute, or error feedback
    would freeze it forever (a chunk that never sends can never grow its own residual).
    """
    n = int(chunk_len)
    return max(1, min(n, int(round(float(frac) * n))))


SPK2_LLOYD_ITERS = 3       # threshold refinements per sign; 3 costs what the old quantizer did


def _split_magnitudes(a, iters=SPK2_LLOYD_ITERS):
    """Two levels for one sign's magnitudes ``a`` → ``(is_large, small_mean, large_mean)``.

    Lloyd-Max for two levels: the threshold sits halfway between the two levels' means.
    Starting from the mean (already near that fixed point on the heavy-tailed side a top-k
    selection leaves) and moving the threshold ``iters`` times gets within a fraction of a
    percent of the converged error, at the cost of a few array sums on ~64 values.
    """
    t = float(a.mean()); total = float(a.sum())
    for _ in range(iters):
        big = a >= t; nb = int(big.sum())
        if nb == 0 or nb == a.size: break
        s_big = float(a[big].sum())
        t = 0.5 * ((total - s_big) / (a.size - nb) + s_big / nb)
    big = a >= t; nb = int(big.sum())
    if nb == 0 or nb == a.size:
        m = float(a.mean()); return np.ones(a.size, bool), m, m
    s_big = float(a[big].sum())
    return big, (total - s_big) / (a.size - nb), s_big / nb


def quantise_2bit(vals):
    """2-bit quantizer for one chunk's selected values → ``(codes, centroids)``.

    The values a chunk sends are its top-k by magnitude, so they form two clusters, one per
    sign, with nothing near zero. The statistical scheme below puts its inner bin edges at
    ``mu +- 3 sigma`` of those values, which they never reach: measured on top-128-of-4096
    chunks, codes 0 and 3 are never used and every value goes out as its sign's mean, i.e.
    one bit. Here each sign gets two of the four codes instead (code 0/1: large/small
    negative, 2/3: small/large positive), split by a per-sign Lloyd-Max threshold, and each
    code still transmits the mean of the values assigned to it. Same bytes, same decoder (it
    only looks codes up in the per-chunk table); a one-signed chunk, which has no sign split
    to exploit, keeps the statistical scheme.
    """
    v = np.asarray(vals, dtype=np.float32)
    neg = v < 0
    n_neg = int(neg.sum())
    if n_neg == 0 or n_neg == v.size:
        return _quantise_2bit_stat(v)
    codes = np.empty(v.size, dtype=np.uint8)
    big_n, n_small, n_big = _split_magnitudes(-v[neg])
    big_p, p_small, p_big = _split_magnitudes(v[~neg])
    codes[neg] = np.where(big_n, 0, 1)
    codes[~neg] = np.where(big_p, 3, 2)
    return codes, np.array([-n_big, -n_small, p_small, p_big], dtype=np.float32)


def _quantise_2bit_stat(vals):
    """Intellect-1 statistical 2-bit quantizer → ``(codes, centroids)``.

    Centre by the mean, split ``[mu - 6 sigma, mu + 6 sigma]`` into four uniform bins, and
    send the **centroid** of each bin rather than its edge: for a peaked distribution the
    centroid sits much closer to the mass than the geometric centre of the bin, which is the
    whole reason this scheme survives at 2 bits.
    """
    v = np.asarray(vals, dtype=np.float32)
    if v.size == 0:
        return np.zeros(0, np.uint8), np.zeros(SPK2_LEVELS, np.float32)
    mu = float(v.mean())
    # A constant chunk (or a single entry) has zero spread: give it a unit sigma so the bins
    # stay finite and every value lands in the middle bin, whose centroid is then the value.
    sd = float(v.std()) or 1.0
    edges = np.linspace(mu - SPK2_SIGMA * sd, mu + SPK2_SIGMA * sd, SPK2_LEVELS + 1)
    codes = np.clip(np.digitize(v, edges[1:-1]), 0, SPK2_LEVELS - 1).astype(np.uint8)
    cents = ((edges[:-1] + edges[1:]) * 0.5).astype(np.float32)
    for j in range(SPK2_LEVELS):
        sel = codes == j
        if sel.any():
            cents[j] = float(v[sel].mean())
    return codes, cents


def dequantise_2bit(codes, centroids):
    c = np.asarray(codes, dtype=np.int64)
    return np.asarray(centroids, dtype=np.float32)[c]


def pack_2bit(codes) -> bytes:
    """Four codes per byte, two bits each, low bits first. Wire contract with the server."""
    c = np.asarray(codes, dtype=np.uint8).reshape(-1)
    n = c.size
    padded = np.zeros(((n + 3) // 4) * 4, dtype=np.uint8)
    padded[:n] = c & 0b11
    q = padded.reshape(-1, 4)
    out = q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)
    return out.tobytes()


def unpack_2bit(raw: bytes, count: int):
    b = np.frombuffer(raw, dtype=np.uint8)
    codes = np.empty(b.size * 4, dtype=np.uint8)
    codes[0::4] = b & 0b11
    codes[1::4] = (b >> 2) & 0b11
    codes[2::4] = (b >> 4) & 0b11
    codes[3::4] = (b >> 6) & 0b11
    return codes[:count]


class SPK2Writer:
    """Build an SPK2 block from a flat delta fed in parameter-sized pieces.

    Chunks are aligned to the **flat server vector**, so a chunk normally straddles two
    parameters: the writer keeps a sub-chunk carry between calls and asserts that pieces
    arrive in the exact order the flat layout expects, which turns a layout regression into
    a loud error instead of a silently scrambled delta.

    ``residual`` is a flat bf16 buffer (or None). When given it is read into the chunk before
    selection and rewritten afterwards as ``d - dequantized`` — the paper's error feedback,
    which carries the quantization error as well as the sparsification error.
    """

    def __init__(self, total: int, frac: float, residual=None, chunk: int = SPK2_CHUNK):
        self.total = int(total)
        self.frac = float(frac)
        self.chunk = int(chunk)
        self.residual = residual
        self._carry = np.zeros(0, dtype=np.float32)
        self._carry_off = 0
        self._expected = 0
        self._parts = []
        self.n_chunks = 0
        self.entries = 0
        self.mass_in = 0.0        # sum |delta| fed in (after the residual)
        self.mass_sent = 0.0      # sum |dequantized value| actually transmitted
        self.sq_sel = 0.0         # sum of squares of the selected values
        self.sq_err = 0.0         # sum of squares of (selected - what the decoder rebuilds)
        self.m_full = spk2_chunk_entries(self.chunk, self.frac)
        self.m_last = 0

    def feed(self, delta_flat) -> None:
        v = np.asarray(delta_flat, dtype=np.float32).reshape(-1)
        if self._expected + v.size > self.total:
            raise ValueError(f"delta overruns the flat vector: {self._expected}+{v.size} > {self.total}")
        if self._carry.size:
            buf = np.concatenate((self._carry, v)); base = self._carry_off
        else:
            buf = v; base = self._expected
        off = 0
        while off + self.chunk <= buf.size:
            self._emit(base + off, buf[off:off + self.chunk])
            off += self.chunk
        self._carry = buf[off:].copy()
        self._carry_off = base + off
        self._expected += v.size

    @property
    def quant_error(self) -> float:
        """Relative L2 error of the 2-bit values against the selected ones, over the whole delta."""
        return (self.sq_err / self.sq_sel) ** 0.5 if self.sq_sel > 0 else 0.0

    def finish(self) -> bytes:
        if self._expected != self.total:
            raise ValueError(f"delta is {self._expected} params, expected {self.total}")
        if self._carry.size:
            self._emit(self._carry_off, self._carry)
            self._carry = np.zeros(0, dtype=np.float32)
        if self.m_last == 0:
            # total is an exact multiple of the chunk: the last chunk is a full one, and the
            # decoder has no other way to know that than being told.
            self.m_last = self.m_full
        head = (SPK2_MAGIC + struct.pack("<IIIII", self.chunk, self.n_chunks, self.total,
                                        self.m_full, self.m_last))
        return head + b"".join(self._parts)

    def _emit(self, start: int, chunk_vals) -> None:
        d = np.array(chunk_vals, dtype=np.float32, copy=True)   # never alias the caller's buffer
        n = d.size
        if self.residual is not None:
            d += np.asarray(self.residual[start:start + n], dtype=np.float32)
        self.mass_in += float(np.abs(d).sum())
        m = spk2_chunk_entries(n, self.frac)
        if m >= n:
            idx = np.arange(n, dtype=np.int64)
        else:
            idx = np.argpartition(-np.abs(d), m - 1)[:m].astype(np.int64)   # top-m by |value|
        idx.sort()                                    # ascending offsets: the decoder relies on it
        codes, cents = quantise_2bit(d[idx])
        cents = np.asarray(cents, dtype="<f2")        # what the block carries: the residual must
        deq = dequantise_2bit(codes, cents)           # subtract what the decoder will rebuild
        self.mass_sent += float(np.abs(deq).sum())
        sel = d[idx]; err = sel - deq
        self.sq_sel += float(np.dot(sel, sel)); self.sq_err += float(np.dot(err, err))
        if self.residual is not None:
            d[idx] -= deq
            self.residual[start:start + n] = d        # fp16 buffer: the documented precision
        if start + self.chunk > self.total:
            self.m_last = int(m)
        elif self.n_chunks == 0:
            self.m_full = int(m)                      # trust the first full chunk over the estimate
        self._parts.append(np.asarray(idx, dtype="<u2").tobytes())
        self._parts.append(pack_2bit(codes))
        self._parts.append(np.asarray(cents, dtype="<f2").tobytes())
        self.n_chunks += 1
        self.entries += int(m)


def decode_spk2(raw: bytes, model_size: int):
    """SPK2 → ``(global int64 indices, float32 values)``.

    The whole server side of the codec. Every reader downstream — scatter, norm, pairwise
    distance — already works from ``(indices, values)``, so nothing else has to know.
    """
    if raw[:4] != SPK2_MAGIC:
        raise ValueError(f"not an SPK2 block: {raw[:4]!r}")
    if len(raw) < SPK2_HEADER:
        raise ValueError("short SPK2 header")
    chunk, n_chunks, total, m_full, m_last = struct.unpack("<IIIII", raw[4:SPK2_HEADER])
    if total != model_size:
        raise ValueError(f"SPK2 block covers {total} params, expected {model_size}")
    if chunk <= 0 or n_chunks == 0:
        raise ValueError(f"bad SPK2 geometry: chunk={chunk} n_chunks={n_chunks}")
    want = (total + chunk - 1) // chunk
    if n_chunks != want:
        raise ValueError(f"SPK2 declares {n_chunks} chunks, {total} params needs {want}")
    pos = SPK2_HEADER
    idx_out = np.empty(n_chunks * max(1, m_full), dtype=np.int64)
    val_out = np.empty(n_chunks * max(1, m_full), dtype=np.float32)
    k = 0
    for c in range(n_chunks):
        start = c * chunk
        clen = min(chunk, total - start)
        m = m_last if c == n_chunks - 1 else m_full
        if not (1 <= m <= clen):
            raise ValueError(f"chunk {c}: m={m} does not fit {clen} coordinates")
        off_bytes = m * 2
        code_bytes = (m + 3) // 4
        need = off_bytes + code_bytes + SPK2_LEVELS * 2
        if len(raw) < pos + need:
            raise ValueError(f"chunk {c}: short block, {len(raw) - pos} bytes left, need {need}")
        offs = np.frombuffer(raw[pos:pos + off_bytes], dtype="<u2")
        codes = unpack_2bit(raw[pos + off_bytes:pos + off_bytes + code_bytes], m)
        cents = np.frombuffer(raw[pos + off_bytes + code_bytes:pos + need], dtype="<f2")
        pos += need
        if offs.size > 1 and not bool(np.all(offs[1:] > offs[:-1])):
            # Ascending is what makes the single range check below sufficient; without it a
            # block could hide an out-of-range offset anywhere but the last position.
            raise ValueError(f"chunk {c}: offsets are not ascending")
        if offs.size and int(offs[-1]) >= clen:
            raise ValueError(f"chunk {c}: offset {int(offs[-1])} outside {clen}")
        idx_out[k:k + m] = start + offs.astype(np.int64)
        val_out[k:k + m] = dequantise_2bit(codes, cents)
        k += m
    return torch.from_numpy(idx_out[:k].copy()), torch.from_numpy(val_out[:k].copy())
