"""SPK3 for Crowd v1.7. FP32 controls, then SPK2 over the remaining coordinates.

The receiver checks every span against the digest of the server layout. Layout
changes require a new identifier. 'scale' is reserved for server-side clipping.
"""

import hashlib
import math
import struct

import numpy as np

MODEL = 661_049_233
CONTROLS = 151_441
COMPACT = MODEL - CONTROLS
MAGIC = b"SPK3"
TAG = "v17-fp32-1"
LAYOUT = "4c422274e2b2d4f754664c1a5d03599ed083872ca3251a007f655e26cd8095ab"
META = struct.Struct("<4sf")
SPAN_BYTES = 124 * 8
PREFIX = META.size + SPAN_BYTES + 4 * CONTROLS
MAX_CONTROL_SIZE = 6144


def block_bytes():
    """SPK3 prefix, 24-byte SPK2 header and full 4096-element chunks at 1/16."""
    chunks, tail = divmod(COMPACT, 4096)
    if tail:
        raise ValueError("unexpected partial SPK3 chunk")
    return PREFIX + 24 + chunks * (256 * 2 + 64 + 8)


def layout_bytes(ranges):
    raw = b"".join(struct.pack("<II", start, size) for start, size in ranges)
    if len(raw) != SPAN_BYTES or hashlib.sha256(raw).hexdigest() != LAYOUT:
        raise ValueError("unrecognized SPK3 control layout")
    return raw


def pack(ranges, parts, compact):
    spans = layout_bytes(ranges)
    if len(parts) != len(ranges) or any(x.size != n for x, (_, n) in zip(parts, ranges)):
        raise ValueError("wrong control sizes")
    data = np.concatenate(parts).astype("<f4", copy=False)
    if not np.isfinite(data).all():
        raise ValueError("nonfinite SPK3 controls")
    return META.pack(MAGIC, 1.0) + spans + data.tobytes() + compact


def unpack(raw, model_size):
    if model_size != MODEL or len(raw) < PREFIX:
        raise ValueError("wrong SPK3 model or short prefix")
    magic, scale = META.unpack_from(raw)
    if magic != MAGIC or not (0 < scale <= 1):
        raise ValueError("bad SPK3 header")
    spans = raw[META.size : META.size + SPAN_BYTES]
    if hashlib.sha256(spans).hexdigest() != LAYOUT:
        raise ValueError("SPK3 layout mismatch")
    controls = np.frombuffer(raw, "<f4", CONTROLS, META.size + SPAN_BYTES).copy()
    if not np.isfinite(controls).all():
        raise ValueError("nonfinite SPK3 controls")
    return list(struct.iter_unpack("<II", spans)), controls, scale


def clip(raw, factor):
    if not math.isfinite(factor) or not 0 < factor <= 1:
        raise ValueError("bad SPK3 clip")
    return META.pack(MAGIC, factor) + raw[META.size :]


def segments(ranges):
    """Yield (full start, full end, source start, is_control) in model order."""
    pos = removed = 0
    for start, size in ranges:
        if start > pos:
            yield pos, start, pos - removed, False
        yield start, start + size, removed, True
        removed += size
        pos = start + size
    if pos < MODEL:
        yield pos, MODEL, pos - removed, False
