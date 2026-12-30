"""1-bit delta container."""
import os, struct, zlib
import numpy as np

from crowdgpt.client.transfer import dense_delta


def _ngd1_frame(n, scales_f16, packed_bits):
    """One NGD1 frame: magic, (count, block) header, fp16 block scales, sign bits, zlib.

    ``bitorder="little"`` packing and the 1024-param block size are a wire contract with the
    coordinator's decoder; change both sides together. Kept free of numpy so the layout is
    testable without the training stack.
    """
    return zlib.compress(b"NGD1" + struct.pack("<QI", n, 1024) + scales_f16 + packed_bits, 6)

def _ngd1_compress(values):
    """1-bit signs + per-1024 fp16 mean-abs scale + zlib (server-compatible)."""
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    n = int(arr.size)
    nb = max(1, (n + 1023) // 1024)
    padded = np.zeros(nb * 1024, dtype=np.float32)
    padded[:n] = arr
    matrix = padded.reshape(nb, 1024)
    # The last block is zero-padded: divide by its real length or its scale comes out short.
    counts = np.full(nb, 1024, dtype=np.float64)
    counts[-1] = n - (nb - 1) * 1024
    scales = (np.abs(matrix).sum(axis=1) / counts).astype(np.float16)
    bits = (matrix >= 0).astype(np.uint8)
    packed = np.packbits(bits.reshape(-1), bitorder="little").tobytes()
    return _ngd1_frame(n, scales.tobytes(), packed)

def _write_delta_file_ngd1(path, header_bytes, model, iw_bf16, piece=4_000_000):
    """Framed 1-bit container (NGD2). Only used when no engram tail is present."""
    frames = []
    for _, offset, param, mod in dense_delta._iter_server_params(
        model, iw_bf16, free_params=True, error_prefix="ngd1 delta"
    ):
        for delta in dense_delta._iter_param_delta_slices(param, iw_bf16, offset, mod, chunk=piece):
            frames.append(_ngd1_compress(delta.numpy()))
    total = int(iw_bf16.numel())
    with open(path, 'wb') as f:
        f.write(header_bytes)
        f.write(b"NGD2" + struct.pack("<QI", total, len(frames)))
        for frame in frames:
            f.write(struct.pack("<I", len(frame)))
            f.write(frame)
    return os.path.getsize(path)
