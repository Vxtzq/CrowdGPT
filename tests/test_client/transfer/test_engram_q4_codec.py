"""Tests for 4-bit (q4) engram delta codec, capability negotiation, and version bump.

Covers:
1. Rolling-upgrade safety:
   - Defaults to ``bf16`` when the coordinator omits ``targetEngramCodec`` (old server).
   - Switches to ``q4`` when ``crossCheck.targetEngramCodec == "q4"``.
   - Honors explicit ``CROWDGPT_ENGRAM_CODEC`` local override over server instruction.
   - Advertises ``X-Client-Engram-Codec: q4`` on both task and submit headers.
   - Includes ``engramCodec`` in both gzip header JSON and chunked-upload init metadata.
2. Row-major per-128-block symmetric q4 encoder:
   - Wire size (`792 B/row` at `dim=1536`, `3.88x` smaller than bf16) and odd/arbitrary dims.
   - Backward compatibility of `_engram_sparse_delta(table, iew)` default `codec="bf16"`.
   - Accuracy (`cos > 0.99`), multi-chunk (`> 4096` rows), zero-row handling, and
     streaming gzip container layout via `dense_delta._write_gzip_delta`.
"""

from __future__ import annotations

import ast
import gzip
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:  # not in the stdlib-only CI job; the encoding tests skip there, the negotiation ones still run
    import numpy as np
except ImportError:
    np = None

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from support.client_files import module_source  # noqa: E402


def _stub_client():
    from support import stub_client as base
    return base.client


def _source(module, name):
    """Source of a top-level function in the repo's package module. Not inspect.getsource on the stub
    client: that is a copy in a temp folder test_coordinator_rejected deletes when its own tests end."""
    src = module_source(module)
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(src, node)


def _real_client():
    from support.real_client import _REAL
    return _REAL[0] if _REAL else None


def _ref_decode_q4(raw: bytes, n_rows: int, dim: int) -> np.ndarray:
    """Independent NumPy reference decoder matching server.py:_decode_engram_q4_rows."""
    n_blocks = (dim + 127) // 128
    packed_bytes = (dim + 1) // 2
    scale_len = n_blocks * 2
    row_bytes = scale_len + packed_bytes
    assert len(raw) == n_rows * row_bytes, f"{len(raw)} != {n_rows * row_bytes}"
    if n_rows == 0:
        return np.empty((0, dim), dtype=np.float32)
    mat = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, row_bytes)
    scales = np.ascontiguousarray(mat[:, :scale_len]).view("<f2").astype(np.float32)
    packed = mat[:, scale_len:]
    low = (packed & 0x0F).astype(np.int16) - 8
    high = ((packed >> 4) & 0x0F).astype(np.int16) - 8
    q = np.stack((low, high), axis=2).reshape(n_rows, packed_bytes * 2)[:, :dim]
    q = np.clip(q, -7, 7).astype(np.float32)
    scales_col = np.repeat(scales, 128, axis=1)[:, :dim]
    return q * scales_col


class EngramQ4NegotiationTests(unittest.TestCase):
    """Stdlib-safe negotiation and contract tests (no torch required)."""

    @classmethod
    def setUpClass(cls):
        cls.client = _stub_client()

    def setUp(self):
        self.codec = self.client.delta_codec
        self._saved_codec = dict(self.codec._SERVER_CODEC)
        self.codec._SERVER_CODEC.update({"codec": None, "frac": None, "engram_codec": None})

    def tearDown(self):
        self.codec._SERVER_CODEC.clear()
        self.codec._SERVER_CODEC.update(self._saved_codec)

    def test_headers_advertise_engram_q4_capability(self):
        self.assertEqual(self.codec.ENGRAM_CODEC_CAPABILITY, "q4")
        hw_src = _source("client_headers", "_hardware_headers")
        self.assertIn('"X-Client-Engram-Codec": delta_codec.ENGRAM_CODEC_CAPABILITY', hw_src)
        run_src = _source("rounds", "run_single_round_wrapper")
        self.assertIn('h["X-Client-Engram-Codec"] = delta_codec.ENGRAM_CODEC_CAPABILITY', run_src)
        encode_src = _source("delta_encode", "encode")
        self.assertIn('"engramCodec": _engram_codec', encode_src)

    def test_effective_engram_codec_defaults_to_bf16_for_old_servers(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CROWDGPT_ENGRAM_CODEC", None)
            self.assertEqual(self.codec._effective_engram_codec(), "bf16")

    def test_parse_task_meta_switches_engram_codec_and_resets_cleanly(self):
        logs = []
        emit = lambda kind, msg: logs.append((kind, msg))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CROWDGPT_ENGRAM_CODEC", None)
            md_q4 = {
                "taskId": "t1", "globalStep": 100,
                "crossCheck": {
                    "enabled": True, "targetSeed": 1, "targetLocalSteps": 500,
                    "targetBatchSize": 2, "targetAccumSteps": 8, "targetAutocast": "bf16",
                    "targetDeltaCodec": "sparse", "targetSparseFrac": 0.125,
                    "targetEngramCodec": "q4",
                },
            }
            self.client.task_meta._parse_task_meta(md_q4, emit)
            self.assertEqual(self.codec._effective_engram_codec(), "q4")
            self.assertTrue(any("engram q4" in m for _, m in logs))

            # Old coordinator omitting targetEngramCodec -> safe fallback to bf16
            md_old = {
                "taskId": "t2", "globalStep": 101,
                "crossCheck": {
                    "enabled": True, "targetSeed": 2, "targetLocalSteps": 500,
                    "targetBatchSize": 2, "targetAccumSteps": 8, "targetAutocast": "bf16",
                    "targetDeltaCodec": "sparse", "targetSparseFrac": 0.03125,
                },
            }
            self.client.task_meta._parse_task_meta(md_old, emit)
            self.assertEqual(self.codec._effective_engram_codec(), "bf16")

    def test_local_env_override_wins_over_server(self):
        self.codec._SERVER_CODEC["engram_codec"] = "q4"
        with mock.patch.dict(os.environ, {"CROWDGPT_ENGRAM_CODEC": "bf16"}):
            self.assertEqual(self.codec._effective_engram_codec(), "bf16")
        self.codec._SERVER_CODEC["engram_codec"] = None
        with mock.patch.dict(os.environ, {"CROWDGPT_ENGRAM_CODEC": "q4"}):
            self.assertEqual(self.codec._effective_engram_codec(), "q4")
        # Invalid env falls back to server choice
        self.codec._SERVER_CODEC["engram_codec"] = "q4"
        with mock.patch.dict(os.environ, {"CROWDGPT_ENGRAM_CODEC": "bogus"}):
            self.assertEqual(self.codec._effective_engram_codec(), "q4")


class EngramQ4EncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = _real_client()

    def setUp(self):
        if self.client is None:
            self.skipTest("torch is not installed")

    def test_row_bytes_and_odd_dims(self):
        import torch

        self.assertEqual(self.client.engram_delta._engram_q4_row_bytes(1536), 792)
        self.assertEqual(self.client.engram_delta._engram_q4_row_bytes(128), 66)
        self.assertEqual(self.client.engram_delta._engram_q4_row_bytes(129), 69)
        self.assertEqual(self.client.engram_delta._engram_q4_row_bytes(1), 3)
        torch.manual_seed(11)
        for dim in (1, 3, 4, 7, 127, 128, 129, 255, 257, 1536):
            rows = torch.randn(4, dim, dtype=torch.float32) * 0.03
            enc = self.client.engram_delta._engram_q4_encode_rows(rows)
            self.assertEqual(enc.dtype, np.uint8)
            self.assertEqual(enc.shape, (4, self.client.engram_delta._engram_q4_row_bytes(dim)))
            dec = _ref_decode_q4(enc.tobytes(), 4, dim)
            cos = float(np.dot(rows.numpy().ravel(), dec.ravel()) / (
                np.linalg.norm(rows.numpy()) * np.linalg.norm(dec) + 1e-12
            ))
            self.assertGreater(cos, 0.985, f"dim={dim} cos={cos}")

    def test_engram_sparse_delta_default_keeps_bf16_and_q4_shrinks(self):
        import torch

        torch.manual_seed(0)
        rows, dim = 64, 1536
        before = torch.zeros(rows, dim, dtype=torch.bfloat16)
        table = torch.zeros(rows, dim, dtype=torch.float32)
        changed = [2, 5, 19, 41, 63]
        table[changed] = torch.randn(len(changed), dim) * 0.02

        # Default (bf16) preserves exact legacy return shape/dtype
        idx_bf, val_bf = self.client.engram_delta._engram_sparse_delta(table, before)
        self.assertEqual(sorted(int(i) for i in idx_bf), changed)
        self.assertEqual(val_bf.dtype, np.uint16)
        self.assertEqual(val_bf.shape, (len(changed), dim))

        # q4 selects the exact same rows at 3.88x smaller payload with cos > 0.99
        idx_q4, val_q4 = self.client.engram_delta._engram_sparse_delta(table, before, codec="q4")
        self.assertTrue(np.array_equal(idx_bf, idx_q4))
        self.assertEqual(val_q4.dtype, np.uint8)
        self.assertEqual(val_q4.shape, (len(changed), 792))
        dec = _ref_decode_q4(val_q4.tobytes(), len(changed), dim)
        ref = table[idx_q4.tolist()].numpy()
        cos = float(np.dot(ref.ravel(), dec.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(dec)))
        self.assertGreater(cos, 0.99)

    def test_zero_changed_rows_and_multichunk_q4(self):
        import torch

        # Unchanged table -> empty uint8 array
        empty_t = torch.zeros(16, 128, dtype=torch.float32)
        empty_b = torch.zeros(16, 128, dtype=torch.bfloat16)
        idx0, val0 = self.client.engram_delta._engram_sparse_delta(empty_t, empty_b, codec="q4")
        self.assertEqual(len(idx0), 0)
        self.assertEqual(val0.dtype, np.uint8)
        self.assertEqual(val0.shape[0], 0)

        # > 4096 rows exercises chunked encoding loop
        torch.manual_seed(5)
        n = 4200
        table = torch.randn(n, 128, dtype=torch.float32) * 0.01
        before = torch.zeros(n, 128, dtype=torch.bfloat16)
        idx, val = self.client.engram_delta._engram_sparse_delta(table, before, frac=1.0, codec="q4")
        self.assertGreater(len(idx), 4096)
        self.assertEqual(val.shape, (len(idx), 66))
        dec = _ref_decode_q4(val.tobytes(), len(idx), 128)
        ref = table[idx.tolist()].numpy()
        cos = float(np.dot(ref.ravel(), dec.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(dec)))
        self.assertGreater(cos, 0.99)

    def test_write_gzip_delta_streams_q4_tail(self):
        import torch

        torch.manual_seed(3)
        dim = 1536
        table = torch.zeros(32, dim, dtype=torch.float32)
        before = torch.zeros(32, dim, dtype=torch.bfloat16)
        table[[1, 9, 20]] = torch.randn(3, dim) * 0.05
        si, sv = self.client.engram_delta._engram_sparse_delta(table, before, codec="q4")
        base_block = b"SPK2FAKEBLOCK"
        pl = json.dumps({
            "taskId": "t1", "baseCodec": "sparse", "baseBytes": len(base_block),
            "hasEngram": True, "engramSparseCount": len(si), "engramCodec": "q4",
        }).encode()
        hdr = struct.pack("<I", len(pl)) + pl
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "delta.gz"
            self.client.dense_delta._write_gzip_delta(str(p), hdr, base_block, (si, sv))
            raw = gzip.decompress(p.read_bytes())
        ml = struct.unpack("<I", raw[:4])[0]
        meta = json.loads(raw[4:4 + ml].decode())
        self.assertEqual(meta["engramCodec"], "q4")
        off = 4 + ml
        self.assertEqual(raw[off:off + len(base_block)], base_block)
        off += len(base_block)
        idx_len = len(si) * 4
        got_idx = np.frombuffer(raw[off:off + idx_len], dtype=np.uint32)
        self.assertTrue(np.array_equal(got_idx, si))
        off += idx_len
        q4_tail = raw[off:]
        self.assertEqual(len(q4_tail), len(si) * 792)
        dec = _ref_decode_q4(q4_tail, len(si), dim)
        self.assertTrue(np.all(np.isfinite(dec)))

        # A 0-row q4 tail has 2D shape (0, row_bytes); _write_gzip_delta must write an empty tail cleanly.
        si0, sv0 = self.client.engram_delta._engram_sparse_delta(
            torch.zeros(16, dim, dtype=torch.float32),
            torch.zeros(16, dim, dtype=torch.bfloat16),
            codec="q4",
        )
        self.assertEqual(sv0.shape, (0, 792))
        with tempfile.TemporaryDirectory() as tmp:
            p0 = Path(tmp) / "delta-empty-q4.gz"
            self.client.dense_delta._write_gzip_delta(str(p0), hdr, base_block, (si0, sv0))
            raw0 = gzip.decompress(p0.read_bytes())
        self.assertEqual(raw0, hdr + base_block)


if __name__ == "__main__":
    unittest.main()
