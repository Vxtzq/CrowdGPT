"""Task encoding drops the unused per-process sparse residual buffer."""

import gzip
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
    import torch
except ImportError as missing:
    raise unittest.SkipTest(str(missing))

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _tiny_model():
    model = torch.nn.Module()
    model.register_parameter("matrix", torch.nn.Parameter(torch.linspace(-1.0, 1.0, 8192)))
    model.register_parameter("gate", torch.nn.Parameter(torch.tensor(0.25)))
    return model


def _read_block(path):
    with gzip.open(path, "rb") as f:
        hdr_len = struct.unpack("<I", f.read(4))[0]
        meta = json.loads(f.read(hdr_len))
        block = f.read()
    return meta, block


class TestDeltaEncodeNoResidual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from support.real_client import _REAL

        if _REAL is None:
            raise unittest.SkipTest("real client stack (torch/numpy/requests) not available")
        cls.client = _REAL[0]
        cls.delta_codec = cls.client.delta_codec
        cls.delta_encode = cls.client.delta_encode
        cls.sparse_delta = cls.client.sparse_delta
        from crowdgpt.client.transfer import sparse, spk2, spk3

        cls.sparse = sparse
        cls.spk2 = spk2
        cls.spk3 = spk3

    def test_spk2_and_spk3_encode_without_allocating_residual_and_match_zero_residual(self):
        model = _tiny_model()
        ref = torch.zeros(8193, dtype=torch.bfloat16)
        cfg = self.sparse.SparseConfig(frac=0.0625, error_feedback=True)
        digest = hashlib.sha256(struct.pack("<II", 8192, 1)).hexdigest()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.multiple(self.spk3, MODEL=8193, COMPACT=8192, CONTROLS=1, SPAN_BYTES=8, PREFIX=20, LAYOUT=digest),
            patch.object(self.delta_encode.storage, "_state_dir", return_value=tmp),
            patch.object(self.delta_codec, "SPARSE_CONTAINER", "sk2"),
            patch.dict(os.environ, CROWDGPT_DELTA_CODEC=""),
            patch.dict(self.sparse_delta._SPARSE, cfg=None, key=("unset",), residual=None, feedback=None),
            patch.dict(self.delta_codec._SERVER_CODEC, codec="sparse", frac=0.0625),
        ):
            expected_spk2, _ = self.sparse_delta._spk2_base_block(
                model, ref, cfg, np.zeros(ref.numel(), dtype=np.float16)
            )
            expected_spk3, _ = self.sparse_delta._spk2_base_block(
                model, ref, cfg, np.zeros(self.spk3.COMPACT, dtype=np.float16), protect=True
            )

            path1, _, _ = self.delta_encode.encode(model, ref, None, {}, {}, lambda *_: None)
            path2, _, _ = self.delta_encode.encode(model, ref, None, {}, {}, lambda *_: None)
            path3, _, _ = self.delta_encode.encode(
                model, ref, None, {}, {"controlCodec": self.spk3.TAG}, lambda *_: None
            )

            _, block1 = _read_block(path1)
            _, block2 = _read_block(path2)
            _, block3 = _read_block(path3)

            self.assertEqual(block1, expected_spk2)
            self.assertEqual(block2, expected_spk2)
            self.assertEqual(block3, expected_spk3)
            self.assertIsNone(self.sparse_delta._SPARSE["residual"])

    def test_sk1_encode_leaves_feedback_empty_and_matches_fresh_feedback(self):
        model = _tiny_model()
        ref = torch.zeros(8193, dtype=torch.bfloat16)
        cfg = self.sparse.SparseConfig(frac=0.0625, error_feedback=True)
        expected_sk1, _ = self.sparse_delta._sparse_base_block(model, ref, cfg, self.sparse.ErrorFeedback())

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(self.delta_encode.storage, "_state_dir", return_value=tmp),
            patch.object(self.delta_codec, "SPARSE_CONTAINER", "sk1"),
            patch.dict(os.environ, CROWDGPT_DELTA_CODEC=""),
            patch.dict(self.sparse_delta._SPARSE, cfg=None, key=("unset",), residual=None, feedback=None),
            patch.dict(self.delta_codec._SERVER_CODEC, codec="sparse", frac=0.0625),
        ):
            path, _, _ = self.delta_encode.encode(model, ref, None, {}, {}, lambda *_: None)
            _, block = _read_block(path)
            self.assertEqual(block, expected_sk1)
            self.assertIsNone(self.sparse_delta._SPARSE["residual"])
            self.assertEqual(self.sparse_delta._SPARSE["feedback"].bytes(), 0)

    def test_sparse_base_block_accepts_none_feedback(self):
        model = _tiny_model()
        ref = torch.zeros(8193, dtype=torch.bfloat16)
        cfg = self.sparse.SparseConfig(frac=0.0625, error_feedback=True)
        block, stats = self.sparse_delta._sparse_base_block(model, ref, cfg, None)
        self.assertEqual(stats["feedbackBytes"], 0)
        self.assertEqual(block[:4], self.sparse.MAGIC)

    def test_reset_feedback_releases_residual_reference(self):
        with patch.dict(self.sparse_delta._SPARSE, residual=np.ones(16, dtype=np.float16)):
            self.sparse_delta._sparse_reset_feedback()
            self.assertIsNone(self.sparse_delta._SPARSE["residual"])

    def test_spk2_fallback_without_writer_skips_feedback_when_residual_is_none(self):
        model = _tiny_model()
        ref = torch.zeros(8193, dtype=torch.bfloat16)
        cfg = self.sparse.SparseConfig(frac=0.0625, error_feedback=True)
        fb = self.sparse.ErrorFeedback()
        with (
            patch.dict(self.sparse_delta._SPARSE, feedback=fb),
            patch("crowdgpt.client.transfer.spk2", SimpleNamespace()),
        ):
            block, stats = self.sparse_delta._spk2_base_block(model, ref, cfg, None)
        self.assertEqual(block[:4], self.sparse.MAGIC)
        self.assertEqual(stats["feedbackBytes"], 0)
        self.assertEqual(fb.bytes(), 0)


if __name__ == "__main__":
    unittest.main()
