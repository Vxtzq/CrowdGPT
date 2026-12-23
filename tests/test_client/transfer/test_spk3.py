"""SPK3 removes controls before SPK2 selection and preserves their FP32 bits."""

import gzip
import hashlib
import json
import os
import struct
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
    import torch
except ImportError as missing:
    raise unittest.SkipTest(str(missing))

from crowdgpt.client.transfer import delta_codec, delta_encode, sparse_delta, spk2, spk3


class TestProtectedControls(unittest.TestCase):
    def test_only_a_negotiated_task_uses_the_protected_container(self):
        model = torch.nn.Module()
        model.register_parameter("matrix", torch.nn.Parameter(torch.ones(8192)))
        model.register_parameter("gate", torch.nn.Parameter(torch.tensor(1.25e-8)))
        ref = torch.zeros(8193, dtype=torch.bfloat16)
        digest = hashlib.sha256(struct.pack("<II", 8192, 1)).hexdigest()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.multiple(spk3, MODEL=8193, COMPACT=8192, CONTROLS=1, SPAN_BYTES=8, PREFIX=20, LAYOUT=digest),
            patch.object(delta_encode.storage, "_state_dir", return_value=tmp),
            patch.object(delta_codec, "SPARSE_CONTAINER", "sk2"),
            patch.dict(os.environ, CROWDGPT_DELTA_CODEC=""),
            patch.dict(sparse_delta._SPARSE, cfg=None, residual=None, feedback=None),
            patch.dict(delta_codec._SERVER_CODEC, codec="sparse", frac=0.0625),
        ):

            def encode(extra):
                return delta_encode.encode(model, ref, None, {}, extra, lambda *args: None)

            for extra, magic in [({}, b"SPK2"), ({"controlCodec": spk3.TAG}, b"SPK3")]:
                path, _, meta = encode(extra)
                with gzip.open(path, "rb") as f:
                    hdr = json.loads(f.read(struct.unpack("<I", f.read(4))[0]))
                    block = f.read()
                self.assertEqual(hdr, meta)
                self.assertEqual(block[:4], magic)
                self.assertEqual(len(block), meta["baseBytes"])
            with self.assertRaises(ValueError):
                encode({"controlCodec": "unknown"})

    def test_tiny_delta_survives_and_matrix_coordinates_are_compact(self):
        model = torch.nn.Module()
        model.register_parameter("left", torch.nn.Parameter(torch.ones(8192)))
        model.register_parameter("gate", torch.nn.Parameter(torch.tensor(-1.25e-8)))
        model.register_parameter("norm", torch.nn.Parameter(torch.arange(4).float()))
        model.register_parameter("right", torch.nn.Parameter(torch.ones(8192) * 2))
        ref = torch.zeros(16389, dtype=torch.bfloat16)
        cfg = SimpleNamespace(frac=1 / 16)
        expected = struct.pack("<IIII", 8192, 1, 8193, 4)
        with patch.multiple(
            spk3,
            MODEL=16389,
            COMPACT=16384,
            CONTROLS=5,
            SPAN_BYTES=16,
            PREFIX=44,
            LAYOUT=hashlib.sha256(expected).hexdigest(),
        ):
            with self.assertRaises(ValueError):
                sparse_delta._spk2_base_block(model, ref, cfg, np.zeros(len(ref)), protect=True)
            with self.assertRaises(ValueError):
                sparse_delta._spk2_base_block(model, ref, SimpleNamespace(frac=0.125), None, protect=True)
            block, stats = sparse_delta._spk2_base_block(model, ref, cfg, None, protect=True)
            self.assertEqual(len(block), spk3.block_bytes())
            ranges, controls, scale = spk3.unpack(block, len(ref))
            self.assertEqual(ranges, [(8192, 1), (8193, 4)])
            self.assertEqual(scale, 1)
            np.testing.assert_array_equal(controls, np.array([-1.25e-8, 0, 1, 2, 3], "<f4"))
            self.assertEqual(stats["emitted"], 1029)
            ix, values = spk2.decode_spk2(block[spk3.PREFIX :], spk3.COMPACT)
            np.testing.assert_array_equal(values, np.where(np.asarray(ix) < 8192, 1.0, 2.0))
        legacy, _ = sparse_delta._spk2_base_block(model, ref, cfg, None)
        self.assertEqual(legacy[:4], b"SPK2")
