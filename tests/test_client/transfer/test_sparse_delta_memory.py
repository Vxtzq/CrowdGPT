"""Regression tests for bounded-memory chunked feeding and shared delta encoding."""
import gzip
import io
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import numpy as np
    import torch
    import torch.nn as nn
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch and numpy: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from crowdgpt.client.transfer import dense_delta, ngd1, sparse, sparse_delta, spk2  # noqa: E402


class _TinyModel(nn.Module):
    def __init__(self, wte_rows=64, dim=32, extra=256):
        super().__init__()
        self.wte = nn.Embedding(wte_rows, dim)
        self.proj = nn.Linear(dim, extra, bias=False)


class SparseDeltaChunkedFeedTests(unittest.TestCase):
    def test_spk2_chunked_streaming_is_bit_identical_and_bounds_feed_slice_size(self):
        torch.manual_seed(11)
        model = _TinyModel(wte_rows=128, dim=64, extra=96)  # wte=8192, proj=6144, total=14336
        before_params = {n: p.detach().clone() for n, p in model.named_parameters()}
        iw_bf16 = torch.cat([p.detach().reshape(-1) for _, p in model.named_parameters()]).to(torch.bfloat16)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        after_params = {n: p.detach().clone() for n, p in model.named_parameters()}
        cfg = sparse.SparseConfig(frac=0.0625, error_feedback=True)

        # Reference: single-piece feed (chunk larger than every tensor)
        res_ref = np.zeros(iw_bf16.numel(), dtype=np.float16)
        with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 10 ** 9):
            blk_ref, stats_ref = sparse_delta._spk2_base_block(model, iw_bf16, cfg, res_ref)

        # Streamed: force multi-slice streaming over wte and proj (non-multiple chunk size too)
        res_stream = np.zeros(iw_bf16.numel(), dtype=np.float16)
        seen_sizes = []
        real_feed = spk2.SPK2Writer.feed

        def spy_feed(writer, arr):
            seen_sizes.append(int(arr.size))
            return real_feed(writer, arr)

        with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 1500), \
             mock.patch.object(spk2.SPK2Writer, "feed", spy_feed):
            blk_stream, stats_stream = sparse_delta._spk2_base_block(model, iw_bf16, cfg, res_stream)

        self.assertEqual(blk_stream, blk_ref)
        self.assertEqual(stats_stream, stats_ref)
        self.assertTrue(np.array_equal(res_stream, res_ref))
        self.assertTrue(seen_sizes and max(seen_sizes) <= 1500, seen_sizes)
        # In-place subtraction must never mutate CPU float32 model parameters.
        for n, p in model.named_parameters():
            self.assertTrue(torch.equal(p.detach(), after_params[n]), n)
            self.assertFalse(torch.equal(p.detach(), before_params[n]), n)

    def test_sk1_chunked_iw_subtraction_matches_unchunked_and_preserves_cpu_fp32_weights(self):
        torch.manual_seed(17)
        model = _TinyModel(wte_rows=64, dim=32, extra=48)
        iw_bf16 = torch.cat([p.detach().reshape(-1) for _, p in model.named_parameters()]).to(torch.bfloat16)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        after_params = {n: p.detach().clone() for n, p in model.named_parameters()}
        cfg = sparse.SparseConfig(frac=0.05, error_feedback=False)

        with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 10 ** 9):
            blk_ref, stats_ref = sparse_delta._sparse_base_block(model, iw_bf16, cfg, None)
        with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 500):
            blk_chunk, stats_chunk = sparse_delta._sparse_base_block(model, iw_bf16, cfg, None)

        self.assertEqual(blk_chunk, blk_ref)
        self.assertEqual(stats_chunk, stats_ref)
        for n, p in model.named_parameters():
            self.assertTrue(torch.equal(p.detach(), after_params[n]), n)

    def test_sk1_inplace_feedback_preserves_sent_values_at_partial_and_full_density(self):
        torch.manual_seed(19)
        for frac in (0.25, 1.0):
            with self.subTest(frac=frac):
                model = _TinyModel(wte_rows=32, dim=16, extra=24)
                iw_bf16 = torch.cat([p.detach().reshape(-1) for _, p in model.named_parameters()]).to(torch.bfloat16)
                with torch.no_grad():
                    for p in model.parameters():
                        p.add_(torch.randn_like(p) * 0.05)
                expected_delta = (
                    torch.cat([p.detach().reshape(-1).float() for _, p in model.named_parameters()])
                    - iw_bf16.float()
                )
                fb = sparse.ErrorFeedback()
                cfg = sparse.SparseConfig(frac=frac, error_feedback=True)
                blk, stats = sparse_delta._sparse_base_block(model, iw_bf16, cfg, fb)
                idx, vals, total = sparse.decode_block(blk)
                self.assertEqual(total, iw_bf16.numel())
                rebuilt = torch.zeros(total, dtype=torch.float32)
                rebuilt[torch.from_numpy(idx.astype(np.int64))] = torch.from_numpy(vals)
                res_flat = torch.cat([fb.residual[n].float() for n, _ in model.named_parameters()])
                # Sent + carried residual must reconstruct the full delta (up to bf16 rounding).
                self.assertTrue(torch.allclose(rebuilt + res_flat, expected_delta, atol=2e-3))
                if frac == 1.0:
                    # Full density: select() aliases d; sent values must not be zeroed and residual must be zero.
                    self.assertGreater(float(rebuilt.abs().sum()), 0.0)
                    self.assertTrue(torch.all(res_flat == 0.0))
                else:
                    self.assertGreater(float(res_flat.abs().sum()), 0.0)
                    # Round 2 with zero new delta must drain carried residual via feedback.correct().
                    zero_model = _TinyModel(wte_rows=32, dim=16, extra=24)
                    with torch.no_grad():
                        off = 0
                        for _, p in zero_model.named_parameters():
                            n = p.numel()
                            p.copy_(iw_bf16[off:off + n].float().view_as(p))
                            off += n
                    blk2, _ = sparse_delta._sparse_base_block(zero_model, iw_bf16, cfg, fb)
                    idx2, vals2, _ = sparse.decode_block(blk2)
                    rebuilt2 = torch.zeros(total, dtype=torch.float32)
                    rebuilt2[torch.from_numpy(idx2.astype(np.int64))] = torch.from_numpy(vals2)
                    res2 = torch.cat([fb.residual[n].float() for n, _ in zero_model.named_parameters()])
                    self.assertGreater(float(rebuilt2.abs().sum()), 0.0)
                    self.assertTrue(torch.allclose(rebuilt2 + res2, res_flat, atol=2e-3))
                self.assertGreater(stats["massSent"], 0.0)

    def test_spk2_lora_and_spk3_control_paths_match_under_small_chunk(self):
        from crowdgpt.client.training.paradigms.relora import LoRALinear
        from crowdgpt.client.transfer import spk3

        class _LoRAModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.wte = nn.Embedding(64, 32)
                self.lin = LoRALinear(nn.Linear(32, 48, bias=False), rank=2)

        torch.manual_seed(23)
        model = _LoRAModel()
        with torch.no_grad():
            model.lin.A.normal_(0.0, 0.25)
            model.lin.B.normal_(0.0, 0.25)
        iw_bf16 = torch.cat([
            model.wte.weight.detach().reshape(-1),
            model.lin.base.weight.detach().reshape(-1),
        ]).to(torch.bfloat16)
        with torch.no_grad():
            model.wte.weight.add_(0.03)
        base_before = model.lin.base.weight.detach().clone()
        cfg = sparse.SparseConfig(frac=0.0625, error_feedback=False)

        seen_lora_sizes = []
        real_feed = spk2.SPK2Writer.feed

        def spy_feed(writer, arr):
            seen_lora_sizes.append(int(arr.size))
            return real_feed(writer, arr)

        with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 10 ** 9):
            blk_ref, stats_ref = sparse_delta._spk2_base_block(model, iw_bf16, cfg, None)
        with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 300), \
             mock.patch.object(spk2.SPK2Writer, "feed", spy_feed):
            blk_chunk, stats_chunk = sparse_delta._spk2_base_block(model, iw_bf16, cfg, None)

        self.assertEqual(blk_chunk, blk_ref)
        self.assertEqual(stats_chunk, stats_ref)
        self.assertTrue(seen_lora_sizes and max(seen_lora_sizes) <= 300, seen_lora_sizes)
        self.assertTrue(torch.equal(model.lin.base.weight.detach(), base_before))
        # Decode SPK2 and confirm LoRA adapter updates landed inside lin's flat offset range (>= wte.numel()).
        dec_idx, dec_val = spk2.decode_spk2(blk_chunk, iw_bf16.numel())
        lora_mask = dec_idx >= model.wte.weight.numel()
        self.assertTrue(bool(lora_mask.any()))
        self.assertGreater(float(dec_val[lora_mask].abs().sum()), 0.0)

        # SPK3 protect=True keeps small control tensors intact while streaming larger ones.
        class _ControlModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.ctrl = nn.Parameter(torch.randn(16) * 0.02)
                self.big = nn.Parameter(torch.randn(4096) * 0.02)

        cm = _ControlModel()
        iw_ctrl = torch.zeros(4112, dtype=torch.bfloat16)
        # Verify spans and controls passed to spk3.pack match identically between chunked and unchunked.
        captured = []

        def fake_pack(spans, controls, body):
            captured.append((list(spans), [c.copy() for c in controls], body))
            return b"P" + body

        with mock.patch.object(spk3, "MODEL", 4112), \
             mock.patch.object(spk3, "COMPACT", 4096), \
             mock.patch.object(spk3, "CONTROLS", 16), \
             mock.patch.object(spk3, "MAX_CONTROL_SIZE", 64), \
             mock.patch.object(spk3, "pack", side_effect=fake_pack), \
             mock.patch.object(spk3, "block_bytes", side_effect=lambda: len(captured[-1][2]) + 1):
            with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 10 ** 9):
                b1, s1 = sparse_delta._spk2_base_block(cm, iw_ctrl, cfg, None, protect=True)
            with mock.patch.object(sparse_delta, "_DELTA_FEED_CHUNK", 700):
                b2, s2 = sparse_delta._spk2_base_block(cm, iw_ctrl, cfg, None, protect=True)

        self.assertEqual(b1, b2)
        self.assertEqual(s1, s2)
        self.assertEqual(captured[0][0], [(0, 16)])
        self.assertEqual(captured[1][0], [(0, 16)])
        self.assertTrue(np.array_equal(captured[0][1][0], captured[1][1][0]))


class SharedDeltaEncoderTests(unittest.TestCase):
    def _lora_model_with_local(self, seed=31):
        from crowdgpt.client.training.paradigms.relora import LoRALinear

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.wte = nn.Embedding(32, 16)
                self.lin = LoRALinear(nn.Linear(16, 24, bias=False), rank=2)
                self.solo_heads = nn.ModuleDict({"0": nn.Linear(16, 16)})

        torch.manual_seed(seed)
        model = _Model()
        with torch.no_grad():
            model.lin.A.normal_(0.0, 0.1)
            model.lin.B.normal_(0.0, 0.1)
            model.solo_heads["0"].weight.fill_(7.0)
        return model

    def test_dense_bf16_roundtrip_matches_across_piece_sizes_and_frees_server_params(self):
        m_ref = self._lora_model_with_local(seed=41)
        m_small = self._lora_model_with_local(seed=41)
        torch.manual_seed(99)
        iw = (torch.randn(32 * 16 + 24 * 16) * 0.5).to(torch.bfloat16)
        expected_bf16 = (
            torch.cat([
                m_ref.wte.weight.detach().reshape(-1).float(),
                (m_ref.lin.base.weight.detach() + m_ref.lin.delta_weight().detach()).reshape(-1).float(),
            ]) - iw.float()
        ).to(torch.bfloat16)

        sink_ref, sink_small = io.BytesIO(), io.BytesIO()
        dense_delta._write_base_delta_bf16(sink_ref, m_ref, iw, piece=10 ** 9)
        dense_delta._write_base_delta_bf16(sink_small, m_small, iw, piece=113)
        self.assertEqual(sink_small.getvalue(), sink_ref.getvalue())
        decoded = dense_delta._bf16_from_bytes(sink_small.getvalue(), 0, len(sink_small.getvalue()))
        self.assertTrue(torch.equal(decoded, expected_bf16))
        # Server params freed; client-local solo_heads untouched.
        self.assertEqual(m_small.wte.weight.numel(), 0)
        self.assertEqual(m_small.lin.base.weight.numel(), 0)
        self.assertEqual(m_small.solo_heads["0"].weight.numel(), 256)

    def test_write_gzip_delta_streams_bytes_and_callable_bases_identically(self):
        hdr = b"HDR!"
        base_bytes = bytes(range(256)) * 5
        tail_a = np.arange(17, dtype=np.uint32)
        tail_b = np.arange(34, dtype=np.uint16)
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "bytes.gz"
            p2 = Path(tmp) / "callable.gz"
            s1 = dense_delta._write_gzip_delta(str(p1), hdr, base_bytes, (tail_a, tail_b), piece=19)
            s2 = dense_delta._write_gzip_delta(
                str(p2), hdr, lambda gz: gz.write(base_bytes), (tail_a, tail_b), piece=19
            )
            self.assertEqual(s1, p1.stat().st_size)
            self.assertEqual(s2, p2.stat().st_size)
            raw1 = gzip.decompress(p1.read_bytes())
            raw2 = gzip.decompress(p2.read_bytes())
            self.assertEqual(raw1, raw2)
            self.assertEqual(raw1, hdr + base_bytes + tail_a.tobytes() + tail_b.tobytes())

    def test_ngd1_folds_lora_and_skips_local_params(self):
        model = self._lora_model_with_local(seed=43)
        torch.manual_seed(101)
        iw = (torch.randn(32 * 16 + 24 * 16) * 0.5).to(torch.bfloat16)
        expected = (
            torch.cat([
                model.wte.weight.detach().reshape(-1).float(),
                (model.lin.base.weight.detach() + model.lin.delta_weight().detach()).reshape(-1).float(),
            ]) - iw.float()
        ).numpy()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ngd2.bin"
            size = ngd1._write_delta_file_ngd1(str(path), b"H", model, iw, piece=200)
            blob = path.read_bytes()
        self.assertEqual(size, len(blob))
        self.assertEqual(blob[1:5], b"NGD2")
        total, nframes = struct.unpack_from("<QI", blob, 5)
        self.assertEqual(total, expected.size)
        self.assertEqual(nframes, 5)  # 512 -> 3 frames (200,200,112) + 384 -> 2 frames (200,184)
        off = 17
        pos = 0
        for _ in range(nframes):
            flen = struct.unpack_from("<I", blob, off)[0]
            raw = zlib.decompress(blob[off + 4:off + 4 + flen])
            off += 4 + flen
            n, _blk = struct.unpack_from("<QI", raw, 4)
            nb = max(1, (n + 1023) // 1024)
            scales = struct.unpack_from(f"<{nb}e", raw, 16)
            bits = raw[16 + 2 * nb:]
            frame_exp = expected[pos:pos + n]
            exp_scale = float(np.float16(np.abs(frame_exp).mean()))
            self.assertEqual(scales, (exp_scale,))
            frame_signs = np.asarray([1.0 if (bits[i >> 3] >> (i & 7)) & 1 else -1.0 for i in range(n)])
            self.assertTrue(np.all(frame_signs == np.where(frame_exp >= 0, 1.0, -1.0)))
            pos += n
        self.assertEqual(off, len(blob))
        self.assertEqual(pos, expected.size)
        # Server params freed; client-local solo_heads untouched.
        self.assertEqual(model.wte.weight.numel(), 0)
        self.assertEqual(model.lin.base.weight.numel(), 0)
        self.assertEqual(model.solo_heads["0"].weight.numel(), 256)

    def test_size_mismatch_fails_before_freeing_params_or_mutating_feedback(self):
        for bad_len in (10, 10_000):
            with self.subTest(bad_len=bad_len):
                model = _TinyModel(wte_rows=8, dim=4, extra=8)
                before = {n: p.detach().clone() for n, p in model.named_parameters()}
                bad_iw = torch.zeros(bad_len, dtype=torch.bfloat16)

                with self.assertRaisesRegex(RuntimeError, "delta size mismatch"):
                    dense_delta._write_base_delta_bf16(io.BytesIO(), model, bad_iw)
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaisesRegex(RuntimeError, "ngd1 delta size mismatch"):
                        ngd1._write_delta_file_ngd1(str(Path(tmp) / "x"), b"", model, bad_iw)
                cfg = sparse.SparseConfig(frac=0.5, error_feedback=True)
                fb = sparse.ErrorFeedback()
                with self.assertRaisesRegex(RuntimeError, "delta size mismatch"):
                    sparse_delta._sparse_base_block(model, bad_iw, cfg, fb)
                resid = np.zeros(bad_len, dtype=np.float16)
                with self.assertRaisesRegex(RuntimeError, "delta size mismatch"):
                    sparse_delta._spk2_base_block(model, bad_iw, cfg, resid)

                self.assertEqual(fb.bytes(), 0)
                self.assertTrue(np.all(resid == 0))
                for n, p in model.named_parameters():
                    self.assertTrue(torch.equal(p.detach(), before[n]), n)


if __name__ == "__main__":
    unittest.main()
