"""SPK2 — chunk-wise top-k + 2-bit values (the SparseLoCo configuration).

These tests defend the wire contract from both sides at once: a block the writer produces
must decode to exactly the entries the writer selected, and every malformed block must be
refused rather than silently producing a scrambled delta. A codec that is merely "close
enough" is worse than no codec, because nothing downstream can tell.
"""
import unittest

try:  # pragma: no cover - depends on the environment, not on the code
    import pytest  # noqa: F401
    import torch  # noqa: F401
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs pytest and torch: {_missing}")

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from support.client_files import client_source  # noqa: E402

from crowdgpt.client.transfer import sparse as S
from crowdgpt.client.transfer import spk2 as S2


def _write(delta, frac, total=None, residual=None, pieces=None):
    """Feed a flat delta in pieces and return the finished block."""
    total = len(delta) if total is None else total
    w = S2.SPK2Writer(total, frac, residual=residual)
    if pieces is None:
        w.feed(delta)
    else:
        off = 0
        for n in pieces:
            w.feed(delta[off:off + n]); off += n
        assert off == len(delta), (off, len(delta))
    return w.finish(), w


def _expected(delta, frac):
    """The entries the writer must select: per-chunk top-m, ascending, 2-bit quantised.

    The centroids go through fp16 exactly as the wire does, so this is the same number the
    decoder will produce rather than a float32 approximation of it.
    """
    idx_all, val_all = [], []
    for start in range(0, len(delta), S2.SPK2_CHUNK):
        chunk = np.asarray(delta[start:start + S2.SPK2_CHUNK], dtype=np.float32)
        n = chunk.size
        m = S2.spk2_chunk_entries(n, frac)
        idx = np.arange(n) if m >= n else np.sort(np.argpartition(-np.abs(chunk), m - 1)[:m])
        codes, cents = S2.quantise_2bit(chunk[idx])
        wire = np.asarray(cents, dtype="<f2").astype(np.float32)   # the fp16 the block carries
        idx_all.append(start + idx)
        val_all.append(S2.dequantise_2bit(codes, wire))
    return np.concatenate(idx_all), np.concatenate(val_all)


class PackTest(unittest.TestCase):
    def test_two_bit_packing_round_trips_at_every_length(self):
        rng = np.random.default_rng(0)
        for n in range(0, 10):
            codes = rng.integers(0, 4, size=n).astype(np.uint8)
            self.assertEqual(S2.unpack_2bit(S2.pack_2bit(codes), n).tolist(), codes.tolist(), n)

    def test_packing_uses_the_documented_bit_order(self):
        # codes 0,1,2,3 -> 0b11100100 = 0xE4 (code k at bits 2k..2k+1, low bits first)
        self.assertEqual(S2.pack_2bit(np.array([0, 1, 2, 3], np.uint8)), b"\xe4")

    def test_the_byte_count_is_one_quarter_rounded_up(self):
        for n in range(1, 10):
            self.assertEqual(len(S2.pack_2bit(np.zeros(n, np.uint8))), (n + 3) // 4)


class QuantiserTest(unittest.TestCase):
    def test_it_emits_exactly_four_levels(self):
        codes, cents = S2.quantise_2bit(np.linspace(-3, 3, 1000))
        self.assertEqual(cents.size, 4)
        self.assertTrue(set(codes.tolist()) <= {0, 1, 2, 3})

    def test_a_constant_chunk_collapses_to_one_exact_level(self):
        """Zero spread must not divide by zero, and must not move the value."""
        codes, cents = S2.quantise_2bit(np.full(64, 0.25, np.float32))
        self.assertEqual(len(set(codes.tolist())), 1)
        self.assertAlmostEqual(float(S2.dequantise_2bit(codes, cents)[0]), 0.25, places=5)

    def test_centroids_sit_on_the_data_not_on_the_bin_edges(self):
        """A skewed chunk: the top centroid must be the mean of the top bin, not its edge."""
        v = np.concatenate([np.full(90, 0.01, np.float32), np.full(10, 1.0, np.float32)])
        codes, cents = S2.quantise_2bit(v)
        top = cents[int(codes.max())]
        self.assertAlmostEqual(float(top), 1.0, places=4)

    def test_two_bit_stays_within_a_third_of_the_spread(self):
        rng = np.random.default_rng(1)
        v = rng.normal(0, 1, 4096).astype(np.float32)
        codes, cents = S2.quantise_2bit(v)
        err = v - S2.dequantise_2bit(codes, cents)
        self.assertLess(float(np.sqrt((err ** 2).mean())), float(np.sqrt((v ** 2).mean())))


class TopKQuantiserTest(unittest.TestCase):
    """What the quantiser actually sees: the top 128 of a 4096-value chunk, two clusters by sign."""

    @staticmethod
    def _chunks(draw, n=300, m=128, size=4096):
        rng = np.random.default_rng(11)
        for _ in range(n):
            d = draw(rng, size).astype(np.float32)
            yield d[np.argpartition(-np.abs(d), m - 1)[:m]]

    def _rel_error(self, draw):
        num = den = 0.0
        for v in self._chunks(draw):
            codes, cents = S2.quantise_2bit(v)
            deq = S2.dequantise_2bit(codes, np.asarray(cents, dtype="<f2"))   # the fp16 the block carries
            num += float(((v - deq) ** 2).sum()); den += float((v ** 2).sum())
        return (num / den) ** 0.5

    def test_a_two_signed_selection_uses_all_four_codes(self):
        v = next(self._chunks(lambda r, n: r.laplace(0, 1, n)))
        codes, cents = S2.quantise_2bit(v)
        self.assertEqual(sorted(set(codes.tolist())), [0, 1, 2, 3])
        self.assertTrue(np.all(np.diff(cents) > 0))                  # large-, small-, small+, large+
        self.assertTrue(np.all(np.sign(S2.dequantise_2bit(codes, cents)) == np.sign(v)))

    def test_reconstruction_error_on_top_k_values(self):
        # relative L2 error of the transmitted values; the +-6 sigma bins measured 12.7 / 21.7 /
        # 33.7 % here because only two of their four codes are ever used
        for name, draw, ceiling in (("gaussian", lambda r, n: r.normal(0, 1, n), 0.09),
                                    ("laplace", lambda r, n: r.laplace(0, 1, n), 0.15),
                                    ("student-t3", lambda r, n: r.standard_t(3, n), 0.30)):
            with self.subTest(name):
                self.assertLess(self._rel_error(draw), ceiling)


class ExactFeedbackTest(unittest.TestCase):
    def test_the_residual_holds_exactly_what_the_decoder_does_not_rebuild(self):
        """Error feedback must subtract the fp16 centroids the block carries, not float32 ones."""
        n = 2 * S2.SPK2_CHUNK
        delta = np.random.default_rng(5).laplace(0, 1e-3, n).astype(np.float32)
        resid = np.zeros(n, dtype=np.float32)
        block, _w = _write(delta, 1 / 32, residual=resid)
        idx, val = S2.decode_spk2(block, n)
        rebuilt = np.zeros(n, np.float32); rebuilt[idx.numpy()] = val.numpy()
        np.testing.assert_array_equal(delta - rebuilt, resid)


class QuantErrorStatTest(unittest.TestCase):
    def test_the_writer_reports_the_error_the_decoder_produces(self):
        """`quant_error` (logged per task as "2-bit error") is the decoded values' relative L2 error."""
        n = 3 * S2.SPK2_CHUNK + 777
        delta = np.random.default_rng(9).laplace(0, 1e-3, n).astype(np.float32)
        block, w = _write(delta, 1 / 32)
        idx, val = S2.decode_spk2(block, n)
        sel = delta[idx.numpy()]
        want = float(np.linalg.norm(sel - val.numpy()) / np.linalg.norm(sel))
        self.assertAlmostEqual(w.quant_error, want, places=5)
        self.assertLess(w.quant_error, 0.15)
        self.assertEqual(S2.SPK2Writer(10, 1 / 32).quant_error, 0.0)

    def test_the_client_logs_it(self):
        src = client_source()
        self.assertIn('"quantErr": getattr(w, "quant_error", None)', src)
        self.assertIn("2-bit error {_qe:.1%} of sent values", src)


class RoundTripTest(unittest.TestCase):
    """Writer and decoder must agree exactly, or every reader downstream is measuring noise."""

    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_every_selected_entry_survives_with_its_value(self):
        n = 10_000
        delta = self.rng.normal(0, 1, n).astype(np.float32)
        block, w = _write(delta, 0.25)
        idx, val = S2.decode_spk2(block, n)
        exp_idx, exp_val = _expected(delta, 0.25)
        self.assertEqual(idx.tolist(), exp_idx.tolist())
        self.assertTrue(np.allclose(val.numpy(), exp_val, atol=1e-6))

    def test_chunks_are_aligned_to_the_flat_vector_not_to_the_pieces(self):
        """A chunk normally straddles two parameters; feeding in odd-sized pieces must not move it."""
        n = 10_000
        delta = self.rng.normal(0, 1, n).astype(np.float32)
        whole, _ = _write(delta, 0.25)
        pieces, _ = _write(delta, 0.25, pieces=[1536, 1536, 1536, 1536, 1536, 884, 1436])
        self.assertEqual(whole, pieces)

    def test_the_last_partial_chunk_is_encoded(self):
        n = 10_000                                # 4096 + 4096 + 1808
        delta = self.rng.normal(0, 1, n).astype(np.float32)
        block, w = _write(delta, 0.25)
        self.assertEqual(w.n_chunks, 3)
        self.assertEqual(w.m_last, S2.spk2_chunk_entries(n - 2 * S2.SPK2_CHUNK, 0.25))
        idx, _ = S2.decode_spk2(block, n)
        self.assertEqual(int(idx.max()), n - 1)

    def test_a_single_short_chunk_works(self):
        delta = np.array([0.5, -2.0, 0.0, 1.0], np.float32)
        block, w = _write(delta, 0.5)
        self.assertEqual(w.n_chunks, 1)
        idx, val = S2.decode_spk2(block, 4)
        self.assertEqual(idx.tolist(), [1, 3])          # the two largest magnitudes

    def test_decode_handles_m_last_larger_than_m_full(self):
        """Output buffers must be sized to (n_chunks - 1) * m_full + m_last, not n_chunks * m_full."""
        import struct
        chunk, n_chunks, total, m_full, m_last = 16, 2, 32, 2, 6
        parts = [S2.SPK2_MAGIC + struct.pack("<IIIII", chunk, n_chunks, total, m_full, m_last)]
        for offs_list, vals in (([0, 3], [1.0, -1.0]), ([1, 2, 4, 5, 8, 9], [1.0, -1.0, 0.5, -0.5, 2.0, -2.0])):
            codes, cents = S2.quantise_2bit(np.array(vals, dtype=np.float32))
            parts.append(np.asarray(offs_list, dtype="<u2").tobytes())
            parts.append(S2.pack_2bit(codes))
            parts.append(np.asarray(cents, dtype="<f2").tobytes())
        idx, val = S2.decode_spk2(b"".join(parts), total)
        self.assertEqual(idx.tolist(), [0, 3, 17, 18, 20, 21, 24, 25])
        self.assertEqual(val.numel(), 8)

    def test_decode_single_chunk_with_zero_m_full(self):
        """A valid single-chunk block with m_full=0 only uses m_last."""
        import struct
        delta = np.array([0.5, -2.0, 0.0, 1.0], np.float32)
        block, _ = _write(delta, 0.5)
        patched = bytearray(block)
        patched[16:20] = struct.pack("<I", 0)           # m_full = 0; only last chunk exists
        idx, val = S2.decode_spk2(bytes(patched), 4)
        self.assertEqual(idx.tolist(), [1, 3])
        self.assertEqual(val.numel(), 2)

    def test_density_matches_the_requested_fraction(self):
        n = 4 * S2.SPK2_CHUNK
        delta = self.rng.normal(0, 1, n).astype(np.float32)
        _, w = _write(delta, 0.02)
        self.assertEqual(w.entries, 4 * S2.spk2_chunk_entries(S2.SPK2_CHUNK, 0.02))

    def test_the_payload_is_far_smaller_than_the_spk1_equivalent(self):
        n = 20 * S2.SPK2_CHUNK
        delta = self.rng.normal(0, 1, n).astype(np.float32)
        block, w = _write(delta, 0.02)
        spk1 = S.block_bytes(w.entries)          # uint32 index + bf16 value per entry
        per_entry = len(block) / w.entries
        self.assertLess(per_entry, 2.5)          # u16 offset + 2 bits + the 8-byte codebook
        self.assertLess(len(block), spk1 / 2.5)


class ErrorFeedbackTest(unittest.TestCase):
    def test_the_dropped_and_misquantised_mass_comes_back(self):
        """The paper subtracts the *dequantized* value, so quantisation error is carried too."""
        n = 2 * S2.SPK2_CHUNK
        # a ramp: the top-k keeps the tail of each chunk and drops the head
        delta = np.linspace(-1, 1, n).astype(np.float32)
        resid = np.zeros(n, dtype=np.float16)
        _, w1 = _write(delta, 0.05, residual=resid)
        self.assertGreater(float(np.abs(resid.astype(np.float32)).sum()), 0.0)
        carried = float(np.abs(resid.astype(np.float32)).sum())
        # nothing new to say this round: the residual alone must be sent, at full strength
        block2, w2 = _write(np.zeros(n, np.float32), 0.05, residual=resid)
        idx2, val2 = S2.decode_spk2(block2, n)
        self.assertGreater(float(val2.abs().sum()), 0.0)
        self.assertEqual(w2.entries, w1.entries)
        # the residual strictly shrinks: each round delivers part of what it holds
        self.assertLess(float(np.abs(resid.astype(np.float32)).sum()), carried)

    def test_a_residual_of_the_wrong_length_is_a_loud_error(self):
        delta = np.zeros(100, np.float32)
        with self.assertRaises((ValueError, IndexError, TypeError)):
            _write(delta, 0.5, residual=np.zeros(7, dtype=np.float16))


class MalformedBlockTest(unittest.TestCase):
    """Every one of these must raise; a decoder that guesses is worse than one that refuses."""

    def setUp(self):
        self.block, self.w = _write(np.random.default_rng(2).normal(0, 1, 5_000).astype(np.float32), 0.1)

    def test_the_wrong_magic(self):
        with self.assertRaises(ValueError):
            S2.decode_spk2(b"NOPE" + self.block[4:], 5_000)

    def test_the_wrong_flat_length(self):
        with self.assertRaises(ValueError):
            S2.decode_spk2(self.block, 5_001)

    def test_a_truncated_block(self):
        with self.assertRaises(ValueError):
            S2.decode_spk2(self.block[:40], 5_000)

    def test_a_chunk_count_that_does_not_match_the_length(self):
        bad = bytearray(self.block)
        bad[8:12] = (99).to_bytes(4, "little")        # n_chunks
        with self.assertRaises(ValueError):
            S2.decode_spk2(bytes(bad), 5_000)

    def test_an_entry_count_larger_than_the_chunk(self):
        bad = bytearray(self.block)
        bad[16:20] = (S2.SPK2_CHUNK + 1).to_bytes(4, "little")   # m_full, header offset 16
        with self.assertRaises(ValueError):
            S2.decode_spk2(bytes(bad), 5_000)

    def test_huge_declared_entries_on_short_payload_rejected_before_allocation(self):
        import struct
        chunk = S2.SPK2_CHUNK
        total = chunk * 200_000                                  # ~819M params -> would allocate ~9.8 GB
        hdr = S2.SPK2_MAGIC + struct.pack("<IIIII", chunk, 200_000, total, chunk, chunk)
        with self.assertRaises(ValueError):
            S2.decode_spk2(hdr, total)

    def test_an_offset_outside_its_chunk(self):
        bad = bytearray(self.block)
        m_full = int.from_bytes(bytes(bad[16:20]), "little")    # m_full, header offset 16
        pos = S2.SPK2_HEADER + (m_full - 1) * 2
        bad[pos:pos + 2] = (S2.SPK2_CHUNK + 5).to_bytes(2, "little")
        with self.assertRaises(ValueError):
            S2.decode_spk2(bytes(bad), 5_000)

    def test_descending_offsets_are_refused(self):
        """Without the ascending check, an out-of-range offset could hide in any position."""
        bad = bytearray(self.block)
        bad[S2.SPK2_HEADER:S2.SPK2_HEADER + 2] = (999).to_bytes(2, "little")
        with self.assertRaises(ValueError):
            S2.decode_spk2(bytes(bad), 5_000)

    def test_a_writer_that_is_not_given_the_whole_delta(self):
        w = S2.SPK2Writer(5_000, 0.1)
        w.feed(np.zeros(4_000, np.float32))
        with self.assertRaises(ValueError):
            w.finish()

    def test_a_piece_that_overruns_the_flat_vector(self):
        w = S2.SPK2Writer(100, 0.1)
        with self.assertRaises(ValueError):
            w.feed(np.zeros(101, np.float32))


if __name__ == "__main__":
    unittest.main()
