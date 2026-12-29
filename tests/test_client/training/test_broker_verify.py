"""Unit tests for the PyTorch volunteer broker-GPU verifier (broker-verify-v1)."""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import struct
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as _missing:  # pragma: no cover - stdlib-only CI job
    raise unittest.SkipTest(f"needs torch/numpy: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402,F401 - binds launcher.CLIENT_FILE

from crowdgpt.client.app import headless  # noqa: E402
from crowdgpt.client.training import broker_verify as bv  # noqa: E402
from crowdgpt.client.training import model_build  # noqa: E402
from crowdgpt.client.transfer import client_headers, sparse, sparse_delta, spk2, spk3  # noqa: E402


def _make_bvd1(header: dict, base_raw: bytes, engram_tail: bytes = b"") -> bytes:
    hb = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return bv.BVD1_MAGIC + struct.pack("<I", len(hb)) + hb + base_raw + engram_tail


class _TinyModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, vocab, bias=False)
        self.engram = nn.Module()
        self.engram.table = nn.Embedding(8, 4)
        self.last_next_token_ce = None
        self.main_device = torch.device("cpu")
        self.use_ckpt = False
        self._is_crowd_v17 = True

    def flat_numel(self) -> int:
        return self.emb.weight.numel() + self.proj.weight.numel()

    def forward_loss(self, x, y, sl=None, stream_dtype=None, loss_chunk=None):
        h = self.emb(x)
        logits = self.proj(h)
        lo = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        self.last_next_token_ce = lo.detach()
        return lo, h, self.proj.weight


class TestBrokerVerifyClient(unittest.TestCase):
    def test_decode_bvd1_spk2_and_engram_apply_and_revert(self):
        torch.manual_seed(7)
        m = _TinyModel()
        total = m.flat_numel()
        base_emb = m.emb.weight.detach().clone()
        base_proj = m.proj.weight.detach().clone()
        base_eng = m.engram.table.weight.detach().clone()

        rng = np.random.RandomState(123)
        delta_vec = (rng.randn(total).astype(np.float32)) * 0.05
        writer = spk2.SPK2Writer(total, frac=0.25, chunk=256)
        writer.feed(delta_vec)
        spk2_raw = writer.finish()

        eng_rows = np.array([1, 5], dtype="<u4")
        eng_vals_f32 = torch.tensor([[0.1, -0.2, 0.3, -0.4], [-0.5, 0.25, -0.125, 0.5]], dtype=torch.float32)
        eng_vals_u16 = eng_vals_f32.to(torch.bfloat16).view(torch.int16).numpy().astype("<u2")
        engram_tail = struct.pack("<I", len(eng_rows)) + eng_rows.tobytes() + eng_vals_u16.tobytes()

        blob = _make_bvd1(
            {
                "protocol": bv.PROTOCOL,
                "modelSize": total,
                "baseCodec": "sparse",
                "baseBytes": len(spk2_raw),
                "engramDim": 4,
                "engramBuckets": 8,
            },
            spk2_raw,
            engram_tail,
        )
        decoded = bv.decode_bvd1(blob)
        self.assertEqual(decoded["base_kind"], "sparse")
        self.assertEqual(decoded["engram_indices"].tolist(), [1, 5])

        touched = bv.apply_decoded_delta_inplace(m, decoded, sign=1.0)
        self.assertGreater(touched, 0)
        self.assertGreater((m.emb.weight - base_emb).abs().max().item(), 1e-4)
        self.assertGreater((m.proj.weight - base_proj).abs().max().item(), 1e-4)
        self.assertTrue(
            torch.allclose(
                m.engram.table.weight[1] - base_eng[1],
                eng_vals_f32[0].to(torch.bfloat16).float(),
                atol=1e-3,
            )
        )
        self.assertTrue(torch.allclose(m.engram.table.weight[0], base_eng[0]))

        bv.apply_decoded_delta_inplace(m, decoded, sign=-1.0)
        self.assertTrue(torch.allclose(m.emb.weight, base_emb, atol=1e-5))
        self.assertTrue(torch.allclose(m.proj.weight, base_proj, atol=1e-5))
        self.assertTrue(torch.allclose(m.engram.table.weight, base_eng, atol=1e-5))

    def test_decode_bvd1_spk1_and_dense(self):
        m = _TinyModel()
        total = m.flat_numel()
        idx = torch.tensor([0, 7, total - 1], dtype=torch.int64)
        vals = torch.tensor([0.25, -0.5, 0.125], dtype=torch.float32)
        spk1_raw = sparse.encode_block([(idx, vals)], total)
        blob = _make_bvd1(
            {"protocol": bv.PROTOCOL, "modelSize": total, "baseCodec": "sparse", "baseBytes": len(spk1_raw), "engramDim": 4},
            spk1_raw,
            struct.pack("<I", 0),
        )
        decoded = bv.decode_bvd1(blob)
        self.assertEqual(decoded["base_indices"].tolist(), [0, 7, total - 1])
        self.assertTrue(torch.allclose(decoded["base_values"], vals, atol=1e-2))

        dense_bf16 = torch.full((total,), 0.0625, dtype=torch.bfloat16)
        dense_raw = dense_bf16.view(torch.int16).numpy().astype("<u2").tobytes()
        blob_d = _make_bvd1(
            {"protocol": bv.PROTOCOL, "modelSize": total, "baseCodec": "dense", "baseBytes": len(dense_raw), "engramDim": 4},
            dense_raw,
            struct.pack("<I", 0),
        )
        dec_d = bv.decode_bvd1(blob_d)
        self.assertEqual(dec_d["base_kind"], "dense")
        self.assertEqual(dec_d["base_dense"].numel(), total)

    def test_eval_windows_separates_honest_vs_poisoned_delta(self):
        torch.manual_seed(42)
        m = _TinyModel(vocab=32, dim=16)
        total = m.flat_numel()
        # Synthetic repeating token sequences with clear next-token structure.
        windows = []
        for w in range(8):
            seq = torch.tensor([(w + i) % 32 for i in range(33)], dtype=torch.long)
            windows.append((seq[:-1], seq[1:]))

        base_losses = bv.eval_windows_losses(m, windows, seq_len=32, ua=False, ad=torch.float32)
        self.assertEqual(len(base_losses), 8)

        # Compute an honest 1-step SGD delta on these sequences.
        orig = torch.cat([m.emb.weight.detach().reshape(-1), m.proj.weight.detach().reshape(-1)]).clone()
        m.train()
        opt = torch.optim.SGD(m.parameters(), lr=0.2)
        for inp, tgt in windows:
            opt.zero_grad()
            lo, _, _ = m.forward_loss(inp.unsqueeze(0), tgt.unsqueeze(0))
            lo.backward()
            opt.step()
        trained = torch.cat([m.emb.weight.detach().reshape(-1), m.proj.weight.detach().reshape(-1)])
        honest_delta = (trained - orig).numpy().astype(np.float32)
        poison_delta = (-5.0 * honest_delta).astype(np.float32)

        # Reset back to base weights
        with torch.no_grad():
            n_emb = m.emb.weight.numel()
            m.emb.weight.copy_(orig[:n_emb].view_as(m.emb.weight))
            m.proj.weight.copy_(orig[n_emb:].view_as(m.proj.weight))

        def _eval_spk2(delta_arr):
            w = spk2.SPK2Writer(total, frac=0.5, chunk=256)
            w.feed(delta_arr)
            raw = w.finish()
            dec = bv.decode_bvd1(
                _make_bvd1({"protocol": bv.PROTOCOL, "modelSize": total, "baseCodec": "sparse", "baseBytes": len(raw)}, raw)
            )
            bv.apply_decoded_delta_inplace(m, dec, sign=1.0)
            losses = bv.eval_windows_losses(m, windows, seq_len=32, ua=False, ad=torch.float32)
            bv.apply_decoded_delta_inplace(m, dec, sign=-1.0)
            return losses

        honest_losses = _eval_spk2(honest_delta)
        poison_losses = _eval_spk2(poison_delta)
        self.assertLess(sum(honest_losses) / 8.0, sum(base_losses) / 8.0 - 0.05)
        self.assertGreater(sum(poison_losses) / 8.0, sum(base_losses) / 8.0 + 0.2)

    def test_client_enabled_env_toggle_matches_headers(self):
        self.assertFalse(bv.client_enabled({"CROWDGPT_BROKER_VERIFY_CLIENT": "0"}))
        self.assertFalse(bv.client_enabled({"CROWDGPT_BROKER_VERIFY_CLIENT": "off"}))
        with patch.dict(os.environ, {"CROWDGPT_BROKER_VERIFY_CLIENT": "0"}):
            self.assertFalse(client_headers.broker_verify_client_enabled())
            self.assertFalse(bv.client_enabled())
            self.assertEqual(client_headers._hardware_headers()["X-Client-Broker-Verify"], "")
        with patch.dict(os.environ, {"CROWDGPT_BROKER_VERIFY_CLIENT": "1"}), \
                patch.object(client_headers.config, "USE_HF_WEIGHTS", True):
            self.assertTrue(client_headers.broker_verify_client_enabled())
            self.assertTrue(bv.client_enabled())
            self.assertEqual(client_headers._hardware_headers()["X-Client-Broker-Verify"], bv.PROTOCOL)

    def test_decode_bvd1_spk3_roundtrip_with_scale_and_apply_revert(self):
        # Build a genuine SPK3 block via sparse_delta._spk2_base_block(protect=True)
        # with an FP32 control span (tiny 1.25e-8 delta) + SPK2 compact weights,
        # clip by 0.5 via spk3.clip, wrap in BVD1, and verify decode + apply/revert.
        model = nn.Module()
        model.register_parameter("left", nn.Parameter(torch.ones(8192)))
        model.register_parameter("gate", nn.Parameter(torch.tensor(-1.25e-8)))
        model.register_parameter("norm", nn.Parameter(torch.arange(4).float()))
        model.register_parameter("right", nn.Parameter(torch.ones(8192) * 2.0))
        ref = torch.zeros(16389, dtype=torch.bfloat16)
        cfg = SimpleNamespace(frac=1 / 16)
        expected_spans = struct.pack("<IIII", 8192, 1, 8193, 4)
        layout_digest = hashlib.sha256(expected_spans).hexdigest()

        with patch.multiple(
            spk3,
            MODEL=16389,
            COMPACT=16384,
            CONTROLS=5,
            SPAN_BYTES=16,
            PREFIX=44,
            LAYOUT=layout_digest,
        ):
            block, _ = sparse_delta._spk2_base_block(model, ref, cfg, None, protect=True)
            clipped = spk3.clip(block, 0.5)
            blob = _make_bvd1(
                {
                    "protocol": bv.PROTOCOL,
                    "modelSize": 16389,
                    "baseCodec": "sparse",
                    "baseBytes": len(clipped),
                    "engramDim": 0,
                },
                clipped,
                struct.pack("<I", 0),
            )
            decoded = bv.decode_bvd1(blob)
            self.assertEqual(decoded["base_kind"], "sparse")
            idx = decoded["base_indices"].numpy()
            vals = decoded["base_values"].numpy()
            # Strictly ascending coordinates
            self.assertTrue(bool((np.diff(idx) > 0).all()))
            # Control coordinates preserved losslessly in FP32 and scaled by 0.5
            gate_pos = int(np.searchsorted(idx, 8192))
            self.assertEqual(int(idx[gate_pos]), 8192)
            self.assertAlmostEqual(float(vals[gate_pos]), -1.25e-8 * 0.5, places=12)
            norm_pos = int(np.searchsorted(idx, 8193))
            np.testing.assert_allclose(vals[norm_pos:norm_pos + 4], np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float32))

            # Apply & revert on a fresh zero-initialized mirror model
            mirror = nn.Module()
            mirror.register_parameter("left", nn.Parameter(torch.zeros(8192)))
            mirror.register_parameter("gate", nn.Parameter(torch.zeros(1)))
            mirror.register_parameter("norm", nn.Parameter(torch.zeros(4)))
            mirror.register_parameter("right", nn.Parameter(torch.zeros(8192)))
            touched = bv.apply_decoded_delta_inplace(mirror, decoded, sign=1.0)
            self.assertEqual(touched, len(idx))
            self.assertAlmostEqual(float(mirror.gate.item()), -1.25e-8 * 0.5, places=12)
            self.assertTrue(torch.allclose(mirror.norm.data, torch.tensor([0.0, 0.5, 1.0, 1.5])))
            self.assertGreater(float(mirror.right.data.max().item()), 0.5)

            bv.apply_decoded_delta_inplace(mirror, decoded, sign=-1.0)
            self.assertAlmostEqual(float(mirror.left.data.abs().max().item()), 0.0, places=6)
            self.assertAlmostEqual(float(mirror.gate.item()), 0.0, places=12)
            self.assertAlmostEqual(float(mirror.norm.data.abs().max().item()), 0.0, places=6)
            self.assertAlmostEqual(float(mirror.right.data.abs().max().item()), 0.0, places=6)

    def test_decode_bvd1_server_writer_engram_bf16_tail(self):
        # Mirrors coordinator `_write_engram_tail(out_f, indices, values, scale)` byte-for-byte
        # (server normalizes q4 uploads to bf16 before writing saved deltas).
        m = _TinyModel()
        total = m.flat_numel()
        base_eng = m.engram.table.weight.detach().clone()
        eng_indices = np.array([2, 6], dtype=np.uint32)
        eng_values_bf16 = torch.tensor(
            [[0.5, -0.25, 0.125, -0.75], [-0.5, 0.5, 0.25, -0.125]],
            dtype=torch.bfloat16,
        )
        scale = 0.5
        ev = eng_values_bf16.float().mul(scale).to(torch.bfloat16)
        tail = (
            struct.pack("<I", len(eng_indices))
            + eng_indices.tobytes()
            + ev.contiguous().view(torch.uint16).numpy().tobytes()
        )
        spk2_w = spk2.SPK2Writer(total, frac=0.25, chunk=256)
        spk2_w.feed(np.zeros(total, dtype=np.float32))
        spk2_raw = spk2_w.finish()
        blob = _make_bvd1(
            {
                "protocol": bv.PROTOCOL,
                "modelSize": total,
                "baseCodec": "sparse",
                "baseBytes": len(spk2_raw),
                "engramTailBytes": len(tail),
                "engramDim": 4,
                "engramBuckets": 8,
            },
            spk2_raw,
            tail,
        )
        dec = bv.decode_bvd1(blob)
        self.assertEqual(dec["engram_indices"].tolist(), [2, 6])
        bv.apply_decoded_delta_inplace(m, dec, sign=1.0)
        self.assertTrue(torch.allclose(m.engram.table.weight[2] - base_eng[2], ev[0].float(), atol=1e-4))
        self.assertTrue(torch.allclose(m.engram.table.weight[6] - base_eng[6], ev[1].float(), atol=1e-4))
        self.assertTrue(torch.allclose(m.engram.table.weight[0], base_eng[0]))

    def test_fetch_windows_honor_explicit_slice_slot(self):
        captured = []

        class _FakeDS:
            def __init__(self, repo_id, ci, ss, tps, slot, at=None, cohort_mode=False, steps=0, bs=0, token_bytes=4):
                captured.append({
                    "repo_id": repo_id, "ci": ci, "ss": ss, "tps": tps, "slot": slot,
                    "cohort_mode": cohort_mode, "steps": steps, "bs": bs, "token_bytes": token_bytes,
                })
                self.tps = tps
                self.cohort_mode = cohort_mode
                self.n = 16
                self.data = np.arange(self.n * tps, dtype=np.uint16)

            def _cohort_windows(self, pos, count):
                return [(pos + 1) % self.n]

        with patch.object(bv.dataset, "StreamingShardDataset", _FakeDS):
            eval_w = bv.fetch_eval_windows({
                "repoId": "repo/eval", "chunkIdx": 7, "seed": 999, "sliceSlot": 3,
                "seqLen": 8, "tokensPerSample": 9, "windowIndices": [0, 5], "tokenBytes": 2,
            })
            train_w = bv.fetch_train_eval_windows({
                "repoId": "repo/train", "chunkIdx": 11, "slot": 1, "sliceSlot": 4,
                "seqLen": 8, "tokensPerSample": 9, "cohortMode": True, "steps": 64, "batchSize": 2,
                "windowIndices": [2, 6], "tokenBytes": 2,
            })
        self.assertEqual(len(eval_w), 2)
        self.assertEqual(len(train_w), 2)
        self.assertEqual(captured[0]["slot"], 3)
        self.assertFalse(captured[0]["cohort_mode"])
        self.assertEqual(captured[1]["slot"], 4)
        self.assertTrue(captured[1]["cohort_mode"])
        self.assertEqual(captured[1]["steps"], 64)

    def test_run_verify_task_end_to_end_mock_http_no_compile_and_timing(self):
        torch.manual_seed(11)
        m_template = _TinyModel(vocab=32, dim=16)
        total = m_template.flat_numel()
        base_flat = torch.cat([m_template.emb.weight.detach().reshape(-1), m_template.proj.weight.detach().reshape(-1)]).clone()

        w = spk2.SPK2Writer(total, frac=0.25, chunk=256)
        w.feed(np.full(total, 0.01, dtype=np.float32))
        spk2_raw = w.finish()
        bvd1_bytes = _make_bvd1(
            {"protocol": bv.PROTOCOL, "modelSize": total, "baseCodec": "sparse", "baseBytes": len(spk2_raw), "engramDim": 4},
            spk2_raw,
            struct.pack("<I", 0),
        )
        bvd1_sha = hashlib.sha256(bvd1_bytes).hexdigest()

        requests_seen = {"submit": [], "release": []}

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.path == "/fl/verify/delta/bv_test_1":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(bvd1_bytes)))
                    self.end_headers()
                    self.wfile.write(bvd1_bytes)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                if self.path == "/fl/verify/submit":
                    requests_seen["submit"].append(body)
                    resp = json.dumps({"status": "ok", "outcome": "accepted"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                elif self.path == "/fl/verify/release":
                    requests_seen["release"].append(body)
                    resp = b'{"status":"released"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                else:
                    self.send_response(404)
                    self.end_headers()

        srv_obj = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        port = srv_obj.server_address[1]
        t = threading.Thread(target=srv_obj.serve_forever, daemon=True)
        t.start()
        srv_url = f"http://127.0.0.1:{port}"

        class _Timing:
            def __init__(self):
                self.calls = []

            def finish(self, ok=False, error=None):
                self.calls.append((ok, error))

        build_kwargs_seen = []

        def _fake_build(iw, ie, emit, **kwargs):
            build_kwargs_seen.append(kwargs)
            m = _TinyModel(vocab=32, dim=16)
            with torch.no_grad():
                n_emb = m.emb.weight.numel()
                m.emb.weight.copy_(base_flat[:n_emb].view_as(m.emb.weight))
                m.proj.weight.copy_(base_flat[n_emb:].view_as(m.proj.weight))
            return m, 1

        windows = [
            (torch.tensor([(k + i) % 32 for i in range(16)], dtype=torch.long),
             torch.tensor([(k + i + 1) % 32 for i in range(16)], dtype=torch.long))
            for k in range(4)
        ]

        md = {
            "taskType": "verify_delta",
            "verifyJobId": "bv_test_1",
            "weights": {"source": "huggingface", "repo": "CrowdGPT/test", "revision": "rev_abc123"},
            "modelConfig": {"version": "crowd-v1.7", "maxSeqLen": 16},
            "eval": {"chunkIdx": 2, "seed": 5, "sliceSlot": 2, "seqLen": 16, "windowCount": 4, "windowIndices": [0, 1, 2, 3]},
            "trainEval": {"chunkIdx": 3, "slot": 1, "sliceSlot": 1, "seqLen": 16, "windowCount": 2, "windowIndices": [0, 1]},
            "delta": {"url": "/fl/verify/delta/bv_test_1", "sha256": bvd1_sha, "totalBytes": len(bvd1_bytes)},
        }

        try:
            bv._BASE_LOSS_CACHE.clear()
            se = threading.Event()
            logs = []
            timing_ok = _Timing()
            with patch.dict(os.environ, {"CROWDGPT_BROKER_VERIFY_CLIENT": "1"}), \
                    patch.object(bv.config, "USE_HF_WEIGHTS", True), \
                    patch.object(bv.weights, "fetch_weights_from_hf", return_value=(base_flat, None)), \
                    patch.object(bv, "fetch_eval_windows", return_value=windows), \
                    patch.object(bv, "fetch_train_eval_windows", return_value=windows[:2]), \
                    patch.object(bv.model_build, "build_with_oom_retry", side_effect=_fake_build), \
                    patch.object(bv.accel, "_pick_autocast", return_value=(False, torch.float32)), \
                    patch.object(bv.hf_cache, "prune_hf_cache"):
                ok = bv.run_verify_task(srv_url, {}, md, se, lambda *a: logs.append(a), timing=timing_ok)

            self.assertTrue(ok)
            self.assertEqual(len(build_kwargs_seen), 1)
            self.assertIs(build_kwargs_seen[0].get("compile_blocks"), False)
            self.assertEqual(len(requests_seen["submit"]), 1)
            sub = requests_seen["submit"][0]
            self.assertEqual(sub["verifyJobId"], "bv_test_1")
            self.assertEqual(sub["deltaSha256"], bvd1_sha)
            self.assertEqual(len(sub["baseLosses"]), 4)
            self.assertEqual(len(sub["candLosses"]), 4)
            self.assertEqual(len(sub["trainBaseLosses"]), 2)
            self.assertEqual(len(sub["trainCandLosses"]), 2)
            self.assertEqual(timing_ok.calls, [(True, None)])

            # Failure path (SHA mismatch) must release the lease AND call timing.finish(ok=False)
            md_bad = dict(md, delta=dict(md["delta"], sha256="0" * 64))
            timing_bad = _Timing()
            with patch.dict(os.environ, {"CROWDGPT_BROKER_VERIFY_CLIENT": "1"}), \
                    patch.object(bv.config, "USE_HF_WEIGHTS", True), \
                    patch.object(bv.weights, "fetch_weights_from_hf", return_value=(base_flat, None)), \
                    patch.object(bv.hf_cache, "prune_hf_cache"):
                ok_bad = bv.run_verify_task(srv_url, {}, md_bad, se, lambda *a: None, timing=timing_bad)
            self.assertFalse(ok_bad)
            self.assertEqual(requests_seen["release"][-1]["verifyJobId"], "bv_test_1")
            self.assertEqual(len(timing_bad.calls), 1)
            self.assertFalse(timing_bad.calls[0][0])

            # Local opt-out must release lease immediately and record timing
            timing_off = _Timing()
            with patch.dict(os.environ, {"CROWDGPT_BROKER_VERIFY_CLIENT": "0"}):
                ok_off = bv.run_verify_task(srv_url, {}, md, se, lambda *a: None, timing=timing_off)
            self.assertFalse(ok_off)
            self.assertEqual(timing_off.calls, [(False, "broker_verify_disabled")])
        finally:
            srv_obj.shutdown()
            srv_obj.server_close()

    def test_build_model_honors_compile_blocks_false(self):
        with patch.object(model_build.kernel_select, "_select_attention"), \
                patch.object(model_build.crowd_v17, "_is_v17_model_cfg", return_value=False), \
                patch.object(model_build.transformer, "SotaGPT") as mock_gpt, \
                patch.object(model_build.paradigm_hook, "_attach_paradigm"), \
                patch.object(model_build.mtp_hook, "_attach_mtp"), \
                patch.object(model_build.compiling, "_apply_block_compile") as mock_compile:
            inst = mock_gpt.return_value
            inst.engram = None
            inst._is_crowd_v17 = False
            inst.serial_cohort_rows = False
            model_build._build_model("CPU", torch.device("cpu"), torch.zeros(4), None, lambda *a: None,
                                     bs=1, sl=16, autocast=(False, torch.float32), compile_blocks=False)
            mock_compile.assert_not_called()

    def test_headless_verify_job_does_not_burn_rounds_cap(self):
        calls = []

        def _fake_round(*args, **kwargs):
            calls.append(len(calls))
            if len(calls) == 1:
                return bv.VERIFY_ROUND_RESULT
            return None  # real training round

        args = SimpleNamespace(
            anon=True, token=None, user=None, password=None,
            server="http://127.0.0.1:1", backend="CPU", vram_gb=None,
            no_tokenizer=True, dry_run=False, rounds=1, no_update=True, debug=False,
        )
        with patch.object(headless.backend_setup, "_do_backend_setup"), \
                patch.object(headless.backend_setup, "_gpu_preflight", return_value=True), \
                patch.object(headless.vram_budget, "apply_vram_override"), \
                patch.object(headless, "_install_stop_signal_handlers"), \
                patch.object(headless.upload, "_join_upload"), \
                patch.object(headless.rounds, "run_single_round_wrapper", side_effect=_fake_round):
            rc = headless._run_headless(args, lambda *a: None)
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
