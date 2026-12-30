"""Unit tests for Canary Server Mode client plumbing (no experimental candidates registered)."""
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from support.stub_client import _Events, client


class ModelAndOptimizerRegistryTests(unittest.TestCase):
    def test_defaults_advertise_only_v16_and_v17_without_experimental_candidates(self):
        reg = client.registry
        self.assertEqual(reg.supported_model_versions(), ("v1.6", "v1.7"))
        self.assertEqual(reg.resolve_model_spec(None, None).version, "v1.6")
        self.assertEqual(reg.resolve_model_spec("v1.6", {"architecture": "SotaGPT"}).version, "v1.6")
        self.assertEqual(reg.resolve_model_spec("v1.7", {"architecture": "CrowdV17"}).version, "v1.7")
        self.assertEqual(reg.resolve_optimizer_spec({"modelVersion": "v1.7"}, "any").name, "adamw")

    def test_unregistered_model_or_inner_optimizer_raises_cleanly(self):
        reg = client.registry
        with self.assertRaises(reg.UnsupportedModelError):
            reg.resolve_model_spec("v1.8", {"modelVersion": "v1.8", "architecture": "CrowdV18"})
        with self.assertRaises(reg.UnsupportedModelError):
            reg.resolve_model_spec("v1.7", {"modelVersion": "v1.7", "architecture": "UnknownArch"})
        with self.assertRaises(reg.UnsupportedOptimizerError):
            reg.resolve_optimizer_spec({"modelVersion": "v1.7", "innerOptimizer": "normuon"}, "any")

    def test_stacked_candidate_can_register_model_optimizer_and_capabilities(self):
        reg = client.registry
        dummy_spec = reg.ModelSpec(
            version="v1.8-test",
            aliases=(),
            architectures=("DummyV18",),
            build_model=lambda *a, **kw: "dummy-model",
            build_replica=lambda *a, **kw: "dummy-replica",
            recommend_batch_size=lambda *a, **kw: 2,
            uses_deltanet_kernel=True,
            preview_tokenizer_version="v1.7",
            default_token_bytes=2,
            hf_no_stream_fallback=True,
            is_v17_family=True,
            capabilities=("dummy_cap",),
        )
        dummy_opt = reg.OptimizerSpec(
            name="dummy_opt",
            aliases=(),
            build_optimizers=lambda *a, **kw: ("ob", "oe"),
            supports_solo_persist=False,
            capabilities=("dummy_opt_cap",),
        )
        try:
            reg.register_model(dummy_spec)
            reg.register_optimizer(dummy_opt)
            self.assertIn("v1.8-test", reg.supported_model_versions())
            caps = reg.client_capabilities()
            self.assertIn("dummy_cap", caps)
            self.assertIn("dummy_opt_cap", caps)
            self.assertIs(reg.resolve_model_spec("v1.8-test", {"architecture": "DummyV18"}), dummy_spec)
            self.assertIs(reg.resolve_optimizer_spec({"innerOptimizer": "dummy_opt"}), dummy_opt)
            proto = client.client_headers._protocol_headers()
            self.assertIn("v1.8-test", proto["X-Client-Model-Versions"])
            self.assertIn("dummy_cap", proto["X-Client-Capabilities"])
            self.assertIn("dummy_opt_cap", proto["X-Client-Capabilities"])
        finally:
            reg.unregister_model("v1.8-test")
            reg.unregister_optimizer("dummy_opt")
        self.assertEqual(reg.supported_model_versions(), ("v1.6", "v1.7"))


class ProtocolHeadersAnd426Tests(unittest.TestCase):
    def test_protocol_and_hardware_headers_include_capabilities_and_spk3(self):
        proto = client.client_headers._protocol_headers()
        self.assertEqual(proto["X-Client-Model-Versions"], "v1.6,v1.7")
        self.assertIn("X-Client-Capabilities", proto)
        self.assertIn("X-Client-SPK3", proto)
        self.assertIn("X-Client-Engram-Codec", proto)
        self.assertIn("X-Client-DeltaNet-Kernel", proto)

        hw = client.client_headers._hardware_headers()
        self.assertEqual(hw["X-Client-Model-Versions"], proto["X-Client-Model-Versions"])
        self.assertEqual(hw["X-Client-Capabilities"], proto["X-Client-Capabilities"])

    def test_round_wait_handles_http_426_with_required_model_version(self):
        resp = SimpleNamespace(
            status_code=426,
            headers={"X-Required-Model-Version": "v1.8"},
            text='{"detail":"Client update required"}',
            json=lambda: {"detail": "Client update required"},
        )
        events = _Events()
        se = threading.Event()
        with mock.patch.object(client.transport, "_get_with_failover", return_value=resp):
            with self.assertRaises(client.errors.CoordinatorRejected) as ctx:
                client.round_wait.wait_for_round("https://srv", {}, se, events)
        self.assertEqual(ctx.exception.status, 426)
        self.assertIn("v1.8", str(ctx.exception))

    def test_task_fetch_surfaces_required_model_version_and_backfills_canary_header(self):
        # 1. HTTP 426 carries X-Required-Model-Version into CoordinatorRejected.
        resp_426 = SimpleNamespace(
            status_code=426,
            headers={"X-Required-Model-Version": "v1.8"},
            text='{"detail":"Upgrade"}',
            json=lambda: {"detail": "Upgrade"},
        )
        events = _Events()
        se = threading.Event()
        with mock.patch.object(client.transport, "_get_with_failover", return_value=resp_426):
            with self.assertRaises(client.errors.CoordinatorRejected) as ctx:
                client.task_fetch.fetch_task_metadata("https://srv", {}, se, events)
        self.assertEqual(ctx.exception.status, 426)
        self.assertIn("v1.8", str(ctx.exception))

        # 2. HTTP 200 backfills md["canary"] from X-Canary-Track header when body omits it.
        resp_200 = SimpleNamespace(
            status_code=200,
            headers={"content-type": "application/json", "X-Canary-Track": "v1.7-shadow"},
            json=lambda: {"taskId": "canary:v1.7-shadow:100001:p1", "crossCheck": {"enabled": False}},
        )
        with mock.patch.object(client.transport, "_get_with_failover", return_value=resp_200):
            md = client.task_fetch.fetch_task_metadata("https://srv", {}, se, events)
        self.assertEqual(md["canary"]["trackId"], "v1.7-shadow")

    def test_heartbeat_handles_disjoint_canary_rounds_and_http_426(self):
        events = _Events()
        se = threading.Event()
        # Disjoint canary round (100001) switching back to canonical (62) stops the round cleanly.
        hb = client.heartbeat.HeartbeatManager("https://srv", {}, 100001, se, events)
        calls = [
            SimpleNamespace(status_code=200, headers={}, json=lambda: {"status": "ok"}),
            SimpleNamespace(status_code=200, headers={}, json=lambda: {"current_round": 62}),
        ]
        def fake_get(srv, path, **kw):
            if calls:
                r = calls.pop(0)
                if not calls:
                    hb.shutdown.set()
                return r
            hb.shutdown.set()
            return SimpleNamespace(status_code=200, headers={}, json=lambda: {"current_round": 62})

        with mock.patch.object(client.transport, "_get_with_failover", side_effect=fake_get):
            hb._r()
        self.assertTrue(hb.should_stop())
        self.assertIsNone(hb.rejected)

        # HTTP 426 on /fl/round_status records rejected_status == 426.
        hb2 = client.heartbeat.HeartbeatManager("https://srv", {}, 62, se, events)
        calls2 = [
            SimpleNamespace(status_code=200, headers={}, json=lambda: {"status": "ok"}),
            SimpleNamespace(
                status_code=426,
                headers={"X-Required-Model-Version": "v1.8"},
                text='{"detail":"promoted"}',
                json=lambda: {"detail": "promoted"},
            ),
        ]
        with mock.patch.object(client.transport, "_get_with_failover", side_effect=lambda *a, **kw: calls2.pop(0)):
            hb2._r()
        self.assertEqual(hb2.rejected_status, 426)
        self.assertIn("v1.8", hb2.rejected)


class CrossTrackStateIsolationTests(unittest.TestCase):
    def test_solo_adamw_resets_across_canary_and_canonical_tracks_at_same_step(self):
        cfg = {"max_step_gap": 64, "max_age_s": 14400.0}
        now = 1_700_000_000.0
        meta_canon = {
            "schema": client.solo_adamw.SCHEMA,
            "token": "abc",
            "model_version": "v1.7",
            "track_id": "",
            "global_step": 62,
            "saved_at": now - 10.0,
        }
        # Same canonical track -> valid (None).
        self.assertIsNone(client.solo_adamw._meta_expiry_reason(
            meta_canon, model_version="v1.7", global_step=62, now_ts=now, cfg=cfg, track_id=""
        ))
        # Switching to a v1.7 canary track at the SAME global_step -> MUST reset!
        self.assertEqual(client.solo_adamw._meta_expiry_reason(
            meta_canon, model_version="v1.7", global_step=62, now_ts=now, cfg=cfg, track_id="v1.7-shadow"
        ), "reset_track")
        # Switching between two different canary tracks -> MUST reset!
        meta_c1 = dict(meta_canon, track_id="v1.7-cand1")
        self.assertEqual(client.solo_adamw._meta_expiry_reason(
            meta_c1, model_version="v1.7", global_step=62, now_ts=now, cfg=cfg, track_id="v1.7-cand2"
        ), "reset_track")
        # Continuing the same canary track -> valid (None).
        self.assertIsNone(client.solo_adamw._meta_expiry_reason(
            meta_c1, model_version="v1.7", global_step=63, now_ts=now, cfg=cfg, track_id="v1.7-cand1"
        ))

    def test_sparse_error_feedback_layout_isolates_canary_tracks(self):
        client.sparse_delta._sparse_reset_feedback()
        cfg = SimpleNamespace(error_feedback=True)
        _, info_canon = client.sparse_delta._prepare_solo_feedback(
            is_solo=True, container="spk2", total=16, frac=0.1, cfg=cfg,
            global_step=62, model_version="v1.7", track_id="",
        )
        _, info_canary = client.sparse_delta._prepare_solo_feedback(
            is_solo=True, container="spk2", total=16, frac=0.1, cfg=cfg,
            global_step=62, model_version="v1.7", track_id="v1.7-shadow",
        )
        self.assertNotEqual(info_canon["layout"], info_canary["layout"])
        client.sparse_delta._sparse_reset_feedback()


class CanaryCacheAndDashTests(unittest.TestCase):
    def test_hf_cache_retains_canonical_anchor_alongside_canary_revision(self):
        self.assertEqual(client.hf_cache.MAX_CACHED_REVISIONS, 2)
        self.assertGreaterEqual(client.hf_cache.MAX_HF_CACHE_GB, 8.0)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoints"
            blobs = ckpt / "hf_weights" / "blobs"
            blobs.mkdir(parents=True)
            canon_anchor = blobs / "model__111__10.safetensors"
            canon_target = blobs / "model__222__10.safetensors"
            canary_target = blobs / "model__333__10.safetensors"
            for p, ts in ((canon_anchor, 100.0), (canon_target, 200.0), (canary_target, 300.0)):
                p.write_bytes(b"x" * 10)
                os.utime(p, (ts, ts))
            client.hf_cache.record_role_anchor(blobs, "model", canon_target.name, canon_anchor.name)

            with mock.patch.object(client.storage, "CHECKPOINT_DIR", ckpt), \
                 mock.patch.object(client.hf_cache.launcher, "CLIENT_FILE", Path(tmp) / "client.py"), \
                 mock.patch.object(client.hf_cache.upload, "_upload_active", lambda: False):
                client.hf_cache.prune_hf_cache()

            self.assertTrue(canary_target.exists())
            self.assertTrue(canon_target.exists())
            self.assertTrue(canon_anchor.exists(), "canonical patch anchor must survive a canary task")

    def test_canary_task_event_and_dash_synchronous_settlement(self):
        md = {
            "taskId": "canary:v1.7-shadow:100001:p1",
            "canary": {"trackId": "v1.7-shadow", "label": "Shadow v1.7", "routeReason": "sticky_lease"},
            "shardConfig": {"shardId": "p1", "total": 1},
            "datasetConfig": {"chunkIdx": 4, "epoch": 0},
        }
        ev = client.task_meta._task_event(md, md["taskId"], 500, 100001)
        self.assertEqual(ev["canaryTrackId"], "v1.7-shadow")

        # Canonical task omits canaryTrackId cleanly.
        md_canon = {"taskId": "t1", "shardConfig": {"shardId": "p2", "total": 2}, "datasetConfig": {"chunkIdx": 1}}
        ev_canon = client.task_meta._task_event(md_canon, "t1", 500, 62)
        self.assertNotIn("canaryTrackId", ev_canon)

        # dash.task_result settles accepted canary solo tasks immediately as "ok" without /api/public_log.
        t0 = 1_700_000_000.0
        t_row = {"kind": "task", "ts": t0, "taskId": md["taskId"], "pool": "p1", "canaryTrackId": "v1.7-shadow"}
        end_row = {"kind": "task_end", "ts": t0 + 120.0, "taskId": md["taskId"], "result": "submitted", "canaryTrackId": "v1.7-shadow"}
        self.assertEqual(client.dash.task_result(t_row, [t_row, end_row], now=t0 + 20000.0), "ok")


if __name__ == "__main__":
    unittest.main()
