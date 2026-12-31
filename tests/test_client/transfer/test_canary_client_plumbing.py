"""Unit tests for Canary Server Mode client plumbing (no experimental candidates registered)."""
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from support.stub_client import _Events, client


class ModelAndOptimizerRegistryTests(unittest.TestCase):
    def test_defaults_advertise_v16_v17_and_v18_canary_candidate(self):
        reg = client.registry
        self.assertEqual(reg.supported_model_versions(), ("v1.6", "v1.7", "v1.8"))
        self.assertEqual(reg.resolve_model_spec(None, None).version, "v1.6")
        self.assertEqual(reg.resolve_model_spec("v1.6", {"architecture": "SotaGPT"}).version, "v1.6")
        self.assertEqual(reg.resolve_model_spec("v1.7", {"architecture": "CrowdV17"}).version, "v1.7")
        self.assertEqual(reg.resolve_model_spec("v1.8", {"architecture": "CrowdV18"}).version, "v1.8")
        self.assertEqual(reg.resolve_optimizer_spec({"modelVersion": "v1.7"}, "any").name, "adamw")
        self.assertEqual(reg.resolve_optimizer_spec({"modelVersion": "v1.8", "innerOptimizer": "normuon"}, "any").name, "normuon")

    def test_unregistered_model_or_inner_optimizer_raises_cleanly(self):
        reg = client.registry
        with self.assertRaises(reg.UnsupportedModelError):
            reg.resolve_model_spec("v1.9", {"modelVersion": "v1.9", "architecture": "CrowdV19"})
        with self.assertRaises(reg.UnsupportedModelError):
            reg.resolve_model_spec("v1.7", {"modelVersion": "v1.7", "architecture": "UnknownArch"})
        with self.assertRaises(reg.UnsupportedOptimizerError):
            reg.resolve_optimizer_spec({"modelVersion": "v1.7", "innerOptimizer": "unknown_opt"}, "any")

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
        self.assertEqual(reg.supported_model_versions(), ("v1.6", "v1.7", "v1.8"))


class ProtocolHeadersAnd426Tests(unittest.TestCase):
    def test_protocol_and_hardware_headers_include_capabilities_and_spk3(self):
        proto = client.client_headers._protocol_headers()
        self.assertEqual(proto["X-Client-Model-Versions"], "v1.6,v1.7,v1.8")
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
        t_row = {"kind": "task", "ts": t0, "taskId": md["taskId"], "pool": "p1", "chunk": 4, "canaryTrackId": "v1.7-shadow"}
        end_row = {"kind": "task_end", "ts": t0 + 120.0, "taskId": md["taskId"], "result": "submitted", "canaryTrackId": "v1.7-shadow"}
        self.assertEqual(client.dash.task_result(t_row, [t_row, end_row], now=t0 + 20000.0), "ok")
        # dash.build_activity also displays accepted canary tasks as "accepted" (never "waiting for the cross-check" / "no result found").
        act = client.dash.build_activity([t_row, end_row], now=t0 + 20000.0)
        end_items = [row for row in act if "accepted" in row["a"] or "Uploaded" in row["a"]]
        self.assertEqual(len(end_items), 1)
        self.assertEqual(end_items[0]["k"], "ok")
        self.assertIn("canary (v1.7-shadow)", end_items[0]["b"])

    def test_v18_registered_family_flows_through_memory_estimate_offload_and_case_registry(self):
        # Default optimizer registry contains adamw and v1.8's normuon.
        self.assertEqual(set(client.registry._OPTIMIZERS_BY_NAME.keys()), {"adamw", "normuon"})
        self.assertTrue(client.registry.resolve_optimizer_spec().supports_optim_offload)

        v19_spec = client.registry.ModelSpec(
            version="v1.9-test",
            aliases=("1.9-test",),
            architectures=("CrowdV19Test",),
            is_v17_family=True,
            uses_deltanet_kernel=True,
            default_token_bytes=2,
        )
        client.registry.register_model(v19_spec)
        try:
            # Case-insensitive replacement must not create duplicate entries in supported_model_versions().
            client.registry.register_model(client.registry.ModelSpec(
                version="V1.9-TEST", aliases=("1.9-test",), architectures=("CrowdV19Test",), is_v17_family=True,
            ))
            self.assertEqual(sum(1 for v in client.registry.supported_model_versions() if v.lower() == "v1.9-test"), 1)

            cfg_v19 = {"modelVersion": "v1.9-test", "architecture": "CrowdV19Test", "dim": 1536, "vocabSize": 65536,
                       "numEntryLayers": 6, "numCoreLayers": 8, "numExitLayers": 6, "numLoops": 2}
            self.assertTrue(client.memory_estimate._is_v17_cfg(cfg_v19))
            ms = client.memory_estimate.ModelSpec.from_config(cfg_v19)
            self.assertTrue(ms.is_v17)
            self.assertEqual(ms.n_phys_layers, 20)

            # Stale modelConfig.modelVersion="v1.7" paired with architecture="CrowdV19Test" still resolves v1.7-family.
            cfg_stale = dict(cfg_v19, modelVersion="v1.7")
            self.assertTrue(client.memory_estimate._is_v17_cfg(cfg_stale))

            # offload_plan._model_cfg_for recognizes registered v1.7-family models even without _is_crowd_v17=True.
            fake_model = SimpleNamespace(_is_crowd_v17=False, model_version="v1.9-test", model_cfg=cfg_v19)
            self.assertEqual(client.offload_plan._model_cfg_for(fake_model), cfg_v19)
        finally:
            client.registry.unregister_model("v1.9-test")

    def test_hf_cache_prune_cleans_legacy_anchor_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoints"
            blobs = ckpt / "hf_weights" / "blobs"
            blobs.mkdir(parents=True)
            old_anchor = blobs / "model__000__10.safetensors"
            old_target = blobs / "model__111__10.safetensors"
            new1 = blobs / "model__222__10.safetensors"
            new2 = blobs / "model__333__10.safetensors"
            for p, ts in ((old_anchor, 100.0), (old_target, 150.0), (new1, 200.0), (new2, 300.0)):
                p.write_bytes(b"x" * 10)
                os.utime(p, (ts, ts))
            client.hf_cache.record_role_anchor(blobs, "model", old_target.name, old_anchor.name)
            with mock.patch.object(client.storage, "CHECKPOINT_DIR", ckpt), \
                 mock.patch.object(client.hf_cache.launcher, "CLIENT_FILE", Path(tmp) / "client.py"), \
                 mock.patch.object(client.hf_cache.upload, "_upload_active", lambda: False):
                client.hf_cache.prune_hf_cache()
            self.assertFalse((blobs / "model.anchors.json").exists())
            self.assertFalse((blobs / "model.anchor").exists(), "legacy .anchor must be removed when all mappings expire")


if __name__ == "__main__":
    unittest.main()
