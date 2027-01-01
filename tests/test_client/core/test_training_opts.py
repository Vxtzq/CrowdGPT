"""Persisted UI controls for attention kernel (Auto/cuDNN/Fastest) and the R9700 FLA profile."""
import json
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from crowdgpt.client.app import web_app, web_sink
from support.stub_client import _Events, client

CLIENT_HTML = Path(__file__).resolve().parents[3] / "client.html"


class TrainingOptsPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        p = mock.patch.object(client.storage, "CHECKPOINT_DIR", self.tmp)
        p.start(); self.addCleanup(p.stop)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start(); self.addCleanup(env.stop)
        for k in ("CROWDGPT_ATTN", "CROWDGPT_R9700_FLA", "CROWDGPT_CUDA_KERNELS", "CROWDGPT_V2_ENGINE", "CROWDGPT_DISABLE_BNB"):
            os.environ.pop(k, None)

    def test_defaults_and_roundtrip(self):
        opts = client.training_opts
        self.assertEqual(opts.load(), {"attn": "auto", "r9700_fla": False, "cuda_kernels": False, "v2_engine": False})
        self.assertEqual(opts.effective_attn(), "auto")
        self.assertFalse(opts.effective_r9700_fla())
        self.assertFalse(opts.effective_cuda_kernels())
        self.assertFalse(opts.effective_v2_engine())

        saved = opts.save(attn="cudnn")
        self.assertEqual(saved, {"attn": "cudnn", "r9700_fla": False, "cuda_kernels": False, "v2_engine": False})
        self.assertEqual(opts.effective_attn(), "cudnn")

        saved = opts.save(r9700_fla=True)
        self.assertEqual(saved, {"attn": "cudnn", "r9700_fla": True, "cuda_kernels": False, "v2_engine": False})
        self.assertEqual(opts.load(), {"attn": "cudnn", "r9700_fla": True, "cuda_kernels": False, "v2_engine": False})
        self.assertTrue(opts.effective_r9700_fla())

        saved = opts.save(cuda_kernels=True)
        self.assertEqual(saved, {"attn": "cudnn", "r9700_fla": True, "cuda_kernels": True, "v2_engine": False})
        self.assertTrue(opts.effective_cuda_kernels())

        saved = opts.save(v2_engine=True)
        self.assertEqual(saved, {"attn": "cudnn", "r9700_fla": True, "cuda_kernels": True, "v2_engine": True})
        self.assertTrue(opts.effective_v2_engine())

    def test_cuda_kernels_stay_the_same_until_the_round_ends(self):
        # A change halfway made the recomputed forward use other kernels and failed the round.
        opts = client.training_opts
        seen = []

        def round_(*_a, **_k):
            seen.append(opts._SAVED_CUDA_KERNELS)
            saved = opts.save(cuda_kernels=not opts.load()["cuda_kernels"])
            opts.load()
            seen.append(opts._SAVED_CUDA_KERNELS)
            self.assertEqual(opts.effective_cuda_kernels(), saved["cuda_kernels"])   # Settings shows the new choice
            if len(seen) == 2:
                raise RuntimeError("a failed round lets go too")

        with mock.patch.object(client.rounds, "run_single_round_wrapper", round_), \
             mock.patch.object(client.backend_setup, "_gpu_preflight", return_value=True), \
             mock.patch.object(client.vram_budget, "apply_vram_override"):
            client.session_loop.run_round_loop(
                server_url="", get_auth_token=lambda: "", get_vram_gb=lambda: 0, stop_event=threading.Event(),
                emit=lambda *_a: None, max_rounds=3, sleep=lambda _s: None)
        self.assertEqual(seen, [False, False, True, True, False, False])
        self.assertTrue(opts._SAVED_CUDA_KERNELS)   # the last choice, now that no round is running

    def test_invalid_or_corrupt_file_falls_back_to_defaults(self):
        opts = client.training_opts
        opts.opts_file().write_text("{not json", encoding="utf-8")
        self.assertEqual(opts.load(), {"attn": "auto", "r9700_fla": False, "cuda_kernels": False, "v2_engine": False})

        opts.opts_file().write_text(json.dumps({"attn": "bogus", "r9700_fla": 1, "cuda_kernels": 1, "v2_engine": 1}), encoding="utf-8")
        self.assertEqual(opts.load(), {"attn": "auto", "r9700_fla": True, "cuda_kernels": True, "v2_engine": True})

        self.assertEqual(opts.save(attn="unknown")["attn"], "auto")

    def test_env_vars_beat_saved_options(self):
        opts = client.training_opts
        opts.save(attn="cudnn", r9700_fla=True, cuda_kernels=True, v2_engine=True)
        with mock.patch.dict(os.environ, {"CROWDGPT_ATTN": "chunked", "CROWDGPT_R9700_FLA": "0", "CROWDGPT_CUDA_KERNELS": "0", "CROWDGPT_V2_ENGINE": "0"}):
            self.assertEqual(opts.effective_attn(), "chunked")
            self.assertFalse(opts.effective_r9700_fla())
            self.assertFalse(opts.effective_cuda_kernels())
            self.assertFalse(opts.effective_v2_engine())
            self.assertEqual(opts.env_overrides(), {"attn": "chunked", "r9700_fla": False, "cuda_kernels": False, "v2_engine": False})

        opts.save(attn="auto", r9700_fla=False, cuda_kernels=False, v2_engine=False)
        with mock.patch.dict(os.environ, {"CROWDGPT_ATTN": "fastest", "CROWDGPT_R9700_FLA": "1", "CROWDGPT_CUDA_KERNELS": "1", "CROWDGPT_V2_ENGINE": "1"}):
            self.assertEqual(opts.effective_attn(), "fastest")
            self.assertTrue(opts.effective_r9700_fla())
            self.assertTrue(opts.effective_cuda_kernels())
            self.assertTrue(opts.effective_v2_engine())

    def test_r9700_env_accepts_the_same_words_as_the_other_switches(self):
        opts = client.training_opts
        for raw, on in (("1", True), ("true", True), ("On", True), (" yes ", True), ("0", False), ("false", False), ("off", False)):
            with self.subTest(raw=raw), mock.patch.dict(os.environ, {"CROWDGPT_R9700_FLA": raw}):
                self.assertIs(opts.effective_r9700_fla({"r9700_fla": not on}), on)
                self.assertIs(opts.env_overrides()["r9700_fla"], on)
        with mock.patch.dict(os.environ, {"CROWDGPT_R9700_FLA": ""}):
            self.assertIsNone(opts.env_overrides()["r9700_fla"])
            self.assertTrue(opts.effective_r9700_fla({"r9700_fla": True}))


class HardwareCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        p = mock.patch.object(client.storage, "CHECKPOINT_DIR", self.tmp)
        p.start(); self.addCleanup(p.stop)
        p2 = mock.patch.object(client.storage, "_MULTI_GPU_INDICES", [])
        p2.start(); self.addCleanup(p2.stop)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start(); self.addCleanup(env.stop)
        for k in ("CROWDGPT_ATTN", "CROWDGPT_R9700_FLA", "CROWDGPT_CUDA_KERNELS", "CROWDGPT_V2_ENGINE", "CROWDGPT_DISABLE_BNB"):
            os.environ.pop(k, None)

    def test_nvidia_cuda_allows_cudnn_on_any_card_and_disables_r9700(self):
        payload = client.training_opts.event_payload(
            available={"cuda": True, "cpu": True},
            selected_backend="cuda",
            gpus=[{"idx": 0, "name": "NVIDIA GeForce RTX 4090", "vram_gb": 24.0, "arch_ok": True}],
            selected_gpus=[0],
        )
        self.assertTrue(payload["attn_supported"])
        self.assertTrue(payload["cudnn_supported"])
        self.assertTrue(payload["cuda_kernels_supported"])
        self.assertFalse(payload["r9700_supported"])
        self.assertIn("R9700", payload["r9700_reason"])

    def test_rocm_r9700_enables_r9700_and_greys_out_cudnn(self):
        gpus = [{"idx": 0, "name": "AMD Radeon AI PRO R9700", "vram_gb": 32.0, "arch_ok": True}]
        payload = client.training_opts.event_payload(
            available={"rocm": True, "cpu": True},
            selected_backend="rocm",
            gpus=gpus,
            selected_gpus=[0],
            vram_gb=0.0,
        )
        self.assertTrue(payload["attn_supported"])
        self.assertFalse(payload["cudnn_supported"])
        self.assertIn("NVIDIA CUDA", payload["cudnn_reason"])
        self.assertTrue(payload["r9700_supported"])
        self.assertFalse(payload["r9700_vram_warning"])

        capped = client.training_opts.event_payload(
            available={"rocm": True, "cpu": True},
            selected_backend="rocm",
            gpus=gpus,
            selected_gpus=[0],
            vram_gb=12.0,
        )
        self.assertTrue(capped["r9700_supported"])
        self.assertTrue(capped["r9700_vram_warning"])

    def test_rocm_non_r9700_or_multigpu_disables_r9700(self):
        p_9070 = client.training_opts.event_payload(
            available={"rocm": True, "cpu": True},
            selected_backend="rocm",
            gpus=[{"idx": 0, "name": "AMD Radeon RX 9070 XT", "vram_gb": 16.0, "arch_ok": True}],
            selected_gpus=[0],
        )
        self.assertFalse(p_9070["r9700_supported"])

        p_multi = client.training_opts.event_payload(
            available={"rocm": True, "cpu": True},
            selected_backend="rocm",
            gpus=[
                {"idx": 0, "name": "AMD Radeon AI PRO R9700", "vram_gb": 32.0, "arch_ok": True},
                {"idx": 1, "name": "AMD Radeon AI PRO R9700", "vram_gb": 32.0, "arch_ok": True},
            ],
            selected_gpus=[0, 1],
        )
        self.assertFalse(p_multi["r9700_supported"])
        self.assertIn("multi-GPU", p_multi["r9700_reason"])

        with mock.patch.dict(os.environ, {"CROWDGPT_DISABLE_BNB": "1"}):
            p_nobnb = client.training_opts.event_payload(
                available={"rocm": True, "cpu": True},
                selected_backend="rocm",
                gpus=[{"idx": 0, "name": "AMD Radeon AI PRO R9700", "vram_gb": 32.0, "arch_ok": True}],
                selected_gpus=[0],
            )
            self.assertFalse(p_nobnb["r9700_supported"])
            self.assertIn("CROWDGPT_DISABLE_BNB", p_nobnb["r9700_reason"])

    def test_burn_backend_and_probing_disable_both(self):
        p_burn = client.training_opts.event_payload(
            available={"cuda": True, "burn-cuda": True, "cpu": True},
            selected_backend="burn-cuda",
            gpus=[{"idx": 0, "name": "NVIDIA GeForce RTX 5080", "vram_gb": 16.0, "arch_ok": True}],
            selected_gpus=[0],
            is_native=True,
        )
        self.assertFalse(p_burn["attn_supported"])
        self.assertFalse(p_burn["cudnn_supported"])
        self.assertFalse(p_burn["cuda_kernels_supported"])
        self.assertFalse(p_burn["r9700_supported"])
        self.assertIn("Burn", p_burn["attn_reason"])

        p_probe = client.training_opts.event_payload(available={"cpu": True}, selected_backend="auto", probing=True)
        self.assertTrue(p_probe["probing"])
        self.assertFalse(p_probe["attn_supported"])
        self.assertFalse(p_probe["cuda_kernels_supported"])
        self.assertFalse(p_probe["r9700_supported"])


class DeviceSettingsApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        p = mock.patch.object(client.storage, "CHECKPOINT_DIR", self.tmp)
        p.start(); self.addCleanup(p.stop)
        p2 = mock.patch.object(client.storage, "_MULTI_GPU_INDICES", [])
        p2.start(); self.addCleanup(p2.stop)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start(); self.addCleanup(env.stop)
        for k in ("CROWDGPT_ATTN", "CROWDGPT_R9700_FLA", "CROWDGPT_CUDA_KERNELS", "CROWDGPT_V2_ENGINE", "CROWDGPT_DISABLE_BNB"):
            os.environ.pop(k, None)

        api = self.api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = self.events = _Events()
        api.thread = None
        api.selected_backend = "cuda"
        api.vram_gb = 0.0
        api._vram_file = self.tmp / "selected_vram.json"
        api._backend_file = self.tmp / "selected_backend.json"
        stub_patch = mock.patch.multiple(client.burn_backend, torch_stub_active=lambda: False, torch_available=lambda: True)
        stub_patch.start(); self.addCleanup(stub_patch.stop)
        cache_patch = mock.patch.dict(
            client.hwprobe._BACKEND_CACHE,
            {
                "available": {"cuda": True, "cpu": True},
                "gpus": [{"idx": 0, "name": "NVIDIA GeForce RTX 4080", "vram_gb": 16.0, "arch_ok": True}],
                "preferred": "cuda",
                "busy": False,
            },
            clear=False,
        )
        cache_patch.start(); self.addCleanup(cache_patch.stop)

    def test_get_backends_and_setters_emit_training_options(self):
        self.api.get_backends()
        opts_events = [d for ev, d in self.events.items if ev == "training_options"]
        self.assertEqual(len(opts_events), 1)
        self.assertEqual(opts_events[0]["attn"], "auto")
        self.assertTrue(opts_events[0]["cudnn_supported"])
        self.assertFalse(opts_events[0]["r9700_supported"])

        self.api.thread = SimpleNamespace(is_alive=lambda: True)
        self.api.set_attn("cudnn")
        self.assertEqual(client.training_opts.load()["attn"], "cudnn")
        self.assertTrue(any("cuDNN" in m and "next round" in m for m in self.events.logs()))
        latest = [d for ev, d in self.events.items if ev == "training_options"][-1]
        self.assertEqual(latest["attn"], "cudnn")

        self.api.set_r9700_fla(True)
        self.assertTrue(client.training_opts.load()["r9700_fla"])
        self.assertTrue(any("R9700 BF16/FLA profile: On" in m and "next round" in m for m in self.events.logs()))

        self.api.set_cuda_kernels(True)
        self.assertTrue(client.training_opts.load()["cuda_kernels"])
        self.assertTrue(any("Custom CUDA kernels: On" in m and "next round" in m for m in self.events.logs()))

    def test_env_override_logs_and_does_not_overwrite_saved_pref(self):
        with mock.patch.dict(os.environ, {"CROWDGPT_ATTN": "fastest", "CROWDGPT_R9700_FLA": "1", "CROWDGPT_CUDA_KERNELS": "1", "CROWDGPT_V2_ENGINE": "1"}):
            self.api.set_attn("cudnn")
            self.api.set_r9700_fla(False)
            self.api.set_cuda_kernels(False)
            self.api.set_v2_engine(False)
        self.assertEqual(client.training_opts.load(), {"attn": "auto", "r9700_fla": False, "cuda_kernels": False, "v2_engine": False})
        self.assertTrue(any("CROWDGPT_ATTN=fastest" in m for m in self.events.logs()))
        self.assertTrue(any("CROWDGPT_R9700_FLA=1" in m for m in self.events.logs()))
        self.assertTrue(any("CROWDGPT_CUDA_KERNELS=1" in m for m in self.events.logs()))
        self.assertTrue(any("CROWDGPT_V2_ENGINE=1" in m for m in self.events.logs()))

    def test_web_api_allowlist_includes_training_option_setters(self):
        self.assertIn("set_attn", web_app.WEB_API_METHODS)
        self.assertIn("set_r9700_fla", web_app.WEB_API_METHODS)
        self.assertIn("set_cuda_kernels", web_app.WEB_API_METHODS)
        self.assertIn("set_v2_engine", web_app.WEB_API_METHODS)
        self.assertIn("check_v2_deps", web_app.WEB_API_METHODS)
        self.assertEqual(web_sink.WEB_STATE_GROUPS.get("training_options"), "training_options")
        self.assertEqual(web_sink.WEB_STATE_GROUPS.get("v2_deps"), "v2_deps")


class ClientHtmlTrainingOptionsTests(unittest.TestCase):
    def test_settings_controls_and_wiring_present(self):
        html = CLIENT_HTML.read_text(encoding="utf-8")
        for token in (
            'id="dz-s-attn-row"',
            'id="attn-select"',
            'id="attn-note"',
            'id="dz-s-r9700-row"',
            'id="r9700-fla-toggle"',
            'id="r9700-note"',
            'id="dz-s-cuda-kernels-row"',
            'id="cuda-kernels-toggle"',
            'id="cuda-kernels-note"',
            'id="dz-s-v2-engine-row"',
            'id="v2-engine-toggle"',
            'id="v2-engine-note"',
            'id="btn-v2-deps"',
            'id="v2-deps-box"',
            "ev==='training_options'",
            "ev==='v2_deps'",
            "callApi('set_attn'",
            "callApi('set_r9700_fla'",
            "callApi('set_cuda_kernels'",
            "callApi('set_v2_engine'",
            "callApi('check_v2_deps'",
            "'set_attn','set_r9700_fla','set_cuda_kernels','set_v2_engine','check_v2_deps'",
        ):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
