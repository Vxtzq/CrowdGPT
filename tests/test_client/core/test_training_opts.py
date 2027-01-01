"""Persisted UI controls for attention kernel (Auto/cuDNN/Fastest) and the R9700 FLA profile."""
import json
import os
import shutil
import tempfile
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

        # Mutual exclusion: enabling custom CUDA kernels clears R9700 and v2 Rust engine.
        saved = opts.save(cuda_kernels=True)
        self.assertEqual(saved, {"attn": "cudnn", "r9700_fla": False, "cuda_kernels": True, "v2_engine": False})
        self.assertTrue(opts.effective_cuda_kernels())
        self.assertFalse(opts.effective_r9700_fla())

        # Mutual exclusion: enabling v2 Rust engine clears custom CUDA kernels and R9700.
        saved = opts.save(v2_engine=True)
        self.assertEqual(saved, {"attn": "cudnn", "r9700_fla": False, "cuda_kernels": False, "v2_engine": True})
        self.assertTrue(opts.effective_v2_engine())
        self.assertFalse(opts.effective_cuda_kernels())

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
        k_vals = [o["value"] for o in payload["kernel_options"]]
        self.assertIn("pytorch", k_vals)
        self.assertIn("cuda_kernels", k_vals)
        self.assertNotIn("r9700_fla", k_vals)
        attn_vals = [o["value"] for o in payload["attn_options"]]
        self.assertEqual(attn_vals, ["auto", "cudnn", "fastest"])

    def test_kernel_dropdown_filters_strictly_to_detected_hardware(self):
        # CPU-only host: only Standard PyTorch (no CUDA, no R9700, no v2 Rust, no cuDNN).
        p_cpu = client.training_opts.event_payload(
            available={"cpu": True},
            selected_backend="cpu",
            gpus=[],
        )
        self.assertEqual([o["value"] for o in p_cpu["kernel_options"]], ["pytorch"])
        self.assertEqual([o["value"] for o in p_cpu["attn_options"]], ["auto", "fastest"])
        self.assertFalse(p_cpu["v2_engine_supported"])

        # Apple Silicon MPS host: Standard PyTorch + Metal and v2 Rust (no CUDA, no R9700, no cuDNN).
        with mock.patch("platform.system", return_value="Darwin"), \
             mock.patch("platform.machine", return_value="arm64"):
            p_mps = client.training_opts.event_payload(
                available={"mps": True, "cpu": True},
                selected_backend="mps",
                gpus=[{"idx": 0, "name": "Apple M3 Max", "vram_gb": 36.0, "arch_ok": True}],
            )
        mps_vals = [o["value"] for o in p_mps["kernel_options"]]
        self.assertEqual(mps_vals, ["pytorch", "v2_rust"])
        self.assertEqual([o["value"] for o in p_mps["attn_options"]], ["auto", "fastest"])

        # Legacy dual-checked file (cuda_kernels=True AND v2_engine=True) never reports both active.
        client.training_opts.opts_file().write_text(
            json.dumps({"attn": "auto", "r9700_fla": False, "cuda_kernels": True, "v2_engine": True}),
            encoding="utf-8",
        )
        p_v2_active = client.training_opts.event_payload(
            available={"cuda": True, "v2-cuda": True, "cpu": True},
            selected_backend="v2-cuda",
            gpus=[{"idx": 0, "name": "NVIDIA GeForce RTX 4090", "vram_gb": 24.0, "arch_ok": True}],
            is_native=True,
        )
        self.assertEqual(p_v2_active["kernel_mode"], "v2_rust")
        self.assertTrue(p_v2_active["v2_engine"])
        self.assertFalse(p_v2_active["cuda_kernels"])
        self.assertTrue(p_v2_active["show_v2_deps"])
        # CUDA kernels option remains selectable so the user can switch back to PyTorch from the dropdown.
        self.assertIn("cuda_kernels", [o["value"] for o in p_v2_active["kernel_options"]])
        self.assertIn("pytorch", [o["value"] for o in p_v2_active["kernel_options"]])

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
        self.assertFalse(client.training_opts.load()["r9700_fla"])
        self.assertTrue(any("Custom CUDA kernels: On" in m and "next round" in m for m in self.events.logs()))

    def test_set_kernel_mode_mutually_exclusive_and_switches_backend(self):
        # Enable Custom CUDA kernels via dropdown.
        self.api.set_kernel_mode("cuda_kernels")
        self.assertEqual(client.training_opts.load()["cuda_kernels"], True)
        self.assertEqual(client.training_opts.load()["v2_engine"], False)
        self.assertEqual(self.api.selected_backend, "cuda")

        # Switching to v2_rust when v2-cuda is ready clears cuda_kernels AND switches selected_backend to v2-cuda!
        with mock.patch.dict(
            client.hwprobe._BACKEND_CACHE,
            {"available": {"cuda": True, "cpu": True, "v2-cuda": True, "v2-vulkan": True}},
            clear=False,
        ), mock.patch.object(client.burn_backend, "with_available", side_effect=lambda a, p=None: dict(a)):
            self.api.set_kernel_mode("v2_rust")
            self.assertEqual(self.api.selected_backend, "v2-cuda")
            saved = client.training_opts.load()
            self.assertTrue(saved["v2_engine"])
            self.assertFalse(saved["cuda_kernels"])
            self.assertFalse(saved["r9700_fla"])

            # Switching back to cuda_kernels clears v2_engine AND switches selected_backend back to cuda!
            self.api.set_kernel_mode("cuda_kernels")
            self.assertEqual(self.api.selected_backend, "cuda")
            saved = client.training_opts.load()
            self.assertFalse(saved["v2_engine"])
            self.assertTrue(saved["cuda_kernels"])

            # Direct set_backend("v2-cuda") also clears conflicting cuda_kernels flag.
            self.api.set_backend("v2-cuda")
            self.assertFalse(client.training_opts.load()["cuda_kernels"])

            # Switching back to Standard PyTorch clears all opt-in kernel flags and restores PyTorch backend.
            self.api.set_kernel_mode("pytorch")
            self.assertEqual(self.api.selected_backend, "cuda")
            saved = client.training_opts.load()
            self.assertEqual(saved, {"attn": "auto", "r9700_fla": False, "cuda_kernels": False, "v2_engine": False})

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

    def test_set_kernel_mode_only_blocked_when_env_forces_different_choice(self):
        opts = client.training_opts
        # CROWDGPT_R9700_FLA=0 must NOT block picking custom CUDA kernels, v2 Rust, or PyTorch!
        with mock.patch.dict(os.environ, {"CROWDGPT_R9700_FLA": "0"}), \
             mock.patch.dict(
                 client.hwprobe._BACKEND_CACHE,
                 {"available": {"cuda": True, "cpu": True, "v2-cuda": True}},
                 clear=False,
             ), \
             mock.patch.object(client.burn_backend, "with_available", side_effect=lambda a, p=None: dict(a)), \
             mock.patch("platform.system", return_value="Linux"), \
             mock.patch("platform.machine", return_value="x86_64"):
            self.assertEqual(opts.kernel_mode_env_blocker("r9700_fla"), "CROWDGPT_R9700_FLA=0")
            for mode in ("pytorch", "cuda_kernels", "v2_rust", "rs_rust", "burn_rust"):
                self.assertIsNone(opts.kernel_mode_env_blocker(mode), mode)

            payload = opts.event_payload(
                available={"cuda": True, "cpu": True, "v2-cuda": True},
                selected_backend="cuda",
                gpus=[{"idx": 0, "name": "NVIDIA GeForce RTX 4080", "vram_gb": 16.0, "arch_ok": True}],
            )
            self.assertIsNone(payload["kernel_env"])
            self.assertTrue(all(not o["disabled"] for o in payload["kernel_options"]))

            self.api.set_kernel_mode("cuda_kernels")
            self.assertTrue(opts.load()["cuda_kernels"])
            self.assertEqual(self.api.selected_backend, "cuda")

            self.api.set_kernel_mode("v2_rust")
            self.assertTrue(opts.load()["v2_engine"])
            self.assertFalse(opts.load()["cuda_kernels"])
            self.assertEqual(self.api.selected_backend, "v2-cuda")

            self.api.set_kernel_mode("pytorch")
            self.assertFalse(opts.load()["v2_engine"])
            self.assertEqual(self.api.selected_backend, "cuda")

            # Picking r9700_fla itself IS blocked by CROWDGPT_R9700_FLA=0.
            self.api.set_kernel_mode("r9700_fla")
            self.assertFalse(opts.load()["r9700_fla"])
            self.assertTrue(any("CROWDGPT_R9700_FLA=0" in m for m in self.events.logs()))

        # CROWDGPT_CUDA_KERNELS=0 disables only the cuda_kernels option while v2_rust remains selectable.
        with mock.patch.dict(os.environ, {"CROWDGPT_CUDA_KERNELS": "0"}), \
             mock.patch.dict(
                 client.hwprobe._BACKEND_CACHE,
                 {"available": {"cuda": True, "cpu": True, "v2-cuda": True}},
                 clear=False,
             ), \
             mock.patch.object(client.burn_backend, "with_available", side_effect=lambda a, p=None: dict(a)), \
             mock.patch("platform.system", return_value="Linux"), \
             mock.patch("platform.machine", return_value="x86_64"):
            payload = opts.event_payload(
                available={"cuda": True, "cpu": True, "v2-cuda": True},
                selected_backend="cuda",
                gpus=[{"idx": 0, "name": "NVIDIA GeForce RTX 4080", "vram_gb": 16.0, "arch_ok": True}],
            )
            self.assertIsNone(payload["kernel_env"])
            by_val = {o["value"]: o for o in payload["kernel_options"]}
            self.assertTrue(by_val["cuda_kernels"]["disabled"])
            self.assertEqual(by_val["cuda_kernels"]["env"], "CROWDGPT_CUDA_KERNELS=0")
            self.assertFalse(by_val["pytorch"]["disabled"])
            self.assertFalse(by_val["v2_rust"]["disabled"])

            self.api.set_kernel_mode("cuda_kernels")
            self.assertFalse(opts.load()["cuda_kernels"])
            self.api.set_kernel_mode("v2_rust")
            self.assertTrue(opts.load()["v2_engine"])
            self.assertEqual(self.api.selected_backend, "v2-cuda")

            # When v2 is unavailable on this host, only pytorch remains selectable so kernel_env explains the lock.
            with mock.patch.object(opts, "_v2_platform_supported", return_value=False):
                p_locked = opts.event_payload(
                    available={"cuda": True, "cpu": True},
                    selected_backend="cuda",
                    gpus=[{"idx": 0, "name": "NVIDIA GeForce RTX 4080", "vram_gb": 16.0, "arch_ok": True}],
                )
                self.assertEqual(p_locked["kernel_env"], "CROWDGPT_CUDA_KERNELS=0")

        # CROWDGPT_CUDA_KERNELS=1 forces custom CUDA kernels and blocks switching to other modes.
        opts.save(cuda_kernels=False, r9700_fla=False, v2_engine=False)
        self.api.selected_backend = "cuda"
        with mock.patch.dict(os.environ, {"CROWDGPT_CUDA_KERNELS": "1"}), \
             mock.patch("platform.system", return_value="Linux"), \
             mock.patch("platform.machine", return_value="x86_64"):
            payload = opts.event_payload(
                available={"cuda": True, "cpu": True, "v2-cuda": True},
                selected_backend="cuda",
                gpus=[{"idx": 0, "name": "NVIDIA GeForce RTX 4080", "vram_gb": 16.0, "arch_ok": True}],
            )
            self.assertEqual(payload["kernel_env"], "CROWDGPT_CUDA_KERNELS=1")
            self.api.set_kernel_mode("v2_rust")
            self.api.set_kernel_mode("pytorch")
            self.assertEqual(self.api.selected_backend, "cuda")
            self.assertEqual(opts.load(), {"attn": "auto", "r9700_fla": False, "cuda_kernels": False, "v2_engine": False})

    def test_web_api_allowlist_includes_training_option_setters(self):
        self.assertIn("set_attn", web_app.WEB_API_METHODS)
        self.assertIn("set_kernel_mode", web_app.WEB_API_METHODS)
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
            'id="dz-s-kernel-row"',
            'id="kernel-select"',
            'id="kernel-note"',
            'id="dz-s-attn-row"',
            'id="attn-select"',
            'id="attn-note"',
            'id="btn-v2-deps"',
            'id="v2-deps-box"',
            'id="lab-kernel-note"',
            "ev==='training_options'",
            "ev==='v2_deps'",
            "callApi('set_attn'",
            "callApi('set_kernel_mode'",
            "callApi('check_v2_deps'",
            "'set_attn','set_kernel_mode'",
        ):
            self.assertIn(token, html)
        # Old conflicting checkboxes must be removed so Rust and Custom CUDA cannot both be checked.
        for removed in (
            'id="cuda-kernels-toggle"',
            'id="v2-engine-toggle"',
            'id="r9700-fla-toggle"',
        ):
            self.assertNotIn(removed, html)


if __name__ == "__main__":
    unittest.main()
