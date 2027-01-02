"""Opt-in CrowdGPT v2 pure-Rust engine integration and release verification tests."""
from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import _Events, client

burn_backend = client.burn_backend
backend_setup = client.backend_setup
v2_release = client.v2_release


def _hardware(platform="linux", nvidia=False, amd=False):
    return (
        mock.patch.object(burn_backend.sys, "platform", platform),
        mock.patch.object(burn_backend, "_has_nvidia", return_value=nvidia),
        mock.patch.object(burn_backend, "_has_amd", return_value=amd),
    )


class V2OptInEngineTests(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        self.addCleanup(self._env.stop)
        for k in (
            "CROWDGPT_V2_ENGINE",
            "CROWDGPT_V2_BIN",
            "CROWDGPT_V2_CUDA_BIN",
            "CROWDGPT_V2_VULKAN_BIN",
            "CROWDGPT_V2_ROCM_BIN",
            "CROWDGPT_V2_METAL_BIN",
            "CROWDGPT_BURN_V17",
        ):
            os.environ.pop(k, None)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        p = mock.patch.object(client.storage, "CHECKPOINT_DIR", Path(self._tmp.name))
        p.start()
        self.addCleanup(p.stop)
        v2_release._CHECKS.clear()
        v2_release._HASHES.clear()

    def test_v2_is_strictly_hidden_until_opted_in(self):
        p, nv, amd = _hardware(platform="win32", nvidia=True)
        with mock.patch.object(burn_backend, "find_burn_bin", return_value=None), \
             mock.patch.object(burn_backend, "find_rs_bin", return_value=None), \
             mock.patch.object(burn_backend, "find_v2_bin", return_value="/bin/v2"), p, nv, amd:
            self.assertEqual(burn_backend.available_backends({"available": {}}), {})

    def test_optin_exposes_only_installed_v2_variants(self):
        client.training_opts.save(v2_engine=True)
        p, nv, amd = _hardware(platform="win32", nvidia=True)
        with mock.patch.object(burn_backend, "find_burn_bin", return_value=None), \
             mock.patch.object(burn_backend, "find_rs_bin", return_value=None), \
             mock.patch.object(
                 burn_backend,
                 "find_v2_bin",
                 side_effect=lambda k=None: "/bin/v2-cuda.exe" if k == "v2-cuda" else (
                     "/bin/v2-vulkan.exe" if k == "v2-vulkan" else None
                 ),
             ), p, nv, amd:
            out = burn_backend.available_backends({"available": {}})
        self.assertEqual(
            out,
            {"v2-cuda": True, "v2-rocm": False, "v2-vulkan": True, "v2-metal": False},
        )

    def test_macos_optin_exposes_v2_metal_only(self):
        client.training_opts.save(v2_engine=True)
        p, nv, amd = _hardware(platform="darwin", nvidia=True)
        with mock.patch.object(burn_backend, "find_burn_bin", return_value=None), \
             mock.patch.object(burn_backend, "find_rs_bin", return_value=None), \
             mock.patch.object(
                 burn_backend,
                 "find_v2_bin",
                 side_effect=lambda k=None: "/bin/v2-metal" if k == "v2-metal" else None,
             ), p, nv, amd:
            out = burn_backend.available_backends({"available": {}})
        self.assertEqual(
            out,
            {"v2-cuda": False, "v2-rocm": False, "v2-vulkan": False, "v2-metal": True},
        )

    def test_v2_never_usurps_burn_or_rs_as_default(self):
        self.assertEqual(
            burn_backend.preferred_backend({"v2-cuda": True, "burn-vulkan": True}),
            "burn-vulkan",
        )
        self.assertEqual(
            burn_backend.preferred_backend({"v2-cuda": True, "rs-cuda": True}),
            "rs-cuda",
        )
        self.assertEqual(burn_backend.preferred_backend({"v2-cuda": True}), "v2-cuda")

    def test_v2_names_and_runtimes(self):
        for key, rt in (
            ("v2-cuda", "V2-CUDA"),
            ("v2-rocm", "V2-ROCM"),
            ("v2-vulkan", "V2-VULKAN"),
            ("v2-metal", "V2-METAL"),
        ):
            self.assertTrue(burn_backend.is_burn_backend(key))
            self.assertTrue(burn_backend.is_v2_backend(key))
            self.assertFalse(burn_backend.is_rs_backend(key))
            self.assertEqual(burn_backend.runtime_name(key), rt)
            self.assertEqual(burn_backend.engine_name(key), "CrowdGPT v2")

    def test_v2_session_always_passes_v17_state_dir_and_hides_token(self):
        events = []
        with mock.patch.object(burn_backend, "find_v2_bin", return_value="/bin/crowdgpt-v2"), \
             mock.patch.object(burn_backend.subprocess, "Popen", side_effect=OSError("test")) as popen:
            rc = burn_backend.run_session(
                "v2-cuda",
                server="http://coord.example/",
                token="secret-tok-123",
                anon=False,
                max_rounds=2,
                vram_gb=12.0,
                stop_event=None,
                emit=lambda ev, data: events.append((ev, data)),
            )
        self.assertEqual(rc, 3)
        cmd = popen.call_args.args[0]
        env = popen.call_args.kwargs["env"]
        self.assertEqual(cmd[:2], ["/bin/crowdgpt-v2", "run"])
        self.assertIn("--v17", cmd)
        self.assertEqual(cmd[cmd.index("--device") + 1], "cuda")
        self.assertEqual(cmd[cmd.index("--state-dir") + 1], self._tmp.name)
        self.assertEqual(cmd[cmd.index("--rounds") + 1], "2")
        self.assertEqual(cmd[cmd.index("--vram-gb") + 1], "12")
        self.assertNotIn("secret-tok-123", cmd)
        self.assertEqual(env.get("CROWDGPT_TOKEN"), "secret-tok-123")
        self.assertNotIn("CROWDGPT_DTYPE", env)
        self.assertEqual(env.get("CROWDGPT_CLIENT_VERSION"), burn_backend.launcher.CLIENT_VERSION)

        # Forward CROWDGPT_ASYNC_PEER=1 when training_opts.effective_async_peer() is active
        with mock.patch.object(burn_backend, "find_v2_bin", return_value="/bin/crowdgpt-v2"), \
             mock.patch.object(burn_backend.training_opts, "effective_async_peer", return_value=True, create=True), \
             mock.patch.object(burn_backend.subprocess, "Popen", side_effect=OSError("test")) as popen_ap:
            burn_backend.run_session(
                "v2-vulkan",
                server="http://coord.example/",
                token="secret-tok-123",
                anon=False,
                stop_event=None,
                emit=lambda ev, data: None,
            )
        self.assertEqual(popen_ap.call_args.kwargs["env"].get("CROWDGPT_ASYNC_PEER"), "1")
        self.assertEqual(popen_ap.call_args.kwargs["env"].get("CROWDGPT_DTYPE"), "fp32")
        self.assertEqual(env.get("CUBECL_WGPU_MAX_TASKS"), "32")
        log_text = (Path(self._tmp.name) / "crowdgpt-v2" / "v2.log").read_text(encoding="utf-8")
        self.assertTrue(log_text.startswith("$ /bin/crowdgpt-v2 run"))
        self.assertNotIn("secret-tok-123", log_text)

    def test_v2_arguments_and_gpu_pinning(self):
        for key in ("v2-cuda", "v2-rocm", "v2-vulkan", "v2-metal"):
            with mock.patch("sys.argv", ["client.py", "--backend", key]):
                self.assertEqual(client.arguments.parse_args().backend, key)
        # Single-GPU `--gpu N` is supported for indexed v2 GPU backends (cuda, rocm, vulkan)
        for key in ("v2-cuda", "v2-rocm", "v2-vulkan"):
            with mock.patch("sys.argv", ["client.py", "--headless", "--gpu", "1", "--backend", key]):
                parsed = client.arguments.parse_args()
                self.assertEqual(parsed.gpu, 1)
                self.assertEqual(parsed.backend, key)
        # Single unified Metal GPU rejects `--gpu`
        with mock.patch("sys.argv", ["client.py", "--headless", "--gpu", "0", "--backend", "v2-metal"]), \
             mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            client.arguments.parse_args()
        # Multi-GPU single-slot `--gpus` remains rejected for v2 (use one `--gpu N` worker per GPU)
        with mock.patch("sys.argv", ["client.py", "--headless", "--gpus", "0,1", "--backend", "v2-cuda"]), \
             mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            client.arguments.parse_args()

    def test_v2_multi_gpu_pin_forwards_indexed_device_device_id_and_per_gpu_log(self):
        gpu_pin = client.gpu_pin
        storage = client.storage
        device_id = client.device_id
        saved_pin, saved_tag, saved_part = storage._GPU_PIN, storage._GPU_TAG, storage._PART_SUFFIX
        saved_did = device_id.DEVICE_ID
        try:
            # Verify fallback index pinning works even when PyTorch exposes no GPUs (e.g. Vulkan/Flash)
            with mock.patch.object(gpu_pin, "_gpu_devices", return_value=[]), \
                 mock.patch.object(device_id, "_load_or_create_device_id", return_value="abcdef0123456789"):
                pinned_id = gpu_pin._pin_gpu(1, "v2-rocm")
            self.assertEqual(storage._GPU_PIN, 1)
            self.assertTrue(pinned_id.startswith("abcdef0123456789-"))
            self.assertLessEqual(len(pinned_id), 32)

            with mock.patch.object(burn_backend, "find_v2_bin", return_value="/bin/crowdgpt-v2"), \
                 mock.patch.object(burn_backend.subprocess, "Popen", side_effect=OSError("test")) as popen:
                burn_backend.run_session(
                    "v2-rocm",
                    server="http://coord.example/",
                    token="tok",
                    anon=False,
                    stop_event=None,
                    emit=lambda *_a: None,
                )
            cmd = popen.call_args.args[0]
            env = popen.call_args.kwargs["env"]
            self.assertEqual(cmd[cmd.index("--device") + 1], "rocm:1")
            self.assertEqual(env.get("CROWDGPT_DEVICE_ID"), pinned_id)
            self.assertTrue((Path(self._tmp.name) / "crowdgpt-v2" / "v2-gpu1.log").exists())

            # Out-of-range GPU index still fails cleanly when PyTorch DOES enumerate GPUs
            with mock.patch.object(gpu_pin, "_gpu_devices", return_value=[(0, "GPU0", "aa"), (1, "GPU1", "bb")]):
                with self.assertRaises(RuntimeError):
                    gpu_pin._pin_gpu(3, "v2-cuda")
        finally:
            storage._GPU_PIN, storage._GPU_TAG, storage._PART_SUFFIX = saved_pin, saved_tag, saved_part
            device_id.DEVICE_ID = saved_did

        # Switching GPU in the desktop UI while a v2 backend is running restarts the worker
        api = client.api_devices.DeviceSettings()
        api.selected_backend = "v2-cuda"
        api.vram_gb = 0.0
        api.thread = mock.Mock(is_alive=mock.Mock(return_value=True))
        api._restart_training = mock.Mock()
        ev = _Events()
        api.emit = ev
        with mock.patch.object(api, "get_backends"), \
             mock.patch.object(gpu_pin, "_save_saved_gpu_idx") as save_gpu:
            api.set_gpu(1)
        save_gpu.assert_called_once_with(1)
        api._restart_training.assert_called_once()


class V2ReleaseTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        ckpt = Path(self._tmp.name) / "checkpoints"
        ckpt.mkdir(parents=True, exist_ok=True)
        p = mock.patch.object(client.storage, "CHECKPOINT_DIR", ckpt)
        p.start()
        self.addCleanup(p.stop)
        v2_release._CHECKS.clear()
        v2_release._HASHES.clear()

    def test_target_info_all_six_platforms(self):
        self.assertEqual(
            v2_release.target_info("v2-cuda", system="Windows", machine="AMD64"),
            ("windows-x86_64-cuda", "crowdgpt-client-windows-x86_64-cuda.exe"),
        )
        self.assertEqual(
            v2_release.target_info("v2-vulkan", system="Windows", machine="AMD64"),
            ("windows-x86_64", "crowdgpt-client-windows-x86_64.exe"),
        )
        self.assertEqual(
            v2_release.target_info("v2-cuda", system="Linux", machine="x86_64"),
            ("linux-x86_64-cuda", "crowdgpt-client-linux-x86_64-cuda"),
        )
        self.assertEqual(
            v2_release.target_info("v2-vulkan", system="Linux", machine="x86_64"),
            ("linux-x86_64", "crowdgpt-client-linux-x86_64"),
        )
        self.assertEqual(
            v2_release.target_info("v2-metal", system="Darwin", machine="arm64"),
            ("macos-aarch64", "crowdgpt-client-macos-aarch64"),
        )
        self.assertEqual(
            v2_release.target_info("v2-rocm", system="Linux", machine="x86_64"),
            ("linux-x86_64-rocm", "crowdgpt-client-linux-x86_64-rocm"),
        )
        self.assertIsNone(v2_release.target_info("v2-rocm", system="Windows", machine="AMD64"))
        self.assertIsNone(v2_release.target_info("v2-rocm", system="Darwin", machine="arm64"))
        for target in (
            "linux-x86_64",
            "linux-x86_64-cuda",
            "linux-x86_64-rocm",
            "windows-x86_64",
            "windows-x86_64-cuda",
            "macos-aarch64",
        ):
            pin = v2_release.expected_sha256(target)
            self.assertIsNotNone(pin, f"missing built-in SHA-256 pin for {target}")
            self.assertEqual(len(pin), 64)

    def test_ensure_binary_verifies_sha256_and_rejects_tampered_or_unpinned(self):
        base = Path(self._tmp.name) / "install"
        base.mkdir()
        payload = b"fake-crowdgpt-v2-binary-bytes"
        good_sha = hashlib.sha256(payload).hexdigest()

        with mock.patch.object(v2_release, "target_info", return_value=("linux-x86_64-cuda", "crowdgpt-client-linux-x86_64-cuda")), \
             mock.patch.dict(v2_release.PINNED_SHA256, {"linux-x86_64-cuda": ""}):
            # Unpinned download must be refused
            got = v2_release.ensure_binary("v2-cuda", base=base, manifest={}, fetch=lambda _: payload)
            self.assertIsNone(got)

            # Tampered bytes must be rejected and never written
            got = v2_release.ensure_binary(
                "v2-cuda",
                base=base,
                manifest={"crowdgpt-v2 linux-x86_64-cuda": good_sha},
                fetch=lambda _: b"tampered-bytes",
            )
            self.assertIsNone(got)
            self.assertFalse((base / "crowdgpt-v2" / "crowdgpt-client-linux-x86_64-cuda").exists())

            # Valid SHA-256 installs atomically and caches on second call
            calls = []
            def _fetch(url):
                calls.append(url)
                return payload
            dst = v2_release.ensure_binary(
                "v2-cuda",
                base=base,
                manifest={"crowdgpt-v2 linux-x86_64-cuda": good_sha},
                fetch=_fetch,
            )
            self.assertEqual(dst, base / "crowdgpt-v2" / "crowdgpt-client-linux-x86_64-cuda")
            self.assertEqual(dst.read_bytes(), payload)
            self.assertEqual(len(calls), 1)

            # Second call hits disk cache without re-downloading
            dst2 = v2_release.ensure_binary(
                "v2-cuda",
                base=base,
                manifest={"crowdgpt-v2 linux-x86_64-cuda": good_sha},
                fetch=_fetch,
            )
            self.assertEqual(dst2, dst)
            self.assertEqual(len(calls), 1)

    def test_check_caches_passes_by_binary_hash(self):
        exe = Path(self._tmp.name) / "v2-bin"
        exe.write_bytes(b"binary-v1")
        calls = []

        def _fake_run(cmd, **_kw):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "[check] ok RTX 5080 (burn-cuda, Bf16)\n", "")

        ok, reason = v2_release.check(exe, "cuda", run=_fake_run)
        self.assertTrue(ok)
        self.assertEqual(reason, "")
        self.assertEqual(len(calls), 1)
        self.assertTrue(v2_release.check_passed("cuda", exe))

        # Cached pass survives clearing in-memory dict (reloads check.json)
        v2_release._CHECKS.clear()
        ok2, _ = v2_release.check(exe, "cuda", run=_fake_run)
        self.assertTrue(ok2)
        self.assertEqual(len(calls), 1)

    def test_concurrent_save_pass_and_check_passed_are_thread_safe(self):
        import threading
        exe = Path(self._tmp.name) / "v2.bin"
        exe.write_bytes(b"concurrent-v2-binary")
        sha = v2_release._sha256(exe)
        errors = []

        def worker(dev):
            try:
                for _ in range(10):
                    v2_release._save_pass(sha, dev)
                    self.assertTrue(v2_release.check_passed(dev, exe))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(d,)) for d in ("cuda", "vulkan", "rocm", "metal")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5.0)
        self.assertEqual(errors, [])
        saved = v2_release._saved_checks().get(sha, {})
        self.assertEqual(saved, {"cuda": "ok", "vulkan": "ok", "rocm": "ok", "metal": "ok"})

    def test_engine_env_injects_venv_cuda_and_cudnn_paths(self):
        site = Path(self._tmp.name) / "site-packages"
        sub = "bin" if os.name == "nt" else "lib"
        cudnn_dir = site / "nvidia" / "cudnn" / sub
        cublas_dir = site / "nvidia" / "cublas" / sub
        cudnn_dir.mkdir(parents=True)
        cublas_dir.mkdir(parents=True)

        with mock.patch.object(v2_release.sysconfig, "get_paths", return_value={"purelib": str(site), "platlib": str(site)}):
            env = v2_release.engine_env("cuda", env={})
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        parts = env[var].split(os.pathsep)
        self.assertIn(str(cudnn_dir), parts)
        self.assertIn(str(cublas_dir), parts)
        self.assertEqual(env["CUBECL_WGPU_MAX_TASKS"], "32")

    def test_engine_env_forces_vulkan_fp32(self):
        self.assertEqual(v2_release.engine_env("vulkan", env={})["CROWDGPT_DTYPE"], "fp32")
        self.assertEqual(v2_release.engine_env("v2-vulkan", env={})["CROWDGPT_DTYPE"], "fp32")
        self.assertNotIn("CROWDGPT_DTYPE", v2_release.engine_env("cuda", env={}))
        self.assertNotIn("CROWDGPT_DTYPE", v2_release.engine_env("metal", env={}))

    def test_disable_v2_engine_switches_away_from_selected_v2_backend(self):
        api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.emit = events = _Events()
        api.thread = None
        api.selected_backend = "v2-cuda"
        api.vram_gb = 0.0
        api._vram_file = Path(self._tmp.name) / "selected_vram.json"
        api._backend_file = Path(self._tmp.name) / "selected_backend.json"
        client.training_opts.save(v2_engine=True)
        with mock.patch.multiple(burn_backend, torch_stub_active=lambda: False, torch_available=lambda: True), \
             mock.patch.dict(client.hwprobe._BACKEND_CACHE, {"available": {"cuda": True, "cpu": True}, "gpus": [], "preferred": "cuda", "busy": False}, clear=False):
            api.set_v2_engine(False)
        self.assertFalse(client.training_opts.load()["v2_engine"])
        self.assertEqual(api.selected_backend, "cuda")
        self.assertTrue(any("switched backend back to cuda" in m for m in events.logs()))

    def test_dash_glue_reports_gpu_memory_and_precision_for_v2_backends(self):
        out = "GPU-1b2c3d4e-0000-1111-2222-333344445555, 8192, 16384, 62\n"
        with mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None), \
             mock.patch.object(client.dash_glue.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
             mock.patch.object(client.dash_glue.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=out)):
            self.assertEqual(
                client.dash_glue._gpu_live_reading("v2-cuda", 0),
                {"precision": "bf16", "used_gb": 8.0, "total_gb": 16.0, "temp_c": 62},
            )
            self.assertEqual(
                client.dash_glue._gpu_live_reading("v2-vulkan", 0),
                {"precision": "fp32", "used_gb": 8.0, "total_gb": 16.0, "temp_c": 62},
            )
        rocm_out = "GPU[0]          : Management temperature (Sensor edge): 54.0°C\n"
        with mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None), \
             mock.patch.object(client.dash_glue.shutil, "which", side_effect=lambda x: "/usr/bin/rocm-smi" if x == "rocm-smi" else None), \
             mock.patch.object(client.dash_glue.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=rocm_out)):
            reading = client.dash_glue._gpu_live_reading("v2-vulkan", 0)
            self.assertEqual(reading["precision"], "fp32")
            self.assertEqual(reading["temp_c"], 54)

    def test_scan_dependencies_detects_missing_cudnn9_and_present_cuda_libs(self):
        fake_site = Path(self._tmp.name) / "site"
        nvrtc_dir = fake_site / "nvidia" / "cuda_nvrtc" / "lib"
        cublas_dir = fake_site / "nvidia" / "cublas" / "lib"
        nvrtc_dir.mkdir(parents=True)
        cublas_dir.mkdir(parents=True)
        (nvrtc_dir / "libnvrtc.so.12").write_bytes(b"")
        (cublas_dir / "libcublasLt.so.12").write_bytes(b"")

        def _fake_search(names, extra_dirs, system):
            if "libcuda.so.1" in names:
                return "/usr/lib/libcuda.so.1", "system"
            if "libnvrtc.so.12" in names:
                return str(nvrtc_dir / "libnvrtc.so.12"), "venv"
            if "libcublasLt.so.12" in names:
                return str(cublas_dir / "libcublasLt.so.12"), "venv"
            if "libcudnn.so.9" in names:
                return None, ""
            if "libvulkan.so.1" in names:
                return "/usr/lib/libvulkan.so.1", "system"
            return None, ""

        with mock.patch.object(v2_release, "_search_library", side_effect=_fake_search), \
             mock.patch.object(v2_release.shutil, "which", return_value="/usr/bin/nvidia-smi"):
            rep = v2_release.scan_dependencies(system="Linux", machine="x86_64", base=self._tmp.name)
        by_id = {c["id"]: c for c in rep["checks"]}
        self.assertEqual(by_id["cuda_driver"]["status"], "ok")
        self.assertEqual(by_id["nvrtc"]["status"], "ok")
        self.assertEqual(by_id["cublas"]["status"], "ok")
        self.assertEqual(by_id["cudnn9"]["status"], "warn")
        self.assertIn("nvidia-cudnn-cu12", by_id["cudnn9"]["hint"])
        self.assertEqual(by_id["vulkan"]["status"], "ok")

    def test_scan_dependencies_macos_metal(self):
        rep = v2_release.scan_dependencies(system="Darwin", machine="arm64", base=self._tmp.name)
        self.assertEqual(len(rep["checks"]), 1)
        self.assertEqual(rep["checks"][0]["id"], "metal")
        self.assertEqual(rep["checks"][0]["status"], "ok")

    def test_rocm_target_selection_env_and_dependency_scan(self):
        with mock.patch.object(v2_release, "_has_rocm_runtime", return_value=True):
            self.assertEqual(
                v2_release.target_devices_for_machine(False, True, False, system="Linux"),
                ["rocm", "vulkan"],
            )
            self.assertEqual(
                v2_release.target_devices_for_machine(False, True, False, system="Windows"),
                ["vulkan"],
            )
        with mock.patch.object(v2_release, "_has_rocm_runtime", return_value=False):
            self.assertEqual(
                v2_release.target_devices_for_machine(False, True, False, system="Linux"),
                ["vulkan"],
            )

        fake_rocm = Path(self._tmp.name) / "opt_rocm_lib"
        fake_rocm.mkdir()
        with mock.patch.object(v2_release.os, "name", "posix"), \
             mock.patch.object(v2_release, "_venv_rocm_lib_dirs", return_value=[fake_rocm]):
            env = v2_release.engine_env("rocm", env={})
        self.assertIn(str(fake_rocm), env["LD_LIBRARY_PATH"].split(os.pathsep))
        self.assertEqual(env["ROCBLAS_USE_HIPBLASLT"], "1")

        def _fake_search(names, extra_dirs, system):
            if "libamdhip64.so" in names:
                return "/opt/rocm/lib/libamdhip64.so", "system"
            if "libhipblas.so" in names:
                return "/opt/rocm/lib/libhipblas.so", "system"
            if "libvulkan.so.1" in names:
                return "/usr/lib/libvulkan.so.1", "system"
            return None, ""

        with mock.patch.object(v2_release, "_search_library", side_effect=_fake_search), \
             mock.patch.object(v2_release.shutil, "which", side_effect=lambda x: "/usr/bin/rocm-smi" if x == "rocm-smi" else None):
            rep = v2_release.scan_dependencies(system="Linux", machine="x86_64", base=self._tmp.name)
        by_id = {c["id"]: c for c in rep["checks"]}
        self.assertEqual(by_id["rocm_hip"]["status"], "ok")
        self.assertEqual(by_id["rocm_hipblas"]["status"], "ok")
        self.assertEqual(by_id["vulkan"]["status"], "ok")

    def test_v2_line_parser_explicit_task_preview_and_dash_timeline(self):
        from crowdgpt.client.app import dash as cd

        events = []
        dash = cd.Dash(
            Path(self._tmp.name),
            lambda _snap: None,
            lambda: "http://coord.example",
            lambda: "alice",
        )

        def _emit(ev, data):
            events.append((ev, data))
            dash.observe(ev, data)

        p = burn_backend._LineParser(_emit, "v1.7", emit_synthetic_tasks=True)
        p.handle("Round 1")
        p.handle("[status] downloading")
        p.handle("[progress] 100.0% (120.0/120.0 MB)")
        p.handle("[status] preparing")
        p.handle(
            '[task] {"taskId":"t-v2-1","pool":"pool_r7_2","chunk":42,"steps":32,'
            '"round":7,"epoch":1,"poolSize":2,"peers":["NVIDIA GeForce RTX 5080"]}'
        )
        p.handle("[status] training")
        p.handle("[train] step 1/32 loss=2.1234 tps=9800 left=0.40m")
        p.handle(
            '[preview] {"step":1,"cards":[{"context_ids":[325,27227,18],"target_id":198,"pred_id":198,"prob":0.62}]}'
        )

        # While training: live running block in activity timeline + live model_preview event!
        items_mid = dash.journal.snapshot()
        strip_mid = cd.build_strip(items_mid, items_mid[-1]["ts"] + 30)
        self.assertEqual([s["k"] for s in strip_mid["segs"]], ["run"])
        self.assertEqual(strip_mid["segs"][0]["chunk"], 42)
        previews = [d for ev, d in events if ev == "model_preview"]
        self.assertEqual(len(previews), 1)
        self.assertEqual(previews[0]["step"], 1)
        self.assertTrue(previews[0]["cards"][0]["match"])

        # Upload & settle: no duplicate synthetic task or task_end; timeline moves to pend -> ok!
        p.handle("[status] uploading")
        p.handle("Submitted successfully!")
        p.handle('[task_end] {"taskId":"t-v2-1","result":"submitted","detail":""}')
        p.handle("[status] waiting")

        self.assertEqual(sum(1 for ev, _ in events if ev == "task"), 1)
        self.assertEqual(sum(1 for ev, _ in events if ev == "task_end"), 1)
        task_end = next(d for ev, d in events if ev == "task_end")
        self.assertEqual(task_end["taskId"], "t-v2-1")
        self.assertEqual(task_end["result"], "submitted")

        items_done = dash.journal.snapshot()
        strip_done = cd.build_strip(items_done, items_done[-1]["ts"] + 30)
        self.assertEqual([s["k"] for s in strip_done["segs"]], ["pend"])

        # Matching coordinator outcome by pool marks the segment green ("ok")!
        items_ok = items_done + [{"ts": items_done[-1]["ts"] + 10, "kind": "outcome", "pool": "pool_r7_2", "passed": True}]
        strip_ok = cd.build_strip(items_ok, items_done[-1]["ts"] + 30)
        self.assertEqual([s["k"] for s in strip_ok["segs"]], ["ok"])
        self.assertEqual(strip_ok["accepted"], 1)

    def test_line_parser_synthesizes_tasks_for_legacy_native_binaries(self):
        events = []
        p = burn_backend._LineParser(lambda ev, data: events.append((ev, data)), "v1.7", emit_synthetic_tasks=True)
        p.handle("12:00:00 [INFO] Round 1")
        p.handle("12:00:01 [INFO] [status] preparing")
        p.handle("12:00:02 [INFO] [COHORT] chunk 88: 64 windows for 16 steps x bs 2, in the pool's order")
        p.handle("12:00:03 [INFO] [status] training")
        p.handle("12:00:04 [INFO] [train] step 1/16 loss=2.500 tps=5000 left=1.0m")
        p.handle("12:00:10 [INFO] [status] uploading")
        p.handle("12:00:11 [INFO] Round complete. Next round in 10s...")
        # Round 2 begins while Round 1 upload is still in flight
        p.handle("12:00:12 [INFO] Round 2")
        p.handle("12:00:13 [INFO] [status] training")
        p.handle("12:00:14 [INFO] Submitted successfully!")
        p.handle("12:00:20 [INFO] [status] uploading")
        p.handle("12:00:21 [INFO] Not counted by server (late)")

        tasks = [d for ev, d in events if ev == "task"]
        ends = [d for ev, d in events if ev == "task_end"]
        self.assertEqual(len(tasks), 2)
        self.assertEqual(tasks[0]["chunk"], 88)
        self.assertEqual(tasks[0]["steps"], 16)
        self.assertEqual(len(ends), 2)
        self.assertEqual((ends[0]["taskId"], ends[0]["result"]), (tasks[0]["taskId"], "submitted"))
        self.assertEqual((ends[1]["taskId"], ends[1]["result"]), (tasks[1]["taskId"], "not_counted"))

    def test_line_parser_triggers_cache_prune_callback_on_training_start(self):
        prunes = []
        p = burn_backend._LineParser(
            lambda _ev, _data: None,
            "v1.7",
            on_training_start=lambda: prunes.append(1),
        )
        p.handle("[status] downloading")
        p.handle("[status] preparing")
        self.assertEqual(prunes, [])
        p.handle("[status] training")
        self.assertEqual(prunes, [1])

    def test_prepare_and_backend_setup_auto_update_stale_binary(self):
        base = Path(self._tmp.name) / "install"
        managed = base / "crowdgpt-v2"
        managed.mkdir(parents=True)
        asset = "crowdgpt-client-windows-x86_64-cuda.exe"
        dst = managed / asset
        dst.write_bytes(b"stale-v0.1.2-binary")
        new_payload = b"fresh-v0.1.6-binary"
        new_sha = hashlib.sha256(new_payload).hexdigest()
        downloads = []

        def _fake_download(url):
            downloads.append(url)
            return new_payload

        with mock.patch.object(v2_release, "target_devices_for_machine", return_value=["cuda"]), \
             mock.patch.object(v2_release, "target_info", return_value=("windows-x86_64-cuda", asset)), \
             mock.patch.dict(v2_release.PINNED_SHA256, {"windows-x86_64-cuda": new_sha}), \
             mock.patch.object(v2_release, "_download", side_effect=_fake_download), \
             mock.patch.object(v2_release, "check", return_value=(True, "")) as chk:
            ready = v2_release.prepare(True, False, False, base=base)
        self.assertEqual(ready, ["v2-cuda"])
        self.assertEqual(len(downloads), 1)
        self.assertEqual(dst.read_bytes(), new_payload)
        self.assertEqual(Path(chk.call_args.args[0]), dst)

        # `_do_backend_setup` must also call `ensure_binary` even when an older binary is already on disk
        events = []
        with mock.patch.object(burn_backend, "engine_bin", return_value=str(dst)), \
             mock.patch.object(v2_release, "ensure_binary", return_value=dst) as ens:
            backend_setup._do_backend_setup("v2-cuda", 0.0, lambda ev, d: events.append((ev, d)))
        ens.assert_called_once()

    def test_prepare_falls_back_to_existing_binary_when_update_download_fails(self):
        base = Path(self._tmp.name) / "install_offline"
        managed = base / "crowdgpt-v2"
        managed.mkdir(parents=True)
        asset = "crowdgpt-client-linux-x86_64-cuda"
        dst = managed / asset
        dst.write_bytes(b"existing-offline-binary")
        new_sha = hashlib.sha256(b"unreachable-newer-binary").hexdigest()

        with mock.patch.object(v2_release, "target_devices_for_machine", return_value=["cuda"]), \
             mock.patch.object(v2_release, "target_info", return_value=("linux-x86_64-cuda", asset)), \
             mock.patch.dict(v2_release.PINNED_SHA256, {"linux-x86_64-cuda": new_sha}), \
             mock.patch.object(v2_release, "_download", side_effect=OSError("offline")), \
             mock.patch.object(v2_release, "check", return_value=(True, "")) as chk:
            ready = v2_release.prepare(True, False, False, base=base)
        self.assertEqual(ready, ["v2-cuda"])
        self.assertEqual(Path(chk.call_args.args[0]), dst)
        self.assertEqual(dst.read_bytes(), b"existing-offline-binary")

    def test_line_parser_smooths_live_loss_and_resets_between_tasks(self):
        losses = []
        p = burn_backend._LineParser(
            lambda ev, d: losses.append(d["loss"]) if ev == "stats" else None,
            "v1.7",
            emit_synthetic_tasks=True,
            loss_window=4,
        )
        p.handle("[status] training")
        for idx, raw in enumerate((2.0, 4.0, 2.0, 4.0, 2.0, 2.0), start=1):
            p.handle(f"[train] step {idx}/16 loss={raw:.4f} tps=8000 left=0.50m")
        self.assertAlmostEqual(losses[0], 2.0, places=4)
        self.assertAlmostEqual(losses[1], 3.0, places=4)
        self.assertAlmostEqual(losses[3], 3.0, places=4)
        self.assertAlmostEqual(losses[4], 3.0, places=4)
        self.assertAlmostEqual(losses[5], 2.5, places=4)

        # New task resets the rolling window so old task loss does not bleed into step 1
        p.handle('[task] {"taskId":"t-next","steps":32,"round":2}')
        p.handle("[train] step 1/32 loss=1.5000 tps=8100 left=0.40m")
        self.assertAlmostEqual(losses[-1], 1.5, places=4)


if __name__ == "__main__":
    unittest.main()
