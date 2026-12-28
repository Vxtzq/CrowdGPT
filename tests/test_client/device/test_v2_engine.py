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
        self.assertEqual(env.get("CUBECL_WGPU_MAX_TASKS"), "32")
        log_text = (Path(self._tmp.name) / "crowdgpt-v2" / "v2.log").read_text(encoding="utf-8")
        self.assertTrue(log_text.startswith("$ /bin/crowdgpt-v2 run"))
        self.assertNotIn("secret-tok-123", log_text)

    def test_v2_arguments_and_gpu_pinning_exclusion(self):
        for key in ("v2-cuda", "v2-rocm", "v2-vulkan", "v2-metal"):
            with mock.patch("sys.argv", ["client.py", "--backend", key]):
                self.assertEqual(client.arguments.parse_args().backend, key)
        with mock.patch("sys.argv", ["client.py", "--headless", "--gpu", "0", "--backend", "v2-cuda"]), \
             mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            client.arguments.parse_args()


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
                {"precision": "fp16", "used_gb": 8.0, "total_gb": 16.0, "temp_c": 62},
            )
        rocm_out = "GPU[0]          : Management temperature (Sensor edge): 54.0°C\n"
        with mock.patch.object(client.client_headers, "_LAST_AUTOCAST", None), \
             mock.patch.object(client.dash_glue.shutil, "which", side_effect=lambda x: "/usr/bin/rocm-smi" if x == "rocm-smi" else None), \
             mock.patch.object(client.dash_glue.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=rocm_out)):
            reading = client.dash_glue._gpu_live_reading("v2-vulkan", 0)
            self.assertEqual(reading["precision"], "fp16")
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


if __name__ == "__main__":
    unittest.main()
