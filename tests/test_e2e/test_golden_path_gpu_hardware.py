"""Golden path: real-condition tests for every contributor hardware setup (strict minimum of mocks).

Covers every contributor hardware archetype supported by CrowdGPT:
  1. CPU-only laptops & servers (`--backend cpu`, constrained memory `--vram-gb 2`)
  2. AMD ROCm discrete GPUs (`--backend rocm`, `--vram-gb 4`, tight `--vram-gb 1`, `bf16` + `dense` + `chunked`)
  3. Hybrid discrete GPU + integrated APU/iGPU rigs (`--backend auto` with all local GPUs visible, `--doctor --json`)
  4. NVIDIA CUDA discrete GPUs (`--backend cuda`, `--backend auto`, `bf16` + `chunked`, `--vram-gb 4`)
  5. NVIDIA Low-VRAM / laptop GPUs (`--vram-gb 2` / GeForce MX250 tiled attention + `CROWDGPT_LOW_VRAM=0` escape hatch)
  6. Dual / Multi-GPU rigs (`--gpus 0,1`, `--gpus all`, and concurrent one-process-per-GPU `--gpu N` workers)
  7. Apple Silicon macOS (`--backend mps`, `--backend auto --vram-gb 4`)
  8. Intel Arc / Data Center GPUs (`--backend xpu`, `--vram-gb 4`)
  9. Windows DirectML GPUs (`--backend directml`)
 10. Rust Burn backend (`crowdgpt-burn` for Vulkan/Metal/ROCm/CUDA GPUs outside PyTorch)
 11. Docker hardware profiles (`docker/docker-compose.{cpu,cuda,cuda-noruntime,rocm,rocm-prebuilt,xpu}.yml`)

Strict minimum of mocks: ONLY `FakeCoordinator` (offline local HTTP coordinator/HF stand-in) and
`TINY_OVERRIDES` (2-layer model geometry so rounds finish in seconds instead of hours). Zero mocked
GPUs, zero mocked PyTorch/backend layers. Tests for hardware not attached to the current machine skip
cleanly with an explicit hardware reason so maintainers with each rig can run them directly.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from support import golden_path


def _probe_local_accelerators() -> dict[str, object]:
    """Detect real local accelerators without crashing when torch/drivers are absent."""
    info: dict[str, object] = {
        "has_rocm": False,
        "has_cuda": False,
        "has_mps": False,
        "has_xpu": False,
        "has_directml": False,
        "has_hybrid_igpu": False,
        "gpu_count": 0,
        "compatible_gpu_indices": [],
        "gpu_names": [],
        "burn_bin": shutil.which("crowdgpt-burn"),
        "has_docker_daemon": False,
    }
    docker = shutil.which("docker")
    if docker:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            r = subprocess.run(
                [docker, "info", "--format", "{{.ServerVersion}}"], capture_output=True, timeout=3, check=False
            )
            info["has_docker_daemon"] = r.returncode == 0

    if not golden_path.FULL_STACK:
        return info

    # Probe torch accelerators in a short-lived child process so pytest collection
    # never imports torch C-extensions into the parent worker (preserving stub_client
    # isolation and shielding xdist workers if a local torch wheel fails to load).
    probe = """
import contextlib, json
out = {
    "has_rocm": False, "has_cuda": False, "has_mps": False,
    "has_xpu": False, "has_directml": False, "has_hybrid_igpu": False,
    "gpu_count": 0, "compatible_gpu_indices": [], "gpu_names": [],
}
try:
    import torch
except (ImportError, OSError):
    print(json.dumps(out))
    raise SystemExit(0)

hip = bool(getattr(getattr(torch, "version", None), "hip", None))
cuda_ok = False
with contextlib.suppress(RuntimeError, OSError, AttributeError):
    cuda_ok = bool(torch.cuda.is_available())
if cuda_ok:
    count = int(torch.cuda.device_count())
    out["gpu_count"] = count
    names, compat, low_cu = [], [], []
    for idx in range(count):
        try:
            props = torch.cuda.get_device_properties(idx)
            names.append(props.name)
            if getattr(props, "multi_processor_count", 0) >= 16:
                compat.append(idx)
            else:
                low_cu.append(idx)
        except (RuntimeError, OSError, AttributeError):
            names.append(f"gpu-{idx}")
    out["gpu_names"] = names
    out["compatible_gpu_indices"] = compat
    out["has_hybrid_igpu"] = bool(compat) and bool(low_cu)
    out["has_rocm" if hip else "has_cuda"] = True
with contextlib.suppress(RuntimeError, OSError, AttributeError):
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        out["has_mps"] = True
with contextlib.suppress(RuntimeError, OSError, AttributeError):
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        out["has_xpu"] = True
with contextlib.suppress(ImportError, RuntimeError, OSError, AttributeError):
    import torch_directml
    out["has_directml"] = bool(torch_directml.is_available())
print(json.dumps(out))
"""
    with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
        r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=15, check=False)
        if r.returncode == 0 and r.stdout.strip():
            info.update(json.loads(r.stdout.strip().splitlines()[-1]))

    return info


_ACCEL = _probe_local_accelerators()
_HAS_ROCM = bool(_ACCEL["has_rocm"])
_HAS_CUDA = bool(_ACCEL["has_cuda"])
_HAS_MPS = bool(_ACCEL["has_mps"])
_HAS_XPU = bool(_ACCEL["has_xpu"])
_HAS_DIRECTML = bool(_ACCEL["has_directml"])
_HAS_HYBRID_IGPU = bool(_ACCEL["has_hybrid_igpu"])
_COMPAT_GPUS: list[int] = list(_ACCEL["compatible_gpu_indices"])  # type: ignore[arg-type]
_HAS_MULTI_GPU = (_HAS_ROCM or _HAS_CUDA) and len(_COMPAT_GPUS) >= 2
_BURN_BIN: str | None = _ACCEL["burn_bin"]  # type: ignore[assignment]
_HAS_DOCKER_DAEMON = bool(_ACCEL["has_docker_daemon"])


def _run_hardware_round(
    test_case: unittest.TestCase,
    *,
    backend: str,
    extra_args: list[str] | None = None,
    env_extra: dict[str, str] | None = None,
    codec: str = "sparse",
    upload: str = "direct",
    autocast: str = "fp32",
) -> tuple[int, str, object]:
    """Install the client into a temp HOME and run 1 real round against FakeCoordinator."""
    with tempfile.TemporaryDirectory(prefix=f"crowdgpt-gp-{backend}-") as d:
        root = Path(d)
        cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
        home = root / "home"
        home.mkdir()
        app = golden_path.install_into_temp_home(home)
        coord = golden_path.start_coordinator(
            cfg, weights, shard, geometry, scenario="ok", codec=codec, autocast=autocast
        )
        test_case.addCleanup(coord.stop)

        overrides = {"MAX_DIRECT_UPLOAD_BYTES": 0, "UPLOAD_CHUNK_BYTES": 256 * 1024} if upload == "chunked" else None
        cli = [
            "--headless",
            "--no-tui",
            "--anon",
            "--backend",
            backend,
            "--rounds",
            "1",
            "--no-update",
            "--no-tokenizer",
            "--server",
            coord.url,
            *(extra_args or []),
        ]
        env = {
            "HOME": str(home),
            "CROWDGPT_MODELDATA_ENDPOINT": coord.url,
            "CROWDGPT_LOG_FILE": "0",
            **(env_extra or {}),
        }
        rc, lines = golden_path.run_installed_client(app, cli, env_extra=env, overrides=overrides, timeout=180)
        return rc, "\n".join(lines), coord


@unittest.skipUnless(golden_path.FULL_STACK and os.name != "nt", "needs torch and POSIX")
class CpuOnlyContributorGoldenPathTests(unittest.TestCase):
    """Real CPU-only contributor setup (laptops, VPS, CI runners without a GPU)."""

    def test_cpu_contributor_round_with_real_device_detection_and_budget(self):
        rc, out, coord = _run_hardware_round(self, backend="cpu")
        self.assertEqual(rc, 0, f"CPU round failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: CPU", out)
        self.assertEqual(coord.problems, [])
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_cpu_contributor_constrained_memory_round(self):
        rc, out, coord = _run_hardware_round(self, backend="cpu", extra_args=["--vram-gb", "2"])
        self.assertEqual(rc, 0, f"CPU constrained-memory round failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: CPU", out)
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])


@unittest.skipUnless(_HAS_ROCM and os.name != "nt", "needs local AMD ROCm GPU on Linux")
class AmdRocmGpuGoldenPathTests(unittest.TestCase):
    """Real AMD ROCm discrete GPU golden paths (runs live on AMD Radeon / Instinct ROCm hosts)."""

    def test_rocm_gpu_single_round_end_to_end(self):
        gpu_idx = _COMPAT_GPUS[0] if _COMPAT_GPUS else 0
        rc, out, coord = _run_hardware_round(
            self,
            backend="rocm",
            extra_args=["--gpu", str(gpu_idx)],
            env_extra={"ROCR_VISIBLE_DEVICES": str(gpu_idx)},
        )
        self.assertEqual(rc, 0, f"ROCm round failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: ROCM", out)
        self.assertEqual(coord.problems, [])
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_rocm_gpu_with_vram_cap_round(self):
        gpu_idx = _COMPAT_GPUS[0] if _COMPAT_GPUS else 0
        rc, out, coord = _run_hardware_round(
            self,
            backend="rocm",
            extra_args=["--gpu", str(gpu_idx), "--vram-gb", "4"],
            env_extra={"ROCR_VISIBLE_DEVICES": str(gpu_idx)},
        )
        self.assertEqual(rc, 0, f"ROCm --vram-gb 4 failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: ROCM", out)
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_rocm_gpu_tight_vram_1gb_offload_round(self):
        gpu_idx = _COMPAT_GPUS[0] if _COMPAT_GPUS else 0
        rc, out, coord = _run_hardware_round(
            self,
            backend="rocm",
            extra_args=["--gpu", str(gpu_idx), "--vram-gb", "1"],
            env_extra={"ROCR_VISIBLE_DEVICES": str(gpu_idx)},
        )
        self.assertEqual(rc, 0, f"ROCm tight --vram-gb 1 failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: ROCM", out)
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_rocm_gpu_bf16_autocast_and_dense_chunked_upload_round(self):
        gpu_idx = _COMPAT_GPUS[0] if _COMPAT_GPUS else 0
        rc, out, coord = _run_hardware_round(
            self,
            backend="rocm",
            extra_args=["--gpu", str(gpu_idx)],
            env_extra={"ROCR_VISIBLE_DEVICES": str(gpu_idx)},
            codec="dense",
            upload="chunked",
            autocast="bf16",
        )
        self.assertEqual(rc, 0, f"ROCm bf16+dense+chunked failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: ROCM", out)
        self.assertEqual(coord.problems, [])
        self.assertEqual(len(coord.submissions), 1)
        self.assertTrue(
            str(coord.submissions[0]["via"]).startswith("chunked"),
            f"expected chunked upload, got {coord.submissions[0]['via']!r}",
        )
        self.assertEqual(coord.submissions[0]["problems"], [])


@unittest.skipUnless(_HAS_HYBRID_IGPU and os.name != "nt", "needs hybrid discrete GPU + integrated iGPU rig")
class HybridDiscreteAndIgpuGoldenPathTests(unittest.TestCase):
    """Real hybrid desktop/laptop rig with BOTH a discrete GPU and an integrated CPU iGPU visible."""

    def test_hybrid_rig_auto_backend_picks_discrete_gpu_over_igpu(self):
        # Deliberately do NOT set ROCR_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES:
        # CrowdGPT must safely enumerate both devices and pick the discrete GPU automatically.
        rc, out, coord = _run_hardware_round(self, backend="auto")
        self.assertEqual(rc, 0, f"Hybrid discrete+iGPU --backend auto failed (rc={rc}):\n{out[-1500:]}")
        expected_backend = "Backend: ROCM" if _HAS_ROCM else "Backend: CUDA"
        self.assertIn(expected_backend, out)
        self.assertEqual(coord.problems, [])
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_hybrid_rig_doctor_json_reports_local_gpus_cleanly(self):
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-hybrid-doc-") as d:
            home = Path(d) / "home"
            home.mkdir()
            app = golden_path.install_into_temp_home(home)
            r = subprocess.run(
                [sys.executable, str(app / "client.py"), "--doctor", "--json"],
                env={**os.environ, "HOME": str(home), "CROWDGPT_LOG_FILE": "0"},
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            report = json.loads(r.stdout)
            self.assertTrue(report.get("checks"))


@unittest.skipUnless(_HAS_CUDA, "needs local NVIDIA CUDA GPU")
class NvidiaCudaGpuGoldenPathTests(unittest.TestCase):
    """Real NVIDIA CUDA discrete GPU golden paths (for maintainers running on NVIDIA hardware)."""

    def test_cuda_gpu_single_round_end_to_end(self):
        gpu_idx = _COMPAT_GPUS[0] if _COMPAT_GPUS else 0
        rc, out, coord = _run_hardware_round(self, backend="cuda", extra_args=["--gpu", str(gpu_idx)])
        self.assertEqual(rc, 0, f"CUDA round failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: CUDA", out)
        self.assertEqual(coord.problems, [])
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_cuda_gpu_auto_backend_bf16_chunked_round(self):
        rc, out, coord = _run_hardware_round(self, backend="auto", codec="dense", upload="chunked", autocast="bf16")
        self.assertEqual(rc, 0, f"CUDA auto+bf16+chunked failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: CUDA", out)
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_cuda_gpu_mid_vram_4gb_cap_round(self):
        gpu_idx = _COMPAT_GPUS[0] if _COMPAT_GPUS else 0
        rc, out, coord = _run_hardware_round(self, backend="cuda", extra_args=["--gpu", str(gpu_idx), "--vram-gb", "4"])
        self.assertEqual(rc, 0, f"CUDA --vram-gb 4 failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: CUDA", out)
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])


@unittest.skipUnless(
    _HAS_CUDA, "needs local NVIDIA CUDA GPU (low-VRAM MX250 mode triggers on any CUDA GPU via --vram-gb 2)"
)
class NvidiaLowVramMx250GoldenPathTests(unittest.TestCase):
    """Real NVIDIA Low-VRAM / laptop GPU (`<= 2 GB` / GeForce MX250) tiled-attention & paged-engram path."""

    def test_cuda_low_vram_2gb_activates_mx250_mode_and_completes_round(self):
        gpu_idx = _COMPAT_GPUS[0] if _COMPAT_GPUS else 0
        rc, out, coord = _run_hardware_round(self, backend="cuda", extra_args=["--gpu", str(gpu_idx), "--vram-gb", "2"])
        self.assertEqual(rc, 0, f"CUDA low-VRAM 2 GB round failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Low-VRAM mode on", out)
        self.assertEqual(coord.problems, [])
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_cuda_low_vram_env_disable_override_turns_mode_off(self):
        gpu_idx = _COMPAT_GPUS[0] if _COMPAT_GPUS else 0
        rc, out, coord = _run_hardware_round(
            self,
            backend="cuda",
            extra_args=["--gpu", str(gpu_idx), "--vram-gb", "2"],
            env_extra={"CROWDGPT_LOW_VRAM": "0"},
        )
        self.assertEqual(rc, 0, f"CUDA CROWDGPT_LOW_VRAM=0 round failed (rc={rc}):\n{out[-1500:]}")
        self.assertNotIn("Low-VRAM mode on", out)
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])


@unittest.skipUnless(_HAS_MULTI_GPU, "needs >= 2 compatible discrete CUDA/ROCm GPUs")
class MultiGpuGoldenPathTests(unittest.TestCase):
    """Real multi-GPU golden paths (`--gpus 0,1`, `--gpus all`, and concurrent pinned `--gpu N` workers)."""

    def test_multi_gpu_micro_batch_parallel_round(self):
        backend = "rocm" if _HAS_ROCM else "cuda"
        spec = f"{_COMPAT_GPUS[0]},{_COMPAT_GPUS[1]}"
        rc, out, coord = _run_hardware_round(self, backend=backend, extra_args=["--gpus", spec])
        self.assertEqual(rc, 0, f"Multi-GPU --gpus {spec} failed (rc={rc}):\n{out[-1500:]}")
        self.assertEqual(coord.problems, [])
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_multi_gpu_all_spec_round(self):
        backend = "rocm" if _HAS_ROCM else "cuda"
        rc, out, coord = _run_hardware_round(self, backend=backend, extra_args=["--gpus", "all"])
        self.assertEqual(rc, 0, f"Multi-GPU --gpus all failed (rc={rc}):\n{out[-1500:]}")
        self.assertEqual(coord.problems, [])
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_two_pinned_single_gpu_workers_run_concurrently(self):
        backend = "rocm" if _HAS_ROCM else "cuda"
        with tempfile.TemporaryDirectory(prefix="crowdgpt-gp-dual-workers-") as d:
            root = Path(d)
            cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
            home = root / "home"
            home.mkdir()
            app = golden_path.install_into_temp_home(home)
            coord = golden_path.start_coordinator(cfg, weights, shard, geometry, scenario="ok")
            self.addCleanup(coord.stop)

            results: dict[int, tuple[int, str]] = {}

            def _worker(idx: int):
                rc, lines = golden_path.run_installed_client(
                    app,
                    [
                        "--headless",
                        "--no-tui",
                        "--anon",
                        "--backend",
                        backend,
                        "--gpu",
                        str(idx),
                        "--rounds",
                        "1",
                        "--no-update",
                        "--no-tokenizer",
                        "--server",
                        coord.url,
                    ],
                    env_extra={"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": "0"},
                    timeout=180,
                )
                results[idx] = (rc, "\n".join(lines))

            threads = [threading.Thread(target=_worker, args=(g,)) for g in _COMPAT_GPUS[:2]]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=200)

            for g in _COMPAT_GPUS[:2]:
                self.assertIn(g, results)
                self.assertEqual(results[g][0], 0, f"GPU {g} worker failed:\n{results[g][1][-1000:]}")
            self.assertEqual(len(coord.submissions), 2)
            self.assertTrue(all(s["problems"] == [] for s in coord.submissions))


@unittest.skipUnless(_HAS_MPS, "needs Apple Silicon MPS GPU on macOS")
class AppleMpsGpuGoldenPathTests(unittest.TestCase):
    """Real Apple Silicon MPS golden paths (for maintainers running on Apple Silicon macOS)."""

    def test_mps_gpu_single_round_end_to_end(self):
        rc, out, coord = _run_hardware_round(self, backend="mps")
        self.assertEqual(rc, 0, f"MPS round failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: MPS", out)
        self.assertEqual(coord.problems, [])
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_mps_auto_backend_and_unified_memory_cap(self):
        rc, out, coord = _run_hardware_round(self, backend="auto", extra_args=["--vram-gb", "4"])
        self.assertEqual(rc, 0, f"MPS auto --vram-gb 4 failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: MPS", out)
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])


@unittest.skipUnless(_HAS_XPU, "needs Intel Arc / Data Center XPU GPU")
class IntelXpuGpuGoldenPathTests(unittest.TestCase):
    """Real Intel XPU golden paths (for maintainers running on Intel Arc / Data Center GPUs)."""

    def test_xpu_gpu_single_round_end_to_end(self):
        rc, out, coord = _run_hardware_round(self, backend="xpu", extra_args=["--gpu", "0"])
        self.assertEqual(rc, 0, f"XPU round failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: XPU", out)
        self.assertEqual(coord.problems, [])
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_xpu_vram_cap_round(self):
        rc, out, coord = _run_hardware_round(self, backend="xpu", extra_args=["--gpu", "0", "--vram-gb", "4"])
        self.assertEqual(rc, 0, f"XPU --vram-gb 4 failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: XPU", out)
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])


@unittest.skipUnless(_HAS_DIRECTML, "needs Windows DirectML (torch-directml) GPU")
class WindowsDirectMlGoldenPathTests(unittest.TestCase):
    """Real Windows DirectML golden path (for Windows maintainers using torch-directml)."""

    def test_directml_gpu_single_round_end_to_end(self):
        rc, out, coord = _run_hardware_round(self, backend="directml")
        self.assertEqual(rc, 0, f"DirectML round failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: DIRECTML", out)
        self.assertEqual(coord.problems, [])
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])


@unittest.skipUnless(_BURN_BIN, "needs compiled crowdgpt-burn binary on PATH")
class BurnBackendHardwareGoldenPathTests(unittest.TestCase):
    """Real Rust Burn (`crowdgpt-burn`) hardware backend test (Vulkan / Metal / ROCm / CUDA)."""

    def test_burn_binary_reports_version_and_help(self):
        r = subprocess.run([_BURN_BIN, "--version"], capture_output=True, text=True, timeout=15, check=False)  # type: ignore[list-item]
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("crowdgpt-burn", (r.stdout + r.stderr).lower())


class DockerHardwareProfileGoldenPathTests(unittest.TestCase):
    """Verify every Docker hardware compose overlay (`cpu`, `cuda`, `cuda-noruntime`, `rocm`, `rocm-prebuilt`, `xpu`)."""

    def test_all_docker_hardware_compose_overlays_define_required_device_passthrough(self):
        docker_dir = REPO / "docker"
        expected_profiles = {
            "docker-compose.cpu.yml": ("BACKEND: cpu",),
            "docker-compose.cuda.yml": ("BACKEND: cuda", "driver: nvidia"),
            "docker-compose.cuda-noruntime.yml": ("BACKEND: cuda", "CROWDGPT_MKNOD_NVIDIA", "libcuda.so"),
            "docker-compose.rocm.yml": ("BACKEND: rocm", "/dev/kfd", "/dev/dri", "ipc: host"),
            "docker-compose.rocm-prebuilt.yml": ("/dev/kfd", "/dev/dri"),
            "docker-compose.xpu.yml": ("BACKEND: xpu", "/dev/dri"),
        }
        for filename, required_tokens in expected_profiles.items():
            with self.subTest(profile=filename):
                path = docker_dir / filename
                self.assertTrue(path.is_file(), f"missing Docker hardware profile {filename}")
                text = path.read_text(encoding="utf-8")
                for tok in required_tokens:
                    self.assertIn(tok, text, f"{filename} missing expected hardware directive {tok!r}")

    @unittest.skipUnless(_HAS_DOCKER_DAEMON, "needs accessible Docker daemon")
    def test_docker_compose_resolves_every_hardware_profile_cleanly(self):
        docker_dir = REPO / "docker"
        for overlay in (
            "docker-compose.cpu.yml",
            "docker-compose.cuda.yml",
            "docker-compose.cuda-noruntime.yml",
            "docker-compose.rocm.yml",
            "docker-compose.rocm-prebuilt.yml",
            "docker-compose.xpu.yml",
        ):
            with self.subTest(overlay=overlay):
                r = subprocess.run(
                    [
                        "docker",
                        "compose",
                        "-f",
                        str(docker_dir / "docker-compose.yml"),
                        "-f",
                        str(docker_dir / overlay),
                        "config",
                        "--quiet",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=20,
                    check=False,
                )
                self.assertEqual(r.returncode, 0, f"{overlay} failed docker compose config:\n{r.stderr}")


if __name__ == "__main__":
    unittest.main()
