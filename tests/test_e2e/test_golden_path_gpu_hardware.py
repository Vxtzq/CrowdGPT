"""Golden path: real hardware GPU acceleration (AMD ROCm, NVIDIA CUDA, Multi-GPU, Apple MPS, Intel XPU).

Every test in this module runs a REAL installed client process against a local `FakeCoordinator`
on REAL accelerator hardware (never mocked GPUs). Tests automatically run on hosts with matching
hardware and cleanly skip with an explicit hardware reason on machines without that accelerator,
so maintainers with AMD ROCm, NVIDIA CUDA, Multi-GPU, Apple Silicon, or Intel XPU rigs can all
verify their hardware paths end-to-end.
"""

from __future__ import annotations

import contextlib
import os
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
    """Detect real local GPU accelerators without crashing when torch is absent or CPU-only."""
    info: dict[str, object] = {
        "has_rocm": False,
        "has_cuda": False,
        "has_mps": False,
        "has_xpu": False,
        "gpu_count": 0,
        "compatible_gpu_indices": [],
        "gpu_names": [],
    }
    if not golden_path.FULL_STACK:
        return info
    try:
        import torch
    except (ImportError, OSError):
        return info

    hip = bool(getattr(getattr(torch, "version", None), "hip", None))
    cuda_ok = False
    with contextlib.suppress(RuntimeError, OSError, AttributeError):
        cuda_ok = bool(torch.cuda.is_available())

    if cuda_ok:
        count = int(torch.cuda.device_count())
        info["gpu_count"] = count
        names = []
        compat = []
        for idx in range(count):
            try:
                props = torch.cuda.get_device_properties(idx)
                names.append(props.name)
                # Exclude low-CU integrated graphics (e.g. Ryzen iGPU) from multi-GPU training check
                # unless it reports >= 16 multiprocessors / compute units.
                if getattr(props, "multi_processor_count", 0) >= 16:
                    compat.append(idx)
            except (RuntimeError, OSError, AttributeError):
                names.append(f"gpu-{idx}")
        info["gpu_names"] = names
        info["compatible_gpu_indices"] = compat
        if hip:
            info["has_rocm"] = True
        else:
            info["has_cuda"] = True

    with contextlib.suppress(RuntimeError, OSError, AttributeError):
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info["has_mps"] = True

    with contextlib.suppress(RuntimeError, OSError, AttributeError):
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            info["has_xpu"] = True

    return info


_ACCEL = _probe_local_accelerators()
_HAS_ROCM = bool(_ACCEL["has_rocm"])
_HAS_CUDA = bool(_ACCEL["has_cuda"])
_HAS_MPS = bool(_ACCEL["has_mps"])
_HAS_XPU = bool(_ACCEL["has_xpu"])
_COMPAT_GPUS: list[int] = list(_ACCEL["compatible_gpu_indices"])  # type: ignore[arg-type]
_HAS_MULTI_GPU = (_HAS_ROCM or _HAS_CUDA) and len(_COMPAT_GPUS) >= 2


def _run_gpu_round(
    test_case: unittest.TestCase,
    *,
    backend: str,
    extra_args: list[str] | None = None,
    env_extra: dict[str, str] | None = None,
) -> tuple[int, str, object]:
    """Install the client into a temp HOME and run 1 real GPU round against FakeCoordinator."""
    with tempfile.TemporaryDirectory(prefix=f"crowdgpt-gp-{backend}-") as d:
        root = Path(d)
        cfg, weights, shard, geometry = golden_path.build_tiny_artifacts(root)
        home = root / "home"
        home.mkdir()
        app = golden_path.install_into_temp_home(home)
        coord = golden_path.start_coordinator(cfg, weights, shard, geometry, scenario="ok")
        test_case.addCleanup(coord.stop)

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
        rc, lines = golden_path.run_installed_client(app, cli, env_extra=env, timeout=180)
        return rc, "\n".join(lines), coord


@unittest.skipUnless(_HAS_ROCM and os.name != "nt", "needs local AMD ROCm GPU on Linux")
class AmdRocmGpuGoldenPathTests(unittest.TestCase):
    """Real AMD ROCm GPU golden path (runs live on AMD Radeon / Instinct ROCm hosts)."""

    def test_rocm_gpu_single_round_end_to_end(self):
        gpu_idx = _COMPAT_GPUS[0] if _COMPAT_GPUS else 0
        rc, out, coord = _run_gpu_round(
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
        rc, out, coord = _run_gpu_round(
            self,
            backend="rocm",
            extra_args=["--gpu", str(gpu_idx), "--vram-gb", "4"],
            env_extra={"ROCR_VISIBLE_DEVICES": str(gpu_idx)},
        )
        self.assertEqual(rc, 0, f"ROCm --vram-gb 4 failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: ROCM", out)
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])


@unittest.skipUnless(_HAS_CUDA, "needs local NVIDIA CUDA GPU")
class NvidiaCudaGpuGoldenPathTests(unittest.TestCase):
    """Real NVIDIA CUDA GPU golden path (for maintainers running on NVIDIA hardware)."""

    def test_cuda_gpu_single_round_end_to_end(self):
        gpu_idx = _COMPAT_GPUS[0] if _COMPAT_GPUS else 0
        rc, out, coord = _run_gpu_round(self, backend="cuda", extra_args=["--gpu", str(gpu_idx)])
        self.assertEqual(rc, 0, f"CUDA round failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: CUDA", out)
        self.assertEqual(coord.problems, [])
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])

    def test_cuda_low_vram_mode_round(self):
        gpu_idx = _COMPAT_GPUS[0] if _COMPAT_GPUS else 0
        rc, out, coord = _run_gpu_round(self, backend="cuda", extra_args=["--gpu", str(gpu_idx), "--vram-gb", "2"])
        self.assertEqual(rc, 0, f"CUDA --vram-gb 2 failed (rc={rc}):\n{out[-1500:]}")
        self.assertIn("Backend: CUDA", out)
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])


@unittest.skipUnless(_HAS_MULTI_GPU, "needs >= 2 compatible discrete CUDA/ROCm GPUs")
class MultiGpuGoldenPathTests(unittest.TestCase):
    """Real multi-GPU golden paths (`--gpus 0,1` micro-batch parallelism & parallel pinned `--gpu` workers)."""

    def test_multi_gpu_micro_batch_parallel_round(self):
        backend = "rocm" if _HAS_ROCM else "cuda"
        spec = f"{_COMPAT_GPUS[0]},{_COMPAT_GPUS[1]}"
        rc, out, coord = _run_gpu_round(self, backend=backend, extra_args=["--gpus", spec])
        self.assertEqual(rc, 0, f"Multi-GPU --gpus {spec} failed (rc={rc}):\n{out[-1500:]}")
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
    """Real Apple Silicon MPS golden path (for maintainers running on Apple Silicon macOS)."""

    def test_mps_gpu_single_round_end_to_end(self):
        rc, out, coord = _run_gpu_round(self, backend="mps")
        self.assertEqual(rc, 0, f"MPS round failed (rc={rc}):\n{out[-1500:]}")
        self.assertEqual(coord.problems, [])
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])


@unittest.skipUnless(_HAS_XPU, "needs Intel XPU GPU")
class IntelXpuGpuGoldenPathTests(unittest.TestCase):
    """Real Intel XPU golden path (for maintainers running on Intel Arc / Data Center GPUs)."""

    def test_xpu_gpu_single_round_end_to_end(self):
        rc, out, coord = _run_gpu_round(self, backend="xpu", extra_args=["--gpu", "0"])
        self.assertEqual(rc, 0, f"XPU round failed (rc={rc}):\n{out[-1500:]}")
        self.assertEqual(coord.problems, [])
        self.assertEqual(len(coord.submissions), 1)
        self.assertEqual(coord.submissions[0]["problems"], [])


if __name__ == "__main__":
    unittest.main()
