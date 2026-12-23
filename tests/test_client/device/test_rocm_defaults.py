"""ROCm budget/attention defaults and the installer's wheel-index mapping.

Standard library only. The client is imported through the torch/numpy/requests stubs from
test_coordinator_rejected, so no GPU is needed; the values below are the ones measured on a
Radeon 890M (gfx1150, 24 cores, 30.48 GB shared RAM, ROCm 7.2, torch 2.14.1+rocm7.2).

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

from support import stub_client as base

client = base.client
GiB = 1024**3


def _fake_psutil(total_gb):
    mod = types.ModuleType("psutil")
    mod.virtual_memory = lambda: SimpleNamespace(total=int(total_gb * GiB), available=int(total_gb * GiB))
    return mod


def _cuda(total_gb, free_gb, integrated=False, arch="gfx1150"):
    return SimpleNamespace(
        is_available=lambda: True,
        mem_get_info=lambda idx=0: (int(free_gb * GiB), int(total_gb * GiB)),
        get_device_properties=lambda idx=0: SimpleNamespace(
            total_memory=int(total_gb * GiB), gcnArchName=arch, is_integrated=integrated
        ),
    )


class UmaBudgetTests(unittest.TestCase):
    """An APU reports its whole shared pool as VRAM; the budget must leave the OS room."""

    def setUp(self):
        self._saved = (
            client.device_state.train_backend,
            client.device_state.train_device,
            dict(client.device_state.memory_config),
            getattr(client.torch, "cuda", None),
        )
        client.device_state.train_device = None
        self._env = mock.patch.dict("os.environ", {}, clear=False)
        self._env.start()
        mock.patch.dict("os.environ", {}, clear=False).start()

    def tearDown(self):
        self._env.stop()
        backend, device, cfg, cuda = self._saved
        client.device_state.train_backend = backend
        client.device_state.train_device = device
        client.device_state.memory_config.clear()
        client.device_state.memory_config.update(cfg)
        client.torch.cuda = cuda

    def _budget(self, total_gb, free_gb, ram_gb, integrated, arch="gfx1150"):
        client.device_state.train_backend = "ROCM"
        client.torch.cuda = _cuda(total_gb, free_gb, integrated=integrated, arch=arch)
        with mock.patch.dict(sys.modules, {"psutil": _fake_psutil(ram_gb)}):
            client.vram_budget.auto_detect_vram_budget()
        return client.device_state.memory_config["ram_gb"], client.device_state.memory_config.get("unified")

    def test_discrete_card_keeps_mem_get_info_budget(self):
        budget, unified = self._budget(24.0, 23.5, 64.0, integrated=False, arch="gfx1100")
        self.assertFalse(unified)
        self.assertAlmostEqual(
            budget, 23.5 - client.config.SAFETY_MARGIN_GB - client.config.ALLOCATOR_RESERVE_GB, places=2
        )

    def test_apu_budget_is_capped_by_system_ram(self):
        # Measured shape: 32 GB pool, 31.84 GB free, 30.48 GB RAM.
        budget, unified = self._budget(32.0, 31.84, 30.48, integrated=True)
        self.assertTrue(unified)
        ceiling = 30.48 * client.vram_budget.UMA_VRAM_SHARE_DEFAULT - client.config.SAFETY_MARGIN_GB
        self.assertAlmostEqual(budget, ceiling, places=2)
        self.assertLess(budget, 30.34)  # the uncapped value that produced batch 16

    def test_apu_share_is_configurable_and_clamped(self):
        with mock.patch.dict("os.environ", {"CROWDGPT_UMA_VRAM_SHARE": "0.5"}):
            budget, _ = self._budget(32.0, 31.84, 30.48, integrated=True)
        self.assertAlmostEqual(budget, 30.48 * 0.5 - client.config.SAFETY_MARGIN_GB, places=2)
        with mock.patch.dict("os.environ", {"CROWDGPT_UMA_VRAM_SHARE": "0.1"}):
            clamped, _ = self._budget(32.0, 31.84, 30.48, integrated=True)
        self.assertAlmostEqual(clamped, 30.48 * 0.4 - client.config.SAFETY_MARGIN_GB, places=2)

    def test_integrated_flag_is_optional(self):
        """Older torch builds lack is_integrated; fall back to the pool/RAM comparison."""
        client.device_state.train_backend = "ROCM"
        client.torch.cuda = _cuda(32.0, 31.84, integrated=False)
        with mock.patch.dict(sys.modules, {"psutil": _fake_psutil(30.48)}):
            ceiling = client.vram_budget._uma_ram_ceiling_gb(0, int(32.0 * GiB))
        self.assertIsNotNone(ceiling)
        self.assertAlmostEqual(ceiling, 30.48 * client.vram_budget.UMA_VRAM_SHARE_DEFAULT, places=2)

    def test_no_psutil_means_no_ceiling(self):
        with mock.patch.dict(sys.modules, {"psutil": None}):
            client.torch.cuda = _cuda(32.0, 31.84, integrated=True)
            self.assertIsNone(client.vram_budget._uma_ram_ceiling_gb(0, int(32.0 * GiB)))


class UnifiedBudgetTests(unittest.TestCase):
    """`CROWDGPT_ROCM_VRAM_FRACTION` must not re-discount a budget the UMA ceiling set.

    On an APU `memory_config["ram_gb"]` is already `total_ram * UMA_VRAM_SHARE`
    (0.75), so multiplying by the ROCm fraction as well gives 0.64 of RAM. These
    pin both directions: no double discount on unified memory, and the fraction
    still applies to a discrete card.
    """

    def _bs(self, *, unified, frac, ram_gb):
        saved_backend, saved_mem = client.device_state.train_backend, dict(client.device_state.memory_config)
        try:
            client.device_state.train_backend = "ROCM"
            client.device_state.memory_config.clear()
            client.device_state.memory_config.update({"ram_gb": ram_gb, "unified": unified})
            env = {"CROWDGPT_ROCM_VRAM_FRACTION": frac, "CROWDGPT_ROCM_BATCH": ""}
            with mock.patch.dict(os.environ, env, clear=False):
                return client.batch_sizing.recommend_batch_size(force_mode="adamw8bit")
        finally:
            client.device_state.train_backend = saved_backend
            client.device_state.memory_config.clear()
            client.device_state.memory_config.update(saved_mem)

    def test_unified_budget_is_not_discounted_twice(self):
        # Size the budget so the largest batch fits exactly once: at 0.85 of that
        # budget it would no longer fit, which is precisely what the old code did.
        biggest = max(client.config.ALLOWED_BATCH_SIZES)
        need = client.memory_estimate.estimate_vram_bytes(biggest, client.config.MAX_SEQ_LEN, True) / GiB
        ram_gb = round(need * 1.02, 2)
        self.assertEqual(self._bs(unified=True, frac="0.85", ram_gb=ram_gb), biggest)
        self.assertLess(self._bs(unified=False, frac="0.85", ram_gb=ram_gb), biggest)

    def test_discrete_card_still_honours_the_fraction(self):
        bs = self._bs(unified=False, frac="0.5", ram_gb=20.0)
        fits = client.memory_estimate.estimate_vram_bytes(bs, client.config.MAX_SEQ_LEN, True)
        self.assertLessEqual(fits, int(10.0 * GiB))


class RocmSdpaDefaultTests(unittest.TestCase):
    """gfx115x has no enabled flash/mem-efficient backend, and chunked attention is faster.
    gfx1030 - the one measured RDNA2 part - prefers chunked too; the other RDNA2 dies opt in."""

    def setUp(self):
        # _rocm_gfx() caches the first arch it saw, so every card switch in these tests
        # has to reset it along with the SDPA default.
        self._saved = (
            client.kernels._ROCM_SDPA_DEFAULT,
            client.kernels._ROCM_SDPA_DEVICE,
            client.kernels._ROCM_GFX,
            client.kernels._ROCM_GFX_DEVICE,
            getattr(client.torch, "cuda", None),
        )

    def tearDown(self):
        (
            client.kernels._ROCM_SDPA_DEFAULT,
            client.kernels._ROCM_SDPA_DEVICE,
            client.kernels._ROCM_GFX,
            client.kernels._ROCM_GFX_DEVICE,
            client.torch.cuda,
        ) = self._saved

    def _default(self, arch):
        client.kernels._ROCM_SDPA_DEFAULT = None
        client.kernels._ROCM_SDPA_DEVICE = None
        client.kernels._ROCM_GFX = None
        client.kernels._ROCM_GFX_DEVICE = None
        client.torch.cuda = _cuda(32.0, 31.0, arch=arch)
        return client.kernels._rocm_sdpa_default()

    def test_apu_targets_prefer_the_chunked_kernel(self):
        for arch in ("gfx1150", "gfx1150:sramecc+:xnack-", "gfx1151"):
            self.assertEqual(self._default(arch), "0", arch)

    def test_other_rocm_targets_keep_sdpa(self):
        for arch in ("gfx906", "gfx1100", "gfx942"):
            self.assertEqual(self._default(arch), "1", arch)

    def test_unsupported_arch_string_falls_back_to_sdpa(self):
        client.kernels._ROCM_SDPA_DEFAULT = None
        client.kernels._ROCM_GFX = None
        client.torch.cuda = SimpleNamespace(
            get_device_properties=lambda idx=0: (_ for _ in ()).throw(RuntimeError("no device"))
        )
        self.assertEqual(client.kernels._rocm_sdpa_default(), "1")

    def test_only_gfx1030_defaults_to_chunked_among_rdna2(self):
        # The win is measured on gfx1030 only; gfx1031 and the smaller-cache dies keep
        # SDPA until someone measures them (they can opt in via CROWDGPT_ROCM_SDPA=0).
        self.assertEqual(self._default("gfx1030"), "0")
        for arch in ("gfx1031", "gfx1032", "gfx1034"):
            self.assertEqual(self._default(arch), "1", arch)

    def test_value_is_cached_after_the_first_probe(self):
        self.assertEqual(self._default("gfx1150"), "0")
        client.torch.cuda = _cuda(32.0, 31.0, arch="gfx1100")
        self.assertEqual(client.kernels._rocm_sdpa_default(), "0")

    def test_rocm_helpers_use_selected_train_device_and_refresh_on_switch(self):
        arches = {0: "gfx1030:xnack-", 1: "gfx1100"}
        saved_caches = (
            client.kernels._ROCM_GFX_DEVICE,
            client.kernels._ROCM_SDPA_DEVICE,
            client.kernels._ROCM_CHUNK_CS,
            client.kernels._ROCM_CHUNK_DEVICE,
            client.device_state.train_backend,
            client.device_state.train_device,
        )

        def _restore():
            (
                client.kernels._ROCM_GFX_DEVICE,
                client.kernels._ROCM_SDPA_DEVICE,
                client.kernels._ROCM_CHUNK_CS,
                client.kernels._ROCM_CHUNK_DEVICE,
                client.device_state.train_backend,
                client.device_state.train_device,
            ) = saved_caches

        self.addCleanup(_restore)

        client.kernels._ROCM_GFX = client.kernels._ROCM_GFX_DEVICE = None
        client.kernels._ROCM_SDPA_DEFAULT = client.kernels._ROCM_SDPA_DEVICE = None
        client.kernels._ROCM_CHUNK_CS = client.kernels._ROCM_CHUNK_DEVICE = None
        client.device_state.train_backend = "ROCM"
        client.torch.cuda = SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            is_bf16_supported=lambda: True,
            get_arch_list=lambda: ["gfx1030", "gfx1100"],
            get_device_properties=lambda idx=0: SimpleNamespace(gcnArchName=arches[idx]),
        )

        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(client.optim_capability, "_bnb_optimizer_works", return_value=False),
        ):
            os.environ.pop("CROWDGPT_ATTN_CHUNK", None)
            client.device_state.train_device = SimpleNamespace(type="cuda", index=0)
            self.assertEqual(client.kernels._rocm_gfx(), "gfx1030")
            self.assertEqual(client.kernels._rocm_sdpa_default(), "0")
            self.assertEqual(client.kernels._rocm_chunk_cs(), 256)
            prof0 = client.memory_estimate._rocm_profile()
            self.assertEqual(prof0["gfx"], "gfx1030:xnack-")
            self.assertTrue(prof0["bf16_emulated"])

            client.device_state.train_device = SimpleNamespace(type="cuda", index=1)
            self.assertEqual(client.kernels._rocm_gfx(), "gfx1100")
            self.assertEqual(client.kernels._rocm_sdpa_default(), "1")
            self.assertEqual(client.kernels._rocm_chunk_cs(), 64)
            prof1 = client.memory_estimate._rocm_profile()
            self.assertEqual(prof1["gfx"], "gfx1100")
            self.assertFalse(prof1["bf16_emulated"])


class RocmBlasDefaultTests(unittest.TestCase):
    """gfx1100 regresses heavily under hipBLASLt (fp32 ~2 vs 18 TFLOPS); prefer rocBLAS."""

    def setUp(self):
        self._saved = (
            client.device_state.train_backend,
            client.device_state.train_device,
            getattr(client.torch, "cuda", None),
            getattr(client.torch, "backends", None),
            client.rocm_blas._ROCM_BLAS_APPLIED,
        )
        client.rocm_blas._ROCM_BLAS_APPLIED = False
        self.calls = []
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        os.environ.pop("TORCH_BLAS_PREFER_HIPBLASLT", None)
        os.environ.pop("CROWDGPT_ROCM_BLAS", None)

    def tearDown(self):
        self._env.stop()
        (
            client.device_state.train_backend,
            client.device_state.train_device,
            client.torch.cuda,
            client.torch.backends,
            client.rocm_blas._ROCM_BLAS_APPLIED,
        ) = self._saved

    def _run(self, *, backend="ROCM", arch="gfx1100", device=None, has_setter=True, setter_raises=False):
        client.device_state.train_backend = backend
        client.torch.cuda = _cuda(48.0, 44.0, arch=arch)
        if has_setter:

            def _setter(lib):
                if setter_raises:
                    raise RuntimeError("boom")
                self.calls.append(lib)

            client.torch.backends = SimpleNamespace(cuda=SimpleNamespace(preferred_blas_library=_setter))
        else:
            client.torch.backends = SimpleNamespace(cuda=SimpleNamespace())
        logs = []
        res = client.rocm_blas._configure_rocm_blas(device=device, emit=lambda ev, msg: logs.append((ev, msg)))
        return res, logs

    def test_gfx1100_selects_rocblas_and_logs(self):
        for arch in ("gfx1100", "gfx1100:sramecc-:xnack-"):
            with self.subTest(arch=arch):
                self.calls.clear()
                client.rocm_blas._ROCM_BLAS_APPLIED = False
                res, logs = self._run(arch=arch)
                self.assertEqual(res, "cublas")
                self.assertEqual(self.calls, ["cublas"])
                self.assertEqual(len(logs), 1)
                self.assertIn("rocBLAS", logs[0][1])
                self.assertIn("TORCH_BLAS_PREFER_HIPBLASLT=1", logs[0][1])

    def test_other_rocm_arches_and_cuda_are_untouched(self):
        cases = (
            ("ROCM", "gfx1030"),
            ("ROCM", "gfx1101"),
            ("ROCM", "gfx1102"),
            ("ROCM", "gfx1103"),
            ("ROCM", "gfx1150"),
            ("ROCM", "gfx942"),
            ("ROCM", ""),
            ("ROCM", None),
            ("CUDA", "gfx1100"),
        )
        for backend, arch in cases:
            with self.subTest(backend=backend, arch=arch):
                self.calls.clear()
                res, logs = self._run(backend=backend, arch=arch)
                self.assertIsNone(res)
                self.assertEqual(self.calls, [])
                self.assertEqual(logs, [])

    def test_honours_torch_env_override(self):
        for val in ("1", "0"):
            with self.subTest(val=val):
                self.calls.clear()
                with mock.patch.dict(os.environ, {"TORCH_BLAS_PREFER_HIPBLASLT": val}):
                    res, logs = self._run(arch="gfx1100")
                self.assertIsNone(res)
                self.assertEqual(self.calls, [])
                self.assertEqual(logs, [])

        # An empty string (common in compose templates) behaves as unset.
        self.calls.clear()
        with mock.patch.dict(os.environ, {"TORCH_BLAS_PREFER_HIPBLASLT": "  "}):
            res, _ = self._run(arch="gfx1100")
        self.assertEqual(res, "cublas")
        self.assertEqual(self.calls, ["cublas"])

    def test_honours_crowdgpt_env_overrides(self):
        for off in ("default", "0", "off", "false", "no"):
            with self.subTest(off=off):
                self.calls.clear()
                client.rocm_blas._ROCM_BLAS_APPLIED = False
                with mock.patch.dict(os.environ, {"CROWDGPT_ROCM_BLAS": off}):
                    res, logs = self._run(arch="gfx1100")
                self.assertIsNone(res)
                self.assertEqual(self.calls, [])
                self.assertEqual(logs, [])

        # Explicit rocblas wins over TORCH_BLAS_PREFER_HIPBLASLT and works on any arch.
        self.calls.clear()
        with mock.patch.dict(os.environ, {"CROWDGPT_ROCM_BLAS": " RocBLAS ", "TORCH_BLAS_PREFER_HIPBLASLT": "1"}):
            res, logs = self._run(arch="gfx1030")
        self.assertEqual(res, "cublas")
        self.assertEqual(self.calls, ["cublas"])
        self.assertEqual(len(logs), 1)
        self.assertIn("forced via CROWDGPT_ROCM_BLAS", logs[0][1])
        self.assertNotIn("TORCH_BLAS_PREFER_HIPBLASLT", logs[0][1])

        # Explicit hipblaslt actively sets cublaslt even if TORCH_BLAS_PREFER_HIPBLASLT=0.
        self.calls.clear()
        with mock.patch.dict(os.environ, {"CROWDGPT_ROCM_BLAS": "hipblaslt", "TORCH_BLAS_PREFER_HIPBLASLT": "0"}):
            res, logs = self._run(arch="gfx1100")
        self.assertEqual(res, "cublaslt")
        self.assertEqual(self.calls, ["cublaslt"])
        self.assertIn("hipBLASLt", logs[0][1])

    def test_unknown_crowdgpt_env_warns_and_falls_back(self):
        # Unknown value warns and still honours TORCH_BLAS_PREFER_HIPBLASLT.
        with mock.patch.dict(os.environ, {"CROWDGPT_ROCM_BLAS": "bogus", "TORCH_BLAS_PREFER_HIPBLASLT": "1"}):
            res, logs = self._run(arch="gfx1100")
        self.assertIsNone(res)
        self.assertEqual(self.calls, [])
        self.assertEqual(len(logs), 1)
        self.assertIn("ignoring unknown CROWDGPT_ROCM_BLAS", logs[0][1])

        # Without TORCH_BLAS_PREFER_HIPBLASLT, falls back to auto-detection.
        self.calls.clear()
        with mock.patch.dict(os.environ, {"CROWDGPT_ROCM_BLAS": "bogus"}):
            res, logs = self._run(arch="gfx1100")
        self.assertEqual(res, "cublas")
        self.assertEqual(self.calls, ["cublas"])
        self.assertEqual(len(logs), 2)

    def test_resets_to_default_when_switching_away_from_gfx1100(self):
        # First round on gfx1100 applies rocBLAS.
        res, _ = self._run(arch="gfx1100")
        self.assertEqual(res, "cublas")
        self.assertTrue(client.rocm_blas._ROCM_BLAS_APPLIED)
        self.assertEqual(self.calls, ["cublas"])

        # Switching to another ROCm arch resets PyTorch's process-global BLAS choice.
        self.calls.clear()
        res, _ = self._run(arch="gfx1201")
        self.assertIsNone(res)
        self.assertFalse(client.rocm_blas._ROCM_BLAS_APPLIED)
        self.assertEqual(self.calls, ["default"])

        # Switching from gfx1100 to CUDA also resets it.
        self.calls.clear()
        self._run(arch="gfx1100")
        self.calls.clear()
        res, _ = self._run(backend="CUDA", arch="gfx1100")
        self.assertIsNone(res)
        self.assertFalse(client.rocm_blas._ROCM_BLAS_APPLIED)
        self.assertEqual(self.calls, ["default"])

    def test_missing_or_failing_pytorch_api_fails_safely(self):
        res, logs = self._run(arch="gfx1100", has_setter=False)
        self.assertIsNone(res)
        self.assertFalse(client.rocm_blas._ROCM_BLAS_APPLIED)
        self.assertEqual(logs, [])

        res, logs = self._run(arch="gfx1100", setter_raises=True)
        self.assertIsNone(res)
        self.assertFalse(client.rocm_blas._ROCM_BLAS_APPLIED)
        self.assertEqual(logs, [])

    def test_device_index_and_property_errors(self):
        seen = []
        client.device_state.train_backend = "ROCM"
        client.torch.cuda = SimpleNamespace(
            current_device=lambda: 1,
            get_device_properties=lambda idx=0: seen.append(idx) or SimpleNamespace(gcnArchName="gfx1100"),
        )
        client.torch.backends = SimpleNamespace(
            cuda=SimpleNamespace(preferred_blas_library=lambda lib: self.calls.append(lib))
        )
        self.assertEqual(client.rocm_blas._configure_rocm_blas(device=SimpleNamespace(index=2)), "cublas")
        self.assertEqual(client.rocm_blas._configure_rocm_blas(device=SimpleNamespace(index=None)), "cublas")
        self.assertEqual(seen, [2, 1])

        # get_device_properties failure: auto skips safely, explicit rocblas still applies.
        self.calls.clear()
        client.rocm_blas._ROCM_BLAS_APPLIED = False

        def _boom(idx=0):
            raise RuntimeError("no device")

        client.torch.cuda = SimpleNamespace(current_device=lambda: 0, get_device_properties=_boom)
        self.assertIsNone(client.rocm_blas._configure_rocm_blas())
        self.assertEqual(self.calls, [])
        with mock.patch.dict(os.environ, {"CROWDGPT_ROCM_BLAS": "rocblas"}):
            self.assertEqual(client.rocm_blas._configure_rocm_blas(), "cublas")
        self.assertEqual(self.calls, ["cublas"])

    def test_do_backend_setup_applies_and_resets_rocm_blas(self):
        client.torch.cuda = _cuda(48.0, 44.0, arch="gfx1100")
        client.torch.backends = SimpleNamespace(
            cuda=SimpleNamespace(preferred_blas_library=lambda lib: self.calls.append(lib))
        )
        with (
            mock.patch.object(
                client.hardware, "detect_training_backend", return_value=(SimpleNamespace(index=0), "ROCM")
            ),
            mock.patch.object(client.gpu_pin, "_use_ticked_gpus"),
            mock.patch.object(client.vram_budget, "auto_detect_vram_budget"),
            mock.patch.object(client.vram_budget, "apply_vram_override"),
            mock.patch.object(client.vram_budget, "install_hard_vram_cap"),
            mock.patch.object(client.memory_estimate, "_rocm_profile", return_value={"gfx": "gfx1100"}),
        ):
            client.backend_setup._do_backend_setup("rocm", None, lambda *a: None)
        self.assertEqual(self.calls, ["cublas"])
        self.assertTrue(client.rocm_blas._ROCM_BLAS_APPLIED)

        self.calls.clear()
        with (
            mock.patch.object(
                client.hardware, "detect_training_backend", return_value=(SimpleNamespace(index=None), "CPU")
            ),
            mock.patch.object(client.hwprobe, "_rocm_skip_note", return_value=None),
            mock.patch.object(client.gpu_pin, "_use_ticked_gpus"),
            mock.patch.object(client.vram_budget, "auto_detect_vram_budget"),
            mock.patch.object(client.vram_budget, "apply_vram_override"),
            mock.patch.object(client.vram_budget, "install_hard_vram_cap"),
        ):
            client.backend_setup._do_backend_setup("cpu", None, lambda *a: None)
        self.assertEqual(self.calls, ["default"])
        self.assertFalse(client.rocm_blas._ROCM_BLAS_APPLIED)


class InstallerRocmIndexTests(unittest.TestCase):
    """The installer must not pin a ROCm 7.2 box to the rocm7.0 wheel index."""

    def setUp(self):
        try:
            import installer
        except Exception as exc:  # pragma: no cover - installer is stdlib-only
            self.skipTest(f"installer unavailable: {exc}")
        self.installer = installer

    def test_rocm7_minors_map_to_their_index(self):
        idx = self.installer._rocm_torch_index
        self.assertTrue(idx("7.2.53211").endswith("/rocm7.2"))
        self.assertTrue(idx("7.1.52801").endswith("/rocm7.1"))
        self.assertTrue(idx("7.0.51831").endswith("/rocm7.0"))

    def test_newer_than_published_clamps_to_newest(self):
        self.assertTrue(self.installer._rocm_torch_index("7.9.1234").endswith("/rocm7.2"))

    def test_rocm6_minors_keep_the_old_mapping(self):
        idx = self.installer._rocm_torch_index
        self.assertTrue(idx("6.4.1").endswith("/rocm6.3"))
        self.assertTrue(idx("6.3.0").endswith("/rocm6.3"))
        self.assertTrue(idx("6.2.4").endswith("/rocm6.2"))
        self.assertTrue(idx("6.1.0").endswith("/rocm6.1"))
        self.assertTrue(idx("5.7.1").endswith("/rocm5.7"))

    def test_unknown_version_uses_the_conservative_index(self):
        self.assertTrue(self.installer._rocm_torch_index("").endswith("/rocm6.1"))
        self.assertTrue(self.installer._rocm_torch_index("garbage").endswith("/rocm6.1"))


if __name__ == "__main__":
    unittest.main()
