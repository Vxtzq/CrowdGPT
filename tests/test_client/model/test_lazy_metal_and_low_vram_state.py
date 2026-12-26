"""Regression tests for lazy MLX Metal source loading, Steel GEMM deduplication, and device_state.low_vram_device.

Standard library only (uses support.stub_client, so it runs without torch or Apple MPS).

    python -m unittest tests.test_client.model.test_lazy_metal_and_low_vram_state -v
"""
import ast
import os
import shutil
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from support import stub_client  # noqa: E402
from support.client_files import CLIENT_PACKAGE, REPO, private_package  # noqa: E402

client = stub_client.client
deltanet_metal = client.crowd_v17.deltanet_metal

MLX_SOURCE_MOD = "crowdgpt.client.model.mlx_metal_source"
GIB = 1024 ** 3


class _ForbidImportFinder:
    """sys.meta_path finder that fails immediately if ``target`` is imported."""

    def __init__(self, target):
        self.target = target
        self.attempts = []

    def find_spec(self, fullname, path, target=None):
        if fullname == self.target:
            self.attempts.append(fullname)
            raise AssertionError(f"Unexpected eager import of {fullname}")
        return None


class LazyMlxMetalSourceTest(unittest.TestCase):
    def test_client_startup_does_not_import_mlx_metal_source(self):
        finder = _ForbidImportFinder(MLX_SOURCE_MOD)
        saved = sys.modules.pop(MLX_SOURCE_MOD, None)
        sys.meta_path.insert(0, finder)
        tmp = None
        try:
            loaded, tmp = stub_client._load_client()
            self.assertIsNotNone(loaded.kernels)
            self.assertIsNotNone(loaded.crowd_v17.deltanet_metal)
            self.assertEqual(finder.attempts, [])
            self.assertNotIn(MLX_SOURCE_MOD, sys.modules)
        finally:
            sys.meta_path.remove(finder)
            if saved is not None:
                sys.modules[MLX_SOURCE_MOD] = saved
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)

    def test_fresh_interpreter_importing_kernels_and_deltanet_metal_skips_mlx_source(self):
        code = (
            "import sys\n"
            "try:\n"
            "    import torch\n"
            "except ModuleNotFoundError:\n"
            "    from support import stub_client\n"
            "    stub_client._install_stubs()\n"
            "from crowdgpt.client.model import kernels, deltanet_metal\n"
            "assert 'crowdgpt.client.model.mlx_metal_source' not in sys.modules, "
            "'mlx_metal_source was imported eagerly'\n"
            "assert deltanet_metal.kernels is kernels\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join((str(REPO / "tests"), str(REPO)))
        env["HIP_VISIBLE_DEVICES"] = ""
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")

    def test_mlx_metal_source_loads_only_on_compile_miss_and_not_on_cache_hit(self):
        compiled = []
        fake_lib = mock.MagicMock(name="metal_lib")

        def fake_compile(src):
            compiled.append(src)
            return fake_lib

        with private_package(), \
             mock.patch.dict(client.kernels._MX_LIBS, {}, clear=True), \
             mock.patch.object(client.kernels.torch, "mps", types.SimpleNamespace(compile_shader=fake_compile)):
            added_repo = str(REPO) not in sys.path
            if added_repo:
                sys.path.insert(0, str(REPO))
            try:
                self.assertNotIn(MLX_SOURCE_MOD, sys.modules)

                args = (object(), object(), object(), 64, 64, 96, False, True, 96, 96, (16,), (6144,), (6144,))
                client.kernels._mx_gemm(*args, tiles=(64, 64, 16, 2, 2))
                self.assertEqual(len(compiled), 1)
                self.assertIn(MLX_SOURCE_MOD, sys.modules)

                # Second call with identical key hits _MX_LIBS without calling _mlx_sources or re-importing.
                sys.modules.pop(MLX_SOURCE_MOD, None)
                if "crowdgpt.client.model" in sys.modules and hasattr(sys.modules["crowdgpt.client.model"], "mlx_metal_source"):
                    delattr(sys.modules["crowdgpt.client.model"], "mlx_metal_source")
                finder = _ForbidImportFinder(MLX_SOURCE_MOD)
                sys.meta_path.insert(0, finder)
                try:
                    client.kernels._mx_gemm(*args, tiles=(64, 64, 16, 2, 2))
                finally:
                    sys.meta_path.remove(finder)
                self.assertEqual(len(compiled), 1)
                self.assertEqual(finder.attempts, [])
                self.assertNotIn(MLX_SOURCE_MOD, sys.modules)

                # _mx_forward also loads lazily on miss and skips import on hit.
                class _FakeTensor:
                    def __init__(self, shape, strides):
                        self.shape = shape
                        self._strides = strides
                    def stride(self):
                        return self._strides
                    def new_empty(self, *shape):
                        return _FakeTensor(shape, (1,) * len(shape))

                q = _FakeTensor((1, 4, 32, 96), (4 * 32 * 96, 32 * 96, 96, 1))
                k = _FakeTensor((1, 2, 32, 96), (2 * 32 * 96, 32 * 96, 96, 1))
                v = _FakeTensor((1, 2, 32, 96), (2 * 32 * 96, 32 * 96, 96, 1))
                with mock.patch.object(client.kernels, "_fm_ready", side_effect=lambda t: t):
                    client.kernels._mx_forward(q, k, v)
                    self.assertEqual(len(compiled), 2)
                    self.assertIn(MLX_SOURCE_MOD, sys.modules)

                    sys.modules.pop(MLX_SOURCE_MOD, None)
                    if "crowdgpt.client.model" in sys.modules and hasattr(sys.modules["crowdgpt.client.model"], "mlx_metal_source"):
                        delattr(sys.modules["crowdgpt.client.model"], "mlx_metal_source")
                    client.kernels._mx_forward(q, k, v)
                    self.assertEqual(len(compiled), 2)
                    self.assertNotIn(MLX_SOURCE_MOD, sys.modules)

                # _mx_vjp_lib also loads lazily on miss and skips import on hit.
                vjp1 = client.kernels._mx_vjp_lib()
                self.assertIs(vjp1, fake_lib)
                self.assertEqual(len(compiled), 3)
                self.assertIn(MLX_SOURCE_MOD, sys.modules)

                sys.modules.pop(MLX_SOURCE_MOD, None)
                if "crowdgpt.client.model" in sys.modules and hasattr(sys.modules["crowdgpt.client.model"], "mlx_metal_source"):
                    delattr(sys.modules["crowdgpt.client.model"], "mlx_metal_source")
                vjp2 = client.kernels._mx_vjp_lib()
                self.assertIs(vjp2, fake_lib)
                self.assertEqual(len(compiled), 3)
                self.assertNotIn(MLX_SOURCE_MOD, sys.modules)
            finally:
                if added_repo and str(REPO) in sys.path:
                    sys.path.remove(str(REPO))


class DeduplicatedSteelGemmTest(unittest.TestCase):
    def setUp(self):
        self.assertIs(deltanet_metal.kernels, client.kernels)
        self.assertFalse(hasattr(deltanet_metal, "_STEEL_LIBS"))

    def _run_and_capture(self, fn):
        compiled = []
        launches = []

        def fake_compile(src):
            compiled.append(src)
            lib = types.SimpleNamespace()

            def mx_gemm(a, b, out, *, threads, group_size):
                launches.append((a, b, out, threads, group_size))

            lib.mx_gemm = mx_gemm
            return lib

        with private_package(), \
             mock.patch.dict(client.kernels._MX_LIBS, {}, clear=True), \
             mock.patch.object(client.kernels.torch, "mps", types.SimpleNamespace(compile_shader=fake_compile)):
            added_repo = str(REPO) not in sys.path
            if added_repo:
                sys.path.insert(0, str(REPO))
            try:
                fn()
            finally:
                if added_repo and str(REPO) in sys.path:
                    sys.path.remove(str(REPO))
        return compiled, launches

    def test_steel_bmm_and_mx_gemm_emit_identical_metal_source_and_launch_params(self):
        cases = (
            # (M, N, K, ta, tb, lda, ldb, tiles, bhn, astr, bstr, add_out)
            (64, 64, 96, False, True, 96, 96, (64, 64, 16, 2, 2), 16, 6144, 6144, False),
            (64, 96, 64, False, False, 64, 96, (64, 32, 16, 2, 2), 16, 4096, 6144, False),
            (64, 96, 64, False, False, 64, 96, (64, 32, 16, 2, 2), 16, 4096, 6144, True),
            (96, 96, 64, True, False, 96, 96, (32, 32, 16, 2, 2), 16, 6144, 6144, False),
        )
        a, b, out = object(), object(), object()

        for case in cases:
            M, N, K, ta, tb, lda, ldb, tiles, bhn, astr, bstr, add_out = case
            bm, bn, bk, wm, wn = tiles
            tn, tm = -(-N // bn), -(-M // bm)
            db = M * N

            with self.subTest(case=case):
                # Two back-to-back calls to _steel_bmm verify compile-once + cache reuse.
                steel_src, steel_launches = self._run_and_capture(lambda: (
                    deltanet_metal._steel_bmm(a, b, out, M, N, K, ta, tb, lda, ldb, tiles, bhn, astr, bstr, add_out=add_out),
                    deltanet_metal._steel_bmm(a, b, out, M, N, K, ta, tb, lda, ldb, tiles, bhn, astr, bstr, add_out=add_out),
                ))
                self.assertEqual(len(steel_src), 1)
                self.assertEqual(len(steel_launches), 2)
                self.assertEqual(steel_launches[0], steel_launches[1])
                self.assertEqual(steel_launches[0][3], (tn * 32, tm * wn, bhn * wm))
                self.assertEqual(steel_launches[0][4], (32, wn, wm))

                # Direct kernels._mx_gemm produces the exact same source and launch parameters.
                gemm_src, gemm_launches = self._run_and_capture(lambda: client.kernels._mx_gemm(
                    a, b, out, M, N, K, ta, tb, lda, ldb,
                    (bhn,), (astr,), (bstr,), add_out=add_out, tiles=tiles,
                ))
                self.assertEqual(len(gemm_src), 1)
                self.assertEqual(steel_src[0], gemm_src[0])
                self.assertEqual(steel_launches[0], gemm_launches[0])

                # Check key substituted Metal constants and zero leftover placeholders.
                src = steel_src[0]
                for placeholder in (
                    "MLXG_PRELUDE", "MLXG_HAS_BATCH", "MLXG_USE_OUT_SOURCE",
                    "MLXG_DO_AXPBY", "MLXG_ALIGN_M", "MLXG_ALIGN_N", "MLXG_ALIGN_K",
                ):
                    self.assertNotIn(placeholder, src)
                self.assertIn("constant constexpr bool has_batch = false;", src)
                self.assertIn(f"constant constexpr bool use_out_source = {'true' if add_out else 'false'};", src)
                self.assertIn(
                    f"constant constexpr mlx::steel::GEMMParams MLXG_PARAMS = "
                    f"{{{M}, {N}, {K}, {lda}, {ldb}, {N}, {tn}, {tm}, {astr}, {bstr}, {db}, 0, {K // bk}, 1}};",
                    src,
                )
                self.assertIn(f"constant int MLXG_BSHAPE[] = {{{bhn}}};", src)
                self.assertIn(f"constant int64_t MLXG_BSTRIDES[] = {{{astr}, {bstr}}};", src)
                self.assertIn(f"const device T* C = {'D' if add_out else 'nullptr'};", src)
                inst = f"gemm<float, {bm}, {bn}, {bk}, {wm}, {wn}, {'true' if ta else 'false'}, {'true' if tb else 'false'}, float>"
                self.assertIn(f'template [[host_name("mx_gemm")]] [[kernel]] decltype({inst}) {inst};', src)

    def test_mx_gemm_default_tiles_follow_mx_gemm_tiles(self):
        a, b, out = object(), object(), object()
        for N, expected in ((96, client.kernels._MX_G_NARROW), (64, client.kernels._MX_G)):
            bm, bn, bk, wm, wn = expected
            compiled, _ = self._run_and_capture(lambda N=N: client.kernels._mx_gemm(
                a, b, out, 64, N, 64, False, False, 64, N, (2, 4), (4096 * 4, 4096), (64 * N, 0),
            ))
            self.assertEqual(len(compiled), 1)
            self.assertIn(f"gemm<float, {bm}, {bn}, {bk}, {wm}, {wn}, false, false, float>", compiled[0])


class LowVramDeviceStateTest(unittest.TestCase):
    def test_device_modules_do_not_import_kernels(self):
        for rel in ("device/autopause.py", "device/low_vram.py", "device/backend_setup.py"):
            path = CLIENT_PACKAGE / rel
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    names = {a.name for a in node.names}
                    self.assertFalse(
                        mod == "crowdgpt.client.model.kernels"
                        or (mod == "crowdgpt.client.model" and "kernels" in names),
                        f"{rel} must not import crowdgpt.client.model.kernels",
                    )
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(
                            alias.name, "crowdgpt.client.model.kernels",
                            f"{rel} must not import crowdgpt.client.model.kernels",
                        )

    def test_no_production_module_references_mx250_attn_device(self):
        self.assertFalse(hasattr(client.kernels, "_MX250_ATTN_DEVICE"))
        self.assertTrue(hasattr(client.device_state, "low_vram_device"))
        self.assertIsNone(client.device_state.low_vram_device)

        files = [REPO / "client.py"] + sorted((REPO / "crowdgpt").rglob("*.py"))
        hits = []
        for path in files:
            text = path.read_text(encoding="utf-8")
            if "_MX250_ATTN_DEVICE" in text:
                hits.append(str(path.relative_to(REPO)))
        self.assertEqual(hits, [], f"Stale _MX250_ATTN_DEVICE references found: {hits}")

    def test_low_vram_device_toggles_fallback_and_kernel_selection(self):
        dev = types.SimpleNamespace(type="cuda", index=0)
        props = types.SimpleNamespace(total_memory=int(2.0 * GIB))
        clean_env = {k: v for k, v in os.environ.items() if k not in ("CROWDGPT_LOW_VRAM", "CROWDGPT_MX250_ATTN64")}
        client.kernel_select._reset_attention_choice()
        self.addCleanup(client.kernel_select._reset_attention_choice)

        with mock.patch.dict(os.environ, clean_env, clear=True), \
             mock.patch.object(client.device_state, "train_backend", "CUDA"), \
             mock.patch.object(client.device_state, "train_device", dev), \
             mock.patch.object(client.torch.cuda, "get_device_properties", return_value=props, create=True), \
             mock.patch.object(client.accel, "_is_directml_device", return_value=False), \
             mock.patch.object(client.kernel_select.torch, "version", types.SimpleNamespace(hip=None)):
            with mock.patch.object(client.device_state, "low_vram_device", None):
                self.assertTrue(client.low_vram._low_vram_fallback_ok())
                self.assertEqual(client.kernel_select._attention_kernel(dev), "sdpa")
            client.kernel_select._reset_attention_choice()
            with mock.patch.object(client.device_state, "low_vram_device", dev):
                self.assertFalse(client.low_vram._low_vram_fallback_ok())
                self.assertEqual(client.kernel_select._attention_kernel(dev), "mx250")


if __name__ == "__main__":
    unittest.main()
