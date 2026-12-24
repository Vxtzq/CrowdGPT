"""No pip, GPU, external services or real virtual environment needed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from crowdgpt.client.core import gpu_extras as gpu


class SelectionTest(unittest.TestCase):
    def plan(self, system="win32", version="2.14.1+cu130", hip=False, cards=(12,),
             missing=("triton", "fla", "einops"), triton=None):
        return [r.split("==")[0] for r in gpu._requirements(system, version, hip, cards, missing, triton)]

    def test_selects_only_missing_wheels(self):
        self.assertEqual(self.plan(), ["triton-windows", "fla-core", "einops"])
        self.assertEqual(self.plan(system="linux"), ["triton", "fla-core", "einops"])
        self.assertEqual(self.plan(missing=["triton"]), ["triton-windows"])
        self.assertEqual(self.plan(triton="3.7.1", missing=["fla"]), ["fla-core"])
        self.assertEqual(self.plan(triton="3.8.0", missing=[]), [])

    def test_no_triton_replacement_on_unsupported_setups(self):
        for kwargs in (dict(version="2.14.1+cu128"), dict(system="darwin"), dict(cards=[]),
                       dict(cards=[7]), dict(hip=True, cards=[], system="linux"),
                       dict(triton="3.7.0", missing=["fla"]), dict(triton="3.2.0", cards=[8], missing=["fla"])):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(self.plan(**kwargs), [])

    def test_existing_rocm_compiler_is_preserved(self):
        case = dict(system="linux", version="2.9.1+rocm7.2", hip=True, cards=[], missing=["fla"], triton="3.5.1")
        with mock.patch.dict(os.environ, CROWDGPT_ROCM_AUTOUPDATE="1"):
            self.assertEqual(self.plan(**case), ["fla-core"])
        with mock.patch.dict(os.environ, CROWDGPT_ROCM_AUTOUPDATE="0"):
            self.assertEqual(self.plan(**case), [])

    def test_rocm_pin_is_specific_to_torch_29_triton_35(self):
        with mock.patch.dict(os.environ, CROWDGPT_ROCM_AUTOUPDATE="1"):
            version = "2.9.1+rocm7.2.3.gitebc02d69"
            args = ("linux", version, True, [], ["fla"], "3.5.1+rocm7.2.3")
            self.assertEqual(gpu._requirements(*args), [gpu._WHEELS["fla_rocm29"]])
            self.assertEqual(gpu._requirements(*args[:-1], "3.8.0"), [gpu._WHEELS["fla"]])
            self.assertEqual(gpu._requirements("linux", "2.9.1+cu128", False, [8], ["fla"], "3.5.1"),
                             [gpu._WHEELS["fla"]])
            self.assertEqual(gpu._requirements("linux", "2.6.0", True, [], ["fla"], "3.5.1"), [])


class ManagedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.venv = self.base / ".venv"
        self.venv.mkdir()
        self.marker = self.base / ".installed-version"
        self.marker.write_text("version: 4.48\nmode:   full\n")
        for p in (mock.patch.object(sys, "prefix", str(self.venv)),
                  mock.patch.object(sys, "platform", "linux"),
                  mock.patch.object(gpu.platform, "machine", return_value="x86_64"),
                  mock.patch.object(gpu.importlib.metadata, "version", return_value="2.14.1+cu130"),
                  mock.patch.dict(os.environ, CROWDGPT_AUTO_FLA="1", CROWD_V1_7_DISABLE_FLA="0",
                                  PIP_NO_INDEX="0", PIP_INDEX_URL="", PIP_EXTRA_INDEX_URL="")):
            p.start()
            self.addCleanup(p.stop)

    def test_only_installer_managed_torch_environments(self):
        self.assertEqual(gpu._target(self.base).parent, self.venv)
        for key, value in (("CROWDGPT_AUTO_FLA", "0"), ("CROWD_V1_7_DISABLE_FLA", "true")):
            with mock.patch.dict(os.environ, {key: value}):
                self.assertIsNone(gpu._target(self.base))
        with mock.patch.object(sys, "prefix", sys.base_prefix):
            self.assertIsNone(gpu._target(self.base))
        with mock.patch.object(sys, "prefix", str(self.base / "other")):
            self.assertIsNone(gpu._target(self.base))
        self.marker.write_text("mode: flash\n")
        self.assertIsNone(gpu._target(self.base))
        self.marker.write_text("mode: everything\n")
        self.assertIsNotNone(gpu._target(self.base))
        self.marker.unlink()
        self.assertIsNone(gpu._target(self.base))

    def test_preinstalled_or_no_gpu_never_invokes_pip(self):
        with mock.patch.object(gpu, "_run") as run, mock.patch.object(gpu.importlib.util, "find_spec") as find:
            gpu.provision(self.base, self.fail, self.fail)
            run.assert_not_called()
            find.return_value = None
            run.return_value.stdout = b""
            gpu.provision(self.base, self.fail, self.fail)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0][0], "-c")

    def test_offline_and_private_index_settings_skip_the_download(self):
        for key, value in (("PIP_NO_INDEX", "1"), ("PIP_INDEX_URL", "https://example.test/simple"),
                           ("PIP_EXTRA_INDEX_URL", "https://example.test/simple")):
            with mock.patch.dict(os.environ, {key: value}), mock.patch.object(gpu, "_run") as run:
                gpu.provision(self.base, self.fail, self.fail)
                run.assert_not_called()

    def test_startup_backoff_covers_failure_interrupt_and_same_process_handoff(self):
        with mock.patch.object(gpu.importlib.util, "find_spec", return_value=None), \
                mock.patch.object(gpu, "_run", side_effect=subprocess.TimeoutExpired("probe", 30)) as run:
            with self.assertRaises(subprocess.TimeoutExpired):
                gpu.provision(self.base, self.fail, self.fail)
            gpu.provision(self.base, self.fail, self.fail, startup=True)
            gpu.provision(self.base, self.fail, self.fail)
            self.assertEqual(run.call_count, 1)
            stamp = gpu._target(self.base).with_suffix(".attempt")
            now = float(stamp.read_bytes())
            with mock.patch.object(gpu.time, "time", return_value=now + 3600):
                gpu.provision(self.base, self.fail, self.fail, startup=True)
            self.assertEqual(run.call_count, 1)
            with mock.patch.object(gpu.time, "time", return_value=now + 86401), self.assertRaises(subprocess.TimeoutExpired):
                gpu.provision(self.base, self.fail, self.fail, startup=True)
            self.assertEqual(run.call_count, 2)

    def test_only_one_start_claims_a_new_target(self):
        from concurrent.futures import ThreadPoolExecutor
        target = gpu._target(self.base)
        with ThreadPoolExecutor(4) as executor:
            results = list(executor.map(lambda _: gpu._claim_attempt(target, True), range(12)))
            self.assertEqual(sum(results), 1)
            target.with_suffix(".attempt").write_bytes(b"0")
            repeated = list(executor.map(lambda _: gpu._claim_attempt(target, True), range(12)))
            self.assertEqual(sum(repeated), 1)

    def test_startup_gives_a_reason_for_unsupported_wheels_without_installing(self):
        say = mock.Mock()
        with mock.patch.object(gpu.importlib.util, "find_spec", return_value=None), \
                mock.patch.object(gpu, "_run") as run:
            run.return_value.stdout = b'["2.14.1+cu130",false,[12],["fla"],"3.5.0"]'
            gpu.provision(self.base, self.fail, say, startup=True)
            run.assert_called_once()
            self.assertIn("no compatible", say.call_args.args[0])

    def test_pip_has_no_inherited_extra_requirements(self):
        with mock.patch.dict(os.environ, PIP_REQUIREMENT="elsewhere.txt"), mock.patch.object(
                subprocess, "run") as run:
            gpu._run(["-m", "pip", "--version"], 5)
        args, kwargs = run.call_args
        self.assertEqual(args[0][:3], [sys.executable, "-I", "-B"])
        self.assertEqual(kwargs["env"]["PIP_CONFIG_FILE"], os.devnull)
        self.assertNotIn("PIP_REQUIREMENT", kwargs["env"])
        self.assertEqual(kwargs["timeout"], 5)

    def test_only_activate_after_probe_and_only_once(self):
        target = gpu._target(self.base)
        commands = []
        def run(args, timeout):
            commands.append(args)
            self.assertFalse(target.exists())
            if args[0] == "-m":
                self.assertEqual(args[1], "pip")
                for flag in ("--no-deps", "--only-binary=:all:", "--require-hashes", "--no-input"):
                    self.assertIn(flag, args)
                lines = Path(args[args.index("-r")+1]).read_text().splitlines()
                self.assertEqual(lines, [gpu._WHEELS["fla"]])
                Path(args[args.index("--target")+1]).mkdir()
            elif len(args) == 2:
                response = json.dumps(["2.14.1+cu130", False, [8], ["fla"], "3.8.0"]).encode()
                return subprocess.CompletedProcess(args, 0, stdout=response)
            else:
                self.assertIn("chunk_gated_delta_rule", args[1])
                self.assertTrue(Path(args[-1]).is_dir())
        progress = mock.Mock()
        with mock.patch.object(gpu, "_run", side_effect=run), mock.patch.object(gpu.importlib.util, "find_spec", return_value=None):
            gpu.provision(self.base, progress, mock.Mock())
            gpu.provision(self.base, progress, mock.Mock())
        self.assertEqual(len(commands), 3)
        progress.assert_called_once_with("accelerators")
        with mock.patch.object(sys, "path", list(sys.path)):
            gpu.activate(self.base)
            gpu.activate(self.base)
            self.assertEqual(sys.path[-1], str(target))
            self.assertEqual(sys.path.count(str(target)), 1)
        with mock.patch.object(gpu.importlib.metadata, "version", return_value="different"):
            self.assertNotEqual(gpu._target(self.base), target)

    def test_failure_leaves_no_partial_install(self):
        target = gpu._target(self.base)
        for attempts in ([subprocess.TimeoutExpired("pip", 180)], [None, subprocess.CalledProcessError(1, "import")]):
            with self.subTest(failure=attempts[-1]), mock.patch.object(gpu, "_run", side_effect=attempts):
                with self.assertRaises(type(attempts[-1])):
                    gpu._stage(target, [gpu._WHEELS["fla"]])
                self.assertEqual(list(self.venv.iterdir()), [])
                gpu.activate(self.base)
                self.assertNotIn(str(target), sys.path)
