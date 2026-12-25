"""Installer Flash/Full chooser, translations, Burn install, and DirectML removal."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import installer


class RenderHtmlTest(unittest.TestCase):
    def test_chooser_and_translations_are_rendered(self):
        html = installer._render_installer_html("data:image/svg+xml;base64,eA==", "", "fr")
        self.assertIn("Bienvenue dans l'assistant d'installation CrowdGPT", html)
        self.assertIn("C'est quoi ?", html)
        self.assertIn("Copier l'erreur", html)
        self.assertIn("copy_to_clipboard(payload)", html)
        self.assertIn('id="existing-screen"', html)
        self.assertIn('id="mode-screen"', html)
        self.assertIn('id="btn-repair"', html)
        self.assertIn('id="btn-reinstall"', html)
        self.assertIn('id="btn-uninstall"', html)
        self.assertIn("get_install_state", html)
        self.assertIn("mode-screen').classList.add('hidden')", html)
        self.assertIn('id="footer-mode"', html)
        self.assertIn('id="footer-progress"', html)
        self.assertIn('id="footer-result"', html)
        self.assertIn('id="flash-unavailable"', html)
        self.assertIn('id="full-unavailable"', html)
        self.assertIn('id="btn-everything"', html)
        self.assertIn("STEPS_EVERYTHING", html)
        self.assertIn('["burn", "step_burn"], ["reqs", "step_reqs"]', html)
        self.assertIn("window.pywebview.api.launch_client()", html)
        self.assertNotIn("window.pywebview.api.launch_burn()", html)
        self.assertIn("flashAvailable", html)
        self.assertIn("fullAvailable", html)
        self.assertIn('id="choose-flash"', html)
        self.assertIn('id="choose-full"', html)
        self.assertIn("Flash", html)
        self.assertIn("Full", html)
        self.assertNotIn("DirectML", html)
        self.assertNotIn("torch-directml", html)
        self.assertNotIn("window.pywebview.api.start_install();", html)
        self.assertIn("window.pywebview.api.start_install(state.mode, LANG, state.seneca);", html)

    def test_language_names_are_injected(self):
        html = installer._render_installer_html("", "", "ja")
        self.assertIn("日本語", html)
        self.assertIn("Deutsch", html)


class SenecaInstallerTest(unittest.TestCase):
    def test_only_visible_choice_can_enable_preload(self):
        for supported in (True, False):
            with mock.patch.object(installer, "_seneca_supported", return_value=supported):
                html = installer._render_installer_html("", "", "en")
                self.assertIn('id="install-seneca" checked', html)
                self.assertEqual('class="seneca-option hidden"' in html, not supported)
                self.assertIn("seneca.checked && seneca.getClientRects().length > 0", html)
                for headless in (True, False):
                    api = installer.InstallerAPI(".", None, False, False, headless)
                    with mock.patch.object(installer.threading, "Thread"):
                        api.start_install("full", "en", True)
                        self.assertEqual(api._install_seneca, supported and not headless)
                        api.start_install("flash", "en", "true")
                        self.assertFalse(api._install_seneca)
                        api.start_install("everything", "en")
                        self.assertFalse(api._install_seneca)

    def test_cache_failure_is_optional_but_cancel_is_respected(self):
        api = installer.InstallerAPI(".", None, False, False, False)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        api.installed_app_dir = Path(temp.name)
        api.installed_venv_py = Path("python")
        api.subtitle = mock.Mock()
        api.log = mock.Mock()
        api.run = mock.Mock(side_effect=RuntimeError("offline"))
        runner = api.installed_app_dir / "crowdgpt" / "client" / "app" / "lab_preload.py"
        runner.parent.mkdir(parents=True)
        runner.touch()
        api._cache_seneca()
        api.run.assert_not_called()
        runner.with_name("lab_runner.py").touch()
        api._cache_seneca()
        api.run.assert_called_once_with(["python", "-I", "-B", str(runner), "--cache-only"])
        self.assertIn("retry", api.log.call_args.args[0])
        api.cancelled = True
        with self.assertRaises(RuntimeError):
            api._cache_seneca()

    def test_preload_uses_runner_cache_and_cleans_scratch(self):
        from crowdgpt.client.app import lab_preload

        with tempfile.TemporaryDirectory() as work, mock.patch.object(Path, "home", return_value=Path(work)):
            cache = Path(work) / ".cache" / "crowdgpt-lab"

            def package(folder, destination, check):
                self.assertEqual(destination, cache)
                self.assertEqual(folder.parent, cache)
                check()
                (folder / "start.py").write_text("raise AssertionError")
                (destination / "pinned.zip").touch()

            lab_preload.preload(package)
            self.assertEqual(list(cache.iterdir()), [cache / "pinned.zip"])


class TranslationsTest(unittest.TestCase):
    def test_every_language_has_required_keys_and_no_em_dash(self):
        required = {
            "heading", "welcome", "seneca_title", "seneca_hint", "flash_title", "flash_desc", "full_title", "full_desc",
            "unavailable_device", "install_everything", "not_recommended",
            "mode_everything", "everything_short", "launch_burn",
            "copy_error", "copied", "existing_title", "existing_body",
            "repair", "repair_mode", "repair_hint", "reinstall", "reinstall_hint", "back",
            "uninstall", "step_uninstall", "sub_uninstall",
            "uninstalled_title", "uninstalled_body", "uninstall_failed_title",
            "what_button", "what_title", "what_body", "step_burn", "step_torch",
            "ready_body", "failed_title", "mode_flash", "mode_full",
        }
        for code, table in installer.INSTALLER_I18N.items():
            self.assertTrue(required.issubset(table), code)
            for key, value in table.items():
                self.assertNotIn("\u2014", value, f"{code}/{key}")
            self.assertTrue("1 GB" in table["what_body"] or "1 Go" in table["what_body"], code)
            self.assertTrue("6 GB" in table["what_body"] or "6 Go" in table["what_body"], code)

    def test_language_detection_and_formatting(self):
        with mock.patch.dict(os.environ, {"LANG": "fr_FR.UTF-8"}, clear=False):
            self.assertEqual(installer._detect_installer_lang(), "fr")
        with mock.patch.dict(os.environ, {"LANG": "xx_YY"}, clear=False):
            self.assertEqual(installer._detect_installer_lang(), "en")
        text = installer._tr("fr", "detail_torch", ver="2.9.1")
        self.assertIn("2.9.1", text)


class BurnModeTest(unittest.TestCase):
    def test_burn_asset_names(self):
        api = object.__new__(installer.InstallerAPI)
        api.os_name, api.arch = "Linux", "x86_64"
        self.assertEqual(api._burn_asset_name(), "crowdgpt-burn-linux-x86_64")
        api.os_name, api.arch = "Darwin", "arm64"
        self.assertEqual(api._burn_asset_name(), "crowdgpt-burn-macos-aarch64")
        api.os_name, api.arch = "Windows", "amd64"
        self.assertEqual(api._burn_asset_name(), "crowdgpt-burn-windows-x86_64.exe")

    def test_burn_download_url_uses_rolling_release_tag(self):
        api = object.__new__(installer.InstallerAPI)
        api.os_name, api.arch = "Linux", "x86_64"
        urls = api._burn_download_urls()
        self.assertEqual(urls, [
            "https://github.com/Vxtzq/CrowdGPT/releases/download/burn-latest/crowdgpt-burn-linux-x86_64"
        ])

    def test_install_burn_copies_local_binary_and_installs_minimal_deps(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "local-burn"
            src.write_bytes(b"x" * 1_100_000)
            app = root / "app"
            repo = root / "repo"
            app.mkdir()
            repo.mkdir()
            api = object.__new__(installer.InstallerAPI)
            api.os_name, api.arch = "Linux", "x86_64"
            api.repo_dir = repo
            api.installed_app_dir = app
            api.installed_venv_py = Path("/venv/bin/python")
            api.headless = True
            api.burn_bin = None
            api.log = lambda *a, **k: None
            calls = []
            api.run = lambda cmd, **kw: calls.append(cmd) or 0
            with mock.patch.dict(os.environ, {"CROWDGPT_BURN_BIN": str(src)}, clear=False), \
                 mock.patch.object(installer, "run_capture", return_value=(0, "help")):
                api.install_burn()
            dst = app / "crowdgpt-burn"
            self.assertTrue(dst.is_file())
            self.assertTrue(os.access(dst, os.X_OK))
            self.assertEqual(api.burn_bin, dst)
            self.assertEqual(len(calls), 1)
            self.assertIn("requests", calls[0])
            self.assertIn("tokenizers", calls[0])
            self.assertIn("huggingface_hub", calls[0])
            self.assertNotIn("torch", calls[0])

    def test_install_burn_reuses_installed_binary(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            app = root / "app"
            repo = root / "repo"
            app.mkdir()
            repo.mkdir()
            dst = app / "crowdgpt-burn"
            dst.write_bytes(b"x" * 1_100_000)
            logs = []
            api = object.__new__(installer.InstallerAPI)
            api.os_name, api.arch = "Linux", "x86_64"
            api.repo_dir = repo
            api.installed_app_dir = app
            api.installed_venv_py = Path("/venv/bin/python")
            api.headless = True
            api.burn_bin = None
            api.log = lambda msg, *a, **k: logs.append(msg)
            calls = []
            api.run = lambda cmd, **kw: calls.append(cmd) or 0
            with mock.patch.dict(os.environ, {"CROWDGPT_BURN_BIN": ""}, clear=False), \
                 mock.patch.object(installer, "_download_to_file",
                                   side_effect=AssertionError("must not download")), \
                 mock.patch.object(installer, "run_capture", return_value=(0, "help")):
                api.install_burn()
            self.assertTrue(dst.is_file())
            self.assertEqual(api.burn_bin, dst)
            self.assertTrue(any("Reusing installed Burn trainer" in m for m in logs))
            self.assertEqual(len(calls), 1)

    def _burn_pip_calls(self, mode, os_name="Linux", arch="x86_64", nvidia=True, rc=0):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "local-burn"
            src.write_bytes(b"x" * 1_100_000)
            (root / "app").mkdir()
            api = object.__new__(installer.InstallerAPI)
            api.mode, api.os_name, api.arch = mode, os_name, arch
            api.repo_dir = root
            api.installed_app_dir = root / "app"
            api.installed_venv_py = Path("/venv/bin/python")
            api.headless = True
            api.burn_bin = None
            logs = []
            api.log = lambda msg, *a, **k: logs.append((msg, a))
            calls = []
            api.run = lambda cmd, **kw: calls.append(cmd) or (0 if len(calls) == 1 else rc)
            with mock.patch.dict(os.environ, {"CROWDGPT_BURN_BIN": str(src)}, clear=False), \
                 mock.patch.object(installer, "which", side_effect=lambda n: "/usr/bin/nvidia-smi" if nvidia and n == "nvidia-smi" else None), \
                 mock.patch.object(installer, "run_capture", return_value=(0, "help")):
                api.install_burn()
            return calls, logs

    def test_flash_on_linux_nvidia_adds_the_cuda_libraries_of_crowdgpt_rs(self):
        calls, _ = self._burn_pip_calls("flash")
        self.assertEqual(len(calls), 2)
        self.assertIn("nvidia-cuda-nvrtc-cu12", calls[1])
        self.assertIn("nvidia-cublas-cu12", calls[1])

    def test_the_cuda_libraries_only_go_where_crowdgpt_rs_runs_on_them(self):
        for kw in ({"mode": "everything"}, {"mode": "flash", "nvidia": False},
                   {"mode": "flash", "os_name": "Darwin", "arch": "arm64"}, {"mode": "flash", "os_name": "Windows"}):
            with self.subTest(**kw):
                calls, _ = self._burn_pip_calls(**kw)
                self.assertEqual(len(calls), 1)

    def test_a_failed_cuda_library_install_warns_and_keeps_burn(self):
        calls, logs = self._burn_pip_calls("flash", rc=1)
        self.assertEqual(len(calls), 2)
        self.assertTrue(any("Burn" in msg and "warn" in a for msg, a in logs), logs)

    def test_flash_entry_is_normal_client(self):
        with tempfile.TemporaryDirectory() as d:
            app = Path(d)
            (app / "client.py").write_text("print('ok')\n")
            stub = app / "crowdgpt" / "client" / "core" / "torch_stub.py"
            stub.parent.mkdir(parents=True)
            stub.write_text("ACTIVE = False\n")
            (app / "burn_gui.py").write_text("print('old')\n")
            api = object.__new__(installer.InstallerAPI)
            api.mode = "flash"
            api.installed_app_dir = app
            self.assertEqual(api._entry_script().name, "client.py")

    def test_flash_entry_falls_back_to_burn_gui_for_old_release(self):
        with tempfile.TemporaryDirectory() as d:
            app = Path(d)
            (app / "client.py").write_text("print('old')\n")
            (app / "burn_gui.py").write_text("print('old')\n")
            api = object.__new__(installer.InstallerAPI)
            api.mode = "flash"
            api.installed_app_dir = app
            self.assertEqual(api._entry_script().name, "burn_gui.py")

    def test_finalize_flash_does_not_check_torch(self):
        with tempfile.TemporaryDirectory() as d:
            app = Path(d)
            (app / "client.py").write_text("print('ok')\n")
            (app / "client.html").write_text("<html></html>\n")
            burn = app / "crowdgpt-burn"
            burn.write_bytes(b"x" * 1_100_000)
            api = object.__new__(installer.InstallerAPI)
            api.os_name = "Linux"
            api.mode = "flash"
            api.headless = True
            api.installed_app_dir = app
            api.installed_venv_py = Path("/venv/bin/python")
            api.burn_bin = burn
            api.log = lambda *a, **k: None
            calls = []

            def fake_run(cmd):
                calls.append(cmd)
                if cmd[0] == str(burn):
                    return 0, "help"
                return 0, "OK tokenizers=1 huggingface_hub=1"

            with mock.patch.object(installer, "run_capture", side_effect=fake_run):
                api.finalize()
            self.assertTrue(any(c[0] == str(burn) and "--help" in c for c in calls))
            self.assertTrue(any("import tokenizers" in " ".join(c) for c in calls if len(c) > 2))
            self.assertFalse(any("import torch; import transformers" in " ".join(c) for c in calls if len(c) > 2))

    def test_start_install_accepts_mode_and_language(self):
        api = object.__new__(installer.InstallerAPI)
        api.cancelled = True
        api.finished = True
        api._log_flusher_started = True
        with mock.patch.object(installer.threading, "Thread") as thread_cls:
            api.start_install("flash", "fr")
        self.assertEqual(api.mode, "flash")
        self.assertEqual(api.lang, "fr")
        with mock.patch.object(installer.threading, "Thread") as thread_cls:
            api.start_install("everything", "fr")
        self.assertEqual(api.mode, "everything")
        self.assertFalse(api.cancelled)
        thread_cls.return_value.start.assert_called_once()


class DirectMLRemovalTest(unittest.TestCase):
    def test_forced_amd_on_windows_fails_without_directml_fallback(self):
        api = object.__new__(installer.InstallerAPI)
        api.os_name = "Windows"
        api.arch = "amd64"
        api.backend_override = "amd"
        api.backend = None
        api.torch_index = None
        api.wheel_note = ""
        api.rocm_gfx = None
        api.log = lambda *a, **k: None
        with mock.patch.object(api, "_detect_amd_windows", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "ROCm"):
                api.detect_backend()

    def test_requirements_filter_does_not_mention_directml(self):
        api = object.__new__(installer.InstallerAPI)
        api.headless = True
        api.torch_ver = "2.9.1+cu128"
        api.installed_venv_py = Path("python")
        seen = {}

        def fake_run(cmd, **_kw):
            seen["text"] = Path(api.repo_dir, ".requirements.stripped").read_text(encoding="utf-8")
            return 0

        api.run = fake_run
        with tempfile.TemporaryDirectory() as d:
            api.repo_dir = Path(d)
            (api.repo_dir / "requirements.txt").write_text("torch>=2.6\nnumpy\n", encoding="utf-8")
            api.install_requirements()
        self.assertNotIn("torch", seen["text"])
        self.assertIn("numpy", seen["text"])


class ExistingInstallTest(unittest.TestCase):
    def test_detects_install_dir_and_mode(self):
        from pathlib import Path as P
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            home = P(d)
            app = home / ".local" / "share" / "crowdgpt"
            app.mkdir(parents=True)
            (app / "client.py").write_text("print('ok')\n")
            (app / ".installed-version").write_text("version: 4.38\nmode:   flash\n")
            api = object.__new__(installer.InstallerAPI)
            api.os_name = "Linux"
            api._flash_supported = lambda: True
            api._amd_rocm_supported = lambda: True
            with mock.patch.object(P, "home", return_value=home):
                state = api.get_install_state()
            self.assertTrue(state["installed"])
            self.assertEqual(state["mode"], "flash")
            self.assertEqual(state["dir"], str(app))

    def test_detects_everything_mode_with_burn_binary(self):
        from pathlib import Path as P
        with tempfile.TemporaryDirectory() as d:
            home = P(d)
            app = home / ".local" / "share" / "crowdgpt"
            app.mkdir(parents=True)
            (app / "client.py").write_text("print('ok')\n")
            (app / "crowdgpt-burn").write_text("burn\n")
            (app / ".installed-version").write_text("version: 4.42\nmode:   everything\n")
            api = object.__new__(installer.InstallerAPI)
            api.os_name = "Linux"
            api._flash_supported = lambda: True
            api._amd_rocm_supported = lambda: True
            with mock.patch.object(P, "home", return_value=home):
                state = api.get_install_state()
            self.assertEqual(state["mode"], "everything")

    def test_infers_flash_when_stamp_has_no_mode(self):
        from pathlib import Path as P
        with tempfile.TemporaryDirectory() as d:
            home = P(d)
            app = home / ".local" / "share" / "crowdgpt"
            app.mkdir(parents=True)
            (app / "client.py").write_text("print('ok')\n")
            (app / "crowdgpt-burn").write_text("burn\n")
            (app / ".installed-version").write_text("version: 4.40\n")
            api = object.__new__(installer.InstallerAPI)
            api.os_name = "Linux"
            api._flash_supported = lambda: True
            api._amd_rocm_supported = lambda: True
            with mock.patch.object(P, "home", return_value=home):
                state = api.get_install_state()
            self.assertEqual(state["mode"], "flash")

    def test_uninstall_flow_runs_uninstaller_with_yes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            app = root / "app"
            app.mkdir()
            (app / "uninstall.py").write_text("print('uninstall')\n")
            repo = root / "repo"
            repo.mkdir()
            api = object.__new__(installer.InstallerAPI)
            api.os_name = "Linux"
            api.lang = "en"
            api.repo_dir = repo
            api.headless = True
            api.finished = False
            api.cancelled = False
            api._app_dir = lambda: app
            api.log = lambda *a, **k: None
            api.subtitle = lambda *a, **k: None
            api.progress = lambda *a, **k: None
            api.step = lambda *a, **k: None
            calls = []
            finished = []
            api.run = lambda cmd, **kw: calls.append(cmd) or 0
            api.finish = lambda ok, title, body="", can_relaunch=False: finished.append((ok, title, body, can_relaunch))
            with mock.patch.object(installer, "_venv_base_python", return_value="/base/python"):
                api._do_uninstall()
            self.assertEqual(calls[0][0], "/base/python")
            self.assertEqual(calls[0][1], str(app / "uninstall.py"))
            self.assertEqual(calls[0][2], "--yes")
            self.assertTrue(finished[0][0])
            self.assertFalse(finished[0][3])


class FlashAvailabilityTest(unittest.TestCase):
    def _api(self, os_name="Linux"):
        api = object.__new__(installer.InstallerAPI)
        api.os_name = os_name
        api.arch = "x86_64"
        api.repo_dir = Path("/tmp")
        api.log = lambda *a, **k: None
        api._rocminfo_out = ""
        return api

    def test_darwin_is_supported(self):
        self.assertTrue(self._api("Darwin")._flash_supported())

    def test_linux_nvidia_is_supported(self):
        api = self._api("Linux")
        with mock.patch.object(installer, "which", return_value="/usr/bin/nvidia-smi"):
            self.assertTrue(api._flash_supported())

    def test_linux_non_cuda_non_amd_is_unavailable(self):
        api = self._api("Linux")
        with mock.patch.object(installer, "which", return_value=None), \
             mock.patch.object(api, "_linux_has_amd_gpu", return_value=False):
            self.assertFalse(api._flash_supported())

    def test_windows_amd_flash_is_available_even_old(self):
        api = self._api("Windows")
        with mock.patch.object(api, "_find_nvidia_smi", return_value=None), \
             mock.patch.object(api, "_wmi_gpu_names", return_value=["AMD Radeon HD 7800"]):
            self.assertTrue(api._flash_supported())

    def test_windows_old_amd_full_is_unavailable(self):
        api = self._api("Windows")
        with mock.patch.object(api, "_wmi_gpu_names", return_value=["AMD Radeon HD 7800"]), \
             mock.patch.object(api, "_detect_amd_rocm_target", return_value=None):
            self.assertFalse(api._amd_rocm_supported())

    def test_windows_supported_amd_full_is_available(self):
        api = self._api("Windows")
        with mock.patch.object(api, "_wmi_gpu_names", return_value=["AMD Radeon RX 7900 XT"]), \
             mock.patch.object(api, "_detect_amd_rocm_target", return_value="gfx1100"):
            self.assertTrue(api._amd_rocm_supported())

    def test_windows_intel_is_unavailable(self):
        api = self._api("Windows")
        with mock.patch.object(api, "_find_nvidia_smi", return_value=None), \
             mock.patch.object(api, "_wmi_gpu_names", return_value=["Intel(R) Arc(TM) A770 Graphics"]):
            self.assertFalse(api._flash_supported())


class VenvStagingTest(unittest.TestCase):
    def test_promote_and_rollback_restore_previous_venv(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            final = root / ".venv"
            staging = root / ".venv.new"
            (final / "bin").mkdir(parents=True)
            (final / "bin" / "python").write_text("old")
            (staging / "bin").mkdir(parents=True)
            (staging / "bin" / "python").write_text("new")
            api = object.__new__(installer.InstallerAPI)
            api.os_name = "Linux"
            api.arch = "x86_64"
            api._venv_dir = final
            api._venv_staging = staging
            api._venv_backup = None
            api._venv_promoted = False
            api.installed_venv_py = staging / "bin" / "python"
            api.log = lambda *a, **k: None
            api._promote_venv()
            self.assertEqual((final / "bin" / "python").read_text(), "new")
            self.assertTrue((root / ".venv.old").is_dir())
            self.assertTrue(api._venv_promoted)
            api._rollback_venv()
            self.assertEqual((final / "bin" / "python").read_text(), "old")
            self.assertFalse((root / ".venv.old").exists())


class FlashModeTest(unittest.TestCase):
    def test_flash_install_runs_requirements_without_torch(self):
        from pathlib import Path as P
        events = []
        finished = []
        api = object.__new__(installer.InstallerAPI)
        api.mode = "flash"
        api.lang = "en"
        api.os_name = "Linux"
        api.arch = "x86_64"
        api.headless = False
        api.integrate = True
        api.launch = True
        api.backend = "vulkan"
        api.torch_index = ""
        api.wheel_note = ""
        api.torch_ver = ""
        api.rocm_gfx = None
        api.burn_bin = P("/app/crowdgpt-burn")
        api.installed_app_dir = P("/app")
        api.installed_venv_py = P("/app/.venv/bin/python")
        api.log = lambda *a, **k: None
        api.subtitle = lambda *a, **k: None
        api.progress = lambda *a, **k: None
        api.step = lambda *a, **k: None
        api.check_system = lambda: events.append("check")
        api.sync_repo = lambda: events.append("sync")
        api.detect_burn_hardware = lambda: events.append("detect")
        api.detect_backend = lambda: events.append("detect")
        api.create_venv = lambda: events.append("venv")
        api.install_torch = lambda: events.append("torch")
        api.install_requirements = lambda: events.append("reqs")
        api.install_extras = lambda: events.append("extras")
        api.install_burn = lambda: events.append("burn")
        api.install_webview_for_client = lambda: events.append("webview")
        api._promote_venv = lambda: events.append("promote")
        api.install_integration = lambda: events.append("integrate")
        api.finalize = lambda: events.append("finalize")
        api._commit_venv = lambda: events.append("commit")
        api.finish = lambda ok, title, body="", can_relaunch=False: finished.append((ok, can_relaunch))
        api._do_install()
        self.assertEqual(events, [
            "check", "sync", "detect", "venv", "burn", "reqs",
            "webview", "promote", "integrate", "finalize", "commit",
        ])
        self.assertNotIn("torch", events)
        self.assertNotIn("extras", events)
        self.assertEqual(finished[0], (True, True))


class EverythingModeTest(unittest.TestCase):
    def test_install_everything_runs_torch_and_burn(self):
        from pathlib import Path as P
        events = []
        finished = []
        api = object.__new__(installer.InstallerAPI)
        api.mode = "everything"
        api.lang = "en"
        api.os_name = "Linux"
        api.arch = "x86_64"
        api.headless = False
        api.integrate = True
        api.launch = True
        api.backend = "cpu"
        api.torch_index = "https://download.pytorch.org/whl/cpu"
        api.wheel_note = "CPU"
        api.torch_ver = "2.9.1"
        api.rocm_gfx = None
        api.burn_bin = P("/app/crowdgpt-burn")
        api.installed_app_dir = P("/app")
        api.installed_venv_py = P("/app/.venv/bin/python")
        api.log = lambda *a, **k: None
        api.subtitle = lambda *a, **k: None
        api.progress = lambda *a, **k: None
        api.step = lambda *a, **k: None
        api.check_system = lambda: events.append("check")
        api.sync_repo = lambda: events.append("sync")
        api.detect_backend = lambda: events.append("detect")
        api.create_venv = lambda: events.append("venv")
        api.install_torch = lambda: events.append("torch")
        api.install_requirements = lambda: events.append("reqs")
        api.install_extras = lambda: events.append("extras")
        api.install_burn = lambda: events.append("burn")
        api.install_webview_for_client = lambda: events.append("webview")
        api._promote_venv = lambda: events.append("promote")
        api.install_integration = lambda: events.append("integrate")
        api.finalize = lambda: events.append("finalize")
        api._commit_venv = lambda: events.append("commit")
        api.finish = lambda ok, title, body="", can_relaunch=False: finished.append((ok, can_relaunch))
        api._do_install()
        self.assertLess(events.index("torch"), events.index("burn"))
        self.assertLess(events.index("burn"), events.index("webview"))
        self.assertEqual(events[-4:], ["promote", "integrate", "finalize", "commit"])
        self.assertEqual(finished[0], (True, True))
        self.assertTrue(api._entry_script().name == "client.py")

    def test_launch_client_launches_only_normal_client(self):
        from pathlib import Path as P
        api = object.__new__(installer.InstallerAPI)
        api.mode = "everything"
        api.installed_app_dir = P("/app")
        api.installed_venv_py = P("/app/.venv/bin/python")
        calls = []
        api._launch_entry = lambda entry, windows_launcher=None: calls.append(entry.name)
        api.close_window = lambda: None
        api.launch_client()
        self.assertEqual(calls, ["client.py"])


class InstallExtrasTest(unittest.TestCase):
    def test_windows_triton_only_for_supported_cuda_when_missing(self):
        for status, torch_ver, should_install in (
            ("supported", "2.14.1+cu130", True),
            ("present", "2.14.1+cu130", False),
            ("unsupported", "2.14.1+cu130", False),
            ("supported", "2.9.1+cu128", False),
            ("", "2.14.1+cu130", False),
        ):
            with self.subTest(status=status, torch=torch_ver):
                api = object.__new__(installer.InstallerAPI)
                api.os_name, api.arch, api.backend = "Windows", "amd64", "nvidia"
                api.torch_ver = torch_ver
                api.installed_venv_py = Path("/app/venv/python.exe")
                api.log, api.run = mock.Mock(), mock.Mock()
                api.run.side_effect = lambda cmd, check: int(cmd[-1].startswith("triton-windows"))
                with mock.patch.object(installer, "run_capture", return_value=(0 if status else 1, status)):
                    api.install_extras()
                pkgs = [call.args[0][-1] for call in api.run.call_args_list]
                self.assertEqual(pkgs[-1], "fla-core>=0.6,<0.7")
                self.assertEqual("triton-windows==3.9.0.post30" in pkgs, should_install)
                if should_install:
                    install = api.run.call_args_list[1]
                    self.assertIn("--no-deps", install.args[0])
                    self.assertIn("--only-binary=:all:", install.args[0])
                    self.assertFalse(install.kwargs["check"])
                    self.assertTrue(any("warn" in c.args for c in api.log.call_args_list))

    def test_gpu_backends_install_bitsandbytes_and_fla_core(self):
        for backend in ("nvidia", "amd"):
            with self.subTest(backend=backend):
                api = object.__new__(installer.InstallerAPI)
                api.os_name = "Linux"
                api.backend = backend
                api.torch_ver = "2.10.0"
                api.installed_venv_py = Path("/venv/bin/python")
                logs = []
                calls = []
                api.log = lambda msg, level="info": logs.append((level, msg))
                api.run = lambda cmd, check=True: calls.append((cmd, check)) or 0
                api.install_extras()
                pkgs = [cmd[-1] for cmd, _ in calls]
                self.assertEqual(pkgs, ["bitsandbytes", "fla-core>=0.6,<0.7"])
                self.assertTrue(all(check is False for _, check in calls))
                self.assertFalse(any(level == "warn" for level, _ in logs))

    def test_fla_core_failure_warns_without_failing_install(self):
        api = object.__new__(installer.InstallerAPI)
        api.backend = "amd"
        api.torch_ver = "2.10.0"
        api.installed_venv_py = Path("/venv/bin/python")
        logs = []
        api.log = lambda msg, level="info": logs.append((level, msg))
        api.run = lambda cmd, check=True: 1 if cmd[-1] == "fla-core>=0.6,<0.7" else 0
        api.install_extras()
        self.assertTrue(any(level == "warn" and "fla-core" in msg for level, msg in logs))

    def test_fla_core_spec_matches_rocm_29_triton_35_rule(self):
        self.assertEqual(
            installer._fla_core_spec("amd", "2.9.1+rocm7.2.3.gitebc02d69", "3.5.1+rocm7.2.3"),
            "fla-core==0.5.2",
        )
        for backend, torch_ver, triton_ver in (
            ("amd", "2.9.1+rocm7.2", "3.8.0"),
            ("amd", "2.9.1+rocm7.2", ""),
            ("amd", "2.10.0+rocm7.2.4", "3.5.1"),
            ("nvidia", "2.9.1+cu128", "3.5.1"),
        ):
            with self.subTest(backend=backend, torch=torch_ver, triton=triton_ver):
                self.assertEqual(
                    installer._fla_core_spec(backend, torch_ver, triton_ver),
                    "fla-core>=0.6,<0.7",
                )

    def test_amd_rocm_29_installs_fla_core_052_only_with_triton_35(self):
        cases = (
            ((0, "TRITON_VER=3.5.1+rocm7.2.3\nUserWarning: noisy stderr\n"), "fla-core==0.5.2"),
            ((0, "TRITON_VER=3.8.0\n"), "fla-core>=0.6,<0.7"),
            ((1, "ModuleNotFoundError: No module named 'triton'\n"), "fla-core>=0.6,<0.7"),
        )
        for probe_result, expected in cases:
            with self.subTest(probe=probe_result, expected=expected):
                api = object.__new__(installer.InstallerAPI)
                api.os_name = "Linux"
                api.backend = "amd"
                api.torch_ver = "2.9.1+rocm7.2.3.gitebc02d69"
                api.installed_venv_py = Path("/venv/bin/python")
                calls = []
                api.log = lambda *a, **k: None
                api.run = lambda cmd, check=True: calls.append((cmd, check)) or 0
                with mock.patch.object(installer, "run_capture", return_value=probe_result) as probe:
                    api.install_extras()
                probe.assert_called_once()
                pkgs = [cmd[-1] for cmd, _ in calls]
                self.assertEqual(pkgs, ["bitsandbytes", expected])
                self.assertTrue(all(check is False for _, check in calls))

    def test_cpu_backend_skips_gpu_extras(self):
        api = object.__new__(installer.InstallerAPI)
        api.backend = "cpu"
        api.torch_ver = "2.10.0"
        api.installed_venv_py = Path("/venv/bin/python")
        calls = []
        api.log = lambda *a, **k: None
        api.run = lambda cmd, check=True: calls.append(cmd) or 0
        api.install_extras()
        self.assertEqual(calls, [])


class NoIntegrateAppDirTest(unittest.TestCase):
    def _make_api(self, repo: Path, app: Path, *, integrate: bool):
        api = object.__new__(installer.InstallerAPI)
        api.os_name = "Linux"
        api.arch = "x86_64"
        api.mode = "flash"
        api.integrate = integrate
        api.headless = True
        api.repo_dir = repo
        api.burn_bin = None
        api.installed_app_dir = None
        api.installed_venv_py = None
        api._app_dir = lambda: app
        api.log = lambda *a, **k: None
        return api

    def test_no_integrate_sets_installed_app_dir_to_repo_and_allows_flash_finalize(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            repo = root / "repo"
            app = root / "unused-app"
            repo.mkdir()
            (repo / "client.py").write_text("print('ok')\n", encoding="utf-8")
            (repo / "client.html").write_text("<html></html>\n", encoding="utf-8")
            burn = repo / "crowdgpt-burn"
            burn.write_bytes(b"x" * 1_100_000)

            api = self._make_api(repo, app, integrate=False)

            def fake_venv_run(cmd, **_kw):
                staging = Path(cmd[-1])
                py = staging / "bin" / "python"
                py.parent.mkdir(parents=True, exist_ok=True)
                py.write_text("", encoding="utf-8")
                return mock.Mock(returncode=0)

            with mock.patch.object(installer.subprocess, "run", side_effect=fake_venv_run):
                api.create_venv()
            api._promote_venv()

            self.assertEqual(api.installed_app_dir, repo)
            self.assertEqual(api.installed_venv_py, repo / ".venv" / "bin" / "python")
            self.assertFalse(app.exists())

            with mock.patch.object(
                installer, "run_capture",
                side_effect=lambda cmd: (0, "help") if cmd[0] == str(burn) else (0, "OK tokenizers=1 huggingface_hub=1"),
            ):
                api.finalize()

    def test_integrate_true_still_uses_app_dir(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            repo = root / "repo"
            app = root / "app"
            repo.mkdir()
            api = self._make_api(repo, app, integrate=True)

            def fake_venv_run(cmd, **_kw):
                staging = Path(cmd[-1])
                py = staging / "bin" / "python"
                py.parent.mkdir(parents=True, exist_ok=True)
                py.write_text("", encoding="utf-8")
                return mock.Mock(returncode=0)

            with mock.patch.object(installer.subprocess, "run", side_effect=fake_venv_run):
                api.create_venv()

            self.assertEqual(api.installed_app_dir, app)
            self.assertTrue(app.is_dir())
            self.assertEqual(api._venv_dir, app / ".venv")


if __name__ == "__main__":
    unittest.main()
