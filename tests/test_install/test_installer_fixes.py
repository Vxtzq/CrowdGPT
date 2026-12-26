"""Regression tests for installer lock safety, concurrency guard, venv rollback, Windows ROCm extras, and WMI caching."""
from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import installer


class InstallerConcurrencyAndLockTests(unittest.TestCase):
    def test_log_flush_releases_log_lock_before_evaluate_js(self):
        api = installer.InstallerAPI(Path("."), None, False, False, headless=False)
        lock_states = []

        class _Window:
            def evaluate_js(self, _script):
                # Re-entering log() or checking _log_lock inside evaluate_js must not deadlock.
                acquired = api._log_lock.acquire(blocking=False)
                lock_states.append(acquired)
                if acquired:
                    api._log_lock.release()

        api._window = _Window()
        for i in range(25):
            api.log(f"line-{i}")
        api.log("tail-line")
        api._flush_logs()
        self.assertEqual(lock_states, [True, True])

    def test_start_install_and_uninstall_reject_concurrent_runs(self):
        api = installer.InstallerAPI(Path("."), None, False, False, headless=True)
        gate = threading.Event()
        entered = threading.Event()
        calls = []

        def fake_install():
            calls.append("install")
            entered.set()
            gate.wait(5.0)

        def fake_uninstall():
            calls.append("uninstall")

        api._run_install = fake_install
        api._run_uninstall = fake_uninstall
        try:
            api.start_install(mode="full", lang="en")
            self.assertTrue(entered.wait(2.0))
            first_worker = api._worker
            api.start_install(mode="flash", lang="de")
            api.start_uninstall(lang="fr")
            self.assertIs(api._worker, first_worker)
            self.assertEqual(api.mode, "full")
            self.assertEqual(api.lang, "en")
        finally:
            gate.set()
            if api._worker is not None:
                api._worker.join(3.0)
        self.assertEqual(calls, ["install"])

    def test_retry_succeeds_while_previous_worker_is_still_inside_finish(self):
        api = installer.InstallerAPI(Path("."), None, False, False, headless=False)
        retry_entered = threading.Event()
        retry_gate = threading.Event()
        first_finish_done = threading.Event()
        calls = []
        workers = []

        class _Window:
            def evaluate_js(self, script):
                if "window.onFinish(" in script and len(calls) == 1:
                    # Reentrant retry while the previous worker thread is still alive inside finish().
                    api.start_install(mode="full", lang="en")
                    first_finish_done.set()

        api._window = _Window()

        def fake_install():
            workers.append(threading.current_thread())
            n = len(calls) + 1
            calls.append(n)
            if n == 1:
                api.finish(False, "Failed", "boom")
            else:
                retry_entered.set()
                retry_gate.wait(5.0)
                api.finish(True, "Done")

        api._run_install = fake_install
        try:
            api.start_install(mode="full", lang="en")
            self.assertTrue(first_finish_done.wait(3.0))
            self.assertTrue(retry_entered.wait(3.0))
            self.assertEqual(len(workers), 2)
            self.assertIsNot(workers[1], workers[0])
            self.assertIs(api._worker, workers[1])
            # While the retry worker is actively running, another concurrent start must still be blocked.
            api.start_install(mode="flash", lang="de")
            self.assertIs(api._worker, workers[1])
        finally:
            retry_gate.set()
            for w in list(workers):
                w.join(3.0)
        self.assertEqual(calls, [1, 2])


class InstallerVenvPromotionSafetyTests(unittest.TestCase):
    def test_promote_venv_preserves_existing_venv_when_backup_rename_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            final = root / ".venv"
            staging = root / ".venv.new"
            (final / "bin").mkdir(parents=True)
            (final / "bin" / "python").write_text("working-old", encoding="utf-8")
            (staging / "bin").mkdir(parents=True)
            (staging / "bin" / "python").write_text("new", encoding="utf-8")

            api = object.__new__(installer.InstallerAPI)
            api.os_name = "Windows"
            api.arch = "amd64"
            api._venv_dir = final
            api._venv_staging = staging
            api._venv_backup = None
            api._venv_promoted = False
            api.installed_venv_py = staging / "bin" / "python"
            api.log = lambda *a, **k: None

            real_rename = Path.rename

            def fail_final_rename(self_path, target):
                if self_path == final:
                    raise PermissionError("file in use by running pythonw.exe")
                return real_rename(self_path, target)

            with mock.patch.object(Path, "rename", fail_final_rename):
                with self.assertRaisesRegex(RuntimeError, "Close any running CrowdGPT process"):
                    api._promote_venv()

            # Existing .venv must remain completely intact (not partially deleted).
            self.assertEqual((final / "bin" / "python").read_text(encoding="utf-8"), "working-old")
            self.assertTrue(staging.is_dir())
            self.assertFalse(api._venv_promoted)


class InstallerWinRocmAndWmiCacheTests(unittest.TestCase):
    def test_windows_rocm_backend_installs_bitsandbytes_and_fla_core(self):
        api = object.__new__(installer.InstallerAPI)
        api.os_name = "Windows"
        api.backend = "rocm"
        api.torch_ver = "2.9.1+rocm7.2"
        api.installed_venv_py = Path("/venv/Scripts/python.exe")
        calls = []
        api.log = lambda *a, **k: None
        api.run = lambda cmd, check=True: calls.append((cmd, check)) or 0
        with mock.patch.object(installer, "run_capture", return_value=(0, "TRITON_VER=3.5.1\n")):
            api.install_extras()
        pkgs = [cmd[-1] for cmd, _ in calls]
        self.assertEqual(pkgs, ["bitsandbytes", "fla-core==0.5.2"])
        self.assertTrue(all(check is False for _, check in calls))

    def test_wmi_gpu_names_caches_successful_query_and_returns_copy(self):
        api = installer.InstallerAPI(Path("."), None, False, False, headless=True)
        api.os_name = "Windows"
        with mock.patch.object(
            installer, "run_capture", return_value=(0, "AMD Radeon PRO W7800\nNVIDIA GeForce RTX 4080\n")
        ) as cap:
            first = api._wmi_gpu_names()
            first.append("mutated")
            second = api._wmi_gpu_names()
        self.assertEqual(cap.call_count, 1)
        self.assertEqual(second, ["AMD Radeon PRO W7800", "NVIDIA GeForce RTX 4080"])

        # _prepare_run resets the cache for a fresh retry.
        api._prepare_run()
        with mock.patch.object(installer, "run_capture", return_value=(0, "NVIDIA GeForce RTX 4080\n")) as cap2:
            third = api._wmi_gpu_names()
        self.assertEqual(cap2.call_count, 1)
        self.assertEqual(third, ["NVIDIA GeForce RTX 4080"])

    def test_wmi_gpu_names_does_not_cache_failed_query(self):
        api = installer.InstallerAPI(Path("."), None, False, False, headless=True)
        api.os_name = "Windows"
        with mock.patch.object(
            installer, "run_capture", side_effect=[(1, "err"), (0, "NVIDIA GeForce RTX 4080\n")]
        ) as cap:
            self.assertEqual(api._wmi_gpu_names(), [])
            self.assertEqual(api._wmi_gpu_names(), ["NVIDIA GeForce RTX 4080"])
        self.assertEqual(cap.call_count, 2)


if __name__ == "__main__":
    unittest.main()
