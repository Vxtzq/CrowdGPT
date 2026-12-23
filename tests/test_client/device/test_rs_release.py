"""The crowdgpt-rs binary a signed release names: fetched next to client.py, checked against its hash, and
asked with `--check` whether this machine can train before Flash prefers it to Burn."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from typing import ClassVar
from unittest import mock

from support.stub_client import client

rs_release = client.rs_release
burn_backend = client.burn_backend

TREE = "0123456789abcdef0123456789abcdef01234567"
BINARY = b"\x7fELF" + b"r" * 2_000_000


def _manifest(binary=BINARY, tree=TREE, plat="linux-x86_64"):
    return {
        "version": "9.99",
        "files": {},
        "roots": (),
        "crowdgpt-rs": tree,
        f"crowdgpt-rs {plat}": hashlib.sha256(binary).hexdigest(),
    }


class _Folder(unittest.TestCase):
    def setUp(self):
        self.base = Path(tempfile.mkdtemp(prefix="crowdgpt-rs-release-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.base, ignore_errors=True))
        self.urls = []
        env = mock.patch.dict(os.environ, {"CROWDGPT_RS_BIN": ""})
        env.start()
        self.addCleanup(env.stop)
        plat = mock.patch.object(rs_release, "platform_key", return_value="linux-x86_64")
        plat.start()
        self.addCleanup(plat.stop)
        state = mock.patch.object(client.package_state, "STATE", "release")
        state.start()
        self.addCleanup(state.stop)
        rs_release._HASHES.clear()

    def fetch(self, data=BINARY):
        def get(url):
            self.urls.append(url)
            return data

        return get


class PlatformTest(unittest.TestCase):
    def test_only_linux_x86_64_and_apple_silicon_have_a_binary(self):
        cases = {
            ("Linux", "x86_64"): "linux-x86_64",
            ("Linux", "AMD64"): "linux-x86_64",
            ("Darwin", "arm64"): "macos-aarch64",
            ("Darwin", "x86_64"): None,
            ("Windows", "AMD64"): None,
            ("Linux", "aarch64"): None,
        }
        for (system, machine), want in cases.items():
            with self.subTest(system=system, machine=machine):
                self.assertEqual(rs_release.platform_key(system, machine), want)

    def test_a_pin_needs_a_full_tree_and_a_hash(self):
        self.assertEqual(rs_release.signed_pin(_manifest(), "linux-x86_64"), (TREE, hashlib.sha256(BINARY).hexdigest()))
        self.assertIsNone(rs_release.signed_pin(_manifest(), "macos-aarch64"))
        self.assertIsNone(rs_release.signed_pin(_manifest(tree="0123456789ab"), "linux-x86_64"))
        self.assertIsNone(rs_release.signed_pin({"version": "9.99"}, "linux-x86_64"))
        bad = _manifest()
        bad["crowdgpt-rs linux-x86_64"] = "nope"
        self.assertIsNone(rs_release.signed_pin(bad, "linux-x86_64"))


class EnsureTest(_Folder):
    def test_it_fetches_the_binary_of_the_signed_tree(self):
        got = rs_release.ensure_binary(self.base, _manifest(), fetch=self.fetch())
        dst = self.base / "crowdgpt-rs"
        self.assertEqual(got, dst)
        self.assertEqual(dst.read_bytes(), BINARY)
        self.assertTrue(os.access(dst, os.X_OK))
        self.assertEqual(self.urls, [rs_release.RELEASE_URL + f"crowdgpt-rs-{TREE[:12]}-linux-x86_64"])
        self.assertEqual(sorted(p.name for p in self.base.iterdir()), ["crowdgpt-rs"])

    def test_a_binary_that_already_has_the_hash_is_kept(self):
        (self.base / "crowdgpt-rs").write_bytes(BINARY)
        self.assertEqual(
            rs_release.ensure_binary(self.base, _manifest(), fetch=self.fetch()), self.base / "crowdgpt-rs"
        )
        self.assertEqual(self.urls, [])

    def test_a_download_with_another_hash_is_never_written(self):
        old = b"\x7fELF" + b"o" * 2_000_000
        (self.base / "crowdgpt-rs").write_bytes(old)
        with self.assertLogs("client", "WARNING") as logs:
            self.assertIsNone(
                rs_release.ensure_binary(self.base, _manifest(), fetch=self.fetch(b"\x7fELF" + b"x" * 2_000_000))
            )
        self.assertEqual((self.base / "crowdgpt-rs").read_bytes(), old)
        self.assertIn("hash", "\n".join(logs.output))
        self.assertEqual(sorted(p.name for p in self.base.iterdir()), ["crowdgpt-rs"])

    def test_a_failed_download_keeps_the_previous_binary(self):
        (self.base / "crowdgpt-rs").write_bytes(b"previous")

        def fail(url):
            raise OSError("offline")

        with self.assertLogs("client", "WARNING"):
            self.assertIsNone(rs_release.ensure_binary(self.base, _manifest(), fetch=fail))
        self.assertEqual((self.base / "crowdgpt-rs").read_bytes(), b"previous")

    def test_nothing_is_fetched_without_a_signed_pin_or_with_crowdgpt_rs_bin(self):
        self.assertIsNone(rs_release.ensure_binary(self.base, {"version": "9.99"}, fetch=self.fetch()))
        with mock.patch.object(rs_release.launcher, "_local_release", return_value=None, create=True):
            self.assertIsNone(rs_release.ensure_binary(self.base, None, fetch=self.fetch()))
        with (
            mock.patch.object(rs_release.launcher, "_local_release", return_value=_manifest(), create=True),
            mock.patch.object(client.package_state, "STATE", "dev"),
        ):
            self.assertIsNone(rs_release.ensure_binary(self.base, None, fetch=self.fetch()))
        with mock.patch.dict(os.environ, {"CROWDGPT_RS_BIN": "/opt/crowdgpt-rs"}):
            self.assertIsNone(rs_release.ensure_binary(self.base, _manifest(), fetch=self.fetch()))
        with mock.patch.object(rs_release, "platform_key", return_value=None):
            self.assertIsNone(rs_release.ensure_binary(self.base, _manifest(), fetch=self.fetch()))
        self.assertEqual(self.urls, [])
        self.assertFalse((self.base / "crowdgpt-rs").exists())


class CheckTest(_Folder):
    def setUp(self):
        super().setUp()
        self.exe = self.base / "crowdgpt-rs"
        self.exe.write_bytes(BINARY)
        self.state = self.base / "check.json"
        store = mock.patch.object(rs_release, "_check_file", return_value=self.state)
        store.start()
        self.addCleanup(store.stop)
        rs_release._CHECKS.clear()
        self.calls = []

    def runner(self, out, rc=0):
        def run(cmd, **kw):
            self.calls.append((cmd, kw))
            return subprocess.CompletedProcess(cmd, rc, stdout=out, stderr="")

        return run

    def test_an_ok_line_passes_and_is_remembered_for_this_binary(self):
        self.assertEqual(
            rs_release.check(self.exe, "cuda", run=self.runner("loading\n[check] ok cuda:0\n")), (True, "")
        )
        cmd, kw = self.calls[0]
        self.assertEqual(cmd, [str(self.exe), "--check", "--device", "cuda"])
        self.assertIn("timeout", kw)
        rs_release._CHECKS.clear()
        self.assertEqual(rs_release.check(self.exe, "cuda", run=self.runner("", 1)), (True, ""))
        self.assertEqual(len(self.calls), 1)
        saved = json.loads(self.state.read_text())
        self.assertIn(hashlib.sha256(BINARY).hexdigest(), json.dumps(saved))

    def test_a_fail_line_gives_its_reason_and_is_tried_again_next_start(self):
        ok, why = rs_release.check(self.exe, "cuda", run=self.runner("[check] fail cuBLAS not found\n", 1))
        self.assertEqual((ok, why), (False, "cuBLAS not found"))
        rs_release._CHECKS.clear()
        rs_release.check(self.exe, "cuda", run=self.runner("[check] fail cuBLAS not found\n", 1))
        self.assertEqual(len(self.calls), 2)

    def test_no_check_line_or_a_timeout_is_a_failure(self):
        self.assertEqual(rs_release.check(self.exe, "rocm", run=self.runner("Segmentation fault\n", 139))[0], False)
        rs_release._CHECKS.clear()

        def slow(cmd, **kw):
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))

        ok, why = rs_release.check(self.exe, "rocm", run=slow)
        self.assertFalse(ok)
        self.assertIn("time", why)

    def test_a_new_binary_is_checked_again(self):
        rs_release.check(self.exe, "metal", run=self.runner("[check] ok metal\n"))
        self.exe.write_bytes(BINARY + b"2")
        rs_release._CHECKS.clear()
        rs_release._HASHES.clear()
        rs_release.check(self.exe, "metal", run=self.runner("[check] ok metal\n"))
        self.assertEqual(len(self.calls), 2)

    def test_the_venv_cuda_libraries_are_passed_to_the_binary(self):
        nvidia = self.base / "site" / "nvidia"
        (nvidia / "cublas" / "lib").mkdir(parents=True)
        with (
            mock.patch.object(rs_release.sysconfig, "get_paths", return_value={"purelib": str(self.base / "site")}),
            mock.patch.dict(os.environ, {"CROWDGPT_VENV_NVIDIA": "", "CROWDGPT_NVIDIA_DIR": ""}),
        ):
            os.environ.pop("CROWDGPT_VENV_NVIDIA")
            os.environ.pop("CROWDGPT_NVIDIA_DIR")
            self.assertEqual(rs_release.engine_env({})["CROWDGPT_VENV_NVIDIA"], str(nvidia))
            self.assertEqual(rs_release.engine_env({"CROWDGPT_NVIDIA_DIR": "/x"}).get("CROWDGPT_VENV_NVIDIA"), None)


class FlashPrefersCheckedRsTest(unittest.TestCase):
    AVAIL: ClassVar[dict[str, bool]] = {
        "burn-cuda": True,
        "burn-vulkan": True,
        "rs-cuda": True,
        "rs-rocm": False,
        "rs-metal": False,
    }

    def prefer(self, torch=False, passed=()):
        with (
            mock.patch.object(burn_backend, "torch_available", return_value=torch),
            mock.patch.object(burn_backend, "find_rs_bin", return_value="/opt/crowdgpt-rs"),
            mock.patch.object(rs_release, "check_passed", side_effect=lambda dev, exe: exe and dev in passed),
        ):
            return burn_backend.preferred_backend(dict(self.AVAIL))

    def test_flash_prefers_crowdgpt_rs_once_its_check_passed(self):
        self.assertEqual(self.prefer(passed=("cuda",)), "rs-cuda")

    def test_flash_keeps_burn_while_the_check_has_not_passed(self):
        self.assertEqual(self.prefer(), "burn-cuda")

    def test_full_mode_keeps_its_order(self):
        self.assertEqual(self.prefer(torch=True, passed=("cuda",)), "burn-cuda")

    def test_the_flash_probe_fetches_and_checks_before_it_picks(self):
        seen = []
        with (
            mock.patch.object(burn_backend, "available_backends", return_value=dict(self.AVAIL)),
            mock.patch.object(rs_release, "prepare", side_effect=lambda *a: seen.append(a)),
            mock.patch.object(burn_backend, "find_rs_bin", return_value="/opt/crowdgpt-rs"),
            mock.patch.object(rs_release, "check_passed", side_effect=lambda dev, exe: dev == "cuda"),
            mock.patch.object(burn_backend, "torch_available", return_value=False),
        ):
            data = burn_backend.burn_only_probe()
        self.assertEqual(data["preferred"], "rs-cuda")
        self.assertTrue(seen)


class FlashSelectionTest(unittest.TestCase):
    """The backend saved from an earlier start moves to crowdgpt-rs in Flash mode once its check passed,
    and back to Burn when a saved crowdgpt-rs no longer passes, while the client is idle."""

    AVAIL: ClassVar[dict[str, bool]] = {"burn-cuda": True, "burn-vulkan": True, "rs-cuda": True}

    def publish(self, saved, preferred, current=None, training=False, honor=False):
        thread = types.SimpleNamespace(is_alive=lambda: training)
        api = types.SimpleNamespace(
            thread=thread, selected_backend=current or saved, _initial_backend=saved, emit=lambda ev, d: None
        )
        env = {"CROWDGPT_HONOR_SAVED_BACKEND": "1"} if honor else {}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(burn_backend, "torch_stub_active", return_value=True),
            mock.patch.object(burn_backend, "with_available", return_value=dict(self.AVAIL)),
            mock.patch.object(burn_backend, "preferred_backend", return_value=preferred),
            mock.patch.object(client.hwprobe.gpu_pin, "_gpus_event", return_value=[]),
        ):
            if not honor:
                os.environ.pop("CROWDGPT_HONOR_SAVED_BACKEND", None)
            client.hwprobe._publish_backends(api, {"available": {}, "preferred": preferred})
        return api.selected_backend

    def test_a_saved_burn_backend_moves_to_checked_crowdgpt_rs(self):
        self.assertEqual(self.publish("burn-cuda", "rs-cuda"), "rs-cuda")
        self.assertEqual(self.publish("burn-vulkan", "rs-cuda"), "rs-cuda")

    def test_a_saved_crowdgpt_rs_that_fails_goes_back_to_burn(self):
        self.assertEqual(self.publish("rs-cuda", "burn-cuda"), "burn-cuda")

    def test_a_choice_made_now_training_or_honor_keeps_it(self):
        self.assertEqual(self.publish("burn-vulkan", "rs-cuda", current="burn-cuda"), "burn-cuda")
        self.assertEqual(self.publish("burn-cuda", "rs-cuda", training=True), "burn-cuda")
        self.assertEqual(self.publish("burn-cuda", "rs-cuda", honor=True), "burn-cuda")

    def test_burn_to_burn_is_left_alone(self):
        self.assertEqual(self.publish("burn-vulkan", "burn-cuda"), "burn-vulkan")


class SessionEnvTest(unittest.TestCase):
    def test_crowdgpt_rs_runs_with_the_engine_env_and_burn_without(self):
        seen = {}
        for backend in ("rs-cuda", "burn-cuda"):
            with (
                tempfile.TemporaryDirectory() as tmp,
                mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"),
                mock.patch.object(burn_backend, "find_rs_bin", return_value="/bin/rs"),
                mock.patch.object(burn_backend.storage, "CHECKPOINT_DIR", Path(tmp)),
                mock.patch.object(
                    rs_release,
                    "engine_env",
                    side_effect=lambda env=None: {**(env or os.environ), "CROWDGPT_VENV_NVIDIA": "/venv/nvidia"},
                ),
                mock.patch.object(burn_backend.subprocess, "Popen", side_effect=OSError("test")) as popen,
            ):
                burn_backend.run_session(
                    backend, server="http://localhost/", token="t", stop_event=None, emit=lambda ev, data: None
                )
                seen[backend] = popen.call_args.kwargs["env"]
        self.assertEqual(seen["rs-cuda"]["CROWDGPT_VENV_NVIDIA"], "/venv/nvidia")
        self.assertEqual(seen["rs-cuda"]["CROWDGPT_TOKEN"], "t")
        self.assertNotEqual(seen["burn-cuda"].get("CROWDGPT_VENV_NVIDIA"), "/venv/nvidia")


class PrepareTest(unittest.TestCase):
    def test_it_checks_each_available_rs_device_once_the_binary_is_there(self):
        checked = []
        avail = {"burn-vulkan": True, "rs-cuda": True, "rs-rocm": True, "rs-metal": False}
        with (
            mock.patch.object(rs_release, "ensure_binary", return_value=None) as ensure,
            mock.patch.object(
                rs_release, "check", side_effect=lambda exe, dev: checked.append(dev) or (dev == "cuda", "no hip")
            ),
        ):
            rs_release.prepare(lambda: "/opt/crowdgpt-rs", lambda: avail)
        ensure.assert_called_once()
        self.assertEqual(sorted(checked), ["cuda", "rocm"])

    def test_without_a_binary_nothing_is_checked(self):
        with (
            mock.patch.object(rs_release, "ensure_binary", return_value=None),
            mock.patch.object(rs_release, "check") as check,
        ):
            rs_release.prepare(lambda: None, lambda: {"rs-cuda": True})
        check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
