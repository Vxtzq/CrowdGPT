"""crowdgpt-rs run by the normal client, through the same launcher as Burn."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import client
burn_backend = client.burn_backend
backend_setup = client.backend_setup


def _hardware(platform="linux", nvidia=False, amd=False):
    return (mock.patch.object(burn_backend.sys, "platform", platform),
            mock.patch.object(burn_backend, "_has_nvidia", return_value=nvidia),
            mock.patch.object(burn_backend, "_has_amd", return_value=amd))


class RsEngineTest(unittest.TestCase):
    def _available(self, burn=None, rs=None, **hw):
        p, nv, amd = _hardware(**hw)
        with mock.patch.object(burn_backend, "find_burn_bin", return_value=burn), \
             mock.patch.object(burn_backend, "find_rs_bin", return_value=rs), p, nv, amd:
            return burn_backend.available_backends({"available": {}})

    def test_rs_entries_need_the_binary(self):
        self.assertEqual(self._available(nvidia=True), {})
        self.assertEqual(self._available(rs="/bin/rs", nvidia=True),
                         {"rs-cuda": True, "rs-rocm": False, "rs-metal": False})

    def test_amd_linux_exposes_rs_rocm(self):
        self.assertEqual(self._available(rs="/bin/rs", amd=True),
                         {"rs-cuda": False, "rs-rocm": True, "rs-metal": False})

    def test_macos_exposes_rs_metal_only(self):
        self.assertEqual(self._available(rs="/bin/rs", platform="darwin", nvidia=True),
                         {"rs-cuda": False, "rs-rocm": False, "rs-metal": True})

    def test_windows_has_no_rs_entries(self):
        self.assertEqual(self._available(rs="/bin/rs", platform="win32", nvidia=True), {})

    def test_burn_and_rs_side_by_side(self):
        out = self._available(burn="/bin/burn", rs="/bin/rs", nvidia=True)
        self.assertTrue(out["burn-cuda"])
        self.assertTrue(out["burn-vulkan"])
        self.assertTrue(out["rs-cuda"])
        self.assertFalse(out["rs-rocm"])

    def test_burn_stays_the_default_native_backend(self):
        self.assertEqual(burn_backend.preferred_backend({"rs-cuda": True, "burn-vulkan": True}), "burn-vulkan")
        self.assertEqual(burn_backend.preferred_backend({"rs-cuda": True}), "rs-cuda")

    def test_names(self):
        self.assertTrue(burn_backend.is_burn_backend("rs-cuda"))
        self.assertTrue(burn_backend.is_rs_backend("RS-ROCM"))
        self.assertFalse(burn_backend.is_rs_backend("burn-cuda"))
        self.assertEqual(burn_backend.runtime_name("rs-cuda"), "RS-CUDA")
        self.assertEqual(burn_backend.runtime_name("rs-metal"), "RS-METAL")
        self.assertEqual(burn_backend.engine_name("rs-rocm"), "crowdgpt-rs")
        self.assertEqual(burn_backend.engine_name("burn-cuda"), "Burn")

    def test_find_rs_bin_takes_the_environment_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "my-rs"
            exe.write_text("")
            with mock.patch.dict(burn_backend.os.environ, CROWDGPT_RS_BIN=str(exe)):
                self.assertEqual(burn_backend.find_rs_bin(), str(exe))
            with mock.patch.dict(burn_backend.os.environ, CROWDGPT_RS_BIN=""), \
                 mock.patch.object(burn_backend, "_ROOT", Path(tmp)), \
                 mock.patch.object(burn_backend.shutil, "which", return_value="/usr/bin/crowdgpt-rs") as which:
                self.assertEqual(burn_backend.find_rs_bin(), "/usr/bin/crowdgpt-rs")
            which.assert_called_with("crowdgpt-rs")

    def _session(self, backend, tmp, burn="/bin/burn", rs="/bin/rs", events=None):
        with mock.patch.object(burn_backend, "find_burn_bin", return_value=burn), \
             mock.patch.object(burn_backend, "find_rs_bin", return_value=rs), \
             mock.patch.object(burn_backend.storage, "CHECKPOINT_DIR", Path(tmp)), \
             mock.patch.object(burn_backend.subprocess, "Popen", side_effect=OSError("test")) as popen:
            rc = burn_backend.run_session(backend, server="http://localhost/", token="session-example",
                                          stop_event=None,
                                          emit=lambda ev, data: (events if events is not None else []).append((ev, data)))
        return rc, popen

    def test_rs_session_runs_crowdgpt_rs_with_the_client_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            events = []
            rc, popen = self._session("rs-rocm", tmp, events=events)
            cmd = popen.call_args.args[0]
            self.assertEqual(cmd[:2], ["/bin/rs", "run"])
            self.assertEqual(cmd[cmd.index("--device") + 1], "rocm")
            self.assertEqual(cmd[cmd.index("--state-dir") + 1], tmp)
            self.assertNotIn("session-example", cmd)
            self.assertEqual(popen.call_args.kwargs["env"].get("CROWDGPT_TOKEN"), "session-example")
            self.assertEqual(popen.call_args.kwargs["env"].get("CROWDGPT_CLIENT_VERSION"),
                             burn_backend.launcher.CLIENT_VERSION)
            log = (Path(tmp) / "crowdgpt-rs" / "rs.log").read_text(encoding="utf-8")
            self.assertTrue(log.startswith("$ /bin/rs run"))
            self.assertNotIn("session-example", log)
            self.assertEqual(rc, 3)
            self.assertIn(("log", "Could not start crowdgpt-rs: test"), events)

    def test_burn_session_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, popen = self._session("burn-cuda", tmp)
            cmd = popen.call_args.args[0]
            self.assertEqual(cmd[0], "/bin/burn")
            self.assertNotIn("--state-dir", cmd)
            self.assertNotIn("CROWDGPT_CLIENT_VERSION", popen.call_args.kwargs["env"])
            self.assertTrue((Path(tmp) / "crowdgpt-burn" / "burn.log").is_file())

    def test_missing_rs_binary_says_how_to_point_at_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            events = []
            rc, popen = self._session("rs-cuda", tmp, rs=None, events=events)
            self.assertEqual(rc, 3)
            popen.assert_not_called()
            self.assertTrue(any(ev == "log" and "CROWDGPT_RS_BIN" in data for ev, data in events), events)

    def test_backend_setup_sets_the_rs_runtime(self):
        events = []
        device_state = client.device_state
        old = (device_state.train_backend, device_state.train_device)
        try:
            with mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"), \
                 mock.patch.object(burn_backend, "find_rs_bin", return_value=None), \
                 mock.patch.object(backend_setup.hardware, "detect_training_backend") as detect:
                backend_setup._do_backend_setup("rs-cuda", 0.0, lambda ev, data: events.append((ev, data)))
            detect.assert_not_called()
            self.assertEqual(device_state.train_backend, "RS-CUDA")
            self.assertTrue(any(ev == "log" and "CROWDGPT_RS_BIN" in data for ev, data in events), events)
        finally:
            device_state.train_backend, device_state.train_device = old


class RsArgumentsTest(unittest.TestCase):
    def _parse(self, *argv):
        with mock.patch("sys.argv", ["client.py", *argv]):
            return client.arguments.parse_args()

    def test_backend_option_takes_rs_keys(self):
        for key in ("rs-cuda", "rs-rocm", "rs-metal"):
            self.assertEqual(self._parse("--backend", key).backend, key)

    def test_gpu_pinning_refuses_rs_backends(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            self._parse("--headless", "--gpu", "0", "--backend", "rs-cuda")


if __name__ == "__main__":
    unittest.main()
