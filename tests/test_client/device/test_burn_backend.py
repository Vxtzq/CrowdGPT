"""Burn backends exposed by the normal client."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import client

burn_backend = client.burn_backend
backend_setup = client.backend_setup


class BurnBackendTest(unittest.TestCase):
    def test_v17_is_explicit_and_credentials_stay_out_of_command_log(self):
        for enabled, anonymous in [("0", False), ("1", False), ("1", True)]:
            with (
                self.subTest(enabled=enabled, anonymous=anonymous),
                tempfile.TemporaryDirectory() as tmp,
                mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"),
                mock.patch.object(burn_backend.storage, "CHECKPOINT_DIR", Path(tmp)),
                mock.patch.dict(burn_backend.os.environ, CROWDGPT_BURN_V17=enabled, CROWDGPT_TOKEN="old"),
                mock.patch.object(burn_backend.subprocess, "Popen", side_effect=OSError("test")) as popen,
            ):
                burn_backend.run_session(
                    "burn-cuda",
                    server="http://localhost",
                    token="session-example",
                    anon=anonymous,
                    stop_event=None,
                    emit=lambda *_: None,
                )
                cmd = popen.call_args.args[0]
                self.assertEqual("--v17" in cmd, enabled == "1")
                self.assertEqual("--anon" in cmd, anonymous)
                self.assertEqual(
                    popen.call_args.kwargs["env"].get("CROWDGPT_TOKEN"), None if anonymous else "session-example"
                )
                self.assertNotIn("session-example", cmd)
                log = (Path(tmp) / "crowdgpt-burn" / "burn.log").read_text(encoding="utf-8")
                self.assertNotIn("session-example", log)

    def test_no_binary_means_no_burn_entries(self):
        with (
            mock.patch.object(burn_backend, "find_burn_bin", return_value=None),
            mock.patch.object(burn_backend, "torch_available", return_value=True),
        ):
            self.assertEqual(burn_backend.available_backends({"available": {"cuda": True}}), {})
            self.assertEqual(burn_backend.with_available({"cpu": True}, {}), {"cpu": True})

    def test_flash_without_torch_greys_pytorch_backends(self):
        with (
            mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"),
            mock.patch.object(burn_backend, "torch_available", return_value=False),
            mock.patch.object(burn_backend.sys, "platform", "linux"),
            mock.patch.object(burn_backend, "_has_nvidia", return_value=True),
            mock.patch.object(burn_backend, "_has_amd", return_value=False),
        ):
            out = burn_backend.with_available(
                {"cpu": True, "cuda": True, "rocm": True, "mps": True, "xpu": True, "directml": True}, {}
            )
            self.assertTrue(out["burn-cuda"])
            self.assertTrue(out["burn-vulkan"])
            for key in ("cpu", "cuda", "rocm", "mps", "xpu", "directml"):
                self.assertFalse(out[key], key)
            probe = burn_backend.burn_only_probe()
            self.assertEqual(probe["preferred"], "burn-cuda")
            self.assertFalse(probe["available"]["cuda"])
            self.assertTrue(probe["available"]["burn-cuda"])

    def test_macos_exposes_burn_metal(self):
        with (
            mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"),
            mock.patch.object(burn_backend.sys, "platform", "darwin"),
        ):
            out = burn_backend.available_backends()
        self.assertTrue(out["burn-metal"])
        self.assertFalse(out["burn-cuda"])

    def test_nvidia_exposes_cuda_and_vulkan(self):
        with (
            mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"),
            mock.patch.object(burn_backend.sys, "platform", "linux"),
            mock.patch.object(burn_backend, "_has_nvidia", return_value=True),
            mock.patch.object(burn_backend, "_has_amd", return_value=False),
        ):
            out = burn_backend.available_backends({"available": {"cuda": True}})
        self.assertTrue(out["burn-cuda"])
        self.assertTrue(out["burn-vulkan"])
        self.assertFalse(out["burn-metal"])

    def test_burn_layout_choices(self):
        self.assertEqual(burn_backend.burn_layout("cuda", 0), "head")
        self.assertEqual(burn_backend.burn_layout("vulkan", 0), "max")
        self.assertEqual(burn_backend.burn_layout("vulkan", 2), "max")
        self.assertEqual(burn_backend.burn_layout("metal", 0), "max")

    def test_amd_linux_exposes_rocm_and_vulkan(self):
        with (
            mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"),
            mock.patch.object(burn_backend.sys, "platform", "linux"),
            mock.patch.object(burn_backend, "_has_nvidia", return_value=False),
            mock.patch.object(burn_backend, "_has_amd", return_value=True),
        ):
            out = burn_backend.available_backends({"available": {"rocm": True}})
        self.assertTrue(out["burn-rocm"])
        self.assertTrue(out["burn-vulkan"])

    def test_backend_setup_sets_burn_runtime_without_touching_torch(self):
        events = []
        device_state = client.device_state
        old = (device_state.train_backend, device_state.train_device)
        try:
            with (
                mock.patch.object(burn_backend, "find_burn_bin", return_value="/bin/burn"),
                mock.patch.object(backend_setup.hardware, "detect_training_backend") as detect,
            ):
                backend_setup._do_backend_setup("burn-cuda", 0.0, lambda ev, data: events.append((ev, data)))
            detect.assert_not_called()
            self.assertEqual(device_state.train_backend, "BURN-CUDA")
            self.assertIsNone(device_state.train_device)
            self.assertTrue(any(ev == "meta" for ev, _ in events))
        finally:
            device_state.train_backend, device_state.train_device = old

    def test_line_parser_emits_status_train_progress_and_preview(self):
        events = []
        p = burn_backend._LineParser(lambda ev, data: events.append((ev, data)))
        p.handle("12:00:00 [INFO] [status] training")
        p.handle("12:00:01 [INFO] [train] step 3/100 loss=2.345 tps=1234 left=12.5m")
        p.handle("12:00:02 [INFO] [progress] 50.0% (10.0/20.0 MB)")
        p.handle(
            '12:00:03 [INFO] [preview] {"step": 3, "cards": [{"context_ids": [1, 2], "target_id": 3, "pred_id": 3, "prob": 0.5}]}'
        )
        kinds = [ev for ev, _ in events]
        self.assertEqual(kinds, ["status", "stats", "overlay_progress", "model_preview"])
        self.assertEqual(events[1][1]["step"], 3)
        self.assertEqual(events[1][1]["tps"], 1234.0)
        self.assertTrue(events[3][1]["cards"][0]["match"])


if __name__ == "__main__":
    unittest.main()
