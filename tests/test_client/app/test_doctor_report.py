"""Tests for doctor_report modeldata endpoint probing and global state restoration."""
import argparse
import contextlib
import unittest
from unittest import mock

from support.stub_client import client


class DoctorReportTests(unittest.TestCase):
    def _run_report(self, *, endpoint=None, backend="cpu", available=None, gpus=None, vram_gb=0.0, self_test=None):
        response = {"ok": True, "status": 200, "ms": 1, "error": None}
        st = self_test if self_test is not None else {"status": "ok", "detail": "fixture", "bnb8": False}
        args = argparse.Namespace(server="https://example.invalid", backend=backend, vram_gb=vram_gb)
        avail = available if available is not None else {backend: True}
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(client.doctor_probes, "_doctor_package_version", return_value="1.0"))
            stack.enter_context(mock.patch.object(client.doctor_probes, "_doctor_update_probe",
                                                  return_value={"checked": False, "error": ""}))
            stack.enter_context(mock.patch.object(client.doctor_probes, "_doctor_session_probe",
                                                  return_value=({"present": False, "error": None}, None)))
            http_mock = stack.enter_context(mock.patch.object(client.doctor_probes, "_doctor_http_probe",
                                                              return_value=response))
            stack.enter_context(mock.patch.object(client.doctor_probes, "_doctor_self_test", return_value=st))
            stack.enter_context(mock.patch.object(client.hwprobe, "get_available_backends", return_value=avail))
            stack.enter_context(mock.patch.object(client.hwprobe, "_rocm_skip_note", return_value=None))
            if gpus is not None:
                stack.enter_context(mock.patch.object(client.hwprobe, "get_gpu_list", return_value=gpus))
            stack.enter_context(mock.patch.object(
                client.vram_budget, "auto_detect_vram_budget",
                side_effect=lambda: client.device_state.memory_config.__setitem__("ram_gb", 6.0),
            ))
            if endpoint is not None:
                stack.enter_context(mock.patch.object(client.config, "MODELDATA_ENDPOINT", endpoint))
            report = client.doctor_report._doctor_collect_report(args)
        return report, http_mock

    def test_probes_configured_modeldata_endpoint(self):
        custom = "https://mirror.example:8443"
        _, http = self._run_report(endpoint=custom)
        urls = [call.args[0] for call in http.call_args_list]
        self.assertIn(f"{custom}/api/models/{client.config.HF_MODEL_REPO_ID}", urls)
        self.assertFalse(any(u.startswith("https://huggingface.co/") for u in urls), urls)

    def test_restores_device_state_memory_config_and_selftests(self):
        old_backend = client.device_state.train_backend
        old_device = client.device_state.train_device
        old_mem = dict(client.device_state.memory_config)
        old_bnb = client.optim_capability._BNB_SELFTEST
        old_mps = client.optim_capability._MPS_8BIT_SELFTEST
        try:
            client.device_state.train_backend = "CUDA"
            client.device_state.train_device = "sentinel-device"
            client.device_state.memory_config.clear()
            client.device_state.memory_config.update({"ram_gb": 24.0, "auto_gb": 24.0})
            client.optim_capability._BNB_SELFTEST = True
            client.optim_capability._MPS_8BIT_SELFTEST = True

            seen_backend = []
            real_recommend = client.batch_sizing.recommend_batch_size

            def capture_backend(*args, **kwargs):
                seen_backend.append(client.device_state.train_backend)
                client.optim_capability._MPS_8BIT_SELFTEST = False
                return real_recommend(*args, **kwargs)

            with mock.patch.object(client.batch_sizing, "recommend_batch_size", side_effect=capture_backend):
                report, _ = self._run_report(vram_gb=4.0, self_test={"status": "ok", "detail": "ok", "bnb8": False})

            self.assertEqual(seen_backend, ["CPU"], "batch_sizing should see the probed backend, not stale state")
            self.assertEqual(report["backend"]["memory_budget_gb"], 4.0)
            self.assertEqual(client.device_state.train_backend, "CUDA")
            self.assertEqual(client.device_state.train_device, "sentinel-device")
            self.assertEqual(client.device_state.memory_config, {"ram_gb": 24.0, "auto_gb": 24.0})
            self.assertIs(client.optim_capability._BNB_SELFTEST, True)
            self.assertIs(client.optim_capability._MPS_8BIT_SELFTEST, True)
        finally:
            client.device_state.train_backend = old_backend
            client.device_state.train_device = old_device
            client.device_state.memory_config.clear()
            client.device_state.memory_config.update(old_mem)
            client.optim_capability._BNB_SELFTEST = old_bnb
            client.optim_capability._MPS_8BIT_SELFTEST = old_mps

    def test_rocm_doctor_never_runs_inline_bnb_probe_before_or_after_child_verdict(self):
        old_bnb = client.optim_capability._BNB_SELFTEST
        gpus = [{"idx": 0, "name": "AMD GPU", "vram_gb": 16.0, "arch_ok": True, "arch_needed": "gfx1100"}]
        try:
            for self_test, expected_optim in (({"status": "ok", "detail": "ok", "bnb8": False}, "adamw32"),
                                              ({"status": "ok", "detail": "ok", "bnb8": True}, "adamw8bit"),
                                              ({"status": "fail", "detail": "child crashed"}, "adamw32")):
                with self.subTest(self_test=self_test):
                    client.optim_capability._BNB_SELFTEST = None
                    seen_bnb_at_bs = []
                    real_recommend = client.batch_sizing.recommend_batch_size

                    def spy_recommend(*a, **kw):
                        seen_bnb_at_bs.append(client.optim_capability._BNB_SELFTEST)
                        return real_recommend(*a, **kw)

                    with mock.patch.object(client.optim_capability.torch.cuda, "is_available",
                                           side_effect=AssertionError("must not touch GPU inline"),
                                           create=True), \
                         mock.patch.object(client.optim_capability, "has_bitsandbytes", return_value=True), \
                         mock.patch.object(client.batch_sizing, "recommend_batch_size", side_effect=spy_recommend):
                        report, _ = self._run_report(
                            backend="rocm",
                            available={"rocm": True, "cpu": True},
                            gpus=gpus,
                            self_test=self_test,
                        )
                    self.assertEqual(len(seen_bnb_at_bs), 1)
                    self.assertIsNotNone(seen_bnb_at_bs[0], "_BNB_SELFTEST must be set before recommend_batch_size")
                    self.assertIsNone(client.optim_capability._BNB_SELFTEST)
                    self.assertEqual(report["backend"]["selected"], "rocm")
                    self.assertEqual(report["backend"]["optimizer"], expected_optim)
        finally:
            client.optim_capability._BNB_SELFTEST = old_bnb


if __name__ == "__main__":
    unittest.main()
