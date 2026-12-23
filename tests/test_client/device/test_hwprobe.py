"""Subprocess fallback and allocator environment handling in hwprobe."""

from __future__ import annotations

import json
import os
import types
import unittest
from unittest import mock

from support.stub_client import client

hwprobe = client.hwprobe


def _fake_proc(stdout: bytes, returncode: int):
    proc = mock.Mock()
    proc.returncode = returncode
    proc.communicate.return_value = (stdout, None)
    return proc


class HwProbeSubprocessTests(unittest.TestCase):
    def test_falls_back_to_isolated_child_when_default_attempt_gives_no_verdict(self):
        verdict = {"available": {"cpu": True, "cuda": False}, "gpus": [], "preferred": "cpu"}
        for first_rc in (0, 1):
            with self.subTest(first_rc=first_rc):
                seen_cmds = []
                procs = [
                    _fake_proc(b"", first_rc),
                    _fake_proc(b"@@HW@@" + json.dumps(verdict).encode("utf-8") + b"\n", 0),
                ]

                def fake_popen(cmd, seen_cmds=seen_cmds, procs=procs, **kwargs):
                    seen_cmds.append(list(cmd))
                    return procs[len(seen_cmds) - 1]

                with (
                    mock.patch.object(hwprobe.subprocess, "Popen", side_effect=fake_popen),
                    mock.patch.dict(hwprobe._HW_PROBE, {"exit": None}),
                ):
                    got = hwprobe._hw_probe_subprocess(timeout_s=10)
                    self.assertEqual(hwprobe._HW_PROBE["exit"], 0)

                self.assertEqual(got, verdict)
                self.assertEqual(len(seen_cmds), 2)
                self.assertNotIn("-I", seen_cmds[0])
                self.assertIn("-I", seen_cmds[1])

    def test_does_not_retry_with_isolated_child_after_fatal_crash(self):
        for crash_code in (-11, 0xC0000005):
            with (
                self.subTest(returncode=crash_code),
                mock.patch.object(hwprobe.subprocess, "Popen", return_value=_fake_proc(b"", crash_code)) as popen,
                mock.patch.dict(hwprobe._HW_PROBE, {"exit": None}),
            ):
                got = hwprobe._hw_probe_subprocess(timeout_s=10)
                self.assertIsNone(got)
                self.assertEqual(popen.call_count, 1)
                self.assertEqual(hwprobe._HW_PROBE["exit"], crash_code)

    def test_returns_none_when_both_default_and_isolated_attempts_give_no_verdict(self):
        procs = [_fake_proc(b"", 1), _fake_proc(b"not-a-verdict\n", 2)]
        with (
            mock.patch.object(hwprobe.subprocess, "Popen", side_effect=procs) as popen,
            mock.patch.dict(hwprobe._HW_PROBE, {"exit": None}),
        ):
            got = hwprobe._hw_probe_subprocess(timeout_s=10)
            self.assertIsNone(got)
            self.assertEqual(popen.call_count, 2)
            self.assertEqual(hwprobe._HW_PROBE["exit"], 2)

    def test_allocator_conf_forwarding_never_injects_expandable_segments_true(self):
        verdict = b'@@HW@@{"available": {"cpu": true}}\n'

        def capture_cfg(env_patch, hip):
            seen = []

            def fake_popen(cmd, **kwargs):
                seen.append(json.loads(cmd[-1]))
                return _fake_proc(verdict, 0)

            clean_env = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
            clean_env.update(env_patch)
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.dict(hwprobe._HW_PROBE, {"exit": None}),
                mock.patch.object(hwprobe.torch, "version", types.SimpleNamespace(hip=hip, cuda=None)),
                mock.patch.object(hwprobe.subprocess, "Popen", side_effect=fake_popen),
            ):
                hwprobe._hw_probe_subprocess(timeout_s=10)
            return seen[0]["env"]

        non_rocm_unset = capture_cfg({}, hip=None)
        self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", non_rocm_unset)

        non_rocm_empty = capture_cfg({"PYTORCH_CUDA_ALLOC_CONF": ""}, hip=None)
        self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", non_rocm_empty)

        rocm_unset = capture_cfg({}, hip="7.2.0")
        self.assertEqual(rocm_unset.get("PYTORCH_CUDA_ALLOC_CONF"), "expandable_segments:False")

        rocm_empty = capture_cfg({"PYTORCH_CUDA_ALLOC_CONF": ""}, hip="7.2.0")
        self.assertEqual(rocm_empty.get("PYTORCH_CUDA_ALLOC_CONF"), "expandable_segments:False")

        explicit = capture_cfg({"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"}, hip="7.2.0")
        self.assertEqual(explicit.get("PYTORCH_CUDA_ALLOC_CONF"), "max_split_size_mb:128")


if __name__ == "__main__":
    unittest.main()
