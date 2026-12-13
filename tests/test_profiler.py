"""The opt-in round profiler: sections, memory samples, the report and its hotspots.

The profiler lives in client.py, which is imported with torch, numpy and requests replaced by stubs
(the loader of test_coordinator_rejected), so this runs with the standard library only: the device
readings are injected as plain functions.

Run:  python3 -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_coordinator_rejected as _base  # noqa: E402

client = _base.client

GB = 1024 ** 3


def _report(sections=None, facts=None, peaks=None, steps=None):
    sec = {n: {"calls": c, "seconds": t, "mean_ms": 1000 * t / c, "max_ms": 1000 * t / c} for n, (c, t) in (sections or {}).items()}
    return {"sections": sec, "facts": facts or {}, "peaks": peaks or {}, "steps": steps or {"count": 0}, "wall_seconds": 10.0}


class Sections(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "profile.jsonl"
        self.addCleanup(lambda: setattr(client, "_PROFILE_ACTIVE", None))

    def test_off_by_default_and_sections_do_nothing(self):
        self.assertFalse(client.profile_active())
        with client.profile_section("step"): pass
        client.profile_note(blocks=3)
        self.assertIsNone(client.profile_begin(path=""))
        self.assertIsNone(client.profile_end(None))

    def test_sections_are_counted_and_timed(self):
        p = client.profile_begin(path=self.path)
        for _ in range(3):
            with client.profile_section("step"):
                with client.profile_section("step.forward"): time.sleep(0.01)
        report = client.profile_end(p)
        self.assertEqual(report["sections"]["step"]["calls"], 3)
        self.assertGreaterEqual(report["sections"]["step.forward"]["seconds"], 0.03)
        self.assertGreaterEqual(report["sections"]["step"]["seconds"], report["sections"]["step.forward"]["seconds"])
        self.assertEqual(report["steps"]["count"], 3)
        self.assertFalse(client.profile_active())

    def test_the_device_is_synchronised_at_both_ends_of_a_section(self):
        calls = []
        p = client.profile_begin(path=self.path, sync=lambda: calls.append(1))
        with client.profile_section("step"): pass
        client.profile_end(p)
        self.assertEqual(len(calls), 2)

    def test_a_failing_probe_never_breaks_training(self):
        def boom(): raise RuntimeError("device lost")
        p = client.profile_begin(path=self.path, memory=boom, sync=boom, interval=0.01)
        with client.profile_section("step"): pass
        self.assertEqual(client.profile_end(p)["sections"]["step"]["calls"], 1)

    def test_an_exception_inside_a_section_still_closes_it(self):
        p = client.profile_begin(path=self.path)
        with self.assertRaises(ValueError):
            with client.profile_section("step"): raise ValueError
        self.assertEqual(client.profile_end(p)["sections"]["step"]["calls"], 1)

    def test_memory_is_sampled_and_peaks_are_kept(self):
        readings = iter([{"allocated": 1 * GB, "reserved": 2 * GB, "device_used": 3 * GB, "device_total": 16 * GB, "rss": GB},
                         {"allocated": 5 * GB, "reserved": 6 * GB, "device_used": 7 * GB, "device_total": 16 * GB, "rss": GB}])
        p = client.Profiler(self.path, memory=lambda: next(readings))
        p.sample(); p.sample()
        self.assertEqual((p.peaks["allocated"], p.peaks["reserved"], p.peaks["other"]), (5 * GB, 6 * GB, 1 * GB))

    def test_memory_released_by_this_process_is_not_counted_as_other_programs(self):
        readings = iter([{"reserved": 14 * GB, "device_used": 15 * GB}, {"reserved": 2 * GB, "device_used": 15 * GB}])
        p = client.Profiler(self.path, memory=lambda: next(readings))
        p.sample(); p.sample()
        self.assertEqual(p.peaks["other"], 1 * GB)

    def test_the_log_holds_memory_rows_and_one_summary(self):
        p = client.profile_begin(path=self.path, memory=lambda: {"allocated": GB, "reserved": GB}, interval=0.01)
        with client.profile_section("step"): time.sleep(0.05)
        client.profile_note(blocks=24, blocks_on_device=24)
        client.profile_end(p)
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        kinds = [r["kind"] for r in rows]
        self.assertEqual((kinds[0], kinds[-1], kinds.count("summary")), ("start", "summary", 1))
        self.assertGreaterEqual(kinds.count("mem"), 2)
        self.assertTrue(any(r.get("in") == "step" for r in rows if r["kind"] == "mem"))
        self.assertEqual(rows[-1]["facts"]["blocks"], 24)

    def test_only_one_profile_runs_at_a_time(self):
        p = client.profile_begin(path=self.path)
        self.assertIsNone(client.profile_begin(path=self.path))
        client.profile_end(p)

    def test_the_report_is_logged_through_emit(self):
        lines = []
        p = client.profile_begin(path=self.path)
        with client.profile_section("step"): pass
        client.profile_end(p, lambda event, text: lines.append((event, text)))
        self.assertTrue(all(event == "log" and text.startswith("[PROFILE]") for event, text in lines))
        self.assertTrue(any(" step " in text for _e, text in lines))
        self.assertIn(str(self.path), lines[-1][1])


class StepStats(unittest.TestCase):
    def test_slow_steps_are_those_over_twice_the_median_after_warm_up(self):
        stats = client._profile_step_stats([9.0, 5.0] + [1.0] * 10 + [3.0])
        self.assertEqual((stats["count"], stats["median_ms"], stats["slow"], stats["slow_seconds"]), (13, 1000.0, 1, 2.0))
        self.assertEqual(stats["first_ms"], 9000.0)

    def test_no_steps(self):
        self.assertEqual(client._profile_step_stats([]), {"count": 0})


class Diagnose(unittest.TestCase):
    def test_a_healthy_round_has_no_hotspot(self):
        r = _report({"step": (10, 5.0), "step.forward": (10, 1.5), "step.backward": (10, 3.5), "data": (10, 0.01)},
                    facts={"blocks": 24, "blocks_on_device": 24, "precision": "bf16", "bf16_available": True, "budget_gb": 13.8, "head_on_device": True},
                    peaks={"reserved": 12 * GB, "device_used": 13 * GB, "device_total": 16 * GB, "other": GB})
        self.assertEqual(client.profile_diagnose(r), [])

    def test_fp32_on_a_device_that_can_do_bf16(self):
        r = _report(facts={"precision": "fp32", "bf16_available": True, "precision_required": "fp32"})
        self.assertIn("fp32 because the pool required it", client.profile_diagnose(r)[0])
        self.assertEqual(client.profile_diagnose(_report(facts={"precision": "fp32", "bf16_available": False})), [])

    def test_blocks_streamed_from_ram_and_a_hand_set_limit(self):
        r = _report({"forward.block.ram": (48, 4.8), "step.forward": (2, 6.0)},
                    facts={"blocks": 24, "blocks_on_device": 0, "budget_gb": 3.0, "auto_budget_gb": 13.79, "compiled": False},
                    peaks={"device_total": 16 * GB})
        out = client.profile_diagnose(r)
        self.assertIn("24 of 24 blocks run from system RAM", out[0])
        self.assertIn("80% of the forward pass", out[0])
        self.assertIn("none is compiled", out[0])
        self.assertIn("a limit set by hand", out[1])
        self.assertIn("13.79 GB", out[1])

    def test_streamed_blocks_are_compared_with_device_blocks(self):
        r = _report({"forward.block.ram": (10, 1.0), "forward.block.device": (10, 0.1)}, facts={"blocks": 24, "blocks_on_device": 12})
        self.assertIn("100.0 ms in the forward pass against 10.0 ms", client.profile_diagnose(r)[0])

    def test_cpu_training_is_not_reported_as_streaming(self):
        self.assertEqual(client.profile_diagnose(_report(facts={"blocks": 24, "blocks_on_device": 24, "device_type": "cpu"})), [])

    def test_a_full_device_and_other_programs(self):
        out = client.profile_diagnose(_report(peaks={"device_used": 15.4 * GB, "device_total": 15.9 * GB, "other": 5 * GB}))
        self.assertTrue(any("memory was full" in line for line in out))
        self.assertTrue(any("Other programs held up to 5.0 GB" in line for line in out))

    def test_reserved_memory_at_the_budget(self):
        out = client.profile_diagnose(_report(facts={"budget_gb": 10.0}, peaks={"reserved": 9.8 * GB}))
        self.assertTrue(any("at or above the 10.00 GB budget" in line for line in out))

    def test_slow_steps_and_loop_shares(self):
        r = _report({"step": (10, 5.0), "data": (10, 2.0), "optimizer": (2, 3.0)},
                    steps={"count": 10, "median_ms": 500.0, "max_ms": 2000.0, "slow": 2, "slow_seconds": 3.0})
        out = client.profile_diagnose(r)
        self.assertTrue(any("2 of 10 steps took more than twice the median" in line for line in out))
        self.assertTrue(any("20% of the training loop is reading batches" in line for line in out))
        self.assertTrue(any("30% of the training loop is the optimizer step" in line for line in out))

    def test_head_in_ram(self):
        self.assertTrue(any("output head" in line for line in client.profile_diagnose(_report(facts={"head_on_device": False}))))


class Format(unittest.TestCase):
    def test_sections_are_listed_longest_first_with_the_memory_peaks(self):
        r = _report({"step": (10, 5.0), "data": (10, 1.0)}, facts={"budget_gb": 13.79},
                    peaks={"allocated": 2 * GB, "reserved": 3 * GB, "device_used": 4 * GB, "device_total": 16 * GB, "rss": GB},
                    steps={"count": 10, "median_ms": 500.0})
        r["hotspots"] = []
        lines = client.profile_format_report(r)
        self.assertIn("10 steps, median step 500 ms", lines[0])
        self.assertIn("allocated 2.00 GB, reserved 3.00 GB, budget 13.79 GB, device 4.00 of 16.0 GB in use", lines[1])
        self.assertLess(next(i for i, l in enumerate(lines) if " step " in l), next(i for i, l in enumerate(lines) if " data " in l))
        self.assertEqual(lines[-1], "[PROFILE] no hotspot found")


class Wiring(unittest.TestCase):
    """The wrappers in client.py: the option, the env var, the names the report is built from."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "profile.jsonl"
        self.addCleanup(lambda: setattr(client, "_PROFILE_ACTIVE", None))

    def _fake_model(self, n_blocks, on_device):
        m = types.SimpleNamespace(main_device=types.SimpleNamespace(type="cuda"), blocks=[object()] * n_blocks, gpu_layer_set=set(on_device),
                                  freqs_cos_main=None, freqs_sin_main=None, cache_streamed_params=False)
        return m

    def test_profile_log_option_and_env_var(self):
        self.assertEqual(client.PROFILE_ENV_VAR, "CROWDGPT_PROFILE_LOG")
        with mock.patch.dict(os.environ), mock.patch.object(sys, "argv", ["client.py", "--profile-log", "p.jsonl"]):
            self.assertEqual(client.parse_args().profile_log, "p.jsonl")
        with mock.patch.dict(os.environ), mock.patch.object(sys, "argv", ["client.py"]):
            self.assertIsNone(client.parse_args().profile_log)

    def test_the_env_var_turns_it_on(self):
        with mock.patch.dict(os.environ, {client.PROFILE_ENV_VAR: str(self.path)}):
            p = client.profile_begin()
        self.assertIsNotNone(p)
        client.profile_end(p)
        with mock.patch.dict(os.environ, {client.PROFILE_ENV_VAR: ""}):
            self.assertIsNone(client.profile_begin())

    def test_blocks_are_timed_by_where_they_live(self):
        p = client.profile_begin(path=self.path)
        model = self._fake_model(4, on_device={0, 1})
        client.SotaGPT.run_blocks(model, object())
        report = client.profile_end(p)
        self.assertEqual((report["sections"]["forward.block.device"]["calls"], report["sections"]["forward.block.ram"]["calls"]), (2, 2))

    def test_run_blocks_without_a_profile_records_nothing(self):
        client.SotaGPT.run_blocks(self._fake_model(2, on_device={0}), object())
        self.assertFalse(client.profile_active())

    def test_cpu_and_memory_probes_never_raise(self):
        cpu = types.SimpleNamespace(type="cpu")
        client.profile_device_sync(cpu)
        self.assertLessEqual(set(client.profile_memory_snapshot(cpu)), {"rss"})


class RoundSafety(unittest.TestCase):
    """Profiling never takes a round down, and a round that never trained leaves no report."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "profile.jsonl"
        self.addCleanup(lambda: setattr(client, "_PROFILE_ACTIVE", None))
        self.lines = []
        self.emit = lambda event, text: self.lines.append((event, text))

    def test_a_profiler_that_cannot_start_gives_none_and_one_line(self):
        with mock.patch.dict(os.environ, {client.PROFILE_ENV_VAR: "~nosuchuser_crowdgpt/p.jsonl"}):
            self.assertIsNone(client._round_profile_begin(self.emit))
        self.assertFalse(client.profile_active())
        self.assertEqual(len(self.lines), 1)
        self.assertEqual(self.lines[0][0], "log")
        self.assertIn("[PROFILE] profiling is off for this round", self.lines[0][1])

    def test_a_round_helper_with_the_profiler_off_does_nothing(self):
        with mock.patch.dict(os.environ, {client.PROFILE_ENV_VAR: ""}):
            self.assertIsNone(client._round_profile_begin(self.emit))
        self.assertIsNone(client._round_profile_end(None, self.emit))
        self.assertEqual(self.lines, [])

    def test_the_round_helper_starts_a_profiler_when_asked(self):
        with mock.patch.dict(os.environ, {client.PROFILE_ENV_VAR: str(self.path)}):
            prof = client._round_profile_begin(self.emit)
        self.assertIsNotNone(prof)
        client._round_profile_end(prof, self.emit)
        self.assertFalse(client.profile_active())

    def test_an_error_while_ending_is_contained_and_logged(self):
        with mock.patch.dict(os.environ, {client.PROFILE_ENV_VAR: str(self.path)}):
            prof = client._round_profile_begin(self.emit)
        with mock.patch.object(prof, "finish", side_effect=RuntimeError("boom")):
            client._round_profile_end(prof, self.emit)   # must not raise
        self.assertFalse(client.profile_active())
        self.assertTrue(any("boom" in text for _e, text in self.lines))
        broken = mock.Mock(); broken.finish.side_effect = ValueError("bad")
        client._round_profile_end(broken, mock.Mock(side_effect=OSError("emit down")))   # not even a failing emit

    def test_a_failed_write_is_reported_as_such(self):
        bad = Path(self.tmp.name) / "afile" / "p.jsonl"
        (Path(self.tmp.name) / "afile").write_text("not a directory")
        p = client.profile_begin(path=bad)
        with client.profile_section("step"): pass
        client.profile_end(p, self.emit)
        texts = [t for _e, t in self.lines]
        self.assertTrue(any(t.startswith("[PROFILE] could not write ") and str(bad) in t for t in texts))
        self.assertFalse(any("written to" in t for t in texts))

    def test_a_write_error_of_any_kind_is_contained(self):
        p = client.Profiler(self.path)
        with mock.patch("builtins.open", side_effect=RuntimeError("odd")):
            p._arm(); p._write({"kind": "x"})
        self.assertIn("odd", p.write_error)

    def test_no_step_means_no_report_and_no_rows(self):
        p = client.profile_begin(path=self.path, memory=lambda: {"rss": GB}, interval=0.01)
        time.sleep(0.05)
        with client.profile_section("build"): pass
        report = client.profile_end(p, self.emit)
        self.assertEqual(report["steps"]["count"], 0)
        self.assertEqual(self.lines, [])
        self.assertFalse(self.path.exists())

    def test_rows_held_back_before_the_first_step_are_kept_in_order(self):
        p = client.profile_begin(path=self.path, memory=lambda: {"rss": GB}, interval=0.01)
        time.sleep(0.05)
        with client.profile_section("step"): pass
        client.profile_end(p, self.emit)
        kinds = [json.loads(l)["kind"] for l in self.path.read_text().splitlines()]
        self.assertEqual((kinds[0], kinds[-1]), ("start", "summary"))
        self.assertIn("mem", kinds)
        self.assertTrue(any(t.startswith("[PROFILE] written to") for _e, t in self.lines))

    def test_the_wrapper_starts_inside_the_guarded_block_and_ends_before_the_heartbeat_closes(self):
        text = (Path(__file__).resolve().parent.parent / "client.py").read_text(encoding="utf-8")
        start = text.index("\ndef run_single_round_wrapper(")
        src = text[start:text.index("\ndef _gpu_preflight(", start)]
        begin = src.index("_round_profile_begin(emit)")
        self.assertGreater(begin, src.index("\n    try:\n"))
        self.assertLess(src.index("hb.start()"), src.index("\n    try:\n"))
        self.assertNotIn("profile_begin(", src.replace("_round_profile_begin(", ""))
        self.assertNotIn("profile_end(", src.replace("_round_profile_end(", ""))
        self.assertLess(src.index("_round_profile_end(prof, emit)"), src.index("rejected = hb.close()"))
        self.assertGreater(src.index("_round_profile_end(prof, emit)"), src.index("finally:"))


if __name__ == "__main__":
    unittest.main()
