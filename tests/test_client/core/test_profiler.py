"""The opt-in round profiler: sections, memory samples, the report and its hotspots.

Standard library only: the device readings are injected as plain functions.

Run:  python3 -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from crowdgpt.client.core import profiler  # noqa: E402

GB = 1024 ** 3


def _report(sections=None, facts=None, peaks=None, steps=None):
    sec = {n: {"calls": c, "seconds": t, "mean_ms": 1000 * t / c, "max_ms": 1000 * t / c} for n, (c, t) in (sections or {}).items()}
    return {"sections": sec, "facts": facts or {}, "peaks": peaks or {}, "steps": steps or {"count": 0}, "wall_seconds": 10.0}


class Sections(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "profile.jsonl"
        self.addCleanup(lambda: setattr(profiler, "_ACTIVE", None))

    def test_off_by_default_and_sections_do_nothing(self):
        self.assertFalse(profiler.active())
        with profiler.section("step"): pass
        profiler.note(blocks=3)
        self.assertIsNone(profiler.begin(path=""))
        self.assertIsNone(profiler.end(None))

    def test_sections_are_counted_and_timed(self):
        p = profiler.begin(path=self.path)
        for _ in range(3):
            with profiler.section("step"):
                with profiler.section("step.forward"): time.sleep(0.01)
        report = profiler.end(p)
        self.assertEqual(report["sections"]["step"]["calls"], 3)
        self.assertGreaterEqual(report["sections"]["step.forward"]["seconds"], 0.03)
        self.assertGreaterEqual(report["sections"]["step"]["seconds"], report["sections"]["step.forward"]["seconds"])
        self.assertEqual(report["steps"]["count"], 3)
        self.assertFalse(profiler.active())

    def test_the_device_is_synchronised_at_both_ends_of_a_section(self):
        calls = []
        p = profiler.begin(path=self.path, sync=lambda: calls.append(1))
        with profiler.section("step"): pass
        profiler.end(p)
        self.assertEqual(len(calls), 2)

    def test_a_failing_probe_never_breaks_training(self):
        def boom(): raise RuntimeError("device lost")
        p = profiler.begin(path=self.path, memory=boom, sync=boom, interval=0.01)
        with profiler.section("step"): pass
        self.assertEqual(profiler.end(p)["sections"]["step"]["calls"], 1)

    def test_an_exception_inside_a_section_still_closes_it(self):
        p = profiler.begin(path=self.path)
        with self.assertRaises(ValueError):
            with profiler.section("step"): raise ValueError
        self.assertEqual(profiler.end(p)["sections"]["step"]["calls"], 1)

    def test_memory_is_sampled_and_peaks_are_kept(self):
        readings = iter([{"allocated": 1 * GB, "reserved": 2 * GB, "device_used": 3 * GB, "device_total": 16 * GB, "rss": GB},
                         {"allocated": 5 * GB, "reserved": 6 * GB, "device_used": 7 * GB, "device_total": 16 * GB, "rss": GB}])
        p = profiler.Profiler(self.path, memory=lambda: next(readings))
        p.sample(); p.sample()
        self.assertEqual((p.peaks["allocated"], p.peaks["reserved"], p.peaks["other"]), (5 * GB, 6 * GB, 1 * GB))

    def test_memory_released_by_this_process_is_not_counted_as_other_programs(self):
        readings = iter([{"reserved": 14 * GB, "device_used": 15 * GB}, {"reserved": 2 * GB, "device_used": 15 * GB}])
        p = profiler.Profiler(self.path, memory=lambda: next(readings))
        p.sample(); p.sample()
        self.assertEqual(p.peaks["other"], 1 * GB)

    def test_the_log_holds_memory_rows_and_one_summary(self):
        p = profiler.begin(path=self.path, memory=lambda: {"allocated": GB, "reserved": GB}, interval=0.01)
        with profiler.section("step"): time.sleep(0.05)
        profiler.note(blocks=24, blocks_on_device=24)
        profiler.end(p)
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        kinds = [r["kind"] for r in rows]
        self.assertEqual((kinds[0], kinds[-1], kinds.count("summary")), ("start", "summary", 1))
        self.assertGreaterEqual(kinds.count("mem"), 2)
        self.assertTrue(any(r.get("in") == "step" for r in rows if r["kind"] == "mem"))
        self.assertEqual(rows[-1]["facts"]["blocks"], 24)

    def test_only_one_profile_runs_at_a_time(self):
        p = profiler.begin(path=self.path)
        self.assertIsNone(profiler.begin(path=self.path))
        profiler.end(p)

    def test_the_report_is_logged_through_emit(self):
        lines = []
        p = profiler.begin(path=self.path)
        with profiler.section("step"): pass
        profiler.end(p, lambda event, text: lines.append((event, text)))
        self.assertTrue(all(event == "log" and text.startswith("[PROFILE]") for event, text in lines))
        self.assertTrue(any(" step " in text for _e, text in lines))
        self.assertIn(str(self.path), lines[-1][1])

    def test_concurrent_sections_notes_and_sampling_stay_thread_safe(self):
        import threading
        errors = []
        stop = threading.Event()
        p = profiler.begin(path=self.path, memory=lambda: {"allocated": GB, "reserved": GB}, interval=0.001)
        self.addCleanup(profiler.end, p)

        def sampler():
            try:
                while not stop.is_set():
                    p.sample()
            except Exception as exc:
                errors.append(exc)

        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        try:
            for i in range(400):
                with profiler.section("step"):
                    with profiler.section("step.forward"):
                        profiler.note(iteration=i)
        finally:
            stop.set()
            th.join(5.0)
        report = profiler.end(p)
        self.assertEqual(errors, [])
        self.assertEqual(report["sections"]["step"]["calls"], 400)
        self.assertEqual(report["sections"]["step.forward"]["calls"], 400)
        self.assertEqual(report["facts"]["iteration"], 399)

    def test_sampler_thread_survives_unexpected_sample_error(self):
        import threading
        calls = []
        recovered = threading.Event()
        p = profiler.Profiler(self.path, memory=lambda: {"allocated": GB}, interval=0.005)
        real_sample = p.sample

        def flaky_sample():
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("unexpected sampler failure")
            res = real_sample()
            if len(calls) >= 3:
                recovered.set()
            return res

        p.sample = flaky_sample
        p.start()
        try:
            self.assertTrue(recovered.wait(2.0), "sampler thread stopped after an exception")
        finally:
            p.finish()
        self.assertGreaterEqual(len(calls), 3)


class NeverBreaksTheRound(unittest.TestCase):
    """A profiler problem must never take a round down nor skip its clean-up (heartbeat, memory)."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.addCleanup(lambda: setattr(profiler, "_ACTIVE", None))
        self.lines = []; self.emit = lambda event, text: self.lines.append(text)

    def test_a_path_that_cannot_be_used_leaves_the_round_unprofiled(self):
        # expanduser() raises when the home folder cannot be found (ntpath, unlike posixpath, never raises for an unknown user)
        with unittest.mock.patch.object(Path, "expanduser", side_effect=RuntimeError("Could not determine home directory.")):
            p = profiler.begin(path="~/p.jsonl", emit=self.emit)
        self.assertIsNone(p); self.assertIsNone(profiler._ACTIVE)
        self.assertTrue(self.lines and self.lines[0].startswith("[PROFILE] off for this round"), self.lines)
        with profiler.section("step"): pass                                          # sections still do nothing

    def test_a_report_that_fails_is_contained(self):
        p = profiler.begin(path=Path(self.tmp.name) / "p.jsonl")
        with profiler.section("step"): pass
        with unittest.mock.patch.object(profiler, "format_report", side_effect=ValueError("boom")):
            self.assertIsNone(profiler.end(p, self.emit))
        self.assertEqual(self.lines, ["[PROFILE] report failed: ValueError: boom"])

    def test_a_log_that_cannot_be_written_is_not_reported_as_written(self):
        blocker = Path(self.tmp.name) / "file"; blocker.write_text("")
        p = profiler.begin(path=blocker / "p.jsonl")                                 # its parent is a file
        with profiler.section("step"): pass
        profiler.end(p, self.emit)
        self.assertFalse(any("written to" in l for l in self.lines), self.lines)
        self.assertTrue(self.lines[-1].startswith(f"[PROFILE] could not write {blocker / 'p.jsonl'}: "), self.lines)

    def test_a_round_that_failed_before_its_first_step_is_still_reported(self):
        # A model build that runs out of memory, a calibration, a multi-GPU round: no `step` section.
        p = profiler.begin(path=Path(self.tmp.name) / "p.jsonl", memory=lambda: {"allocated": GB}, interval=0.01)
        with self.assertRaises(RuntimeError):
            with profiler.section("build"): raise RuntimeError("CUDA out of memory")
        self.assertIsNotNone(profiler.end(p, self.emit))
        self.assertTrue(any(" build " in l for l in self.lines), self.lines)

    def test_a_round_that_timed_nothing_gets_no_report(self):
        path = Path(self.tmp.name) / "p.jsonl"
        p = profiler.begin(path=path, memory=lambda: {"allocated": GB}, interval=0.01)
        self.assertIsNone(profiler.end(p, self.emit))
        self.assertEqual(self.lines, []); self.assertIsNone(profiler._ACTIVE)
        self.assertNotIn('"summary"', path.read_text())


class StepStats(unittest.TestCase):
    def test_slow_steps_are_those_over_twice_the_median_after_warm_up(self):
        stats = profiler._step_stats([9.0, 5.0] + [1.0] * 10 + [3.0])
        self.assertEqual((stats["count"], stats["median_ms"], stats["slow"], stats["slow_seconds"]), (13, 1000.0, 1, 2.0))
        self.assertEqual(stats["first_ms"], 9000.0)

    def test_no_steps(self):
        self.assertEqual(profiler._step_stats([]), {"count": 0})


class Diagnose(unittest.TestCase):
    def test_a_healthy_round_has_no_hotspot(self):
        r = _report({"step": (10, 5.0), "step.forward": (10, 1.5), "step.backward": (10, 3.5), "data": (10, 0.01)},
                    facts={"blocks": 24, "blocks_on_device": 24, "precision": "bf16", "bf16_available": True, "budget_gb": 13.8, "head_on_device": True},
                    peaks={"reserved": 12 * GB, "device_used": 13 * GB, "device_total": 16 * GB, "other": GB})
        self.assertEqual(profiler.diagnose(r), [])

    def test_fp32_on_a_device_that_can_do_bf16(self):
        r = _report(facts={"precision": "fp32", "bf16_available": True, "precision_required": "fp32"})
        self.assertIn("fp32 because the pool required it", profiler.diagnose(r)[0])
        self.assertEqual(profiler.diagnose(_report(facts={"precision": "fp32", "bf16_available": False})), [])

    def test_blocks_streamed_from_ram_and_a_hand_set_limit(self):
        r = _report({"forward.block.ram": (48, 4.8), "step.forward": (2, 6.0)},
                    facts={"blocks": 24, "blocks_on_device": 0, "budget_gb": 3.0, "auto_budget_gb": 13.79, "compiled": False},
                    peaks={"device_total": 16 * GB})
        out = profiler.diagnose(r)
        self.assertIn("24 of 24 blocks run from system RAM", out[0])
        self.assertIn("80% of the forward pass", out[0])
        self.assertIn("none is compiled", out[0])
        self.assertIn("a limit set by hand", out[1])
        self.assertIn("13.79 GB", out[1])

    def test_streamed_blocks_are_compared_with_device_blocks(self):
        r = _report({"forward.block.ram": (10, 1.0), "forward.block.device": (10, 0.1)}, facts={"blocks": 24, "blocks_on_device": 12})
        self.assertIn("100.0 ms in the forward pass against 10.0 ms", profiler.diagnose(r)[0])

    def test_cpu_training_is_not_reported_as_streaming(self):
        self.assertEqual(profiler.diagnose(_report(facts={"blocks": 24, "blocks_on_device": 24, "device_type": "cpu"})), [])

    def test_a_full_device_and_other_programs(self):
        out = profiler.diagnose(_report(peaks={"device_used": 15.4 * GB, "device_total": 15.9 * GB, "other": 5 * GB}))
        self.assertTrue(any("memory was full" in line for line in out))
        self.assertTrue(any("Other programs held up to 5.0 GB" in line for line in out))

    def test_reserved_memory_at_the_budget(self):
        out = profiler.diagnose(_report(facts={"budget_gb": 10.0}, peaks={"reserved": 9.8 * GB}))
        self.assertTrue(any("at or above the 10.00 GB budget" in line for line in out))

    def test_slow_steps_and_loop_shares(self):
        r = _report({"step": (10, 5.0), "data": (10, 2.0), "optimizer": (2, 3.0)},
                    steps={"count": 10, "median_ms": 500.0, "max_ms": 2000.0, "slow": 2, "slow_seconds": 3.0})
        out = profiler.diagnose(r)
        self.assertTrue(any("2 of 10 steps took more than twice the median" in line for line in out))
        self.assertTrue(any("20% of the training loop is reading batches" in line for line in out))
        self.assertTrue(any("30% of the training loop is the optimizer step" in line for line in out))

    def test_head_in_ram(self):
        self.assertTrue(any("output head" in line for line in profiler.diagnose(_report(facts={"head_on_device": False}))))


class Format(unittest.TestCase):
    def test_sections_are_listed_longest_first_with_the_memory_peaks(self):
        r = _report({"step": (10, 5.0), "data": (10, 1.0)}, facts={"budget_gb": 13.79},
                    peaks={"allocated": 2 * GB, "reserved": 3 * GB, "device_used": 4 * GB, "device_total": 16 * GB, "rss": GB},
                    steps={"count": 10, "median_ms": 500.0})
        r["hotspots"] = []
        lines = profiler.format_report(r)
        self.assertIn("10 steps, median step 500 ms", lines[0])
        self.assertIn("allocated 2.00 GB, reserved 3.00 GB, budget 13.79 GB, device 4.00 of 16.0 GB in use", lines[1])
        self.assertLess(next(i for i, l in enumerate(lines) if " step " in l), next(i for i, l in enumerate(lines) if " data " in l))
        self.assertEqual(lines[-1], "[PROFILE] no hotspot found")


if __name__ == "__main__":
    unittest.main()
