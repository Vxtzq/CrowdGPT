"""Opt-in profile of a round: time per section, memory over time, and what is slowing training down.

Off by default, and then `section()` costs one global lookup. Turned on with `--profile-log PATH`
(or CROWDGPT_PROFILE_LOG), a round writes JSON lines to PATH and logs a report when it ends:

  * `section` rows are summed in the report: calls, total, mean and longest time of every named
    part of a step (reading a batch, forward, each block on the device or streamed from RAM, the
    loss, backward, the optimizer step);
  * `mem` rows, one per second: memory this process holds on the device, what the device has in
    use in total, the planned budget, and the process's RAM;
  * one `summary` row with the report, including the hotspots `diagnose` found.

Timing a device needs a wait for its queue at both ends of a section, so a profiled round is a
little slower than a normal one; the report says by how much the step count was affected only
through its own totals. Standard library only: the device readings are passed in as functions
(device/memory_probe.py).
"""

import json, os, statistics, threading, time
from pathlib import Path


ENV_VAR = "CROWDGPT_PROFILE_LOG"
GB = 1024**3
_ACTIVE = None


class _NoSection:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NO_SECTION = _NoSection()


def section(name):
    """`with profiler.section("step.forward"):` times the block when a profile is running."""
    p = _ACTIVE
    return _NO_SECTION if p is None else _Section(p, name)


def note(**facts):
    """Record facts about the round (placement, precision, budget) for the report."""
    p = _ACTIVE
    if p is not None:
        p.facts.update({k: v for k, v in facts.items() if v is not None})


def active():
    return _ACTIVE is not None


class _Section:
    __slots__ = ("p", "name", "t0")

    def __init__(self, p, name):
        self.p = p
        self.name = name

    def __enter__(self):
        self.p._sync()
        self.p._stack.append(self.name)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.p._sync()
        dt = time.perf_counter() - self.t0
        if self.p._stack and self.p._stack[-1] == self.name:
            self.p._stack.pop()
        self.p._add(self.name, dt)
        return False


class Profiler:
    STEP = "step"  # the section whose durations are kept one by one, to find slow steps
    MAX_STEPS = 100_000

    def __init__(self, path, memory=None, sync=None, interval=1.0):
        self.path = Path(path).expanduser()
        self.memory = memory
        self.sync = sync
        self.interval = float(interval)
        self.facts = {}
        self.sections = {}
        self.steps = []
        self.peaks = {}
        self.samples = 0
        self._stack = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.started = time.perf_counter()
        self.finished = False
        self.write_error = None

    def _sync(self):
        if self.sync is not None:
            try:
                self.sync()
            except Exception:
                pass

    def _add(self, name, seconds):
        with self._lock:
            s = self.sections.get(name)
            if s is None:
                s = self.sections[name] = [0, 0.0, 0.0]
            s[0] += 1
            s[1] += seconds
            if seconds > s[2]:
                s[2] = seconds
            if name == self.STEP and len(self.steps) < self.MAX_STEPS:
                self.steps.append(seconds)

    def _write(self, row):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        except Exception as e:
            if self.write_error is None:
                self.write_error = f"{type(e).__name__}: {e}"

    def sample(self):
        """Read the memory once: a `mem` row, and the running peaks."""
        if self.memory is None:
            return None
        try:
            m = dict(self.memory() or {})
        except Exception:
            return None
        if not m:
            return None
        if "device_used" in m and "reserved" in m:
            m["other"] = max(0, m["device_used"] - m["reserved"])
        with self._lock:
            self.samples += 1
            # Memory this process has released can stay counted as "in use" by the device (seen on
            # ROCm), which would look like another program's. So what others hold is only trusted
            # while this process is at its own high-water mark.
            at_high_water = m.get("reserved", 0) >= 0.98 * self.peaks.get("reserved", 0)
            for k, v in m.items():
                if k == "other" and not at_high_water:
                    continue
                if isinstance(v, (int, float)) and v > self.peaks.get(k, 0):
                    self.peaks[k] = v
            where = self._stack[-1] if self._stack else None
        self._write({"kind": "mem", "t": round(time.perf_counter() - self.started, 3), "in": where, **m})
        return m

    def start(self):
        self._write({"kind": "start", "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        if self.memory is not None:

            def run():
                while not self._stop.wait(self.interval):
                    self.sample()

            self.sample()
            self._thread = threading.Thread(target=run, daemon=True, name="crowdgpt-profiler")
            self._thread.start()
        return self

    def finish(self):
        """Stop sampling and return the report (also written as the `summary` row)."""
        if self.finished:
            return None
        self.finished = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(self.interval + 2)
        self.sample()
        wall = time.perf_counter() - self.started
        with self._lock:
            sections = {
                n: {
                    "calls": c,
                    "seconds": round(t, 6),
                    "mean_ms": round(1000 * t / c, 3),
                    "max_ms": round(1000 * mx, 3),
                }
                for n, (c, t, mx) in self.sections.items()
            }
            steps = list(self.steps)
            peaks = dict(self.peaks)
            facts = dict(self.facts)
        report = {
            "kind": "summary",
            "wall_seconds": round(wall, 3),
            "sections": sections,
            "peaks": peaks,
            "facts": facts,
            "samples": self.samples,
            "steps": _step_stats(steps),
        }
        report["hotspots"] = diagnose(report)
        self._write(report)
        return report


def _step_stats(steps):
    if not steps:
        return {"count": 0}
    body = steps[2:] if len(steps) > 4 else steps  # the first steps include compilation and warm-up
    median = statistics.median(body)
    slow = [s for s in body if s > 2 * median]
    return {
        "count": len(steps),
        "median_ms": round(1000 * median, 3),
        "first_ms": round(1000 * steps[0], 3),
        "max_ms": round(1000 * max(body), 3),
        "slow": len(slow),
        "slow_seconds": round(sum(slow) - len(slow) * median, 3),
    }


def _share(sections, name, of):
    a = sections.get(name, {}).get("seconds", 0.0)
    b = sections.get(of, {}).get("seconds", 0.0)
    return (a / b) if b > 0 else 0.0


def diagnose(report):
    """What is slowing this round down, most important first: a list of sentences."""
    sec = report.get("sections", {})
    facts = report.get("facts", {})
    peaks = report.get("peaks", {})
    out = []
    blocks = int(facts.get("blocks") or 0)
    on_device = int(facts.get("blocks_on_device") or 0)
    budget = facts.get("budget_gb")
    auto = facts.get("auto_budget_gb")
    total = peaks.get("device_total")
    gpu = sec.get("forward.block.device")
    ram = sec.get("forward.block.ram")
    if facts.get("precision") == "fp32" and facts.get("bf16_available"):
        out.append(
            "The task was trained in fp32"
            + (" because the pool required it" if facts.get("precision_required") == "fp32" else "")
            + "; this device can do bf16, which is several times faster and needs about half the memory."
        )
    if blocks and on_device < blocks and facts.get("device_type") != "cpu":
        line = f"{blocks - on_device} of {blocks} blocks run from system RAM instead of the device"
        if ram and gpu and gpu["calls"]:
            line += f"; one of them takes {ram['mean_ms']:.1f} ms in the forward pass against {gpu['mean_ms']:.1f} ms for a block on the device"
        elif ram:
            line += f"; they take {100 * _share(sec, 'forward.block.ram', 'step.forward'):.0f}% of the forward pass"
        if facts.get("compiled") is False:
            line += "; none is compiled"
        out.append(line + ".")
        if budget is not None:
            why = f"The memory budget is {budget:.2f} GB"
            if auto is not None and budget < auto - 0.05:
                why += f", a limit set by hand (--vram-gb or the VRAM setting); the automatic budget would be {auto:.2f} GB"
            if total:
                why += f"; the device has {total / GB:.1f} GB"
            out.append(why + ".")
    if facts.get("head_on_device") is False and facts.get("device_type") != "cpu":
        out.append(
            "The output head (the embedding matrix) is kept in system RAM, so the loss is computed from weights copied to the device at every step."
        )
    used = peaks.get("device_used", 0)
    if total and used >= 0.95 * total:
        out.append(
            f"The device's memory was full ({used / GB:.1f} of {total / GB:.1f} GB in use). A full device makes every step slower, and some drivers "
            "then move memory to system RAM; a lower memory limit (--vram-gb) can be faster."
        )
    other = peaks.get("other", 0)
    if other > 2.0 * GB:  # a desktop alone holds about 1 GB
        out.append(f"Other programs held up to {other / GB:.1f} GB of the device's memory during the round.")
    reserved = peaks.get("reserved", 0)
    if budget and reserved > 0.95 * budget * GB:
        out.append(
            f"This process reserved up to {reserved / GB:.2f} GB, at or above the {budget:.2f} GB budget: one more allocation can run out of memory."
        )
    steps = report.get("steps", {})
    if steps.get("slow"):
        out.append(
            f"{steps['slow']} of {steps['count']} steps took more than twice the median ({steps['median_ms']:.0f} ms; the longest {steps['max_ms']:.0f} ms), "
            f"{steps['slow_seconds']:.1f} s lost in total."
        )
    step_total = sec.get("step", {}).get("seconds", 0.0)
    loop = step_total + sum(sec.get(n, {}).get("seconds", 0.0) for n in ("data", "optimizer", "checkpoint"))
    for name, limit, text in (
        ("data", 0.10, "reading batches"),
        ("optimizer", 0.25, "the optimizer step"),
        ("checkpoint", 0.05, "saving the resume checkpoint"),
    ):
        t = sec.get(name, {}).get("seconds", 0.0)
        if loop > 0 and t / loop > limit:
            out.append(f"{100 * t / loop:.0f}% of the training loop is {text}.")
    if step_total > 0:
        fwd = _share(sec, "step.forward", "step")
        bwd = _share(sec, "step.backward", "step")
        if bwd > 0.8:
            out.append(
                f"Backward takes {100 * bwd:.0f}% of a step (forward {100 * fwd:.0f}%): with activation checkpointing it runs every block a second time."
            )
    return out


def format_report(report):
    """The report as log lines."""
    sec = report.get("sections", {})
    peaks = report.get("peaks", {})
    facts = report.get("facts", {})
    steps = report.get("steps", {})
    lines = [
        f"[PROFILE] {report.get('wall_seconds', 0):.1f} s profiled, {steps.get('count', 0)} steps"
        + (f", median step {steps['median_ms']:.0f} ms" if steps.get("count") else "")
    ]
    if peaks:
        parts = []
        if "allocated" in peaks:
            parts.append(f"allocated {peaks['allocated'] / GB:.2f} GB")
        if "reserved" in peaks:
            parts.append(f"reserved {peaks['reserved'] / GB:.2f} GB")
        if facts.get("budget_gb") is not None:
            parts.append(f"budget {facts['budget_gb']:.2f} GB")
        if "device_used" in peaks and peaks.get("device_total"):
            parts.append(f"device {peaks['device_used'] / GB:.2f} of {peaks['device_total'] / GB:.1f} GB in use")
        if "other" in peaks:
            parts.append(f"other programs {peaks['other'] / GB:.2f} GB")
        if "rss" in peaks:
            parts.append(f"RAM {peaks['rss'] / GB:.2f} GB")
        lines.append("[PROFILE] memory peaks: " + ", ".join(parts))
    total = report.get("wall_seconds", 0.0)  # shares are of the profiled time; nested sections overlap
    for name, s in sorted(sec.items(), key=lambda kv: -kv[1]["seconds"]):
        lines.append(
            f"[PROFILE]   {name:24} {s['seconds']:9.2f} s  {100 * s['seconds'] / total if total else 0:5.1f}%  "
            f"{s['calls']:7d} calls  mean {s['mean_ms']:9.2f} ms  max {s['max_ms']:9.2f} ms"
        )
    for line in report.get("hotspots", []):
        lines.append("[PROFILE] hotspot: " + line)
    if not report.get("hotspots"):
        lines.append("[PROFILE] no hotspot found")
    return lines


def begin(path=None, memory=None, sync=None, interval=1.0, emit=None):
    """Start profiling if a log path is given (argument, or CROWDGPT_PROFILE_LOG). Returns the profiler or None.
    Never raises: a profiler that cannot start (an unusable path, say) leaves the round unprofiled."""
    global _ACTIVE
    raw = path if path is not None else os.environ.get(ENV_VAR, "")
    if not str(raw or "").strip() or _ACTIVE is not None:
        return None
    try:
        _ACTIVE = Profiler(raw, memory=memory, sync=sync, interval=interval).start()
    except Exception as e:
        _ACTIVE = None
        if emit is not None:
            emit("log", f"[PROFILE] off for this round: {type(e).__name__}: {e}")
    return _ACTIVE


def end(profiler, emit=None):
    """Stop the profiler started by `begin` and log its report. Does nothing for None. Never raises."""
    global _ACTIVE
    if profiler is None:
        return None
    if _ACTIVE is profiler:
        _ACTIVE = None
    try:
        if not profiler.sections:  # nothing was timed (no task, say): no report. A build OOM, a calibration,
            # or a multi-GPU round (no `step` section) still get theirs.
            profiler.finished = True
            profiler._stop.set()
            if profiler._thread is not None:
                profiler._thread.join(profiler.interval + 2)
            return None
        report = profiler.finish()
        if report is not None and emit is not None:
            for line in format_report(report):
                emit("log", line)
            emit(
                "log",
                f"[PROFILE] could not write {profiler.path}: {profiler.write_error}"
                if profiler.write_error
                else f"[PROFILE] written to {profiler.path}",
            )
        return report
    except Exception as e:  # never replace the round's own exception, nor skip its clean-up
        if emit is not None:
            try:
                emit("log", f"[PROFILE] report failed: {type(e).__name__}: {e}")
            except Exception:
                pass
        return None
