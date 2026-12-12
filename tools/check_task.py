#!/usr/bin/env python3
"""Check crowdgpt-burn's run of a task, with client.py's run of the same task as the reference.

First what the coordinator (CrowdGPT-Server, not in this repository) checks on a
submitted delta: the reported loss lies in [1, 20], every value is finite, and the
base part's norm stays under max(5000, 3 x 500·√(steps/100)), above which the subnet
is banned; above 500·√(steps/100) itself the delta is only scaled down. The delta
must also say it ran the task as given.

Then the training: both loss curves fall, and crowdgpt-burn's delta points the way
client.py's does. The two need not be equal; the pool gate's bounds, cosine ≥ 0.5
and a step-normalised norm ratio ≤ 4, are the least two honest runs of one task meet.

    python -m tools.check_task task.json \\
        --rust runs/rust/delta-*.gz --rust-losses runs/rust/losses.csv \\
        --python runs/python/delta.gz --python-losses runs/python/losses.csv
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import crowd_sparse  # noqa: E402

LOSS_RANGE = (1.0, 20.0)
NORM_BASE = 500.0
NORM_BAN = 5000.0
MIN_COSINE = 0.5
MAX_NORM_RATIO = 4.0
ENGRAM_ROW_NORM = 8.0
Q4_BLOCK = 128
Q4_LEVELS = 7
WINDOW = 100


@dataclass
class Delta:
    header: dict
    index: np.ndarray
    value: np.ndarray
    rows: np.ndarray
    row_values: np.ndarray

    @property
    def norm(self) -> float:
        return math.sqrt(float(np.dot(self.value.astype(np.float64), self.value)))


def q4_rows(raw: bytes, count: int, dim: int) -> np.ndarray:
    """Engram rows in q4, decoded as the coordinator does."""
    blocks = -(-dim // Q4_BLOCK)
    width = blocks * 2 + (dim + 1) // 2
    if len(raw) != count * width:
        raise ValueError(f"{len(raw)} bytes for {count} q4 rows of {dim}")
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(count, width)
    scales = np.ascontiguousarray(rows[:, :blocks * 2]).view("<f2").astype(np.float32)
    if (scales < 0).any():
        raise ValueError("a negative q4 scale")
    packed = rows[:, blocks * 2:].astype(np.int16)
    levels = np.stack((packed & 0x0F, packed >> 4), axis=2).reshape(count, -1)[:, :dim] - 8
    levels = np.clip(levels, -Q4_LEVELS, Q4_LEVELS).astype(np.float32)
    return levels * np.repeat(scales, Q4_BLOCK, axis=1)[:, :dim]


def read(path: Path, model_size: int, dim: int) -> Delta:
    """An upload file: its header, the SPK2 base block and the engram rows after it."""
    with gzip.open(path, "rb") as f:
        content = f.read()
    length = int.from_bytes(content[:4], "little")
    header = json.loads(content[4:4 + length])
    if header.get("baseCodec") != "sparse":
        raise SystemExit(f"{path}: the base part is not sparse")
    end = 4 + length + int(header["baseBytes"])
    base = crowd_sparse.decode_spk2(content[4 + length:end], model_size)
    index, value = (t.numpy() for t in base)
    count = int(header.get("engramSparseCount") or 0)
    rows = np.frombuffer(content[end:end + 4 * count], dtype="<u4")
    tail = content[end + 4 * count:]
    if header.get("engramCodec") == "q4":
        row_values = q4_rows(tail, count, dim)
    else:
        bits = np.frombuffer(tail, dtype="<u2")
        if bits.size != count * dim:
            raise SystemExit(f"{path}: {bits.size} engram values for {count} rows of {dim}")
        row_values = (bits.astype(np.uint32) << 16).view(np.float32).reshape(count, dim)
    return Delta(header, index, value, rows, row_values)


def norm_limit(delta: Delta, task: dict) -> float:
    steps = min(int(delta.header["localSteps"]), int(task["crossCheck"]["targetLocalSteps"]))
    return NORM_BASE * math.sqrt(max(1, steps) / 100)


def rules(delta: Delta, task: dict) -> list[tuple[str, bool, str]]:
    """The coordinator's checks on one delta, and whether it ran the task as given."""
    cross, header = task["crossCheck"], delta.header
    loss = header.get("loss")
    limit = norm_limit(delta, task)
    ban = max(NORM_BAN, 3 * limit)
    finite = bool(np.isfinite(delta.value).all() and np.isfinite(delta.row_values).all())
    steps, accum = int(cross["targetLocalSteps"]), int(cross["targetAccumSteps"])
    scaled = f", scaled to {limit:.2f}" if delta.norm > limit else ""
    asked_codec = str(cross.get("targetEngramCodec") or "").strip().lower()
    engram_codec = "q4" if asked_codec == "q4" else "bf16"
    asked = [
        ("taskId", "taskId", task["taskId"]),
        ("steps", "localSteps", steps),
        ("optimizer steps", "optimizerSteps", -(-steps // accum)),
        ("accumulation", "accum", accum),
        ("seed", "actualSeed", cross["targetSeed"]),
        ("batch size", "actualBatchSize", cross["targetBatchSize"]),
        ("engram codec", "engramCodec", engram_codec),
    ]
    return [
        ("loss in [1, 20]", loss is not None and LOSS_RANGE[0] <= loss <= LOSS_RANGE[1], f"{loss}"),
        ("schema", header.get("deltaSchema") == "embproj1", f"{header.get('deltaSchema')}"),
        ("not empty", delta.value.size > 0, f"{delta.value.size:,} base entries"),
        ("every value finite", finite, ""),
        ("norm under the ban", delta.norm <= ban, f"{delta.norm:.2f} (ban {ban:.0f}{scaled})"),
        *((name, header.get(key) == want, f"{header.get(key)}, task {want}")
          for name, key, want in asked),
    ]


def cosine(a_index, a_value, a_norm, b_index, b_value, b_norm) -> float:
    """Of two sparse vectors with unique indices."""
    _, i, j = np.intersect1d(a_index, b_index, assume_unique=True, return_indices=True)
    dot = float(np.sum(a_value[i].astype(np.float64) * b_value[j]))
    return dot / (a_norm * b_norm) if a_norm * b_norm > 0 else 0.0


def direction(rust: Delta, python: Delta, task: dict) -> list[tuple[str, bool, str]]:
    """The pool gate's two numbers, then the engram rows', which no gate looks at."""
    base = cosine(rust.index, rust.value, rust.norm, python.index, python.value, python.norm)
    shared = np.intersect1d(rust.index, python.index, assume_unique=True).size

    # The coordinator stores a delta scaled down to its norm limit, and compares those.
    def rate(delta: Delta) -> float:
        return min(delta.norm, norm_limit(delta, task)) / math.sqrt(delta.header["optimizerSteps"])

    rates = sorted((rate(rust), rate(python)))
    ratio = rates[1] / max(1e-9, rates[0])

    def norm(values: np.ndarray) -> float:
        return math.sqrt(float(np.sum(values.astype(np.float64) ** 2)))

    _, i, j = np.intersect1d(rust.rows, python.rows, assume_unique=True, return_indices=True)
    rows_dot = float(np.sum(rust.row_values[i].astype(np.float64) * python.row_values[j]))
    rows_norms = norm(rust.row_values) * norm(python.row_values)
    rows = rows_dot / rows_norms if rows_norms > 0 else 0.0
    return [
        ("base cosine ≥ 0.5", base >= MIN_COSINE,
         f"{base:.4f}, {shared:,} of {rust.index.size:,} coordinates shared"),
        ("norm ratio ≤ 4", ratio <= MAX_NORM_RATIO,
         f"{ratio:.4f} (norms {rust.norm:.2f} and {python.norm:.2f})"),
        ("engram cosine", None, f"{rows:.4f}, {i.size:,} of {rust.rows.size:,} rows shared"),
    ]


def losses(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)[:, 1]


def table(rust: np.ndarray, python: np.ndarray) -> None:
    """Mean loss of every WINDOW micro-steps."""
    print(f"\n  {'steps':>11}  {'crowdgpt-burn':>13}  {'client.py':>9}  {'difference':>10}")
    for start in range(0, min(rust.size, python.size), WINDOW):
        a, b = rust[start:start + WINDOW].mean(), python[start:start + WINDOW].mean()
        end = min(start + WINDOW, rust.size, python.size)
        print(f"  {start + 1:>5}-{end:<5}  {a:>13.4f}  {b:>9.4f}  {a - b:>+10.4f}")
    print()


def curves(rust: np.ndarray, python: np.ndarray, task: dict) -> list[tuple[str, bool, str]]:
    cross = task["crossCheck"]
    steps, accum = int(cross["targetLocalSteps"]), int(cross["targetAccumSteps"])
    # Before the first update both run the same weights on the same tokens.
    first = np.abs(rust[:accum] - python[:accum]).max()

    def falls(values: np.ndarray) -> tuple[bool, str]:
        head, tail = values[:WINDOW].mean(), values[-WINDOW:].mean()
        return tail < head, f"{head:.4f} over the first {WINDOW} steps, {tail:.4f} over the last"

    return [
        ("steps recorded", rust.size == steps and python.size == steps,
         f"{rust.size} and {python.size} of {steps}"),
        ("crowdgpt-burn's loss falls", *falls(rust)),
        ("client.py's loss falls", *falls(python)),
        ("first update's losses", None, f"at most {first:.2e} apart over {accum} micro-steps"),
    ]


def report(title: str, checks: list[tuple[str, bool | None, str]]) -> bool:
    """Print the checks; None marks a number shown for information."""
    print(title)
    for name, ok, detail in checks:
        mark = "    " if ok is None else "ok  " if ok else "FAIL"
        print(f"  {mark}  {name}" + (f": {detail}" if detail else ""))
    return all(ok is not False for _, ok, _ in checks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("task", type=Path, help="the task both ran")
    parser.add_argument("--rust", type=Path, required=True, help="crowdgpt-burn's delta file")
    parser.add_argument("--rust-losses", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True, help="client.py's delta file")
    parser.add_argument("--python-losses", type=Path, required=True)
    args = parser.parse_args(argv)

    task = json.loads(args.task.read_text())
    size, dim = int(task["modelSize"]), int(task["modelConfig"]["dim"])
    rust, python = read(args.rust, size, dim), read(args.python, size, dim)
    over = [int((np.linalg.norm(d.row_values, axis=1) > ENGRAM_ROW_NORM).sum())
            for d in (rust, python)]
    print(f"engram rows over the coordinator's norm clip of {ENGRAM_ROW_NORM:g}: "
          f"{over[0]} and {over[1]}\n")
    rust_losses, python_losses = losses(args.rust_losses), losses(args.python_losses)
    passed = [
        report(f"crowdgpt-burn ({args.rust})", rules(rust, task)),
        report(f"client.py ({args.python})", rules(python, task)),
        report("Loss", curves(rust_losses, python_losses, task)),
        report("Direction", direction(rust, python, task)),
    ]
    table(rust_losses, python_losses)
    print("all checks passed" if all(passed) else "some checks FAILED")
    return 0 if all(passed) else 1


if __name__ == "__main__":
    sys.exit(main())
