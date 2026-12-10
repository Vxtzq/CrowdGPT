#!/usr/bin/env python3
"""Run client.py's own round on a task file: the reference for ``crowdgpt-burn task``.

Everything is client.py's code, set up as ``--headless`` sets it up, except the
coordinator: the task comes from the file, the heartbeat never ends the round, and
the delta lands in ``--out`` instead of being uploaded. Weights and text come from
Hugging Face, as for the Rust client.

    python -m tools.run_round task.json --out runs/python 2>&1 | tee python.log

``--out`` gets delta.gz and meta.json, the upload's file and form, and losses.csv,
each micro-step's loss in the format of ``crowdgpt-burn task --losses``.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.bench_throughput import load_client_module  # noqa: E402

# Never resolves: a coordinator call this tool fails to replace cannot reach a real one.
SERVER = "http://coordinator.invalid"


def emit(kind: str, data=None) -> None:
    text = data if isinstance(data, str) else json.dumps(data, default=str)
    print(f"{time.strftime('%H:%M:%S')} {kind} {text[:300]}", flush=True)


def offline(client, task: dict, out: Path) -> None:
    """Replace the coordinator's side of the round."""

    class Heartbeat(client.HeartbeatManager):
        def _r(self):
            pass

    def submit(srv, h, delta_path, delta_size, meta, emit, se, hb=None, timing=None):
        shutil.move(delta_path, out / "delta.gz")
        (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        emit("log", f"Delta kept as {out / 'delta.gz'} ({delta_size:,} bytes)")
        return True

    def refuse(what: str):
        def call(*args, **kwargs):
            raise RuntimeError(f"{what} is not part of this test")
        return call

    client.wait_for_round = lambda srv, h, se, emit: {"current_round": task["currentRound"]}
    client.HeartbeatManager = Heartbeat
    client.fetch_task_metadata = lambda srv, h, se, emit, hb=None: copy.deepcopy(task)
    client.fetch_task = refuse("the coordinator's weight stream")
    client.StreamingShardDataset.advance = refuse("a second sub-chunk")
    client._submit_delta_background = submit
    client.prefetch_latest_hf_weights = lambda se=None, emit=None: None


def record_losses(client, accum: int, path: Path) -> None:
    """Write each micro-step's loss as the round computes it from ``_train_step``."""
    file = path.open("w")
    file.write("step,loss\n")
    train_step = client._train_step
    step = 0

    def recorded(*args, **kwargs):
        nonlocal step
        lo, cards = train_step(*args, **kwargs)
        step += 1
        file.write(f"{step},{float(lo.item()) * accum!r}\n")
        file.flush()
        return lo, cards

    client._train_step = recorded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("task", type=Path, help="the task, as tools/pool_task.py writes it")
    parser.add_argument("--out", type=Path, required=True, help="folder for the results")
    args = parser.parse_args(argv)

    task = json.loads(args.task.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    client = load_client_module()
    offline(client, task, args.out)
    record_losses(client, int(task["crossCheck"]["targetAccumSteps"]), args.out / "losses.csv")

    # `--headless` with its defaults: the best backend, no --vram-gb.
    client._do_backend_setup(client.get_best_default_backend(), 0.0, emit)
    client._load_tokenizer_worker()
    stop = threading.Event()
    if not client._gpu_preflight(0.0, stop, emit):
        return 1
    client.apply_vram_override(0.0)
    client.run_single_round_wrapper(SERVER, None, stop, emit)
    return 0 if (args.out / "delta.gz").is_file() else 1


if __name__ == "__main__":
    sys.exit(main())
