#!/usr/bin/env python3
"""Record one real training task, and turn the recording into an offline test fixture.

    python scripts/capture_training_run.py capture OUT_DIR [client arguments...]
    python scripts/capture_training_run.py make-fixture OUT_DIR tests/fixtures/recorded_run
    python scripts/capture_training_run.py expected tests/fixtures/recorded_run

`capture` runs the real client against the coordinator for one task and records what went in and
what came out: the task the coordinator assigned (with its seed), every batch of tokens the task
read and the order it read them in, the loss of every step, and the delta the client would have
uploaded. Nothing is uploaded: the run stops where the upload would start. By default it runs
`--headless --anon`; anything after OUT_DIR is passed to the client instead.

`make-fixture` cuts a recording down to something small enough to commit (the task, the first few
batches, shortened) and stores the losses a small model reaches on them, computed by
tests/support/training_replay.py. tests/test_client/training/test_recorded_run.py replays the
same thing and compares. Run it with the CPU build of torch, which is what the test uses.

`expected` replays a fixture that already exists and rewrites its expected.json, for a change that
is meant to alter what training computes. It needs no recording.

The base weights (about 2 GB) are not recorded, only their hash: the fixture trains a small,
seeded model on the real batches with the real task settings, not the full model.
"""

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CLIENT_ARGS = ["--headless", "--anon", "--no-update", "--no-tui", "--no-tokenizer", "--rounds", "6"]


def _sha256_file(path, piece=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(piece), b""):
            h.update(block)
    return h.hexdigest()


def capture(out_dir, client_args):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sys.argv = ["client.py"] + (client_args or CLIENT_ARGS)
    sys.path.insert(0, str(REPO))
    import numpy as np
    import torch

    import client
    from crowdgpt.client.device import device_state
    from crowdgpt.client.training import guard, trainstep
    from crowdgpt.client.transfer import dataset, task_fetch, upload, weights

    rec = {
        "task": None,
        "windows": [],
        "indices": [],
        "losses": [],
        "optimizer_steps": [],
        "dataset": None,
        "weights": None,
    }

    def keep_task(md):
        # A new attempt starts here: whatever an earlier, abandoned attempt recorded is dropped.
        if md and md.get("taskId"):
            rec.update(task=md, windows=[], indices=[], losses=[], optimizer_steps=[], dataset=None)
        return md

    real_metadata = task_fetch.fetch_task_metadata
    task_fetch.fetch_task_metadata = lambda *a, **k: keep_task(real_metadata(*a, **k))

    real_fetch = task_fetch.fetch_task  # the fallback that streams the weights with the task

    def fetch(*a, **k):
        md, wb = real_fetch(*a, **k)
        if md and md.get("taskId"):
            rec["task"] = md
        return md, wb

    task_fetch.fetch_task = fetch

    real_hf = weights.fetch_weights_from_hf

    def hf(md, se, emit):
        iw, ie = real_hf(md, se, emit)
        info = {"source": "huggingface", "config": md.get("weights")}
        for name, t in (("base", iw), ("engram", ie)):
            if t is not None:
                try:
                    digest = hashlib.sha256(
                        t.contiguous().view(torch.uint8).numpy()
                    ).hexdigest()  # hashed in place, no copy
                except Exception as e:
                    digest = None
                    print(f"capture: could not hash the {name} weights: {e}", flush=True)
                info[name] = {"values": int(t.numel()), "dtype": str(t.dtype), "sha256": digest}
        rec["weights"] = info
        return iw, ie

    weights.fetch_weights_from_hf = hf

    ds_cls = dataset.StreamingShardDataset
    real_order, real_batch = ds_cls._cohort_windows, ds_cls.get_batch

    def order(self, pos, bs):
        idx = real_order(self, pos, bs)
        rec["indices"].append([int(i) for i in idx])
        return idx

    def batch(self, bs, seed=None, step=None):
        x, y = real_batch(self, bs, seed=seed, step=step)
        if rec["dataset"] is None:
            rec["dataset"] = {
                "repo": self.repo_id,
                "chunk": int(self.ci),
                "offset": int(self.off),
                "slice_bytes": int(self.sub_size),
                "windows": int(self.n),
                "tokens_per_sample": int(self.tps),
                "slot": int(self.slot),
                "cohort_mode": bool(self.cohort_mode),
            }
        rec["windows"].append(torch.cat([x, y[:, -1:]], dim=1).numpy().astype(np.uint32))
        return x, y

    ds_cls._cohort_windows, ds_cls.get_batch = order, batch

    real_step = trainstep._train_step

    def step(model, x, y, sl, ua, ad, ls, preview, ladder, emit):
        lo, cards = real_step(model, x, y, sl, ua, ad, ls, preview, ladder, emit)
        rec["losses"].append(float(lo.item()) / float(ls))  # unscaled: the loss of this micro-batch
        return lo, cards

    trainstep._train_step = step

    real_guard = guard._NonFiniteGuard.step

    def guarded(self, model, ob, oe, emit=None, micro_step=0, emb_shared=None):
        ok = real_guard(self, model, ob, oe, emit, micro_step, emb_shared)
        rec["optimizer_steps"].append(
            {
                "after_micro_step": int(micro_step),
                "applied": int(self.applied),
                "skipped": int(self.skipped),
                "emb_shared": emb_shared,
            }
        )
        return ok

    guard._NonFiniteGuard.step = guarded

    def finish(srv, h, delta_path, delta_size, meta, emit, se, hb=None, timing=None):
        shutil.copy(delta_path, out / "delta.bin")
        os.unlink(delta_path)
        windows = np.stack(rec["windows"]) if rec["windows"] else np.zeros((0, 0, 0), np.uint32)
        np.savez_compressed(out / "batches.npz", tokens=windows, indices=np.asarray(rec["indices"], dtype=np.int64))
        (out / "task.json").write_text(json.dumps(rec["task"], indent=1, sort_keys=True))
        (out / "delta_meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
        (out / "run.json").write_text(
            json.dumps(
                {
                    "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "client_version": client.CLIENT_VERSION,
                    "torch": torch.__version__,
                    "backend": device_state.train_backend,
                    "device": str(device_state.train_device),
                    "dataset": rec["dataset"],
                    "weights": rec["weights"],
                    "micro_steps": len(rec["losses"]),
                    "losses": rec["losses"],
                    "optimizer_steps": rec["optimizer_steps"],
                    "delta": {"bytes": int(delta_size), "sha256": _sha256_file(out / "delta.bin")},
                },
                indent=1,
            )
        )
        print(
            f"CAPTURED {len(rec['losses'])} steps into {out} (delta {delta_size:,} bytes); nothing was uploaded",
            flush=True,
        )
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    upload._submit_delta_background = finish

    client.cli.main()


_SECRET_KEYS = ("token", "secret", "password", "signature", "nonce", "email", "apikey", "authorization", "cookie")
# The coordinator's signed ticket for the task (nonce, signature, expiry). The client does not read it.
_DROPPED_KEYS = ("ticket",)


def _scrub(value, removed, where="task"):
    """A copy of the task that is safe to commit: no ticket, no credential fields, no query strings on URLs.

    The settings the client reads (crossCheck, datasetConfig, shardConfig, weights) are numbers and
    names and are kept as they are. `removed` receives the path of everything that was taken out.
    """
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in _DROPPED_KEYS or str(k).lower().endswith(_SECRET_KEYS):
                removed.append(f"{where}.{k}")
                continue
            out[k] = _scrub(v, removed, f"{where}.{k}")
        return out
    if isinstance(value, list):
        return [_scrub(v, removed, f"{where}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, str) and "://" in value and "?" in value:
        removed.append(f"{where} (query string)")
        return value.split("?", 1)[0]
    return value


def make_fixture(capture_dir, fixture_dir, steps, tokens):
    import numpy as np

    src, dst = Path(capture_dir), Path(fixture_dir)
    dst.mkdir(parents=True, exist_ok=True)
    removed = []
    task = _scrub(json.loads((src / "task.json").read_text()), removed)
    run = json.loads((src / "run.json").read_text())
    data = np.load(src / "batches.npz")
    accum = int((task.get("crossCheck") or {}).get("targetAccumSteps") or 8)
    steps = steps or 2 * accum  # two optimizer steps
    np.savez_compressed(
        dst / "batches.npz",
        tokens=data["tokens"][:steps, :, : tokens + 1].astype(np.uint32),
        indices=data["indices"][:steps],
    )
    (dst / "task.json").write_text(json.dumps(task, indent=1, sort_keys=True) + "\n")
    meta = _scrub(json.loads((src / "delta_meta.json").read_text()), removed, "delta_meta")
    (dst / "recording.json").write_text(
        json.dumps(
            {
                "what": "One real task, recorded by scripts/capture_training_run.py. batches.npz holds its first micro-batches, "
                "each window cut to the first tokens; the full run is summarised here.",
                "captured_at": run["captured_at"],
                "client_version": run["client_version"],
                "torch": run["torch"],
                "backend": run["backend"],
                "dataset": run["dataset"],
                "weights": _scrub(run["weights"], removed, "weights"),
                "micro_steps": run["micro_steps"],
                "optimizer_steps": len(run["optimizer_steps"]),
                "first_losses": run["losses"][:steps],
                "delta": run["delta"],
                "delta_meta": meta,
                "fixture": {"micro_steps": int(steps), "tokens_per_window": int(tokens), "removed": removed},
            },
            indent=1,
            sort_keys=True,
        )
        + "\n"
    )
    expected = write_expected(dst)
    print(f"fixture written to {dst}: {steps} micro-steps of {tokens} tokens, losses {expected['losses'][:3]} ...")
    print("removed before writing: " + (", ".join(removed) if removed else "nothing"))


def write_expected(fixture_dir):
    """Replay the fixture and store what it gives as the numbers the test expects."""
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "tests"))
    from support import training_replay

    expected = training_replay.replay(fixture_dir)
    (Path(fixture_dir) / "expected.json").write_text(json.dumps(expected, indent=1, sort_keys=True) + "\n")
    return expected


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "capture":
        return capture(sys.argv[2], sys.argv[3:])
    if len(sys.argv) >= 4 and sys.argv[1] == "make-fixture":
        extra = sys.argv[4:]
        steps = int(extra[extra.index("--steps") + 1]) if "--steps" in extra else 0
        tokens = int(extra[extra.index("--tokens") + 1]) if "--tokens" in extra else 128
        return make_fixture(sys.argv[2], sys.argv[3], steps, tokens)
    if len(sys.argv) == 3 and sys.argv[1] == "expected":
        expected = write_expected(sys.argv[2])
        return print(f"expected.json rewritten in {sys.argv[2]}: losses {expected['losses'][:3]} ...")
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
