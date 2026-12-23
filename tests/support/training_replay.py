"""Replays a recorded training task offline, on a small seeded model.

A fixture made by scripts/capture_training_run.py holds a real task (its settings and seed) and
the first batches of tokens it trained on. `replay` trains a small model on exactly those batches
through the client's own training code (loss, backward, gradient clipping, guard, warmup, AdamW,
engram Adam, embedding projection), with the task's own accumulation, learning rate and warmup,
and returns the numbers the run produced. Everything is seeded and on the CPU in fp32, so the
same fixture always gives the same numbers.

Needs torch and numpy. The model is small on purpose: the real one needs the 2 GB base weights.
"""

import contextlib
import io
import json
import sys
from pathlib import Path

MODEL_SEED = 20261209
# The real vocabulary is kept, since the recorded token ids are real; everything else is shrunk.
SMALL = dict(DIM=32, N_LAYERS=2, N_HEADS=4, N_KV_HEADS=2, HEAD_DIM=8, MLP_HIDDEN=64, ENG_NUM_BUCKETS=4099)
TRACKED = ("wte.weight", "blocks.0.attn.wq.weight", "blocks.1.mlp.w3.weight", "ln_f.weight", "engram.table.weight")


def load_client():
    """Import client.py without letting it keep the real stdio streams."""
    saved = (sys.stdout, sys.stderr)
    try:
        sys.stdout = sys.stderr = io.StringIO()
        import client
    finally:
        sys.stdout, sys.stderr = saved
    return client


@contextlib.contextmanager
def _patched(obj, **values):
    saved = {k: getattr(obj, k) for k in values}
    try:
        for k, v in values.items():
            setattr(obj, k, v)
        yield
    finally:
        for k, v in saved.items():
            setattr(obj, k, v)


def load(fixture_dir):
    import numpy as np

    fixture_dir = Path(fixture_dir)
    task = json.loads((fixture_dir / "task.json").read_text())
    data = np.load(fixture_dir / "batches.npz")
    return task, data["tokens"], data["indices"]


def task_settings(client, task):
    """The task's settings as the client itself reads them."""
    logs = []
    emit = lambda ev, data=None: logs.append((ev, data))
    tid, gs, sl, cohort, seed, steps, bs, accum, autocast, optim = client.task_meta._parse_task_meta(task, emit)
    lr, lr_from_server = client.learning_rate._parse_target_lr(task, emit=emit)
    warmup, warmup_from_server = client.learning_rate._parse_target_warmup_steps(task, emit=emit)
    return {
        "cohort": bool(cohort),
        "seed": seed,
        "steps": steps,
        "batch_size": bs,
        "accum": accum,
        "autocast": autocast,
        "optimizer": optim,
        "lr": lr,
        "lr_from_server": bool(lr_from_server),
        "warmup": warmup,
        "warmup_from_server": bool(warmup_from_server),
        "emb_shared": client.projection._emb_shared_beta(task.get("createdAt")),
    }


class _Ladder:
    """Stands in for the out-of-memory ladder; a small model on the CPU never needs it."""

    loss_chunk = 64
    stage = 0

    def step_down(self, emit=None):
        return False


def replay(fixture_dir):
    import torch

    client = load_client()
    task, tokens, _indices = load(fixture_dir)
    settings = task_settings(client, task)
    accum = int(settings["accum"])
    seq = int(tokens.shape[2]) - 1
    cpu = torch.device("cpu")
    emit = lambda *a, **k: None
    with (
        _patched(client.config, MAX_SEQ_LEN=seq, **SMALL),
        _patched(client.device_state, train_device=cpu, train_backend="CPU"),
    ):
        torch.manual_seed(MODEL_SEED)
        model = client.transformer.SotaGPT("CPU", cpu, gpu_layers=0, bs=int(tokens.shape[1]), sl=seq)
        model.train()
        params = dict(model.named_parameters())
        start = {name: params[name].detach().clone() for name in TRACKED}
        ob, oe = client.adamw._build_optimizers(model, lr=settings["lr"], force_mode="adamw32", force_lr=True)
        guard = client.guard._NonFiniteGuard(
            warmup_steps=settings["warmup"], base_lr=settings["lr"], eng_lr=settings["lr"]
        )
        losses = []
        for k in range(tokens.shape[0]):
            window = torch.from_numpy(tokens[k].astype("int64"))
            x, y = window[:, :-1].contiguous(), window[:, 1:].contiguous()
            lo, _cards = client.trainstep._train_step(
                model, x, y, seq, False, None, 1.0 / accum, False, _Ladder(), emit
            )
            losses.append(float(lo.item()) * accum)
            if (k + 1) % accum == 0:
                assert guard.step(model, ob, oe, emit, k + 1, settings["emb_shared"])
        norms = {name: float(params[name].detach().double().norm()) for name in TRACKED}
        # How far each tensor moved. A norm barely changes in two optimizer steps; this is what
        # shows a change to the learning rate, warmup, clipping, the optimizers or the projection.
        moved = {name: float((params[name].detach() - start[name]).double().norm()) for name in TRACKED}
    return {
        "settings": settings,
        "losses": losses,
        "optimizer_steps": int(guard.applied),
        "norms": norms,
        "update_norms": moved,
        "model": {"seed": MODEL_SEED, "sequence": seq, **SMALL},
        "torch": torch.__version__,
    }
