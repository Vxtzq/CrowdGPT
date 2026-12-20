"""Opt-in: measure the local GPU and check that estimate_vram_bytes covers the real peak.

Skipped unless CROWDGPT_GPU_TESTS=1 (CI never runs it), and when torch or a CUDA/ROCm device is
missing. It builds the real model with random weights and runs two optimizer steps (bs 2, seq
MAX_SEQ_LEN, accum 2, adamw32; the peak only shows in the second, once Adam's moments exist) for fp32 and for bf16, each in a fresh subprocess so the allocator starts
clean, then asserts estimate >= measured max reserved (so also >= max allocated).

    CROWDGPT_GPU_TESTS=1 python -m pytest -n 0 -s tests/test_client/device/test_local_gpu_estimate.py
    CROWDGPT_GPU_TESTS=1 python -m unittest discover -s tests/test_client/device -p test_local_gpu_estimate.py -v

Takes about a minute. This is how 24 GB cards and Macs get measured: the test prints a ready-to-paste
MEASUREMENTS row for tests/test_client/device/test_head_grad_estimate.py. MPS (Mac) is not supported yet: torch.cuda is
unavailable there, so the test skips with a reason.

The estimate models the full-GPU placement (head and all layers on the GPU). If the built model
is not fully on the GPU, or the step OOMs / the degrade ladder moved, that precision is skipped.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GiB = 1024 ** 3
ROOT = Path(__file__).resolve().parents[3]
ENABLED = os.environ.get("CROWDGPT_GPU_TESTS") == "1"
BS, ACCUM, STEPS = 2, 2, 2   # Adam allocates its moments in the first step; the peak is in the second
_MARK = "RESULT_JSON:"


def _arch_name(torch):
    props = torch.cuda.get_device_properties(0)
    name = getattr(props, "gcnArchName", "") or props.name
    return name.split(":")[0]


def _measure(prec):
    """Runs inside the fresh subprocess. Prints one JSON line."""
    import client as c   # the bootstrap: it binds the crowdgpt.client package modules used below
    import torch
    from crowdgpt.client.core import config
    from crowdgpt.client.device import accel, device_state, hardware, memory_estimate, vram_budget
    from crowdgpt.client.model import transformer
    from crowdgpt.client.training import adamw, degrade_ladder, model_build, trainstep

    def out(d):
        print(_MARK + json.dumps(d), flush=True)

    total = torch.cuda.get_device_properties(0).total_memory
    free, _ = torch.cuda.mem_get_info()
    base = {"arch": _arch_name(torch), "name": torch.cuda.get_device_properties(0).name,
            "torch": torch.__version__, "total_gb": total / GiB}
    if free < 0.9 * total:
        return out(dict(base, skip="only %.1f of %.1f GB free: another process holds the GPU "
                                   "(e.g. the crowdgpt container)" % (free / GiB, total / GiB)))
    dev, bn = hardware.detect_training_backend(None)
    device_state.train_device, device_state.train_backend = dev, bn
    vram_budget.auto_detect_vram_budget()
    vram_budget.install_hard_vram_cap(dev, config.SAFETY_MARGIN_GB)
    ua, ad = accel._pick_autocast(bn)
    if prec == "fp32":
        ua, ad = False, None
    elif not ua:
        return out(dict(base, skip="bf16 autocast is not available on this device"))
    sl = config.MAX_SEQ_LEN
    emit = lambda k, v: None
    transformer.SotaGPT.load_base_weights = lambda self, fw: None   # random weights: only memory is measured
    torch.cuda.reset_peak_memory_stats()
    try:
        model = model_build._build_model(bn, dev, None, None, emit, bs=BS, sl=sl, u8_override=False,
                               act_bytes_override=2 if ua else 4)
        if not (model.head_on_gpu and model.gpu_layers == config.N_LAYERS):
            return out(dict(base, skip="model not fully on the GPU (head_on_gpu=%s, gpu_layers=%s/%s)"
                            % (model.head_on_gpu, model.gpu_layers, config.N_LAYERS)))
        ob, oe = adamw._build_optimizers(model, lr=1e-4, force_mode="adamw32")
        ladder = degrade_ladder.DegradeLadder(model, allow_cpu_fallback=False)
        g = torch.Generator().manual_seed(0)
        for _ in range(STEPS):
            for _ in range(ACCUM):
                x = torch.randint(0, config.VOCAB_SIZE, (BS, sl), generator=g).to(dev)
                y = torch.randint(0, config.VOCAB_SIZE, (BS, sl), generator=g).to(dev)
                trainstep._train_step_safe(model, x, y, sl, ua, ad, 1.0 / ACCUM, False, ladder, emit)
            for o in (ob, oe):
                o.step()
                o.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError as e:
        return out(dict(base, skip="out of memory: %s" % str(e)[:120]))
    res = dict(base, alloc=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
               head_on_gpu=bool(model.head_on_gpu), gpu_layers=model.gpu_layers, stage=ladder.stage, sl=sl,
               backend=bn,   # the estimate depends on the backend (fragmentation is counted on ROCm only)
               estimate=memory_estimate.estimate_vram_bytes(BS, sl, False, 2 if ua else 4))
    if ladder.stage or not res["head_on_gpu"] or res["gpu_layers"] != config.N_LAYERS:
        res["skip"] = "the degrade ladder moved (stage %d, head_on_gpu=%s, gpu_layers=%s)" % (
            ladder.stage, res["head_on_gpu"], res["gpu_layers"])
    out(res)


def _torch_or_skip_reason():
    if not ENABLED:
        return "set CROWDGPT_GPU_TESTS=1 to measure the local GPU"
    try:
        import torch
    except Exception as e:
        return "torch cannot be imported: %s" % e
    if torch.cuda.is_available():
        return None
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "MPS is not supported yet (torch.cuda is unavailable)"
    return "no CUDA/ROCm device (torch.cuda.is_available() is False)"


_SKIP = _torch_or_skip_reason()


@unittest.skipIf(_SKIP is not None, _SKIP or "")
class LocalGpuEstimateTests(unittest.TestCase):
    def _run(self, prec):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
            p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--measure", prec],
                               cwd=tmp, env=env, capture_output=True, text=True, timeout=900)
        lines = [l for l in p.stdout.splitlines() if l.startswith(_MARK)]
        if not lines:
            self.fail("measurement subprocess (%s) gave no result, rc=%s\n%s" % (prec, p.returncode, p.stderr[-2000:]))
        return json.loads(lines[-1][len(_MARK):])

    def test_estimate_covers_the_local_peak(self):
        results = {}
        for prec, act_bytes in (("fp32", 4), ("bf16", 2)):
            with self.subTest(precision=prec):
                r = self._run(prec)
                if r.get("skip"):
                    self.skipTest("%s: %s" % (prec, r["skip"]))
                results[act_bytes] = r
                est = r["estimate"]   # computed in the subprocess, on the backend it measured
                print("%s on %s: measured allocated %.2f GB, reserved %.2f GB, estimate %.2f GB"
                      % (prec, r["arch"], r["alloc"] / GiB, r["reserved"] / GiB, est / GiB), file=sys.stderr)
                self.assertGreaterEqual(
                    est, r["reserved"],
                    "%s: estimate %.2f GB < measured reserved %.2f GB (allocated %.2f GB)"
                    % (prec, est / GiB, r["reserved"] / GiB, r["alloc"] / GiB))
        if results:
            any_r = next(iter(results.values()))
            parts = ", ".join("%d: (%.2f, %.2f)" % (a, r["alloc"] / GiB, r["reserved"] / GiB)
                              for a, r in sorted(results.items(), reverse=True))
            print('Ready to paste into MEASUREMENTS in tests/test_client/device/test_head_grad_estimate.py:\n'
                  '    "%s": {"card": "%.0f GB %s, torch %s", "backend": "%s", %s},'
                  % (any_r["arch"], round(any_r["total_gb"]), any_r["name"], any_r["torch"], any_r["backend"], parts),
                  file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--measure":
        _measure(sys.argv[2])
    else:
        unittest.main()
