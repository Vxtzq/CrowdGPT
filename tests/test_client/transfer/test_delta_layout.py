"""A full round's delta must still be the flat vector the server already merges.

The five v2 paradigms are attached to the real model, and two of them add
client-side tensors (ReLoRA rank-r factors, SOLO/MOSAIC local heads). Before
this was fixed, a round under those paradigms died inside the writer with
"The size of tensor a (256) must match the size of tensor b (192)" (relora) and
"a (32) must match b (0)" (solo/mosaic) -- the extra tensors ran past the
reference vector and shifted every offset after them. These tests pin the
property that matters for a live round: whatever paradigm trained, the uploaded
delta is exactly ``model_size`` values in base-model order, and a ReLoRA update
arrives at the weight position it actually changes.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import unittest

# The repo's CI job is deliberately standard-library only (no pytest, no torch),
# and runs `python -m unittest discover`. Skip this module there instead of
# erroring on import; the tests run under pytest locally and in any env with deps.
try:  # pragma: no cover - depends on the environment, not on the code
    import pytest  # noqa: F401
    import torch  # noqa: F401
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs pytest and torch: {_missing}")
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from support.delta_models import DEV, DIM, LAYERS, VOCAB, _Block, _Fake, _decode, _quiet, _server_vector, _write  # noqa: E402

with _quiet():
    import client as C

from crowdgpt.client.training.paradigms import registry as CP


@pytest.mark.parametrize("paradigm", ["", "relora", "solo", "mosaic"])
def test_delta_is_exactly_the_server_layout(paradigm):
    model = _Fake()
    ref = _server_vector(model).clone()
    if paradigm:
        CP.select(paradigm, solo_modules=2, relora_rank=4, mosaic_slices=2,
                  mosaic_local_steps=1).attach(model)
    blob = _write(model, ref)
    assert len(blob) == ref.numel() * 2, f"{paradigm or 'stock'} emitted {len(blob)} bytes"


def test_untouched_paradigms_emit_a_zero_delta():
    for paradigm in ("solo", "mosaic"):
        model = _Fake()
        ref = _server_vector(model).clone()
        CP.select(paradigm, solo_modules=2, mosaic_slices=2, mosaic_local_steps=1).attach(model)
        delta = _decode(_write(model, ref))
        assert torch.all(delta == 0), f"{paradigm} changed weights without training"


def test_relora_adapter_is_folded_into_its_weight_position():
    model = _Fake()
    ref = _server_vector(model).clone()
    obj = CP.select("relora", relora_rank=4)
    obj.attach(model)
    lora = C.param_layout._lora_layers(model)
    assert lora, "no LoRALinear attached"
    # Make the adapter non-trivial, then take the exact fused delta.
    with torch.no_grad():
        for mod in lora.values():
            mod.A.normal_(0.0, 0.2)
            mod.B.normal_(0.0, 0.2)
    fused = {name: mod.delta_weight().detach().reshape(-1).float().clone()
             for name, mod in lora.items()}
    # The writer frees each parameter as it streams it (the client discards the
    # model after a round), so the layout has to be captured first.
    layout = [(n, p.numel()) for n, p in model.named_parameters() if C.param_layout._is_server_param(n, lora)]

    delta = _decode(_write(model, ref))

    # Walk the base layout and check the wrapped modules' weight slices.
    o = 0
    checked = 0
    for n, size in layout:
        s = size
        if n.endswith(".base.weight"):
            path = n[: -len(".base.weight")]
            want = fused[path]
            got = delta[o:o + s]
            assert torch.allclose(got, want, atol=2e-2), f"{path}: adapter delta not in the wire vector"
            checked += 1
        o += s
    assert checked == len(lora)


def test_relora_round_survives_load_base_weights():
    """The next round's download must land on the base weights, not the adapters."""
    model = _Fake()
    obj = CP.select("relora", relora_rank=4)
    obj.attach(model)
    lora = C.param_layout._lora_layers(model)
    before = {name: mod.A.detach().clone() for name, mod in lora.items()}
    target = torch.full((sum(p.numel() for n, p in model.named_parameters()
                              if C.param_layout._is_server_param(n, lora)),), 0.5)
    C.transformer.SotaGPT.load_base_weights(model, target)
    for n, p in model.named_parameters():
        if not C.param_layout._is_server_param(n, lora):
            continue
        assert torch.allclose(p.detach().reshape(-1).float(), torch.full((p.numel(),), 0.5))
    for name, mod in lora.items():
        assert torch.equal(mod.A.detach(), before[name]), f"{name} adapter was overwritten by the download"
