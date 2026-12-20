"""Which parameters occupy a slot in the server's flat vector (and which are local only)."""

import torch.nn as nn


try:
    # Optional helper module (ReLoRA paradigm). The auto-updater only ships client.py and
    # client.html, so a missing training/paradigms/relora.py must never stop the stock client from starting.
    from crowdgpt.client.training.paradigms.relora import LoRALinear as _LoRALinear
except Exception:

    class _LoRALinear(nn.Module):  # never instantiated: isinstance() is simply always False
        pass


# ---------------------------------------------------------------------------
# Upload layout
#
# The server merges one flat vector of exactly ``model_size`` values in
# base-model order, and it sends the same vector back for the next round. Two
# paradigms add client-side tensors -- ReLoRA's rank-r factors and the
# SOLO/MOSAIC local heads -- so walking ``named_parameters()`` blindly both
# shifts every offset after them and, for ReLoRA, renames the base weight to
# ``<module>.base.weight``. A real round under those paradigms therefore died in
# the writer with "The size of tensor a (256) must match the size of tensor b
# (192)" (relora) or "a (32) must match b (0)" (solo/mosaic): the tensors ran
# past the reference vector. The helpers below keep the wire format
# byte-identical to the stock model: local tensors are skipped, and a ReLoRA
# adapter is folded into the weight position it actually updates, so the server
# needs no new layout to merge another round.
_LOCAL_ONLY_PREFIXES = ("engram.table.", "solo_heads.", "mtp_projs.")


def _lora_layers(model):
    """Map dotted module path -> LoRALinear wrapper (empty when ReLoRA is off)."""
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, _LoRALinear):
            out[name] = mod
    return out


def _is_server_param(name, lora_paths):
    """True when ``name`` occupies a slot in the server's flat vector."""
    if name == "engram.table" or name.startswith(_LOCAL_ONLY_PREFIXES):
        return False
    parent, _, leaf = name.rpartition(".")
    return not (parent in lora_paths and leaf in ("A", "B"))
