"""Loads the server's flat weight vector into a model's parameters."""

import torch

from crowdgpt.client.model import param_layout


def load_base_weights(model, fw):
    ft = torch.from_numpy(fw) if not isinstance(fw, torch.Tensor) else fw
    o = 0
    lora = param_layout._lora_layers(model)
    for n, p in model.named_parameters():
        if param_layout._is_server_param(n, lora):
            s = 1
            for d in p.shape:
                s *= int(d)
            src = ft[o : o + s].view(p.shape)
            if p.device.type == "privateuseone":
                src = src.to(device="cpu", dtype=p.dtype).contiguous()
                src = src.to(device=p.device)
            elif p.device.type != "cpu":
                src = src.to(device=p.device, dtype=p.dtype)
            # copy_ converts directly into an existing CPU parameter. A separate
            # FP32 conversion of the tied vocabulary weight costs ~889 MiB here.
            p.data.copy_(src)
            o += s
