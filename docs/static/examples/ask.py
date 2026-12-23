"""Continue a sentence with the published CrowdGPT model. Runs on the processor; no graphics card needed.

pip install torch safetensors transformers huggingface_hub
hf download Vxtzq/Crowd-v1.6 model_bf16.safetensors engram_bf16.safetensors --local-dir crowd
python ask.py crowd/model_bf16.safetensors crowd/engram_bf16.safetensors "The sea was calm and"
"""

import math
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer

VOCAB, WIDTH, LAYERS, HEADS, KV_HEADS, HEAD, MLP, ROWS = 151669, 1536, 24, 16, 4, 96, 2560, 227865

if len(sys.argv) < 4:
    sys.exit(__doc__)
torch.set_grad_enabled(False)

# All the weights are in one long list. Cut it into the parts of the model, in order.
weights = load_file(sys.argv[1])["weights"]
engram = load_file(sys.argv[2])["weights"].view(ROWS, WIDTH)
position = 0


def take(*shape):
    global position
    size = math.prod(shape)
    part = weights[position : position + size].view(*shape)
    position += size
    return part


tokens = take(VOCAB, WIDTH)
layers = []
for _ in range(LAYERS):
    layers.append(
        dict(
            norm1=(take(WIDTH), take(WIDTH)),
            q=take(HEADS * HEAD, WIDTH),
            k=take(KV_HEADS * HEAD, WIDTH),
            v=take(KV_HEADS * HEAD, WIDTH),
            out=take(WIDTH, WIDTH),
            norm2=(take(WIDTH), take(WIDTH)),
            gate=take(MLP, WIDTH),
            up=take(MLP, WIDTH),
            down=take(WIDTH, MLP),
        )
    )
last_norm = (take(WIDTH), take(WIDTH))
assert position == weights.numel(), "this file does not match the model described above"


def rotate(x, cos, sin):
    a, b = x[..., : HEAD // 2], x[..., HEAD // 2 :]
    return x * cos + torch.cat((-b, a), -1) * sin


def next_token_scores(ids):
    n = len(ids)
    angles = torch.outer(torch.arange(n).float(), 10000.0 ** (-torch.arange(0, HEAD, 2).float() / HEAD)).repeat(1, 2)
    cos, sin = angles.cos().to(weights.dtype), angles.sin().to(weights.dtype)
    ids = torch.tensor(ids)
    before = torch.cat((torch.zeros(1, dtype=torch.long), ids[:-1]))
    x = tokens[ids] + engram[(before * 1000003 + ids) % ROWS]  # the lookup table: one row for each pair of tokens
    for layer in layers:
        h = F.layer_norm(x, (WIDTH,), *layer["norm1"])
        q, k, v = (F.linear(h, layer[name]).view(n, -1, HEAD).transpose(0, 1) for name in "qkv")
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        k, v = (t.repeat_interleave(HEADS // KV_HEADS, 0) for t in (k, v))
        h = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
        x = x + F.linear(h.transpose(0, 1).reshape(n, WIDTH), layer["out"])
        h = F.layer_norm(x, (WIDTH,), *layer["norm2"])
        x = x + F.linear(F.silu(F.linear(h, layer["gate"])) * F.linear(h, layer["up"]), layer["down"])
    return F.linear(F.layer_norm(x[-1], (WIDTH,), *last_norm), tokens).float()


tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
ids = tokenizer(" ".join(sys.argv[3:])).input_ids
for _ in range(24):
    ids.append(int(next_token_scores(ids).argmax()))  # always the likeliest token, so the answer is repeatable
print(tokenizer.decode(ids))
