"""Forward pass and chunked cross-entropy over the tied output head."""
import logging, math
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..core import errors, config
from ..model import tokenizer, kernels

log = logging.getLogger("client")


def _splitk_grad_x(g, w, k_step=16384, force=False):
    """``g @ w`` summed over K slices instead of one long reduction.

    The head's input gradient is (chunk x 151 669) @ (151 669 x 1536): a tiny
    output over a K of 151 669. Measured on an M1 Max, that single GEMM runs at
    0.78 TFLOPS while the same FLOPs in slices of at most 32k run at 6.1-6.5,
    worth ~2 s of a 6.8 s step. Splitting adds fp32 summation-order noise only
    (max |diff| 3e-2 on values of magnitude ~400). Other devices keep one GEMM.
    """
    if not force and (g.device.type != "mps" or w.shape[0] <= k_step):
        return g @ w
    acc = torch.zeros(*g.shape[:-1], w.shape[1], dtype=g.dtype, device=g.device)
    for k in range(0, w.shape[0], k_step):
        acc += g[..., k:k + k_step] @ w[k:k + k_step]
    return acc


class _SplitKLinear(torch.autograd.Function):
    """F.linear whose input gradient goes through ``_splitk_grad_x``."""
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        gx = _splitk_grad_x(g, w) if ctx.needs_input_grad[0] else None
        gw = g.reshape(-1, g.shape[-1]).t() @ x.reshape(-1, x.shape[-1]) if ctx.needs_input_grad[1] else None
        return gx, gw


def _head_linear(x, w):
    """The vocab projection: split-K on MPS, plain F.linear everywhere else."""
    return _SplitKLinear.apply(x, w) if x.device.type == "mps" else F.linear(x, w)


def _chunk_ce(xs, w, ys, pos_step=64):
    """Cross-entropy without materialising the whole logits chunk in fp32.

    The fp32 upcast is the peak-memory hotspot ([B, chunk, vocab] doubles in
    size), so project a slice of positions at a time and accumulate the fp32
    sum. The final divide reproduces cross_entropy(reduction='mean') numerics.
    """
    B, T, _ = xs.shape
    total = torch.zeros((), dtype=torch.float32, device=xs.device)
    for i in range(0, T, pos_step):
        logits = _head_linear(xs[:, i:i + pos_step].to(w.dtype), w)
        total = total + F.cross_entropy(
            logits.reshape(-1, config.VOCAB_SIZE).float(),
            ys[:, i:i + pos_step].reshape(-1),
            reduction="sum",
        )
    return total / (B * T)

def _fwl(m, x, y, sl, ua, ad, ls=1.0, preview=False, loss_chunk=config.LOSS_CHUNK):
    sd = ad if ua else None; nc = max(1, math.ceil(sl / loss_chunk))
    ckpt = bool(getattr(m, 'use_ckpt', True))
    loss_ckpt = bool(getattr(m, 'use_loss_ckpt', ckpt))
    def compute():
        # Only read lm_head when the MX250 path is enabled; other models need not have one.
        host_weight = m.lm_head.weight if kernels._MX250_ATTN_DEVICE is not None else None
        if (host_weight is not None and m.main_device == kernels._MX250_ATTN_DEVICE
                and not ua and host_weight.device.type == "cpu" and host_weight.dtype == torch.float32
                and m.wte.weight is host_weight and sl == x.shape[1] and sl % loss_chunk == 0
                and y.min().item() >= 0 and y.max().item() < len(host_weight)):
            from .lowmem.mx250.head import StreamedCrossEntropy
            if not getattr(m, "_mx250_stream_reported", False):
                log.info("MX250 vocabulary streaming active: up to 512 rows per block, %.0f MiB head weight in RAM",
                         host_weight.numel() * host_weight.element_size() / 1024**2)
                m._mx250_stream_reported = True
            xe = m.forward_features(x, use_chunked=True, use_ckpt=ckpt, stream_dtype=None, head_w=host_weight)
            from .lowmem.mx250.budget import choose_rows, gpu_available, BudgetError
            try:
                rows = choose_rows(gpu_available(xe.device), 512, 16 * (xe.numel() // xe.size(-1) + xe.size(-1)))
            except BudgetError as exc:
                raise errors.CohortAbort(str(exc)) from exc
            if rows != getattr(m, "_mx250_last_rows", None):
                log.info("MX250 vocabulary block now %d rows", rows)
                m._mx250_last_rows = rows
            lo = StreamedCrossEntropy.apply(xe, host_weight, y, rows)
            return lo, xe, host_weight
        w = m.head_weight(sd)
        xe = m.forward_features(x, use_chunked=True, use_ckpt=ckpt, stream_dtype=sd, head_w=w)
        y_dev = y.to(xe.device)
        def loss_chunk_sum(i):
            args = (xe[:, i:i + loss_chunk, :], w, y_dev[:, i:i + loss_chunk])
            # Recomputing the loss head is only worth it when memory is tight. With room to
            # spare, project a whole chunk at once: 64-position slices shrink the
            # weight-gradient GEMMs and measured ~25% slower on MPS.
            if loss_ckpt: return checkpoint(_chunk_ce, *args, use_reentrant=False, preserve_rng_state=False)
            return _chunk_ce(*args, pos_step=loss_chunk)
        lo = sum(loss_chunk_sum(i) for i in range(0, sl, loss_chunk)) / nc
        return lo, xe, w
    if ua:
        with torch.autocast(device_type=m.main_device.type, dtype=ad): lo, xe, w = compute()
    else: lo, xe, w = compute()
    cards = []
    if preview:
        try:
            with torch.no_grad():
                B, T, C = xe.shape
                items = [(b, T - 1) for b in range(min(B, 3))]
                for offset in (24, 48, 72):
                    p = T - offset - 1
                    if p >= 9: items.append((0, p))
                items = items[:6]
                for b, p in items:
                    if p < 9 or p >= T: continue
                    start = max(0, p - 9); ctx_ids = x[b, start:p + 1].tolist(); target_id = int(y[b, p].item())
                    hidden = xe[b, p, :].unsqueeze(0).to(w.device, dtype=w.dtype); logits = F.linear(hidden, w).float()
                    probs = torch.softmax(logits[0], dim=-1); prob, pred = torch.max(probs, dim=0); pred_id = int(pred.item())
                    cards.append({'context': tokenizer.decode_ids(ctx_ids), 'target': tokenizer.decode_one(target_id), 'pred': tokenizer.decode_one(pred_id), 'match': bool(pred_id == target_id), 'prob': config.safe_float(prob.item()), 'target_id': int(target_id), 'pred_id': int(pred_id)})
        except Exception: cards = []
    return lo * ls, cards
