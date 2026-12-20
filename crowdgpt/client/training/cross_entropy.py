"""Forward pass and chunked cross-entropy over the tied output head."""

import logging
import math

import torch
import torch.nn.functional as F

from crowdgpt.client.core import config, errors, jsonsafe, profiler
from crowdgpt.client.model import kernels, tokenizer
from crowdgpt.client.training import head_projection

log = logging.getLogger("client")


def _chunk_ce(xs, w, ys, pos_step=64):
    """Cross-entropy without materialising the whole logits chunk in fp32.

    The fp32 upcast is the peak-memory hotspot ([B, chunk, vocab] doubles in
    size), so project a slice of positions at a time and accumulate the fp32
    sum. The final divide reproduces cross_entropy(reduction='mean') numerics.
    """
    B, T, _ = xs.shape
    total = torch.zeros((), dtype=torch.float32, device=xs.device)
    for i in range(0, T, pos_step):
        logits = head_projection._head_linear(xs[:, i : i + pos_step].to(w.dtype), w)
        total = total + F.cross_entropy(
            logits.reshape(-1, config.VOCAB_SIZE).float(),
            ys[:, i : i + pos_step].reshape(-1),
            reduction="sum",
        )
    return total / (B * T)


def _fused_head_pass(xe, w, y, loss_chunk, need_x, need_w):
    """The vocab head's loss, and optionally its gradients, in one pass over the chunks.

    Same value as `_chunk_ce` summed over `loss_chunk` slices and divided by the chunk
    count. For each chunk the fp32 logits become their own gradient in place
    (softmax - onehot, scaled by that chunk's share of the loss), feed the input and
    weight gradients, and are freed: one projection per chunk, one chunk of logits live.
    """
    B, T, _ = xe.shape
    nc = max(1, math.ceil(T / loss_chunk))
    total = torch.zeros((), dtype=torch.float32, device=xe.device)
    gx = torch.empty_like(xe) if need_x else None
    gw = torch.zeros_like(w) if need_w else None
    for i in range(0, T, loss_chunk):
        xs = xe[:, i : i + loss_chunk].to(w.dtype)
        n = xs.shape[0] * xs.shape[1]
        x2 = xs.reshape(n, -1)
        y2 = y[:, i : i + loss_chunk].reshape(-1)
        valid = y2 != -100  # F.cross_entropy's ignore_index
        tgt = y2.clamp_min(0).unsqueeze(1)
        # log_softmax rather than logsumexp: 3.8 vs 9.2 ms per [512, 151 669] on an M1 Max.
        logp = torch.log_softmax(F.linear(x2, w).float(), dim=-1)
        total = total - (logp.gather(1, tgt).squeeze(1) * valid).sum() / n
        if not (need_x or need_w):
            continue
        grad = logp.exp_()
        grad.scatter_add_(1, tgt, -valid.to(grad.dtype).unsqueeze(1))
        grad.mul_((valid.to(grad.dtype) / (n * nc)).unsqueeze(1))
        grad = grad.to(w.dtype)
        if need_x:
            gx[:, i : i + loss_chunk] = head_projection._splitk_grad_x(grad, w).reshape(xs.shape).to(xe.dtype)
        if need_w:
            gw.addmm_(grad.t(), x2)
        del logp, grad
    return total / nc, gx, gw


class _FusedHeadCE(torch.autograd.Function):
    """Vocab projection + cross-entropy whose gradients are computed in forward."""

    @staticmethod
    def forward(ctx, xe, w, y, loss_chunk):
        lo, ctx.gx, ctx.gw = _fused_head_pass(xe, w, y, loss_chunk, ctx.needs_input_grad[0], ctx.needs_input_grad[1])
        return lo

    @staticmethod
    def backward(ctx, g):
        gx, gw = ctx.gx, ctx.gw
        ctx.gx = ctx.gw = None  # hand the buffers over instead of holding them
        if gx is not None:
            gx.mul_(g)
        if gw is not None:
            gw.mul_(g)
        return gx, gw, None, None


def _fused_head_loss(xe, w, y, loss_chunk):
    """The head loss; with autograd on, its gradients are already computed when it returns."""
    if torch.is_grad_enabled() and (xe.requires_grad or w.requires_grad):
        return _FusedHeadCE.apply(xe, w, y, loss_chunk)
    return _fused_head_pass(xe, w, y, loss_chunk, False, False)[0]


def _fwl(m, x, y, sl, ua, ad, ls=1.0, preview=False, loss_chunk=config.LOSS_CHUNK):
    sd = ad if ua else None
    nc = max(1, math.ceil(sl / loss_chunk))
    ckpt = bool(getattr(m, "use_ckpt", True))
    loss_ckpt = bool(getattr(m, "use_loss_ckpt", ckpt))

    def compute():
        if getattr(m, "_is_crowd_v17", False):
            return m.forward_loss(x, y, sl=sl, stream_dtype=sd, loss_chunk=loss_chunk)
        # Only read lm_head when the MX250 path is enabled; other models need not have one.
        host_weight = m.lm_head.weight if kernels._MX250_ATTN_DEVICE is not None else None
        if (
            host_weight is not None
            and m.main_device == kernels._MX250_ATTN_DEVICE
            and not ua
            and host_weight.device.type == "cpu"
            and host_weight.dtype == torch.float32
            and m.wte.weight is host_weight
            and sl == x.shape[1]
            and sl % loss_chunk == 0
            and y.min().item() >= 0
            and y.max().item() < len(host_weight)
        ):
            from crowdgpt.client.training.lowmem.mx250.head import StreamedCrossEntropy

            if not getattr(m, "_mx250_stream_reported", False):
                log.info(
                    "MX250 vocabulary streaming active: up to 512 rows per block, %.0f MiB head weight in RAM",
                    host_weight.numel() * host_weight.element_size() / 1024**2,
                )
                m._mx250_stream_reported = True
            xe = m.forward_features(x, use_chunked=True, use_ckpt=ckpt, stream_dtype=None, head_w=host_weight)
            from crowdgpt.client.training.lowmem.mx250.budget import BudgetError, choose_rows, gpu_available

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
        # When memory is tight, the fused head keeps one chunk of logits live by computing
        # its gradients in forward (M1 Max, bs 2: 979 ms / 2.99 GiB, against 1160 ms /
        # 3.83 GiB for checkpointed chunks). With room to spare, plain chunks are faster
        # still (924 ms) but keep every chunk's logits until backward (6.83 GiB).
        if loss_ckpt:
            with profiler.section("forward.loss"):
                lo = _fused_head_loss(xe, w, y_dev, loss_chunk)
            return lo, xe, w
        with profiler.section("forward.loss"):
            lo = (
                sum(
                    _chunk_ce(xe[:, i : i + loss_chunk, :], w, y_dev[:, i : i + loss_chunk], pos_step=loss_chunk)
                    for i in range(0, sl, loss_chunk)
                )
                / nc
            )
        return lo, xe, w

    if ua:
        with torch.autocast(device_type=m.main_device.type, dtype=ad):
            lo, xe, w = compute()
    else:
        lo, xe, w = compute()
    cards = []
    if preview:
        try:
            with torch.no_grad():
                B, T, C = xe.shape
                items = [(b, T - 1) for b in range(min(B, 3))]
                for offset in (24, 48, 72):
                    p = T - offset - 1
                    if p >= 9:
                        items.append((0, p))
                items = items[:6]
                _pver = "v1.7" if getattr(m, "_is_crowd_v17", False) else "v1.6"
                for b, p in items:
                    if p < 9 or p >= T:
                        continue
                    start = max(0, p - 9)
                    ctx_ids = x[b, start : p + 1].tolist()
                    target_id = int(y[b, p].item())
                    hidden = xe[b, p, :].unsqueeze(0).to(w.device, dtype=w.dtype)
                    logits = F.linear(hidden, w).float()
                    probs = torch.softmax(logits[0], dim=-1)
                    prob, pred = torch.max(probs, dim=0)
                    pred_id = int(pred.item())
                    cards.append(
                        {
                            "context": tokenizer.decode_ids(ctx_ids, model_version=_pver),
                            "target": tokenizer.decode_one(target_id, model_version=_pver),
                            "pred": tokenizer.decode_one(pred_id, model_version=_pver),
                            "match": bool(pred_id == target_id),
                            "prob": jsonsafe.safe_float(prob.item()),
                            "target_id": int(target_id),
                            "pred_id": int(pred_id),
                        }
                    )
        except Exception:
            cards = []
    return lo * ls, cards
