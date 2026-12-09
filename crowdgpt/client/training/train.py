"""One training step: chunked loss, OOM degrade ladder, MTP and paradigm hooks, model build, mid-unit checkpoint."""
import ctypes, gc, logging, math, os, re, sys
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..core import errors, config, storage
from ..model import tokenizer, attention, transformer
from ..device import hardware
from . import optim

log = logging.getLogger("client")


class UnitCheckpoint:
    """Opt-in mid-unit resume: model + optimizer + counters every N steps.

    Off by default because a full state dict is ~1.4 GB. Enable with
    CROWDGPT_UNIT_CHECKPOINT_EVERY=<steps>; a checkpoint is keyed by task id and
    removed once the delta is handed to the uploader.
    """
    def __init__(self, task_id, every):
        safe = re.sub(r"[^0-9A-Za-z_.-]", "_", str(task_id))[:120]
        self.path = storage._state_dir() / "unit_resume" / f"{safe}.pt"
        self.every = max(0, int(every))
        self._last = 0

    @classmethod
    def from_env(cls, task_id):
        try: every = int(os.environ.get("CROWDGPT_UNIT_CHECKPOINT_EVERY", "0") or 0)
        except ValueError: every = 0
        return cls(task_id, every)

    @property
    def enabled(self): return self.every > 0

    def load(self, model, optimizers):
        if not self.enabled or not self.path.exists(): return None
        applied = False
        try:
            state = torch.load(self.path, map_location="cpu", weights_only=False)
            model_state = state["model"]
            if isinstance(optimizers[0], optim._MultiOpt): optimizers[0].check_state_dict(state["optim_base"])
            applied = True   # a failure from here on can leave a partial restore, so the round must stop
            model.load_state_dict(model_state, strict=False)
            for opt, key in zip(optimizers, ("optim_base", "optim_engram")):
                opt.load_state_dict(state[key])
            return state.get("counters") or {}
        except Exception as e:
            self.clear()
            if applied: raise RuntimeError(f"Unit checkpoint application failed: {e}") from e
            log.warning(f"Unit checkpoint load failed ({e}); starting the unit over")
            return None

    def maybe_save(self, model, optimizers, *, micro_step, tt, loss_sum, loss_sq, loss_count, opt_steps=0):
        if not self.enabled or micro_step - self._last < self.every: return
        self._last = micro_step
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        try:
            torch.save({"schema": "ng-unit-1", "model": model.state_dict(),
                        "optim_base": optimizers[0].state_dict(),
                        "optim_engram": optimizers[1].state_dict(),
                        "counters": {"micro_step": int(micro_step), "tokens": int(tt),
                                     "loss_sum": float(loss_sum), "loss_sq": float(loss_sq),
                                     "loss_count": int(loss_count), "opt_steps": int(opt_steps)}},
                       tmp)
            os.replace(tmp, self.path)
        except Exception as e:
            log.warning(f"Unit checkpoint save failed: {e}")
            try: tmp.unlink()
            except OSError: pass

    def clear(self):
        try: self.path.unlink(missing_ok=True)
        except OSError as e: log.warning(f"Could not delete unit checkpoint {self.path}: {e}")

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
        host_weight = m.lm_head.weight if attention._MX250_ATTN_DEVICE is not None else None
        if (host_weight is not None and m.main_device == attention._MX250_ATTN_DEVICE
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

def _oom_rung_changes_placement(stage):
    """Rungs 4/5 only shrink the loss chunk; rebuilding Adam would lose its moments."""
    return int(stage) not in (4, 5)

class DegradeLadder:
    def __init__(self, model, on_step_down=None, *, allow_cpu_fallback=True):
        self.allow_cpu_fallback = allow_cpu_fallback
        self.model = model; self.stage = 0
        base_chunk = getattr(model, 'loss_chunk_hint', config.LOSS_CHUNK)
        self.loss_chunk = min(base_chunk, 128) if model.backend_name == "ROCM" else base_chunk
        self.on_step_down = on_step_down
    def step_down(self, emit) -> bool:
        m = self.model
        while True:
            self.stage += 1; s = self.stage
            if s == 1:
                if not m.head_on_gpu: continue
                emit('log', "🔻 VRAM rung 1: head weights → system RAM"); m.force_head_cpu()
            elif s == 2:
                if m.gpu_layers <= 0: continue
                cur, nxt = m.gpu_layers, m.gpu_layers // 2
                emit('log', f"🔻 VRAM rung 2: resident blocks {cur} → {nxt}"); m.set_gpu_layers(nxt)
            elif s == 3:
                if m.gpu_layers <= 0: continue
                emit('log', "🔻 VRAM rung 3: all blocks streamed"); m.set_gpu_layers(0)
            elif s == 4:
                old, new = self.loss_chunk, max(32, self.loss_chunk // 2)
                if new == old: continue
                self.loss_chunk = new; emit('log', f"🔻 VRAM rung 4: LOSS_CHUNK {old} → {new}")
            elif s == 5:
                old, new = self.loss_chunk, max(16, self.loss_chunk // 2)
                if new == old: continue
                self.loss_chunk = new; emit('log', f"🔻 VRAM rung 5: LOSS_CHUNK {old} → {new}")
            elif s == 6:
                if m.main_device.type == 'cpu': return False
                if not self.allow_cpu_fallback:
                    raise errors.CohortAbort("GPU memory exhausted. This cohort cannot switch to CPU during a round.")
                emit('log', "🔻 VRAM rung 6: hard fallback — CPU-only"); m.to_cpu_only(); self.loss_chunk = 16
            else: return False
            break
        if self.on_step_down is not None:
            try: self.on_step_down(self)
            except errors.CohortAbort: raise
            except Exception: pass
        hardware._clear_accel_cache(m.accel_device); return True

def _train_step_safe(model, x, y, sl, ua, ad, ls, preview, ladder, emit):
    while True:
        try:
            lo, cards = _fwl(model, x, y, sl, ua, ad, ls, preview=preview, loss_chunk=ladder.loss_chunk)
            lo = _add_mtp(model, lo, x, y, loss_scale=ls)
            lo.backward()
            if getattr(model, "_mx250_stream_reported", False) and not getattr(model, "_mx250_micro_reported", False):
                emit("log", "MX250 first micro-step OK: forward and backward completed.")
                model._mx250_micro_reported = True
            return lo, cards
        except RuntimeError as e:
            if not hardware._is_oom(e): raise
            emit('log', f"💥 OOM detected: {str(e).splitlines()[0]}"); hardware._clear_accel_cache(model.accel_device)
            if attention._MX250_ATTN_DEVICE is not None:
                import traceback
                for frame in traceback.extract_tb(e.__traceback__)[-8:]:
                    emit('log', f"MX250 OOM location: {Path(frame.filename).name}:{frame.lineno} {frame.name}: {frame.line or ''}")
                raise errors.CohortAbort("MX250: CUDA memory exhausted; stopping this round before an incomplete update.") from e
            # Checkpointing is the cheapest rung: restore it before giving up GPU
            # residency or lowering the batch size.
            if not getattr(model, 'use_ckpt', True) or not getattr(model, 'use_loss_ckpt', True):
                model.use_ckpt = True
                model.use_loss_ckpt = True
                for p in model.parameters(): p.grad = None
                emit('log', "   re-enabled activation checkpointing; retrying same batch")
                continue
            # A backward that died mid-flight can leave partially written grads. Drop every
            # parameter's grad (including sparse engram rows) before retrying; optimizers keep
            # their Adam moments, so no rebuild is needed. This also discards grads accumulated
            # earlier in the window — correctness beats reusing a contaminated accumulator.
            for p in model.parameters(): p.grad = None
            if not ladder.step_down(emit): emit('log', "💀 OOM even at CPU-only"); raise
            emit('log', f"   retrying same batch at ladder stage {ladder.stage}")

_MTP = {"loaded": False, "cfg": None}


def _mtp_config():
    """``CROWDGPT_MTP_TOKENS`` resolved once. None keeps the stock path untouched."""
    if not _MTP["loaded"]:
        try:
            from . import mtp as crowd_mtp
            _MTP["cfg"] = crowd_mtp.config_from_env()
        except Exception as exc:
            # A broken import must not stop a volunteer training next-token only.
            print(f"⚠️ MTP disabled ({exc})", flush=True)
            _MTP["cfg"] = None
        _MTP["loaded"] = True
    return _MTP["cfg"]


def _attach_mtp(model, emit=None):
    """Give the trunk extra prediction depths when the run asked for them."""
    cfg = _mtp_config()
    if cfg is None: return None
    try:
        from . import mtp as crowd_mtp
        info = crowd_mtp.attach(model, cfg)
    except Exception as exc:
        if emit: emit('log', f"⚠️ MTP could not attach ({exc}); training next-token only")
        return None
    if emit: emit('log', f"🔮 MTP active: {info['depths']} extra depth(s), weight {info['weight']}")
    return cfg


def _add_mtp(model, loss, x, y, loss_scale=1.0):
    """Fold the multi-token term into the step's loss (no-op when unattached).

    Only the whole-trunk path can use it: a MOSAIC/SOLO slice has no readout of
    its own, which is the same reason its local objective is auxiliary-head
    based. Deliberately not wrapped in a bare except — a broken auxiliary loss
    should fail the step loudly rather than silently train something else.
    """
    cfg = _mtp_config()
    if cfg is None: return loss
    from . import mtp as crowd_mtp
    return loss + crowd_mtp.mtp_loss(model, x, y, cfg) * float(loss_scale)


def _build_model(bn, device, iw, ie, emit, bs=1, sl=config.MAX_SEQ_LEN,
                 u8_override=None, act_bytes_override=None, force_head_cpu=False, optim_offload=False):
    # Before the weights land on the device, so the check has memory to spare. Cached per device.
    attention._select_attention(device, sl, hardware._pick_autocast(bn), emit)
    model = transformer.SotaGPT(bn, device, gpu_layers=None, bs=bs, sl=sl,
                    u8_override=u8_override, act_bytes_override=act_bytes_override,
                    force_head_cpu=force_head_cpu, optim_offload=optim_offload)
    model.engram.table.to(model.engram_device); model.load_base_weights(iw)
    if config.ENGRAM_ACTIVE and ie is not None: model.engram.table.weight.data.copy_(ie.view(model.engram.table.weight.shape))
    model.engram.table.to(model.engram_device)
    _attach_paradigm(model, emit)
    _attach_mtp(model, emit)
    model.train()
    transformer._apply_block_compile(model, bs, sl, hardware._pick_autocast(bn), emit)
    return model


def _attach_paradigm(model, emit=None):
    """Prepare ``model`` for the selected paradigm. Returns the object, or None.

    Selection is by env/CLI only, so an unset ``CROWDGPT_PARADIGM`` leaves the
    stock backprop round completely unchanged — that is the default path and it
    must stay bit-identical for the existing fleet.
    """
    name = config._paradigm_name()
    if not name or name == "backprop":
        return None
    try:
        from .paradigms import registry as cp
        par = cp.select(
            name,
            solo_modules=int(os.environ.get("CROWDGPT_SOLO_MODULES", "2") or 2),
            relora_rank=int(os.environ.get("CROWDGPT_RELORA_RANK", "8") or 8),
            mosaic_slices=int(os.environ.get("CROWDGPT_MOSAIC_SLICES", "2") or 2),
            mosaic_local_steps=int(os.environ.get("CROWDGPT_MOSAIC_LOCAL_STEPS") or cp.ParadigmConfig.mosaic_local_steps),
            dust_population=int(os.environ.get("CROWDGPT_DUST_POPULATION", "16") or 16),
            dust_sigma=float(os.environ.get("CROWDGPT_DUST_SIGMA", "0.01") or 0.01),
        )
        info = par.attach(model)
    except Exception as exc:
        if emit: emit('log', f"⚠️ paradigm {name!r} could not attach ({exc}); staying on backprop")
        return None
    model.paradigm_obj = par
    if emit: emit('log', f"🧠 paradigm {name} active: {info}")
    return par


def _paradigm_step_safe(model, x, y, sl, ua, ad, ls, ladder, emit):
    """One step through the attached paradigm, with the same OOM ladder as backprop.

    The paradigm owns credit assignment, so this is the seam where a foreign
    method plugs into the round loop: ``_fwl``'s single whole-trunk backward is
    only the backprop case.
    """
    par = getattr(model, "paradigm_obj", None)
    if par is None: return _train_step_safe(model, x, y, sl, ua, ad, ls, False, ladder, emit)
    chunk = getattr(ladder, "loss_chunk", config.LOSS_CHUNK)
    while True:
        try:
            if ua:
                with torch.autocast(device_type=model.main_device.type, dtype=ad):
                    loss = par.step(model, x, y, loss_scale=ls, loss_chunk=chunk)
            else:
                loss = par.step(model, x, y, loss_scale=ls, loss_chunk=chunk)
            return torch.tensor(float(loss)), []
        except RuntimeError as e:
            if not hardware._is_oom(e): raise
            if emit: emit('log', f"💥 OOM in paradigm {par.name}; walking the degrade ladder")
            hardware._clear_accel_cache(model.accel_device)
            for prm in model.parameters(): prm.grad = None
            if not getattr(model, 'use_ckpt', True):
                model.use_ckpt = True; continue
            if not ladder.step_down(emit): raise


def _train_step(model, x, y, sl, ua, ad, ls, preview, ladder, emit):
    """Dispatch one step: paradigm-driven when one is attached, else backprop."""
    if getattr(model, "paradigm_obj", None) is not None:
        return _paradigm_step_safe(model, x, y, sl, ua, ad, ls, ladder, emit)
    return _train_step_safe(model, x, y, sl, ua, ad, ls, preview, ladder, emit)


@torch.no_grad()
def _sync_replica_weights(primary, replicas):
    """Broadcast primary model weights to secondary local GPU replicas."""
    src_params = list(primary.parameters())
    devs = set()
    for rep in replicas:
        for sp, rp in zip(src_params, rep.parameters()):
            rp.data.copy_(sp.data, non_blocking=True)
            if rp.device.type in ("cuda", "xpu"):
                devs.add(rp.device)
    for dev in devs:
        try:
            if dev.type == "cuda": torch.cuda.synchronize(dev)
            elif dev.type == "xpu": torch.xpu.synchronize(dev)
        except Exception:
            pass

def _weights_finite(model, chunk=1 << 24):
    """True when every parameter, engram table included, is finite. Chunked, so the CPU-resident
    engram table never needs a 350 MB boolean temporary."""
    for p in model.parameters():
        flat = p.detach().reshape(-1)
        for i in range(0, flat.numel(), chunk):
            if not bool(torch.isfinite(flat[i:i + chunk]).all()): return False
    return True

def _rss_gb():
    """Resident set of this process in GB, or 0.0 where /proc is unavailable."""
    try:
        with open(f"/proc/{os.getpid()}/status", "r", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return 0.0

def _trim_heap():
    """Hand freed memory back to the OS.

    Every task allocates and drops about 2.5 GB (the flat base weights plus the engram
    copy) and the engram optimizer holds two full-size moment tensors. Python's free()
    returns those blocks to the allocator, not to the system, so without this the
    process keeps the high-water mark of the biggest task it ever ran. On Windows that
    is the difference between 12 GB and 30 GB, because the CRT heap never coalesces.
    """
    gc.collect()
    try:
        if sys.platform == "win32":
            # _heapmin merges free blocks inside the CRT heap and releases whole pages;
            # SetProcessWorkingSetSize(-1, -1) then pushes what is still resident into the
            # standby list. Together they are the Windows equivalent of malloc_trim.
            ctypes.CDLL("msvcrt")._heapmin()
            k32 = ctypes.WinDLL("kernel32")
            k32.SetProcessWorkingSetSize(k32.GetCurrentProcess(), ctypes.c_size_t(-1),
                                         ctypes.c_size_t(-1))
        elif sys.platform == "darwin":
            # macOS has no malloc_trim; this asks every malloc zone to return free pages.
            ctypes.CDLL("/usr/lib/libSystem.B.dylib").malloc_zone_pressure_relief(None, 0)
        else:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError): pass  # no trim call on this libc (e.g. musl); gc already ran
