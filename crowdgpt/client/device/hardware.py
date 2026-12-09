"""Backend and GPU discovery, device selection and pinning, accelerator error helpers."""
import gc, hashlib, json, logging, os, platform, re, subprocess, sys, tempfile, threading, time
import torch

from ..core import launcher, storage

log = logging.getLogger("client")


memory_config = {"ram_gb": 12, "is_auto_detected": False}
train_device, train_backend = None, None


# ── CROWDGPT-FREEZE-FIX v2 ─────────────────────────────────────────────────
# The WinForms message loop lives in .NET, but every pywebview event handler and
# every js_api call re-enters Python on the UI thread. The GIL is process-wide,
# so a worker thread sitting inside torch.cuda.is_available(), a cold cuBLAS/PTX
# JIT, torch_directml enumeration or `import bitsandbytes` stalls that re-entry
# and Windows paints "Not responding" — moving the work to a thread does not
# help. All of it now runs in a CHILD process and the verdict is cached on disk,
# so this process never touches a driver while the window is pumping.
CROWDGPT_FREEZE_FIX = 2

_GUI_MODE = False
_WARMUP = {"active": False}
_BACKEND_CACHE = {"available": None, "gpus": None, "preferred": None, "busy": False}
_BACKEND_LOCK = threading.Lock()
_HW_PROBE = {"data": None, "stamp": 0.0}
_HW_ORDER = ("cuda", "rocm", "mps", "xpu", "directml", "cpu")


def _hw_cache_file():
    return storage.CHECKPOINT_DIR / "hw_probe.json"


def _hw_cache_key():
    ver = getattr(torch, "version", None)
    raw = "|".join((
        str(getattr(torch, "__version__", "?")),
        str(getattr(ver, "hip", "") or ""),
        str(getattr(ver, "cuda", "") or ""),
        sys.platform, platform.machine(), str(sys.executable), launcher.CLIENT_VERSION,
    ))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _hw_cache_load():
    try:
        j = json.loads(_hw_cache_file().read_text(encoding="utf-8"))
        if j.get("key") != _hw_cache_key():
            return None
        if time.time() - float(j.get("at", 0)) > 7 * 24 * 3600:
            return None
        d = j.get("data")
        return d if isinstance(d, dict) and d.get("available") else None
    except Exception:
        return None


def _hw_cache_save(data):
    try:
        storage._write_private(_hw_cache_file(), json.dumps(
            {"key": _hw_cache_key(), "at": time.time(), "data": data}))
    except Exception:
        pass


_HW_PROBE_SRC = r"""
import json, os, sys
cfg = {}
try:
    cfg = json.loads(sys.argv[1])
except Exception:
    pass
for k, v in (cfg.get("env") or {}).items():
    os.environ[k] = v
out = {"available": {"cpu": True}, "gpus": [], "preferred": "cpu",
       "bnb": False, "bnb8": False, "bf16": False, "cc": "", "warmed": False,
       "torch": "", "hip": "", "error": None}
try:
    import torch
    out["torch"] = str(getattr(torch, "__version__", ""))
    hip = bool(getattr(torch.version, "hip", None))
    out["hip"] = str(getattr(torch.version, "hip", "") or "")
    try:
        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False
    out["available"]["cuda"] = bool(cuda_ok and not hip)
    out["available"]["rocm"] = bool(cuda_ok and hip)
    try:
        out["available"]["mps"] = bool(hasattr(torch.backends, "mps")
                                       and torch.backends.mps.is_available())
    except Exception:
        out["available"]["mps"] = False
    try:
        out["available"]["xpu"] = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
    except Exception:
        out["available"]["xpu"] = False
    try:
        import torch_directml
        out["available"]["directml"] = bool(torch_directml.is_available())
    except Exception:
        out["available"]["directml"] = False
    for b in ("cuda", "rocm", "mps", "xpu", "directml", "cpu"):
        if out["available"].get(b):
            out["preferred"] = b
            break
    if cuda_ok:
        try:
            arch = [str(a) for a in torch.cuda.get_arch_list()]
        except Exception:
            arch = []
        try:
            n = int(torch.cuda.device_count())
        except Exception:
            n = 0
        for i in range(n):
            try:
                p = torch.cuda.get_device_properties(i)
                need, ok = "rocm", True
                if not hip:
                    mj, mn = torch.cuda.get_device_capability(i)
                    need = "sm_%d%d" % (mj, mn)
                    ok = ((not arch) or (need in arch) or (need + "a" in arch)
                          or any(a.startswith("sm_%d" % mj) and a[3:].isdigit() for a in arch)
                          or any(a.startswith("compute_%d" % mj) and a[8:].isdigit() for a in arch))
                out["gpus"].append({"idx": i, "name": str(p.name),
                                    "vram_gb": round(int(p.total_memory) / (1024 ** 3), 1),
                                    "arch_ok": bool(ok), "arch_needed": need})
            except Exception:
                pass
        try:
            out["bf16"] = bool(torch.cuda.is_bf16_supported())
        except Exception:
            pass
        if not hip and out["gpus"]:
            try:
                mj, mn = torch.cuda.get_device_capability(0)
                out["cc"] = "sm_%d%d" % (mj, mn)
            except Exception:
                pass
    if cfg.get("bnb") and (out["available"]["cuda"] or out["available"]["rocm"]):
        try:
            import bitsandbytes as bnb
            out["bnb"] = True
            if hasattr(bnb, "optim") and hasattr(bnb.optim, "AdamW8bit") and cuda_ok:
                p = torch.nn.Parameter(torch.ones(8, device="cuda"))
                before = p.detach().clone()
                o = bnb.optim.AdamW8bit([p], lr=0.1)
                p.grad = torch.ones_like(p)
                o.step()
                out["bnb8"] = bool(not torch.allclose(before, p.detach()))
        except Exception:
            out["bnb"] = False
    if cfg.get("warm") and cuda_ok:
        try:
            idx = int(cfg.get("gpu") or 0)
            if idx >= max(1, len(out["gpus"])):
                idx = 0
            with torch.cuda.device(idx):
                a = torch.zeros(64, 64, device="cuda")
                for _ in range(3):
                    a = (a @ a) * 0.0 + 1.0
                float(a.sum().item())
                del a
            torch.cuda.empty_cache()
            out["warmed"] = True
        except Exception:
            out["warmed"] = False
except Exception as exc:
    out["error"] = "%s: %s" % (type(exc).__name__, exc)
sys.stdout.write("@@HW@@" + json.dumps(out) + "\n")
sys.stdout.flush()
"""


def _child_python():
    """Interpreter for helper processes. Under pythonw.exe sys.executable is pythonw.exe, whose child has no usable
    stdout: the hardware probe printed nothing, failed, and the client fell back to probing CUDA INSIDE the GUI
    process (GIL held for seconds = "Not responding"). Always use the console python.exe, hidden."""
    exe = sys.executable or "python"
    if sys.platform == "win32" and os.path.basename(exe).lower() == "pythonw.exe":
        cand = os.path.join(os.path.dirname(exe), "python.exe")
        if os.path.exists(cand): return cand
    return exe

_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def _hw_probe_subprocess(timeout_s=None, warm=False):
    """Run the probe in a CHILD process. communicate() releases the GIL, so the
    window keeps painting for the whole cold-driver / PTX-JIT wait."""
    if getattr(sys, "frozen", False):
        return None
    try:
        timeout_s = float(timeout_s if timeout_s is not None
                          else os.environ.get("CROWDGPT_HW_PROBE_TIMEOUT", "180"))
    except (TypeError, ValueError):
        timeout_s = 180.0
    cfg = {"warm": bool(warm),
           "bnb": os.environ.get("CROWDGPT_DISABLE_BNB") != "1",
           "gpu": _load_saved_gpu_idx() or 0,
           "env": {"PYTORCH_CUDA_ALLOC_CONF":
                       os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
                   "CROWDGPT_DISABLE_BNB": os.environ.get("CROWDGPT_DISABLE_BNB", "0")}}
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Same interpreter environment as the parent. An isolated `-I` child cannot see a
    # bitsandbytes installed in the user site or reached through PYTHONPATH, so the probe
    # answered bnb=False while the training process could import it: the capability header
    # advertised adamw8bit, the coordinator targeted an 8bit pool, and the cohort check
    # aborted after the 2 GB download. Keep -I only as a fallback for a child that cannot
    # start at all without isolation.
    for extra in ([], ["-I"]):
        try:
            proc = subprocess.Popen(
                [_child_python()] + extra + ["-c", _HW_PROBE_SRC, json.dumps(cfg)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL, cwd=str(tempfile.gettempdir()), env=env,
                creationflags=_NO_WINDOW)
        except Exception as e:
            log.warning(f"[hw] probe could not start: {e}")
            return None
        try:
            raw, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                proc.kill(); proc.communicate(timeout=5)
            except Exception:
                pass
            log.warning(f"[hw] probe timed out after {timeout_s:.0f}s")
            return None
        except Exception as e:
            try: proc.kill()
            except Exception: pass
            log.warning(f"[hw] probe failed: {e}")
            return None
        for line in (raw or b"").decode("utf-8", "replace").splitlines():
            if line.startswith("@@HW@@"):
                try:
                    d = json.loads(line[6:])
                    if isinstance(d, dict) and d.get("available"):
                        return d
                except Exception:
                    pass
        if extra:
            continue
        return None
    return None


def _hw_probe_inline_fallback():
    """Only used when a child process cannot be spawned (frozen build, no
    interpreter). Correctness beats smoothness on that rare path."""
    avail = _get_available_backends_inline()
    return {"available": avail, "gpus": _get_gpu_list_inline(),
            "preferred": next((b for b in _HW_ORDER if avail.get(b)), "cpu"),
            "bnb": None, "bnb8": None, "bf16": False, "cc": "",
            "error": "child probe unavailable; probed inline"}


def hw_probe(refresh=False, warm=False, publish=None):
    """Cached verdict, else a child-process probe. Safe from any thread."""
    with _BACKEND_LOCK:
        already = _BACKEND_CACHE["busy"]
        if not already:
            _BACKEND_CACHE["busy"] = True
    if already:
        # An in-flight probe (usually the UI warm-up) owns the answer. Wait for it instead
        # of returning None: the first task used to be built while the probe was pending,
        # so the bnb capability came from an inline import that could disagree with the
        # probe and abort the round after the weight download.
        deadline = time.time() + 120.0
        while _BACKEND_CACHE["busy"] and time.time() < deadline:
            time.sleep(0.1)
        return _HW_PROBE.get("data")
    try:
        data = _HW_PROBE.get("data")
        if data is None:
            data = _hw_cache_load()
        if data is None or refresh:
            got = _hw_probe_subprocess(warm=warm)
            if got is not None:
                data = got
                _hw_cache_save(data)
            elif data is None:
                data = _hw_probe_inline_fallback()
        if data is None:
            data = _hw_probe_inline_fallback()
        _HW_PROBE["data"] = data
        _HW_PROBE["stamp"] = time.time()
        _BACKEND_CACHE.update(available=dict(data.get("available") or {"cpu": True}),
                              gpus=list(data.get("gpus") or []),
                              preferred=data.get("preferred") or "cpu")
        if publish is not None:
            try:
                publish(data)
            except Exception as e:
                log.warning(f"[hw] publish failed: {e}")
        return data
    finally:
        with _BACKEND_LOCK:
            _BACKEND_CACHE["busy"] = False


def _publish_backends(api, data):
    honor = os.environ.get("CROWDGPT_HONOR_SAVED_BACKEND") == "1"
    idle = api.thread is None or not api.thread.is_alive()
    sel = api.selected_backend
    pref = data.get("preferred") or "cpu"
    if not honor and idle and sel == getattr(api, "_initial_backend", sel):
        if sel in ("", None, "auto"):
            api.selected_backend = pref
        elif sel == "cpu" and pref != "cpu":
            api.selected_backend = pref
        elif sel == "directml" and pref in ("cuda", "rocm", "mps", "xpu"):
            api.selected_backend = pref
    api.emit('backends', {'available': data.get("available") or {"cpu": True},
                          'current': api.selected_backend, 'probing': False})
    gpus = data.get("gpus") or []
    saved = _load_saved_gpu_idx()
    if not gpus:
        cur = 0
    elif saved is None or not any(g["idx"] == saved for g in gpus):
        cur = gpus[0]["idx"]
    else:
        cur = saved
    api.emit('gpus', {'list': gpus, 'current': cur})


def _probe_backends_now(api=None):
    """Child-process probe. Name kept so older call sites keep working."""
    return hw_probe(refresh=os.environ.get("CROWDGPT_HW_PROBE") == "refresh",
                    warm=True,
                    publish=(lambda d: _publish_backends(api, d)) if api is not None else None)


def probe_backends_async(api=None):
    threading.Thread(target=_probe_backends_now, args=(api,),
                     daemon=True, name="hw-probe").start()


def _get_available_backends_inline():
    backends = {}
    backends['cuda'] = torch.cuda.is_available() and not (hasattr(torch.version, 'hip') and torch.version.hip)
    backends['rocm'] = hasattr(torch.version, 'hip') and torch.version.hip and torch.cuda.is_available()
    backends['mps'] = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    backends['xpu'] = _xpu_available()
    try:
        import torch_directml
        backends['directml'] = torch_directml.is_available()
    except ImportError:
        backends['directml'] = False
    backends['cpu'] = True
    return backends


def _get_gpu_list_inline():
    try:
        if not torch.cuda.is_available():
            return []
        n = torch.cuda.device_count()
    except Exception:
        return []
    out = []
    for idx in range(n):
        try:
            props = torch.cuda.get_device_properties(idx)
            arch_ok, arch_needed, _ = _check_arch_compat(idx)
            out.append({"idx": idx, "name": str(props.name),
                        "vram_gb": round(int(props.total_memory) / (1024 ** 3), 1),
                        "arch_ok": arch_ok, "arch_needed": arch_needed})
        except Exception as e:
            log.warning(f"[gpu] probe {idx} failed: {e}")
    return out
# ── end CROWDGPT-FREEZE-FIX v2 helpers ─────────────────────────────────────


def get_available_backends():
    """GUI: serve the child-process verdict, never touch a driver on this thread.
    CLI / --doctor / --headless: probe inline (no window to stall)."""
    if _GUI_MODE:
        d = _HW_PROBE.get("data") or _hw_cache_load()
        if d and d.get("available"):
            return dict(d["available"])
        return {"cpu": True}
    return _get_available_backends_inline()


def _xpu_available():
    """Intel Arc / DC GPU. Modern PyTorch (>=2.4) supports XPU natively via
    torch.xpu; IPEX (`intel_extension_for_pytorch`) is deprecated and NOT
    installed by the current XPU wheel. The old import-gate silently disabled
    XPU on every modern Arc install."""
    try:
        return hasattr(torch, "xpu") and bool(torch.xpu.is_available())
    except Exception:
        return False

def get_best_default_backend():
    avail = get_available_backends()
    for bk in ['cuda', 'rocm', 'mps', 'xpu', 'directml', 'cpu']:
        if avail.get(bk): return bk
    return 'cpu'

def _pick_rocm_device(preferred_idx=None):
    candidates = []
    for idx in range(torch.cuda.device_count()):
        try:
            props = torch.cuda.get_device_properties(idx)
            candidates.append((idx, str(props.name), int(props.total_memory)))
        except Exception: pass
    if not candidates: raise RuntimeError("ROCm reports no usable GPU")
    if preferred_idx is not None:
        for idx, name, total in candidates:
            if idx == preferred_idx:
                torch.cuda.set_device(idx)
                log.info(f"[ROCM-FIX] Selected cuda:{idx} (user choice): {name} ({total / 1024**3:.1f} GB VRAM)")
                return torch.device(f"cuda:{idx}")
    preferred = [g for g in candidates if "radeon rx" in g[1].lower()]
    idx, name, total = max(preferred or candidates, key=lambda g: g[2])
    torch.cuda.set_device(idx)
    log.info(f"[ROCM-FIX] Selected cuda:{idx}: {name} ({total / 1024**3:.1f} GB VRAM)")
    return torch.device(f"cuda:{idx}")

def _check_arch_compat(device_idx):
    """Returns (compatible, arch_needed, arch_have). Only meaningful for CUDA.
    ROCm uses gfx names; always report compatible.

    Compatibility rules:
      1. Exact sm_XY match → runs natively.
      2. Any sm_X* with same major X in the wheel → runs natively (minor version fwd-compat
         within same major: sm_89 GPU runs sm_90 kernels? No — it runs sm_8X kernels.
         Actually a sm_89 GPU runs any sm_8X wheel binary, and JIT-compiles any compute_8X PTX.)
      3. Any compute_X* PTX in the wheel → runs via JIT (small startup cost).
      4. Otherwise: no path from this wheel → incompatible (this is the RTX 50-series case:
         sm_120 GPU, wheel has only sm_75..sm_90, no compute_12X PTX)."""
    if getattr(torch.version, "hip", None):
        return True, "rocm", []
    try:
        major, minor = torch.cuda.get_device_capability(device_idx)
    except Exception:
        return True, "?", []
    arch_needed = f"sm_{major}{minor}"
    try:
        arch_have = list(torch.cuda.get_arch_list())
    except Exception:
        arch_have = []
    if not arch_have:
        # Cannot determine — fail open (don't block training on older torch builds
        # that don't expose get_arch_list). Worst case: user sees the runtime
        # cudaErrorNoKernelImageForDevice instead of a pre-flight message.
        return True, arch_needed, []

    # 1. Exact match
    if arch_needed in arch_have or f"{arch_needed}a" in arch_have:
        return True, arch_needed, arch_have

    # 2. Any sm_X* in wheel with SAME MAJOR (Ada sm_89 gets sm_80/sm_86/sm_89, not sm_90)
    same_major_sm = any(
        h.startswith(f"sm_{major}") and h[3:].isdigit() for h in arch_have
    )
    if same_major_sm:
        return True, arch_needed, arch_have

    # 3. Any compute_X* PTX in wheel with SAME MAJOR (JIT path)
    same_major_ptx = any(
        h.startswith(f"compute_{major}") and h[8:].isdigit() for h in arch_have
    )
    if same_major_ptx:
        return True, arch_needed, arch_have

    # 4. No compatible path — this is the real "wrong wheel" case
    return False, arch_needed, arch_have


def get_gpu_list():
    """[{idx, name, vram_gb, arch_ok, arch_needed}, ...] — cached in GUI mode."""
    if _GUI_MODE:
        d = _HW_PROBE.get("data") or _hw_cache_load()
        return list((d or {}).get("gpus") or [])
    return _get_gpu_list_inline()


def _gpu_devices(backend=None):
    """[(index, name, uuid hex or "")] of the devices --gpu counts: CUDA/ROCm, or XPU with --backend xpu or no CUDA."""
    for ns in ((getattr(torch, "xpu", None),) if backend == "xpu" else (torch.cuda, getattr(torch, "xpu", None))):
        try:
            if ns is None or not ns.is_available(): continue
            n = int(ns.device_count())
        except Exception: continue
        out = []
        for i in range(n):
            try:
                p = ns.get_device_properties(i)
                out.append((i, str(p.name), re.sub(r"[^0-9a-f]", "", str(getattr(p, "uuid", "") or "").lower())))
            except Exception: out.append((i, f"device {i}", ""))
        return out
    return []


def _gpu_worker_id(base, key):
    """The install's id plus 8 hex of sha256(id|key): 25 characters for the usual 16-character id, never over the
    coordinator's 32-character [A-Za-z0-9_-] limit (a longer id is cut first, so the suffix always survives)."""
    return f"{base[:23]}-{hashlib.sha256(f'{base}|{key}'.encode()).hexdigest()[:8]}"


def _pin_gpu(idx, backend=None):
    """--gpu N / CROWDGPT_GPU=N: this process trains on device N only, as a device of its own. The coordinator keys a
    training client on account + X-Client-Device, so two GPUs running from one install were ONE client to it. Each
    worker's id is derived from the install's, keyed by the card's UUID when torch reports a usable one (the id
    follows the card, not its slot), else by the index. Raises RuntimeError naming the visible devices when N is
    not one of them."""
    devs = _gpu_devices(backend)
    if not any(i == idx for i, _n, _u in devs):
        seen = ", ".join(f"{i} = {n}" for i, n, _u in devs) or "none (no CUDA, ROCm or XPU device is visible)"
        raise RuntimeError(f"--gpu {idx}: there is no GPU {idx}. Available: {seen}")
    uuids = [u for _i, _n, u in devs]; u = uuids[idx]
    key = f"uuid:{u}" if u.strip("0") and uuids.count(u) == 1 else f"index:{idx}"   # blank or shared UUIDs: index
    storage.DEVICE_ID = _gpu_worker_id(storage._load_or_create_device_id(), key)
    storage._GPU_PIN, storage._GPU_TAG = idx, storage.DEVICE_ID.rsplit("-", 1)[1]
    storage._PART_SUFFIX = f".gpu-{storage._GPU_TAG}.part"
    storage._state_dir().mkdir(parents=True, exist_ok=True)
    log.info(f"[device] GPU {idx} ({devs[idx][1]}): id={storage.DEVICE_ID[:8]}…-{storage._GPU_TAG} (by {key.split(':')[0]}), files in {storage._state_dir().name}/")
    return storage.DEVICE_ID


def _parse_gpus_spec(spec):
    """Parse --gpus / CROWDGPT_GPUS value ('all' or comma-separated non-negative ints)."""
    raw = str(spec or "").strip()
    if not raw:
        raise ValueError("--gpus requires 'all' or comma-separated GPU indices (e.g. '0,1')")
    if raw.lower() == "all":
        return "all"
    out = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            raise ValueError(f"--gpus {spec!r}: empty device index")
        try:
            idx = int(p)
        except ValueError as err:
            raise ValueError(f"--gpus {spec!r}: {p!r} is not a GPU index") from err
        if idx < 0:
            raise ValueError(f"--gpus {spec!r}: GPU indices must be 0 or more")
        if idx not in out:
            out.append(idx)
    if not out:
        raise ValueError("--gpus requires at least one GPU index")
    return out


def _pin_multi_gpus(spec, backend=None):
    """--gpus SPEC / CROWDGPT_GPUS: train across multiple local GPUs inside ONE client and ONE
    pool slot via micro-batch parallelism over TARGET_ACCUM_STEPS. Preserves the single base
    DEVICE_ID so the whole machine is cross-checked against an independent external peer."""
    parsed = _parse_gpus_spec(spec)
    devs = _gpu_devices(backend)
    avail = {i: (n, u) for i, n, u in devs}
    if not avail:
        raise RuntimeError(f"--gpus {spec}: no CUDA, ROCm or XPU device is visible")
    if parsed == "all":
        indices = [i for i, _n, _u in devs]
    else:
        missing = [i for i in parsed if i not in avail]
        if missing:
            seen = ", ".join(f"{i} = {n}" for i, n, _u in devs)
            raise RuntimeError(f"--gpus {spec}: GPU {missing[0]} not found. Available: {seen}")
        indices = list(parsed)
    storage._MULTI_GPU_INDICES = indices
    storage._GPU_PIN = indices[0]
    names = ", ".join(f"{i}={avail[i][0]}" for i in indices)
    log.info(f"[device] Multi-GPU single-slot mode ({len(indices)} GPU(s)): {names} (primary={indices[0]})")
    return list(indices)


def _multi_gpu_heterogeneous():
    """True when --gpus spans multiple CUDA compute capabilities (force fp32 for numeric alignment)."""
    if len(storage._MULTI_GPU_INDICES) < 2 or train_backend != "CUDA":
        return False
    try:
        if not torch.cuda.is_available():
            return False
        caps = {torch.cuda.get_device_capability(i) for i in storage._MULTI_GPU_INDICES}
        return len(caps) > 1
    except Exception:
        return False


def _load_saved_gpu_idx():
    if storage._GPU_PIN is not None: return storage._GPU_PIN   # --gpu wins over the window's saved choice, for this process only
    try:
        if storage.GPU_SELECTION_FILE.exists():
            v = json.loads(storage.GPU_SELECTION_FILE.read_text()).get("index")
            if v is not None:
                return int(v)
    except Exception:
        pass
    return None


def _save_saved_gpu_idx(idx):
    try:
        storage.GPU_SELECTION_FILE.write_text(json.dumps({"index": int(idx)}))
    except Exception:
        pass


def _pick_cuda_device(preferred_idx=None):
    try:
        n = torch.cuda.device_count()
    except Exception:
        n = 0
    if n == 0:
        raise RuntimeError("CUDA reports no devices")
    idx = preferred_idx if (preferred_idx is not None and 0 <= preferred_idx < n) else 0
    try:
        torch.cuda.set_device(idx)
        name = torch.cuda.get_device_name(idx)
        log.info(f"[CUDA] Selected cuda:{idx}: {name}")
    except Exception:
        log.info(f"[CUDA] Selected cuda:{idx}")
    return torch.device(f"cuda:{idx}")


_arch_warned = set()
def _check_arch_and_warn(emit, device_idx):
    """Returns True if compatible. Logs a once-per-session warning with the fix if not."""
    compat, needed, have = _check_arch_compat(device_idx)
    if compat:
        return True
    if device_idx not in _arch_warned:
        _arch_warned.add(device_idx)
        try:
            name = torch.cuda.get_device_name(device_idx)
        except Exception:
            name = f"cuda:{device_idx}"
        have_s = ", ".join(have) if have else "(none)"
        emit('log', f"❌ GPU {device_idx} ({name}) requires {needed} but installed PyTorch only has: {have_s}")
        emit('log', f"   This is the classic RTX 50-series / Blackwell issue — PyTorch wheel was built for older GPUs.")
        emit('log', f"   Windows fix (cmd): \"%LOCALAPPDATA%\\CrowdGPT\\.venv\\Scripts\\pip.exe\" install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130")
        emit('log', f"   Linux fix: pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130")
        emit('log', f"   Or: pick a different GPU from the selector, or switch backend to CPU (slow).")
    return False


def _pick_directml_device(dml):
    try:
        devices = [(i, str(dml.device_name(i))) for i in range(dml.device_count())]
        if devices:
            preferred = [gpu for gpu in devices if "radeon rx" in gpu[1].lower()]
            idx, name = (preferred or devices)[0]
            log.info(f"[AMD-AUTO] DirectML device {idx}: {name}")
            return dml.device(idx)
    except Exception: pass
    return dml.device(0)

def _pick_xpu_device():
    if storage._GPU_PIN is None: return torch.device('xpu')   # unpinned: the current device, as before
    torch.xpu.set_device(storage._GPU_PIN)
    return torch.device(f"xpu:{storage._GPU_PIN}")

def detect_training_backend(force=None):
    saved_gpu = _load_saved_gpu_idx()
    if force and force != "auto":
        n = force.lower()
        if n == "cpu": return torch.device('cpu'), "CPU"
        if n == "cuda" and torch.cuda.is_available() and not getattr(torch.version, "hip", None):
            return _pick_cuda_device(saved_gpu), "CUDA"
        if n == "rocm" and hasattr(torch.version, 'hip') and torch.version.hip and torch.cuda.is_available():
            return _pick_rocm_device(saved_gpu), "ROCM"
        if n == "mps" and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(): return torch.device('mps'), "MPS"
        if n == "xpu" and _xpu_available():
            return _pick_xpu_device(), "XPU"
        if n == "directml":
            try:
                import torch_directml
                if torch_directml.is_available(): return _pick_directml_device(torch_directml), "DIRECTML"
            except ImportError: pass
    if torch.cuda.is_available() and not (hasattr(torch.version, 'hip') and torch.version.hip):
        return _pick_cuda_device(saved_gpu), "CUDA"
    if hasattr(torch.version, 'hip') and torch.version.hip and torch.cuda.is_available():
        return _pick_rocm_device(saved_gpu), "ROCM"
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(): return torch.device('mps'), "MPS"
    if _xpu_available():
        return _pick_xpu_device(), "XPU"
    try:
        import torch_directml
        if torch_directml.is_available(): return _pick_directml_device(torch_directml), "DIRECTML"
    except ImportError: pass
    return torch.device('cpu'), "CPU"

def _accel_name():
    """Name of the device this client trains on (the X-Client-Gpu-Name value)."""
    gpu = "UNKNOWN"
    try:
        if train_backend in ("CUDA", "ROCM") and torch.cuda.is_available():
            dev_idx = train_device.index if (train_device is not None and train_device.index is not None) else 0
            gpu = torch.cuda.get_device_name(dev_idx)
        elif train_backend == "XPU" and hasattr(torch, "xpu"):
            dev_idx = train_device.index if (train_device is not None and train_device.index is not None) else 0
            gpu = torch.xpu.get_device_name(dev_idx)
        elif train_backend: gpu = str(train_backend)
    except Exception: pass
    return gpu
def _is_directml(t):
    try: return t.device.type == 'privateuseone'
    except Exception: return False
def _is_directml_device(d):
    try: return d.type == 'privateuseone'
    except Exception: return False

def _is_accel_error(msg):
    m = msg.lower()
    return any(k in m for k in ("privateuse1", "unbox expects", "not implemented for", "not supported", "unsupported data type", "bfloat16", "internal assert", "dml", "scatter", "compilegraph", "out of memory", "allocation", "device_type", "not implemented for unique"))

_OOM_MARKERS = ("out of memory", "cublas_status_alloc_failed", "cudnn_status_alloc_failed",
                "cublas_status_not_initialized", "cusolver_status_alloc_failed")

def _is_oom(e):
    """Allocation failures count as OOM, including cuBLAS/cuDNN handle creation: when the GPU is full they fail
    with CUBLAS_STATUS_ALLOC_FAILED instead of 'out of memory' and used to skip the VRAM ladder entirely."""
    if isinstance(e, torch.cuda.OutOfMemoryError): return True
    if isinstance(e, RuntimeError):
        m = str(e).lower()
        return any(k in m for k in _OOM_MARKERS)
    return False

def _clear_accel_cache(device):
    try:
        if device is not None and device.type == 'cuda': torch.cuda.empty_cache()
        elif device is not None and device.type == 'xpu': torch.xpu.empty_cache()
        elif device is not None and device.type == 'mps': torch.mps.empty_cache()
    except Exception: pass
    gc.collect()

def _pick_autocast(backend):
    if backend in ("DIRECTML", "CPU"): return False, None
    try:
        if backend in ("CUDA", "ROCM") and torch.cuda.is_available() and torch.cuda.is_bf16_supported(): return True, torch.bfloat16
        if backend == "XPU" and hasattr(torch, "xpu") and torch.xpu.is_bf16_supported(): return True, torch.bfloat16
    except Exception: pass
    return False, None
