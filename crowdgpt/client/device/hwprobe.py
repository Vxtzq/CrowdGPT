"""Hardware probe in a child process, its on-disk cache, and the list of usable backends and GPUs."""
import hashlib, json, logging, os, platform, subprocess, sys, tempfile, threading, time
import torch

from crowdgpt.client.core import launcher, storage
from crowdgpt.client.device import device_state, accel, gpu_pin, burn_backend

log = logging.getLogger("client")


# ── CROWDGPT-FREEZE-FIX v2 ─────────────────────────────────────────────────
# The WinForms message loop lives in .NET, but every pywebview event handler and
# every js_api call re-enters Python on the UI thread. The GIL is process-wide,
# so a worker thread sitting inside torch.cuda.is_available(), a cold cuBLAS/PTX
# JIT, torch_directml enumeration or `import bitsandbytes` stalls that re-entry
# and Windows paints "Not responding" — moving the work to a thread does not
# help. All of it now runs in a CHILD process and the verdict is cached on disk,
# so this process never touches a driver while the window is pumping.
CROWDGPT_FREEZE_FIX = 2
_WARMUP = {"active": False}
_BACKEND_CACHE = {"available": None, "gpus": None, "preferred": None, "busy": False}
_BACKEND_LOCK = threading.Lock()
_HW_PROBE = {"data": None, "stamp": 0.0, "exit": None}   # exit: return code of the last probe child, or "timeout"
_HW_ORDER = ("cuda", "rocm", "mps", "xpu", "directml", "cpu")


def _hw_cache_file():
    return storage.CHECKPOINT_DIR / "hw_probe.json"


def _hw_cache_key():
    ver = getattr(torch, "version", None)
    raw = "|".join((
        str(getattr(torch, "__version__", "?")),
        "stub" if getattr(torch, "__crowdgpt_stub__", False) is True else "torch",
        str(getattr(ver, "hip", "") or ""),
        str(getattr(ver, "cuda", "") or ""),
        sys.platform, platform.machine(), str(sys.executable), launcher.CLIENT_VERSION,
        os.environ.get("HSA_OVERRIDE_GFX_VERSION", ""),
        burn_backend.find_burn_bin() or "",
        burn_backend.find_rs_bin() or "",
        burn_backend.v2_cache_fingerprint(),
        "burn-backend-1",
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
        if isinstance(d, dict) and d.get("available"):
            return burn_backend.decorate_probe(d)
        return None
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
usable = []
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
                if hip:
                    # Same rule as accel._rocm_arch_supported(): ROCm can segfault on a chip the build lacks.
                    gfx = str(getattr(p, "gcnArchName", "") or "").split(":")[0].strip().lower()
                    have = [a.split(":")[0].strip().lower() for a in arch if a.strip()]
                    need = gfx or "rocm"
                    ok = (not gfx) or (not have) or any(a.endswith("-generic") for a in have) or (gfx in have)
                else:
                    mj, mn = torch.cuda.get_device_capability(i)
                    need = "sm_%d%d" % (mj, mn)
                    ok = (not arch) or (need in arch) or (need + "a" in arch)
                    if not ok:
                        for a in arch:
                            d = a[3:] if a.startswith("sm_") else (a[8:] if a.startswith("compute_") else "")
                            if len(d) >= 2 and d.isdigit() and int(d[:-1]) == mj and int(d[-1]) <= mn:
                                ok = True
                                break
                out["gpus"].append({"idx": i, "name": str(p.name),
                                    "vram_gb": round(int(p.total_memory) / (1024 ** 3), 1),
                                    "arch_ok": bool(ok), "arch_needed": need})
            except Exception:
                pass
        usable = [g["idx"] for g in out["gpus"] if g["arch_ok"]]
        if hip and not usable and out["preferred"] == "rocm":
            out["preferred"] = next(b for b in ("mps", "xpu", "directml", "cpu") if out["available"].get(b))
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
    if cfg.get("bnb") and (out["available"]["cuda"] or (out["available"]["rocm"] and usable)):
        try:
            import bitsandbytes as bnb
            out["bnb"] = True
            if hasattr(bnb, "optim") and hasattr(bnb.optim, "AdamW8bit") and cuda_ok:
                p = torch.nn.Parameter(torch.ones(8, device="cuda:%d" % usable[0] if hip else "cuda"))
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
            if hip and idx not in usable:
                idx = usable[0] if usable else None
            if idx is None:
                raise RuntimeError("no GPU this build has code for")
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


def _hw_probe_subprocess(timeout_s=None, warm=False, gpu=None):
    """Run the probe in a CHILD process. communicate() releases the GIL, so the
    window keeps painting for the whole cold-driver / PTX-JIT wait. A child that
    gives no answer leaves its return code (or "timeout") in _HW_PROBE["exit"]."""
    if getattr(sys, "frozen", False):
        return None
    try:
        timeout_s = float(timeout_s if timeout_s is not None
                          else os.environ.get("CROWDGPT_HW_PROBE_TIMEOUT", "180"))
    except (TypeError, ValueError):
        timeout_s = 180.0
    probe_env = {"CROWDGPT_DISABLE_BNB": os.environ.get("CROWDGPT_DISABLE_BNB", "0")}
    alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    if alloc_conf:
        probe_env["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf
    elif getattr(getattr(torch, "version", None), "hip", None):
        probe_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
    cfg = {"warm": bool(warm),
           "bnb": os.environ.get("CROWDGPT_DISABLE_BNB") != "1",
           "gpu": gpu if gpu is not None else (gpu_pin._load_saved_gpu_idx() or 0),
           "env": probe_env}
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
            _HW_PROBE["exit"] = proc.returncode
        except subprocess.TimeoutExpired:
            try:
                proc.kill(); proc.communicate(timeout=5)
            except Exception:
                pass
            _HW_PROBE["exit"] = "timeout"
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
        # Only fall back to `-I` when the non-isolated child exited normally without a
        # verdict (e.g. broken PYTHONPATH or user site); a signal/native crash means
        # Python started and hit a driver crash, so preserve its exit code instead.
        if not extra and proc.returncode is not None and 0 <= proc.returncode < 0x80000000:
            continue
        return None
    return None


def _hw_probe_inline_fallback():
    """Only used when a child process cannot be spawned (frozen build, no
    interpreter). Correctness beats smoothness on that rare path."""
    avail = _get_available_backends_inline()
    gpus = _get_gpu_list_inline()
    no_rocm_gpu = bool(gpus) and not any(g["arch_ok"] for g in gpus)   # ROCm can segfault on those
    return {"available": avail, "gpus": gpus,
            "preferred": next((b for b in _HW_ORDER if avail.get(b) and not (b == "rocm" and no_rocm_gpu)), "cpu"),
            "bnb": None, "bnb8": None, "bf16": False, "cc": "",
            "error": "child probe unavailable; probed inline"}


def hw_probe(refresh=False, warm=False, publish=None):
    """Cached verdict, else a child-process probe. Safe from any thread."""
    if not burn_backend.torch_available():
        data = burn_backend.burn_only_probe()
        _HW_PROBE["data"] = data
        _HW_PROBE["stamp"] = time.time()
        _BACKEND_CACHE.update(available=dict(data["available"]),
                              gpus=[], preferred=data["preferred"])
        if publish is not None:
            try:
                publish(data)
            except Exception as e:
                log.warning(f"[hw] publish failed: {e}")
        return data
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
        data = burn_backend.decorate_probe(data)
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
    tb = device_state.train_backend
    if sel in ("", None, "auto"):
        api.selected_backend = (str(tb).strip().lower() if (not idle and tb) else pref)
    elif not honor and idle and sel == getattr(api, "_initial_backend", sel):
        if sel == "cpu" and pref != "cpu":
            api.selected_backend = pref
        elif sel == "directml" and pref in ("cuda", "rocm", "mps", "xpu"):
            api.selected_backend = pref
    avail = burn_backend.with_available(data.get("available"), data)
    if (burn_backend.torch_stub_active()
            and not burn_backend.is_burn_backend(api.selected_backend)
            and any(avail.get(k) for k in burn_backend.NATIVE_KEYS)):
        api.selected_backend = burn_backend.preferred_backend(avail)
    elif (burn_backend.torch_stub_active() and not honor and idle
            and burn_backend.is_burn_backend(sel) and sel == getattr(api, "_initial_backend", None)):
        # Flash: a saved Burn backend moves to crowdgpt-rs once its check passed here, and a saved
        # crowdgpt-rs that no longer passes goes back to Burn. A choice made in this session stays.
        best = burn_backend.preferred_backend(avail)
        if best != sel and (burn_backend.is_rs_backend(best) or burn_backend.is_rs_backend(sel)):
            api.selected_backend = best
    # Send the server OS so a browser on another OS renders this machine's backend list.
    api.emit('backends', {'available': avail,
                          'current': api.selected_backend, 'probing': False,
                          'os': platform.system()})
    gpus = data.get("gpus") or []
    gpu_ev = gpu_pin._gpus_event(gpus)
    api.emit('gpus', gpu_ev)
    if hasattr(api, "_emit_training_options"):
        api._emit_training_options(available=avail, gpus=gpus,
                                   selected_gpus=gpu_ev.get("selected"), probing=False)


def _probe_backends_now(api=None):
    """Child-process probe. Name kept so older call sites keep working."""
    if burn_backend.torch_available():
        burn_backend.fetch_rs()     # Flash fetches and checks it in burn_only_probe
    if burn_backend.v2_optin_active():
        burn_backend.prepare_v2()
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
    backends['xpu'] = accel._xpu_available()
    try:
        import torch_directml
        backends['directml'] = torch_directml.is_available()
    except ImportError:
        backends['directml'] = False
    backends['cpu'] = True
    backends.update(burn_backend.available_backends({"available": dict(backends)}))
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
            arch_ok, arch_needed, _ = accel._check_arch_compat(idx)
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
    if device_state._GUI_MODE:
        d = _HW_PROBE.get("data") or _hw_cache_load()
        if d and d.get("available"):
            return burn_backend.with_available(d["available"], d)
        return burn_backend.with_available({"cpu": True}, {})
    return _get_available_backends_inline()

def get_best_default_backend():
    avail = get_available_backends()
    for bk in ['cuda', 'rocm', 'mps', 'xpu', 'directml', 'cpu']:
        if bk == 'rocm' and avail.get(bk) and _rocm_skip_note(): continue
        if avail.get(bk): return bk
    return 'cpu'


def _rocm_skip_note():
    """Why ROCm is left out, or None. Only when this is a ROCm build and it has code for none of the GPUs."""
    if not getattr(getattr(torch, "version", None), "hip", None):
        return None
    gpus = get_gpu_list()
    if not gpus or any(g.get("arch_ok", True) for g in gpus):
        return None
    try:
        have = [str(a).split(":")[0] for a in torch.cuda.get_arch_list()]
    except Exception:
        have = []
    names = ", ".join(f"{g['name']} ({g['arch_needed']})" for g in gpus)
    return (f"ROCm left out: this PyTorch build has no code for {names}, only for {', '.join(have) or 'other chips'}. "
            "ROCm can crash on such a chip, so CrowdGPT won't train on it. HSA_OVERRIDE_GFX_VERSION can map it "
            "to a chip the build has, see docs/ROCM_TUNING.md.")


def get_gpu_list():
    """[{idx, name, vram_gb, arch_ok, arch_needed}, ...] — cached in GUI mode."""
    if device_state._GUI_MODE:
        d = _HW_PROBE.get("data") or _hw_cache_load()
        return list((d or {}).get("gpus") or [])
    return _get_gpu_list_inline()
