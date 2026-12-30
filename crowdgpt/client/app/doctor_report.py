"""Collects the --doctor checks into one report."""
import datetime, os, platform, shutil
import torch
from crowdgpt.client.core import launcher, storage, config
from crowdgpt.client.device import device_state, gpu_pin, hwprobe, vram_budget, optim_capability, batch_sizing, burn_backend, v2_release

from crowdgpt.client.app import doctor_probes


def _doctor_add(checks, category, name, status, detail):
    checks.append({"category": category, "name": name, "status": status, "detail": str(detail)})

def _doctor_summary(checks):
    counts = {"ok": 0, "warn": 0, "fail": 0, "info": 0}
    for check in checks:
        counts[check["status"]] = counts.get(check["status"], 0) + 1
    return counts

def _doctor_collect_report(args):
    checks = []
    client_path = launcher.CLIENT_FILE.resolve()
    _doctor_add(checks, "Client", "version", "ok", f"{launcher.CLIENT_VERSION} at {client_path}")
    package = doctor_probes._doctor_package_probe()
    if package["state"] == "release":
        _doctor_add(checks, "Client", "package", "ok", f"client.py, client.html and the {launcher.PACKAGE} package match the signed release {launcher.CLIENT_VERSION}")
    elif package["state"] == "dev":
        differs = package["differs"]
        _doctor_add(checks, "Client", "package", "warn",
                    f"dev mode: {len(differs)} file(s) differ from the signed release {launcher.CLIENT_VERSION} and are used as they are: "
                    + ", ".join(differs[:10]) + (f" and {len(differs) - 10} more" if len(differs) > 10 else "")
                    + ". If you did not change them yourself, put the released files back with: python client.py --repair")
    else:
        _doctor_add(checks, "Client", "package", "info",
                    f"unknown: no signed manifest of version {launcher.CLIENT_VERSION} on disk "
                    f"({' or '.join(launcher._LOCAL_MANIFESTS)}), so the files were not compared with a release")
    _doctor_add(checks, "Client", "python", "ok", f"{platform.python_version()} ({platform.python_implementation()})")
    _doctor_add(checks, "Client", "platform", "ok", f"{platform.system()} {platform.release()} {platform.machine()}")

    cpu_count = os.cpu_count() or 0
    ram_gb = None
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / 1024**3
    except Exception:
        try:
            if hasattr(os, "sysconf"):
                ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
        except Exception:
            ram_gb = None
    if cpu_count:
        _doctor_add(checks, "System", "cpu", "ok", f"{cpu_count} logical core(s)")
    else:
        _doctor_add(checks, "System", "cpu", "warn", "could not determine logical CPU count")
    _doctor_add(checks, "System", "ram", "ok" if ram_gb else "warn", f"{ram_gb:.1f} GB" if ram_gb else "could not determine total RAM")

    checkpoint = storage.CHECKPOINT_DIR.resolve()
    checkpoint_parent = next(path for path in (checkpoint, *checkpoint.parents) if path.exists())
    checkpoint_writable = checkpoint_parent.is_dir() and os.access(checkpoint_parent, os.W_OK | os.X_OK)
    checkpoint_error = f"check access to {checkpoint_parent}"
    _doctor_add(checks, "Storage", "checkpoint", "ok" if checkpoint_writable else "fail",
                f"{storage.CHECKPOINT_DIR} is writable" if checkpoint_writable else f"{storage.CHECKPOINT_DIR} is not writable ({checkpoint_error})")
    try:
        usage = shutil.disk_usage(checkpoint_parent)
        _doctor_add(checks, "Storage", "disk", "ok", f"{usage.free / 1024**3:.1f} GB free of {usage.total / 1024**3:.1f} GB")
    except Exception as exc:
        _doctor_add(checks, "Storage", "disk", "warn", f"could not read disk usage: {type(exc).__name__}: {exc}")

    required_packages = ["torch", "numpy", "requests", "transformers", "huggingface_hub", "safetensors"]
    optional_packages = ["rich", "psutil", "pywebview", "bitsandbytes", "sentencepiece", "tiktoken", "torch-directml"]
    package_versions = {}
    for name in required_packages:
        version = doctor_probes._doctor_package_version(name)
        package_versions[name] = version
        _doctor_add(checks, "Packages", name, "ok" if version else "fail", version or "not installed")
    for name in optional_packages:
        version = doctor_probes._doctor_package_version(name)
        package_versions[name] = version
        _doctor_add(checks, "Packages", name, "ok" if version else "info", version or "not installed (optional)")

    available = hwprobe.get_available_backends()
    available_names = [name for name, present in available.items() if present]
    _doctor_add(checks, "Backend", "available", "ok" if available_names else "fail", ", ".join(available_names) or "none")
    requested = (getattr(args, "backend", None) or "auto").lower()
    if requested == "auto":
        selected = hwprobe.get_best_default_backend()
        _doctor_add(checks, "Backend", "requested", "ok", f"auto -> {selected}")
    elif available.get(requested):
        selected = requested
        _doctor_add(checks, "Backend", "requested", "ok", f"{requested} is available")
    else:
        selected = hwprobe.get_best_default_backend()
        _doctor_add(checks, "Backend", "requested", "fail", f"{requested} requested but not available; best fallback is {selected}")
    rocm_note = hwprobe._rocm_skip_note() if available.get("rocm") else None
    if rocm_note:
        _doctor_add(checks, "Backend", "gpu-arch", "fail", rocm_note)
        if selected == "rocm":
            selected = next((b for b in ("mps", "xpu", "directml", "cpu") if available.get(b)), "cpu")

    device = None
    gpu_index = 0
    gpus = []
    if selected in ("cuda", "rocm"):
        gpus = hwprobe.get_gpu_list()
        if gpus:
            saved = gpu_pin._load_saved_gpu_idx()
            gpu_index = saved if any(g["idx"] == saved for g in gpus) else gpus[0]["idx"]
            chosen = next(g for g in gpus if g["idx"] == gpu_index)
            if not chosen["arch_ok"]:
                compatible = [g for g in gpus if g["arch_ok"]]
                _doctor_add(checks, "Backend", "gpu-arch", "fail",
                            f"{chosen['name']} needs {chosen['arch_needed']} but this build supports a different architecture")
                if compatible: gpu_index = compatible[0]["idx"]
            else:
                _doctor_add(checks, "Backend", "gpu-arch", "ok", f"{chosen['name']} is supported")
            for gpu in gpus:
                _doctor_add(checks, "Backend", f"gpu-{gpu['idx']}", "ok" if gpu["arch_ok"] else "warn",
                            f"{gpu['name']} ({gpu['vram_gb']:.1f} GB, {gpu['arch_needed']})")
        else:
            _doctor_add(checks, "Backend", "gpu", "warn", "no CUDA/ROCm GPU details reported")
        device = torch.device(f"cuda:{gpu_index}")
    elif selected == "mps":
        device = torch.device("mps")
    elif selected == "xpu":
        device = torch.device("xpu")
    elif selected == "cpu":
        device = torch.device("cpu")

    old_backend, old_device = device_state.train_backend, device_state.train_device
    old_mem = dict(device_state.memory_config)
    old_bnb = optim_capability._BNB_SELFTEST
    old_mps_8bit = optim_capability._MPS_8BIT_SELFTEST
    batch_size = None
    memory_budget_gb = None
    predicted_optim = None
    self_test = None
    try:
        device_state.train_backend, device_state.train_device = selected.upper(), device
        try:
            vram_budget.auto_detect_vram_budget()
            device_state.memory_config["auto_gb"] = device_state.memory_config["ram_gb"]
            vram_budget.apply_vram_override(getattr(args, "vram_gb", 0.0) or 0.0)
        except Exception as exc:
            _doctor_add(checks, "Backend", "memory", "warn", f"could not estimate memory budget: {type(exc).__name__}: {exc}")

        memory_budget_gb = device_state.memory_config.get("ram_gb")
        _doctor_add(checks, "Backend", "selected", "ok" if selected in available_names else "fail", f"{selected} on {device or 'directml'}")
        _doctor_add(checks, "Backend", "budget", "ok", f"{(memory_budget_gb or 0.0):.2f} GB")
        # Run the child self-test before batch sizing / optimizer prediction so _BNB_SELFTEST
        # comes from the child process and never executes an inline GPU 8-bit probe here.
        self_test = doctor_probes._doctor_self_test(device, selected.upper())
        if self_test.get("bnb8") is not None:
            optim_capability._BNB_SELFTEST = bool(self_test["bnb8"])   # the child's verdict: no 8-bit test in this process
        elif selected in ("cuda", "rocm") and optim_capability._BNB_SELFTEST is None:
            optim_capability._BNB_SELFTEST = False
        try:
            batch_size = batch_sizing.recommend_batch_size(config.MAX_SEQ_LEN)
            _doctor_add(checks, "Backend", "batch-size", "ok" if batch_size else "warn", f"{batch_size} sequences of {config.MAX_SEQ_LEN} tokens")
        except Exception as exc:
            _doctor_add(checks, "Backend", "batch-size", "warn", f"could not estimate: {type(exc).__name__}: {exc}")
        predicted_optim = optim_capability._predict_optim(selected.upper())
        _doctor_add(checks, "Backend", "optimizer", "ok", predicted_optim)
    finally:
        device_state.train_backend, device_state.train_device = old_backend, old_device
        device_state.memory_config.clear()
        device_state.memory_config.update(old_mem)
        optim_capability._BNB_SELFTEST = old_bnb
        optim_capability._MPS_8BIT_SELFTEST = old_mps_8bit

    session, token = doctor_probes._doctor_session_probe()
    if session["present"]:
        _doctor_add(checks, "Session", "saved", "ok", f"{session['username'] or 'unknown user'} on {session['server'] or 'unknown server'}")
    else:
        _doctor_add(checks, "Session", "saved", "info", session["error"] or "no saved session; use --login, --register or --user/--password")

    update = doctor_probes._doctor_update_probe()
    if not update["checked"]:
        _doctor_add(checks, "Updates", "manifest", "warn", f"could not fetch update manifest: {update['error']}")
    else:
        signature_status = "ok" if update["signature"] else "fail"
        _doctor_add(checks, "Updates", "signature", signature_status, "signed manifest verified" if update["signature"] else "signature did not verify")
        _doctor_add(checks, "Updates", "version", "ok", f"local {launcher.CLIENT_VERSION}, remote {update['remote_version'] or 'unknown'}")
        if update["client_present"] is False:
            _doctor_add(checks, "Updates", "client.py", "fail", "working file is missing")
        elif update["client_matches"] is False:
            _doctor_add(checks, "Updates", "client.py", "warn", "working file differs from the signed release manifest")
        elif update["client_matches"] is True:
            _doctor_add(checks, "Updates", "client.py", "ok", "matches the signed release manifest")
        if update["html_present"] is False:
            _doctor_add(checks, "Updates", "client.html", "warn", "working file is missing")
        elif update["html_matches"] is False:
            _doctor_add(checks, "Updates", "client.html", "warn", "working file differs from the signed release manifest")
        elif update["html_matches"] is True:
            _doctor_add(checks, "Updates", "client.html", "ok", "matches the signed release manifest")

    hf = doctor_probes._doctor_http_probe(f"{config.MODELDATA_ENDPOINT}/api/models/{config.HF_MODEL_REPO_ID}")
    _doctor_add(checks, "Network", "hugging-face", "ok" if hf["ok"] else ("fail" if hf.get("tls") else "warn"),
                f"HTTP {hf['status']} in {hf['ms']} ms" if hf["status"] else hf["error"])
    target = args.server.rstrip("/")
    saved_server = str(session.get("server") or "").rstrip("/")
    headers = {"Authorization": f"Bearer {token}"} if token and saved_server == target else {}
    coordinator = doctor_probes._doctor_http_probe(target + "/fl/round_status", headers, timeout=5.0)
    if coordinator["ok"]:
        coordinator_detail = f"HTTP {coordinator['status']} in {coordinator['ms']} ms"
    elif coordinator["status"] in (401, 403):
        auth_detail = "saved session was rejected" if headers else "no matching saved session was sent"
        coordinator_detail = f"reachable, HTTP {coordinator['status']} ({auth_detail})"
    else:
        coordinator_detail = f"HTTP {coordinator['status']} in {coordinator['ms']} ms" if coordinator["status"] else coordinator["error"]
    _doctor_add(checks, "Network", "coordinator",
                "ok" if coordinator["ok"] else ("fail" if coordinator.get("tls") else "warn"), coordinator_detail)

    _doctor_add(checks, "Self-test", "matmul", self_test["status"], self_test["detail"])

    v2_deps = None
    if burn_backend.v2_optin_active() or requested.startswith("v2-"):
        v2_deps = v2_release.scan_dependencies()
        for item in v2_deps.get("checks", []):
            st = item.get("status", "info")
            doc_st = "ok" if st == "ok" else ("fail" if st == "missing" else ("warn" if st == "warn" else "info"))
            detail = item.get("detail", "")
            if item.get("hint"):
                detail = f"{detail} — {item['hint']}"
            _doctor_add(checks, "CrowdGPT v2", item.get("id", "dep"), doc_st, f"{item.get('label', '')}: {detail}")

    report = {
        "schema": "crowdgpt.doctor.v1",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "client": {
            "version": launcher.CLIENT_VERSION,
            "path": str(client_path),
            "package": package,
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "system": {"cpu_count": cpu_count, "ram_gb": round(ram_gb, 1) if ram_gb else None},
        "packages": package_versions,
        "backend": {
            "available": available,
            "requested": requested,
            "selected": selected,
            "device": str(device) if device is not None else "directml",
            "gpus": gpus,
            "memory_budget_gb": memory_budget_gb,
            "batch_size": batch_size,
            "optimizer": predicted_optim,
        },
        "session": session,
        "update": update,
        "network": {"hugging_face": hf, "coordinator": coordinator},
        "self_test": self_test,
        "checks": checks,
    }
    report["summary"] = _doctor_summary(checks)
    return report
