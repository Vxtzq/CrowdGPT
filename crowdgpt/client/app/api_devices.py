"""The dashboard API's device settings: backends, GPU, memory budget."""
import json
import platform
import threading
from crowdgpt.client.core import storage, training_opts
from crowdgpt.client.device import gpu_pin, hwprobe, vram_budget, burn_backend, v2_release


class DeviceSettings:
    """Dashboard calls that list the backends and choose the backend, the GPU and the memory budget."""

    def _current_available_backends(self):
        cached = hwprobe._BACKEND_CACHE.get("available")
        probe = hwprobe._HW_PROBE.get("data") or {}
        return burn_backend.with_available(cached or {"cpu": True}, probe)

    def _preferred_pytorch_backend(self, preferred_key=None):
        avail = self._current_available_backends()
        if preferred_key and avail.get(preferred_key) and not burn_backend.is_burn_backend(preferred_key):
            return preferred_key
        fallback = hwprobe._BACKEND_CACHE.get("preferred") or "auto"
        if burn_backend.is_burn_backend(fallback):
            fallback = next((b for b in ("cuda", "rocm", "mps", "xpu", "directml", "cpu") if avail.get(b)), "auto")
        return fallback

    def _switch_selected_backend(self, backend_name, *, log_msg=None):
        was = getattr(self, "selected_backend", "auto")
        self.selected_backend = backend_name
        try:
            self._backend_file.write_text(json.dumps({"backend": backend_name}))
        except Exception:
            pass
        if log_msg:
            self.emit('log', log_msg)
        se = getattr(self, "stop_event", None)
        busy = self.thread is not None and self.thread.is_alive() and not (se is not None and se.is_set())
        if backend_name != was and busy and hasattr(self, "_restart_training"):
            self._restart_training()

    def get_backends(self):
        """Non-blocking. Serve the cache; a cold cache is filled by a child process."""
        if burn_backend.torch_stub_active() and not burn_backend.is_burn_backend(self.selected_backend):
            self.selected_backend = burn_backend.preferred_backend()
        cached = hwprobe._BACKEND_CACHE.get("available")
        probing = cached is None
        probe = hwprobe._HW_PROBE.get("data") or {}
        avail = burn_backend.with_available(cached or {"cpu": True}, probe)
        # Send the server OS so a browser on another OS renders this machine's backend list.
        self.emit('backends', {'available': avail,
                               'current': self.selected_backend, 'probing': probing,
                               'os': platform.system()})
        self.emit('vram', {'current': self.vram_gb})
        gpus = hwprobe._BACKEND_CACHE.get("gpus") or []
        gpu_ev = gpu_pin._gpus_event(gpus)
        self.emit('gpus', gpu_ev)
        self._emit_training_options(available=avail, gpus=gpus,
                                    selected_gpus=gpu_ev.get("selected"), probing=probing)
        if probing:
            hwprobe.probe_backends_async(self)

    def _emit_training_options(self, available=None, gpus=None, selected_gpus=None, probing=False):
        cached = hwprobe._BACKEND_CACHE.get("available")
        if available is None:
            probing = cached is None
            probe = hwprobe._HW_PROBE.get("data") or {}
            available = burn_backend.with_available(cached or {"cpu": True}, probe)
        if gpus is None:
            gpus = hwprobe._BACKEND_CACHE.get("gpus") or []
        if selected_gpus is None:
            selected_gpus = gpu_pin._gpus_event(gpus).get("selected")
        sel = getattr(self, "selected_backend", "auto")
        self.emit('training_options', training_opts.event_payload(
            available=available,
            selected_backend=sel,
            gpus=gpus,
            selected_gpus=selected_gpus,
            vram_gb=getattr(self, "vram_gb", 0.0),
            probing=probing,
            is_native=burn_backend.is_burn_backend(sel),
            v2_status=v2_release.get_status(),
        ))

    def set_gpu(self, idx):
        """One GPU index, or a list of them to train on together."""
        try:
            picked = sorted({int(i) for i in (idx if isinstance(idx, (list, tuple)) else [idx])})
        except (TypeError, ValueError):
            picked = []
        if not picked:
            self.get_backends(); return
        names = ", ".join(map(str, picked))
        if storage._GPU_PIN is not None:   # a --web --gpu worker: its GPU is its identity, and the saved choice is the window's
            if storage._MULTI_GPU_INDICES: self.emit('log', f"The GPUs were set by --gpus ({', '.join(map(str, storage._MULTI_GPU_INDICES))}); restart without it to pick them here.")
            else: self.emit('log', f"This worker is pinned to GPU {storage._GPU_PIN} by --gpu; start another worker for GPU {names}.")
            self.get_backends(); return
        if len(picked) > 1: gpu_pin._save_saved_gpu_idx(picked[0], picked)
        else: gpu_pin._save_saved_gpu_idx(picked[0])
        busy = self.thread is not None and self.thread.is_alive()
        if busy:
            if (burn_backend.is_v2_backend(getattr(self, "selected_backend", ""))
                    and hasattr(self, "_restart_training")):
                self.emit('log', f"GPU → {picked[0]} (restarting {burn_backend.engine_name(self.selected_backend)})")
                self._restart_training()
                self.get_backends()
                return
            self._hw_changed = True   # _rs sets the device up again before the next round
        self.emit('log', f"GPU{'s' if len(picked) > 1 else ''} → {names}" + (" (applies from the next round)" if busy else ""))
        self.get_backends()

    def set_vram(self, gb):
        try: gb = max(0.0, float(gb))
        except (TypeError, ValueError): gb = 0.0
        self.vram_gb = gb
        try: self._vram_file.write_text(json.dumps({"vram_gb": gb}))
        except Exception: pass
        vram_budget.apply_vram_override(gb); busy = self.thread is not None and self.thread.is_alive()
        self.emit('log', f"VRAM limit: {'Auto' if gb <= 0 else f'{gb:g} GB'}" + (" (applies from the next round)" if busy else ""))
        self._emit_training_options()

    def set_attn(self, mode):
        env = training_opts.env_overrides()["attn"]
        if env:
            self.emit('log', f"Attention kernel is controlled by CROWDGPT_ATTN={env}; unset it to change from Settings.")
            self._emit_training_options()
            return
        picked = training_opts.normalize_attn(mode)
        training_opts.save(attn=picked)
        busy = self.thread is not None and self.thread.is_alive()
        label = {"auto": "Auto", "cudnn": "cuDNN (experimental)", "fastest": "Fastest"}[picked]
        self.emit('log', f"Attention kernel → {label}" + (" (applies from the next round)" if busy else ""))
        self._emit_training_options()

    def set_r9700_fla(self, enabled):
        env = training_opts.env_overrides()["r9700_fla"]
        if env is not None:
            self.emit('log', f"R9700 BF16/FLA profile is controlled by CROWDGPT_R9700_FLA={'1' if env else '0'}; unset it to change from Settings.")
            self._emit_training_options()
            return
        on = bool(enabled)
        training_opts.save(r9700_fla=on)
        busy = self.thread is not None and self.thread.is_alive()
        self.emit('log', f"R9700 BF16/FLA profile: {'On' if on else 'Off'}" + (" (applies from the next round)" if busy else ""))
        self._emit_training_options()

    def set_cuda_kernels(self, enabled):
        env = training_opts.env_overrides()["cuda_kernels"]
        if env is not None:
            self.emit('log', f"Custom CUDA kernels are controlled by CROWDGPT_CUDA_KERNELS={'1' if env else '0'}; unset it to change from Settings.")
            self._emit_training_options()
            return
        on = bool(enabled)
        training_opts.save(cuda_kernels=on)
        busy = self.thread is not None and self.thread.is_alive()
        self.emit('log', f"Custom CUDA kernels: {'On' if on else 'Off'}" + (" (applies from the next round)" if busy else ""))
        self._emit_training_options()

    def set_v2_engine(self, enabled, *, auto_select_backend=False):
        on = bool(enabled)
        env = training_opts.env_overrides()["v2_engine"]
        if env is not None and env != on:
            self.emit('log', f"CrowdGPT v2 Rust Engine is controlled by CROWDGPT_V2_ENGINE={'1' if env else '0'}; unset it to change from Settings.")
            self._emit_training_options()
            return
        if env is None:
            training_opts.save(v2_engine=on)
        if not on:
            was_v2 = burn_backend.is_v2_backend(getattr(self, "selected_backend", ""))
            if was_v2:
                fallback = self._preferred_pytorch_backend()
                self._switch_selected_backend(
                    fallback,
                    log_msg=f"CrowdGPT v2 Rust Engine: Off (switched backend back to {fallback})",
                )
            else:
                self.emit('log', "CrowdGPT v2 Rust Engine: Off")
            self.get_backends()
            return

        avail = self._current_available_backends()
        ready_now = training_opts.preferred_v2_backend(avail)
        if auto_select_backend and ready_now:
            self._switch_selected_backend(
                ready_now,
                log_msg=f"Training kernel → CrowdGPT v2 Rust ({ready_now})",
            )
            self.get_backends()
            return

        self.emit('log', "CrowdGPT v2 Rust Engine: On — checking verified binary for this platform…")
        self.get_backends()

        def _prepare():
            probe = hwprobe._HW_PROBE.get("data") or {}
            ready = burn_backend.prepare_v2(probe=probe, emit=self.emit)
            if ready:
                if auto_select_backend and training_opts.effective_v2_engine():
                    picked = training_opts.preferred_v2_backend({k: True for k in ready}) or ready[0]
                    self._switch_selected_backend(
                        picked,
                        log_msg=f"CrowdGPT v2 Rust Engine ready — switched backend to {picked}.",
                    )
                else:
                    self.emit('log', f"CrowdGPT v2 Rust Engine ready ({', '.join(ready)}). Pick it under Compute backend to train with it.")
            self.get_backends()

        threading.Thread(target=_prepare, daemon=True, name="v2-engine-prepare").start()

    def set_kernel_mode(self, mode):
        """Select one mutually-exclusive training kernel/engine mode."""
        picked = training_opts.normalize_kernel_mode(mode)
        env = training_opts.env_overrides()
        blocker = training_opts.kernel_mode_env_blocker(picked, env)
        if blocker:
            self.emit('log', f"Training kernel is controlled by {blocker}; unset it to change from Settings.")
            self.get_backends()
            return

        cur_be = str(getattr(self, "selected_backend", "auto") or "auto").strip().lower()
        avail = self._current_available_backends()

        if picked == "v2_rust":
            self.set_v2_engine(True, auto_select_backend=True)
            return

        def _save_flags(cuda_kernels=False, r9700_fla=False, v2_engine=False):
            patch = {}
            if env["cuda_kernels"] is None:
                patch["cuda_kernels"] = cuda_kernels
            if env["r9700_fla"] is None:
                patch["r9700_fla"] = r9700_fla
            if env["v2_engine"] is None:
                patch["v2_engine"] = v2_engine
            if patch:
                training_opts.save(**patch)

        if picked == "rs_rust":
            _save_flags(cuda_kernels=False, r9700_fla=False, v2_engine=False)
            target = cur_be if cur_be.startswith("rs-") else training_opts.preferred_rs_backend(avail)
            if target:
                self._switch_selected_backend(target, log_msg=f"Training kernel → crowdgpt-rs ({target})")
            self.get_backends()
            return

        if picked == "burn_rust":
            _save_flags(cuda_kernels=False, r9700_fla=False, v2_engine=False)
            target = cur_be if cur_be.startswith("burn-") else training_opts.preferred_burn_backend(avail)
            if target:
                self._switch_selected_backend(target, log_msg=f"Training kernel → Burn ({target})")
            self.get_backends()
            return

        if picked == "cuda_kernels":
            _save_flags(cuda_kernels=True, r9700_fla=False, v2_engine=False)
            if burn_backend.is_burn_backend(cur_be):
                target = self._preferred_pytorch_backend("cuda")
                self._switch_selected_backend(target, log_msg=f"Training kernel → Custom CUDA/PTX kernels (switched backend to {target})")
            else:
                busy = self.thread is not None and self.thread.is_alive()
                self.emit('log', "Training kernel → Custom CUDA/PTX kernels" + (" (applies from the next round)" if busy else ""))
            self.get_backends()
            return

        if picked == "r9700_fla":
            _save_flags(r9700_fla=True, cuda_kernels=False, v2_engine=False)
            if burn_backend.is_burn_backend(cur_be):
                target = self._preferred_pytorch_backend("rocm")
                self._switch_selected_backend(target, log_msg=f"Training kernel → R9700 BF16/FLA profile (switched backend to {target})")
            else:
                busy = self.thread is not None and self.thread.is_alive()
                self.emit('log', "Training kernel → R9700 BF16/FLA profile" + (" (applies from the next round)" if busy else ""))
            self.get_backends()
            return

        # Standard PyTorch
        _save_flags(cuda_kernels=False, r9700_fla=False, v2_engine=False)
        if burn_backend.is_burn_backend(cur_be):
            fallback = self._preferred_pytorch_backend()
            self._switch_selected_backend(fallback, log_msg=f"Training kernel → Standard PyTorch (switched backend to {fallback})")
        else:
            busy = self.thread is not None and self.thread.is_alive()
            self.emit('log', "Training kernel → Standard PyTorch" + (" (applies from the next round)" if busy else ""))
        self.get_backends()

    def check_v2_deps(self):
        """Scan local CUDA/NVRTC/cuBLAS/cuDNN 9/Vulkan/Metal dependencies for CrowdGPT v2 off the UI thread."""
        self.emit('v2_deps', {'scanning': True, 'checks': [], 'summary': 'Scanning local GPU runtime libraries…'})

        def _scan():
            try:
                report = v2_release.scan_dependencies()
            except Exception as exc:
                report = {'checks': [], 'binaries': {}, 'summary': f'Dependency scan failed: {exc}'}
            report['scanning'] = False
            self.emit('v2_deps', report)
            self.emit('log', f"CrowdGPT v2 dependency check: {report.get('summary', '')}")

        threading.Thread(target=_scan, daemon=True, name="v2-deps-scan").start()

    def set_backend(self, backend_name):
        was = self.selected_backend
        self.selected_backend = backend_name
        try: self._backend_file.write_text(json.dumps({"backend": backend_name}))
        except Exception: pass
        # Keep kernel flags mutually exclusive with the newly selected backend.
        env = training_opts.env_overrides()
        norm_be = str(backend_name or "auto").strip().lower()
        if burn_backend.is_burn_backend(norm_be):
            patch = {}
            if env["cuda_kernels"] is None:
                patch["cuda_kernels"] = False
            if env["r9700_fla"] is None:
                patch["r9700_fla"] = False
            if patch:
                training_opts.save(**patch)
        else:
            patch = {}
            if norm_be not in ("auto", "cuda") and env["cuda_kernels"] is None:
                patch["cuda_kernels"] = False
            if norm_be not in ("auto", "rocm") and env["r9700_fla"] is None:
                patch["r9700_fla"] = False
            if patch:
                training_opts.save(**patch)
        self.get_backends()
        if backend_name == was:
            return
        se = getattr(self, "stop_event", None)
        busy = self.thread is not None and self.thread.is_alive() and not (se is not None and se.is_set())
        if busy:
            self.emit('log', f"Backend → {backend_name} (restarting training)")
            self._restart_training()
