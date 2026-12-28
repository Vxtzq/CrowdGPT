"""The dashboard API's device settings: backends, GPU, memory budget."""
import json
from crowdgpt.client.core import storage, training_opts
from crowdgpt.client.device import gpu_pin, hwprobe, vram_budget, burn_backend


class DeviceSettings:
    """Dashboard calls that list the backends and choose the backend, the GPU and the memory budget."""

    def get_backends(self):
        """Non-blocking. Serve the cache; a cold cache is filled by a child process."""
        if burn_backend.torch_stub_active() and not burn_backend.is_burn_backend(self.selected_backend):
            self.selected_backend = burn_backend.preferred_backend()
        cached = hwprobe._BACKEND_CACHE.get("available")
        probing = cached is None
        probe = hwprobe._HW_PROBE.get("data") or {}
        avail = burn_backend.with_available(cached or {"cpu": True}, probe)
        self.emit('backends', {'available': avail,
                               'current': self.selected_backend, 'probing': probing})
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
        if busy: self._hw_changed = True   # _rs sets the device up again before the next round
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

    def set_auto_fla(self, enabled):
        _, reason = training_opts.auto_fla_status()
        if reason:
            self.emit("log", reason)
        elif type(enabled) is bool:
            training_opts.save(auto_fla=enabled)
            if training_opts.load().get("auto_fla") is enabled:
                self.emit("log", "Restart CrowdGPT to check for missing FLA packages." if enabled
                          else "Automatic FLA downloads off. Installed packages remain available.")
            else:
                self.emit("log", "Could not save automatic FLA setup.")
        self._emit_training_options()

    def set_async_peer(self, enabled):
        if training_opts._parse_bool_env("CROWDGPT_ASYNC_PEER") is not None:
            self.emit("log", "Async peer checks are controlled by CROWDGPT_ASYNC_PEER.")
        elif type(enabled) is bool:
            training_opts.save(async_peer=enabled)
            active = "on" if training_opts.effective_async_peer() else "off"
            self.emit("log", f"Async peer checks {active} from the next task request.")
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

    def set_backend(self, backend_name):
        was = self.selected_backend
        self.selected_backend = backend_name
        try: self._backend_file.write_text(json.dumps({"backend": backend_name}))
        except Exception: pass
        self.get_backends()
        if backend_name == was:
            return
        se = getattr(self, "stop_event", None)
        busy = self.thread is not None and self.thread.is_alive() and not (se is not None and se.is_set())
        if busy:
            self.emit('log', f"Backend → {backend_name} (restarting training)")
            self._restart_training()
