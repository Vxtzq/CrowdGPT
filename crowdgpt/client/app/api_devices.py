"""The dashboard API's device settings: backends, GPU, memory budget."""
import json
from crowdgpt.client.core import storage
from crowdgpt.client.device import gpu_pin, hwprobe, vram_budget


class DeviceSettings:
    """Dashboard calls that list the backends and choose the backend, the GPU and the memory budget."""

    def get_backends(self):
        """Non-blocking. Serve the cache; a cold cache is filled by a child process."""
        cached = hwprobe._BACKEND_CACHE.get("available")
        probing = cached is None
        self.emit('backends', {'available': cached or {"cpu": True},
                               'current': self.selected_backend, 'probing': probing})
        self.emit('vram', {'current': self.vram_gb})
        gpus = hwprobe._BACKEND_CACHE.get("gpus") or []
        saved = gpu_pin._load_saved_gpu_idx()
        if not gpus:
            current = 0
        elif saved is None or not any(g["idx"] == saved for g in gpus):
            current = gpus[0]["idx"]
        else:
            current = saved
        self.emit('gpus', {'list': gpus, 'current': current})
        if probing:
            hwprobe.probe_backends_async(self)

    def set_gpu(self, idx):
        try:
            idx = int(idx)
        except (TypeError, ValueError):
            return
        if storage._GPU_PIN is not None:   # a --web --gpu worker: its GPU is its identity, and the saved choice is the window's
            self.emit('log', f"This worker is pinned to GPU {storage._GPU_PIN} by --gpu; start another worker for GPU {idx}.")
            self.get_backends(); return
        gpu_pin._save_saved_gpu_idx(idx)
        busy = self.thread is not None and self.thread.is_alive()
        if busy: self._hw_changed = True   # _rs sets the device up again before the next round
        self.emit('log', f"GPU → {idx}" + (" (applies from the next round)" if busy else ""))
        self.get_backends()

    def set_vram(self, gb):
        try: gb = max(0.0, float(gb))
        except (TypeError, ValueError): gb = 0.0
        self.vram_gb = gb
        try: self._vram_file.write_text(json.dumps({"vram_gb": gb}))
        except Exception: pass
        vram_budget.apply_vram_override(gb); busy = self.thread is not None and self.thread.is_alive()
        self.emit('log', f"VRAM limit: {'Auto' if gb <= 0 else f'{gb:g} GB'}" + (" (applies from the next round)" if busy else ""))

    def set_backend(self, backend_name):
        self.selected_backend = backend_name
        try: self._backend_file.write_text(json.dumps({"backend": backend_name}))
        except Exception: pass
        self.get_backends()
        if self.thread and self.thread.is_alive():
            self._hw_changed = True   # the current round finishes on the old backend
            self.emit('log', f"Backend → {backend_name} (applies from the next round)")
