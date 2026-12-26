"""The device and backend the client currently trains on, and its memory budget."""


memory_config = {"ram_gb": 12, "is_auto_detected": False}
train_device, train_backend = None, None
low_vram_device = None

_GUI_MODE = False
