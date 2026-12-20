"""The texts the terminal dashboard shows for each status and overlay."""


_TUI_STATUS = {
    "idle": ("Idle", "dim"),
    "waiting": ("Waiting for coordinator", "yellow"),
    "downloading": ("Downloading weights", "cyan"),
    "preparing": ("Preparing model", "cyan"),
    "calibrating": ("Calibrating", "magenta"),
    "training": ("Training", "bold green"),
    "uploading": ("Uploading delta", "blue"),
    "paused": ("Paused — press s to start", "bold yellow"),
    "stopped": ("Stopped", "red"),
    "error": ("Error", "bold red"),
}

_TUI_OVERLAY = {
    "wait_coord": "Waiting for coordinator",
    "dl_weights": "Downloading weights",
    "uploading": "Uploading delta",
}
