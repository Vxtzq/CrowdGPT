"""Dashboard preferences kept on disk (theme, favicon)."""
import json, logging, threading

from crowdgpt.client.core import storage

log = logging.getLogger("client")


# ---- desktop appearance (theme, custom CSS, tab icon) ----
UI_PREFS_FILE = storage.CHECKPOINT_DIR / "ui_prefs.json"
UI_PREF_KEYS = frozenset({
    "crowdgpt-theme",
    "crowdgpt-user-theme",
    "crowdgpt-favicon",
    "crowdgpt-show-activity",
    "crowdgpt-dz-loss-mode",
    "crowdgpt-dz-board",
    "crowdgpt-dz-page",
    "crowdgpt_motd_last_day",
    "seneca-async-start",
})  # client.html's localStorage keys
UI_PREF_MAX_CHARS = 65536
_UI_PREFS_LOCK = threading.Lock()  # pywebview runs every js_api call on its own thread

def _valid_ui_pref(key, value):
    return isinstance(key, str) and key in UI_PREF_KEYS and isinstance(value, str) and len(value) <= UI_PREF_MAX_CHARS

def _load_ui_prefs():
    """Saved appearance settings; {} when the file is missing or unreadable."""
    try: return {k: v for k, v in json.loads(UI_PREFS_FILE.read_text(encoding="utf-8")).items() if _valid_ui_pref(k, v)}
    except Exception: return {}

def _save_ui_pref(key, value):
    """Save one appearance setting, or remove it when value is None. Anything invalid is ignored."""
    if not _valid_ui_pref(key, "" if value is None else value): return
    with _UI_PREFS_LOCK:
        prefs = _load_ui_prefs()
        if value is None: prefs.pop(key, None)
        else: prefs[key] = value
        try: storage._write_private(UI_PREFS_FILE, json.dumps(prefs))
        except OSError as e: log.warning(f"[ui] could not save appearance settings: {e}")
