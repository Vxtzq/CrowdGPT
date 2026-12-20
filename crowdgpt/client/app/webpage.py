"""client.html template loading and rendering."""

import json
import logging
import re
from html import escape as _html_escape
from pathlib import Path

from crowdgpt.client.app import logos, update_policy
from crowdgpt.client.core import config, launcher, package_state, ui_prefs

log = logging.getLogger("client")


def render_client_html(template, server=None, *, updates_managed=False):
    """Fill the dashboard template with release metadata and the selected coordinator.
    updates_managed: a launcher owns updates (--no-update), so the page shows that instead of the update choices."""
    if server is not None:
        template = template.replace(f'value="{config.DEFAULT_SERVER}"', f'value="{_html_escape(server)}"')
    return (
        template.replace("__LOGO__", logos.LOGO_URI_LIGHT)
        .replace("__LOGO_DARK__", logos.LOGO_URI_DARK)
        .replace("__VERSION__", launcher.CLIENT_VERSION)
        .replace("__UPDATE_MODE__", "managed" if updates_managed else update_policy._update_mode())
        .replace("__PACKAGE_STATE__", _package_state_js())
    )


def _package_state_js():
    """What the page's dev-mode notice reads, as the inside of a single-quoted JavaScript string:
    {"state": "dev", "differs": ["crowdgpt/client/core/config.py", ...]}. The names come from client.py's
    own list of files; they are escaped all the same, so nothing here can end the string or the script."""
    state = {"state": str(package_state.STATE), "differs": [str(n) for n in package_state.DIFFERS]}
    return json.dumps(state).replace("\\", "\\\\").replace("'", "\\'").replace("<", "\\u003c")


# Stands in for localStorage in the desktop window, where pywebview's private mode drops it on exit: starts
# from the saved settings and sends changes to Api.set_ui_pref, one at a time so the last one wins.
# Other keys last as long as the page.
_UI_PREFS_SHIM = (
    "<script>(function(){var saved=%s,keys=%s,mem=new Map(Object.entries(saved)),queue=[],busy=false;"
    "function flush(){var api=window.pywebview&&window.pywebview.api;"
    "if(busy||!queue.length||!api||!api.set_ui_pref)return;"
    "busy=true;var c=queue.shift(),next=function(){busy=false;flush()};"
    "try{Promise.resolve(api.set_ui_pref(c[0],c[1])).then(next,next)}catch(e){next()}}"
    "function put(k,v){if(v===null)mem.delete(k);else mem.set(k,v);if(keys.indexOf(k)>=0){queue.push([k,v]);flush()}}"
    "var store={getItem:function(k){return mem.has(k)?mem.get(k):null},"
    "setItem:function(k,v){put(k,String(v))},removeItem:function(k){put(k,null)}};"
    "Object.defineProperty(window,'localStorage',{value:store,configurable:true});"
    "window.addEventListener('pywebviewready',flush)})();</script>"
)


def render_gui_html(html):
    """client.html for the desktop window: html has its placeholders filled already; the saved appearance
    settings go before the page's first script."""
    # "<" escaped: saved text can't close the script element
    shim = _UI_PREFS_SHIM % (
        json.dumps(ui_prefs._load_ui_prefs()).replace("<", "\\u003c"),
        json.dumps(sorted(ui_prefs.UI_PREF_KEYS)),
    )
    m = re.search(r"<script", html, re.IGNORECASE)
    at = m.start() if m else len(html)
    return html[:at] + shim + html[at:]


def _valid_client_html(text):
    """An HTML page carrying the placeholders the updater validates."""
    return "<html" in text[:500].lower() and all(p in text for p in ("__LOGO__", "__LOGO_DARK__", "__VERSION__"))


def _load_client_html_template():
    """client.html next to client.py, or None (logged) when it is missing, unreadable or lacks the
    placeholders the updater validates.

    A missing page is never downloaded here: the client changes no file unasked, and a development
    build may lack it on purpose. `python client.py --repair` restores it from the signed release."""
    html_path = launcher.CLIENT_FILE.resolve().parent / "client.html"
    if not html_path.is_file():
        log.error(
            f"client.html is missing next to client.py ({html_path}). Restore it with "
            f"`python client.py --repair` (or from version control); nothing was downloaded."
        )
        return None
    try:
        html_template = html_path.read_text(encoding="utf-8")
        if not _valid_client_html(html_template):
            raise ValueError("it lacks the placeholders the page needs")
    except Exception as e:
        log.error(f"Could not load {html_path}: {e}")
        return None
    return html_template
