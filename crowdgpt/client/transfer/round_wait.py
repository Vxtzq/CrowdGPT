"""Waiting for a round to open."""
import time

from crowdgpt.client.core import errors
from crowdgpt.client.transfer import transport, heartbeat


def wait_for_round(srv, h, se, emit, stop_after=None):
    overlay_on = False
    last_error = None
    last_cutoff_round = None
    next_error_log = 0.0
    def show_wait():
        nonlocal overlay_on
        if not overlay_on: emit('overlay_show', {'title_key': 'wait_coord', 'subtitle_key': 'wait_coord_sub', 'indeterminate': True}); overlay_on = True
    def hide():
        nonlocal overlay_on
        if overlay_on: emit('overlay_hide', {}); overlay_on = False
    while not se.is_set() and not (stop_after is not None and stop_after.is_set()):
        try:
            r = transport._get_with_failover(srv, "/fl/round_status", headers=h, timeout=30,
                                   emit=emit, se=se)
            if r.status_code == 200:
                last_error = None
                st = r.json()
                if not (st.get("is_aggregating") or st.get("in_cooldown")):
                    if not heartbeat._round_at_upload_cutoff(st):
                        hide()
                        return st
                    round_number = st.get("current_round", "—")
                    if round_number != last_cutoff_round:
                        emit("log", f"Round {round_number} reached the upload cutoff. Waiting for the next round.")
                        last_cutoff_round = round_number
                if getattr(getattr(emit, "__self__", None), "_lab", None):
                    emit('lab_cooldown', {})
                emit('status', 'waiting'); show_wait()
                for _ in range(30):
                    if se.is_set() or (stop_after is not None and stop_after.is_set()): hide(); return None
                    time.sleep(1)
            elif r.status_code == 403:
                detail = transport._http_detail(r); hide()
                emit('log', f"⛔ coordinator refused the round status request (403): {detail or 'forbidden'}")
                raise errors.CoordinatorRejected(f"coordinator rejected: HTTP 403{' — ' + detail if detail else ''}", status=403)
            elif r.status_code == 426:
                detail = transport._http_detail(r)
                req_ver = (r.headers.get("X-Required-Model-Version") or "").strip()
                if req_ver and req_ver not in (detail or ""):
                    detail = f"{detail} (requires {req_ver})" if detail else f"requires modelVersion {req_ver}"
                hide()
                emit('log', f"⬆️ update required by the coordinator: {detail or 'install a newer client'}")
                raise errors.CoordinatorRejected(f"update required: HTTP 426{' — ' + detail if detail else ''}", status=426)
            else:
                now = time.time()
                detail = transport._http_detail(r)
                key = (r.status_code, detail)
                if key != last_error or now >= next_error_log:
                    msg = f"[wait] coordinator status HTTP {r.status_code}"
                    if detail: msg += f": {detail}"
                    emit('log', msg + " — retrying in 10s")
                    next_error_log = now + 30
                last_error = key
                heartbeat._sleep_unless_stopped(se, 10, stop_after=stop_after)
        except errors.CoordinatorRejected: raise
        except Exception as exc:
            now = time.time()
            detail = f"{type(exc).__name__}: {exc}"[:180]
            key = ("exception", detail)
            if key != last_error or now >= next_error_log:
                emit('log', f"[wait] coordinator status request failed: {detail} — retrying in 10s")
                next_error_log = now + 30
            last_error = key
            heartbeat._sleep_unless_stopped(se, 10, stop_after=stop_after)
    hide(); return None
