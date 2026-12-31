"""Fetching a task: its metadata, and the weights when the coordinator serves them."""
import json, struct, time

from crowdgpt.client.core import errors, config
from crowdgpt.client.transfer import download, accounts, transport, client_headers, heartbeat


def _report_kernel(md, headers, emit):
    """Distinguish local detection from the kernel assigned to the whole pool."""
    cc = md.get("crossCheck") or {}
    assigned = cc.get("targetDeltaNetKernel")
    if not cc.get("enabled") or assigned not in ("torch", "fla"):
        return
    local = headers.get("X-Client-DeltaNet-Kernel", "unknown")
    precision = cc.get("targetAutocast")
    if precision not in ("bf16", "fp32"):
        precision = "unknown"
    note = ""
    if local == "fla" and assigned == "torch":
        note = (" (FP32 requires torch)" if precision == "fp32"
                else " (using the coordinator's shared kernel for cross-check)")
    elif local == "torch" and assigned == "torch":
        note = f" ({client_headers.crowd_v17._fla_diagnostic()})"
    emit("log", f"[COHORT] DeltaNet advertised={local} assigned={assigned} autocast={precision}{note}")


def fetch_task_metadata(srv, h, se, emit, hb=None, stop_after=None):
    bad_4xx = 0
    while not se.is_set() and not (stop_after is not None and stop_after.is_set()) and (not hb or not hb.should_stop()):
        try:
            headers = {**(h or {}), **client_headers._hardware_headers()}
            r = transport._get_with_failover(srv, "/fl/task?format=bf16&skip_weights=true",
                                   headers=headers,
                                   timeout=30, emit=emit, se=se)
            if r.status_code == 401:
                if not accounts._auth_really_rejected(srv, h, emit):
                    emit('log', "⚠️ HTTP 401 on the task request, but your session is still valid on the server (proxy hiccup?). Retrying...")
                    se.wait(10); continue
                accounts._wait_auth_rejected(se, emit); continue
            if r.status_code == 403:
                detail = transport._http_detail(r)
                emit('log', f"⛔ coordinator rejected the task request (403): {detail or 'forbidden'}")
                emit('login_error', {'code': 'forbidden'})
                raise errors.CoordinatorRejected(f"coordinator rejected: HTTP 403{' — ' + detail if detail else ''}", status=403)
            if r.status_code == 426:
                detail = transport._http_detail(r)
                req_ver = (r.headers.get("X-Required-Model-Version") or "").strip()
                if req_ver and req_ver not in (detail or ""):
                    detail = f"{detail} (requires {req_ver})" if detail else f"requires modelVersion {req_ver}"
                emit('log', f"⬆️ update required by the coordinator: {detail or 'install a newer client'}")
                raise errors.CoordinatorRejected(f"update required: HTTP 426{' — ' + detail if detail else ''}", status=426)
            if r.headers.get("X-Status") == "wait":
                pool_fill = r.headers.get("X-Pool-Fill"); pool_size_hdr = r.headers.get("X-Pool-Size")
                if pool_fill:
                    msg = f"⏳ Pool matchmaking {pool_fill}"
                    if pool_size_hdr: msg += f"/{pool_size_hdr}"
                    emit('log', msg + " (waiting for peers)")
                else:
                    emit('log', f"⏳ {transport._http_detail(r) or 'waiting for available work'}")
                try: r.close()
                except Exception: pass
                if heartbeat._sleep_unless_stopped(se, 10, stop_after=stop_after, hb=hb):
                    return None
                continue
            if r.status_code == 200:
                bad_4xx = 0
                ct = (r.headers.get("content-type") or "").lower()
                if "json" in ct:
                    md = r.json()
                    if md.get("status") == "wait":
                        fill = md.get("poolFill"); total = md.get("poolSize")
                        if fill and total: emit('log', f"⏳ Pool matchmaking {fill}/{total} (waiting for peers)")
                        elif md.get("message"): emit('log', f"⏳ {md.get('message')}")
                        if heartbeat._sleep_unless_stopped(se, 10, stop_after=stop_after, hb=hb):
                            return None
                        continue
                    _ctrack = (r.headers.get("X-Canary-Track") or "").strip()
                    if _ctrack and not md.get("canary") and not md.get("canaryTrackId"):
                        md["canary"] = {"trackId": _ctrack}
                    _report_kernel(md, headers, emit)
                    return md
                raw = r.content
                if len(raw) >= 4:
                    ml = struct.unpack('<I', raw[:4])[0]
                    if len(raw) >= 4 + ml:
                        md = json.loads(raw[4:4 + ml].decode())
                        _ctrack = (r.headers.get("X-Canary-Track") or "").strip()
                        if _ctrack and not md.get("canary") and not md.get("canaryTrackId"):
                            md["canary"] = {"trackId": _ctrack}
                        _report_kernel(md, headers, emit)
                        return md
                raise RuntimeError("Invalid task metadata response")
            if r.status_code in (429, 503, 504):
                detail = transport._http_detail(r)
                emit('log', f"[wait] /fl/task HTTP {r.status_code}{': ' + detail if detail else ''} — retrying in 10s")
                heartbeat._sleep_unless_stopped(se, 10, stop_after=stop_after, hb=hb); continue
            if 400 <= r.status_code < 500:
                bad_4xx += 1
                detail = transport._http_detail(r)
                emit('log', f"[wait] /fl/task HTTP {r.status_code}{': ' + detail if detail else ''} (attempt {bad_4xx}/3)")
                if bad_4xx >= 3:
                    return None
                heartbeat._sleep_unless_stopped(se, 5, stop_after=stop_after, hb=hb); continue
            detail = transport._http_detail(r)
            emit('log', f"[wait] /fl/task HTTP {r.status_code}{': ' + detail if detail else ''} — retrying in 10s")
            heartbeat._sleep_unless_stopped(se, 10, stop_after=stop_after, hb=hb)
        except (errors.AuthRejected, errors.CoordinatorRejected): raise
        except Exception as e:
            if se.is_set() or (hb and hb.should_stop()) or (stop_after is not None and stop_after.is_set()): return None
            emit('log', f"Task metadata fetch failed: {e}"); heartbeat._sleep_unless_stopped(se, 10, stop_after=stop_after, hb=hb)
    return None

def _expected_weight_params(md):
    """Return (model_params, engram_params) from task metadata with config fallbacks."""
    raw_model = md.get("modelSize") if isinstance(md, dict) else None
    if isinstance(raw_model, bool) or raw_model in (None, ""):
        exp_model = config.EXPECTED_MODEL_SIZE
    else:
        exp_model = int(raw_model)
    if exp_model <= 0:
        exp_model = config.EXPECTED_MODEL_SIZE
    raw_engram = md.get("engramParams") if isinstance(md, dict) else None
    if isinstance(raw_engram, bool) or raw_engram in (None, ""):
        exp_engram = config.EXPECTED_ENGRAM_SIZE
    else:
        exp_engram = max(0, int(raw_engram))
    return exp_model, exp_engram


def _inline_weight_sizes(md):
    """Return (base_bytes, engram_bytes, needed_bytes) for an inline /fl/task payload."""
    exp_model, exp_engram = _expected_weight_params(md)
    bbl = exp_model * 2
    ebl = exp_engram * 2
    needed = bbl + (ebl if config.ENGRAM_ACTIVE else 0)
    return bbl, ebl, needed


def fetch_task(srv, h, prec, se, emit, hb=None):
    bad_4xx = 0
    while not se.is_set() and (not hb or not hb.should_stop()):
        try:
            emit('status', 'downloading')
            emit('overlay_show', {'title_key': 'dl_weights', 'indeterminate': False})
            req_headers = {**(h or {}), **client_headers._hardware_headers()}
            r = transport._get_with_failover(srv, f"/fl/task?format={prec}", headers=req_headers,
                                   timeout=(download.STREAM_CONNECT_TIMEOUT, download.STREAM_READ_TIMEOUT),
                                   emit=emit, se=se, stream=True)
            if r.status_code == 401:
                r.close()
                if not accounts._auth_really_rejected(srv, h, emit):
                    emit('overlay_hide', {})
                    emit('log', "⚠️ HTTP 401 on the weights download, but your session is still valid on the server (proxy hiccup?). Retrying...")
                    se.wait(10); continue
                emit('overlay_hide', {}); accounts._wait_auth_rejected(se, emit); continue
            if r.status_code == 403:
                detail = transport._http_detail(r); r.close(); emit('overlay_hide', {})
                emit('log', f"⛔ coordinator rejected the task request (403): {detail or 'forbidden'}")
                emit('login_error', {'code': 'forbidden'})
                raise errors.CoordinatorRejected(f"coordinator rejected: HTTP 403{' — ' + detail if detail else ''}", status=403)
            if r.status_code == 426:
                detail = transport._http_detail(r)
                req_ver = (r.headers.get("X-Required-Model-Version") or "").strip()
                if req_ver and req_ver not in (detail or ""):
                    detail = f"{detail} (requires {req_ver})" if detail else f"requires modelVersion {req_ver}"
                r.close(); emit('overlay_hide', {})
                emit('log', f"⬆️ update required by the coordinator: {detail or 'update the client'}")
                raise errors.CoordinatorRejected(f"update required: HTTP 426{' — ' + detail if detail else ''}", status=426)
            if r.status_code != 200:
                detail = transport._http_detail(r); r.close(); emit('overlay_hide', {})
                # Like fetch_task_metadata, a refusal that keeps coming back ends this round instead of looping.
                if 400 <= r.status_code < 500 and r.status_code != 429:
                    bad_4xx += 1
                    emit('log', f"[wait] /fl/task HTTP {r.status_code}" + (f": {detail}" if detail else "") + f" (attempt {bad_4xx}/3)")
                    if bad_4xx >= 3: return None, None
                else:
                    emit('log', f"[wait] /fl/task HTTP {r.status_code}" + (f": {detail}" if detail else "") + " — retrying in 10s")
                if heartbeat._sleep_unless_stopped(se, 10, hb=hb): return None, None
                continue
            bad_4xx = 0
            if r.headers.get("X-Status") == "wait":
                pool_fill = r.headers.get("X-Pool-Fill")
                pool_size_hdr = r.headers.get("X-Pool-Size")
                r.close(); emit('overlay_hide', {})
                if pool_fill:
                    msg = f"⏳ Pool matchmaking {pool_fill}"
                    if pool_size_hdr: msg += f"/{pool_size_hdr}"
                    emit('log', msg + " (waiting for peers)")
                if heartbeat._sleep_unless_stopped(se, 10, hb=hb): return None, None
                continue
            cl_total = int(r.headers.get('content-length', 0) or 0)
            default_total = config.EXPECTED_WEIGHT_BYTES if config.ENGRAM_ACTIVE else config.EXPECTED_MODEL_BYTES
            total = cl_total if cl_total > 0 else default_total
            # One buffer, no list + join + full-payload slice: the inline
            # payload is ~1.9 GiB, and the old path held two copies at once.
            buf = bytearray(); done = 0; last = 0.0
            for chunk in r.iter_content(chunk_size=512 * 1024):
                if not chunk: continue
                if se.is_set() or (hb and hb.should_stop()):
                    r.close()
                    # A heartbeat "task gone / round ended" is not a user stop. Raising
                    # KeyboardInterrupt here made the caller set stop_event and go idle until
                    # Start was pressed again — which is what parked clients for hours when a
                    # round ended mid-download. Only se means the user asked to stop; a round
                    # that ended just returns None, and the caller starts the next cycle.
                    if se.is_set(): raise KeyboardInterrupt("Stop requested")
                    emit('log', "Round ended while downloading weights; asking for the next task.")
                    return None, None
                buf.extend(chunk); done += len(chunk)
                now = time.time()
                if now - last > 0.25:
                    emit('overlay_progress', {'done': done, 'total': total}); last = now
            r.close()
            emit('overlay_progress', {'done': done, 'total': total}); emit('overlay_hide', {}); emit('status', 'preparing')
            if len(buf) < 4:
                emit('log', f"/fl/task returned only {len(buf)} bytes; retrying")
                if heartbeat._sleep_unless_stopped(se, 5, hb=hb): return None, None
                continue
            ml = struct.unpack('<I', buf[:4])[0]
            if 4 + ml > len(buf):
                emit('log', f"Truncated header; retrying")
                if heartbeat._sleep_unless_stopped(se, 5, hb=hb): return None, None
                continue
            md = json.loads(bytes(buf[4:4 + ml]).decode()); wb = memoryview(buf)[4 + ml:]
            _ctrack = (r.headers.get("X-Canary-Track") or "").strip()
            if _ctrack and not md.get("canary") and not md.get("canaryTrackId"):
                md["canary"] = {"trackId": _ctrack}
            emit('log', f"/fl/task inline: metadata OK, weights={len(wb):,} bytes")
            expected = _inline_weight_sizes(md)[2]
            if len(wb) < expected:
                emit('log', f"⚠️ inline truncated at {len(wb):,}/{expected:,}; retrying")
                if heartbeat._sleep_unless_stopped(se, 10, hb=hb): return None, None
                continue
            return md, wb
        except (errors.AuthRejected, errors.CoordinatorRejected):
            raise
        except KeyboardInterrupt:
            raise
        except Exception as e:
            emit('overlay_hide', {})
            if se.is_set() or (hb and hb.should_stop()): return None, None
            emit('log', f"Task fetch failed: {e}")
            if heartbeat._sleep_unless_stopped(se, 15, hb=hb): return None, None
    return None, None      # stop requested or the round already ended: the caller unpacks (metadata, weights)
