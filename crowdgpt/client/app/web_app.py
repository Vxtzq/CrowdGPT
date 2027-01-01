"""The web application: the page, the API routes, the event stream."""
import asyncio
import contextlib
import inspect
import json
import re

from crowdgpt.client.app import web_auth, web_hosts


def _import_web_stack():
    """Import FastAPI and uvicorn on demand: the updater can ship this file to installs without them."""
    try:
        import fastapi
        import uvicorn
    except ImportError as e:
        raise RuntimeError("the web UI needs FastAPI and uvicorn: pip install fastapi uvicorn") from e
    return fastapi, uvicorn

# Stands in for pywebview in a browser: api calls POST to /api/<name>, events arrive over SSE.
# Both the stream and pywebviewready wait for DOMContentLoaded so the page's handlers exist.
# When the stream comes back after a loss, /healthz says which process answers: another one than the page
# came from (the client restarted after a repair or an update) means the page's state is stale (the
# "Repairing..." overlay, the notices), so it reloads, as the update screen does.
_WEB_SHIM = (
    "<script>window.__CROWD_WEB__=%s;(function(){var d=document.documentElement;d.dataset.web='1';"
    "document.title='CrowdGPT';"
    "var api={};window.__CROWD_WEB__.methods.forEach(function(n){api[n]=function(){"
    "return fetch('/api/'+encodeURIComponent(n),{method:'POST',credentials:'same-origin',"
    "headers:{'Content-Type':'application/json'},body:JSON.stringify(Array.prototype.slice.call(arguments))})"
    ".then(function(response){if(!response.ok){var error=new Error('HTTP '+response.status);"
    "error.status=response.status;throw error}})}});"
    "window.pywebview={api:api};"
    "document.addEventListener('DOMContentLoaded',function(){"
    "var es=new EventSource('/events'),lost=false;es.onopen=function(){d.dataset.webConn='open';if(!lost)return;lost=false;"
    "fetch('/healthz',{cache:'no-store'}).then(function(r){return r.json()}).then(function(h){"
    "if(h.boot&&h.boot!==window.__CROWD_WEB__.boot)location.reload()}).catch(function(){})};"
    "es.onerror=function(){lost=true;d.dataset.webConn=es.readyState===EventSource.CLOSED?'closed':'retrying'};es.onmessage=function(m){var p;try{p=JSON.parse(m.data)}catch(e){return}"
    "if(window.handleEvent)window.handleEvent(p.ev,p.data);"
    "if(p.ev==='status')document.title=(window.t?window.t(p.data):p.data)+' \\u00b7 CrowdGPT'};"
    "window.dispatchEvent(new Event('pywebviewready'))})})();</script>"
)

def render_web_html(html, opts, *, lab=None):
    """client.html for a browser: html has its placeholders filled already; the bridge shim goes
    before the page's first script."""
    methods = WEB_API_METHODS
    if lab is not None:
        opts = {**opts, "labResults": lab.RESULTS_URL}
        methods = methods | WEB_LAB_METHODS
    shim = _WEB_SHIM % json.dumps({**opts, "methods": sorted(methods)}).replace("</", "<\\/")
    m = re.search(r"<script", html, re.IGNORECASE)
    at = m.start() if m else len(html)
    return html[:at] + shim + html[at:]

def _web_status(api, sink=None):
    """Training state for /healthz: idle when the training thread is dead, else the last status event
    (or running before the first one)."""
    t = getattr(api, "thread", None)
    if t is None or not t.is_alive(): return "idle"
    return (sink and sink.last_status) or "running"

# The Api methods client.html calls; nothing else on Api is reachable over HTTP.
WEB_API_METHODS = frozenset({"get_backends", "set_gpu", "set_vram", "set_backend",
                             "set_attn", "set_kernel_mode", "set_r9700_fla", "set_cuda_kernels", "set_v2_engine", "check_v2_deps", "login",
                             "register", "login_anon", "start", "stop", "stop_after_current", "logout", "repair"})
# Progress and decisions arrive on the authenticated event stream. Never
# expose lab_results (it opens a browser on the machine doing the work).
WEB_LAB_METHODS = frozenset({"lab_queue", "lab_cancel", "lab_setup_answer", "lab_finish_block"})

def web_lab(api, token):
    return getattr(api, "_lab", None) if token else None

def _web_api_args(body, fn):
    """Positional args from a JSON array body, or None if it isn't one or doesn't fit fn's signature."""
    try: args = json.loads(body)
    except ValueError: return None
    if not isinstance(args, list): return None
    try: inspect.signature(fn).bind(*args)
    except TypeError: return None
    return args

def _web_lifespan(sink):
    """Binds the sink to the server loop for the app's lifetime, so send() has somewhere to deliver."""
    @contextlib.asynccontextmanager
    async def lifespan(_app):
        if sink: sink.bind(asyncio.get_running_loop())
        try: yield
        finally:
            if sink: sink.unbind()
    return lifespan

def _last_event_id(raw):
    """The Last-Event-ID header as an int, or None when it's missing or not a number."""
    try: return int(raw)
    except (TypeError, ValueError): return None

def _add_events_route(app, sink, heartbeat):
    """GET /events: the sink's frames as Server-Sent Events, with a comment line as heartbeat. A new
    stream starts with the sink's backlog for the browser's Last-Event-ID."""
    from fastapi import Request
    from fastapi.responses import StreamingResponse

    async def stream(last_id):
        q = sink.subscribe()
        backlog = sink.backlog(last_id)  # no await since subscribe: nothing published in between
        try:
            for frame in backlog: yield frame
            while True:
                try: frame = await asyncio.wait_for(q.get(), heartbeat)
                except asyncio.TimeoutError: frame = ": ping\n\n"
                if frame is None: return  # WebSink.close(): the server is stopping
                yield frame
        finally: sink.unsubscribe(q)  # runs when the client disconnects and the generator is cancelled

    @app.get("/events")
    async def events(request: Request):
        last_id = _last_event_id(request.headers.get("last-event-id"))
        return StreamingResponse(stream(last_id), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

def create_web_app(api, opts):
    """FastAPI app: opts["html"] at /, a health check, allow-listed Api calls and, with opts["sink"],
    the /events stream. The docs endpoints are off. With opts["token"], every route but /healthz
    needs it (see _TokenGate). With opts["boot"], /healthz names this process. With opts["allowed_hosts"]
    (from web_allowed_hosts), Host and Origin are checked first (see _HostGate); missing or None turns that check off."""
    fastapi, _ = _import_web_stack()
    from fastapi.responses import HTMLResponse, Response
    from starlette.concurrency import run_in_threadpool
    sink = opts.get("sink")
    app = fastapi.FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=_web_lifespan(sink))
    html = opts["html"]
    if sink: _add_events_route(app, sink, float(opts.get("heartbeat", 15)))
    app.state.sink = sink  # WebServer.stop() closes its streams
    lab_enabled = web_lab(api, opts.get("token")) is not None
    if opts.get("token"): app.add_middleware(web_auth._TokenGate, token=opts["token"])
    if opts.get("allowed_hosts") is not None: app.add_middleware(web_hosts._HostGate, allowed=opts["allowed_hosts"])  # added last, runs first

    @app.post("/api/{method}")
    async def call_api(method: str, request: fastapi.Request):
        if method in WEB_LAB_METHODS:
            if not lab_enabled: return Response(status_code=404)
            # The UI sends JSON. Do not accept cross-site form submissions.
            if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
                return Response(status_code=415)
            if request.headers.get("sec-fetch-site") in ("cross-site", "same-site"):
                return Response(status_code=403)
        elif method not in WEB_API_METHODS:
            return Response(status_code=404)
        fn = getattr(api, method)
        args = _web_api_args(await request.body(), fn)
        if args is None: return Response(status_code=400)
        await run_in_threadpool(fn, *args)  # Api methods block; keep them off the event loop
        return Response(status_code=204)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return html

    @app.get("/healthz")
    async def healthz():  # on the loop, where the sink's state lives
        return {"ok": True, "status": _web_status(api, sink), **({"boot": opts["boot"]} if opts.get("boot") else {})}

    return app
