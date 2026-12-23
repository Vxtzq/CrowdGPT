"""Starting the web UI: the server thread, and wiring configuration, token, page and login together."""

import secrets
import threading
import time

from crowdgpt.client.app import web_app, web_auth, web_config, web_hosts, web_login, web_sink


class WebServer:
    """uvicorn in a daemon thread. Off the main thread uvicorn leaves signal handling to the caller."""

    def __init__(self, app, host, port):
        _, uvicorn = web_app._import_web_stack()
        # uvicorn waits for open requests before exiting. stop() ends the SSE streams through the sink;
        # the grace limit is the backstop for anything else still running.
        self._sink = getattr(getattr(app, "state", None), "sink", None)
        self.server = uvicorn.Server(
            uvicorn.Config(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=2)
        )
        self.thread = threading.Thread(target=self.server.run, name="web-server", daemon=True)

    def start(self, timeout=10.0):
        """Start serving; return the bound socket address once listening."""
        self.thread.start()
        deadline = time.monotonic() + timeout
        while not self.server.started:
            if not self.thread.is_alive():
                raise RuntimeError("web server failed to start")
            if time.monotonic() > deadline:
                raise TimeoutError("web server did not start in time")
            time.sleep(0.02)
        return self.server.servers[0].sockets[0].getsockname()

    def stop(self, timeout=10.0):
        if self._sink:
            self._sink.close()
        self.server.should_exit = True
        if self.thread.is_alive():
            self.thread.join(timeout)


def prepare_web(args, env, token_path):
    """(config, token) for run_web, before anything starts; token is None when auth isn't required.
    Raises ValueError on a bad setting."""
    cfg = web_config.resolve_web_config(args, env)
    token = web_auth.resolve_web_token(cfg.token, token_path) if web_config.auth_required(cfg.auth, cfg.host) else None
    return cfg, token


def start_web(api, cfg, token, html, login):
    """Wire the Api to browsers and start serving: a WebSink, the page with its shim, the app with
    token and Host/Origin checks, the server thread. Then log in from the CLI, and start training
    when cfg.autostart. html has its placeholders filled; login is (creds, saved, do_login). Returns the server
    and the URL to open in a browser."""
    sink = web_sink.WebSink()
    api._add_sink(sink)
    boot = secrets.token_hex(8)  # names this process: a page that reconnects to another one reloads (web_app._WEB_SHIM)
    page = web_app.render_web_html(html, {"auth": cfg.auth, "loopback": web_config.is_loopback(cfg.host), "boot": boot})
    app = web_app.create_web_app(
        api,
        {
            "html": page,
            "sink": sink,
            "token": token,
            "boot": boot,
            "allowed_hosts": web_hosts.web_allowed_hosts(cfg.host, cfg.allowed_hosts),
        },
    )
    server = WebServer(app, cfg.host, cfg.port)
    sockname = server.start()
    web_hosts.log_web_startup(sockname, token)
    creds, saved, do_login = login
    web_login.web_autologin(api, creds, saved, do_login, autostart=cfg.autostart)
    return server, web_hosts.web_open_url(sockname, token)
