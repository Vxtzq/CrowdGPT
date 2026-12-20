"""Addresses of the web UI: allowed Host headers, the URLs to show, and the gate that refuses other hosts."""

import logging
import ipaddress
import socket
from urllib.parse import urlsplit

from crowdgpt.client.app import web_asgi, web_config

log = logging.getLogger(__name__)


def web_url(sockname):
    """Display URL for a bound socket address (2- or 4-tuple); IPv6 hosts get brackets."""
    host, port = sockname[0], sockname[1]
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def web_open_url(sockname, token):
    """The URL to open in a browser: the bound address (localhost for 0.0.0.0/::), plus ?token= when
    one is required."""
    base = web_url(("localhost", *sockname[1:])) if _is_unspecified(sockname[0]) else web_url(sockname)
    return f"{base}/?token={token}" if token else f"{base}/"


def log_web_startup(sockname, token):
    """Log where the web UI listens, the ready-to-click token URL (once) and exposure warnings.
    Judged on the bound address; off loopback without a token means auth is `none`."""
    url = web_url(sockname)
    log.info(f"[web] listening on {url}")
    if token:
        log.info(f"[web] open {web_open_url(sockname, token)}")
    if _is_unspecified(sockname[0]) and (urls := _network_urls(sockname[1])):
        log.info(f"[web] on your network: {', '.join(urls)}")
    if web_config.is_loopback(sockname[0]):
        return
    log.warning(f"[web] {url} is reachable from other machines, not just this one")
    if not token:
        log.warning(
            f"[web] web UI on {url} with NO authentication: anyone who can reach this port can control training"
        )


_LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")


def _is_unspecified(host):
    """True for the listen-on-everything addresses (0.0.0.0, ::); False for names."""
    try:
        return ipaddress.ip_address(host).is_unspecified
    except ValueError:
        return False


def web_allowed_hosts(bind, extra):
    """Host names the web UI answers to: loopback, the bind address and extra; for 0.0.0.0/:: also
    this machine's hostname and its addresses. None when extra has `*` (the check is off)."""
    if "*" in extra:
        return None
    bind = str(bind).strip().strip("[]").lower()
    hosts = {*_LOOPBACK_NAMES, *(h.lower() for h in extra)}
    if not _is_unspecified(bind):
        return frozenset(hosts | {bind})
    names, addresses = _machine_addresses()
    return frozenset(hosts | names | addresses)


def _route_address():
    """This machine's IPv4 address on the default route, or None. Connecting a UDP socket sends nothing."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # TEST-NET-1: never routed anywhere real
            return s.getsockname()[0]
    except OSError:
        return None


def _machine_addresses():
    """(names, addresses) of this machine: its hostnames, their addresses and the default route's address.
    The route covers Docker host networking, where the hostname often resolves to 127.0.1.1 only."""
    names = {n.lower() for n in (socket.gethostname(), socket.getfqdn()) if n}
    addresses = set()
    for name in names:
        try:
            infos = socket.getaddrinfo(name, None)
        except OSError:
            continue
        addresses |= {info[4][0].lower() for info in infos}
    route = _route_address()
    if route:
        addresses.add(route)
    return names, addresses


def _network_urls(port):
    """URLs other machines can try for a wildcard bind: this machine's non-loopback, non-link-local addresses."""
    ips = set()
    for a in _machine_addresses()[1]:
        try:
            ip = ipaddress.ip_address(a)
        except ValueError:
            continue
        if not (ip.is_loopback or ip.is_link_local or ip.is_unspecified):
            ips.add(ip)
    return [web_url((str(ip), port)) for ip in sorted(ips, key=lambda ip: (ip.version, ip))]


def _hostname(netloc):
    """The lowercased host part of host[:port] or [v6][:port], or None when it doesn't parse."""
    try:
        return urlsplit("//" + netloc).hostname
    except ValueError:
        return None


class _HostGate:
    """ASGI middleware against DNS rebinding and CSRF: the Host header must be in `allowed`, and a
    POST's Origin, when sent, must be allowed or the same as Host. `allowed=None` turns both off."""

    def __init__(self, app, allowed):
        self.app, self.allowed = app, allowed

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        host = headers.get("host", "")
        if _hostname(host) not in self.allowed:
            return await web_asgi._respond(send, 400)
        origin = headers.get("origin")
        if scope["method"] == "POST" and origin is not None and not self._origin_ok(origin, host):
            return await web_asgi._respond(send, 403)
        await self.app(scope, receive, send)

    def _origin_ok(self, origin, host):
        try:
            parts = urlsplit(origin)
        except ValueError:
            return False
        return parts.hostname in self.allowed or (bool(parts.netloc) and parts.netloc.lower() == host.lower())
