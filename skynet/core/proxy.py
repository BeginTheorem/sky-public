"""Per-request proxy routing shared by LLM providers and the Telegram client.

``urllib`` has no SOCKS support. The proxy is carried by a per-request opener
whose connection classes dial through the SOCKS server: the process-global
socket factory is never touched, so concurrent calls with different proxies (or
no proxy) cannot inherit each other's route, and unrelated sockets in the
process keep their own resolver.
"""

from __future__ import annotations

import http.client
from typing import Any
from urllib import request
from urllib.parse import urlparse

try:
    import socks as _socks

    HAS_SOCKS = True
    SOCKS4 = int(_socks.SOCKS4)
    SOCKS5 = int(_socks.SOCKS5)
except ImportError:  # pragma: no cover - pysocks is a declared dependency
    _socks = None  # type: ignore[assignment]
    HAS_SOCKS = False
    SOCKS4 = -1
    SOCKS5 = -1


def socks_opener(socks_type: int, proxy_host: str, proxy_port: int) -> request.OpenerDirector:
    def _connect(addr: tuple[str, int], timeout: float = 30, source_address: tuple[str, int] | None = None) -> Any:
        s = _socks.socksocket()  # type: ignore[union-attr]
        s.set_proxy(socks_type, proxy_host, proxy_port)
        s.settimeout(timeout)
        s.connect(addr)
        return s

    class _ProxiedHTTPConnection(http.client.HTTPConnection):
        _create_connection = staticmethod(_connect)

    class _ProxiedHTTPSConnection(http.client.HTTPSConnection):
        _create_connection = staticmethod(_connect)

    class _ProxiedHTTPHandler(request.HTTPHandler):
        def http_open(self, req: request.Request) -> Any:
            return self.do_open(_ProxiedHTTPConnection, req)

    class _ProxiedHTTPSHandler(request.HTTPSHandler):
        def https_open(self, req: request.Request) -> Any:
            return self.do_open(_ProxiedHTTPSConnection, req)

    return request.build_opener(_ProxiedHTTPHandler(), _ProxiedHTTPSHandler())


def opener_for_proxy(proxy_url: str) -> tuple[request.OpenerDirector | None, str]:
    """An opener for ``proxy_url``, or ``(None, "")`` when no proxy is set.

    Raises ``ValueError`` for a malformed proxy URL and ``RuntimeError`` when a
    SOCKS proxy is requested without pysocks installed. The second element is
    the resolved scheme ("http", "socks5", "socks4") for logging/diagnostics.
    """
    if not proxy_url:
        return None, ""
    parsed = urlparse(proxy_url)
    if parsed.scheme in {"http", "https"}:
        return request.build_opener(request.ProxyHandler({"http": proxy_url, "https": proxy_url})), parsed.scheme
    if parsed.hostname is None:
        raise ValueError("proxy URL must include host")
    if not HAS_SOCKS:
        raise RuntimeError("proxy configured but pysocks is not installed")
    socks_type = SOCKS4 if parsed.scheme == "socks4" else SOCKS5
    return socks_opener(socks_type, parsed.hostname, parsed.port or 1080), parsed.scheme or "socks5"
