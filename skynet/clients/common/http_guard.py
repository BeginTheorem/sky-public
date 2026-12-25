"""Request guard shared by the LAN HTTP surfaces (WebUI and runtime API).

The WebUI has no authentication by design (LAN + ufw). That makes browser
cross-site requests the boundary that must be checked in the app: a page open
in the owner's browser on the LAN could POST ``text/plain`` JSON to destructive
routes without touching CORS preflight. This guard requires a loopback/LAN
``Host``, refuses cross-origin ``Origin`` headers, and (for writes) requires
``Content-Type: application/json`` -- a plain form or ``text/plain`` body never
passes.
"""

from __future__ import annotations

import ipaddress
import json
from typing import Any
from urllib.parse import urlsplit

_LOOPBACK_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})


def split_host(value: str) -> tuple[str, str | None]:
    """``hostname, port`` from a ``Host`` header or URL netloc (IPv6 aware)."""
    text = value.strip()
    if text.startswith("["):
        end = text.find("]")
        if end == -1:
            return text.lower(), None
        hostname = text[: end + 1].lower()
        rest = text[end + 1 :]
        port = rest[1:] if rest.startswith(":") and rest[1:].isdigit() else None
        return hostname, port
    if ":" in text:
        name, _, tail = text.rpartition(":")
        if tail.isdigit():
            return name.lower(), tail
    return text.lower(), None


def hostname_allowed(hostname: str, bind_host: str = "") -> bool:
    """Loopback names, the configured bind host, or a private/link-local IP."""
    name = hostname.strip().lower()
    if name in _LOOPBACK_HOSTNAMES:
        return True
    if bind_host and name == bind_host.strip().lower():
        return True
    candidate = name.strip("[]")
    try:
        address = ipaddress.ip_address(candidate)
    except ValueError:
        return False
    return address.is_loopback or address.is_private or address.is_link_local


def host_error(headers: Any, bind_host: str = "") -> str | None:
    host = (headers.get("Host") or "").strip()
    if not host:
        return "missing Host header"
    hostname, _ = split_host(host)
    if not hostname_allowed(hostname, bind_host):
        return f"host {hostname!r} is not an allowed loopback/LAN address"
    return None


def origin_error(headers: Any) -> str | None:
    origin = (headers.get("Origin") or "").strip()
    if not origin:
        return None
    parsed = urlsplit(origin)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "invalid Origin header"
    if bool(headers.get("X-Forwarded-Host")) or bool(headers.get("Forwarded")):
        return "forwarded requests are not supported"
    host = (headers.get("Host") or "").strip()
    origin_host, origin_port = split_host(parsed.netloc)
    host_host, host_port = split_host(host)
    if origin_host != host_host:
        return f"cross-origin request from {origin!r} is refused"
    expected_port = origin_port or ("443" if parsed.scheme == "https" else "80")
    actual_port = host_port or "80"
    if expected_port != actual_port:
        return f"origin {origin!r} does not match Host {host!r}"
    return None


def content_type_error(headers: Any) -> str | None:
    raw = (headers.get("Content-Type") or "").strip()
    media = raw.split(";", 1)[0].strip().lower()
    if media == "application/json":
        return None
    return "Content-Type must be application/json"


def int_query_arg(query: dict[str, list[str]], name: str, default: int, *, low: int, high: int) -> int:
    """Clamped integer query parameter shared by the WebUI and runtime API."""
    raw = query.get(name, [""])[0]
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def send_json(handler: Any, body: dict[str, Any], *, status: int = 200) -> None:
    """Write one JSON response with the security headers both HTTP surfaces share."""
    payload = json.dumps(body, ensure_ascii=False, default=str).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(payload)))
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.end_headers()
    handler.wfile.write(payload)


def check_request(headers: Any, *, bind_host: str = "", require_json: bool = False) -> tuple[int, str] | None:
    """``(status, message)`` when the request must be refused, else ``None``."""
    error = host_error(headers, bind_host)
    if error is not None:
        return 403, error
    error = origin_error(headers)
    if error is not None:
        return 403, error
    if require_json:
        error = content_type_error(headers)
        if error is not None:
            return 415, error
    return None
