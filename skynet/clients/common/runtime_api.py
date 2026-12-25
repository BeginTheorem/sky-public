"""Read-only HTTP JSON/SSE view over an agent's durable state.

Meant for a loopback/LAN observer or an embedding application: health, the
durable agent_state row, and an event feed (JSON page or text/event-stream
framing). It never writes to the store and opens its own read-only connection
per request, like the WebUI archive reader.
"""

from __future__ import annotations

import json
import sqlite3
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from skynet.clients.common.http_guard import check_request, send_json
from skynet.clients.common.http_guard import int_query_arg as _int_arg

MAX_STREAM_LIMIT = 500
STREAM_POLL_SECONDS = 0.2


def _connect(state_path: Path) -> sqlite3.Connection | None:
    if not state_path.is_file():
        return None
    try:
        connection = sqlite3.connect(f"file:{state_path.resolve()}?mode=ro", uri=True, timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=5000")
        connection.execute("SELECT 1 FROM sqlite_master LIMIT 1")
        return connection
    except sqlite3.Error:
        return None


def _event_row(row: sqlite3.Row) -> dict[str, Any]:
    try:
        payload = json.loads(row["payload"])
    except (TypeError, ValueError):
        payload = {"raw": row["payload"]}
    return {
        "sequence": int(row["sequence"]),
        "run_id": row["run_id"],
        "kind": str(row["kind"]),
        "payload": payload,
        "created_at": str(row["created_at"]),
    }


class _Handler(BaseHTTPRequestHandler):
    server_version = "SkyNetRuntimeAPI/1.0"
    state_path: Path
    name: str
    bind_host: str = ""

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        guard = check_request(self.headers, bind_host=self.bind_host)
        if guard is not None:
            self._send_json({"error": guard[1]}, status=guard[0])
            return
        try:
            if path == "/health":
                self._health()
            elif path == "/state":
                self._state()
            elif path == "/events":
                self._events(query)
            elif path == "/events/stream":
                self._events_stream(query)
            else:
                self._send_json({"error": "not found"}, status=404)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:
            self._send_json({"error": "internal error"}, status=500)

    def _health(self) -> None:
        connection = _connect(self.state_path)
        if connection is None:
            self._send_json({"ok": False, "name": self.name, "state": str(self.state_path)})
            return
        try:
            row = connection.execute("SELECT lifecycle, generation, active_run_id, next_wake_at, retry_count FROM agent_state WHERE id=1").fetchone()
        except sqlite3.Error:
            row = None
        finally:
            connection.close()
        if row is None:
            self._send_json({"ok": False, "name": self.name, "state": str(self.state_path)})
            return
        self._send_json({"ok": True, "name": self.name, **dict(row)})

    def _state(self) -> None:
        connection = _connect(self.state_path)
        if connection is None:
            self._send_json({"error": "state database is not available"}, status=503)
            return
        try:
            row = connection.execute("SELECT lifecycle, generation, active_run_id, next_wake_at, retry_count, next_plan FROM agent_state WHERE id=1").fetchone()
            if row is None:
                self._send_json({"error": "agent_state row is missing"}, status=503)
                return
            item = dict(row)
            try:
                item["next_plan"] = json.loads(item.get("next_plan") or "{}")
            except (TypeError, ValueError):
                item["next_plan"] = {}
            self._send_json({"state": item})
        finally:
            connection.close()

    def _fetch_events(self, after: int, limit: int) -> list[dict[str, Any]]:
        connection = _connect(self.state_path)
        if connection is None:
            return []
        try:
            rows = connection.execute(
                "SELECT sequence, run_id, kind, payload, created_at FROM event_log WHERE sequence > ? ORDER BY sequence LIMIT ?",
                (after, limit),
            ).fetchall()
            return [_event_row(row) for row in rows]
        except sqlite3.Error:
            return []
        finally:
            connection.close()

    def _events(self, query: dict[str, list[str]]) -> None:
        after = _int_arg(query, "after", 0, low=0, high=10**12)
        limit = _int_arg(query, "limit", 50, low=1, high=MAX_STREAM_LIMIT)
        events = self._fetch_events(after, limit)
        latest = events[-1]["sequence"] if events else after
        self._send_json({"events": events, "latest": latest})

    def _events_stream(self, query: dict[str, list[str]]) -> None:
        after = _int_arg(query, "after", 0, low=0, high=10**12)
        limit = _int_arg(query, "limit", 50, low=1, high=MAX_STREAM_LIMIT)
        follow = query.get("follow", ["0"])[0].strip().lower() in {"1", "true", "yes"}
        max_seconds = _int_arg(query, "seconds", 30, low=0, high=300)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        sent = 0
        deadline = time.monotonic() + max_seconds
        while sent < limit:
            events = self._fetch_events(after, min(limit - sent, 100))
            if not events:
                if not follow or time.monotonic() >= deadline:
                    break
                self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
                time.sleep(STREAM_POLL_SECONDS)
                continue
            for event in events:
                body = json.dumps(event, ensure_ascii=False, default=str)
                self.wfile.write(f"id: {event['sequence']}\nevent: {event['kind']}\ndata: {body}\n\n".encode())
                after = event["sequence"]
                sent += 1
            self.wfile.flush()
        self.wfile.flush()

    def _send_json(self, body: dict[str, Any], *, status: int = 200) -> None:
        send_json(self, body, status=status)


def build_api_server(host: str, port: int, state_path: str | Path, *, name: str = "skynet") -> ThreadingHTTPServer:
    """A configured read-only API server; a test can bind port 0 and drive it."""
    handler = type(
        "_BoundHandler",
        (_Handler,),
        {"state_path": Path(state_path), "name": name, "bind_host": host},
    )
    return ThreadingHTTPServer((host, port), handler)
