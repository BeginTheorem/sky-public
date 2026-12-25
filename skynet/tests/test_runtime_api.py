"""Contracts for the read-only SDK HTTP JSON/SSE API."""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from skynet.clients.common.runtime_api import build_api_server
from skynet.core.store import StateStore


@contextmanager
def _serve(state_path: Path, *, name: str = "skynet") -> Iterator[int]:
    server = build_api_server("127.0.0.1", 0, state_path, name=name)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield int(server.server_address[1])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _get(port: int, path: str) -> tuple[int, str, str]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, response.getheader("Content-Type") or "", response.read().decode("utf-8")
    finally:
        connection.close()


class RuntimeApiTests(unittest.TestCase):
    def test_health_state_and_event_pages_answer_from_the_read_only_store(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.sqlite3"
            store = StateStore(state_path)
            try:
                store.append_event("memory_event", {"note": "one"})
                store.append_event("memory_event", {"note": "two"})
            finally:
                store.close()
            with _serve(state_path, name="embed") as port:
                status, _ctype, body = _get(port, "/health")
                self.assertEqual(status, 200)
                health = json.loads(body)
                self.assertTrue(health["ok"])
                self.assertEqual(health["name"], "embed")
                self.assertEqual(health["generation"], 0)

                status, _ctype, body = _get(port, "/state")
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body)["state"]["lifecycle"], "boot")

                status, _ctype, body = _get(port, "/events?after=0&limit=1")
                page = json.loads(body)
                self.assertEqual(status, 200)
                self.assertEqual([item["sequence"] for item in page["events"]], [1])
                self.assertEqual(page["events"][0]["payload"], {"note": "one"})
                self.assertEqual(page["latest"], 1)

                status, _ctype, body = _get(port, "/events?after=1&limit=10")
                page = json.loads(body)
                self.assertEqual([item["sequence"] for item in page["events"]], [2])
                self.assertEqual(page["latest"], 2)

                status, _ctype, body = _get(port, "/events?after=99")
                self.assertEqual(json.loads(body), {"events": [], "latest": 99})

                status, _ctype, _body = _get(port, "/no-such-route")
                self.assertEqual(status, 404)

    def test_events_stream_frames_sse_and_stops_at_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.sqlite3"
            store = StateStore(state_path)
            try:
                store.append_event("memory_event", {"note": "streamed"})
            finally:
                store.close()
            with _serve(state_path) as port:
                status, ctype, body = _get(port, "/events/stream?after=0&limit=1")
            self.assertEqual(status, 200)
            self.assertIn("text/event-stream", ctype)
            self.assertIn("id: 1", body)
            self.assertIn("event: memory_event", body)
            self.assertIn('"note": "streamed"', body)
            self.assertTrue(body.endswith("\n\n"))

    def test_missing_state_is_reported_not_created(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.sqlite3"
            with _serve(missing) as port:
                status, _ctype, body = _get(port, "/health")
                self.assertEqual(status, 200)
                self.assertFalse(json.loads(body)["ok"])
                status, _ctype, _body = _get(port, "/state")
                self.assertEqual(status, 503)
            self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
