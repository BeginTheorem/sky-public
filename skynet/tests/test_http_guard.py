"""Host/Origin/Content-Type guard for the LAN HTTP surfaces."""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from skynet.clients.common.http_guard import check_request
from skynet.clients.common.runtime_api import build_api_server
from skynet.clients.webui import app as webui


class GuardUnitTests(unittest.TestCase):

    @staticmethod
    def _refused(headers: dict[str, str], *, require_json: bool = False) -> int:
        result = check_request(headers, require_json=require_json)
        if result is None:
            raise AssertionError(f"request was not refused: {headers}")
        return result[0]

    def test_host_must_be_loopback_or_lan(self) -> None:
        self.assertIsNone(check_request({"Host": "127.0.0.1:8080"}))
        self.assertIsNone(check_request({"Host": "localhost:8080"}))
        self.assertIsNone(check_request({"Host": "203.0.113.7:8080"}))
        self.assertEqual(self._refused({"Host": "evil.example:8080"}), 403)
        self.assertEqual(self._refused({}), 403)

    def test_origin_must_be_same_origin(self) -> None:
        self.assertIsNone(check_request({"Host": "203.0.113.7:8080", "Origin": "http://203.0.113.7:8080"}))
        self.assertEqual(self._refused({"Host": "203.0.113.7:8080", "Origin": "http://evil.example"}), 403)
        self.assertEqual(self._refused({"Host": "203.0.113.7:8080", "Origin": "http://203.0.113.7:9999"}), 403)
        self.assertEqual(self._refused({"Host": "203.0.113.7:8080", "Origin": "null"}), 403)

    def test_writes_require_json_content_type(self) -> None:
        self.assertEqual(
            self._refused({"Host": "127.0.0.1:8080", "Content-Type": "text/plain"}, require_json=True), 415
        )
        self.assertEqual(
            self._refused({"Host": "127.0.0.1:8080", "Content-Type": "application/x-www-form-urlencoded"}, require_json=True),
            415,
        )
        self.assertIsNone(
            check_request({"Host": "127.0.0.1:8080", "Content-Type": "application/json; charset=utf-8"}, require_json=True)
        )


@contextmanager
def _serve_webui(state_path: Path, archive_path: Path) -> Iterator[int]:
    server = webui.build_server("127.0.0.1", 0, archive_path, webui._load_index(), state_path)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield int(server.server_address[1])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@contextmanager
def _serve_api(state_path: Path) -> Iterator[int]:
    server = build_api_server("127.0.0.1", 0, state_path)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield int(server.server_address[1])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _request(port: int, method: str, path: str, *, body: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, str]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.read().decode("utf-8")
    finally:
        connection.close()


class WebUIAndApiGuardTests(unittest.TestCase):

    def test_plain_text_post_is_refused_before_any_action(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with _serve_webui(root / "skynet.sqlite3", root / "sessions.sqlite3") as port:
                body = json.dumps({"action": "stop"}).encode("utf-8")
                status, text = _request(port, "POST", "/api/settings", body=body, headers={"Content-Type": "text/plain"})
                self.assertEqual(status, 415)
                self.assertIn("application/json", text)

    def test_cross_origin_post_and_foreign_host_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            from skynet.core.store import StateStore

            StateStore(root / "skynet.sqlite3").close()
            with _serve_webui(root / "skynet.sqlite3", root / "sessions.sqlite3") as port:
                body = json.dumps({"text": "hello"}).encode("utf-8")
                status, _ = _request(
                    port,
                    "POST",
                    "/api/chat",
                    body=body,
                    headers={"Content-Type": "application/json", "Origin": "http://evil.example"},
                )
                self.assertEqual(status, 403)
                status, _ = _request(port, "GET", "/api/health", headers={"Host": "evil.example"})
                self.assertEqual(status, 403)
                same_origin = f"http://127.0.0.1:{port}"
                status, _ = _request(
                    port,
                    "POST",
                    "/api/chat",
                    body=body,
                    headers={"Content-Type": "application/json", "Origin": same_origin},
                )
                self.assertEqual(status, 201)

    def test_runtime_api_refuses_a_foreign_host(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.sqlite3"
            with _serve_api(state_path) as port:
                status, _ = _request(port, "GET", "/health", headers={"Host": "evil.example"})
                self.assertEqual(status, 403)
                status, _ = _request(port, "GET", "/health")
                self.assertEqual(status, 200)


if __name__ == "__main__":
    unittest.main()
