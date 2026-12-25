"""Contracts for the WebUI HTTP handlers and the session view after the 2026-12-24 audit.

The WebUI is reached over real HTTP in these tests (ephemeral port, temp state
and archive) so routing, status codes, the body limit and the narrow writer are
exercised end to end rather than through mocks of BaseHTTPRequestHandler.
"""

from __future__ import annotations

import http.client
import json
import os
import sqlite3
import tempfile
import threading
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

from skynet.clients.webui import app as webui
from skynet.clients.webui import session_view
from skynet.core import prompts
from skynet.core.session_archive import ARCHIVE_NAME, project_session_archive
from skynet.core.store import StateStore
from skynet.core.sudo_gate import SudoGate, SudoPolicy


@contextmanager
def _serve(state_path: Path, archive_path: Path) -> Iterator[int]:
    server = webui.build_server("127.0.0.1", 0, archive_path, webui._load_index(), state_path)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield int(server.server_address[1])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _request(port: int, method: str, path: str, payload: object | None = None) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        raw = response.read()
        return response.status, json.loads(raw) if raw else {}
    finally:
        connection.close()


class WebUIHandlerTests(unittest.TestCase):
    def test_body_over_the_limit_is_refused_before_the_body_is_read(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with _serve(root / "skynet.sqlite3", root / ARCHIVE_NAME) as port:
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    connection.putrequest("POST", "/api/prompts")
                    connection.putheader("Content-Length", str(webui.MAX_BODY_BYTES + 1))
                    connection.putheader("Content-Type", "application/json")
                    connection.endheaders()
                    response = connection.getresponse()
                    self.assertEqual(response.status, 413)
                    self.assertIn("too large", json.loads(response.read())["error"])
                finally:
                    connection.close()

    def test_prompts_post_validates_the_whole_batch_before_writing_any_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {"SKYNET_ROOT": str(root), "SKYNET_PROMPTS_DIR": str(root / "prompts")}
            with patch.dict(os.environ, env), _serve(root / "skynet.sqlite3", root / ARCHIVE_NAME) as port:
                invalid = {"edits": {"bootstrap_task": "changed", "roadmap_tasks": [{"title": "missing expected_fact"}]}}
                status, body = _request(port, "POST", "/api/prompts", invalid)
                self.assertEqual(status, 400, body)
                self.assertFalse((root / "prompts" / "bootstrap_task.txt").exists(), "a rejected batch must write nothing")

                with patch.object(webui.APPLY, "start", return_value=True) as started:
                    status, body = _request(port, "POST", "/api/prompts", {"edits": {"bootstrap_task": "hello v2"}})
                self.assertEqual(status, 202, body)
                self.assertTrue(body["started"])
                started.assert_called_once()
                self.assertEqual((root / "prompts" / "bootstrap_task.txt").read_text(encoding="utf-8"), "hello v2")
                self.assertEqual(prompts.load("bootstrap_task"), "hello v2")

    def test_prompts_post_refuses_while_an_apply_is_running(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {"SKYNET_ROOT": str(root), "SKYNET_PROMPTS_DIR": str(root / "prompts")}
            with patch.dict(os.environ, env), _serve(root / "skynet.sqlite3", root / ARCHIVE_NAME) as port:
                with patch.object(webui.APPLY, "snapshot", return_value={"running": True, "state": "saving", "detail": ""}):
                    status, body = _request(port, "POST", "/api/prompts", {"edits": {"bootstrap_task": "changed"}})
                self.assertEqual(status, 409, body)
                self.assertFalse((root / "prompts" / "bootstrap_task.txt").exists())

    def test_answer_post_records_through_the_shared_owner_channel_rules(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state_path = root / "skynet.sqlite3"
            store = StateStore(state_path)
            try:
                question_id = store.ask_question("Proceed?", options=["Да", "Нет"])
                wrong_question = store.ask_question("Another?", options=["Да", "Нет"])
            finally:
                store.close()
            with _serve(state_path, root / ARCHIVE_NAME) as port:
                status, body = _request(port, "POST", "/api/answer", {"question_id": question_id, "answer": "Наверное"})
                self.assertEqual(status, 400, body)
                self.assertEqual(body["status"], "invalid")

                status, body = _request(port, "POST", "/api/answer", {"question_id": question_id, "answer": "Да"})
                self.assertEqual(status, 201, body)
                self.assertTrue(body["ok"])
                self.assertEqual(body["message"]["kind"], "user_answer")

                status, body = _request(port, "POST", "/api/answer", {"question_id": question_id, "answer": "Да"})
                self.assertEqual(status, 409, body)
                self.assertEqual(body["status"], "closed")

                status, _ = _request(port, "POST", "/api/answer", {"question_id": "no-such-question", "answer": "Да"})
                self.assertEqual(status, 404)

                status, _ = _request(port, "POST", "/api/answer", {"question_id": wrong_question, "answer": ""})
                self.assertEqual(status, 400)

            connection = sqlite3.connect(state_path)
            try:
                row = connection.execute("SELECT status, answer FROM user_questions WHERE question_id=?", (question_id,)).fetchone()
                self.assertEqual(tuple(row), ("answered", "Да"))
                inbox = connection.execute("SELECT kind, payload FROM inbox WHERE kind='user_answer'").fetchall()
                self.assertEqual(len(inbox), 1)
                self.assertEqual(json.loads(inbox[0][1])["question_id"], question_id)
            finally:
                connection.close()

    def test_sudo_approval_question_is_shared_and_answerable_from_webui(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state_path = root / "skynet.sqlite3"
            store = StateStore(state_path)
            try:
                gate = SudoGate(store, SudoPolicy(), sudo_probe=lambda: (True, ""))
                question_id = gate._ask("apt-get install -y jq", "jq is needed", "call-1")
                messages = webui.chat_messages(store.connection, 10)
                question = next(item for item in messages if item["kind"] == "user_question")
                self.assertEqual(question["question_id"], question_id)
                self.assertEqual(question["question_status"], "open")
                self.assertEqual(question["options"], ["Разрешить", "Запретить"])
                self.assertIn("Telegram или WebUI", question["text"])
            finally:
                store.close()
            with _serve(state_path, root / ARCHIVE_NAME) as port:
                status, body = _request(port, "POST", "/api/answer", {"question_id": question_id, "answer": "Разрешить"})
                self.assertEqual(status, 201, body)
                self.assertTrue(body["ok"])
            store = StateStore(state_path, initialize=False)
            try:
                answer = store.answer_for(question_id)
                self.assertIsNotNone(answer)
                assert answer is not None
                self.assertEqual(answer["answer"], "Разрешить")
                self.assertEqual(answer["source"], "webui")
            finally:
                store.close()

    def test_chat_stream_unions_owner_messages_with_every_outbox_kind(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                store.add_inbox_event("owner-1", "user_message", {"text": "hello"})
                store.add_outbox("alert", {"severity": "warning", "kind": "host_issue", "message": "disk full"})
                store.ask_question("Proceed?", options=["Да", "Нет"])
                messages = webui.chat_messages(store.connection, 10)
                kinds = [item["kind"] for item in messages]
                self.assertIn("user_message", kinds)
                self.assertIn("alert", kinds)
                self.assertIn("user_question", kinds)
                owner = next(item for item in messages if item["kind"] == "user_message")
                self.assertEqual(owner["role"], "user")
                self.assertEqual(owner["text"], "hello")
                self.assertFalse(owner["read"])
                alert = next(item for item in messages if item["kind"] == "alert")
                self.assertEqual(alert["role"], "agent")
                self.assertTrue(alert["text"])
                question = next(item for item in messages if item["kind"] == "user_question")
                self.assertEqual(question["question_status"], "open")
                self.assertEqual(question["options"], ["Да", "Нет"])
            finally:
                store.close()

    def test_sessions_endpoints_answer_from_the_archive(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state_path = root / "skynet.sqlite3"
            live = StateStore(state_path)
            live.append_event("run_started", {"intention": {"title": "Cycle one -- details"}}, run_id="r1")
            live.connection.execute(
                "INSERT INTO transcript(run_id, kind, payload, created_at) VALUES (?,?,?,?)",
                ("r1", "assistant", json.dumps({"content": "step"}), "2026-12-24T10:00:00Z"),
            )
            live.append_event("checkpoint", {"generation": 1})
            project_session_archive(live)
            live.close()
            with _serve(state_path, root / ARCHIVE_NAME) as port:
                status, health = _request(port, "GET", "/api/health")
                self.assertEqual(status, 200)
                self.assertTrue(health["ok"])
                self.assertGreaterEqual(health["sessions"], 1)

                status, payload = _request(port, "GET", "/api/sessions")
                self.assertEqual(status, 200)
                self.assertIn("reactor", payload)
                self.assertGreaterEqual(len(payload["sessions"]), 1)

                session_id = payload["sessions"][0]["id"]
                status, page = _request(port, "GET", f"/api/sessions/{session_id}/messages?tab=build&limit=5")
                self.assertEqual(status, 200)
                self.assertEqual(page["tab"], "build")
                self.assertIn("items", page)
                self.assertIn("total", page)


class SessionViewTests(unittest.TestCase):
    def _build_archive(self, root: Path) -> tuple[sqlite3.Connection, Path]:
        state_path = root / "state.sqlite3"
        live = StateStore(state_path)
        for index, run_id in enumerate(("r1", "r2"), start=1):
            live.append_event("run_started", {"intention": {"title": f"Cycle {index} -- sentence"}}, run_id=run_id)
            for step in range(2):
                live.connection.execute(
                    "INSERT INTO transcript(run_id, kind, payload, created_at) VALUES (?,?,?,?)",
                    (run_id, "assistant", json.dumps({"content": f"step {step}"}), f"2026-12-24T10:0{index}:0{step}Z"),
                )
            live.append_event("tool_call", {"call_id": f"call-{index}", "tool_name": "read", "arguments": {"path": "x"}}, run_id=run_id)
            live.connection.execute(
                "INSERT INTO transcript(run_id, kind, payload, created_at) VALUES (?,?,?,?)",
                (
                    run_id,
                    "provider_response",
                    json.dumps({"content": "", "tool_calls": [{"call_id": f"call-{index}", "tool_name": "read", "arguments": {"path": "x"}}]}),
                    f"2026-12-24T10:0{index}:05Z",
                ),
            )
            live.append_event("tool_result", {"call": {"call_id": f"call-{index}"}, "result": {"ok": True, "output": "y"}}, run_id=run_id)
            live.append_event("checkpoint", {"generation": index})
        live.append_event("run_started", {"intention": {"title": "Tail cycle"}}, run_id="r3")
        project_session_archive(live)
        live.close()
        connection = sqlite3.connect(root / ARCHIVE_NAME)
        connection.row_factory = sqlite3.Row
        self.addCleanup(connection.close)
        return connection, root / ARCHIVE_NAME

    def test_list_sessions_returns_the_newest_limit_and_keeps_the_running_tail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            connection, _ = self._build_archive(Path(directory))
            everything = session_view.list_sessions(connection, limit=None)
            self.assertEqual(len(everything), 3, "two closed cycles plus the running tail")
            self.assertTrue(everything[0]["current"])
            self.assertEqual(everything[0]["id"], 0)

            recent = session_view.list_sessions(connection, limit=2)
            self.assertEqual(len(recent), 2)
            self.assertEqual([item["id"] for item in recent], [everything[0]["id"], everything[1]["id"]])
            # Ordinals run oldest-to-newest inside the returned window.
            self.assertEqual([item["index"] for item in recent], [2, 1])
            for position, item in enumerate(recent):
                self.assertEqual(item["title"], everything[position]["title"])

    def test_titles_are_shortened_to_the_first_clause(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            connection, _ = self._build_archive(Path(directory))
            titles = [item["title"] for item in session_view.list_sessions(connection, limit=None)]
            self.assertIn("Cycle 1", titles)
            self.assertNotIn("Cycle 1 -- sentence", titles)

    def test_timeline_page_matches_the_full_items_and_detail_counts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            connection, _ = self._build_archive(Path(directory))
            sessions = session_view.list_sessions(connection, limit=None)
            closed = next(item for item in sessions if not item["current"])
            session_id = int(closed["id"])
            detail = session_view.session_detail(connection, session_id)
            self.assertIsNotNone(detail)
            assert detail is not None
            for tab in session_view.TABS:
                full = session_view.timeline(connection, session_id, tab, limit=500, offset=0)
                assert full is not None
                self.assertEqual(full["total"], detail["counts"][tab], f"counts and timeline disagree for {tab}")
                page = session_view.timeline(connection, session_id, tab, limit=1, offset=0)
                assert page is not None
                self.assertEqual(page["items"], full["items"][:1])
                self.assertEqual(page["total"], full["total"])
            page = session_view.timeline(connection, session_id, "build", limit=1, offset=1)
            assert page is not None
            full_build = session_view.timeline(connection, session_id, "build", limit=500, offset=0)
            assert full_build is not None
            self.assertGreaterEqual(len(full_build["items"]), 2)
            self.assertEqual(page["items"], full_build["items"][1:2])

    def test_paged_timeline_matches_the_materialized_items_for_every_tab(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            connection, _ = self._build_archive(Path(directory))
            sessions = session_view.list_sessions(connection, limit=None)
            closed = next(item for item in sessions if not item["current"])
            session_id = int(closed["id"])
            bounds = session_view._bounds_for(connection, session_id)
            assert bounds is not None
            lo, hi, checkpoint = bounds
            summary = session_view._summarize(connection, lo, hi, checkpoint)
            for tab in session_view.TABS:
                expected = session_view._items(connection, tab, lo, hi, summary)
                self.assertEqual(expected, session_view._paged_items(connection, tab, lo, hi, summary, limit=500, offset=0), tab)
                for offset in range(len(expected) + 2):
                    for limit in (1, 2, 5):
                        page = session_view.timeline(connection, session_id, tab, limit=limit, offset=offset)
                        assert page is not None
                        self.assertEqual(page["items"], expected[offset : offset + limit], (tab, offset, limit))
                        self.assertEqual(page["total"], len(expected))


    def test_build_tab_without_run_id_keeps_sequence_order_with_non_monotonic_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            live = StateStore(Path(directory) / "state.sqlite3")
            try:
                sequences = [live.append_event("tool_call", {"n": n}) for n in (1, 2, 3)]
                live.connection.execute("UPDATE event_log SET created_at=? WHERE sequence=?", ("2026-01-01T00:00:03Z", sequences[0]))
                live.connection.execute("UPDATE event_log SET created_at=? WHERE sequence=?", ("2026-01-01T00:00:01Z", sequences[1]))
                live.connection.execute("UPDATE event_log SET created_at=? WHERE sequence=?", ("2026-01-01T00:00:02Z", sequences[2]))
                live.connection.commit()
                summary: dict[str, Any] = {"build_run_id": None}
                expected = session_view._items(live.connection, "build", 0, None, summary)
                paged = session_view._paged_items(live.connection, "build", 0, None, summary, limit=10, offset=0)
            finally:
                live.close()
            self.assertEqual([item["sequence"] for item in expected], sequences)
            self.assertEqual(paged, expected)
            self.assertEqual([item["sequence"] for item in paged], sequences)


if __name__ == "__main__":
    unittest.main()
