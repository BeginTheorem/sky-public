"""The WebUI read model and its HTTP surface.

The interface the owner opens is only as good as the archive beneath it, so the
view is pinned here against a real seeded cycle: a checkpoint closes a session, a
build run carries the monologue, the memory pass carries what was extracted, and
the JSON API serves exactly those phases. The server is exercised over a real
socket so routing, status codes and JSON encoding are all under test.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

from skynet import session_view, webui
from skynet.models import Budget, RunRecord, RunStatus
from skynet.revive import set_park
from skynet.session_archive import project_session_archive
from skynet.store import StateStore
from skynet.time import utc_now


def _seed_cycle(store: StateStore, generation: int, run_id: str) -> int:
    """Write one full cycle (build + memory + checkpoint); return the checkpoint sequence."""
    store.create_run(RunRecord(run_id=run_id, attempt=1, status=RunStatus.RUNNING, started_at=utc_now(), budget=Budget()))
    store.append_event("run_started", {"run_id": run_id, "wake_cause": "timer", "intention": {"summary": f"cycle {generation}"}}, run_id)
    store.append_event("tool_call", {"call_id": "call-1", "tool_name": "bash", "arguments": {"command": "ls"}}, run_id)
    store.append_event("tool_result", {"call": {"call_id": "call-1", "tool_name": "bash", "arguments": {"command": "ls"}}, "result": {"ok": True, "stdout": "file"}}, run_id)
    store.append_transcript("provider_response", {"step": 0, "text": f"working on {generation}", "tool_calls": [{"call_id": "call-1", "tool_name": "bash", "arguments": {"command": "ls"}}]}, run_id)
    store.finish_run(run_id, RunStatus.COMPLETED)
    store.commit_run_result(run_id, RunStatus.COMPLETED, "done", 2, 10, "")

    memory_run = f"mem-{generation}"
    store.create_run(RunRecord(run_id=memory_run, attempt=1, status=RunStatus.RUNNING, started_at=utc_now(), budget=Budget(), kind="memory"))
    store.append_event("memory_loop_started", {"episode_events": 2, "source_run": run_id}, memory_run)
    store.consolidate(run_id, [{"kind": "fact", "content": f"learned {generation}", "confidence": 0.9}])
    store.append_event("memory_consolidated", {"memory_count": 1, "input_version": 0, "output_version": 1, "replayed": False}, memory_run)
    store.finish_run(memory_run, RunStatus.COMPLETED)
    store.append_event("session_named", {"title": f"cycle {generation} named"}, run_id)
    return store.append_event("checkpoint", {"generation": generation, "memory_count": 1}, run_id)


class SessionViewTests(unittest.TestCase):
    def _archive(self, directory: str) -> Path:
        store = StateStore(Path(directory) / "state.sqlite3")
        try:
            _seed_cycle(store, 1, "build-1")
            _seed_cycle(store, 2, "build-2")
            archive_path = Path(directory) / "sessions.sqlite3"
            project_session_archive(store, archive_path)
        finally:
            store.close()
        return archive_path

    def _connection(self, archive_path: Path):
        connection = webui._connect(archive_path)
        assert connection is not None
        return connection

    def test_sessions_split_on_checkpoints_and_current_is_first(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            connection = self._connection(self._archive(directory))
            try:
                sessions = session_view.list_sessions(connection)
            finally:
                connection.close()
            # Two closed cycles plus the still-open tail.
            self.assertEqual(len(sessions), 3)
            self.assertTrue(sessions[0]["current"])
            self.assertEqual(sessions[0]["id"], 0)
            self.assertEqual(sessions[1]["generation"], 2)
            self.assertEqual(sessions[2]["generation"], 1)
            self.assertEqual(sessions[1]["build_run_id"], "build-2")
            self.assertEqual(sessions[1]["memory_run_id"], "mem-2")
            self.assertEqual(sessions[1]["memory_count"], 1)
            self.assertEqual(sessions[1]["status"], "completed")

    def test_session_detail_carries_the_generated_title(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            connection = self._connection(self._archive(directory))
            try:
                sessions = session_view.list_sessions(connection)
            finally:
                connection.close()
            self.assertEqual(sessions[1]["title"], "cycle 2 named")

    def test_build_tab_carries_the_monologue_and_tool_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            connection = self._connection(self._archive(directory))
            try:
                sessions = session_view.list_sessions(connection)
                session_id = sessions[1]["id"]
                page = session_view.timeline(connection, session_id, "build", limit=100, offset=0)
            finally:
                connection.close()
            assert page is not None
            assistants = [item for item in page["items"] if item["type"] == "assistant"]
            self.assertEqual(len(assistants), 1)
            call = assistants[0]["data"]["tool_calls"][0]
            self.assertEqual(call["tool_name"], "bash")
            self.assertEqual(call["result"]["stdout"], "file")

    def test_memory_tab_lists_what_was_extracted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            connection = self._connection(self._archive(directory))
            try:
                session_id = session_view.list_sessions(connection)[1]["id"]
                page = session_view.timeline(connection, session_id, "memory", limit=100, offset=0)
            finally:
                connection.close()
            assert page is not None
            contents = [item["data"]["content"] for item in page["items"] if item["type"] == "memory"]
            self.assertIn("learned 2", contents)

    def test_plan_tab_starts_with_the_envelope(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            connection = self._connection(self._archive(directory))
            try:
                session_id = session_view.list_sessions(connection)[1]["id"]
                page = session_view.timeline(connection, session_id, "plan", limit=100, offset=0)
            finally:
                connection.close()
            assert page is not None
            self.assertTrue(any(item["type"] == "envelope" for item in page["items"]))

    def test_checkpoints_tab_shows_the_stop_point(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            connection = self._connection(self._archive(directory))
            try:
                session_id = session_view.list_sessions(connection)[1]["id"]
                page = session_view.timeline(connection, session_id, "checkpoints", limit=100, offset=0)
            finally:
                connection.close()
            assert page is not None
            self.assertTrue(any(item["type"] == "checkpoint" for item in page["items"]))

    def test_unknown_session_and_tab_are_handled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            connection = self._connection(self._archive(directory))
            try:
                self.assertIsNone(session_view.session_detail(connection, 999999))
                with self.assertRaises(ValueError):
                    session_view.timeline(connection, 0, "nonsense", limit=10, offset=0)
            finally:
                connection.close()


class WebUIHttpTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        directory = self._tmp.name
        self.state_path = Path(directory) / "state.sqlite3"
        store = StateStore(self.state_path)
        try:
            _seed_cycle(store, 1, "build-1")
            self.archive_path = Path(directory) / "sessions.sqlite3"
            project_session_archive(store, self.archive_path)
            # One owner message and one agent message with explicit times, so the
            # merge order is the timestamps' and not the insertion's.
            store.connection.execute(
                "INSERT INTO inbox(event_id, kind, payload, consumed_at, created_at) VALUES ('m1', 'user_message', ?, NULL, ?)",
                (json.dumps({"text": "hello from the owner", "source": "webui"}), "2026-01-01T00:00:01Z"),
            )
            store.connection.execute(
                "INSERT INTO outbox(message_id, kind, payload, delivery_state, created_at) VALUES ('a1', 'agent_message', ?, 'pending', ?)",
                (json.dumps({"message": "hello back", "severity": "info"}), "2026-01-01T00:00:02Z"),
            )
        finally:
            store.close()
        self.server = webui.build_server("127.0.0.1", 0, self.archive_path, "<html>ok</html>", self.state_path)
        self.port = int(self.server.server_address[1])
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        # The reactor status reads the unit; pin it so the tests never touch the
        # real manager (and never depend on this host's units).
        self._unit = patch.object(webui, "_unit_state", return_value="inactive")
        self._unit.start()
        self.addCleanup(self._unit.stop)

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self._tmp.cleanup()

    def _get(self, path: str) -> tuple[int, Any]:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=5) as response:
                body = response.read().decode("utf-8")
                return response.status, json.loads(body) if body.startswith(("{", "[")) else body
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))

    def _post(self, path: str, body: dict[str, Any]) -> tuple[int, Any]:
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))

    def test_index_serves_html(self) -> None:
        status, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("ok", body)

    def test_sessions_endpoint(self) -> None:
        status, body = self._get("/api/sessions")
        self.assertEqual(status, 200)
        self.assertEqual(len(body["sessions"]), 2)
        self.assertTrue(body["sessions"][0]["current"])

    def test_session_detail_and_messages(self) -> None:
        _, listing = self._get("/api/sessions")
        session_id = listing["sessions"][1]["id"]
        status, detail = self._get(f"/api/sessions/{session_id}")
        self.assertEqual(status, 200)
        self.assertEqual(detail["build_run_id"], "build-1")
        self.assertIn("counts", detail)
        status, page = self._get(f"/api/sessions/{session_id}/messages?tab=build")
        self.assertEqual(status, 200)
        self.assertTrue(page["items"])

    def test_unknown_routes_return_404(self) -> None:
        self.assertEqual(self._get("/api/nope")[0], 404)
        self.assertEqual(self._get("/api/sessions/999999")[0], 404)

    def test_health_reports_the_archive(self) -> None:
        status, body = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["sessions"], 2)

    def test_chat_merges_owner_and_agent_messages_in_time_order(self) -> None:
        status, body = self._get("/api/chat")
        self.assertEqual(status, 200)
        self.assertEqual([(m["role"], m["kind"]) for m in body["messages"]], [("user", "user_message"), ("agent", "agent_message")])
        self.assertEqual(body["messages"][0]["text"], "hello from the owner")
        self.assertIn("hello back", body["messages"][1]["text"])

    def test_chat_post_queues_an_owner_message_for_the_organism(self) -> None:
        status, body = self._post("/api/chat", {"text": "are you there?"})
        self.assertEqual(status, 201)
        message_id = body["message"]["id"]
        self.assertEqual(body["message"]["role"], "user")
        store = StateStore(self.state_path, read_only=True)
        try:
            row = store.connection.execute("SELECT kind, payload, created_at FROM inbox WHERE event_id=?", (message_id,)).fetchone()
        finally:
            store.close()
        self.assertIsNotNone(row)
        self.assertEqual(row["kind"], "user_message")
        self.assertEqual(json.loads(row["payload"]), {"text": "are you there?", "source": "webui"})
        self.assertTrue(row["created_at"])
        _, page = self._get("/api/chat")
        self.assertTrue(any(m["id"] == message_id for m in page["messages"]))

    def test_chat_post_rejects_an_empty_message(self) -> None:
        self.assertEqual(self._post("/api/chat", {"text": "   "})[0], 400)

    def test_chat_marks_an_owner_message_read_once_a_run_carries_it(self) -> None:
        _, page = self._get("/api/chat")
        item = next(m for m in page["messages"] if m["id"] == "m1")
        self.assertFalse(item["read"])
        store = StateStore(self.state_path)
        try:
            store.append_event("inbox_delivered_in_run", {"count": 1, "event_ids": ["m1"]}, "run-1")
        finally:
            store.close()
        _, page = self._get("/api/chat")
        item = next(m for m in page["messages"] if m["id"] == "m1")
        self.assertTrue(item["read"])

    def test_prompts_endpoint_lists_the_registry(self) -> None:
        status, body = self._get("/api/prompts")
        self.assertEqual(status, 200)
        names = {entry["name"] for entry in body["prompts"]}
        self.assertIn("system", names)
        self.assertIn("roadmap_tasks", names)
        self.assertIn("value", body["prompts"][0])

    def test_prompts_post_writes_an_override_and_starts_apply(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"SKYNET_PROMPTS_DIR": directory}):
            with patch.object(webui.APPLY, "start", return_value=True) as started:
                status, _ = self._post("/api/prompts", {"edits": {"bootstrap_goal": "Новая цель"}})
            self.assertEqual(status, 202)
            self.assertTrue(started.called)
            self.assertEqual((Path(directory) / "bootstrap_goal.txt").read_text(encoding="utf-8"), "Новая цель")

    def test_prompts_post_refuses_a_bad_body(self) -> None:
        self.assertEqual(self._post("/api/prompts", {"nope": 1})[0], 400)

    def test_prompts_apply_status_starts_idle(self) -> None:
        status, body = self._get("/api/prompts/apply")
        self.assertEqual(status, 200)
        self.assertFalse(body["running"])
        self.assertIn(body["state"], {"idle", "done", "failed"})

    def test_settings_reset_chat_clears_the_conversation(self) -> None:
        status, body = self._post("/api/settings", {"action": "reset-chat"})
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        _, page = self._get("/api/chat")
        self.assertEqual(page["messages"], [])

    def test_settings_reset_archive_removes_the_archive(self) -> None:
        status, body = self._post("/api/settings", {"action": "reset-archive"})
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertFalse(self.archive_path.exists())

    def test_settings_unknown_action_is_a_400(self) -> None:
        self.assertEqual(self._post("/api/settings", {"action": "nope"})[0], 400)

    def test_sessions_endpoint_reports_the_reactor_state(self) -> None:
        status, body = self._get("/api/sessions")
        self.assertEqual(status, 200)
        self.assertEqual(body["reactor"]["unit"], "inactive")
        self.assertFalse(body["reactor"]["active"])
        self.assertFalse(body["reactor"]["parked"])

    def test_stop_that_is_already_in_effect_says_so(self) -> None:
        # The unit is pinned "inactive", so the stop is a no-op: the response must
        # say the reactor was already down rather than promise a stop that happens
        # (this is the exact confusion the owner hit -- a parked, empty tail).
        with patch.dict(os.environ, {"SKYNET_SYSTEMCTL": "true"}):
            status, body = self._post("/api/settings", {"action": "stop"})
        self.assertEqual(status, 200)
        self.assertIn("уже был остановлен", body["detail"])
        self.assertTrue(body["reactor"]["parked"])

    def test_reactor_status_reads_the_park_file(self) -> None:
        set_park("owner test", Path(self.state_path).with_name(webui.PARK_FILE))
        _, body = self._get("/api/sessions")
        self.assertTrue(body["reactor"]["parked"])
        self.assertEqual(body["reactor"]["reason"], "owner test")

    def test_apply_does_not_wake_a_stopped_reactor(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"SKYNET_PROMPTS_DIR": directory}),
            patch.object(webui, "_unit_state", return_value="inactive"),
            patch.object(webui, "_commit_prompts", return_value="deadbeef"),
            patch.object(webui, "_check_overrides", return_value=(True, "ok")) as check,
            patch.object(webui, "_stop_reactor") as stop,
            patch.object(webui, "_start_and_check") as start,
        ):
            webui._apply_prompts(Path(directory) / "state.sqlite3")
        self.assertTrue(check.called)
        self.assertFalse(stop.called)
        self.assertFalse(start.called)
        self.assertEqual(webui.APPLY.snapshot()["state"], "done")

    def test_apply_reverts_the_commit_when_the_check_fails(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"SKYNET_PROMPTS_DIR": directory}),
            patch.object(webui, "_unit_state", return_value="inactive"),
            patch.object(webui, "_commit_prompts", return_value="deadbeef"),
            patch.object(webui, "_check_overrides", return_value=(False, "bad override")),
            patch.object(webui, "_revert_prompts") as revert,
        ):
            webui._apply_prompts(Path(directory) / "state.sqlite3")
        self.assertTrue(revert.called)
        self.assertEqual(webui.APPLY.snapshot()["state"], "failed")


if __name__ == "__main__":
    unittest.main()
