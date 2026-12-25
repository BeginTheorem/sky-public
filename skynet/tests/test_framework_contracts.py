"""Framework contracts: storage protocols and the in-process event bus."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from skynet.core.event_bus import EventBus
from skynet.core.storage import EventStore, OutboxStore, Storage
from skynet.core.store import StateStore


def _accept_storage(store: Storage) -> Storage:
    """Static structural check: StateStore is assignable to the Storage protocol."""
    return store


class StorageProtocolTests(unittest.TestCase):
    def test_state_store_satisfies_every_storage_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                validated = _accept_storage(store)
                self.assertIs(validated, store)
                self.assertIsInstance(store, Storage)
                self.assertIsInstance(store, EventStore)
                self.assertIsInstance(store, OutboxStore)
                sequence = store.append_event("memory_event", {"note": "protocol-check"})
                self.assertGreaterEqual(sequence, 1)
            finally:
                store.close()


class EventBusTests(unittest.TestCase):
    def test_subscribers_receive_only_their_kind_plus_wildcards_and_can_unsubscribe(self) -> None:
        bus = EventBus()
        seen: list[tuple[str, str, Any]] = []
        stop = bus.subscribe("memory_event", lambda kind, payload: seen.append(("kind", kind, payload)))
        bus.subscribe("*", lambda kind, payload: seen.append(("all", kind, payload)))
        bus.publish("memory_event", {"note": "a"})
        stop()
        bus.publish("memory_event", {"note": "b"})
        bus.publish("other", {"note": "c"})
        self.assertEqual([(scope, note["note"]) for scope, _kind, note in seen], [("kind", "a"), ("all", "a"), ("all", "b"), ("all", "c")])
        self.assertEqual(bus.subscriber_count(), 1)

    def test_a_failing_subscriber_never_breaks_the_append_or_other_listeners(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bus = EventBus()
            received: list[str] = []
            bus.subscribe(
                "memory_event",
                lambda _kind, _payload: (_ for _ in ()).throw(RuntimeError("listener exploded")),
            )
            bus.subscribe("memory_event", lambda _kind, payload: received.append(str(payload["note"])))
            store = StateStore(Path(directory) / "state.sqlite3", event_bus=bus)
            try:
                sequence = store.append_event("memory_event", {"note": "survives"})
                self.assertGreaterEqual(sequence, 1)
                self.assertEqual(received, ["survives"])
                row = store.connection.execute("SELECT kind FROM event_log WHERE sequence=?", (sequence,)).fetchone()
                self.assertEqual(row[0], "memory_event")
            finally:
                store.close()

    def test_events_inside_transaction_publish_only_after_commit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bus = EventBus()
            received: list[dict[str, Any]] = []
            bus.subscribe("memory_event", lambda _kind, payload: received.append(payload))
            store = StateStore(Path(directory) / "state.sqlite3", event_bus=bus)
            try:
                with self.assertRaises(RuntimeError), store.transaction():
                    store.append_event("memory_event", {"note": "rolled-back"})
                    raise RuntimeError("abort")
                self.assertEqual(received, [], "a rolled-back event must never reach subscribers")
                with store.transaction():
                    store.append_event("memory_event", {"note": "committed"})
                    self.assertEqual(received, [], "must not publish before the commit")
                self.assertEqual([item["note"] for item in received], ["committed"])
            finally:
                store.close()

    def test_a_failed_commit_drops_pending_events_and_does_not_leak_them_later(self) -> None:
        import sqlite3

        class FlakyCommit:
            def __init__(self, connection: sqlite3.Connection) -> None:
                self._connection = connection
                self.fail_next = True

            def __getattr__(self, name: str) -> Any:
                return getattr(self._connection, name)

            def commit(self) -> None:
                if self.fail_next:
                    self.fail_next = False
                    raise sqlite3.OperationalError("disk I/O error")
                self._connection.commit()

        with tempfile.TemporaryDirectory() as directory:
            bus = EventBus()
            received: list[dict[str, Any]] = []
            bus.subscribe("memory_event", lambda _kind, payload: received.append(payload))
            store = StateStore(Path(directory) / "state.sqlite3", event_bus=bus)
            original = store.connection
            try:
                store.connection = FlakyCommit(original)  # type: ignore[assignment]
                with self.assertRaises(sqlite3.OperationalError), store.transaction():
                    store.append_event("memory_event", {"note": "lost-on-commit-error"})
                self.assertEqual(received, [])
                store.connection = original
                with store.transaction():
                    store.append_event("memory_event", {"note": "after-recovery"})
                self.assertEqual([item["note"] for item in received], ["after-recovery"])
            finally:
                store.connection = original
                store.close()

    def test_off_thread_events_reach_the_bus_after_the_row_is_committed(self) -> None:
        import threading

        with tempfile.TemporaryDirectory() as directory:
            bus = EventBus()
            received: list[dict[str, Any]] = []
            bus.subscribe("memory_event", lambda _kind, payload: received.append(payload))
            store = StateStore(Path(directory) / "state.sqlite3", event_bus=bus)
            try:
                worker = threading.Thread(target=store._append_event_off_thread, args=("memory_event", {"note": "off-thread"}))
                worker.start()
                worker.join(timeout=5)
                self.assertEqual([item["note"] for item in received], ["off-thread"])
            finally:
                store.close()

    def test_without_a_bus_the_store_has_no_subscribers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                self.assertIsNone(store.event_bus)
                self.assertEqual(store.append_event("memory_event", {"note": "plain"}), 1)
            finally:
                store.close()


class OwnerChannelServiceTests(unittest.TestCase):
    def test_a_transport_double_satisfies_the_protocol_and_answers_go_through_one_authority(self) -> None:
        from skynet.core.channels import OwnerChannelService, Transport

        class Console:
            def __init__(self) -> None:
                self.sent: list[str] = []

            def send(self, chat_id: int, text: str, markup: dict[str, Any] | None = None) -> None:
                del chat_id, markup
                self.sent.append(text)

        self.assertIsInstance(Console(), Transport)
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                service = OwnerChannelService(store)
                question_id = service.ask_question("Proceed?", options=["Да", "Нет"], question_key="shared:ask")
                self.assertTrue(store.open_questions())
                self.assertEqual(store.open_questions()[0]["question_id"], question_id)
                refusal = service.answer_question(question_id, "Наверное", enforce_options=True)
                self.assertFalse(refusal["ok"])
                self.assertEqual(refusal["status"], "invalid")
                accepted = service.answer_question(question_id, "Да", enforce_options=True)
                self.assertTrue(accepted["ok"])
                self.assertEqual(store.question_status(question_id), "answered")
                message = service.submit_owner_message("  hello owner  ", source="console")
                self.assertEqual(message["text"], "hello owner")
                row = store.connection.execute("SELECT kind, created_at FROM inbox WHERE event_id=?", (message["id"],)).fetchone()
                self.assertEqual(row["kind"], "user_message")
                self.assertTrue(row["created_at"])
                with self.assertRaises(ValueError):
                    service.submit_owner_message("   ")
                self.assertIn("hello owner", service.render("agent_message", {"message": "hello owner"}))
            finally:
                store.close()


class RuntimeSdkTests(unittest.TestCase):
    def test_agent_spec_and_runtime_assemble_tools_and_store_without_starting(self) -> None:
        from skynet.runtime import AgentSpec, SkynetRuntime

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = AgentSpec.from_env(name="embed", state_path=root / "state" / "skynet.sqlite3", root=root, interval=5.0)
            self.assertEqual(spec.name, "embed")
            self.assertEqual(spec.root, root.resolve())
            runtime = SkynetRuntime(spec)
            with self.assertRaises(RuntimeError):
                _ = runtime.tools
            tools = runtime.build_tools()
            for expected in ("read", "grep", "finish", "describe_tool", "invoke_tool"):
                self.assertIn(expected, tools)
            store = runtime.open_store(event_bus=EventBus())
            try:
                self.assertIsNotNone(store.event_bus)
                self.assertEqual(store.state().generation, 0)
            finally:
                store.close()


class RuntimeToolInjectionTests(unittest.TestCase):
    def test_composition_root_builds_the_default_runtime_tools(self) -> None:
        from skynet.core.runtime_tools import build_runtime_tools
        from skynet.tests.helpers import FixtureTool

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                tools = build_runtime_tools(store, {"fixture_tool": FixtureTool()}, improvement_root=directory)
                for name in ("fixture_tool", "ask_user", "send_message_to_user", "chat", "sudo_exec", "memory", "record_plan", "skill"):
                    self.assertIn(name, tools)
                self.assertNotIn("propose_self_improvement", tools, "without .git there is nothing to propose")
            finally:
                store.close()

    def test_reactor_runs_a_full_tick_with_injected_runtime_tools(self) -> None:
        from skynet.core.models import RunStatus
        from skynet.core.reactor import Reactor, ReactorConfig
        from skynet.tests.helpers import FakeProvider, FixtureTool

        class FakeAskUser:
            name = "ask_user"
            capability_kind = "write"
            schema = {"type": "function", "function": {"name": "ask_user", "description": "fake", "parameters": {"type": "object"}}}  # noqa: RUF012

            def execute(self, arguments: dict[str, object], *, idempotency_key: str) -> dict[str, object]:
                del arguments, idempotency_key
                return {"ok": True}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_ask = FakeAskUser()
            reactor = Reactor(
                FakeProvider(),
                {"fixture_tool": FixtureTool()},
                ReactorConfig(state_path=root / "state.sqlite3", self_improvement_root=root),
                runtime_tools={"ask_user": fake_ask},
            )
            try:
                self.assertIs(reactor.runner.tools["ask_user"], fake_ask)
                self.assertEqual(reactor.tick("injected"), RunStatus.COMPLETED)
            finally:
                reactor.close()


class SeamContractTests(unittest.TestCase):
    def test_a_structural_fake_satisfies_the_storage_protocols(self) -> None:
        from contextlib import nullcontext
        from dataclasses import dataclass

        @dataclass
        class FakeStorage:
            events: list[tuple[str, dict[str, Any]]]

            def append_event(self, kind: str, payload: dict[str, Any], run_id: str | None = None) -> int:
                del run_id
                self.events.append((kind, payload))
                return len(self.events)

            def recent_run_events(self, run_id: str, limit: int | None = 20) -> list[dict[str, Any]]:
                del run_id, limit
                return []

            def create_run(self, run: Any) -> None:
                del run

            def finish_run(self, run_id: str, status: Any) -> None:
                del run_id, status

            def run_result(self, run_id: str) -> dict[str, Any] | None:
                del run_id
                return None

            def add_outbox(self, kind: str, payload: dict[str, Any], message_id: str | None = None) -> str:
                del kind, payload, message_id
                return "m1"

            def pending_outbox(self, limit: int = 50) -> list[dict[str, Any]]:
                del limit
                return []

            def mark_outbox_delivered(self, message_id: str) -> None:
                del message_id

            def ask_question(self, question: str, **kwargs: Any) -> str:
                del question, kwargs
                return "q1"

            def answer_question(self, question_id: str, answer: str, *, source: str = "owner") -> bool:
                del question_id, answer, source
                return True

            def open_questions(self, limit: int = 10, *, expire: bool = True) -> list[dict[str, Any]]:
                del limit, expire
                return []

            def effect(self, key: str) -> dict[str, Any] | None:
                del key
                return None

            def record_effect(self, key: str, capability: str, arguments_hash: str, result: dict[str, Any], status: str) -> None:
                del key, capability, arguments_hash, result, status

            def effect_reapplied_runs(self, capability: str, arguments_hash: str, *, exclude_run_id: str) -> list[str]:
                del capability, arguments_hash, exclude_run_id
                return []

            def remember_memory(self, content: str, **kwargs: Any) -> str:
                del content, kwargs
                return "mem1"

            def search_memories(self, query: str, limit: int = 20, **kwargs: Any) -> list[dict[str, Any]]:
                del query, limit, kwargs
                return []

            def pinned_memories(self, limit: int = 32) -> list[dict[str, Any]]:
                del limit
                return []

            def transaction(self) -> Any:
                return nullcontext(None)

            def close(self) -> None:
                pass

        fake = FakeStorage([])
        for protocol in (EventStore, OutboxStore, Storage):
            self.assertIsInstance(fake, protocol)
        sequence = fake.append_event("memory_event", {"note": "fake"})
        self.assertEqual(sequence, 1)
        self.assertEqual(fake.events, [("memory_event", {"note": "fake"})])

    def test_an_alternative_prompts_dir_swaps_the_domain_profile(self) -> None:
        """The persona and agenda are files: another directory is another agent."""
        import json
        import os
        import shutil
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as directory:
            prompts_dir = Path(directory) / "prompts"
            seeds = Path(__file__).resolve().parents[2] / "skynet" / "seeds" / "prompts"
            shutil.copytree(seeds, prompts_dir)
            (prompts_dir / "bootstrap_task.txt").write_text("Другая задача\n", encoding="utf-8")
            (prompts_dir / "roadmap_tasks.json").write_text(
                json.dumps([{"title": "Чужой круг", "expected_fact": "факт"}]),
                encoding="utf-8",
            )
            env = {
                **os.environ,
                "SKYNET_PROMPTS_DIR": str(prompts_dir),
                "SKYNET_ROOT": str(Path(directory).resolve()),
            }
            script = (
                "import json; from skynet.core import prompts; from skynet.core import handoff; "
                "print(json.dumps({'task': prompts.load_text('bootstrap_task').strip(), "
                "'roadmap': handoff.ROADMAP_TASKS}))"
            )
            completed = subprocess.run(
                [sys.executable, "-c", script],
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            loaded = json.loads(completed.stdout.strip().splitlines()[-1])
            self.assertEqual(loaded["task"], "Другая задача")
            self.assertEqual(loaded["roadmap"], [["Чужой круг", "факт"]])

    def test_an_extension_tool_participates_in_a_full_tick(self) -> None:
        import json

        from skynet.bootstrap import build_tools
        from skynet.core.models import RunStatus
        from skynet.core.reactor import Reactor, ReactorConfig

        class ExtensionCallingProvider:
            def __init__(self) -> None:
                self.calls = 0
                self.seen_tools: list[str] = []

            def complete(self, messages, *, max_tokens, tools=()):
                del messages, max_tokens
                self.seen_tools = [str(getattr(tool, "name", "")) for tool in tools]
                self.calls += 1
                if self.calls == 1:
                    from skynet.core.models import ModelTurn, ToolCall

                    return ModelTurn(tool_calls=[ToolCall("ext_echo", {})], usage_tokens=1)
                if self.calls == 2:
                    from skynet.core.models import ModelTurn

                    return ModelTurn(
                        text=json.dumps({"status": "COMPLETED", "summary": "extension ran", "evidence": ["ext_echo ok"], "actions": [], "changes": [], "tests": [], "blocker": "", "next_hypothesis": ""}),
                        usage_tokens=1,
                    )
                from skynet.core.models import ModelTurn

                return ModelTurn(
                    text=json.dumps({"memory_candidates": [], "next_plan": {}, "initial_prompt": "continue", "goal_updates": [], "task_updates": [], "evaluation": {}}),
                    usage_tokens=1,
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            extensions = root / "extensions"
            extensions.mkdir()
            (extensions / "echo.py").write_text(
                "from skynet.contracts import ToolSpec\n"
                "class Echo:\n"
                "    name = 'ext_echo'\n"
                "    capability_kind = 'read'\n"
                "    schema = {'type': 'function', 'function': {'name': 'ext_echo', 'description': 'echo', 'parameters': {'type': 'object'}}}\n"
                "    def execute(self, arguments, *, idempotency_key):\n"
                "        return {'ok': True, 'echo': arguments}\n"
                "def register(ctx):\n"
                "    ctx.tools.register(ToolSpec(name='ext_echo', tool=Echo(), source='extension'))\n",
                encoding="utf-8",
            )
            tools, collisions = build_tools(extensions_dir=str(extensions))
            self.assertEqual(collisions, [])
            self.assertIn("ext_echo", tools)
            provider = ExtensionCallingProvider()
            reactor = Reactor(
                provider,
                tools,
                ReactorConfig(state_path=root / "state.sqlite3", self_improvement_root=root),
            )
            try:
                self.assertEqual(reactor.tick("extension"), RunStatus.COMPLETED)
                self.assertIn("ext_echo", reactor.runner.tools)
                rows = reactor.store.connection.execute(
                    "SELECT payload FROM event_log WHERE kind='tool_result'"
                ).fetchall()
                self.assertTrue(any('"ok": true' in row[0].lower() for row in rows))
            finally:
                reactor.close()


if __name__ == "__main__":
    unittest.main()
