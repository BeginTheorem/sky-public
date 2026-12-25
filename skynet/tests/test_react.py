"""Split from the former monolithic CoreTests suite."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

from skynet.core import react
from skynet.core.chat import open_owner_messages
from skynet.core.models import AgentRunResult, Budget, ModelTurn, RunStatus, StartEnvelope, ToolCall
from skynet.core.react import ReActConfig, ReActRunner
from skynet.core.reactor import WatchdogTimeout
from skynet.core.store import StateStore
from skynet.providers.provider import Tool
from skynet.tests.helpers import FakeProvider, FixtureTool, commit_all, git_repo

FINISH_OK = json.dumps({
    "status": "COMPLETED",
    "summary": "done",
    "evidence": ["tool"],
    "actions": [],
    "changes": [],
    "tests": [],
    "blocker": "",
    "next_hypothesis": "",
})


class CoreTests(unittest.TestCase):
    def test_react_start_envelope_has_explicit_data_boundaries(self) -> None:
        class CaptureProvider:
            def __init__(self) -> None:
                self.messages = []

            def complete(self, messages, *, max_tokens, tools=()):
                self.messages.append(messages)
                return ModelTurn(text="Status: BLOCKED\nNo evidence.", usage_tokens=1)

        with tempfile.TemporaryDirectory() as directory:
            provider = CaptureProvider()
            runner = ReActRunner(provider, StateStore(Path(directory) / "state.sqlite3"), {})
            runner.run(StartEnvelope("test", observations=[{"text": "context"}]), "system")
            content = provider.messages[0][1]["content"]
            self.assertTrue(content.startswith("START ENVELOPE\n"))
            self.assertTrue(content.endswith("\nEND START ENVELOPE"))

    def test_react_stops_before_tool_when_provider_exhausts_time_budget(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            class SlowProvider:
                def complete(self, messages, *, max_tokens, tools=()):
                    time.sleep(0.02)
                    return ModelTurn(tool_calls=[ToolCall("fixture_tool", {})], usage_tokens=1)

            class CountingTool(FixtureTool):
                calls = 0

                def execute(self, arguments, *, idempotency_key):
                    self.calls += 1
                    return super().execute(arguments, idempotency_key=idempotency_key)

            tool = CountingTool()
            store = StateStore(Path(directory) / "state.sqlite3")
            result = ReActRunner(
                SlowProvider(),
                store,
                {"fixture_tool": tool},
                ReActConfig(timeout_seconds=0.01, provider_retries=0),
            ).run(StartEnvelope("test"), "system")
            self.assertEqual(result.status, RunStatus.NEEDS_RECOVERY)
            self.assertEqual(tool.calls, 0)
            self.assertEqual(
                store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='budget_exhausted'").fetchone()[0],
                1,
            )
            store.close()
    def test_react_stops_before_provider_when_the_request_would_exceed_context(self) -> None:
        class CountingProvider:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages, *, max_tokens, tools=()):
                self.calls += 1
                return ModelTurn(text="unexpected")

        cases = (
            (ReActConfig(max_tokens=80, context_finish_reserve=10), "system " + "x" * 300, []),
            (ReActConfig(max_tokens=200_000, max_compactions=0), "system", [{"large": "x" * 600_000}]),
            (ReActConfig(max_tokens=100, context_finish_reserve=10, max_compactions=0), "system", [{"large": "x" * 400}]),
        )
        for config, system, observations in cases:
            with tempfile.TemporaryDirectory() as directory:
                provider = CountingProvider()
                store = StateStore(Path(directory) / "state.sqlite3")
                runner = ReActRunner(provider, store, {}, config)
                result = runner.run(StartEnvelope("test", observations=observations), system)
                self.assertEqual(result.status, RunStatus.NEEDS_RECOVERY)
                self.assertEqual(provider.calls, 0)
                self.assertTrue(result.report.startswith("Finish Report (harness)"))
                store.close()

    def test_repeated_identical_model_responses_trigger_the_doom_loop_guard(self) -> None:
        # The guard existed but had no test. A model that keeps emitting the same
        # prose without acting must be cut off, not allowed to burn the budget.
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")

            class RepeatingProvider:
                def __init__(self) -> None:
                    self.calls = 0

                def complete(self, messages, *, max_tokens, tools=()):
                    self.calls += 1
                    if not tools:
                        return ModelTurn(text=FINISH_OK, usage_tokens=1)
                    # The same call with the same arguments, forever.
                    return ModelTurn(tool_calls=[ToolCall("fixture_tool", {"n": 1})], usage_tokens=1)

            provider = RepeatingProvider()
            runner = ReActRunner(
                provider, store, {"fixture_tool": FixtureTool()}, ReActConfig(max_repeated_responses=2, max_steps=20)
            )
            result = runner.run(StartEnvelope("test"), "system")
            # The guard cuts the loop and asks for a final report, so the run can
            # still complete - what matters is that it stopped repeating.
            self.assertEqual(result.failure, "doom loop")
            kinds = [row[0] for row in store.connection.execute("SELECT kind FROM event_log")]
            self.assertIn("doom_loop", kinds)
            payload = json.loads(
                store.connection.execute("SELECT payload FROM event_log WHERE kind='doom_loop'").fetchone()[0]
            )
            self.assertEqual(payload["kind"], "model_response")
            # The guard fires early: it does not wait for the step budget.
            self.assertLess(provider.calls, 20)
            store.close()

    def test_a_changing_response_is_not_a_doom_loop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")

            class VaryingProvider:
                def __init__(self) -> None:
                    self.calls = 0

                def complete(self, messages, *, max_tokens, tools=()):
                    self.calls += 1
                    if not tools or self.calls >= 4:
                        return ModelTurn(text=FINISH_OK, usage_tokens=1)
                    return ModelTurn(tool_calls=[ToolCall("fixture_tool", {"n": self.calls})], usage_tokens=1)

            provider = VaryingProvider()
            runner = ReActRunner(
                provider, store, {"fixture_tool": FixtureTool()}, ReActConfig(max_repeated_responses=2, max_steps=20)
            )
            result = runner.run(StartEnvelope("test"), "system")
            self.assertNotEqual(result.failure, "doom loop")
            kinds = [row[0] for row in store.connection.execute("SELECT kind FROM event_log")]
            self.assertNotIn("doom_loop", kinds)
            store.close()

    def test_react_compacts_once_before_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            provider = FakeProvider()
            runner = ReActRunner(provider, store, {}, ReActConfig(max_tokens=180, context_finish_reserve=20, max_compactions=1))
            start = StartEnvelope("test", observations=[{"payload": "x" * 140}])
            result = runner.run(start, "system")
            self.assertEqual(result.status, RunStatus.NEEDS_RECOVERY)
            self.assertEqual(store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='context_compacted'").fetchone()[0], 0)
            self.assertEqual(provider.calls, 0)
            self.assertTrue(result.report.startswith("Finish Report (harness)"))
            store.close()
    def test_react_does_not_treat_session_usage_as_context_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            class BudgetProvider:
                calls = 0

                def complete(self, messages, *, max_tokens, tools=()):
                    self.calls += 1
                    if self.calls == 1:
                        return ModelTurn(tool_calls=[ToolCall("fixture_tool", {})], usage_tokens=80)
                    return ModelTurn(text=FINISH_OK, usage_tokens=10)

            store = StateStore(Path(directory) / "state.sqlite3")
            provider = BudgetProvider()
            runner = ReActRunner(
                provider,
                store,
                {"fixture_tool": FixtureTool()},
                ReActConfig(max_tokens=1000, output_tokens=25, max_steps=5),
            )
            result = runner.run(StartEnvelope("test"), "system")
            self.assertEqual(result.status, RunStatus.COMPLETED)
            self.assertEqual(json.loads(result.report)["status"], "COMPLETED")
            self.assertEqual(provider.calls, 2)
            finish = store.connection.execute("SELECT payload FROM event_log WHERE kind='finish_report'").fetchone()
            self.assertIsNotNone(finish)
            self.assertEqual(json.loads(json.loads(finish[0])["text"])["status"], "COMPLETED")
            store.close()
    def test_react_uses_protective_finish_threshold_before_next_request(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            class Provider:
                calls = 0

                def complete(self, messages, *, max_tokens, tools=()):
                    self.calls += 1
                    return ModelTurn(text=FINISH_OK, usage_tokens=1)

            provider = Provider()
            store = StateStore(Path(directory) / "state.sqlite3")
            runner = ReActRunner(
                provider,
                store,
                {"fixture_tool": FixtureTool()},
                ReActConfig(max_tokens=1000, finish_threshold_ratio=0.01),
            )
            result = runner.run(StartEnvelope("test"), "system")
            self.assertEqual(json.loads(result.report)["status"], "COMPLETED")
            self.assertEqual(provider.calls, 1)
            self.assertEqual(
                store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='react_phase' AND payload LIKE '%protective context threshold%'").fetchone()[0],
                1,
            )
            store.close()
    def test_provider_failure_retries_then_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            class FlakyProvider:
                calls = 0

                def complete(self, messages, *, max_tokens, tools=()):
                    self.calls += 1
                    if self.calls < 3:
                        raise OSError("temporary gateway failure")
                    return ModelTurn(text='{"status":"completed","summary":"recovered"}')

            store = StateStore(Path(directory) / "state.sqlite3")
            provider = FlakyProvider()
            result = ReActRunner(
                provider,
                store,
                {},
                ReActConfig(provider_retries=2, provider_retry_backoff_seconds=0),
            ).run(StartEnvelope("test"), "system")
            self.assertEqual(result.status, RunStatus.COMPLETED)
            self.assertEqual(provider.calls, 3)
            self.assertEqual(store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='provider_retry'").fetchone()[0], 2)
            store.close()
    def test_provider_failure_becomes_recovery_after_bounded_retries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            class DeadProvider:
                calls = 0

                def complete(self, messages, *, max_tokens, tools=()):
                    self.calls += 1
                    raise TimeoutError("gateway timeout")

            store = StateStore(Path(directory) / "state.sqlite3")
            provider = DeadProvider()
            result = ReActRunner(
                provider,
                store,
                {},
                ReActConfig(provider_retries=1, provider_retry_backoff_seconds=0),
            ).run(StartEnvelope("test"), "system")
            self.assertEqual(result.status, RunStatus.NEEDS_RECOVERY)
            self.assertEqual(provider.calls, 2)
            self.assertEqual(store.connection.execute("SELECT kind FROM event_log ORDER BY sequence DESC LIMIT 1").fetchone()[0], "provider_failure")
            store.close()
    def test_read_tool_exception_retries_but_write_tool_does_not(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            class FlakyTool:
                name = "flaky"
                capability_kind = "read"
                timeout_seconds = 1.0
                calls = 0

                @property
                def schema(self):
                    return {"type": "function", "function": {"name": self.name, "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}

                def execute(self, arguments, *, idempotency_key):
                    self.calls += 1
                    if self.calls == 1:
                        raise OSError("temporary read failure")
                    return {"ok": True}

            class ToolProvider:
                def complete(self, messages, *, max_tokens, tools=()):
                    if len(messages) == 2:
                        return ModelTurn(tool_calls=[ToolCall("flaky", {})])
                    return ModelTurn(text='{"status":"completed"}')

            store = StateStore(Path(directory) / "state.sqlite3")
            tool = FlakyTool()
            result = ReActRunner(
                ToolProvider(), store, cast(dict[str, Tool], {"flaky": tool}), ReActConfig(tool_retry_backoff_seconds=0)
            ).run(StartEnvelope("test"), "system")
            self.assertEqual(result.status, RunStatus.COMPLETED)
            self.assertEqual(tool.calls, 2)
            self.assertEqual(store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='tool_retry'").fetchone()[0], 1)
            store.close()
    def test_compaction_never_starts_the_tail_with_a_tool_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runner = ReActRunner(MagicMock(), StateStore(Path(directory) / "state.sqlite3"), {}, ReActConfig(compaction_keep_messages=5))
            messages = [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "a1"},
                {"role": "tool", "tool_call_id": "c1", "content": "r1"},
                {"role": "assistant", "content": "a2"},
                {"role": "tool", "tool_call_id": "c2", "content": "r2"},
            ]
            for keep in (1, 2, 3, 4):
                start = runner._tail_start(messages, keep)
                self.assertNotEqual(messages[start].get("role"), "tool")






    def test_multi_pass_compaction_stays_bounded_and_keeps_system(self) -> None:
        # With max_compactions=3 the runner may compact repeatedly; every pass
        # must keep the transcript bounded and never drop the system prompt or
        # split the newest tool exchange from its assistant call. The tail is 8
        # messages since 2026-10-19: at 4 the compaction kept a single exchange, which
        # is enough not to crash and too little to keep working from.
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            runner = ReActRunner(MagicMock(), store, {}, ReActConfig())
            self.assertEqual(runner.config.max_compactions, 3)
            self.assertEqual(runner.config.compaction_keep_messages, 8)
            self.assertEqual(runner.config.tool_result_max_chars, 8_000)
            messages: list[dict[str, object]] = [{"role": "system", "content": "identity"}, {"role": "user", "content": "start"}]
            for index in range(10):
                messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{index}", "type": "function", "function": {"name": "fixture_tool", "arguments": "{}"}}]})
                messages.append({"role": "tool", "tool_call_id": f"c{index}", "content": "x" * 400})
            compacted = messages
            sizes = [len(messages)]
            for _ in range(runner.config.max_compactions):
                compacted = runner._compact_messages(compacted)
                sizes.append(len(compacted))
                self.assertEqual(compacted[:2], messages[:2], "system prompt and Start envelope survive every pass")
            self.assertLess(sizes[-1], sizes[0])
            self.assertEqual(sizes, sorted(sizes, reverse=True), "compaction never grows the transcript")
            self.assertLessEqual(len(compacted), runner.config.compaction_keep_messages + 1)
            self.assertEqual(compacted[-1]["tool_call_id"], "c9")
            self.assertEqual(compacted[-2].get("role"), "assistant")
            store.close()





    def test_react_describes_then_invokes_a_catalogued_mcp_tool_for_real(self) -> None:
        """End to end with a real MCPTool: unarmed schema -> describe -> invoke -> execute."""
        from skynet.core.mcp import MCPTool
        from skynet.core.tool_catalog import DescribeTool, InvokeTool

        class FakeMCPClient:
            server_name = "ddg"

            def __init__(self) -> None:
                self.calls: list[tuple[str, dict[str, object]]] = []

            def call_tool(self, remote_name: str, arguments: dict[str, object], idempotency_key: str) -> str:
                del idempotency_key
                self.calls.append((remote_name, dict(arguments)))
                return "search result: sky is blue"

        client = FakeMCPClient()
        registry: dict[str, object] = {
            "search": MCPTool(
                client=cast(Any, client),
                remote_name="search",
                name="search",
                description="Search the open web",
                input_schema={
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "query text"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            )
        }
        registry["describe_tool"] = DescribeTool(registry)
        registry["invoke_tool"] = InvokeTool(registry)

        class FlowProvider:
            def __init__(self) -> None:
                self.calls = 0
                self.first_schemas: list[str] = []
                self.described_messages: list[str] = []
                self.final_messages: list[dict[str, object]] = []

            def complete(self, messages, *, max_tokens, tools=()):
                del max_tokens
                self.calls += 1
                if self.calls == 1:
                    self.first_schemas = [schema["function"]["name"] for schema in tools]
                    return ModelTurn(
                        tool_calls=[ToolCall("describe_tool", {"name": "search"})],
                        completion_tokens=1,
                        usage_tokens=1,
                    )
                if self.calls == 2:
                    self.described_messages = [str(message.get("content", "")) for message in messages if message.get("role") == "tool"]
                    return ModelTurn(
                        tool_calls=[ToolCall("invoke_tool", {"name": "search", "arguments": {"query": "sky net"}})],
                        completion_tokens=1,
                        usage_tokens=1,
                    )
                self.final_messages = list(messages)
                return ModelTurn(text=FINISH_OK, completion_tokens=1, usage_tokens=1)

        with tempfile.TemporaryDirectory() as directory:
            provider = FlowProvider()
            store = StateStore(Path(directory) / "state.sqlite3")
            runner = ReActRunner(
                provider,
                store,
                cast(Any, registry),
                ReActConfig(provider_retries=0),
            )
            result = runner.run(StartEnvelope("test", intention={"title": "Fix the tracker"}), "system")
            self.assertEqual(result.status, RunStatus.COMPLETED)
            # 1. The unarmed MCP tool had no schema in the request, only a catalogue line.
            self.assertNotIn("search", provider.first_schemas)
            self.assertIn("describe_tool", provider.first_schemas)
            self.assertIn("invoke_tool", provider.first_schemas)
            # 2. describe_tool returned the real schema to the model.
            self.assertTrue(provider.described_messages)
            self.assertIn("query text", provider.described_messages[-1])
            # 3. invoke_tool resolved to the real MCP tool and really executed it.
            self.assertEqual(client.calls, [("search", {"query": "sky net"})])
            tool_messages = [str(message.get("content", "")) for message in provider.final_messages if message.get("role") == "tool"]
            self.assertTrue(any("search result: sky is blue" in content for content in tool_messages))
            calls = [
                json.loads(row[0])
                for row in store.connection.execute("SELECT payload FROM event_log WHERE kind='tool_call' ORDER BY sequence")
            ]
            self.assertEqual([call["tool_name"] for call in calls], ["describe_tool", "search"])
            self.assertEqual(calls[1]["arguments"], {"query": "sky net"})
            resolved = [
                json.loads(row[0])
                for row in store.connection.execute("SELECT payload FROM event_log WHERE kind='meta_call_resolved'")
            ]
            self.assertEqual([event["tool_name"] for event in resolved], ["search"])
            store.close()

    def test_react_recovers_from_a_server_name_and_nested_invoke(self) -> None:
        from skynet.core.mcp import MCPTool
        from skynet.core.tool_catalog import DescribeTool, InvokeTool

        class FakeMCPClient:
            server_name = "ddg"

            def __init__(self) -> None:
                self.calls: list[tuple[str, dict[str, object]]] = []

            def call_tool(self, remote_name: str, arguments: dict[str, object], idempotency_key: str) -> str:
                del idempotency_key
                self.calls.append((remote_name, dict(arguments)))
                return "recovered " + str(arguments.get("query"))

        client = FakeMCPClient()
        registry: dict[str, object] = {
            "search": MCPTool(
                client=cast(Any, client),
                remote_name="search",
                name="search",
                description="Search the open web",
                input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            )
        }
        registry["describe_tool"] = DescribeTool(registry)
        registry["invoke_tool"] = InvokeTool(registry)

        class NavigationProvider:
            def __init__(self) -> None:
                self.calls = 0
                self.messages_seen: list[dict[str, object]] = []

            def complete(self, messages, *, max_tokens, tools=()):
                del max_tokens, tools
                self.calls += 1
                if self.calls == 1:
                    # The exact live failure (2026-12-24): describe the server, not the tool.
                    return ModelTurn(
                        tool_calls=[ToolCall("describe_tool", {"name": "ddg"})],
                        completion_tokens=1,
                        usage_tokens=1,
                    )
                if self.calls == 2:
                    # And call the server name instead of its exact tool name.
                    return ModelTurn(
                        tool_calls=[ToolCall("invoke_tool", {"name": "ddg", "arguments": {"query": "wrong"}})],
                        completion_tokens=1,
                        usage_tokens=1,
                    )
                if self.calls == 3:
                    # The other live failure: invoke_tool nested inside itself.
                    return ModelTurn(
                        tool_calls=[
                            ToolCall(
                                "invoke_tool",
                                {
                                    "name": "invoke_tool",
                                    "arguments": {"name": "search", "arguments": {"query": "right"}},
                                },
                            )
                        ],
                        completion_tokens=1,
                        usage_tokens=1,
                    )
                self.messages_seen = list(messages)
                return ModelTurn(text=FINISH_OK, completion_tokens=1, usage_tokens=1)

        with tempfile.TemporaryDirectory() as directory:
            provider = NavigationProvider()
            store = StateStore(Path(directory) / "state.sqlite3")
            runner = ReActRunner(provider, store, cast(Any, registry), ReActConfig(provider_retries=0))
            result = runner.run(StartEnvelope("test", intention={"title": "Fix the tracker"}), "system")
            self.assertEqual(result.status, RunStatus.COMPLETED)
            # The server-name call never reached the MCP tool; the nested call was unwrapped and ran.
            self.assertEqual(client.calls, [("search", {"query": "right"})])
            tool_contents = [str(message.get("content", "")) for message in provider.messages_seen if message.get("role") == "tool"]
            self.assertGreaterEqual(
                sum("MCP server name, not a tool" in content for content in tool_contents),
                2,
                "both describe_tool and invoke_tool must explain the server-name mistake",
            )
            self.assertTrue(any("name='search'" in content for content in tool_contents))
            self.assertTrue(any("recovered right" in content for content in tool_contents))
            calls = [
                json.loads(row[0])
                for row in store.connection.execute("SELECT payload FROM event_log WHERE kind='tool_call' ORDER BY sequence")
            ]
            self.assertEqual([call["tool_name"] for call in calls], ["describe_tool", "invoke_tool", "search"])
            resolved = [
                json.loads(row[0])
                for row in store.connection.execute("SELECT payload FROM event_log WHERE kind='meta_call_resolved'")
            ]
            self.assertEqual([event["tool_name"] for event in resolved], ["search"])
            self.assertTrue(resolved[0].get("unwrapped_nested_calls"))
            store.close()




    def test_react_exhausts_step_budget_durably(self) -> None:
        class LoopingProvider:
            def complete(self, messages, *, max_tokens, tools=()):
                return ModelTurn(tool_calls=[ToolCall("fixture_tool", {})], completion_tokens=1, usage_tokens=1)

        with tempfile.TemporaryDirectory() as directory:
            from skynet.core.models import Budget
            store = StateStore(Path(directory) / "state.sqlite3")
            runner = ReActRunner(LoopingProvider(), store, {"fixture_tool": FixtureTool()}, ReActConfig())
            result = runner.run(StartEnvelope("test", budget=Budget(steps=2)), "system")
            self.assertEqual(result.status, RunStatus.NEEDS_RECOVERY)
            self.assertEqual(result.failure, "step budget")
            self.assertEqual(result.steps, 2)
            store.close()






    def test_prose_finish_report_is_recoverable_not_completed(self) -> None:
        class ProseProvider:
            def complete(self, messages, *, max_tokens, tools=()):
                return ModelTurn(text="I have finished thinking about it.", usage_tokens=1)

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            result = ReActRunner(ProseProvider(), store, {}, ReActConfig(provider_retries=0)).run(StartEnvelope("test"), "system")
            self.assertEqual(result.status, RunStatus.NEEDS_RECOVERY)
            self.assertIn("Finish Report invalid", result.report)
            self.assertEqual(store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='finish_invalid'").fetchone()[0], 1)
            skipped = json.loads(store.connection.execute("SELECT payload FROM event_log WHERE kind='finish_repair_skipped'").fetchone()[0])
            self.assertEqual(skipped["reason"], "no tool calls in the episode")
            store.close()



_DEFERRED_RESTART_SENTENCE = "Self-improvement promoted; restart deferred until memory and checkpoint complete."


class _DeferredRestartTool:
    """The promotion tool, reporting the control action the branch reacts to."""

    name = "propose_self_improvement"
    schema = {"type": "function", "function": {"name": name, "description": "propose", "parameters": {"type": "object", "additionalProperties": False}}}  # noqa: RUF012 - Tool protocol reads schema as an instance property

    def execute(self, arguments, *, idempotency_key):
        return {"ok": True, "control_action": {"type": "restart_after_checkpoint", "proposal_id": "p", "commit": "abc1234"}}


def _deferred_restart_result(closing, *, tools=None, dispatch=None):
    """Drive one episode to the deferred-restart branch with a chosen closing turn."""

    chosen_tools = tools or {"propose_self_improvement": _DeferredRestartTool()}

    class Provider:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, messages, *, max_tokens, tools=()):
            self.calls += 1
            if self.calls == 1:
                first = ToolCall("fixture_tool", {}) if tools else ToolCall("propose_self_improvement", {})
                return ModelTurn(tool_calls=[first], usage_tokens=1)
            if self.calls == 2 and tools:
                return ModelTurn(tool_calls=[ToolCall("propose_self_improvement", {})], usage_tokens=1)
            return ModelTurn(text=closing, usage_tokens=0)

    class Session:
        def __enter__(self):
            self.directory = tempfile.TemporaryDirectory()
            self.store = StateStore(Path(self.directory.name) / "state.sqlite3")
            runner = ReActRunner(Provider(), self.store, chosen_tools, ReActConfig(provider_retries=0))
            if dispatch is None:
                self.result = runner.run(StartEnvelope("test"), "system")
            else:
                with dispatch():
                    self.result = runner.run(StartEnvelope("test"), "system")
            return self.result, self.store

        def __exit__(self, *_exc):
            self.store.close()
            self.directory.cleanup()
            return False

    return Session()


class FinishCitationClampTests(unittest.TestCase):
    """A citation overrun must clamp, not cost the episode its verified work.

    The live cost of the opposite behaviour is still on the ledger: runs
    b01c5fdb (33 steps) and 9b944e12 (60 steps) closed needs_recovery with
    reports that were the bare strings "Finish Report invalid:
    response.citations[0] is too long" and "response.summary is too long", and
    no evidence list. Both predate the clamp (skynet/react.py:655 calls
    clamp_to_schema before validate_shape); since it landed, 28 finish_clamped
    rows have been recorded and no length rejection. The only runner-level
    test of that boundary pinned the summary path, so the citation half and
    the clamp-versus-structure boundary were unpinned -- which is how the
    defect closed without a regression test.
    """

    class _CitationProvider:
        def __init__(self, payload: str) -> None:
            self.payload = payload
            self.calls = 0

        def complete(self, messages, *, max_tokens, tools=()):
            self.calls += 1
            if self.calls == 1:
                return ModelTurn(tool_calls=[ToolCall("fixture_tool", {})], usage_tokens=1)
            return ModelTurn(text=self.payload, usage_tokens=1)

    @staticmethod
    def _report_with_citations(citations: list[object]) -> str:
        return json.dumps({
            "status": "COMPLETED",
            "summary": "work verified",
            "evidence": ["fixture tool result"],
            "actions": [],
            "changes": [],
            "tests": [],
            "blocker": "",
            "next_hypothesis": "",
            "citations": citations,
        })

    def _run(self, payload: str) -> tuple[AgentRunResult, list[dict[str, object]], list[dict[str, object]]]:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            result = ReActRunner(self._CitationProvider(payload), store, {"fixture_tool": FixtureTool()}, ReActConfig(provider_retries=0)).run(StartEnvelope("test"), "system")
            clamped = [json.loads(row[0]) for row in store.connection.execute("SELECT payload FROM event_log WHERE kind='finish_clamped'").fetchall()]
            invalid = [json.loads(row[0]) for row in store.connection.execute("SELECT payload FROM event_log WHERE kind='finish_invalid'").fetchall()]
            store.close()
            return result, clamped, invalid






    def test_unreadable_finish_carries_the_executed_evidence_instead_of_discarding_it(self) -> None:
        """A degraded provider must not erase an episode's executed work.

        Measured on the live ledger: three runs (9b944e12, 8869a882,
        b01c5fdb) finished needs_recovery with ``failure=''`` and a report that
        was the bare parser error "Finish Report invalid: structured model
        response contains no acceptable JSON value", after 96, 28 and 49
        successful tool results respectively. The refusal to read prose as
        COMPLETED is deliberate and stays; what is removed is the erasure of the
        execution record. The status remains NEEDS_RECOVERY.
        """

        class EmptyAfterTool:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages, *, max_tokens, tools=()):
                self.calls += 1
                if self.calls == 1:
                    return ModelTurn(tool_calls=[ToolCall("fixture_tool", {})], usage_tokens=1)
                # Degraded provider: the closing turn AND the repair turn are empty.
                return ModelTurn(text="", usage_tokens=0)

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            result = ReActRunner(EmptyAfterTool(), store, {"fixture_tool": FixtureTool()}, ReActConfig(provider_retries=0)).run(StartEnvelope("test"), "system")
            # The status is unchanged: an unreadable report is still not a verified completion.
            self.assertEqual(result.status, RunStatus.NEEDS_RECOVERY)
            # ...but the evidence the episode produced survives in the report.
            carried = json.loads(result.report)
            self.assertEqual(carried["status"], "NEEDS_RECOVERY")
            self.assertIn("executed tool: fixture_tool", carried["evidence"])
            self.assertTrue(carried["blocker"])
            event = store.connection.execute("SELECT payload FROM event_log WHERE kind='finish_evidence_carried'").fetchone()
            self.assertIsNotNone(event)
            self.assertEqual(json.loads(event[0])["tools"], ["fixture_tool"])
            store.close()




    def test_an_unreadable_finish_is_re_asked_three_times_then_carried(self) -> None:
        class AlwaysToolCall:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages, *, max_tokens, tools=()):
                self.calls += 1
                return ModelTurn(tool_calls=[ToolCall("fixture_tool", {"step": 1})], usage_tokens=1)

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            provider = AlwaysToolCall()
            result = ReActRunner(provider, store, {"fixture_tool": FixtureTool()}, ReActConfig(provider_retries=0)).run(StartEnvelope("test"), "system")
            self.assertEqual(result.status, RunStatus.NEEDS_RECOVERY)
            # Three re-asks, each durably recorded, then the evidence is carried.
            self.assertEqual(store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='finish_repair_failed'").fetchone()[0], 3)
            carried = json.loads(result.report)
            self.assertEqual(carried["status"], "NEEDS_RECOVERY")
            self.assertIn("executed tool: fixture_tool", carried["evidence"])
            # 4 pre-finish steps that trip the doom loop, 1 forced finish turn,
            # and 3 re-asks: the cap is visible in the call count.
            self.assertEqual(provider.calls, 8)
            store.close()





    def test_the_time_budget_exit_no_longer_drops_an_executed_tool_result(self) -> None:
        """Pin for the time-budget-before-a-queued-tool exit."""

        class OneToolThenSlow:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages, *, max_tokens, tools=()):
                self.calls += 1
                if self.calls == 1:
                    return ModelTurn(tool_calls=[ToolCall("fixture_tool", {})], usage_tokens=1)
                time.sleep(0.05)
                return ModelTurn(tool_calls=[ToolCall("fixture_tool", {})], usage_tokens=1)

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            result = ReActRunner(OneToolThenSlow(), store, {"fixture_tool": FixtureTool()}, ReActConfig(timeout_seconds=0.02, provider_retries=0)).run(StartEnvelope("test"), "system")
            self.assertEqual(result.failure, "time budget")
            self.assertEqual(store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='finish_evidence_carried'").fetchone()[0], 1)
            self.assertIn("executed tool: fixture_tool", json.loads(result.report)["evidence"])
            store.close()



    def test_a_new_owner_message_is_injected_exactly_once_mid_episode(self) -> None:
        # A message that arrives while a tool runs must reach the model at the
        # next step boundary, and must not be resurfaced on later boundaries.
        class ArrivingMessageTool:
            name = "fixture_tool"
            schema = {"type": "function", "function": {"name": name, "description": "test fixture", "parameters": {"type": "object", "additionalProperties": False}}}  # noqa: RUF012 - Tool protocol reads schema as an instance property

            def __init__(self, store: StateStore) -> None:
                self.store = store
                self.added = False

            def execute(self, arguments: dict[str, object], *, idempotency_key: str) -> dict[str, object]:
                if not self.added:
                    self.added = True
                    self.store.add_inbox_event("evt-mid", "user_message", {"text": "hello from the owner"})
                return {"ok": True}

        class CapturingProvider:
            def __init__(self) -> None:
                self.calls = 0
                self.snapshots: list[list[dict[str, object]]] = []

            def complete(self, messages, *, max_tokens, tools=()):
                self.calls += 1
                self.snapshots.append([dict(message) for message in messages])
                if self.calls <= 2:
                    return ModelTurn(tool_calls=[ToolCall("fixture_tool", {})], usage_tokens=1)
                return ModelTurn(text=FINISH_OK, usage_tokens=1)

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            provider = CapturingProvider()
            runner = ReActRunner(provider, store, {"fixture_tool": ArrivingMessageTool(store)}, ReActConfig(provider_retries=0))
            runner.run(StartEnvelope("timer", run_id="run-inject"), "system")
            marker = "hello from the owner"
            # The message arrives during the first tool call, so it is first seen
            # at the boundary before the second model turn.
            first = [m for m in provider.snapshots[1] if marker in str(m.get("content", ""))]
            self.assertEqual(len(first), 1, "the message must be injected at the next step boundary")
            self.assertIn("live input", str(first[0].get("content", "")))
            # The third turn must still carry exactly one copy, never a resurface.
            later = [m for m in provider.snapshots[2] if marker in str(m.get("content", ""))]
            self.assertEqual(len(later), 1, "the same message must not be resurfaced on a later step")
            # Exactly one delivery ledger entry, and the message stays pending:
            # injection is not acknowledgement.
            events = store.connection.execute("SELECT payload FROM event_log WHERE kind='inbox_delivered_in_run'").fetchall()
            delivered = [json.loads(row[0]) for row in events if "evt-mid" in json.loads(row[0]).get("event_ids", [])]
            self.assertEqual(len(delivered), 1)
            pending = open_owner_messages(store.connection)
            self.assertEqual([row["id"] for row in pending], ["evt-mid"])
            store.close()



class _ProgressProvider:
    """Tool turns with a fixed model time, then a readable Finish Report."""

    def __init__(self, per_turn: float, tool_turns: int, finish_seconds: float = 0.0) -> None:
        self.per_turn = per_turn
        self.tool_turns = tool_turns
        self.finish_seconds = finish_seconds
        self.calls = 0

    def complete(self, messages, *, max_tokens, tools=()):
        self.calls += 1
        # The main loop always offers tool schemas; the Finish turn and the
        # Memory Loop do not. That is what distinguishes a tool turn here.
        if tools and self.calls <= self.tool_turns:
            # Vary the arguments so repeated tool turns are not collapsed by the
            # identical-response doom-loop guard.
            return ModelTurn(tool_calls=[ToolCall("fixture_tool", {"i": self.calls})], usage_tokens=1, model_seconds=self.per_turn)
        return ModelTurn(text=FINISH_OK, usage_tokens=1, model_seconds=self.finish_seconds)


class RunProgressTests(unittest.TestCase):
    """Mid-run owner notes: bounded, once per interval, never from Finish."""

    def _runner(
        self,
        directory: str,
        provider,
        *,
        interval: float = 3600.0,
        callback=None,
    ) -> tuple[StateStore, ReActRunner]:
        store = StateStore(Path(directory) / "state.sqlite3")
        runner = ReActRunner(
            provider,
            store,
            {"fixture_tool": FixtureTool()},
            ReActConfig(
                run_progress_seconds=interval,
                timeout_seconds=7200.0,
                provider_retries=0,
                # These tests are about owner progress notes, not the progress
                # guard; the fixture tool returns an identical trivial result.
                max_stagnant_steps=0,
            ),
            on_progress=callback,
        )
        return store, runner

    @staticmethod
    def _budget() -> Budget:
        return Budget(steps=100, tokens=200_000, seconds=7200.0, output_tokens=8192)







class _RegisteringTool:
    name = "pg_tool"
    capability_kind = "write"
    timeout_seconds = 1.0

    def __init__(self, pgid: int | None = None, exc: BaseException | None = None) -> None:
        self.pgid = pgid
        self.exc = exc

    @property
    def schema(self) -> dict[str, object]:
        return {"type": "function", "function": {"name": self.name, "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}

    def execute(self, arguments: dict[str, object], *, idempotency_key: str) -> dict[str, object]:
        if self.pgid is not None:
            react.register_process_group(self.pgid)
        if self.exc is not None:
            raise self.exc
        return {"ok": True}


class _BashLikeTool:
    name = "bash"
    capability_kind = "write"
    timeout_seconds = 1.0

    def __init__(self, cwd: Path, command: str) -> None:
        self.cwd = cwd
        self.command = command

    @property
    def schema(self) -> dict[str, object]:
        return {"type": "function", "function": {"name": self.name, "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}

    def execute(self, arguments: dict[str, object], *, idempotency_key: str) -> dict[str, object]:
        completed = subprocess.run(["/bin/bash", "-lc", self.command], cwd=str(self.cwd), capture_output=True, text=True, check=False)
        return {"ok": completed.returncode == 0, "stdout": completed.stdout, "stderr": completed.stderr}


class _ToolThenFinishProvider:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages, *, max_tokens, tools=()):
        self.calls += 1
        if self.calls == 1:
            return ModelTurn(tool_calls=[ToolCall("bash", {})], usage_tokens=1)
        return ModelTurn(text=FINISH_OK, usage_tokens=1)


class ProcessGroupTests(unittest.TestCase):
    def _runner(self, directory: str) -> ReActRunner:
        return ReActRunner(MagicMock(), StateStore(Path(directory) / "state.sqlite3"), {}, ReActConfig())

    @staticmethod
    def _wait_dead(process: subprocess.Popen[bytes], timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)

    def test_registered_group_is_killed_when_a_baseexception_escapes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runner = self._runner(directory)
            process = subprocess.Popen(["sleep", "60"], start_new_session=True)
            try:
                with self.assertRaises(WatchdogTimeout):
                    runner._execute_tool_with_retry(_RegisteringTool(os.getpgid(process.pid), WatchdogTimeout()), {}, "key", "run", 0)
                self._wait_dead(process)
                self.assertIsNotNone(process.poll(), "registered process group was not killed")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                runner.store.close()






class _ScriptedBashTool:
    name = "bash"
    capability_kind = "write"
    timeout_seconds = 1.0

    def __init__(self, cwd: Path, commands: list[str]) -> None:
        self.cwd = cwd
        self.commands = commands
        self.calls = 0

    @property
    def schema(self) -> dict[str, object]:
        return {"type": "function", "function": {"name": self.name, "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}

    def execute(self, arguments: dict[str, object], *, idempotency_key: str) -> dict[str, object]:
        self.calls += 1
        command = self.commands[min(self.calls - 1, len(self.commands) - 1)]
        completed = subprocess.run(["/bin/bash", "-lc", command], cwd=str(self.cwd), capture_output=True, text=True, check=False)
        return {"ok": completed.returncode == 0, "stdout": completed.stdout, "stderr": completed.stderr}


class _SteppedBashProvider:
    """Requests one bash step per call, with a distinct argument so the
    exact-response guard cannot fire; finishes after ``finish_after`` steps."""

    def __init__(self, finish_after: int) -> None:
        self.calls = 0
        self.finish_after = finish_after

    def complete(self, messages, *, max_tokens, tools=()):
        self.calls += 1
        if self.calls <= self.finish_after:
            return ModelTurn(tool_calls=[ToolCall("bash", {"n": self.calls})], usage_tokens=1)
        return ModelTurn(text=FINISH_OK, usage_tokens=1)


class WorktreeWarningTests(unittest.TestCase):
    def _run_bash(self, root: Path, command: str) -> tuple[StateStore, ReActRunner]:
        store = StateStore(root / "state" / "state.sqlite3")
        runner = ReActRunner(
            _ToolThenFinishProvider(),
            store,
            {"bash": _BashLikeTool(root, command)},
            ReActConfig(),
            worktree_root=root,
        )
        runner.run(StartEnvelope("test"), "system")
        return store, runner

    def _tool_result(self, store: StateStore) -> dict[str, object]:
        row = store.connection.execute("SELECT payload FROM event_log WHERE kind='tool_result'").fetchone()
        self.assertIsNotNone(row)
        return json.loads(row[0])["result"]




    def test_repeated_dirty_streak_trips_the_guard_and_closes_the_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git_repo(root)
            (root / "tracked.txt").write_text("clean\n", encoding="utf-8")
            commit_all(root, "seed")
            store = StateStore(root / "state" / "state.sqlite3")
            provider = _SteppedBashProvider(finish_after=2)
            runner = ReActRunner(
                provider,
                store,
                {"bash": _ScriptedBashTool(root, ["printf 'a\\n' > tracked.txt"])},
                ReActConfig(max_dirty_streak=2, max_repeated_responses=99, max_steps=20),
                worktree_root=root,
            )
            try:
                runner.run(StartEnvelope("test"), "system")
                guard = store.connection.execute("SELECT payload FROM event_log WHERE kind='worktree_dirty_guard'").fetchone()
                self.assertIsNotNone(guard, "the streak guard must close a tree it cannot clean")
                self.assertGreaterEqual(json.loads(guard[0])["streak"], 2)
                dirty = store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='worktree_dirty_after_bash'").fetchone()[0]
                self.assertEqual(dirty, 2, "the episode must stop at the threshold, not keep editing")
                self.assertLessEqual(provider.calls, 4)
            finally:
                store.close()

