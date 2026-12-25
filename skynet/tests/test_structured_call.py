"""Contracts for the shared parse-then-re-ask loop and the planner's use of it."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from skynet.core.autonomous_planner import AutonomousPlanner
from skynet.core.model_contracts import MAX_MODEL_REASKS
from skynet.core.models import ModelTurn, ToolCall
from skynet.core.store import StateStore
from skynet.core.structured_call import ReaskOutcome, structured_call
from skynet.providers.provider import Message


class StructuredCallTests(unittest.TestCase):
    def test_first_parseable_turn_wins_with_one_attempt(self) -> None:
        sent: list[list[dict[str, Any]]] = []
        outcome = structured_call(
            phase="test",
            send=lambda messages, _correction, _attempt: (sent.append(list(messages)), ModelTurn(text="ok"))[1],
            parse=lambda turn: turn.text,
            messages=[{"role": "user", "content": "go"}],
        )
        self.assertEqual(outcome, ReaskOutcome(value="ok", error=None, attempts=1, last_turn=outcome.last_turn))
        self.assertEqual(len(sent), 1)
        self.assertTrue(outcome.last_turn is not None and outcome.last_turn.text == "ok")

    def test_parse_failures_are_re_asked_with_the_conversation_then_the_correction(self) -> None:
        replies = iter(["prose", "still prose", "ok"])
        reasks: list[tuple[int, str]] = []
        sent_lengths: list[int] = []

        def send(messages: list[dict[str, Any]], correction: bool, attempt: int) -> ModelTurn:
            sent_lengths.append(len(messages))
            self.assertEqual(correction, attempt > 1, "correction_round is true exactly for re-ask calls")
            return ModelTurn(text=next(replies))

        def parse(turn: ModelTurn) -> str:
            if turn.text != "ok":
                raise ValueError(f"unusable: {turn.text}")
            return turn.text

        outcome = structured_call(
            phase="test",
            send=send,
            parse=parse,
            messages=[{"role": "user", "content": "go"}],
            on_reask=lambda attempt, _turn, exc, _instruction: reasks.append((attempt, str(exc))),
        )
        self.assertEqual(outcome.value, "ok")
        self.assertEqual(outcome.attempts, 3)
        self.assertEqual([attempt for attempt, _ in reasks], [1, 2])
        self.assertEqual(sent_lengths, [1, 3, 5], "each re-ask appends assistant + corrective user message")

    def test_exhausted_budget_returns_the_last_parse_error(self) -> None:
        failures: list[int] = []

        def send(_messages: list[dict[str, Any]], _correction: bool, attempt: int) -> ModelTurn:
            return ModelTurn(text=f"bad-{attempt}")

        outcome = structured_call(
            phase="test",
            send=send,
            parse=lambda turn: json.loads(turn.text),
            messages=[],
            on_failure=lambda attempt, _turn, _exc: failures.append(attempt),
        )
        self.assertIsNone(outcome.value)
        self.assertEqual(outcome.attempts, MAX_MODEL_REASKS + 1)
        self.assertIsInstance(outcome.error, ValueError)
        self.assertEqual(failures, [MAX_MODEL_REASKS + 1])

    def test_an_expired_deadline_stops_before_the_re_ask(self) -> None:
        calls = 0

        def send(_messages: list[dict[str, Any]], _correction: bool, _attempt: int) -> ModelTurn:
            nonlocal calls
            calls += 1
            return ModelTurn(text="bad")

        outcome = structured_call(
            phase="test",
            send=send,
            parse=lambda turn: json.loads(turn.text),
            messages=[],
            deadline=0.0,
        )
        self.assertIsNone(outcome.value)
        self.assertEqual(calls, 1)

    def test_before_parse_folds_a_reconnaissance_turn_into_the_same_attempt(self) -> None:
        advanced = False

        def send(_messages: list[dict[str, Any]], correction: bool, _attempt: int) -> ModelTurn:
            self.assertFalse(correction)
            return ModelTurn(text="", tool_calls=[ToolCall("fake", {})])

        def before_parse(messages: list[dict[str, Any]], turn: ModelTurn) -> tuple[list[dict[str, Any]], ModelTurn] | None:
            nonlocal advanced
            if advanced or not turn.tool_calls:
                return None
            advanced = True
            return [*messages, {"role": "tool", "content": "result"}], ModelTurn(text="ok")

        outcome = structured_call(
            phase="test",
            send=send,
            parse=lambda turn: turn.text,
            messages=[{"role": "user", "content": "go"}],
            before_parse=before_parse,
        )
        self.assertEqual(outcome.value, "ok")
        self.assertEqual(outcome.attempts, 1)


class _ScriptedPlannerProvider:
    def __init__(self, turns: list[Any]) -> None:
        self.turns = list(turns)
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages: Sequence[Message], *, max_tokens: int, tools: Sequence[Any] = ()) -> ModelTurn:
        self.calls.append({"messages": list(messages), "tools": list(tools)})
        item = self.turns.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeReadTool:
    name = "read"
    schema: ClassVar[dict[str, Any]] = {"type": "function", "function": {"name": "read", "description": "read", "parameters": {"type": "object"}}}
    capability_kind = "read"

    def execute(self, arguments: dict[str, Any], *, idempotency_key: str) -> dict[str, Any]:
        return {"ok": True, "output": f"content of {arguments.get('path')}"}


class PlannerStructuredCallTests(unittest.TestCase):
    def _planner(self, provider: _ScriptedPlannerProvider, store: StateStore, **kwargs: Any) -> AutonomousPlanner:
        return AutonomousPlanner(provider, store, timeout_seconds=5.0, **kwargs)

    def _generate(self, planner: AutonomousPlanner, **kwargs: Any) -> list[dict[str, Any]]:
        return planner.generate(
            generation=1,
            goals=[{"goal_id": "g1", "title": "goal", "status": "active"}],
            tasks=[],
            memories=[],
            previous={},
            trigger="test",
            **kwargs,
        )

    def test_a_prose_reply_is_re_asked_and_the_repaired_reply_is_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                provider = _ScriptedPlannerProvider([
                    ModelTurn(text="I think we should...", finish_reason="stop", usage_tokens=11),
                    ModelTurn(text='{"proposals": []}', finish_reason="stop", usage_tokens=12),
                ])
                planner = self._planner(provider, store)
                result = self._generate(planner)
                self.assertEqual(result, [])
                self.assertEqual(planner.last_status, "no_proposals")
                self.assertEqual(len(provider.calls), 2)
                events = [row[0] for row in store.connection.execute("SELECT kind FROM event_log ORDER BY sequence")]
                self.assertIn("planner_retry", events)
                attempt = store.connection.execute("SELECT status, failure FROM planner_attempts").fetchone()
                self.assertEqual(tuple(attempt), ("no_proposals", "repaired_after_retry"))
            finally:
                store.close()

    def test_exhausted_re_asks_fail_invalid_response_after_max_model_reasks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                provider = _ScriptedPlannerProvider([
                    ModelTurn(text="not json", finish_reason="stop", usage_tokens=1)
                    for _ in range(MAX_MODEL_REASKS + 1)
                ])
                planner = self._planner(provider, store)
                result = self._generate(planner)
                self.assertEqual(result, [])
                self.assertEqual(planner.last_status, "invalid_response")
                self.assertEqual(len(provider.calls), MAX_MODEL_REASKS + 1)
            finally:
                store.close()

    def test_reconnaissance_tools_run_before_parsing_and_use_the_same_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                provider = _ScriptedPlannerProvider([
                    ModelTurn(text="", tool_calls=[ToolCall("read", {"path": "notes.txt"})], usage_tokens=5),
                    ModelTurn(text='{"proposals": []}', finish_reason="stop", usage_tokens=6),
                ])
                planner = self._planner(provider, store)
                tools = {"read": _FakeReadTool()}
                result = self._generate(planner, tools=tools)
                self.assertEqual(result, [])
                self.assertEqual(planner.last_status, "no_proposals")
                self.assertEqual(len(provider.calls), 2)
                self.assertTrue(provider.calls[0]["tools"], "the first call offers the plan tool schemas")
                self.assertIn("content of notes.txt", json.dumps(provider.calls[1]["messages"], ensure_ascii=False))
            finally:
                store.close()

    def test_provider_failure_is_reported_as_provider_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                provider = _ScriptedPlannerProvider([RuntimeError("connection refused")])
                planner = self._planner(provider, store)
                self.assertEqual(self._generate(planner), [])
                self.assertEqual(planner.last_status, "provider_error")
            finally:
                store.close()

    def test_over_budget_re_ask_aborts_the_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                provider = _ScriptedPlannerProvider([
                    ModelTurn(text="not json", finish_reason="stop", usage_tokens=500),
                    ModelTurn(text='{"proposals": []}', finish_reason="stop", usage_tokens=1),
                ])
                planner = self._planner(provider, store)
                planner.max_pass_tokens = 100
                self.assertEqual(self._generate(planner), [])
                self.assertEqual(planner.last_status, "plan_budget_mid_pass_exceeded")
                self.assertEqual(len(provider.calls), 1, "the re-ask must not be sent past the booked token allowance")
            finally:
                store.close()

    def test_over_budget_tool_round_does_not_discard_the_reply_already_received(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                provider = _ScriptedPlannerProvider([
                    ModelTurn(text="", tool_calls=[ToolCall("read", {"path": "notes.txt"})], usage_tokens=50),
                    ModelTurn(text='{"proposals": []}', finish_reason="stop", usage_tokens=60),
                ])
                planner = self._planner(provider, store)
                planner.max_pass_tokens = 100
                result = self._generate(planner, tools={"read": _FakeReadTool()})
                self.assertEqual(result, [])
                self.assertEqual(planner.last_status, "no_proposals")
                self.assertEqual(len(provider.calls), 2, "the reply already paid for must be parsed, not thrown away")
            finally:
                store.close()

    def test_reconnaissance_over_budget_gets_one_final_no_tools_reask(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                provider = _ScriptedPlannerProvider([
                    ModelTurn(text="", tool_calls=[ToolCall("read", {"path": "a.txt"})], usage_tokens=50),
                    ModelTurn(text="I think the plan is...", finish_reason="stop", usage_tokens=60),
                    ModelTurn(text='{"proposals": []}', finish_reason="stop", usage_tokens=1),
                ])
                planner = self._planner(provider, store)
                planner.max_pass_tokens = 100
                self.assertEqual(self._generate(planner, tools={"read": _FakeReadTool()}), [])
                self.assertEqual(planner.last_status, "no_proposals")
                self.assertEqual(len(provider.calls), 3)
                self.assertEqual(provider.calls[2]["tools"], [], "the final correction re-ask carries no tools")
            finally:
                store.close()

    def test_over_budget_reconnaissance_is_bounded_by_rounds_not_aborted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                provider = _ScriptedPlannerProvider([
                    ModelTurn(text="", tool_calls=[ToolCall("read", {"path": "a.txt"})], usage_tokens=50),
                    ModelTurn(text="", tool_calls=[ToolCall("read", {"path": "b.txt"})], usage_tokens=60),
                    ModelTurn(text='{"proposals": []}', finish_reason="stop", usage_tokens=1),
                ])
                planner = self._planner(provider, store)
                planner.max_pass_tokens = 100
                self.assertEqual(self._generate(planner, tools={"read": _FakeReadTool()}), [])
                self.assertEqual(planner.last_status, "no_proposals")
                self.assertEqual(len(provider.calls), 3, "reconnaissance rounds continue to their own bounded decision")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
