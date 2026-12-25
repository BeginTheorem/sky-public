"""The planner's TurnShapeRecorder wrapper must honour the deadline capability it delegates."""

from __future__ import annotations

import time
import unittest
from typing import Any, cast

from skynet.core.models import ModelTurn
from skynet.core.reactor import TurnShapeRecorder
from skynet.providers.bounded import call_with_deadline
from skynet.providers.provider import LLMProvider


class _DeadlineProvider:
    supports_call_deadline = True

    def __init__(self) -> None:
        self.deadlines: list[float | None] = []

    def complete(self, messages: Any, *, max_tokens: int, tools: Any = (), deadline: float | None = None) -> ModelTurn:
        del messages, max_tokens, tools
        self.deadlines.append(deadline)
        return ModelTurn(text="ok")


class _PlainProvider:
    def __init__(self) -> None:
        self.tools_seen: list[Any] = []

    def complete(self, messages: Any, *, max_tokens: int, tools: Any = ()) -> ModelTurn:
        del messages, max_tokens
        self.tools_seen.append(tools)
        return ModelTurn(text="ok")


class PlannerProviderSeamTest(unittest.TestCase):
    def test_deadline_provider_receives_deadline_through_wrapper(self) -> None:
        inner = _DeadlineProvider()
        recorder = TurnShapeRecorder(cast(LLMProvider, inner))
        deadline = time.monotonic() + 1.0
        kind, value = call_with_deadline(recorder, [], deadline=deadline, max_tokens=10)
        self.assertEqual(kind, "ok")
        self.assertIsInstance(value, ModelTurn)
        self.assertEqual(inner.deadlines, [deadline])
        self.assertEqual(recorder.calls, 1)
        assert recorder.last_shape is not None
        self.assertEqual(recorder.last_shape["text_chars"], 2)

    def test_plain_provider_gets_no_deadline_keyword(self) -> None:
        inner = _PlainProvider()
        recorder = TurnShapeRecorder(cast(LLMProvider, inner))
        kind, value = call_with_deadline(recorder, [], deadline=time.monotonic() + 1.0, max_tokens=10)
        self.assertEqual(kind, "ok")
        self.assertIsInstance(value, ModelTurn)
        self.assertEqual(inner.tools_seen, [()])


if __name__ == "__main__":
    unittest.main()
