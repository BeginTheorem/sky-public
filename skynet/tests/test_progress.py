"""Progress ledger and stagnation guard tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from skynet.core.models import ModelTurn, StartEnvelope, ToolCall
from skynet.core.progress import ProgressLedger
from skynet.core.react import ReActConfig, ReActRunner
from skynet.core.store import StateStore
from skynet.tests.helpers import FixtureTool

FINISH_OK = json.dumps({
    "status": "COMPLETED",
    "summary": "closed after progress guard",
    "evidence": ["fixture tool"],
    "actions": [],
    "changes": [],
    "tests": [],
    "blocker": "",
    "next_hypothesis": "",
})


class ProgressLedgerTests(unittest.TestCase):

    def test_repeated_action_and_result_warn_then_stop(self) -> None:
        ledger = ProgressLedger(warning_steps=2, stop_steps=3)
        ledger.record("fixture_tool", {"n": 1}, {"ok": True})
        decisions = []
        for _ in range(3):
            receipt, decision = ledger.record("fixture_tool", {"n": 1}, {"ok": True})
            decisions.append((receipt.reason, decision))
        self.assertEqual(decisions[0], ("repeated_action_and_result", None))
        self.assertEqual(decisions[1], ("repeated_action_and_result", "warn"))
        self.assertEqual(decisions[2], ("repeated_action_and_result", "stop"))

    def test_failures_count_as_stagnation(self) -> None:
        ledger = ProgressLedger(warning_steps=1, stop_steps=2)
        _, first = ledger.record("bash", {"command": "bad 1"}, {"ok": False, "error": "nope"})
        _, second = ledger.record("bash", {"command": "bad 2"}, {"ok": False, "error": "nope"})
        self.assertEqual(first, "warn")
        self.assertEqual(second, "stop")
        self.assertEqual(ledger.stagnant_steps, 2)




class ProgressGuardIntegrationTests(unittest.TestCase):
    def test_runner_stops_a_loop_that_varies_text_but_repeats_the_same_call(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")

            class VaryingTextProvider:
                def __init__(self) -> None:
                    self.calls = 0

                def complete(self, messages, *, max_tokens, tools=()):
                    self.calls += 1
                    if not tools:
                        return ModelTurn(text=FINISH_OK, usage_tokens=1)
                    # Different prose defeats the exact-response fingerprint,
                    # but the tool action and its result are identical.
                    return ModelTurn(
                        text=f"thinking again, attempt {self.calls}",
                        tool_calls=[ToolCall("fixture_tool", {"n": 1})],
                        usage_tokens=1,
                    )

            provider = VaryingTextProvider()
            runner = ReActRunner(
                provider,
                store,
                {"fixture_tool": FixtureTool()},
                ReActConfig(
                    max_repeated_responses=100,
                    max_stagnant_steps=3,
                    stagnation_warning_steps=2,
                    max_steps=20,
                ),
            )
            result = runner.run(StartEnvelope("test"), "system")
            self.assertEqual(result.failure, "stagnation")
            self.assertLess(provider.calls, 20)
            kinds = [row[0] for row in store.connection.execute("SELECT kind FROM event_log")]
            self.assertIn("progress_stagnation_warning", kinds)
            self.assertIn("progress_guard", kinds)
            guard = json.loads(
                store.connection.execute("SELECT payload FROM event_log WHERE kind='progress_guard'").fetchone()[0]
            )
            self.assertEqual(guard["threshold"], 3)
            self.assertEqual(guard["stagnant_steps"], 3)
            store.close()

    def test_disabled_guard_does_not_stop_a_repeating_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")

            class Provider:
                def __init__(self) -> None:
                    self.calls = 0

                def complete(self, messages, *, max_tokens, tools=()):
                    self.calls += 1
                    if not tools:
                        return ModelTurn(text=FINISH_OK, usage_tokens=1)
                    return ModelTurn(text=f"attempt {self.calls}", tool_calls=[ToolCall("fixture_tool", {"n": 1})], usage_tokens=1)

            provider = Provider()
            runner = ReActRunner(
                provider,
                store,
                {"fixture_tool": FixtureTool()},
                ReActConfig(max_repeated_responses=100, max_stagnant_steps=0, max_steps=5),
            )
            result = runner.run(StartEnvelope("test"), "system")
            self.assertNotEqual(result.failure, "stagnation")
            events = [row[0] for row in store.connection.execute("SELECT kind FROM event_log")]
            self.assertNotIn("progress_guard", events)
            store.close()


if __name__ == "__main__":
    unittest.main()
