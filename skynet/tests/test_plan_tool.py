"""RecordPlanTool and the plan-before-mutation helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from skynet.core.plan_tool import (
    PLAN_EVENT_KIND,
    RecordPlanTool,
    is_mutation_call,
    latest_recorded_plan,
    plan_preceded_first_mutation,
)
from skynet.core.store import StateStore


class PlanToolTests(unittest.TestCase):

    def test_record_plan_bounds_steps_truncates_and_validates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                tool = RecordPlanTool(store)
                self.assertEqual(tool.execute({"plan": "  "}, idempotency_key="r:1:c"), {"ok": False, "error": "plan must not be empty"})
                self.assertEqual(tool.execute({"plan": "x"}, idempotency_key="plain-key")["error"], "no active run to record a plan for")
                long_plan = "p" * (RecordPlanTool.MAX_PLAN_CHARS + 10)
                long_step = "s" * (RecordPlanTool.MAX_STEP_CHARS + 5)
                result = tool.execute(
                    {"plan": long_plan, "steps": ["first", " ", long_step, *["extra"] * 10]},
                    idempotency_key="run-1:2:call",
                )
                self.assertTrue(result["ok"], result)
                self.assertTrue(result["truncated"])
                self.assertEqual(result["plan_chars"], RecordPlanTool.MAX_PLAN_CHARS)
                self.assertEqual(result["steps"], 7)
                row = store.connection.execute(
                    "SELECT run_id, payload FROM event_log WHERE kind=? ORDER BY sequence DESC LIMIT 1", (PLAN_EVENT_KIND,)
                ).fetchone()
                self.assertEqual(row["run_id"], "run-1")
                self.assertIn('"step_index": 2', row["payload"])
                store.connection.execute("UPDATE agent_state SET active_run_id='active-fallback'")
                fallback = tool.execute({"plan": "short"}, idempotency_key="not-a-three-part-key")
                self.assertTrue(fallback["ok"], fallback)
                latest = latest_recorded_plan(store, "active-fallback")
                self.assertIsNotNone(latest)
                assert latest is not None
                self.assertEqual(latest["plan"], "short")
            finally:
                store.close()

    def test_mutation_call_and_plan_order(self) -> None:
        self.assertFalse(is_mutation_call("nope"))
        self.assertFalse(is_mutation_call({"tool_name": "bash"}))
        self.assertTrue(is_mutation_call({"tool_name": "propose_self_improvement"}))
        self.assertTrue(is_mutation_call({"tool_name": "memory", "arguments": {"action": "remember"}}))
        self.assertFalse(is_mutation_call({"tool_name": "memory", "arguments": {"action": "search"}}))
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                self.assertIsNone(plan_preceded_first_mutation(store, "run-empty"))
                self.assertIsNone(latest_recorded_plan(store, "run-empty"))
                store.append_event("tool_call", {"tool_name": "bash"}, run_id="run-noplan")
                self.assertFalse(plan_preceded_first_mutation(store, "run-noplan"))
                store.append_event(PLAN_EVENT_KIND, {"plan": "do it", "steps": []}, run_id="run-planned")
                store.append_event("tool_call", {"tool_name": "propose_self_improvement"}, run_id="run-planned")
                self.assertTrue(plan_preceded_first_mutation(store, "run-planned"))
                self.assertEqual(latest_recorded_plan(store, "run-planned"), {"plan": "do it", "steps": []})
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
