"""Retrospective report: aggregation and owner-facing formatting."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from skynet.core import retrospective
from skynet.core.models import Budget
from skynet.core.reactor import Reactor, ReactorConfig
from skynet.tests.helpers import FakeProvider, FixtureTool


class RetrospectiveTests(unittest.TestCase):

    def test_report_aggregates_outcomes_failures_and_repeated_templates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reactor = Reactor(
                FakeProvider(),
                {"fixture_tool": FixtureTool()},
                ReactorConfig(state_path=root / "state.sqlite3", budget=Budget(steps=5, tokens=50_000, seconds=60.0, output_tokens=1000)),
            )
            try:
                reactor.tick("retro")
                store = reactor.store
                store.add_task("Repeated template", expected_new_fact="fact one")
                store.add_task("Repeated template", expected_new_fact="fact two")
                store.append_event("tool_result", {"call": {"tool_name": "read"}, "result": {"ok": False, "error": "file does not exist"}})
                report = retrospective.build_report(store, since_days=1.0, registry_path=root / "missing.json")
            finally:
                reactor.close()
        self.assertGreaterEqual(report["build_runs"]["total"], 1)
        self.assertEqual(report["build_runs"]["outcomes"].get("completed"), 1)
        self.assertTrue(report["task_templates"]["repeated"], report["task_templates"])
        self.assertTrue(report["tool_failures"], report["tool_failures"])
        self.assertEqual(report["tool_failures"][0]["tool"], "read")
        formatted = retrospective.format_report(report)
        self.assertIn("Ретроспектива", formatted)
        self.assertIn("Repeated template", formatted)

    def test_component_classification_and_failure_normalisation(self) -> None:
        self.assertEqual(retrospective.classify_component("all providers failed: HTTP 500"), "provider")
        self.assertEqual(retrospective.classify_component("unknown tool: x"), "tools")
        self.assertEqual(retrospective.classify_component("planner attempt invalid"), "planner")
        self.assertEqual(retrospective.classify_component("something else"), "other")
        normalised = retrospective.normalise_failure("error at line 42 in 'abc123def456': token 1234567890")
        self.assertNotIn("1234567890", normalised)
        self.assertNotIn("abc123def456", normalised)

    def test_empty_store_report_is_explicit(self) -> None:
        from skynet.core.store import StateStore

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                report = retrospective.build_report(store, since_days=7.0)
            finally:
                store.close()
        self.assertEqual(report["build_runs"]["total"], 0)
        self.assertIsNone(report["build_runs"]["outcomes"].get("completed"))
        text = retrospective.format_report(report)
        self.assertIn("нет", text)


if __name__ == "__main__":
    unittest.main()
