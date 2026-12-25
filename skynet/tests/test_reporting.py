"""Owner-facing reporting helpers: formatting and edge cases."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from skynet.core import reporting
from skynet.core.store import StateStore


class ReportingHelpersTests(unittest.TestCase):

    def test_stamp_and_time_formatting(self) -> None:
        self.assertEqual(reporting.stamp("2026-12-24T10:00:00Z"), "24.12 10:00 UTC")
        self.assertEqual(reporting.stamp(None), "—")
        self.assertEqual(reporting.human_span(0), "0м00с")
        self.assertEqual(reporting.human_span(90), "1м30с")
        self.assertEqual(reporting.human_span(7200), "2ч00м")
        self.assertEqual(reporting.human_tokens(0), "0")
        self.assertIn("k", reporting.human_tokens(12_345))
        self.assertEqual(reporting.human_duration("2026-12-24T10:00:00Z", "2026-12-24T10:01:30Z"), "1м30с")

    def test_plural_and_status_word(self) -> None:
        self.assertEqual(reporting.plural(1, "прогон", "прогона", "прогонов"), "прогон")
        self.assertEqual(reporting.plural(2, "прогон", "прогона", "прогонов"), "прогона")
        self.assertEqual(reporting.plural(5, "прогон", "прогона", "прогонов"), "прогонов")
        self.assertEqual(reporting.status_word("completed"), "завершён")
        self.assertEqual(reporting.status_word("failed"), "сбой")

    def test_render_recent_on_an_empty_store_is_an_empty_list(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                self.assertEqual(reporting.render_recent(store), [])
                self.assertEqual(reporting.recent_run_pairs(store), [])
            finally:
                store.close()

    def test_render_recent_and_run_subject_cover_a_finished_run(self) -> None:
        from skynet.core.models import Budget
        from skynet.core.reactor import Reactor, ReactorConfig
        from skynet.tests.helpers import FakeProvider, FixtureTool

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reactor = Reactor(
                FakeProvider(),
                {"fixture_tool": FixtureTool()},
                ReactorConfig(state_path=root / "state.sqlite3", budget=Budget(steps=5, tokens=50_000, seconds=60.0, output_tokens=1000)),
            )
            try:
                reactor.tick("render")
                store = reactor.store
                pairs = reporting.recent_run_pairs(store, limit=3)
                rendered = reporting.render_recent(store, limit=3)
                run_id = str(store.connection.execute("SELECT run_id FROM runs WHERE kind='build' ORDER BY rowid DESC LIMIT 1").fetchone()[0])
                subject = reporting.run_subject(store, run_id)
                finished = reporting._finished_runs(store, 5)
            finally:
                reactor.close()
        self.assertGreaterEqual(len(finished), 1)
        self.assertTrue(pairs)
        self.assertTrue(rendered)
        self.assertIn("run", " ".join(str(item) for item in rendered).lower())
        self.assertTrue(subject)
        self.assertTrue(all(str(item["status"]) != "" for item in finished))

    def test_report_block_tolerates_malformed_payloads(self) -> None:
        self.assertEqual(reporting._finish_report_fields("not json")["summary"], "not json")
        self.assertEqual(reporting._plain("# Header\n- **bold** item\n1. numbered"), "Header bold item numbered")
        self.assertEqual(reporting._oneline("a" * 100, limit=10), "a" * 9 + "…")


if __name__ == "__main__":
    unittest.main()
