"""The consolidation pass keeps a run of its own: kind, verdict, cost, and the readers
that must not confuse it with an episode.

The pass used to be bookkept inside the episode's run, so its cost was charged to work
that had already finished and a degraded pass left no row to count. It has its own row
now, which means every reader that counts *episodes* has to say so -- these tests are
what keeps that true.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from skynet.clients.telegram import status_card
from skynet.core import metrics, reporting
from skynet.core.models import Budget, RunRecord, RunStatus
from skynet.core.reactor import Reactor, ReactorConfig
from skynet.core.store import StateStore
from skynet.tests.helpers import FakeProvider


def open_run(store: StateStore, run_id: str, kind: str, status: RunStatus) -> None:
    """One finished durable run of the given kind, with a matching result row."""
    store.create_run(
        RunRecord(run_id=run_id, attempt=1, status=RunStatus.RUNNING, started_at="2026-10-16T10:00:00Z", budget=Budget(steps=1, tokens=1000, seconds=60, output_tokens=100), kind=kind)
    )
    store.finish_run(run_id, status)


def result_of(store: StateStore, run_id: str) -> dict:
    row = store.run_result(run_id)
    assert row is not None, f"no result row for {run_id}"
    return row


class MemoryPassIsItsOwnRunTest(unittest.TestCase):
    pass




class ReadersKeepThePassApartTest(unittest.TestCase):
    def store_with_runs(self, directory: str) -> StateStore:
        store = StateStore(Path(directory) / "state.sqlite3")
        open_run(store, "ep-1", "build", RunStatus.COMPLETED)
        store.commit_run_result("ep-1", RunStatus.COMPLETED, "ok", 3, 100, "")
        open_run(store, "ep-2", "build", RunStatus.NEEDS_RECOVERY)
        store.commit_run_result("ep-2", RunStatus.NEEDS_RECOVERY, "no provider", 2, 900, "all providers failed")
        open_run(store, "pass-1", "memory", RunStatus.NEEDS_RECOVERY)
        store.commit_run_result("pass-1", RunStatus.NEEDS_RECOVERY, "DEGRADED memory pass", 1, 40, "")
        return store

    def test_outcome_mix_counts_episodes_only_and_names_the_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = self.store_with_runs(directory)
            outcomes = metrics.outcome_mix(store.connection, "1970-01-01T00:00:00Z")
            self.assertEqual(outcomes["total_runs"], 2, "a pass is not another episode")
            self.assertEqual(outcomes["by_status"], {"completed": 1, "needs_recovery": 1})
            self.assertEqual(outcomes["tokens_total"], 1000)
            self.assertEqual(outcomes["memory"]["runs"], 1)
            self.assertEqual(outcomes["memory"]["tokens_total"], 40)
            self.assertEqual(outcomes["memory"]["by_status"], {"needs_recovery": 1}, "a degraded pass is visible without inflating the episode rate")
            store.close()

    def test_a_pass_does_not_break_the_provider_failure_streak(self) -> None:
        # The streak is read newest-first: a pass row in front of a failing episode
        # used to reset it to zero and silence the lockout escalation.
        with tempfile.TemporaryDirectory() as directory:
            store = self.store_with_runs(directory)
            store.commit_run_result("ep-3", RunStatus.NEEDS_RECOVERY, "no provider", 1, 10, "all providers failed")
            store.close()
            reactor = Reactor(FakeProvider(), {}, ReactorConfig(state_path=Path(directory) / "state.sqlite3"))
            self.assertEqual(reactor._consecutive_provider_failures(), 2)
            reactor.close()


    def test_the_owner_run_stream_lists_episodes_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = self.store_with_runs(directory)
            run_ids = sorted(row["run_id"] for row in reporting._finished_runs(store, 10))
            self.assertEqual(run_ids, ["ep-1", "ep-2"], "the pass is reported by /status and /metrics, not as an episode")
            store.close()




class PlanPassIsItsOwnRunTest(unittest.TestCase):
    def reactor(self, directory: str) -> Reactor:
        return Reactor(FakeProvider(), {}, ReactorConfig(state_path=Path(directory) / "state.sqlite3"))





    def test_the_readers_keep_the_plan_pass_apart(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            reactor = self.reactor(directory)
            run_id = reactor._open_plan_run(generation=3, trigger="test")
            reactor._planner_provider.calls = 1
            reactor._planner_provider.usage_tokens = 700
            reactor._close_plan_run(run_id, planner_status="completed", proposals=2, report="Planning pass completed")
            outcomes = metrics.outcome_mix(reactor.store.connection, "1970-01-01T00:00:00Z")
            self.assertEqual(outcomes["total_runs"], 0, "a planning pass is not an episode")
            self.assertEqual(outcomes["plan"]["runs"], 1)
            self.assertEqual(outcomes["plan"]["by_status"], {"completed": 1})
            self.assertEqual(outcomes["plan"]["tokens_total"], 700)
            self.assertEqual(reporting._finished_runs(reactor.store, 10), [], "the owner's run stream is episodes")
            kept = reactor.store.connection.execute("SELECT COUNT(*) FROM runs WHERE kind='build'").fetchone()[0]
            self.assertEqual(kept, 0)
            self.assertIn("План:", status_card._plan_pass_line([{"status": "needs_recovery", "usage_tokens": 700, "finished_at": "2026-10-16T10:00:00Z"}]))
            reactor.close()


if __name__ == "__main__":
    unittest.main()
