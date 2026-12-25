"""Split from the former monolithic CoreTests suite."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

from skynet.clients.common.outbox import deliver_to_jsonl
from skynet.core.heartbeat import wake as heartbeat_wake
from skynet.core.models import AgentRunResult, Budget, LifecycleState, ModelTurn, RunStatus, ToolCall
from skynet.core.reactor import (
    Reactor,
    ReactorConfig,
)
from skynet.core.store import StateStore
from skynet.tests.helpers import FakeProvider, FixtureTool, commit_all, git_repo


class CoreTests(unittest.TestCase):
    def test_reactor_config_from_env_reads_the_documented_knobs(self) -> None:
        import os

        env = {
            "SKYNET_MAX_STEPS": "7", "SKYNET_OUTPUT_TOKENS": "1234", "SKYNET_REACT_INPUT_TOKENS": "9000",
            "SKYNET_WATCHDOG_SECONDS": "99", "SKYNET_STALL_ALERT_SECONDS": "12", "SKYNET_PINNED_MEMORY_LIMIT": "9",
        }
        with patch.dict(os.environ, env):
            config = ReactorConfig.from_env(state_path="/tmp/skynet-test/state.sqlite3", wake_interval_seconds=5.0)
        self.assertEqual(config.budget.steps, 7)
        self.assertEqual(config.budget.output_tokens, 1234)
        self.assertEqual(config.budget.tokens, 9000)
        self.assertEqual(config.watchdog_timeout_seconds, 99.0)
        self.assertEqual(config.stall_alert_seconds, 12.0)
        self.assertEqual(config.pinned_memory_limit, 9)
        self.assertEqual(config.wake_interval_seconds, 5.0)
    def test_react_runner_bounds_follow_the_start_envelope_budget(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reactor = Reactor(
                FakeProvider(),
                {},
                ReactorConfig(
                    state_path=root / "state.sqlite3",
                    budget=Budget(steps=7, tokens=1_234, seconds=12.5, output_tokens=321),
                ),
            )
            config = reactor.runner.config
            self.assertEqual((config.max_steps, config.max_tokens, config.timeout_seconds, config.output_tokens), (7, 1_234, 12.5, 321))
            reactor.close()










    @patch.dict("os.environ", {"SKYNET_RUN_LOGS_TO_TELEGRAM": "1"})
    def test_reactor_persists_checkpoint_and_tool_event(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            reactor = Reactor(
                FakeProvider(),
                {"fixture_tool": FixtureTool()},
                ReactorConfig(state_path=Path(directory) / "state.sqlite3"),
            )
            self.assertEqual(reactor.tick("test"), RunStatus.COMPLETED)
            state = reactor.store.state()
            self.assertEqual(state.generation, 1)
            self.assertEqual(state.retry_count, 0)
            self.assertIsNone(state.active_run_id)
            # Ordered explicitly: an index on event_log(kind, sequence) can make
            # the planner return rows in index order instead of insertion order.
            events = reactor.store.connection.execute("SELECT kind FROM event_log ORDER BY sequence").fetchall()
            self.assertEqual([row[0] for row in events], ["planner_decision", "memory_retrieval", "run_started", "decision_record", "react_phase", "react_phase", "tool_call", "tool_result", "finish_report", "run_result_committed", "provider_request", "memory_run_started", "memory_loop_started", "scheduler_decision", "memory_loop_finished", "memory_event", "memory_consolidated", "memory_run_finished", "run_finished", "plan_observation", "task_progress", "checkpoint", "session_archived", "metrics_snapshot"])
            response = reactor.store.connection.execute("SELECT payload FROM event_log WHERE kind='finish_report'").fetchone()[0]
            self.assertIn('"text":', response)
            self.assertEqual(reactor.store.connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 1)
            self.assertIn("initial_prompt", reactor.store.state().next_plan)
            self.assertEqual(reactor.store.connection.execute("SELECT COUNT(*) FROM capability_effects").fetchone()[0], 1)
            self.assertEqual(reactor.store.connection.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0], 2)
            self.assertEqual(
                reactor.store.connection.execute("SELECT COUNT(*) FROM evaluations WHERE status='metrics'").fetchone()[0],
                1,
            )
            counts = dict(
                reactor.store.connection.execute(
                    "SELECT r.kind, COUNT(*) FROM run_results rr JOIN runs r ON r.run_id = rr.run_id GROUP BY r.kind"
                ).fetchall()
            )
            self.assertEqual(counts, {"build": 1, "memory": 1}, "a cycle writes one result per pass")
            self.assertEqual(reactor.store.connection.execute("SELECT status FROM tasks").fetchone()[0], "completed")
            decision = json.loads(reactor.store.connection.execute("SELECT payload FROM event_log WHERE kind='decision_record'").fetchone()[0])
            self.assertIn("intention", decision)
            self.assertEqual(reactor.store.connection.execute("SELECT COUNT(*) FROM goals").fetchone()[0], 1)
            self.assertEqual(reactor.store.connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0], 1)
            self.assertEqual(len(reactor.store.pending_outbox()), 1)
            self.assertEqual(deliver_to_jsonl(reactor.store, Path(directory) / "outbox.jsonl"), 1)
            self.assertEqual(len(reactor.store.pending_outbox()), 0)
            reactor.close()





    def test_dirty_worktree_with_uncaptured_changes_reopens_the_task(self) -> None:
        class PrototypeProvider:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages, *, max_tokens, tools=()):
                self.calls += 1
                if self.calls == 1:
                    return ModelTurn(tool_calls=[ToolCall("fixture_tool", {})], usage_tokens=1)
                return ModelTurn(text=json.dumps({
                    "status": "COMPLETED",
                    "summary": "edited the repository directly instead of proposing",
                    "evidence": ["fixture tool result"],
                    "actions": [],
                    "changes": ["skynet/foo.py: bounded change"],
                    "tests": [],
                    "blocker": "",
                    "next_hypothesis": "",
                }), usage_tokens=1)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git_repo(root)
            (root / "module.py").write_text("value = 1\n", encoding="utf-8")
            commit_all(root, "base")

            class WritingTool:
                name = "fixture_tool"
                capability_kind = "write"
                timeout_seconds = 1.0
                schema = FixtureTool.schema

                def execute(self, arguments: dict[str, object], *, idempotency_key: str) -> dict[str, object]:
                    # The direct edit happens DURING the run: the wake-time heal
                    # already inspected a clean tree, so the dirt is the run's own
                    # and must still reopen the task.
                    (root / "module.py").write_text("value = 2\n", encoding="utf-8")
                    return {"ok": True}

            reactor = Reactor(
                PrototypeProvider(),
                {"fixture_tool": WritingTool()},
                ReactorConfig(state_path=root / "state.sqlite3", self_improvement_root=root),
            )
            self.assertEqual(reactor.tick("test"), RunStatus.COMPLETED)
            self.assertEqual(reactor.store.connection.execute("SELECT status FROM tasks").fetchone()[0], "pending")
            row = reactor.store.connection.execute("SELECT payload FROM event_log WHERE kind='uncaptured_changes'").fetchone()
            self.assertIsNotNone(row)
            self.assertIs(json.loads(row[0])["dirty_worktree"], True)
            reactor.close()

    def test_a_dirty_worktree_is_healed_at_wake(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git_repo(root)
            (root / "module.py").write_text("value = 1\n", encoding="utf-8")
            commit_all(root, "base")
            # A prior episode left the tree dirty; the wake must heal it.
            (root / "module.py").write_text("value = 2\n", encoding="utf-8")
            reactor = Reactor(
                FakeProvider(),
                {"fixture_tool": FixtureTool()},
                ReactorConfig(state_path=root / "state" / "skynet.sqlite3", self_improvement_root=root),
            )
            reactor.tick("test")
            healed_events = reactor.store.connection.execute(
                "SELECT COUNT(*) FROM event_log WHERE kind='worktree_auto_quarantined'"
            ).fetchone()[0]
            self.assertEqual(healed_events, 1)
            # The tracked file is restored to its committed content and the edit
            # is preserved under state/quarantine.
            self.assertEqual((root / "module.py").read_text(encoding="utf-8"), "value = 1\n")
            self.assertTrue(any((root / "state" / "quarantine").iterdir()))
            payload = json.loads(
                reactor.store.connection.execute(
                    "SELECT payload FROM event_log WHERE kind='run_started' ORDER BY sequence DESC LIMIT 1"
                ).fetchone()[0]
            )
            kinds = {item["kind"] for item in payload["observations"]}
            self.assertIn("dirty_worktree", kinds)
            self.assertIn("worktree_auto_quarantined", kinds)
            reactor.close()



    def test_a_cycle_with_no_selectable_work_sleeps_and_returns_none(self) -> None:
        planner = Mock()

        class NoWorkProvider:
            def complete(self, messages, *, max_tokens, tools=()):
                raise AssertionError("no episode may start without selected work")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reactor = Reactor(NoWorkProvider(), {}, ReactorConfig(state_path=root / "state" / "skynet.sqlite3", self_improvement_root=root))
            try:
                with (
                    patch.object(reactor, "_plan_select", return_value=(planner, None)),
                    patch.object(reactor, "_run_autonomous_planning", return_value=([], "no_work")),
                    patch.object(reactor, "_ensure_roadmap_seed", return_value=False),
                    patch.object(reactor, "_create_planner_fallback", return_value=None),
                    patch.object(reactor, "_select_work", return_value=None),
                    patch.object(reactor, "_external_seek_due", return_value=False),
                    patch.object(reactor, "_external_senses", return_value=["webfetch"]),
                    patch.object(reactor, "_seek_external_evidence", return_value=None),
                    patch.object(reactor, "_run_per_cycle_housekeeping"),
                    patch.object(reactor, "_check_progress_stall"),
                ):
                    self.assertIsNone(reactor.tick("no-work"))
                self.assertEqual(reactor.store.state().lifecycle.value, "sleep")
                self.assertEqual(reactor.store.connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 0)
            finally:
                reactor.close()

    def test_reactor_exception_clears_active_run_for_recovery(self) -> None:
        class BrokenProvider:
            def complete(self, messages, *, max_tokens, tools=()):
                raise RuntimeError("provider exploded")

        with tempfile.TemporaryDirectory() as directory:
            reactor = Reactor(BrokenProvider(), {}, ReactorConfig(state_path=Path(directory) / "state.sqlite3"))
            with patch("skynet.core.react.time.sleep"):
                self.assertEqual(reactor.tick("failure-test"), RunStatus.NEEDS_RECOVERY)
            self.assertIsNone(reactor.store.state().active_run_id)
            self.assertEqual(reactor.store.connection.execute("SELECT status FROM runs").fetchone()[0], "needs_recovery")
            reactor.close()
    def test_reactor_failure_between_run_and_consolidation_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            reactor = Reactor(FakeProvider(), {"fixture_tool": FixtureTool()}, ReactorConfig(state_path=Path(directory) / "state.sqlite3"))
            original = reactor.store.consolidate_versioned
            def fail_once(*args, **kwargs):
                reactor.store.consolidate_versioned = original
                raise RuntimeError("consolidation failure")
            reactor.store.consolidate_versioned = fail_once
            with self.assertRaises(RuntimeError):
                reactor.tick("chaos")
            self.assertIsNone(reactor.store.state().active_run_id)
            reactor.close()

    def test_lifecycle_transition_is_durable_and_journaled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            with store.transaction():
                state = store.state()
                store.transition(state, LifecycleState.SLEEP, reason="test transition", record_event=True)
            self.assertEqual(store.state().lifecycle, LifecycleState.SLEEP)
            row = store.connection.execute(
                "SELECT payload FROM event_log WHERE kind='lifecycle_transition'"
            ).fetchone()
            self.assertIn('"to": "sleep"', row[0])
            store.close()
    def test_criteria_evaluation_requires_successful_tool_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            with store.transaction():
                store.append_event("tool_result", {"call": {"tool_name": "clock"}, "result": {"ok": True}}, "run-1")
            results = store.evaluate_criteria("run-1", [{"criterion": "verified progress", "kind": "verified_progress"}])
            self.assertEqual([item["passed"] for item in results], [True])
            self.assertEqual(results[0]["kind"], "verified_progress")
            store.close()
    def test_verified_progress_does_not_accept_report_without_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            results = store.evaluate_criteria(
                "run-1",
                [{"criterion": "verified work", "kind": "verified_progress", "required": True}],
            )
            self.assertFalse(results[0]["passed"])
            self.assertTrue(results[0]["verified"])
            self.assertEqual(results[0]["evidence"], [])
            store.close()
    def test_heartbeat_does_not_create_a_second_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            reactor = Reactor(FakeProvider(), {"fixture_tool": FixtureTool()}, ReactorConfig(state_path=Path(directory) / "state.sqlite3"))
            state = reactor.store.state()
            state.active_run_id = "already-running"
            reactor.store.set_state(state)
            self.assertEqual(heartbeat_wake(reactor, "timer"), RunStatus.RUNNING)
            reactor.close()

    def test_process_lock_is_exclusive_and_releasable(self) -> None:
        from skynet.core.lock import ProcessLock

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "skynet.core.lock"
            first = ProcessLock(path)
            first.acquire()
            second = ProcessLock(path)
            with self.assertRaisesRegex(RuntimeError, "owns the lock"):
                second.acquire()
            first.release()
            second.acquire()
            second.release()



    def test_one_shot_pin_is_released_after_a_completed_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            reactor = Reactor(
                FakeProvider(),
                {"fixture_tool": FixtureTool()},
                ReactorConfig(state_path=Path(directory) / "state.sqlite3"),
            )
            store = reactor.store
            store.consolidate("run-0", [{"kind": "fact", "content": "carry me once", "confidence": 0.9}])
            memory_id = str(store.connection.execute("SELECT memory_id FROM memories").fetchone()[0])
            store.set_memory_pinned(memory_id)
            self.assertEqual(reactor.tick("test"), RunStatus.COMPLETED)
            self.assertEqual(
                store.connection.execute("SELECT pinned FROM memories WHERE memory_id=?", (memory_id,)).fetchone()[0],
                0,
                "the pin is consumed by the completed cycle whose prompt carried it",
            )
            consumed = store.connection.execute(
                "SELECT payload FROM event_log WHERE kind='pinned_memories_consumed'"
            ).fetchone()
            self.assertIsNotNone(consumed)
            self.assertEqual(json.loads(consumed[0])["memory_ids"], [memory_id])
            reactor.close()

    def test_one_shot_pin_survives_a_provider_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            reactor = Reactor(
                FakeProvider(),
                {"fixture_tool": FixtureTool()},
                ReactorConfig(state_path=Path(directory) / "state.sqlite3"),
            )
            store = reactor.store
            store.consolidate("run-0", [{"kind": "fact", "content": "survive the outage", "confidence": 0.9}])
            memory_id = str(store.connection.execute("SELECT memory_id FROM memories").fetchone()[0])
            store.set_memory_pinned(memory_id)
            # A run killed by a provider outage never delivered a prompt the
            # organism could trust, so its pins survive for the retry.
            with patch.object(reactor, "_run_had_provider_failure", return_value=True):
                self.assertEqual(reactor.tick("test"), RunStatus.COMPLETED)
            self.assertEqual(
                store.connection.execute("SELECT pinned FROM memories WHERE memory_id=?", (memory_id,)).fetchone()[0],
                1,
                "the pin is not consumed when the run failed on the provider",
            )
            self.assertEqual(
                store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='pinned_memories_consumed'").fetchone()[0],
                0,
            )
            reactor.close()


    def test_maintenance_pass_failure_is_recorded_durably(self) -> None:
        # Each maintenance pass swallows its own exception so the cycle cannot
        # die, and the only trace used to be a journald warning: measured on the
        # live store, 0 durable rows named any retention failure. A forced
        # failure must now leave exactly one durable row naming the pass.
        passes = (
            ("prune_event_log", "event_log_retention"),
            ("prune_capability_effects", "capability_effects_retention"),
            ("decay_memory_confidence", "memory_confidence_decay"),
            ("compact_episode_snapshots", "episode_snapshot_compaction"),
        )
        for attribute, pass_name in passes:
            with self.subTest(pass_name=pass_name), tempfile.TemporaryDirectory() as directory:
                reactor = Reactor(
                    FakeProvider(),
                    {"fixture_tool": FixtureTool()},
                    ReactorConfig(state_path=Path(directory) / "state.sqlite3", metrics_snapshot_enabled=False),
                )
                try:
                    def boom(*_args: object, _name: str = pass_name, **_kwargs: object) -> None:
                        raise KeyError(f"forced {_name}")

                    setattr(reactor.store, attribute, boom)
                    reactor._run_maintenance()
                    rows = reactor.store.connection.execute(
                        "SELECT payload FROM event_log WHERE kind='maintenance_failed'"
                    ).fetchall()
                    self.assertEqual(len(rows), 1, f"{pass_name} did not leave exactly one durable row")
                    payload = json.loads(rows[0]["payload"])
                    self.assertEqual(payload["pass"], pass_name)
                    self.assertEqual(payload["error_class"], "KeyError")
                finally:
                    reactor.close()


    def test_maintenance_failed_survives_event_retention(self) -> None:
        # The row reports on the retention window, so retention pruning must not
        # erase it: an unprotected kind at the same age is dropped instead.
        with tempfile.TemporaryDirectory() as directory:
            reactor = Reactor(
                FakeProvider(),
                {"fixture_tool": FixtureTool()},
                ReactorConfig(state_path=Path(directory) / "state.sqlite3", metrics_snapshot_enabled=False),
            )
            try:
                reactor.store.append_event("maintenance_failed", {"pass": "event_log_retention", "error_class": "RuntimeError"})
                reactor.store.append_event("run_started", {"run_id": "old"})
                reactor.store.connection.execute(
                    "UPDATE event_log SET created_at='2020-01-01T00:00:00Z' "
                    "WHERE kind IN ('maintenance_failed','run_started')"
                )
                reactor.store.connection.commit()
                reactor.store.prune_event_log(1)
                surviving = [
                    row[0] for row in reactor.store.connection.execute(
                        "SELECT kind FROM event_log WHERE kind IN ('maintenance_failed','run_started')"
                    ).fetchall()
                ]
                self.assertEqual(surviving, ["maintenance_failed"])
            finally:
                reactor.close()











    def test_deferred_restart_is_not_persisted_as_a_provider_failure(self) -> None:
        # `run_results.failure` is the fault ledger metrics read verbatim; a
        # deferred restart is a control label on a COMPLETED run, not a fault.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reactor = Reactor(FakeProvider(), {"fixture_tool": FixtureTool()}, ReactorConfig(state_path=root / "state.sqlite3"))
            crafted = AgentRunResult(
                status=RunStatus.COMPLETED,
                report=json.dumps({"status": "COMPLETED", "summary": "promoted"}),
                steps=2,
                usage_tokens=5,
                failure="deferred restart",
                control_action={"type": "restart_after_checkpoint", "commit": "abc1234"},
            )
            with patch.object(Reactor, "_success_criteria", return_value=[]), patch.object(reactor.runner, "run", return_value=crafted):
                self.assertEqual(reactor.tick("test"), RunStatus.COMPLETED)
            failure = reactor.store.connection.execute("SELECT failure FROM run_results").fetchone()[0]
            self.assertEqual(failure, "", "a COMPLETED deferred restart must not enter the fault ledger")
            committed = json.loads(
                reactor.store.connection.execute("SELECT payload FROM event_log WHERE kind='run_result_committed'").fetchone()[0]
            )
            self.assertEqual(committed["failure"], "deferred restart", "the event keeps the control label")
            reactor.close()



class StallResilienceTests(unittest.TestCase):
    """The stall: housekeeping reachable and progress escalated.

    The seven silent hours had two structural causes: the per-cycle checks sat
    behind the no-work early return, and nothing escalated a live process that
    never completed a run. These tests pin the fix for both.
    """

    def _reactor(self, directory: str, **config: Any) -> Reactor:
        return Reactor(Mock(), {}, ReactorConfig(state_path=Path(directory) / "state.sqlite3", **config))

    @staticmethod
    def _old_run(reactor: Reactor, run_id: str, when: datetime, status: str = "completed") -> None:
        stamp = when.isoformat().replace("+00:00", "Z")
        reactor.store.connection.execute(
            "INSERT INTO runs (run_id, attempt, status, started_at, finished_at, budget) VALUES (?, 1, ?, ?, ?, '{}')",
            (run_id, status, stamp, stamp),
        )
        reactor.store.connection.commit()

    @staticmethod
    def _supervisor_start(reactor: Reactor, when: datetime) -> None:
        stamp = when.isoformat().replace("+00:00", "Z")
        reactor.store.connection.execute(
            "INSERT INTO event_log (kind, payload, created_at) VALUES ('supervisor_start', '{}', ?)",
            (stamp,),
        )
        reactor.store.connection.commit()

    def test_progress_stall_alerts_when_no_run_completes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            reactor = self._reactor(directory, stall_alert_seconds=3600.0)
            try:
                self._old_run(reactor, "run-old", datetime.now(UTC) - timedelta(hours=2))
                state = reactor.store.state()
                state.generation = 5
                reactor._check_progress_stall(state)
                rows = reactor.store.connection.execute("SELECT payload FROM event_log WHERE kind='alert_raised'").fetchall()
                self.assertEqual(len(rows), 1)
                self.assertIn("no_progress_stall", rows[0]["payload"])
                # The durable dedup window is the rate limit: a second no-work
                # cycle must not queue the same alert again.
                reactor._check_progress_stall(state)
                self.assertEqual(
                    reactor.store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='alert_raised'").fetchone()[0],
                    1,
                )
            finally:
                reactor.store.close()









