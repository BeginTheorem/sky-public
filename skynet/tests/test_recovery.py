"""Split from the former monolithic CoreTests suite."""

from __future__ import annotations

import json
import signal
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import call, patch

from skynet.core.models import LifecycleState, RunStatus
from skynet.core.reactor import Reactor, ReactorConfig
from skynet.core.recovery import RebootGuard
from skynet.core.store import StateStore
from skynet.tests.helpers import FakeProvider, FixtureTool


class CoreTests(unittest.TestCase):
    def test_interrupt_stale_run_marks_active_run_interrupted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            from skynet.core.models import Budget, RunRecord
            from skynet.core.time import utc_now
            reactor_config = ReactorConfig(state_path=Path(directory) / "state.sqlite3", watchdog_timeout_seconds=5)
            reactor = Reactor(FakeProvider(), {}, reactor_config)
            store = reactor.store
            run = RunRecord("interrupted-run", 1, RunStatus.RUNNING, utc_now(), Budget())
            with store.transaction():
                store.create_run(run)
                state = store.state()
                state.active_run_id = "interrupted-run"
                store.transition(state, LifecycleState.REACT, run_id="interrupted-run", reason="test")
                store.set_state(state)
            # The in-memory ReAct counters are gone once the process is killed;
            # the durable running totals must survive into the ledger row.
            with store.transaction():
                store.touch_run("interrupted-run", "react", steps=7, usage_tokens=4242)
            self.assertIsNone(reactor.interrupt_stale_run(reason="watchdog_timeout"))
            result = reactor.interrupt_stale_run(reason="watchdog_timeout", force=True)
            self.assertEqual(result, RunStatus.INTERRUPTED)
            status = store.connection.execute("SELECT status FROM runs WHERE run_id=?", ("interrupted-run",)).fetchone()[0]
            self.assertEqual(status, "interrupted")
            ledger = store.connection.execute("SELECT steps, usage_tokens FROM run_results WHERE run_id=?", ("interrupted-run",)).fetchone()
            self.assertEqual((ledger[0], ledger[1]), (7, 4242))
            self.assertIsNone(store.state().active_run_id)
            self.assertEqual(store.state().lifecycle, LifecycleState.RECOVERING)
            store.close()
    def test_recovery_handles_lifecycle_interruption(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            with store.transaction():
                from skynet.core.models import Budget, RunRecord
                from skynet.core.time import utc_now
                store.create_run(RunRecord("run-chaos", 1, RunStatus.RUNNING, utc_now(), Budget()))
                state = store.state()
                state.active_run_id = "run-chaos"
                store.set_state(state)
                for phase in ("initial", "common", "finish"):
                    store.append_event("react_phase", {"phase": phase}, "run-chaos")
            store.close()
            reactor = Reactor(FakeProvider(), {}, ReactorConfig(state_path=Path(directory) / "state.sqlite3"))
            reactor.recover()
            self.assertEqual(reactor.store.state().lifecycle.value, "recover")
            reactor.close()
    def test_recovery_preserves_bounded_episode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite3"
            store = StateStore(path)
            run_id = "interrupted-run"
            with store.transaction():
                from skynet.core.models import Budget, RunRecord
                from skynet.core.time import utc_now
                store.create_run(RunRecord(run_id, 1, RunStatus.RUNNING, utc_now(), Budget()))
                state = store.state()
                state.active_run_id = run_id
                store.set_state(state)
                store.append_event("run_started", {"run_id": run_id}, run_id)
                store.append_event("tool_result", {"result": {"ok": True}}, run_id)
            store.close()
            reactor = Reactor(FakeProvider(), {"fixture_tool": FixtureTool()}, ReactorConfig(state_path=path))
            reactor.recover()
            recovery = reactor.store.state().next_plan["recovery"]
            self.assertEqual(recovery["run_id"], run_id)
            self.assertEqual(recovery["episode_event_count"], 2)
            self.assertTrue(recovery["episode_snapshot_id"])
            self.assertEqual(reactor.store.connection.execute("SELECT status FROM runs WHERE run_id=?", (run_id,)).fetchone()[0], "interrupted")
            reactor.close()
    def test_recovery_classifies_unresolved_tool_call(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            with store.transaction():
                store.append_event("tool_call", {"call_id": "call-1", "tool_name": "write"}, "run-1")
            classification = store.classify_recovery("run-1")
            self.assertEqual(classification, {"status": "unknown_outcome", "call_ids": ["call-1"]})
            store.reconcile_tool_call("run-1", "call-1", "not_applied", {"reason": "verified absent"})
            self.assertEqual(store.classify_recovery("run-1")["status"], "retryable")
            store.close()
    def test_recovery_classifies_committed_result_before_finalization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            with store.transaction():
                from skynet.core.models import Budget, RunRecord
                from skynet.core.time import utc_now
                store.create_run(RunRecord("run-1", 1, RunStatus.RUNNING, utc_now(), Budget()))
                store.commit_run_result("run-1", RunStatus.COMPLETED, "durable result", 1, 2, "")
            self.assertEqual(store.classify_recovery("run-1")["status"], "result_committed")
            store.close()
    def test_watchdog_interrupts_stale_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite3"
            reactor = Reactor(FakeProvider(), {}, ReactorConfig(state_path=path, watchdog_timeout_seconds=1))
            run_id = "stale-run"
            with reactor.store.transaction():
                from skynet.core.models import Budget, RunRecord
                from skynet.core.time import utc_now
                reactor.store.create_run(RunRecord(run_id, 1, RunStatus.RUNNING, utc_now(), Budget()))
                reactor.store.connection.execute("UPDATE runs SET heartbeat_at=? WHERE run_id=?", ("2000-01-01T00:00:00+00:00", run_id))
                state = reactor.store.state()
                state.active_run_id = run_id
                reactor.store.set_state(state)
            self.assertTrue(reactor.watchdog())
            self.assertEqual(reactor.store.connection.execute("SELECT status FROM runs WHERE run_id=?", (run_id,)).fetchone()[0], "interrupted")
            reactor.close()
    def test_watchdog_does_not_write_while_reactor_run_lock_is_owned(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            reactor = Reactor(FakeProvider(), {}, ReactorConfig(state_path=Path(directory) / "state.sqlite3"))
            self.assertTrue(reactor._run_lock.acquire(blocking=False))
            try:
                self.assertFalse(reactor.watchdog())
            finally:
                reactor._run_lock.release()
                reactor.close()




    def test_watchdog_signal_is_blocked_during_durable_accounting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            reactor = Reactor(FakeProvider(), {}, ReactorConfig(state_path=Path(directory) / "state.sqlite3"))
            deferred = {signal.SIGALRM, signal.SIGTERM, signal.SIGINT}
            with patch("skynet.core.reactor.signal.pthread_sigmask") as mask, reactor._defer_watchdog_signal():
                mask.assert_called_once_with(signal.SIG_BLOCK, deferred)
            self.assertEqual(mask.call_args_list[-1], call(signal.SIG_UNBLOCK, deferred))
            reactor.close()


    def test_interrupt_keeps_the_executed_evidence_of_the_episode(self) -> None:
        """The fifth and sixth erasure sites: the two interrupt write paths.

        Live ledger, read-only, generation 238: 5 of 221 runs are ``interrupted``
        and every one stored the bare 50- or 63-character sentence while its own
        events held 9, 15, 20, 42 and 56 successful tool results (142 in total,
        matching the 142 ``capability_effects`` rows with ``status='applied'``
        under the same run prefixes). The interrupt itself is correct and stays;
        only the report stops discarding the work.
        """
        with tempfile.TemporaryDirectory() as directory:
            reactor = Reactor(FakeProvider(), {}, ReactorConfig(state_path=Path(directory) / "state.sqlite3", watchdog_timeout_seconds=5))
            store = reactor.store
            from skynet.core.models import Budget, RunRecord
            from skynet.core.time import utc_now
            with store.transaction():
                store.create_run(RunRecord("interrupted-run", 1, RunStatus.RUNNING, utc_now(), Budget()))
                state = store.state()
                state.active_run_id = "interrupted-run"
                store.transition(state, LifecycleState.REACT, run_id="interrupted-run", reason="test")
                store.set_state(state)
                store.append_event("tool_call", {"call_id": "call-1", "tool_name": "bash", "arguments": {}}, "interrupted-run")
                store.append_event("tool_result", {"call": {"call_id": "call-1", "tool_name": "bash"}, "result": {"ok": True, "stdout": "x"}}, "interrupted-run")
                store.append_event("tool_call", {"call_id": "call-2", "tool_name": "no_such_tool", "arguments": {}}, "interrupted-run")
                store.append_event("tool_result", {"call": {"call_id": "call-2", "tool_name": "no_such_tool"}, "result": {"ok": False, "error": "unknown tool"}}, "interrupted-run")
            reactor.interrupt_stale_run(reason="owner_stop", force=True)
            ledger = store.connection.execute("SELECT status, report, failure FROM run_results WHERE run_id=?", ("interrupted-run",)).fetchone()
            # The status and the failure label are the control decision and are unchanged.
            self.assertEqual(ledger["status"], "interrupted")
            self.assertEqual(ledger["failure"], "owner_stop")
            carried = json.loads(ledger["report"])
            self.assertEqual(carried["status"], "INTERRUPTED")
            self.assertTrue(carried["summary"].startswith("Run interrupted by the harness before a Finish Report."))
            # Only the successful call is evidence; the refused one is the control.
            self.assertEqual(carried["evidence"], ["executed tool: bash"])
            self.assertTrue(carried["blocker"])
            event = store.connection.execute("SELECT payload FROM event_log WHERE kind='finish_evidence_carried'").fetchone()
            self.assertEqual(json.loads(event[0])["reason"], "owner_stop")
            self.assertEqual(json.loads(event[0])["tools"], ["bash"])
            store.close()


    def test_process_restart_recovery_keeps_the_executed_evidence(self) -> None:
        """The same carrier on the startup path, which has no messages either."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite3"
            store = StateStore(path)
            from skynet.core.models import Budget, RunRecord
            from skynet.core.time import utc_now
            with store.transaction():
                store.create_run(RunRecord("run-restart", 1, RunStatus.RUNNING, utc_now(), Budget()))
                state = store.state()
                state.active_run_id = "run-restart"
                store.set_state(state)
                store.append_event("tool_call", {"call_id": "call-1", "tool_name": "read", "arguments": {"path": "x"}}, "run-restart")
                store.append_event("tool_result", {"call": {"call_id": "call-1", "tool_name": "read"}, "result": {"ok": True, "content": "x"}}, "run-restart")
            store.close()
            reactor = Reactor(FakeProvider(), {}, ReactorConfig(state_path=path))
            reactor.recover()
            ledger = reactor.store.connection.execute("SELECT status, report, failure FROM run_results WHERE run_id=?", ("run-restart",)).fetchone()
            self.assertEqual(ledger["failure"], "process_restart")
            carried = json.loads(ledger["report"])
            self.assertTrue(carried["summary"].startswith("Run interrupted by a process restart before a Finish Report."))
            self.assertEqual(carried["evidence"], ["executed tool: read"])
            reactor.close()







    def test_malformed_reboot_guard_is_quarantined_not_wedging(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            (state / "reboot-guard.json").write_text("{not json", encoding="utf-8")
            guard = RebootGuard(state)
            result = guard.observe({"ok": True})
            self.assertTrue(result["quarantined"])
            self.assertFalse(result["active"])
            self.assertFalse((state / "reboot-guard.json").exists())
            quarantined = list((state / "quarantine").glob("reboot-guard-*.json"))
            self.assertEqual(len(quarantined), 1)
            self.assertEqual(quarantined[0].read_text(encoding="utf-8"), "{not json")
            # The next cycle proceeds instead of raising forever.
            self.assertFalse(guard.observe({"ok": True})["active"])

    def test_stale_reboot_window_is_quarantined(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            guard = RebootGuard(state, max_window_age_seconds=60.0)
            started = (datetime.now(UTC) - timedelta(days=2)).isoformat().replace("+00:00", "Z")
            guard._atomic_write({
                "commit": "abcdef1",
                "rollback_commit": "abcdef2",
                "proposal_id": "proposal-x",
                "started_at": started,
                "healthy_cycles": 0,
                "failed": False,
            })
            result = guard.observe({"ok": True})
            self.assertTrue(result["quarantined"])
            self.assertEqual(result["proposal_id"], "proposal-x")
            self.assertFalse((state / "reboot-guard.json").exists())






class RollbackFailureTests(unittest.TestCase):
    def _guard_with_failed_health(self, state: Path, rollback):
        from skynet.core.recovery import RebootGuard

        guard = RebootGuard(state, max_window_age_seconds=3600.0)
        guard._atomic_write({
            "commit": "abcdef1",
            "rollback_commit": "abcdef2",
            "proposal_id": "proposal-x",
            "started_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "healthy_cycles": 0,
            "failed": False,
        })
        return guard.observe({"ok": False}, rollback)

    def test_failed_rollback_is_recorded_and_does_not_claim_rolled_back(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)

            def failing(commit: str) -> None:
                del commit
                raise RuntimeError("git reset refused")

            with self.assertRaises(RuntimeError):
                self._guard_with_failed_health(state, failing)
            payload = json.loads((state / "reboot-guard.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["rollback_error"], "git reset refused")
            self.assertEqual(payload["rollback_attempts"], 1)
            # Claiming rolled_back while the broken code still runs would be a
            # false durable record; the window stays open and is bounded by age.
            self.assertFalse(payload.get("rolled_back", False))

    def test_successful_rollback_closes_the_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            seen: list[str] = []

            def ok(commit: str) -> None:
                seen.append(commit)

            result = self._guard_with_failed_health(state, ok)
            self.assertEqual(seen, ["abcdef2"])
            self.assertTrue(result["rolled_back"])
            payload = json.loads((state / "reboot-guard.json").read_text(encoding="utf-8"))
            self.assertTrue(payload["rolled_back"])
            self.assertNotIn("rollback_error", payload)
