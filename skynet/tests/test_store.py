"""Split from the former monolithic CoreTests suite."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from skynet.core.models import RunStatus
from skynet.core.planner import PlannerCandidate
from skynet.core.store import StateStore


def _candidate(goal_id: str, task_id: str) -> PlannerCandidate:
    """A minimal planner candidate for `record_planner_decision`."""
    return PlannerCandidate(
        workstream_id=goal_id,
        title="streak candidate",
        task_id=task_id,
        score=0.5,
        criticality=0.25,
        novelty=0.5,
        repetition_penalty=0.0,
        reason="test",
    )


class CoreTests(unittest.TestCase):
    def test_reset_short_memory_rejects_active_run_without_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            state = store.state()
            state.active_run_id = "active-run"
            store.set_state(state)
            with self.assertRaisesRegex(RuntimeError, "active run"):
                store.reset_short_memory()
            store.close()
    def test_outbox_expired_lease_can_be_reclaimed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            with store.transaction():
                message_id = store.add_outbox("test", {"value": 1})
            self.assertEqual(store.claim_outbox(lease_seconds=300)[0]["message_id"], message_id)
            self.assertEqual(store.claim_outbox(lease_seconds=0), [])
            store.connection.execute("UPDATE outbox SET claimed_at='2000-01-01T00:00:00+00:00' WHERE message_id=?", (message_id,))
            self.assertEqual(store.claim_outbox(lease_seconds=300)[0]["message_id"], message_id)
            store.close()
    def test_read_only_store_does_not_migrate_or_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite3"
            writable = StateStore(path)
            writable.add_goal("inspect")
            writable.close()
            readonly = StateStore(path, read_only=True)
            self.assertEqual(readonly.connection.execute("SELECT COUNT(*) FROM goals").fetchone()[0], 1)
            readonly.close()
    def test_schema_migration_journal_is_versioned(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            row = store.connection.execute("SELECT version, name FROM schema_migrations ORDER BY version DESC").fetchone()
            self.assertEqual((row[0], row[1]), (20, "llm-usage-outcomes"))
            store.close()



    def test_connection_sets_busy_timeout_and_wal_synchronous(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            self.assertEqual(store.connection.execute("PRAGMA busy_timeout").fetchone()[0], 5000)
            self.assertEqual(str(store.connection.execute("PRAGMA synchronous").fetchone()[0]).lower(), "1")
            self.assertEqual(str(store.connection.execute("PRAGMA journal_mode").fetchone()[0]).lower(), "wal")
            # A database created from scratch must reclaim pages on delete: the
            # live ledger reached 979 MB with auto_vacuum=0 and retention can now
            # drop a large share of the event log every cycle.
            self.assertEqual(store.connection.execute("PRAGMA auto_vacuum").fetchone()[0], 1)
            store.close()






    def test_event_log_retention_keeps_the_safety_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            store.append_event("planner_decision", {"routine": True})
            store.append_event("provider_lockout", {"consecutive_failures": 3})
            store.append_event("task_gave_up", {"task_id": "t"})
            # Backdate everything beyond the window.
            store.connection.execute("UPDATE event_log SET created_at='2020-01-01T00:00:00Z'")
            self.assertEqual(store.prune_event_log(0), 0, "a disabled window must be a no-op")
            removed = store.prune_event_log(30)
            self.assertEqual(removed, 1, "only the routine event is pruned")
            kinds = {row[0] for row in store.connection.execute("SELECT kind FROM event_log")}
            self.assertEqual(kinds, {"provider_lockout", "task_gave_up"})
            store.close()

    def test_event_log_retention_keeps_the_planner_and_restart_post_mortem(self) -> None:
        # "The planner crashed" and "there was genuinely no work" leave the same
        # empty portfolio, so the kinds that separate them must survive retention;
        # a restart request is the row that makes restarts observable at all.
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            protected = {
                "restart_requested",
                "planner_invalid_response",
                "planner_provider_error",
                "planner_fallback_capped",
                "judge_health_degraded",
            }
            for kind in sorted(protected):
                store.append_event(kind, {"evidence": kind})
            store.append_event("planner_decision", {"routine": True})
            store.connection.execute("UPDATE event_log SET created_at='2020-01-01T00:00:00Z'")
            removed = store.prune_event_log(30)
            self.assertEqual(removed, 1, "only the routine event is pruned")
            kinds = {row[0] for row in store.connection.execute("SELECT kind FROM event_log")}
            self.assertEqual(kinds, protected)
            store.close()

    def test_pending_memory_capture_survives_retention_and_is_idempotent(self) -> None:
        # The record exists precisely because the episode's memories are gone:
        # pruning it would delete the only pointer back to still-existing
        # evidence (the frozen snapshot and the transcript).
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            first = store.record_pending_memory_capture("run-a", error="boom", transcript_rows=4, events=9)
            again = store.record_pending_memory_capture("run-a", error="boom again", transcript_rows=5, events=9)
            self.assertEqual(first, again, "a repeated record for one run updates instead of appending")
            rows = store.connection.execute("SELECT sequence, payload FROM event_log WHERE kind='memory_capture_pending'").fetchall()
            self.assertEqual(len(rows), 1)
            self.assertIn("boom again", rows[0]["payload"])
            store.record_pending_memory_capture("run-b", error="other", transcript_rows=1, events=2)
            store.append_event("planner_decision", {"routine": True})
            store.connection.execute("UPDATE event_log SET created_at='2020-01-01T00:00:00Z'")
            self.assertEqual(store.prune_event_log(30), 1, "only the routine event is pruned")
            kinds = {row[0] for row in store.connection.execute("SELECT kind FROM event_log")}
            self.assertEqual(kinds, {"memory_capture_pending"})
            store.close()





    def test_outbox_dead_letters_after_the_attempt_cap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            store.add_outbox("agent_response", {"run_id": "r1"})
            state = ""
            for attempt in range(5):
                claimed = store.claim_outbox(limit=1, lease_seconds=0.0)
                self.assertEqual(len(claimed), 1, f"attempt {attempt} must be claimable")
                state = store.mark_outbox_failed(claimed[0]["message_id"], "telegram 429", max_attempts=5)
            self.assertEqual(state, "dead")
            self.assertEqual(store.claim_outbox(limit=5, lease_seconds=0.0), [])
            row = store.connection.execute("SELECT delivery_state, attempts, last_error FROM outbox").fetchone()
            self.assertEqual((row[0], row[1], row[2]), ("dead", 5, "telegram 429"))
            store.close()






    def test_prune_run_history_holds_the_history_of_a_run_whose_verification_is_owed(self) -> None:
        # The run-count sweep released transcript and snapshot rows for runs whose
        # own report is still owed (needs_recovery/interrupted/failed), while the
        # 30-day event window -- the clock that governs exactly those runs' audit
        # rows -- still held them. Measured on the live ledger (192 runs): 31 runs
        # have no terminal COMPLETED report, 26 of them are offside the first-fire
        # window, and the transcript is the only copy of 690,880 B of those runs'
        # 766,392 B of provider_response text.
        #
        # The discharged control sits next to it and must still be reclaimed, or
        # the guard would silently disable the sweep.
        from skynet.core.models import Budget, RunRecord
        from skynet.core.time import utc_now

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            # Insertion order is eviction order, and the window is the newest
            # keep_runs: both the owed run and the discharged control must be
            # older than it, or the guard is not what holds either one.
            for run_id, status in (
                ("run-owed", RunStatus.NEEDS_RECOVERY),
                ("run-discharged", RunStatus.COMPLETED),
                ("run-pad", RunStatus.COMPLETED),
                ("run-fresh", RunStatus.COMPLETED),
            ):
                store.create_run(RunRecord(run_id, 1, status, utc_now(), Budget()))
                store.append_transcript("react_history", {"messages": [{"role": "tool", "content": run_id}]}, run_id)
                store.snapshot_episode(run_id)
                store.append_event("run_started", {"run_id": run_id}, run_id)
            store.connection.commit()

            pruned = store.prune_run_history(2)
            held = {
                str(row[0])
                for row in store.connection.execute("SELECT DISTINCT run_id FROM transcript WHERE run_id IS NOT NULL")
            }
            self.assertEqual(
                held, {"run-owed", "run-pad", "run-fresh"}, "the owed run keeps its history, the discharged one does not"
            )
            self.assertEqual(pruned["transcript"], 1, "only the discharged run's transcript is released")
            self.assertEqual(pruned["episodes"], 1, "only the discharged run's snapshot is released")
            self.assertEqual(pruned["owed"], 1, "the skip is counted, so a firing is not read as a clean pass")
            self.assertEqual(
                store.connection.execute("SELECT COUNT(*) FROM episode_snapshots WHERE run_id='run-owed'").fetchone()[0],
                1,
            )
            self.assertEqual(
                store.connection.execute("SELECT COUNT(*) FROM episode_snapshots WHERE run_id='run-discharged'").fetchone()[0],
                0,
            )

            # Bounded, not cumulative: the hold ends when the event window
            # releases the owed run's audit rows, and the next sweep reclaims it.
            # Without this the guard would be the unbounded pin generation 173
            # removed for growing 11.72 MB with no release path.
            store.connection.execute("DELETE FROM event_log WHERE run_id='run-owed'")
            store.connection.commit()
            released = store.prune_run_history(2)
            self.assertEqual(released["owed"], 0)
            self.assertEqual(released["transcript"], 1, "the released run is now reclaimed")
            self.assertEqual(
                store.connection.execute("SELECT COUNT(*) FROM transcript WHERE run_id='run-owed'").fetchone()[0],
                0,
                "once the event window releases the run, its history is reclaimed",
            )
            self.assertEqual(store.connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            store.close()

    def test_capability_effect_referenced_only_by_retained_transcript_survives(self) -> None:
        # The folded tool result keeps its address in two retained places: the
        # tool_result event and the react_history tool message, whose `content` is
        # itself a JSON string. Transcript pruning is by run count, not days, so a
        # retained transcript can outlive the 30-day effect window and the row it
        # names must not be deleted.
        from skynet.core.models import Budget, RunRecord
        from skynet.core.time import utc_now

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            store.create_run(RunRecord("run-1", 1, RunStatus.COMPLETED, utc_now(), Budget()))
            key = "run-1:0:call-folded"
            store.record_effect(key, "bash", "hash", {"ok": True, "blob": "x" * 5000}, "applied")
            folded = json.dumps({
                "ok": True,
                "truncated": True,
                "preview": "x" * 10,
                "effect_key": key,
                "full_result_in": "capability_effects.idempotency_key",
            })
            store.append_transcript("react_history", {"messages": [{"role": "tool", "tool_call_id": "call-folded", "content": folded}]}, "run-1")
            store.connection.execute("UPDATE capability_effects SET created_at='2020-01-01T00:00:00Z'")
            removed = store.prune_capability_effects(30)
            self.assertEqual(removed, 0, "the retained transcript still names the row")
            self.assertIsNotNone(store.effect(key), "the address in the retained transcript must resolve")
            store.close()


    def test_capability_effect_pin_is_released_when_its_transcript_is_pruned(self) -> None:
        # The pin is bounded: once prune_run_history drops the run holding the
        # pointer, the next effect pass reclaims the row.
        from skynet.core.models import Budget, RunRecord
        from skynet.core.time import utc_now

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            for index in range(3):
                store.create_run(RunRecord(f"run-{index}", 1, RunStatus.COMPLETED, utc_now(), Budget()))
            key = "run-0:0:call-folded"
            store.record_effect(key, "bash", "hash", {"ok": True}, "applied")
            folded = json.dumps({"ok": True, "truncated": True, "preview": "x", "effect_key": key, "full_result_in": "capability_effects.idempotency_key"})
            store.append_transcript("react_history", {"messages": [{"role": "tool", "tool_call_id": "call-folded", "content": folded}]}, "run-0")
            store.connection.execute("UPDATE capability_effects SET created_at='2020-01-01T00:00:00Z'")
            self.assertEqual(store.prune_capability_effects(30), 0, "pinned while the run-0 transcript is retained")
            store.prune_run_history(2)
            self.assertEqual(store.prune_capability_effects(30), 1, "the pin is released with the transcript")
            store.close()

    def test_repair_status_consistency_cancels_unselectable_pending_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            goal_id = store.add_goal("g", priority=1.0)
            task_id = store.add_task("dead row", goal_id)
            fingerprint = store.connection.execute("SELECT hypothesis_fingerprint FROM tasks WHERE task_id=?", (task_id,)).fetchone()[0]
            store.connection.execute("UPDATE hypotheses SET status='completed' WHERE fingerprint=?", (fingerprint,))
            store.connection.commit()
            self.assertEqual(store.repair_status_consistency()["tasks"], 1)
            self.assertEqual(store.connection.execute("SELECT status FROM tasks WHERE task_id=?", (task_id,)).fetchone()[0], "cancelled")
            self.assertEqual(store.repair_status_consistency(), {"hypotheses": 0, "tasks": 0})
            store.close()



    def test_repair_status_consistency_retires_a_stale_stack_but_keeps_the_newest_instance(self) -> None:
        """One live safety-net instance, not a permanent exemption for the family.

        The exclusion used to cover the fingerprint outright, so stacked copies
        of the external-seek template stayed pending forever with a terminal
        hypothesis (measured on the live ledger 2026-09-25, read-only: 6 stale
        instances, oldest 2026-09-21, all unselectable). The newest live
        instance is still kept, and a running one is never touched.
        """
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            goal_id = store.add_goal("g", priority=1.0)
            fingerprint = "safety-net-template-hf"
            structural = "safety-net-template-sf"
            oldest = store.add_task("template [generation 1]", goal_id, hypothesis_fingerprint=fingerprint, structural_fingerprint=structural)
            store.connection.execute("UPDATE tasks SET created_at='2026-09-21T11:58:57Z' WHERE task_id=?", (oldest,))
            middle = store.add_task("template [generation 2]", goal_id, hypothesis_fingerprint=fingerprint, structural_fingerprint=structural)
            store.connection.execute("UPDATE tasks SET created_at='2026-09-23T02:19:53Z', status='running' WHERE task_id=?", (middle,))
            newest = store.add_task("template [generation 3]", goal_id, hypothesis_fingerprint=fingerprint, structural_fingerprint=structural)
            store.connection.execute("UPDATE tasks SET created_at='2026-09-25T11:48:11Z' WHERE task_id=?", (newest,))
            store.connection.execute("UPDATE hypotheses SET status='completed' WHERE fingerprint=?", (fingerprint,))
            store.connection.commit()
            repaired = store.repair_status_consistency(exclude_fingerprints=(fingerprint, structural))
            statuses = dict(store.connection.execute("SELECT task_id, status FROM tasks WHERE hypothesis_fingerprint=?", (fingerprint,)).fetchall())
            self.assertEqual(repaired["tasks"], 1, "only the stale instance is retired")
            self.assertEqual(statuses[oldest], "cancelled")
            self.assertEqual(statuses[middle], "running", "a running instance is never retired by this path")
            self.assertEqual(statuses[newest], "pending", "the newest live instance keeps the safety net alive")
            # Idempotent: the survivor is never re-evaluated into a cancel.
            self.assertEqual(store.repair_status_consistency(exclude_fingerprints=(fingerprint, structural)), {"hypotheses": 0, "tasks": 0})
            store.close()












class MemoryCandidateEvidenceTests(unittest.TestCase):
    """The memory loop's own `evidence` field must reach the row it supports.

    `model_contracts.MEMORY_RESPONSE_SCHEMA` declares `evidence` on every
    candidate, but `_consolidate_candidates` only read it to build a supersede
    note and never wrote it to the new row, so a consolidated claim arrived
    without its support (measured: of 44 belief-kind rows written
    after commit 3c8f3fa, 39 carried no evidence). `remember_memory` stored
    evidence, which is why `MemoryTool` never exposed the loss.
    """





class SourceAttributionVerifierTests(unittest.TestCase):
    pass



class ResilienceDiagnosticsTests(unittest.TestCase):
    """The incident was invisible in the durable record; pin the fix."""




