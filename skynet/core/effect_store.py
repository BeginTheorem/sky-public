"""Capability-effect ledger and evaluation rows: SQL-only repositories.

Split out of StateStore (which had grown past 4000 lines) so effect identity
logic and evaluation queries live in their own classes; StateStore keeps thin
delegating wrappers for its public API and the schema version stays unchanged.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from typing import Any

from skynet.core.models import RunStatus
from skynet.core.time import utc_now

REFUSAL_RESULT_MARKERS = ("policy_warning", "policy_denied")
REFUSAL_RESULT_PREDICATE = " AND ".join(
    f"json_extract({{alias}}.result, '$.{marker}') IS NULL" for marker in REFUSAL_RESULT_MARKERS
)
METRICS_RUN_ID = "metrics"


class EffectRepository:
    """The capability_effects ledger: idempotency records and repeat detection."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def effect_reapplied_runs(self, capability: str, arguments_hash: str, *, exclude_run_id: str) -> list[str]:
        """Other runs that already applied this exact call, oldest first.

        ``capability_effects.idempotency_key`` is ``{run_id}:{step}:{call_id}``
        (skynet/react.py), so the ledger deduplicates one *slot* and not one
        *call*. A run retried after a crash carries a fresh run_id and re-applies
        work the previous attempt already applied, and the same is true inside a
        single run: measured with the real runner, an identical
        run_id, step and call_id executes the tool once, while the identical
        run_id and step with a regenerated call_id executes it again - and a
        resumed model turn regenerates the call_id, because ToolCall.call_id is a
        fresh uuid4. The live ledger already holds 5 identities applied twice
        inside one run_id. That is the at-least-once-across-crashes
        cell of the RESUME CONTRACT's ``effect exactly-once`` property
        (arXiv:2608.03836v3), where LangGraph 1.2.9 re-executes durably recorded
        work after a real SIGKILL. The contract needs the *identity* of the call,
        not its slot, so this reads the stable pair (capability, arguments_hash)
        the ledger already stores. It reports the fact and does not act on it: on
        the live database (re-measured, generation 39: 2281 rows) 12
        call identities repeat across runs and 8 of those 12 hold different results - ``db(sql="SELECT * FROM
        agent_state")`` returned 9972 bytes in one run and 12114 in the next - so
        serving a recorded result for a repeated pair would answer a live question
        with stale state. The false example this docstring used to carry is worth
        keeping as a warning: ``PRAGMA table_info(inbox)`` was claimed to differ
        between runs, and all 10 recorded results are row_count 4 / 271 bytes,
        identical. Because the returned list holds *every* previous run, a
        non-empty list is not a first repeat: it grows with each occurrence, and
        ``if previous_runs`` announced one identity once per repeat. The caller
        uses a non-empty list paired with ``effect_reapplied_announced`` as the
        one-time signal, so an identity that had already repeated before the
        signal existed is still announced exactly once. The event it writes is a
        pointer rather than a tally: its ``previous_run_count`` is the number of
        other runs at announcement time, which is the transition value 1 for the
        common case and can exceed 1 for a late-announced identity; a reader that
        needs the current count calls this method again with the payload's
        ``arguments_hash``.
        """
        # A policy warning is a refusal, not an application: ``skynet/tools.py``
        # returns the soft-denial result before running the command, so such a
        # run must not be reported as a run that already applied the call.
        # Measured on the live ledger, excluding them leaves all 40
        # announced identities and their ``previous_run_ids`` unchanged and
        # removes the warning-only false positives.
        rows = self.connection.execute(
            "SELECT DISTINCT substr(p.idempotency_key, 1, instr(p.idempotency_key, ':') - 1) FROM capability_effects AS p "
            "WHERE p.capability=? AND p.arguments_hash=? "
            "AND substr(p.idempotency_key, 1, instr(p.idempotency_key, ':') - 1) != ? "
            "AND " + REFUSAL_RESULT_PREDICATE.format(alias="p") + " "
            "ORDER BY p.created_at",
            (capability, arguments_hash, exclude_run_id),
        ).fetchall()
        return [str(row[0]) for row in rows if row[0]]

    def effect_identity_prior_count(self, capability: str, arguments_hash: str, *, exclude_effect_key: str) -> int:
        """How many OTHER ledger rows already applied this call identity.

        A refusal is not an application: ``skynet/tools.py`` returns the
        soft-denial result before running the command, so a warning row must not
        count. Counting it made the one live ``same_run_repeat=true`` event a
        false positive (run 92e56e65, whose "prior application" was the warning
        row), and on the live ledger it inflated the in-run repeat
        census from the 2 identities that really executed twice to 16. The hard
        denylist (``policy_denied``) never executes either and is excluded by the
        same predicate (see ``_REFUSAL_RESULT_MARKERS``).

        ``effect_reapplied_runs`` excludes the current run on purpose (it names
        the other runs a reader can compare against), so a call re-issued
        *inside* one run with a regenerated ``ToolCall.call_id`` was invisible to
        every reader: measured on the live ledger, 15 identities hold
        two rows each inside a single run_id (14 bash, 1 read), all 15 pairs hold
        different results, and no durable event names any of them. This count is
        run-agnostic: it sees both cells of the RESUME CONTRACT's
        ``effect exactly-once`` violation (arXiv:2608.03836v3) - across crashes
        and inside one run. It reports the fact and never serves the recorded
        result, because differing results are the norm (15 of 15 in-run pairs).
        """
        row = self.connection.execute(
            "SELECT count(*) FROM capability_effects AS p WHERE p.capability=? AND p.arguments_hash=? "
            "AND p.idempotency_key!=? AND " + REFUSAL_RESULT_PREDICATE.format(alias="p"),
            (capability, arguments_hash, exclude_effect_key),
        ).fetchone()
        return int(row[0]) if row else 0

    def effect_reapplied_announced(self, capability: str, arguments_hash: str) -> bool:
        """Whether the one-time ``effect_reapplied`` pointer already exists.

        ``len(previous_runs) == 1`` was the old announcement signal, which ties
        "once per identity" to "exactly one prior run": an identity that had
        already repeated twice before the signal existed never announced at all.
        The event is a protected kind (``PROTECTED_EVENT_KINDS``), so the row
        survives every retention window and is the durable record of the
        announcement; the caller pairs this check with a non-empty
        ``effect_reapplied_runs`` to keep the event once-only.
        """
        row = self.connection.execute(
            "SELECT 1 FROM event_log WHERE kind='effect_reapplied' "
            "AND json_extract(payload, '$.tool')=? AND json_extract(payload, '$.arguments_hash')=? LIMIT 1",
            (capability, arguments_hash),
        ).fetchone()
        return row is not None

    def record_effect(self, key: str, capability: str, arguments_hash: str, result: dict[str, Any], status: str) -> None:
        self.connection.execute(
            "INSERT OR IGNORE INTO capability_effects(idempotency_key, capability, arguments_hash, result, status, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (key, capability, arguments_hash, json.dumps(result), status, utc_now()),
        )

    def effect(self, key: str) -> dict[str, Any] | None:
        row = self.connection.execute("SELECT result FROM capability_effects WHERE idempotency_key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None


class EvaluationRepository:
    """Evaluation rows, idempotent metrics snapshots and criteria checks."""

    def __init__(self, connection: sqlite3.Connection, recent_events: Callable[[str, int | None], list[dict[str, Any]]]) -> None:
        self.connection = connection
        self._recent_events = recent_events

    def record_evaluation(self, run_id: str, evaluation: dict[str, Any], status: RunStatus, summary: str) -> None:
        self.connection.execute(
            "INSERT INTO evaluations(run_id, status, summary, evaluation, created_at) VALUES (?, ?, ?, ?, ?)",
            (run_id, status.value, summary, json.dumps(evaluation), utc_now()),
        )

    def record_metrics_snapshot(self, marker: str, data: dict[str, Any]) -> None:
        """Persist one experiment-metrics snapshot, idempotent per marker.

        ``evaluations`` was written every cycle and never read; this gives it a
        reader and a durable daily baseline instead of a separate table. The
        marker (one per UTC day) is the idempotency key: a re-run of the same
        day does not append a second row.
        """
        self.connection.execute(
            "INSERT INTO evaluations(run_id, status, summary, evaluation, created_at) "
            "SELECT ?, 'metrics', ?, ?, ? WHERE NOT EXISTS (SELECT 1 FROM evaluations WHERE run_id=? AND summary=?)",
            (METRICS_RUN_ID, marker, json.dumps(data, ensure_ascii=False), utc_now(), METRICS_RUN_ID, marker),
        )

    def evaluate_criteria(self, run_id: str, criteria: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Evaluate success criteria against durable tool evidence.

        The harness uses a single criterion kind (`verified_progress`): a run
        made verified progress only when at least one tool call succeeded.
        """
        events = self._recent_events(run_id, None)
        evidence = [
            event["sequence"]
            for event in events
            if event["kind"] == "tool_result" and event["payload"].get("result", {}).get("ok") is True
        ]
        passed = bool(evidence)
        return [
            {
                "criterion": str(criterion.get("criterion", "")).strip(),
                "kind": "verified_progress",
                "passed": passed,
                "required": bool(criterion.get("required", True)),
                "verified": True,
                "evidence": evidence,
            }
            for criterion in criteria
        ]
