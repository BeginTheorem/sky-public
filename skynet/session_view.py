"""A read-only view of the session archive, shaped for the WebUI.

The archive is a faithful mirror of the live store; this module turns it into the
thing the owner actually opens: a list of cycles, each with the phases the
organism ran -- Plan (what the planner injected), Build (the ReAct monologue),
Memory (what the episode was compressed into) and Checkpoints (the stop points
and the compactions).

A **session is one cycle**, and its boundary is the ``checkpoint`` event the
reactor writes at the end of every cycle: everything between two checkpoints
belongs to one session, and the tail after the last checkpoint is the cycle
still running. No generation arithmetic is needed -- the events are ordered, so
the boundary is read from the order itself.

Every function here takes a plain read-only ``sqlite3.Connection`` and returns
plain dicts, so the view is testable without a server and never writes.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

# The kinds that belong to each phase. They are grouped here so a new kind is
# added in one place and every tab sees it.
PLAN_EVENT_KINDS: tuple[str, ...] = (
    "plan_run_started",
    "planner_generation_started",
    "planner_generation_finished",
    "planner_proposal_accepted",
    "planner_proposal_rejected",
    "planner_no_work",
    "planner_decision",
    "planner_backoff",
    "planner_retry",
    "planner_paraphrase_deduplicated",
    "goal_proposal_rejected",
)
MEMORY_EVENT_KINDS: tuple[str, ...] = (
    "memory_loop_started",
    "memory_loop_finished",
    "memory_loop_failed",
    "memory_run_started",
    "memory_consolidated",
    "memory_event",
    "memory_response_tolerated",
    "memory_budget_soft_exceeded",
    "memory_capture_pending",
    "memory_capture_pending_failed",
)
CHECKPOINT_EVENT_KINDS: tuple[str, ...] = (
    "checkpoint",
    "context_compacted",
    "memory_consolidated",
    "history_pruned",
    "history_compacted",
    "criterion_epoch_started",
    "lifecycle_transition",
)

TABS = ("plan", "build", "memory", "checkpoints")

# A session name is short by contract (see ``skynet.session_title``); the fallback
# is the envelope's intention title, which can be a sentence, so both are capped.
SESSION_TITLE_CHARS = 90


def _short_title(text: str) -> str:
    """The first clause of an intention title, capped: a name, not a sentence."""
    text = text.strip()
    for separator in (" -- ", " — ", ". ", ": "):
        if separator in text:
            text = text.split(separator, 1)[0]
            break
    return text.strip()[:SESSION_TITLE_CHARS]


def _payload(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return {"raw": value}
    return parsed if isinstance(parsed, dict) else {"raw": parsed}


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    # sqlite3.Row iterates over values, not names, so ``keys()`` is required here.
    return {key: row[key] for key in row.keys()}  # noqa: SIM118


def _event_rows(connection: sqlite3.Connection, kinds: tuple[str, ...], lo: int, hi: int | None) -> list[dict[str, Any]]:
    placeholders = ", ".join("?" for _ in kinds)
    sql = f"SELECT sequence, run_id, kind, payload, created_at FROM event_log WHERE kind IN ({placeholders}) AND sequence > ?"
    params: list[Any] = [*kinds, lo]
    if hi is not None:
        sql += " AND sequence <= ?"
        params.append(hi)
    sql += " ORDER BY sequence"
    return [
        {"sequence": int(row["sequence"]), "run_id": row["run_id"], "kind": str(row["kind"]), "data": _payload(row["payload"]), "at": str(row["created_at"])}
        for row in connection.execute(sql, params)
    ]


def _checkpoint_rows(connection: sqlite3.Connection) -> list[sqlite3.Row]:
    return list(
        connection.execute("SELECT sequence, payload, created_at FROM event_log WHERE kind='checkpoint' ORDER BY sequence")
    )


def _bounds_for(connection: sqlite3.Connection, session_id: int) -> tuple[int, int | None, sqlite3.Row | None] | None:
    """The event-sequence window of a session, or ``None`` when it does not exist.

    Session id 0 is the cycle still running (the tail after the last checkpoint);
    any other id is the sequence of the checkpoint that closed that cycle.
    """
    if session_id == 0:
        row = connection.execute("SELECT MAX(sequence) AS s FROM event_log WHERE kind='checkpoint'").fetchone()
        lo = int(row["s"]) if row is not None and row["s"] is not None else 0
        return lo, None, None
    checkpoint = connection.execute(
        "SELECT sequence, payload, created_at FROM event_log WHERE kind='checkpoint' AND sequence=?", (session_id,)
    ).fetchone()
    if checkpoint is None:
        return None
    previous = connection.execute(
        "SELECT MAX(sequence) AS s FROM event_log WHERE kind='checkpoint' AND sequence < ?", (session_id,)
    ).fetchone()
    lo = int(previous["s"]) if previous is not None and previous["s"] is not None else 0
    return lo, int(checkpoint["sequence"]), checkpoint


def _first_event(connection: sqlite3.Connection, kind: str, lo: int, hi: int | None) -> sqlite3.Row | None:
    sql = "SELECT run_id, payload, created_at FROM event_log WHERE kind=? AND sequence > ?"
    params: list[Any] = [kind, lo]
    if hi is not None:
        sql += " AND sequence <= ?"
        params.append(hi)
    sql += " ORDER BY sequence LIMIT 1"
    return connection.execute(sql, params).fetchone()


def _summarize(connection: sqlite3.Connection, lo: int, hi: int | None, checkpoint: sqlite3.Row | None) -> dict[str, Any]:
    started = connection.execute("SELECT created_at FROM event_log WHERE sequence > ? ORDER BY sequence LIMIT 1", (lo,)).fetchone()
    build = _first_event(connection, "run_started", lo, hi)
    plan = _first_event(connection, "plan_run_started", lo, hi)
    memory = _first_event(connection, "memory_loop_started", lo, hi)
    build_run_id = str(build["run_id"]) if build is not None and build["run_id"] else None
    plan_run_id = str(plan["run_id"]) if plan is not None and plan["run_id"] else None
    memory_run_id = str(memory["run_id"]) if memory is not None and memory["run_id"] else None

    generation: int | None = None
    memory_count = 0
    checkpoint_data: dict[str, Any] | None = None
    if checkpoint is not None:
        checkpoint_data = _payload(checkpoint["payload"])
        generation = checkpoint_data.get("generation")
        memory_count = int(checkpoint_data.get("memory_count") or 0)
    else:
        latest_plan = connection.execute(
            "SELECT payload FROM event_log WHERE kind IN ('planner_generation_started','plan_run_started') AND sequence > ? ORDER BY sequence DESC LIMIT 1",
            (lo,),
        ).fetchone()
        if latest_plan is not None:
            generation = _payload(latest_plan["payload"]).get("generation")

    status: str | None = None
    steps = 0
    tokens = 0
    if build_run_id:
        run_row = connection.execute("SELECT status, steps, usage_tokens, started_at, finished_at FROM runs WHERE run_id=?", (build_run_id,)).fetchone()
        if run_row is not None:
            status = str(run_row["status"])
            steps = int(run_row["steps"] or 0)
            tokens = int(run_row["usage_tokens"] or 0)
        if status is None:
            finished = connection.execute("SELECT payload FROM event_log WHERE kind='run_finished' AND run_id=? ORDER BY sequence DESC LIMIT 1", (build_run_id,)).fetchone()
            if finished is not None:
                status = _payload(finished["payload"]).get("status")

    title: str | None = None
    if build_run_id:
        named = connection.execute(
            "SELECT payload FROM event_log WHERE kind='session_named' AND run_id=? ORDER BY sequence LIMIT 1",
            (build_run_id,),
        ).fetchone()
        if named is not None:
            candidate = _payload(named["payload"]).get("title")
            if isinstance(candidate, str) and candidate.strip():
                title = candidate.strip()[:SESSION_TITLE_CHARS]
    if title is None and build is not None:
        # The naming request is best-effort, so a cycle it never answered still
        # shows the envelope's own intention title -- shortened to its first
        # clause, because that title is a sentence, not a name.
        intention = _payload(build["payload"]).get("intention")
        if isinstance(intention, dict):
            candidate = intention.get("title")
            if isinstance(candidate, str) and candidate.strip():
                title = _short_title(candidate)

    return {
        "id": int(checkpoint["sequence"]) if checkpoint is not None else 0,
        "generation": generation,
        "started_at": str(started["created_at"]) if started is not None else (str(checkpoint["created_at"]) if checkpoint is not None else None),
        "ended_at": str(checkpoint["created_at"]) if checkpoint is not None else None,
        "current": checkpoint is None,
        "status": status,
        "steps": steps,
        "tokens": tokens,
        "memory_count": memory_count,
        "title": title,
        "build_run_id": build_run_id,
        "plan_run_id": plan_run_id,
        "memory_run_id": memory_run_id,
        "checkpoint": checkpoint_data,
    }


def list_sessions(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    """Every cycle, newest first; the running one is ``current`` with id 0."""
    checkpoints = _checkpoint_rows(connection)
    sessions: list[dict[str, Any]] = []
    previous = 0
    for checkpoint in checkpoints:
        sessions.append(_summarize(connection, previous, int(checkpoint["sequence"]), checkpoint))
        previous = int(checkpoint["sequence"])
    sessions.append(_summarize(connection, previous, None, None))
    for index, session in enumerate(sessions):
        session["index"] = index + 1
    sessions.reverse()
    return sessions


def session_detail(connection: sqlite3.Connection, session_id: int) -> dict[str, Any] | None:
    bounds = _bounds_for(connection, session_id)
    if bounds is None:
        return None
    lo, hi, checkpoint = bounds
    summary = _summarize(connection, lo, hi, checkpoint)
    summary["counts"] = {tab: len(_items(connection, tab, lo, hi, summary)) for tab in TABS}
    return summary


def timeline(connection: sqlite3.Connection, session_id: int, tab: str, *, limit: int, offset: int) -> dict[str, Any] | None:
    """One phase of one session, paginated oldest-first."""
    if tab not in TABS:
        raise ValueError(f"unknown tab: {tab}")
    bounds = _bounds_for(connection, session_id)
    if bounds is None:
        return None
    lo, hi, checkpoint = bounds
    summary = _summarize(connection, lo, hi, checkpoint)
    items = _items(connection, tab, lo, hi, summary)
    page = items[offset : offset + limit]
    return {"session": summary, "tab": tab, "total": len(items), "offset": offset, "items": page}


def _items(connection: sqlite3.Connection, tab: str, lo: int, hi: int | None, summary: dict[str, Any]) -> list[dict[str, Any]]:
    if tab == "plan":
        return _plan_items(connection, lo, hi, summary)
    if tab == "build":
        return _build_items(connection, lo, hi, summary)
    if tab == "memory":
        return _memory_items(connection, lo, hi, summary)
    return _checkpoint_items(connection, lo, hi)


def _plan_items(connection: sqlite3.Connection, lo: int, hi: int | None, summary: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    build_run_id = summary.get("build_run_id")
    if build_run_id:
        row = connection.execute(
            "SELECT payload, created_at FROM event_log WHERE kind='run_started' AND run_id=? ORDER BY sequence LIMIT 1", (build_run_id,)
        ).fetchone()
        if row is not None:
            items.append({"type": "envelope", "at": str(row["created_at"]), "data": _payload(row["payload"])})
    generation = summary.get("generation")
    if generation is not None:
        attempts = list(
            connection.execute(
                "SELECT attempt_id, generation, trigger, status, failure, proposal_count, started_at, finished_at "
                "FROM planner_attempts WHERE generation=? ORDER BY started_at",
                (generation,),
            )
        )
        items.extend({"type": "planner_attempt", "at": str(attempt["started_at"]), "data": _row_dict(attempt)} for attempt in attempts)
        proposals = list(
            connection.execute(
                "SELECT p.title, p.problem, p.hypothesis, p.expected_new_fact, p.validation, p.kind, p.status, "
                "p.rejection_reason, p.created_task_id, p.created_at "
                "FROM planner_proposals p JOIN planner_attempts a ON p.attempt_id=a.attempt_id "
                "WHERE a.generation=? ORDER BY p.created_at",
                (generation,),
            )
        )
        items.extend({"type": "proposal", "at": str(proposal["created_at"]), "data": _row_dict(proposal)} for proposal in proposals)
    items.extend(
        {"type": "planner_event", "kind": event["kind"], "at": event["at"], "data": event["data"]}
        for event in _event_rows(connection, PLAN_EVENT_KINDS, lo, hi)
    )
    items.sort(key=lambda item: str(item.get("at") or ""))
    return items


def _build_items(connection: sqlite3.Connection, lo: int, hi: int | None, summary: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    run_id = summary.get("build_run_id")
    if not run_id:
        return _event_rows(connection, ("tool_call", "tool_result", "context_compacted"), lo, hi)
    tool_results = {
        str(_payload(row["payload"]).get("call", {}).get("call_id")): _payload(row["payload"]).get("result")
        for row in connection.execute("SELECT payload FROM event_log WHERE kind='tool_result' AND run_id=?", (run_id,))
    }
    for row in connection.execute(
        "SELECT sequence, kind, payload, created_at FROM transcript WHERE run_id=? AND kind != 'react_history' ORDER BY sequence",
        (run_id,),
    ):
        kind = str(row["kind"])
        data = _payload(row["payload"])
        if kind == "provider_response":
            calls = []
            for call in data.get("tool_calls", []) if isinstance(data.get("tool_calls"), list) else []:
                call_id = str(call.get("call_id", ""))
                calls.append({**call, "result": tool_results.get(call_id)})
            items.append({"type": "assistant", "at": str(row["created_at"]), "data": {**data, "tool_calls": calls}})
        elif kind in {"context_warning", "context_limit", "time_warning"}:
            items.append({"type": "notice", "kind": kind, "at": str(row["created_at"]), "data": data})
        elif kind == "provider_error":
            items.append({"type": "error", "at": str(row["created_at"]), "data": data})
        else:
            items.append({"type": "step", "kind": kind, "at": str(row["created_at"]), "data": data})
    items.extend(
        {"type": "compaction", "at": event["at"], "data": event["data"]}
        for event in _event_rows(connection, ("context_compacted",), lo, hi)
    )
    items.sort(key=lambda item: str(item.get("at") or ""))
    return items


def _memory_items(connection: sqlite3.Connection, lo: int, hi: int | None, summary: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    run_id = summary.get("build_run_id")
    if run_id:
        memories = list(
            connection.execute(
                "SELECT kind, content, confidence, status, lifecycle_stage, scope, updated_at FROM memories WHERE source_run=? ORDER BY updated_at",
                (run_id,),
            )
        )
        items.extend({"type": "memory", "at": str(memory["updated_at"]), "data": _row_dict(memory)} for memory in memories)
    items.extend(
        {"type": "memory_event", "kind": event["kind"], "at": event["at"], "data": event["data"]}
        for event in _event_rows(connection, MEMORY_EVENT_KINDS, lo, hi)
    )
    items.sort(key=lambda item: str(item.get("at") or ""))
    return items


def _checkpoint_items(connection: sqlite3.Connection, lo: int, hi: int | None) -> list[dict[str, Any]]:
    return [
        {"type": event["kind"], "at": event["at"], "data": event["data"]}
        for event in _event_rows(connection, CHECKPOINT_EVENT_KINDS, lo, hi)
    ]
