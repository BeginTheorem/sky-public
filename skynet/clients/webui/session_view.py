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
from collections.abc import Sequence
from typing import Any

from skynet.core.session_title import first_clause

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

# A session name is short by contract (see ``skynet.core.session_title``); the fallback
# is the envelope's intention title, which can be a sentence, so both are capped.
SESSION_TITLE_CHARS = 90


def _short_title(text: str) -> str:
    """The first clause of an intention title, capped: a name, not a sentence."""
    return first_clause(text)[:SESSION_TITLE_CHARS]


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


DEFAULT_SESSIONS_LIMIT = 100


def list_sessions(connection: sqlite3.Connection, *, limit: int | None = DEFAULT_SESSIONS_LIMIT) -> list[dict[str, Any]]:
    """Recent cycles, newest first; the running one is ``current`` with id 0.

    Each summary costs ~10 queries, and the archive is eternal: summarizing
    every session ever made turned the 15-second WebUI poll into a linear scan
    of the whole history. ``limit`` keeps the newest N sessions (the running
    one included); ``None`` returns all of them for an explicit export.
    """
    checkpoints = _checkpoint_rows(connection)
    previous = 0
    if limit is not None and limit > 0 and len(checkpoints) + 1 > limit:
        checkpoints = checkpoints[-(limit - 1):]
        if checkpoints:
            before = connection.execute(
                "SELECT MAX(sequence) AS s FROM event_log WHERE kind='checkpoint' AND sequence < ?",
                (int(checkpoints[0]["sequence"]),),
            ).fetchone()
            previous = int(before["s"]) if before is not None and before["s"] is not None else 0
    sessions: list[dict[str, Any]] = []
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
    # Counts via SQL: len(_items(...)) materialized every tab's full timeline
    # (transcript rows, tool results, memories) just to count them.
    summary["counts"] = {tab: _count_items(connection, tab, lo, hi, summary) for tab in TABS}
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
    page_items = _paged_items(connection, tab, lo, hi, summary, limit=limit, offset=offset)
    return {"session": summary, "tab": tab, "total": _count_items(connection, tab, lo, hi, summary), "offset": offset, "items": page_items}


def _events_by_sequence(connection: sqlite3.Connection, sequences: Sequence[int]) -> dict[int, dict[str, Any]]:
    unique = sorted({int(item) for item in sequences})
    if not unique:
        return {}
    marks = ",".join("?" for _ in unique)
    rows = connection.execute(
        f"SELECT sequence, run_id, kind, payload, created_at FROM event_log WHERE sequence IN ({marks})",
        unique,
    ).fetchall()
    return {
        int(row["sequence"]): {
            "sequence": int(row["sequence"]),
            "run_id": row["run_id"],
            "kind": str(row["kind"]),
            "data": _payload(row["payload"]),
            "at": str(row["created_at"]),
        }
        for row in rows
    }


def _page_keys(
    connection: sqlite3.Connection, tab: str, lo: int, hi: int | None, summary: dict[str, Any], *, limit: int, offset: int
) -> list[tuple[str, int, int, str, int]]:
    """The lightweight (at, rank, ord, source, ref) keys of one page of one tab.

    Each branch keeps its source's own ordering inside a rank; the outer ORDER
    BY at, rank, ord reproduces the stable Python sort `_items` used after
    concatenating sources (equal timestamps keep the rank order).
    """
    branches: list[str] = []
    params: list[Any] = []
    if tab == "plan":
        build_run_id = summary.get("build_run_id")
        if build_run_id:
            branches.append(
                "SELECT at, rank, ord, src, ref FROM ("
                "SELECT created_at AS at, 0 AS rank, sequence AS ord, 'envelope' AS src, sequence AS ref "
                "FROM event_log WHERE kind='run_started' AND run_id=? ORDER BY sequence LIMIT 1)"
            )
            params.append(build_run_id)
        generation = summary.get("generation")
        if generation is not None:
            branches.append(
                "SELECT started_at AS at, 1 AS rank, rowid AS ord, 'attempt' AS src, rowid AS ref "
                "FROM planner_attempts WHERE generation=?"
            )
            params.append(generation)
            branches.append(
                "SELECT p.created_at AS at, 2 AS rank, p.rowid AS ord, 'proposal' AS src, p.rowid AS ref "
                "FROM planner_proposals p JOIN planner_attempts a ON p.attempt_id=a.attempt_id WHERE a.generation=?"
            )
            params.append(generation)
        marks = ",".join("?" for _ in PLAN_EVENT_KINDS)
        sql = (
            f"SELECT created_at AS at, 3 AS rank, sequence AS ord, 'event' AS src, sequence AS ref "
            f"FROM event_log WHERE kind IN ({marks}) AND sequence > ?"
        )
        params.extend(PLAN_EVENT_KINDS)
        params.append(lo)
        if hi is not None:
            sql += " AND sequence <= ?"
            params.append(hi)
        branches.append(sql)
    elif tab == "build":
        run_id = summary.get("build_run_id")
        if not run_id:
            sql = (
                "SELECT created_at AS at, 0 AS rank, sequence AS ord, 'raw_event' AS src, sequence AS ref "
                "FROM event_log WHERE kind IN ('tool_call','tool_result','context_compacted') AND sequence > ?"
            )
            if hi is not None:
                sql += " AND sequence <= ?"
            params.append(lo)
            if hi is not None:
                params.append(hi)
            # Without a build run id the old `_items` returned these events in
            # sequence order; sorting by `at` reordered them when timestamps
            # were not monotonic.
            query = f"SELECT at, rank, ord, src, ref FROM ({sql}) ORDER BY ord ASC LIMIT ? OFFSET ?"
            rows = connection.execute(query, (*params, max(0, int(limit)), max(0, int(offset)))).fetchall()
            return [(str(row["at"]), int(row["rank"]), int(row["ord"]), str(row["src"]), int(row["ref"])) for row in rows]
        branches.append(
            "SELECT created_at AS at, 0 AS rank, sequence AS ord, 'transcript' AS src, sequence AS ref "
            "FROM transcript WHERE run_id=? AND kind != 'react_history'"
        )
        params.append(run_id)
        sql = (
            "SELECT created_at AS at, 1 AS rank, sequence AS ord, 'compaction' AS src, sequence AS ref "
            "FROM event_log WHERE kind='context_compacted' AND sequence > ?"
        )
        params.append(lo)
        if hi is not None:
            sql += " AND sequence <= ?"
            params.append(hi)
        branches.append(sql)
    elif tab == "memory":
        run_id = summary.get("build_run_id")
        if run_id:
            branches.append(
                "SELECT updated_at AS at, 0 AS rank, rowid AS ord, 'memory' AS src, rowid AS ref "
                "FROM memories WHERE source_run=?"
            )
            params.append(run_id)
        marks = ",".join("?" for _ in MEMORY_EVENT_KINDS)
        sql = (
            f"SELECT created_at AS at, 1 AS rank, sequence AS ord, 'event' AS src, sequence AS ref "
            f"FROM event_log WHERE kind IN ({marks}) AND sequence > ?"
        )
        params.extend(MEMORY_EVENT_KINDS)
        params.append(lo)
        if hi is not None:
            sql += " AND sequence <= ?"
            params.append(hi)
        branches.append(sql)
    else:
        marks = ",".join("?" for _ in CHECKPOINT_EVENT_KINDS)
        sql = (
            f"SELECT created_at AS at, 0 AS rank, sequence AS ord, 'event' AS src, sequence AS ref "
            f"FROM event_log WHERE kind IN ({marks}) AND sequence > ?"
        )
        params.extend(CHECKPOINT_EVENT_KINDS)
        params.append(lo)
        if hi is not None:
            sql += " AND sequence <= ?"
            params.append(hi)
        branches.append(sql)
        # Checkpoints are shown in sequence order (no timestamp re-sort).
        query = f"SELECT at, rank, ord, src, ref FROM ({' UNION ALL '.join(branches)}) ORDER BY ord LIMIT ? OFFSET ?"
        rows = connection.execute(query, (*params, max(0, int(limit)), max(0, int(offset)))).fetchall()
        return [(str(row["at"]), int(row["rank"]), int(row["ord"]), str(row["src"]), int(row["ref"])) for row in rows]
    query = (
        f"SELECT at, rank, ord, src, ref FROM ({' UNION ALL '.join(branches)}) "
        "ORDER BY at ASC, rank ASC, ord ASC LIMIT ? OFFSET ?"
    )
    rows = connection.execute(query, (*params, max(0, int(limit)), max(0, int(offset)))).fetchall()
    return [(str(row["at"] or ""), int(row["rank"]), int(row["ord"]), str(row["src"]), int(row["ref"])) for row in rows]


def _plan_details(connection: sqlite3.Connection, keys: Sequence[tuple[str, int, int, str, int]]) -> dict[tuple[str, int], dict[str, Any]]:
    details: dict[tuple[str, int], dict[str, Any]] = {}
    sources = (
        (
            "attempt",
            "SELECT rowid AS _rid, attempt_id, generation, trigger, status, failure, proposal_count, started_at, finished_at "
            "FROM planner_attempts WHERE rowid IN ({marks})",
        ),
        (
            "proposal",
            "SELECT p.rowid AS _rid, p.title, p.problem, p.hypothesis, p.expected_new_fact, p.validation, p.kind, p.status, "
            "p.rejection_reason, p.created_task_id, p.created_at FROM planner_proposals p WHERE p.rowid IN ({marks})",
        ),
    )
    for src, template in sources:
        refs = sorted({ref for _at, _r, _o, key_src, ref in keys if key_src == src})
        if not refs:
            continue
        marks = ",".join("?" for _ in refs)
        for row in connection.execute(template.format(marks=marks), refs):
            details[(src, int(row["_rid"]))] = {key: row[key] for key in row.keys() if key != "_rid"}  # noqa: SIM118
    return details


def _tool_results_by_call(connection: sqlite3.Connection, run_id: str, call_ids: Sequence[str]) -> dict[str, Any]:
    tool_results: dict[str, Any] = {}
    if not call_ids:
        return tool_results
    unique_calls = sorted(set(call_ids))
    call_marks = ",".join("?" for _ in unique_calls)
    for row in connection.execute(
        "SELECT payload FROM event_log WHERE kind='tool_result' AND run_id=? "
        f"AND json_extract(payload, '$.call.call_id') IN ({call_marks})",
        (run_id, *unique_calls),
    ):
        payload = _payload(row["payload"])
        raw_call = payload.get("call")
        call: dict[str, Any] = raw_call if isinstance(raw_call, dict) else {}
        if call.get("call_id") is not None:
            tool_results[str(call.get("call_id"))] = payload.get("result")
    return tool_results


def _transcript_item(kind: str, data: dict[str, Any], at: str, tool_results: dict[str, Any]) -> dict[str, Any]:
    if kind == "provider_response":
        calls = []
        for call in data.get("tool_calls", []) if isinstance(data.get("tool_calls"), list) else []:
            call_id = str(call.get("call_id", ""))
            calls.append({**call, "result": tool_results.get(call_id)})
        return {"type": "assistant", "at": at, "data": {**data, "tool_calls": calls}}
    if kind in {"context_warning", "context_limit", "time_warning"}:
        return {"type": "notice", "kind": kind, "at": at, "data": data}
    if kind == "provider_error":
        return {"type": "error", "at": at, "data": data}
    return {"type": "step", "kind": kind, "at": at, "data": data}


def _build_details(
    connection: sqlite3.Connection, keys: Sequence[tuple[str, int, int, str, int]], run_id: str | None
) -> dict[tuple[str, int], dict[str, Any]]:
    details: dict[tuple[str, int], dict[str, Any]] = {}
    transcript_refs = sorted({ref for _at, _r, _o, src, ref in keys if src == "transcript"})
    if not (run_id and transcript_refs):
        return details
    marks = ",".join("?" for _ in transcript_refs)
    rows = list(
        connection.execute(
            f"SELECT sequence, kind, payload, created_at FROM transcript WHERE sequence IN ({marks}) ORDER BY sequence",
            transcript_refs,
        )
    )
    call_ids: list[str] = []
    decoded: dict[int, tuple[str, dict[str, Any], str]] = {}
    for row in rows:
        kind = str(row["kind"])
        data = _payload(row["payload"])
        decoded[int(row["sequence"])] = (kind, data, str(row["created_at"]))
        if kind == "provider_response" and isinstance(data.get("tool_calls"), list):
            for call in data["tool_calls"]:
                call_id = str(call.get("call_id", ""))
                if call_id:
                    call_ids.append(call_id)
    tool_results = _tool_results_by_call(connection, run_id, call_ids)
    for sequence, (kind, data, at) in decoded.items():
        details[("transcript", sequence)] = _transcript_item(kind, data, at, tool_results)
    return details


def _memory_details(connection: sqlite3.Connection, keys: Sequence[tuple[str, int, int, str, int]]) -> dict[tuple[str, int], dict[str, Any]]:
    details: dict[tuple[str, int], dict[str, Any]] = {}
    memory_refs = sorted({ref for _at, _r, _o, src, ref in keys if src == "memory"})
    if not memory_refs:
        return details
    marks = ",".join("?" for _ in memory_refs)
    for row in connection.execute(
        "SELECT rowid AS _rid, kind, content, confidence, status, lifecycle_stage, scope, updated_at "
        f"FROM memories WHERE rowid IN ({marks})",
        memory_refs,
    ):
        item_data = {key: row[key] for key in row.keys() if key != "_rid"}  # noqa: SIM118
        details[("memory", int(row["_rid"]))] = {"type": "memory", "at": str(row["updated_at"]), "data": item_data}
    return details


def _page_item(
    tab: str,
    src: str,
    ref: int,
    events: dict[int, dict[str, Any]],
    details: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any] | None:
    if src == "envelope":
        event = events.get(ref)
        return {"type": "envelope", "at": event["at"], "data": event["data"]} if event is not None else None
    if src == "attempt":
        item = details.get(("attempt", ref))
        return {"type": "planner_attempt", "at": str(item["started_at"]), "data": item} if item is not None else None
    if src == "proposal":
        item = details.get(("proposal", ref))
        return {"type": "proposal", "at": str(item["created_at"]), "data": item} if item is not None else None
    if src == "event":
        event = events.get(ref)
        if event is None:
            return None
        if tab == "plan":
            return {"type": "planner_event", "kind": event["kind"], "at": event["at"], "data": event["data"]}
        if tab == "memory":
            return {"type": "memory_event", "kind": event["kind"], "at": event["at"], "data": event["data"]}
        return {"type": event["kind"], "at": event["at"], "data": event["data"]}
    if src == "compaction":
        event = events.get(ref)
        return {"type": "compaction", "at": event["at"], "data": event["data"]} if event is not None else None
    if src == "raw_event":
        return events.get(ref)
    if src in {"transcript", "memory"}:
        return details.get((src, ref))
    return None


def _paged_items(
    connection: sqlite3.Connection, tab: str, lo: int, hi: int | None, summary: dict[str, Any], *, limit: int, offset: int
) -> list[dict[str, Any]]:
    """One page of a tab's timeline without materializing the whole tab."""
    keys = _page_keys(connection, tab, lo, hi, summary, limit=limit, offset=offset)
    if not keys:
        return []
    event_refs = [ref for _at, _rank, _ord, src, ref in keys if src in {"event", "envelope", "compaction", "raw_event"}]
    events = _events_by_sequence(connection, event_refs)
    if tab == "plan":
        details = _plan_details(connection, keys)
    elif tab == "build":
        details = _build_details(connection, keys, summary.get("build_run_id"))
    elif tab == "memory":
        details = _memory_details(connection, keys)
    else:
        details = {}
    page: list[dict[str, Any]] = []
    for _at, _rank, _ord, src, ref in keys:
        item = _page_item(tab, src, ref, events, details)
        if item is not None:
            page.append(item)
    return page


def _count_events(connection: sqlite3.Connection, kinds: Sequence[str], lo: int, hi: int | None) -> int:
    marks = ",".join("?" for _ in kinds)
    sql = f"SELECT COUNT(*) FROM event_log WHERE kind IN ({marks}) AND sequence > ?"
    params: list[Any] = [*kinds, lo]
    if hi is not None:
        sql += " AND sequence <= ?"
        params.append(hi)
    row = connection.execute(sql, params).fetchone()
    return int(row[0]) if row is not None else 0


def _count_items(connection: sqlite3.Connection, tab: str, lo: int, hi: int | None, summary: dict[str, Any]) -> int:
    """Cheap per-tab item count matching ``_items`` without building the lists."""
    if tab == "plan":
        total = 0
        build_run_id = summary.get("build_run_id")
        if build_run_id:
            row = connection.execute(
                "SELECT 1 FROM event_log WHERE kind='run_started' AND run_id=? ORDER BY sequence LIMIT 1", (build_run_id,)
            ).fetchone()
            total += 1 if row is not None else 0
        generation = summary.get("generation")
        if generation is not None:
            row = connection.execute("SELECT COUNT(*) FROM planner_attempts WHERE generation=?", (generation,)).fetchone()
            total += int(row[0]) if row is not None else 0
            row = connection.execute(
                "SELECT COUNT(*) FROM planner_proposals p JOIN planner_attempts a ON p.attempt_id=a.attempt_id WHERE a.generation=?",
                (generation,),
            ).fetchone()
            total += int(row[0]) if row is not None else 0
        return total + _count_events(connection, PLAN_EVENT_KINDS, lo, hi)
    if tab == "build":
        run_id = summary.get("build_run_id")
        if not run_id:
            return _count_events(connection, ("tool_call", "tool_result", "context_compacted"), lo, hi)
        row = connection.execute(
            "SELECT COUNT(*) FROM transcript WHERE run_id=? AND kind != 'react_history'", (run_id,)
        ).fetchone()
        return (int(row[0]) if row is not None else 0) + _count_events(connection, ("context_compacted",), lo, hi)
    if tab == "memory":
        total = 0
        run_id = summary.get("build_run_id")
        if run_id:
            row = connection.execute("SELECT COUNT(*) FROM memories WHERE source_run=?", (run_id,)).fetchone()
            total += int(row[0]) if row is not None else 0
        return total + _count_events(connection, MEMORY_EVENT_KINDS, lo, hi)
    return _count_events(connection, CHECKPOINT_EVENT_KINDS, lo, hi)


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
