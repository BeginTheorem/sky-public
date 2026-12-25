"""The owner conversation log, grouped by the organism's own replies.

The dialogue is one chronological stream: owner messages live in ``inbox``
(``user_message`` / ``user_answer``) and the organism's turns in ``outbox``
(``agent_message`` / ``user_question``). A group is the owner messages that
follow the previous organism turn block plus that block itself; consecutive
organism messages or questions form one block, and the boundary is its last
message. The trailing owner messages after the last organism block are the
current open group -- what the owner has said since the organism last replied.
Replying closes the group automatically; there is no read or acknowledged flag
to forget.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

OWNER_INBOX_KINDS = ("user_message", "user_answer")
AGENT_OUTBOX_KINDS = ("agent_message", "user_question")
DEFAULT_HISTORY_LIMIT = 500
MAX_HISTORY_LIMIT = 5000


def _text(payload: dict[str, Any]) -> str:
    for key in ("text", "answer", "message", "question"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def conversation_messages(
    connection: sqlite3.Connection, *, limit: int = DEFAULT_HISTORY_LIMIT, include_all_outbox: bool = False
) -> list[dict[str, Any]]:
    """Return the owner/organism dialogue in chronological order.

    ``alert`` and other machinery outbox kinds are deliberately excluded by
    default: the conversation is the owner talking to the organism, not the
    harness reporting to the owner. The WebUI passes ``include_all_outbox=True``
    to show the full outbox (alerts included) in the owner chat, rendered by
    ``render_outbox_message``. Both tables are read; timestamps order the union,
    at an equal timestamp the owner's message precedes the reply (a question
    comes before its answer), and rowid breaks the remaining ties.
    """
    try:
        capped = max(1, int(limit))
    except (TypeError, ValueError):
        capped = DEFAULT_HISTORY_LIMIT
    owner_marks = ",".join("?" * len(OWNER_INBOX_KINDS))
    outbox_sql = (
        "SELECT 'agent' AS role, rowid AS seq, message_id AS id, kind, payload, "
        "COALESCE(created_at, '') AS created_at FROM outbox "
    )
    params: tuple[Any, ...]
    if include_all_outbox:
        params = (*OWNER_INBOX_KINDS, capped)
    else:
        agent_marks = ",".join("?" * len(AGENT_OUTBOX_KINDS))
        outbox_sql += f"WHERE kind IN ({agent_marks}) "
        params = (*OWNER_INBOX_KINDS, *AGENT_OUTBOX_KINDS, capped)
    sql = (
        "SELECT * FROM ("
        "SELECT 'owner' AS role, rowid AS seq, event_id AS id, kind, payload, "
        "COALESCE(created_at, '') AS created_at FROM inbox "
        f"WHERE kind IN ({owner_marks}) "
        "UNION ALL "
        + outbox_sql
        + "ORDER BY created_at DESC, role ASC, seq DESC LIMIT ?"
        ") ORDER BY created_at ASC, role DESC, seq ASC"
    )
    try:
        rows = connection.execute(sql, params).fetchall()
    except sqlite3.Error:
        return []
    return [_normalize_row(row) for row in rows]


def _normalize_row(row: sqlite3.Row) -> dict[str, Any]:
    try:
        payload = json.loads(row["payload"] or "{}")
    except (TypeError, ValueError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {"value": str(payload)}
    return {
        "id": str(row["id"]),
        "role": str(row["role"]),
        "kind": str(row["kind"]),
        "text": _text(payload),
        "at": str(row["created_at"]),
        "payload": payload,
    }


def group_conversation(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split a chronological log into groups closed by organism turn blocks.

    Consecutive organism messages/questions are one block. The final group is
    always the open group: its messages are the owner input that has not been
    answered yet, and it is empty when the organism had the last word.
    """
    groups: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    index = 0
    while index < len(messages):
        item = messages[index]
        if item.get("role") == "owner":
            current.append(item)
            index += 1
            continue
        while index < len(messages) and messages[index].get("role") == "agent":
            current.append(messages[index])
            index += 1
        groups.append({"closed": True, "messages": current})
        current = []
    groups.append({"closed": False, "messages": current})
    return groups


def open_owner_messages(
    connection: sqlite3.Connection, *, limit: int = 50
) -> list[dict[str, Any]]:
    """Owner messages sent after the organism's last reply block, oldest first.

    The boundary is the newest agent turn block; querying by its timestamp keeps
    this cheap enough to run at every ReAct step boundary. The comparison is
    inclusive (>=): timestamps have second resolution, and an owner message
    written in the same second as the reply must not be silently classified as
    answered -- re-showing an answered message is recoverable, losing a new one
    deadlocks the dialogue until the next reply that never comes.
    """
    owner_marks = ",".join("?" * len(OWNER_INBOX_KINDS))
    agent_marks = ",".join("?" * len(AGENT_OUTBOX_KINDS))
    try:
        last_agent = connection.execute(
            f"SELECT COALESCE(MAX(created_at), '') AS last_at FROM outbox WHERE kind IN ({agent_marks})",
            AGENT_OUTBOX_KINDS,
        ).fetchone()
        boundary = str(last_agent["last_at"]) if last_agent is not None else ""
        rows = connection.execute(
            "SELECT 'owner' AS role, rowid AS seq, event_id AS id, kind, payload, "
            f"COALESCE(created_at, '') AS created_at FROM inbox WHERE kind IN ({owner_marks}) "
            "AND COALESCE(created_at, '') >= ? ORDER BY created_at ASC, rowid ASC LIMIT ?",
            (*OWNER_INBOX_KINDS, boundary, max(1, int(limit))),
        ).fetchall()
    except sqlite3.Error:
        return []
    return [_normalize_row(row) for row in rows]


def unanswered_owner_count(connection: sqlite3.Connection) -> int:
    """How many owner messages wait for a reply after the last agent block."""
    return len(open_owner_messages(connection, limit=MAX_HISTORY_LIMIT))


def recent_groups(
    connection: sqlite3.Connection, count: int = 1
) -> list[dict[str, Any]]:
    """The last ``count`` groups, oldest first, including the open group."""
    capped = max(1, min(int(count), 20))
    messages = conversation_messages(connection, limit=max(DEFAULT_HISTORY_LIMIT, capped * 50))
    groups = group_conversation(messages)
    return groups[-capped:]


__all__ = [
    "AGENT_OUTBOX_KINDS",
    "OWNER_INBOX_KINDS",
    "conversation_messages",
    "group_conversation",
    "open_owner_messages",
    "recent_groups",
    "unanswered_owner_count",
]
