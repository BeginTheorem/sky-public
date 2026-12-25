"""One authority for answering an owner question across every channel.

The WebUI buttons, the Telegram text command and the runtime each carried their
own copy of "is this question still open, is it expired, must the answer match
an option": three sources of truth for one rule set. This module is that rule
set; a channel supplies only the transport-specific envelope (inbox row,
message text, button markup).
"""

from __future__ import annotations

import json
from typing import Any

from skynet.core.time import utc_now


def validate_owner_answer(store: Any, question_id: str, answer: str, *, enforce_options: bool = True) -> dict[str, Any] | None:
    """Return an error result when the answer cannot be recorded, else ``None``."""
    row = store.connection.execute(
        "SELECT status, options, expires_at FROM user_questions WHERE question_id=?",
        (question_id,),
    ).fetchone()
    if row is None:
        return {"ok": False, "error": "unknown question", "status": "unknown"}
    if str(row["status"]) != "open":
        return {"ok": False, "error": "question is already closed", "status": "closed", "question_status": str(row["status"])}
    if str(row["expires_at"] or "") <= utc_now():
        return {"ok": False, "error": "question has expired", "status": "expired"}
    if enforce_options:
        try:
            options = json.loads(row["options"]) if row["options"] else []
        except (TypeError, ValueError):
            options = []
        if isinstance(options, list) and options and answer not in [str(item) for item in options]:
            return {"ok": False, "error": "answer must match one of the question options", "status": "invalid"}
    return None


def answer_owner_question(store: Any, question_id: str, answer: str, *, source: str, enforce_options: bool = True) -> dict[str, Any]:
    """Validate and record one owner answer; the same rules on every channel.

    ``enforce_options`` is true for button-driven channels (the answer must be
    one of the offered values) and false for a free-text command line, where
    the owner may say more than the two-button vocabulary -- meaning is still
    decided by the approval check, not by the text.
    """
    refusal = validate_owner_answer(store, question_id, answer, enforce_options=enforce_options)
    if refusal is not None:
        return refusal
    if not store.answer_question(question_id, answer, source=source):
        return {"ok": False, "error": "question is already closed", "status": "closed"}
    return {"ok": True}
