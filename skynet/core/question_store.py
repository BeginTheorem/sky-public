"""Owner question rows: durable questions, answers and expiry.

Split out of StateStore; the repository calls back into the store for events,
outbox delivery, transactions and memory consolidation. StateStore keeps thin
delegating wrappers for its public API.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import timedelta
from typing import Any
from uuid import uuid4

from skynet.core.time import utc_datetime_now, utc_now


class QuestionRepository:
    def __init__(self, owner: Any) -> None:
        self._owner = owner

    @property
    def connection(self) -> sqlite3.Connection:
        return self._owner.connection

    def ask_question(
        self,
        question: str,
        *,
        options: list[str] | None = None,
        run_id: str | None = None,
        task_id: str | None = None,
        goal_id: str | None = None,
        ttl_seconds: float = 86_400.0,
        question_key: str | None = None,
    ) -> str:
        """Persist a question to the owner and queue it for delivery.

        Durable before anything else: a question that only exists in a prompt is
        lost the moment the run is interrupted. Delivery rides the existing
        outbox lease path, so there is still exactly one transport.

        `question_key` is the CALL identity (`{run_id}:{step}:{call_id}`), and it
        makes the whole call replayable. `react.py` writes `capability_effects`
        only after the tool returns, so a crash in that window leaves the owner's
        question queued with no cached result; the resumed run re-issues the
        identical call and, with a fresh uuid4 as the key, asked the owner the
        same question twice - reproduced with the real tool on a fresh store:
        2 `user_questions` rows and 2 `user_question` outbox rows unpatched, 1
        patched. This is the same crash-duplication cell as the owner message
        (arXiv:2608.01710v1), where the row identity must be the call's durable
        identity rather than a fresh issuance.

        The call identity is NOT the row id. `telegram.bot.handle_answer` routes
        `/answer <8-char prefix>` and reports an ambiguous prefix as an error, and
        every call in one run shares the `{run_id}:` prefix - measured: two calls
        from run 40c694f7 both render as `40c694f7` - so reusing the key as the id
        would make the owner unable to answer either question. The id is derived
        from the key instead (`ask-{sha256(key)[:16]}`), which is stable across
        the replay and distinct per call.
        """

        question_id = f"ask-{hashlib.sha256(question_key.encode()).hexdigest()[:16]}" if question_key else str(uuid4())
        now_dt = utc_datetime_now()
        inserted = self.connection.execute(
            "INSERT OR IGNORE INTO user_questions(question_id, run_id, task_id, goal_id, question, options, status, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 'open', ?, ?)",
            (
                question_id,
                run_id,
                task_id,
                goal_id,
                question,
                json.dumps(options or [], ensure_ascii=False),
                utc_now(),
                (now_dt + timedelta(seconds=max(1.0, ttl_seconds))).isoformat().replace("+00:00", "Z"),
            ),
        ).rowcount
        if not inserted:
            # A replay of the same call: the row is already durable and queued, so
            # this is not a new question and must not announce or queue one.
            return question_id
        self._owner.append_event(
            "question_asked",
            {"question_id": question_id, "question": question[:500], "options": options or []},
            run_id,
        )
        self._owner.add_outbox(
            "user_question",
            {"question_id": question_id, "question": question, "options": options or [], "expires_at": (now_dt + timedelta(seconds=max(1.0, ttl_seconds))).isoformat().replace("+00:00", "Z")},
            message_id=question_key,
        )
        return question_id

    def answer_question(self, question_id: str, answer: str, *, source: str = "owner") -> bool:
        """Record an owner answer; returns False when the question is unknown or closed.

        The answer is also consolidated into a durable `user_dialogue` memory: the
        run that asked the question is usually long gone, so the answer only
        reaches a later wake through the memory index. A refused (already closed)
        answer writes nothing. The status flip, the event and the consolidation
        share one transaction: a failure in consolidation must not leave the
        question answered with no durable record of the answer.
        """
        with self._owner.transaction():
            row = self.connection.execute(
                "SELECT question, status FROM user_questions WHERE question_id=?", (question_id,)
            ).fetchone()
            if row is None or str(row["status"]) != "open":
                return False
            self.connection.execute(
                "UPDATE user_questions SET status='answered', answered_at=?, answer=?, source=? WHERE question_id=?",
                (utc_now(), answer, source, question_id),
            )
            self._owner.append_event("question_answered", {"question_id": question_id, "source": source, "answer": answer[:500]})
            self._owner.consolidate(
                f"owner_dialogue:{question_id}",
                [{
                    "kind": "user_dialogue",
                    "content": f"Owner answered the question '{str(row['question']).strip()}' with: {answer.strip()} (source={source})",
                    "confidence": 0.9,
                }],
            )
        return True

    def question_status(self, question_id: str) -> str | None:
        """Current status of one owner question, or None when the id is unknown."""
        row = self.connection.execute("SELECT status FROM user_questions WHERE question_id=?", (question_id,)).fetchone()
        return str(row["status"]) if row is not None else None

    def consume_question(self, question_id: str) -> bool:
        """Mark an answered approval as spent so a replay cannot reuse it."""
        cursor = self.connection.execute(
            "UPDATE user_questions SET status='consumed' WHERE question_id=? AND status='answered'",
            (question_id,),
        )
        return cursor.rowcount > 0

    def answer_for(self, question_id: str) -> dict[str, Any] | None:
        """The recorded answer, if the question has been answered."""
        row = self.connection.execute(
            "SELECT question_id, question, answer, answered_at, source FROM user_questions "
            "WHERE question_id=? AND status='answered'",
            (question_id,),
        ).fetchone()
        return dict(row) if row else None

    def open_questions(self, limit: int = 10, *, expire: bool = True) -> list[dict[str, Any]]:
        """Open questions, expiring the ones past their deadline.

        An expired question is not an error: the organism is expected to proceed
        on its own assumption, which is why the envelope says so explicitly.
        """
        now = utc_now()
        if expire:
            self.connection.execute(
                "UPDATE user_questions SET status='expired' WHERE status='open' AND expires_at <= ?", (now,)
            )
        rows = self.connection.execute(
            "SELECT question_id, question, options, status, created_at, expires_at, answered_at, answer "
            "FROM user_questions WHERE status='open' ORDER BY created_at LIMIT ?",
            (max(1, limit),),
        ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            try:
                item["options"] = json.loads(item["options"])
            except (TypeError, json.JSONDecodeError):
                item["options"] = []
            result.append(item)
        return result
