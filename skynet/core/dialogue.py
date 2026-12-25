"""Owner dialogue: durable questions and outbound messages.

The asynchronous half of the owner channel. A question is persisted and queued
for delivery, then the run continues on its own assumption; the answer arrives
in the owner conversation on a later wake and as a memory, so it survives the
interruption of the run that asked it. The default path never blocks. Passing
wait_seconds>0 opts into a bounded blocking wait; the run heartbeat is refreshed
while waiting so the watchdog stays calm.
"""

from __future__ import annotations

import contextlib
import time
from typing import Any

from skynet.core.chat import recent_groups
from skynet.providers.provider import Tool


class AskUserTool(Tool):
    """Ask the owner one bounded question; async by default, optionally waiting."""

    name = "ask_user"
    capability_kind = "write"

    # A bounded wait, not an unbounded one: the provider ladder plus a long block
    # used to exceed the watchdog window, so the cap keeps the run inside it and
    # the heartbeat is refreshed while waiting.
    MAX_WAIT_SECONDS = 600.0
    HEARTBEAT_INTERVAL_SECONDS = 20.0
    # 2s poll left an answered question sitting unread for up to two seconds;
    # a quarter-second poll answers promptly and costs one cheap SELECT per beat.
    POLL_INTERVAL_SECONDS = 0.25

    def __init__(self, store: Any, *, default_ttl_seconds: float = 86_400.0, max_open: int = 3) -> None:
        self.store = store
        self.default_ttl_seconds = default_ttl_seconds
        self.max_open = max_open
        self._stop_event: Any = None

    def set_stop_event(self, event: Any) -> None:
        """The runner's stop event, so SIGTERM ends a wait without an answer.

        The runner must call this once when it constructs the tool; until then
        only WatchdogTimeout can interrupt a wait.
        """
        self._stop_event = event

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Ask the owner a question when a decision is genuinely theirs. The question is "
                    "stored durably and pushed to the owner channel; the answer arrives later in the "
                    "owner conversation and as a memory. Non-blocking by default: wait_seconds=0 queues "
                    "the question and keeps working. Passing wait_seconds>0 blocks up to that long "
                    "for an answer; if none arrives, continue on your own explicit assumption and "
                    "record it. Write the question and its options to the owner in plain Russian, "
                    "referring to yourself in the feminine: short, self-contained, explain terms "
                    "in everyday words, no internal generation numbers, arXiv ids or tool names, "
                    "and state plainly what you need from him."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "minLength": 1, "maxLength": 2000},
                        "options": {
                            "type": "array",
                            "items": {"type": "string", "maxLength": 200},
                            "maxItems": 8,
                            "description": "Optional short choices the owner can pick from.",
                        },
                        "ttl_seconds": {"type": "number", "minimum": 60, "maximum": 604800},
                        "wait_seconds": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 600,
                            "description": "Wait this long for an answer before continuing (0 = do not wait).",
                        },
                    },
                    "required": ["question"],
                    "additionalProperties": False,
                },
            },
        }

    def execute(self, arguments: dict[str, Any], *, idempotency_key: str) -> dict[str, Any]:
        question = str(arguments.get("question", "")).strip()
        if not question:
            return {"ok": False, "error": "question must not be empty"}
        options = [str(item)[:200] for item in arguments.get("options", []) if str(item).strip()][:8]
        open_now = self.store.open_questions(limit=self.max_open + 1)
        if len(open_now) >= self.max_open:
            return {
                "ok": False,
                "error": f"too many open questions ({len(open_now)}); wait for an answer or proceed on your own assumption",
                "open_questions": [item["question"][:200] for item in open_now],
            }
        try:
            ttl = float(arguments.get("ttl_seconds", self.default_ttl_seconds))
        except (TypeError, ValueError):
            ttl = self.default_ttl_seconds
        # The schema declares [60, 604800]; enforce it here too, so a model
        # that bypasses the schema cannot park a question for a year.
        ttl = max(60.0, min(ttl, 604800.0))
        # The call identity travels with the question so a crash between the
        # outbox write and the effect commit cannot ask the owner twice
        # (arXiv:2608.01710v1; reproduced on a fresh store: 2 rows unpatched,
        # 1 patched).
        question_id = self.store.ask_question(
            question, options=options, ttl_seconds=ttl, question_key=idempotency_key or None
        )
        try:
            wait_seconds = max(0.0, min(float(arguments.get("wait_seconds", 0) or 0), self.MAX_WAIT_SECONDS))
        except (TypeError, ValueError):
            wait_seconds = 0.0
        if wait_seconds > 0:
            answered = self._wait_for_answer(question_id, wait_seconds)
            if answered is not None:
                return {
                    "ok": True,
                    "question_id": question_id,
                    "state": "answered",
                    "answer": answered["answer"],
                    "source": answered.get("source"),
                }
            if self._stop_event is not None and self._stop_event.is_set():
                return {
                    "ok": True,
                    "question_id": question_id,
                    "state": "cancelled",
                    "note": "the run was stopped while waiting; the question stays open for a later wake",
                }
            return {
                "ok": True,
                "question_id": question_id,
                "state": "expired_wait",
                "note": "no answer within the wait; proceed on an explicit assumption and record it",
            }
        return {
            "ok": True,
            "question_id": question_id,
            "state": "queued",
            "note": "the owner may answer later; do not wait for it, proceed and record the assumption you act on",
        }

    def _wait_for_answer(self, question_id: str, wait_seconds: float) -> dict[str, Any] | None:
        """Poll for an answer, refreshing the run heartbeat so the watchdog is calm."""
        deadline = time.monotonic() + wait_seconds
        last_beat = 0.0
        while time.monotonic() < deadline:
            answer = self.store.answer_for(question_id)
            if answer is not None:
                return answer
            if self._stop_event is not None and self._stop_event.is_set():
                return None
            now = time.monotonic()
            if now - last_beat >= self.HEARTBEAT_INTERVAL_SECONDS:
                run_id = self.store.state().active_run_id
                if run_id:
                    with contextlib.suppress(Exception):
                        self.store.touch_run(str(run_id), "waiting_for_user", progress=False)
                last_beat = now
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            # Poll at the interval, but never oversleep past the caller's wait:
            # a 2s sleep after a 0.05s budget turned a punctual timeout into a
            # two-second stall on every call.
            time.sleep(min(self.POLL_INTERVAL_SECONDS, remaining))
        return self.store.answer_for(question_id)


class ChatTool(Tool):
    """Read the owner conversation as groups closed by the organism's replies.

    ``groups=1`` is the current open group: owner messages sent after the last
    agent turn block. Replying through ``send_message_to_user`` or ``ask_user``
    closes the group automatically, so no explicit acknowledge marker is needed.
    """

    name = "chat"
    capability_kind = "read"

    DEFAULT_GROUPS = 1
    MAX_GROUPS = 20
    MAX_TEXT_CHARS = 2_000
    MAX_MESSAGES_PER_GROUP = 30
    MAX_TOTAL_MESSAGES = 80

    def __init__(self, store: Any) -> None:
        self.store = store

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Read the owner conversation history, grouped by your own replies. A group is the "
                    "owner messages followed by your turn (agent_message or user_question; consecutive "
                    "messages or questions form one block, the boundary is the last one). groups=1 "
                    "(default) returns only the current open group: owner messages sent after your "
                    "last reply, or an empty group when you already replied. groups=2 adds the previous "
                    "exchange and so on. Read-only; nothing is marked read or consumed."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "groups": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": self.MAX_GROUPS,
                            "description": "How many groups to return (default 1 = only new messages after your last reply).",
                        },
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
        }

    def execute(self, arguments: dict[str, Any], *, idempotency_key: str) -> dict[str, Any]:
        del idempotency_key
        try:
            count = int(arguments.get("groups", self.DEFAULT_GROUPS))
        except (TypeError, ValueError):
            count = self.DEFAULT_GROUPS
        count = max(1, min(count, self.MAX_GROUPS))
        raw_groups = recent_groups(self.store.connection, count)
        remaining = self.MAX_TOTAL_MESSAGES
        formatted_reversed: list[dict[str, Any]] = []
        truncated = False
        for group in reversed(raw_groups):
            if remaining <= 0:
                truncated = True
                break
            messages = list(group.get("messages", []))
            group_truncated = False
            if len(messages) > self.MAX_MESSAGES_PER_GROUP:
                messages = messages[-self.MAX_MESSAGES_PER_GROUP:]
                group_truncated = True
            if len(messages) > remaining:
                messages = messages[-remaining:]
                group_truncated = True
            remaining -= len(messages)
            formatted_messages: list[dict[str, Any]] = []
            for item in messages:
                entry: dict[str, Any] = {
                    "id": str(item.get("id", "")),
                    "role": str(item.get("role", "")),
                    "kind": str(item.get("kind", "")),
                    "text": str(item.get("text", ""))[: self.MAX_TEXT_CHARS],
                    "at": str(item.get("at", "")),
                }
                payload = item.get("payload")
                if isinstance(payload, dict) and item.get("kind") == "user_question":
                    options = payload.get("options")
                    if isinstance(options, list) and options:
                        entry["options"] = [str(option)[:200] for option in options[:8]]
                formatted_messages.append(entry)
            formatted_reversed.append({
                "closed": bool(group.get("closed", False)),
                "truncated": group_truncated,
                "messages": formatted_messages,
            })
        groups = list(reversed(formatted_reversed))
        current_open = next((group for group in groups if not group["closed"]), None)
        new_messages = 0
        if current_open is not None:
            new_messages = sum(1 for item in current_open["messages"] if item["role"] == "owner")
        return {
            "ok": True,
            "count": len(groups),
            "new_messages": new_messages,
            # Fewer groups than asked is not truncation: the conversation is
            # simply shorter than the request. Only real clipping flags it.
            "truncated": truncated,
            "groups": groups,
        }


class SendMessageToUserTool(Tool):
    """Send the owner a message without expecting a reply."""

    name = "send_message_to_user"
    capability_kind = "write"

    def __init__(self, store: Any) -> None:
        self.store = store

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Send the owner a message through the owner channel. Send it when you want to, "
                    "not on a schedule; do not use it for routine narration. Write to the owner in "
                    "natural Russian, referring to yourself in the feminine. Lead with the outcome "
                    "in one plain sentence; keep it short; explain terms in everyday words; do not "
                    "open with internal generation numbers, arXiv ids, code or tool names, and put "
                    "any technical details after the point. If you need something from him, say "
                    "exactly what and why. Write to a person, not as a log file."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "message": {"type": "string", "minLength": 1, "maxLength": 4000},
                        "severity": {"type": "string", "enum": ["info", "warning", "critical"]},
                    },
                    "required": ["message"],
                    "additionalProperties": False,
                },
            },
        }

    def execute(self, arguments: dict[str, Any], *, idempotency_key: str) -> dict[str, Any]:
        message = str(arguments.get("message", "")).strip()
        if not message:
            return {"ok": False, "error": "message must not be empty"}
        severity = str(arguments.get("severity", "info"))
        if severity not in {"info", "warning", "critical"}:
            severity = "info"
        # The outbox row is keyed by the call's effect key, not a fresh uuid.
        # `add_outbox` used to be called without `message_id`, so every call
        # minted a new `uuid4` and the row's identity was issuance-specific.
        # `capability_effects.idempotency_key` is `{run_id}:{step}:{call_id}`,
        # which `react.py` writes *after* the tool returns (react.py:429-433): a
        # crash in that window leaves the message queued and no cached result,
        # the resumed run re-issues the identical call, and a second row is
        # enqueued and later delivered - two owner messages for one semantic
        # action. Reproduced on a fresh store with this tool: 2 pending rows
        # unpatched, 1 with the key. The live ledger today is the latent state
        # (34 agent_message rows, 33 distinct payload idempotency_keys, 0
        # duplicates): the payload already records the semantic key, only the
        # row identity was issuance-specific. With the stable key the second
        # INSERT is ignored and the call returns the first row, so one message
        # per call identity (arXiv:2608.01710v1, semantic replay / durable
        # token-independent state).
        self.store.add_outbox(
            "agent_message",
            {"message": message[:4000], "severity": severity, "idempotency_key": idempotency_key},
            message_id=idempotency_key or None,
        )
        self.store.append_event("agent_message_queued", {"severity": severity, "message": message[:300]})
        return {"ok": True, "state": "queued"}
