"""Channel contracts and the channel-agnostic owner service.

A Transport is only the delivery half (send text, optional keyboard markup);
everything that must behave identically on every channel -- recording an owner
answer through the single authority, queueing an owner message into the durable
inbox, rendering an outbox message in the owner's language -- lives in
OwnerChannelService.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

from skynet.core.owner_channel import answer_owner_question
from skynet.core.owner_messages import render_outbox_message
from skynet.core.time import utc_now


@runtime_checkable
class Transport(Protocol):
    """The delivery half of a channel (TelegramAPI, a test double, a console)."""

    def send(self, chat_id: int, text: str, markup: dict[str, Any] | None = None) -> None: ...


@dataclass(slots=True)
class OwnerChannelService:
    """Owner actions that must be the same on Telegram, WebUI and tools."""

    store: Any

    def answer_question(
        self, question_id: str, answer: str, *, source: str = "owner", enforce_options: bool = False
    ) -> dict[str, Any]:
        """Validate and record one owner answer; the same rules on every channel."""
        return answer_owner_question(self.store, question_id, answer, source=source, enforce_options=enforce_options)

    def ask_question(
        self,
        question: str,
        *,
        options: list[str] | None = None,
        ttl_seconds: float = 86_400.0,
        question_key: str | None = None,
    ) -> str:
        """Queue an owner question visible and answerable from ANY client.

        The durable question + outbox row is the shared client bus: Telegram and
        WebUI both render it (buttons for the closed option set) and both write
        their answer through ``answer_owner_question``. The caller does not name
        a channel; the owner answers wherever he sees the request first.
        """
        return str(
            self.store.ask_question(
                question,
                options=options,
                ttl_seconds=ttl_seconds,
                question_key=question_key,
            )
        )

    def submit_owner_message(self, text: str, *, source: str = "api") -> dict[str, Any]:
        """Queue one owner message into the durable inbox (the row Telegram/WebUI write)."""
        content = text.strip()
        if not content:
            raise ValueError("message must not be empty")
        event_id = str(uuid4())
        payload = {"text": content, "source": source}
        self.store.add_inbox_event(event_id, "user_message", payload)
        return {"id": event_id, "role": "user", "kind": "user_message", "text": content, "at": utc_now(), "payload": payload}

    @staticmethod
    def render(kind: str, payload: dict[str, Any]) -> str:
        """The owner-facing rendering of an outbox message."""
        return render_outbox_message(kind, payload)
