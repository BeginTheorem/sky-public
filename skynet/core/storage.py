"""Storage protocols: the interfaces a durable backend implements.

The framework treats persistence as a set of narrow protocols rather than one
concrete StateStore class, so tests can substitute one repository at a time
and a different backend can implement the same surface. StateStore satisfies
every protocol; the schema itself stays owned by the store.
"""

from __future__ import annotations

import sqlite3
from contextlib import AbstractContextManager
from typing import Any, Protocol, runtime_checkable

from skynet.core.models import RunRecord, RunStatus


@runtime_checkable
class EventStore(Protocol):
    def append_event(self, kind: str, payload: dict[str, Any], run_id: str | None = None) -> int: ...

    def recent_run_events(self, run_id: str, limit: int | None = 20) -> list[dict[str, Any]]: ...


@runtime_checkable
class RunStore(Protocol):
    def create_run(self, run: RunRecord) -> None: ...

    def finish_run(self, run_id: str, status: RunStatus) -> None: ...

    def run_result(self, run_id: str) -> dict[str, Any] | None: ...


@runtime_checkable
class OutboxStore(Protocol):
    def add_outbox(self, kind: str, payload: dict[str, Any], message_id: str | None = None) -> str: ...

    def pending_outbox(self, limit: int = 50) -> list[dict[str, Any]]: ...

    def mark_outbox_delivered(self, message_id: str) -> None: ...


@runtime_checkable
class QuestionStore(Protocol):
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
    ) -> str: ...

    def answer_question(self, question_id: str, answer: str, *, source: str = "owner") -> bool: ...

    def open_questions(self, limit: int = 10, *, expire: bool = True) -> list[dict[str, Any]]: ...


@runtime_checkable
class EffectStore(Protocol):
    def effect(self, key: str) -> dict[str, Any] | None: ...

    def record_effect(self, key: str, capability: str, arguments_hash: str, result: dict[str, Any], status: str) -> None: ...

    def effect_reapplied_runs(self, capability: str, arguments_hash: str, *, exclude_run_id: str) -> list[str]: ...


@runtime_checkable
class MemoryStoreProtocol(Protocol):
    def remember_memory(
        self,
        content: str,
        *,
        kind: str = "observation",
        confidence: float = 0.6,
        pinned: bool = False,
        source_run: str | None = None,
        evidence: str | None = None,
        lifecycle_stage: str = "raw",
        scope: str = "thread",
        trust_source: str = "agent",
    ) -> str: ...

    def search_memories(
        self,
        query: str,
        limit: int = 20,
        *,
        include_inactive: bool = False,
        lifecycle_stage: str | None = None,
        scope: str | None = None,
    ) -> list[dict[str, Any]]: ...

    def pinned_memories(self, limit: int = 32) -> list[dict[str, Any]]: ...


@runtime_checkable
class Storage(
    EventStore,
    RunStore,
    OutboxStore,
    QuestionStore,
    EffectStore,
    MemoryStoreProtocol,
    Protocol,
):
    """One durable backend that satisfies every repository protocol."""

    def transaction(self) -> AbstractContextManager[sqlite3.Connection]: ...

    def close(self) -> None: ...
