"""In-process subscribers over the durable event log.

``event_log`` in SQLite stays the source of truth; EventBus is a notification
path for modules that need to react to an appended event in the same process
without polling. Subscriber failures are logged and isolated: a faulty listener
must never break the append that caused it or suppress the other listeners.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from threading import Lock
from typing import Any

log = logging.getLogger("skynet.core.event_bus")

Subscriber = Callable[[str, dict[str, Any]], None]


class EventBus:
    """Synchronous publish/subscribe keyed by event kind (``"*"`` = all kinds)."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._subscribers: dict[str, list[Subscriber]] = {}

    def subscribe(self, kind: str, callback: Subscriber) -> Callable[[], None]:
        """Register ``callback(kind, payload)``; returns an unsubscribe callable."""
        with self._lock:
            self._subscribers.setdefault(kind, []).append(callback)

        def unsubscribe() -> None:
            with self._lock:
                listeners = self._subscribers.get(kind, [])
                if callback in listeners:
                    listeners.remove(callback)
                if not listeners:
                    self._subscribers.pop(kind, None)

        return unsubscribe

    def publish(self, kind: str, payload: dict[str, Any]) -> None:
        """Deliver an event to the kind-specific subscribers, then the wildcard ones."""
        with self._lock:
            callbacks = [*self._subscribers.get(kind, []), *self._subscribers.get("*", [])]
        for callback in callbacks:
            try:
                callback(kind, payload)
            except Exception:
                log.warning("event subscriber failed for kind=%s", kind, exc_info=True)

    def subscriber_count(self, kind: str | None = None) -> int:
        with self._lock:
            if kind is None:
                return sum(len(items) for items in self._subscribers.values())
            return len(self._subscribers.get(kind, []))
