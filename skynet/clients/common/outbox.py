"""Channel-neutral outbox contracts and integration delivery sinks."""

from __future__ import annotations

import json
from pathlib import Path
from time import sleep
from typing import Protocol
from urllib import error, request

from skynet.core.store import StateStore


class OutboxRateLimitError(RuntimeError):
    def __init__(self, retry_after: float) -> None:
        self.retry_after = max(1.0, float(retry_after))
        super().__init__(f"transport rate limit; retry after {self.retry_after:g}s")


class OutboxDeferredError(RuntimeError):
    """A rate limit deferred a message instead of failing it."""

    def __init__(self, retry_after: float) -> None:
        self.retry_after = max(1.0, float(retry_after))
        super().__init__(f"deferred by rate limit; retry after {self.retry_after:g}s")


class Transport(Protocol):
    def send(self, text: str) -> None: ...


def deliver_to_jsonl(store: StateStore, path: str | Path, limit: int = 50) -> int:
    """Deliver claimed messages to a local append-only integration boundary."""
    messages = store.claim_outbox(limit)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    delivered = 0
    with target.open("a", encoding="utf-8") as stream:
        for message in messages:
            try:
                stream.write(json.dumps(message, ensure_ascii=False) + "\n")
                stream.flush()
                store.mark_outbox_delivered(message["message_id"])
                delivered += 1
            except OSError as exc:
                store.mark_outbox_failed(message["message_id"], str(exc))
    return delivered


def deliver_to_http(
    store: StateStore,
    url: str,
    *,
    api_key: str = "",
    limit: int = 50,
    timeout_seconds: float = 15.0,
    retries: int = 2,
    backoff_seconds: float = 1.0,
) -> int:
    """Deliver claimed messages to an idempotent HTTP integration boundary."""
    delivered = 0
    for message in store.claim_outbox(limit):
        body = json.dumps(message, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Idempotency-Key": message["message_id"]}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = request.Request(url, data=body, headers=headers, method="POST")
        try:
            for attempt in range(max(0, retries) + 1):
                try:
                    with request.urlopen(req, timeout=timeout_seconds) as response:
                        if not 200 <= response.status < 300:
                            raise OSError(f"HTTP {response.status}")
                    store.mark_outbox_delivered(message["message_id"])
                    delivered += 1
                    break
                except (error.HTTPError, error.URLError, TimeoutError, OSError):
                    if attempt >= retries:
                        raise
                    sleep(min(backoff_seconds * (2**attempt), 30.0))
        except (error.HTTPError, error.URLError, TimeoutError, OSError) as exc:
            store.mark_outbox_failed(message["message_id"], str(exc))
    return delivered
