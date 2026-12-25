"""Telegram delivery: keyboard markup, the bot transport and the outbox drainer."""

from __future__ import annotations

import logging
from collections.abc import Callable
from time import monotonic, sleep
from typing import Any

from skynet.clients.common.outbox import OutboxDeferredError, OutboxRateLimitError, Transport
from skynet.clients.telegram.ui import question_keyboard
from skynet.core.owner_messages import render_outbox_message
from skynet.core.store import StateStore

log = logging.getLogger("skynet.clients.telegram.outbox")

TELEGRAM_MESSAGE_LIMIT = 4096
DEFAULT_BATCH = 5
DEFAULT_MAX_ATTEMPTS = 5
DEFAULT_BACKLOG_LIMIT = 20
DEFAULT_RATE_LIMIT_CAP = 60.0
RATE_LIMIT_RETRIES = 1
BACKLOG_SUPPRESS_ERROR = "suppressed: backlog limit"
DEFERRED_ERROR = "deferred: rate-limit window"


def markup_for_outbox(kind: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    """The keyboard a delivered message carries, when it has one worth carrying.

    Only a queued question gets buttons: its options are a closed set, so a tap is an
    answer rather than a guess. Alerts and reports stay plain text — there is nothing the
    owner could usefully tap, and a decorative keyboard is noise on a phone.
    """
    if kind != "user_question":
        return None
    options = payload.get("options")
    return question_keyboard(str(payload.get("question_id", "")), options if isinstance(options, list) else [])


class TelegramTransport:
    """Deliver outbox text through the bot's existing HTTP/proxy layer."""

    def __init__(self, api: Any, chat_id: int, *, limit: int = TELEGRAM_MESSAGE_LIMIT) -> None:
        self.api = api
        self.chat_id = chat_id
        self.limit = limit

    def send(self, text: str) -> None:
        from skynet.clients.telegram.bot import chunk_html, redact

        for part in chunk_html(redact(text), self.limit):
            try:
                self.api.call(
                    "sendMessage",
                    {"chat_id": self.chat_id, "text": part, "parse_mode": "HTML"},
                )
            except Exception as exc:
                retry_after = getattr(exc, "retry_after", None)
                if retry_after is not None:
                    raise OutboxRateLimitError(float(retry_after)) from exc
                raise

    def send_markup(self, text: str, markup: dict[str, Any]) -> None:
        """Same delivery, with a keyboard attached to the last chunk.

        The keyboard must ride the *final* chunk: a keyboard only lives on the message it
        is attached to, and earlier chunks are plain prose.
        """
        from skynet.clients.telegram.bot import chunk_html, redact

        parts = chunk_html(redact(text), self.limit)
        for position, part in enumerate(parts):
            payload: dict[str, Any] = {"chat_id": self.chat_id, "text": part, "parse_mode": "HTML"}
            if position == len(parts) - 1:
                payload["reply_markup"] = markup
            try:
                self.api.call("sendMessage", payload)
            except Exception as exc:
                retry_after = getattr(exc, "retry_after", None)
                if retry_after is not None:
                    raise OutboxRateLimitError(float(retry_after)) from exc
                raise


class OutboxDrainer:
    """Bounded, rate-limited delivery of the outbox to a single transport.

    The bot owns the token and the poll loop, so it also owns this projection:
    the drainer never schedules itself and never touches the lifecycle.
    """

    def __init__(
        self,
        store: StateStore,
        transport: Transport,
        *,
        batch: int = DEFAULT_BATCH,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backlog_limit: int = DEFAULT_BACKLOG_LIMIT,
        enabled: bool = True,
        sleep: Callable[[float], None] = sleep,
        rate_limit_cap: float = DEFAULT_RATE_LIMIT_CAP,
        block_on_rate_limit: bool = True,
    ) -> None:
        self.store = store
        self.transport = transport
        self.batch = max(1, batch)
        self.max_attempts = max(1, max_attempts)
        self.backlog_limit = max(0, backlog_limit)
        self.enabled = enabled
        self._sleep = sleep
        self.rate_limit_cap = max(0.0, rate_limit_cap)
        # A 429 describes the channel, not the message, and drain() is called
        # synchronously from the single-threaded poll loop. Sleeping here stalls
        # the owner's next command for the whole flood window while the queue it
        # waits for is already paused; the deferral path below and the post-window
        # probe deliver the same messages without holding the caller.
        self.block_on_rate_limit = bool(block_on_rate_limit)
        self._backlog_checked = False
        self._rate_limited_until = 0.0

    def drain(self) -> int:
        # Two consumers used to race for the same lease; reconcile any alert
        # whose message already left the queue before sending anything new.
        try:
            self.store.reconcile_delivered_alerts()
        except Exception:
            log.exception("alert reconciliation failed")
        if not self.enabled:
            return 0
        if not self._backlog_checked:
            self._backlog_checked = True
            self._suppress_backlog()
        if not self._rate_limit_window_open():
            # The flood-wait window is still running. Sending anything now only
            # deepens the refusal, so the queue is left untouched and a drain
            # costs zero requests; the probe below runs once the window expires.
            return 0
        if self._rate_limited_until > 0:
            return self._probe_after_rate_limit()
        delivered = 0
        claimed = self.store.claim_outbox(limit=self.batch)
        for position, message in enumerate(claimed):
            if position and not self._rate_limit_window_open():
                # The channel met this batch with an unannounced flood wait.
                # The message that discovered it already paused the queue for
                # the whole window; attempting the rest would spend one request
                # each to learn the same refusal and leave them claimed in
                # `delivering` for a lease. Return the untouched tail instead.
                for leftover in claimed[position:]:
                    self._defer(str(leftover.get("message_id", "")))
                break
            if self._deliver(message):
                delivered += 1
        return delivered

    def _rate_limit_window_open(self) -> bool:
        """True when sending may be attempted at all."""
        return monotonic() >= self._rate_limited_until

    def _rate_limit_pause(self, retry_after: float) -> None:
        """Postpone the whole queue for one Telegram flood-wait window.

        Telegram's `retry_after` describes the channel, not the message that
        happened to hit it. Treating it as a per-message failure burned one unit
        of every queued message's attempt budget per drain cycle, so a sustained
        flood wait dead-lettered the owner's alerts although nothing was wrong
        with them. Meanwhile the window is remembered and every send is skipped;
        a single probe request per window measures when the refusal has passed,
        so a long refusal costs one request per window instead of one per message
        per poll.
        """
        delay = min(max(float(retry_after), 1.0), self.rate_limit_cap)
        self._rate_limited_until = max(self._rate_limited_until, monotonic() + delay)

    def _probe_after_rate_limit(self) -> int:
        """Try exactly one queued message once the flood-wait window has expired."""
        if self._rate_limited_until <= 0:
            return 0
        for message in self.store.claim_outbox(limit=1):
            message_id = str(message.get("message_id", ""))
            kind = str(message.get("kind", "unknown"))
            payload = message.get("payload")
            if not isinstance(payload, dict):
                payload = {"raw": payload}
            if not self._attempt_send(message_id, kind, payload, consume_attempt=False, log_label="probe"):
                return 0
            # The channel accepted a send again: leave the flood-wait state so the
            # next drain returns to full batch delivery instead of probing.
            self._rate_limited_until = 0.0
            return 1
        return 0

    def _attempt_send(
        self,
        message_id: str,
        kind: str,
        payload: dict[str, Any],
        *,
        consume_attempt: bool = True,
        log_label: str = "delivery",
    ) -> bool:
        """Send one claimed message and record the outcome; True when it left the queue.

        Shared by the normal batch path and the single post-flood-wait probe: the two
        differ only in whether an attempt is consumed and in who gets the log line.
        """
        try:
            self._send_with_rate_limit(
                render_outbox_message(kind, payload),
                consume_attempt=consume_attempt,
                markup=markup_for_outbox(kind, payload),
            )
        except OutboxDeferredError:
            self._defer(message_id)
            return False
        except Exception as exc:
            state = self.store.mark_outbox_failed(message_id, str(exc), max_attempts=self.max_attempts)
            log.warning(
                "outbox %s failed id=%s kind=%s state=%s error=%s",
                log_label, message_id, kind, state, exc,
            )
            if state == "dead":
                self._dead_letter(message_id, kind, str(exc))
            return False
        self._mark_delivered(message_id, kind, payload)
        return True

    def _mark_delivered(self, message_id: str, kind: str, payload: dict[str, Any]) -> None:
        try:
            self.store.mark_outbox_delivered(message_id)
        except Exception:
            log.exception("outbox mark-delivered failed id=%s", message_id)
            return
        if kind == "alert":
            alert_id = payload.get("alert_id")
            if isinstance(alert_id, str) and alert_id:
                try:
                    self.store.mark_alert_delivered(alert_id, "telegram")
                except Exception:
                    log.exception("alert mark-delivered failed id=%s", alert_id)

    def _defer(self, message_id: str) -> None:
        """Return a claimed message to `pending` without spending an attempt.

        ``claim`` increments ``attempts``; a message Telegram refused for a
        channel-wide reason must not pay for that, or the dead-letter cap expires
        while the message itself is still perfectly deliverable.
        """
        try:
            with self.store.transaction():
                self.store.connection.execute(
                    "UPDATE outbox SET delivery_state='pending', claimed_at=NULL, last_error=?, "
                    "attempts=CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END "
                    "WHERE message_id=? AND delivery_state='delivering'",
                    (DEFERRED_ERROR, message_id),
                )
        except Exception:
            log.warning("outbox defer failed id=%s", message_id, exc_info=True)

    def _suppress_backlog(self) -> None:
        if self.backlog_limit <= 0:
            return
        # Questions to the owner and critical alerts are never the thing that
        # gets dropped to make room: FIFO suppression used to kill exactly the
        # oldest pending rows, which is where a critical alert sits.
        pending_count = int(
            self.store.connection.execute(
                "SELECT COUNT(*) FROM outbox WHERE delivery_state='pending' AND kind != 'user_question' "
                "AND NOT (kind = 'alert' AND json_extract(payload, '$.severity') = 'critical')"
            ).fetchone()[0]
        )
        surplus = pending_count - self.backlog_limit
        if surplus <= 0:
            return
        suppressed = self.store.claim_outbox(limit=surplus, protect_critical=True)
        count = 0
        for message in suppressed:
            self.store.mark_outbox_failed(message["message_id"], BACKLOG_SUPPRESS_ERROR, max_attempts=1)
            count += 1
        if not count:
            return
        log.warning("outbox backlog suppressed count=%s limit=%s", count, self.backlog_limit)
        self.store.append_event("outbox_backlog_suppressed", {"count": count, "limit": self.backlog_limit})
        self.store.raise_alert(
            "outbox_backlog",
            {"suppressed": count, "limit": self.backlog_limit},
            severity="warning",
            dedup_key="outbox-backlog",
        )

    def _deliver(self, message: dict[str, Any]) -> bool:
        message_id = str(message.get("message_id", ""))
        kind = str(message.get("kind", "unknown"))
        payload = message.get("payload")
        if not isinstance(payload, dict):
            payload = {"raw": payload}
        return self._attempt_send(message_id, kind, payload)

    def _send_with_rate_limit(self, text: str, *, consume_attempt: bool = True, markup: dict[str, Any] | None = None) -> None:
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            try:
                # A transport that cannot carry a keyboard still gets the text: the
                # prompt says which buttons the message *would* have, and a fake or
                # older transport keeps working unchanged.
                send_with_markup = getattr(self.transport, "send_markup", None)
                if markup is not None and callable(send_with_markup):
                    send_with_markup(text, markup)
                else:
                    self.transport.send(text)
                return
            except OutboxRateLimitError as exc:
                self._rate_limit_pause(exc.retry_after)
                if not consume_attempt or not self.block_on_rate_limit:
                    # The probe measures the window with a single request; the
                    # configured non-blocking mode hands the whole penalty to the
                    # window plus that probe. Either way a blocking sleep here
                    # would stall the poll loop for the length of the flood wait.
                    raise OutboxDeferredError(exc.retry_after) from exc
                if attempt >= RATE_LIMIT_RETRIES:
                    # The channel's limit outlasted our retries: defer instead of
                    # raising the raw rate-limit error, which _deliver caught as a
                    # generic failure and spent one of the message's attempts on.
                    raise OutboxDeferredError(exc.retry_after) from exc
                delay = min(max(float(exc.retry_after), 1.0), self.rate_limit_cap)
                log.warning("outbox rate limited; sleeping %.1fs", delay)
                self._sleep(delay)

    def _dead_letter(self, message_id: str, kind: str, error: str) -> None:
        try:
            self.store.append_event("outbox_dead_letter", {"message_id": message_id, "kind": kind, "error": error})
            self.store.raise_alert(
                "outbox_dead_letter",
                {"message_id": message_id, "kind": kind, "error": error},
                severity="critical",
                dedup_key=f"outbox-dead:{kind}",
            )
        except Exception:
            log.exception("outbox dead-letter escalation failed id=%s", message_id)
