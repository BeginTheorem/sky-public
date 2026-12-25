"""One bounded model request that names a cycle, the way a chat titles a thread.

The WebUI showed every cycle as "Session #N". The owner asked for a real name, so
at the start of each cycle the reactor makes one extra, bounded request to the
chain -- the same short, non-patient strike the planner and the memory loop use --
and records the reply as a ``session_named`` event. The WebUI then reads it and
shows "4. NASDAQ Composite" instead of "Session #4", keeping the ordinal on the
left.

The request is best-effort by construction: it runs on a worker thread with its
own deadline, and any failure (a dead chain, an unreadable reply, a timeout) falls
back to the intention title the envelope already carries. A cycle is never held up
by naming it. It is opt-in: ``SKYNET_SESSION_NAMING=1`` turns it on (the deployed
instance sets it in ``config/skynet.env``), and the default path is unchanged.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from collections.abc import Mapping
from typing import Any, cast

from skynet.core.models import ModelTurn
from skynet.providers.provider import LLMProvider, Message

_IN_FLIGHT = threading.Lock()

log = logging.getLogger("skynet.core.session_title")

MAX_TITLE_CHARS = 60
DEFAULT_TIMEOUT_SECONDS = 60.0
# The reply is a few words, but a reasoning rung burns its completion budget on
# hidden reasoning before any visible text: at 64 tokens the nvidia rungs stopped
# at the ceiling with no content, were read as response-quality failures, and the
# ladder fell through four rungs (measured: 117s for one name). 1024 leaves room
# and still answers in ~4s.
MAX_OUTPUT_TOKENS = 1024

SYSTEM = (
    "You name work sessions the way a chat names a thread. Reply with JSON only: "
    '{"title": "..."}. The title is two to five concrete words, in the language of the '
    "task, with no quotes, no trailing period and no prefix such as 'Session'."
)


def naming_enabled() -> bool:
    """Whether the reactor asks the chain to name a cycle.

    Off unless ``SKYNET_SESSION_NAMING`` is set truthy: the request adds one model
    call to every cycle, which is the owner's deliberate choice, so the deployed
    instance turns it on in ``config/skynet.env`` and the default path stays as it
    was (the test suite scripts its providers by call order).
    """
    return os.getenv("SKYNET_SESSION_NAMING", "").strip().lower() in {"1", "true", "yes", "on"}


def naming_timeout_seconds() -> float:
    """The wall-clock bound on the naming request; a malformed value falls back."""
    try:
        return max(1.0, float(os.getenv("SKYNET_SESSION_NAMING_TIMEOUT", str(DEFAULT_TIMEOUT_SECONDS))))
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS


def first_clause(text: str) -> str:
    """The first clause of an intention title: a name, not a sentence.

    One rule for the naming pass and the WebUI's fallback: the separator list
    used to be copied in ``session_view._short_title``.
    """
    for separator in (" -- ", " — ", ". ", ": "):
        if separator in text:
            text = text.split(separator, 1)[0]
            break
    return text.strip()


def build_messages(intention: Mapping[str, Any] | None, selected_work: Mapping[str, Any] | None) -> list[Message]:
    """The request that asks for a name, from the work the cycle just selected."""
    work = selected_work or {}
    task = work.get("task") if isinstance(work.get("task"), Mapping) else {}
    goal = work.get("goal") if isinstance(work.get("goal"), Mapping) else {}
    context = {
        "intention": dict(intention or {}),
        "task": (task or {}).get("title"),
        "goal": (goal or {}).get("title"),
    }
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
    ]


def parse_title(text: str, max_chars: int = MAX_TITLE_CHARS) -> str | None:
    """The single short title inside a model reply, or ``None`` when there is none."""
    if not text:
        return None
    candidate = text.strip()
    if candidate.startswith(("{", "[")):
        # A reply that opens like JSON must parse as one, or it is not a title:
        # a truncated object is a failed request, not a name that starts with "{".
        start, end = candidate.find("{"), candidate.rfind("}")
        data: Any = None
        if start != -1 and end > start:
            try:
                data = json.loads(candidate[start : end + 1])
            except (ValueError, TypeError):
                data = None
        if not isinstance(data, Mapping) or not isinstance(data.get("title"), str):
            return None
        candidate = data["title"]
    candidate = candidate.strip().strip("\"'").strip()
    if not candidate:
        return None
    candidate = candidate.splitlines()[0].strip().rstrip(".")
    if len(candidate) < 2:
        return None
    return candidate[:max_chars]


def fallback_title(intention: Mapping[str, Any] | None, selected_work: Mapping[str, Any] | None, max_chars: int = MAX_TITLE_CHARS) -> str:
    """The name to use when the request cannot answer: the envelope's own title."""
    title = str((intention or {}).get("title") or "").strip()
    if not title:
        work = selected_work or {}
        task = work.get("task") if isinstance(work.get("task"), Mapping) else {}
        title = str((task or {}).get("title") or "").strip()
    title = first_clause(title)
    return title[:max_chars].strip() or "session"


def propose_session_title(
    provider: LLMProvider,
    intention: Mapping[str, Any] | None,
    selected_work: Mapping[str, Any] | None,
    *,
    timeout_seconds: float | None = None,
    max_chars: int = MAX_TITLE_CHARS,
) -> str:
    """One bounded request for a cycle name, with the fallback baked in.

    Never raises: the caller is the lifecycle owner and a name is decoration. The
    provider call runs on a worker thread so a slow rung cannot hold the cycle; a
    stuck call is abandoned (the thread is a daemon) and the fallback is returned.
    """
    messages = build_messages(intention, selected_work)
    fallback = fallback_title(intention, selected_work, max_chars)
    deadline = naming_timeout_seconds() if timeout_seconds is None else timeout_seconds
    # One naming request in flight per process: a timed-out worker used to stay
    # alive inside provider.complete, and every further cycle started another
    # one. The lock is released when the worker really finishes, not on timeout.
    if not _IN_FLIGHT.acquire(blocking=False):
        return fallback
    result: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)

    def complete() -> None:
        try:
            if getattr(provider, "supports_call_deadline", False):
                turn = cast(Any, provider.complete)(messages, max_tokens=MAX_OUTPUT_TOKENS, deadline=time.monotonic() + max(0.1, deadline))
            else:
                turn = provider.complete(messages, max_tokens=MAX_OUTPUT_TOKENS)
            result.put(("ok", turn))
        except BaseException as exc:  # a naming request must never take the cycle down
            result.put(("error", exc))
        finally:
            _IN_FLIGHT.release()

    worker = threading.Thread(target=complete, name="skynet-session-title", daemon=True)
    worker.start()
    worker.join(max(0.1, deadline))
    if worker.is_alive():
        log.info("session naming timed out after %.1fs; using the intention title", deadline)
        return fallback
    try:
        kind, value = result.get_nowait()
    except queue.Empty:
        return fallback
    if kind != "ok" or not isinstance(value, ModelTurn):
        log.info("session naming failed (%s); using the intention title", kind)
        return fallback
    return parse_title(value.text or "", max_chars) or fallback
