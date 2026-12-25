"""One bounded provider call over a daemon worker, shared by short-budget callers.

The memory loop, the planner and session naming each wrote their own
queue + daemon thread + join(deadline) wrapper, with three slightly different
error contracts. This is that wrapper once: the worker runs the call, the
caller's wall-clock deadline bounds the wait, and a chain that advertises
``supports_call_deadline`` receives the deadline so it stops striking after the
caller has already given up.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Sequence
from typing import Any, cast

from skynet.providers.provider import LLMProvider, Message, ToolSchema


def call_with_deadline(
    provider: LLMProvider,
    messages: Sequence[Message],
    *,
    deadline: float,
    max_tokens: int,
    tools: Sequence[ToolSchema] = (),
    thread_name: str = "skynet-bounded-provider",
) -> tuple[str, object]:
    """Run one provider call bounded by a monotonic ``deadline``.

    Returns ``("ok", ModelTurn)``, ``("error", exception)`` or ``("timeout", None)``.
    An over-running worker is a daemon and is left to finish on its own; the
    deadline passed to a chain-aware provider keeps that orphan from striking
    further providers for nobody.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return ("timeout", None)
    result_queue: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)

    def complete() -> None:
        try:
            if getattr(provider, "supports_call_deadline", False):
                turn = cast(Any, provider.complete)(messages, max_tokens=max_tokens, tools=tools, deadline=deadline)
            else:
                turn = provider.complete(messages, max_tokens=max_tokens, tools=tools)
            result_queue.put(("ok", turn))
        except BaseException as exc:
            result_queue.put(("error", exc))

    worker = threading.Thread(target=complete, name=thread_name, daemon=True)
    worker.start()
    worker.join(remaining)
    if worker.is_alive():
        return ("timeout", None)
    try:
        return result_queue.get_nowait()
    except queue.Empty:
        return ("timeout", None)
