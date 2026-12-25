"""One bounded parse-then-re-ask loop shared by Finish, Memory and Planner.

Each phase asks the model for one structured answer. When the reply cannot be
parsed, the harness owes the model a specific corrective re-ask before giving
up: the attempt budget (``MAX_MODEL_REASKS``), the correction wording and the
"stop when the budget or the deadline is spent" rule used to be three separate
loops with three chances to drift. This module owns that loop; phases supply
only their provider call, their parser and the few phase-specific hooks
(reconnaissance rounds, custom wording, events).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from skynet.core.model_contracts import MAX_MODEL_REASKS, corrective_reask_instruction
from skynet.core.models import ModelTurn
from skynet.providers.provider import Message


@dataclass(frozen=True)
class ReaskOutcome[T]:
    value: T | None
    error: Exception | None
    attempts: int
    last_turn: ModelTurn | None


def structured_call[T](
    *,
    phase: str,
    send: Callable[[list[Message], bool, int], ModelTurn],
    parse: Callable[[ModelTurn], T],
    messages: list[Message],
    max_reasks: int = MAX_MODEL_REASKS,
    deadline: float | None = None,
    tools_available: bool = False,
    contract: str = "",
    before_parse: Callable[[list[Message], ModelTurn], tuple[list[Message], ModelTurn] | None] | None = None,
    reask_instruction: Callable[[int, ModelTurn, Exception], str] | None = None,
    build_correction: Callable[[list[Message], ModelTurn, str], list[Message]] | None = None,
    on_reask: Callable[[int, ModelTurn, Exception, str], None] | None = None,
    on_failure: Callable[[int, ModelTurn, Exception], None] | None = None,
) -> ReaskOutcome[T]:
    """Ask for one parseable turn, re-asking at most ``max_reasks`` times.

    ``send(messages, correction_round, attempt_no)`` performs one provider call:
    ``correction_round`` is true for the forced re-ask (phases that scout with
    tools send no tool schemas then). Provider exceptions propagate unchanged;
    only parse failures (``TypeError``/``ValueError``) are re-asked.
    ``before_parse`` lets the planner fold reconnaissance rounds into the same
    loop: it returns the new ``(messages, turn)`` after executing tools, or
    ``None`` to parse the current turn now.
    """
    correction_round = False
    attempt = 0
    while True:
        attempt += 1
        turn = send(messages, correction_round, attempt)
        correction_round = False
        if before_parse is not None:
            while (advanced := before_parse(messages, turn)) is not None:
                messages, turn = advanced
        try:
            value = parse(turn)
        except (TypeError, ValueError) as exc:
            if attempt > max_reasks or (deadline is not None and time.monotonic() >= deadline):
                if on_failure is not None:
                    on_failure(attempt, turn, exc)
                return ReaskOutcome(None, exc, attempt, turn)
            if reask_instruction is not None:
                instruction = reask_instruction(attempt, turn, exc)
            else:
                instruction = (
                    corrective_reask_instruction(
                        phase=phase,
                        tool_calls=turn.tool_calls,
                        parser_error=str(exc)[:300],
                        tools_available=tools_available,
                    )
                    + contract
                )
            if on_reask is not None:
                on_reask(attempt, turn, exc, instruction)
            if build_correction is not None:
                messages = build_correction(messages, turn, instruction)
            else:
                messages = [*messages, {"role": "assistant", "content": turn.text}, {"role": "user", "content": instruction}]
            correction_round = True
            continue
        return ReaskOutcome(value, None, attempt, turn)
