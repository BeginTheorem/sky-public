"""Progress ledger and stagnation guard for one ReAct episode.

The loop guards in ``react.py`` are structural: a repeated model response
(``doom_loop``), a repeated dirty-worktree signature, the step budget. None of
them notices an agent that keeps issuing *different-looking* calls whose
results are identical or whose payloads fail: the exact-response fingerprint
is new, the step counter is still moving, and the episode burns its budget.
Progress-Aware Distillation (arXiv:2610.19439) names this failure "progress
stagnation", and Monitor-Generate-Verify (arXiv:2511.04341) argues the monitor
must sit before generation rather than after it.

This ledger is deterministic and model-free: each executed tool call produces
a receipt with its action signature and result signature. A call is productive
when it is a new action with a new result, or a successful state-changing
write; a failed call, a repeated read, or a repeated identical result is not.
After ``warning_steps`` consecutive unproductive calls the runner injects one
in-band warning; after ``stop_steps`` it closes the episode through the normal
Finish path, leaving the evidence already gathered intact.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


def _signature(value: Any) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        text = repr(value)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class ProgressReceipt:
    """One tool call's contribution to the episode's progress ledger."""

    tool: str
    action_signature: str
    result_signature: str
    ok: bool
    state_changing: bool
    productive: bool
    reason: str
    stagnant_steps: int


class ProgressLedger:
    """Track whether consecutive tool calls still produce new evidence."""

    def __init__(self, *, warning_steps: int = 4, stop_steps: int = 8) -> None:
        self.warning_steps = max(1, int(warning_steps))
        self.stop_steps = max(self.warning_steps, int(stop_steps))
        self._actions: set[str] = set()
        self._results: set[str] = set()
        self._stagnant = 0
        self._warned = False
        self.steps = 0
        self.productive_steps = 0

    @property
    def stagnant_steps(self) -> int:
        return self._stagnant

    def record(
        self,
        tool_name: str,
        arguments: Any,
        result: Any,
        *,
        capability_kind: str = "read",
    ) -> tuple[ProgressReceipt, str | None]:
        """Record one executed tool call; return its receipt and a decision.

        The decision is ``None`` for ordinary progress, ``"warn"`` once when the
        warning threshold is reached, and ``"stop"`` at the stop threshold.
        """
        action_signature = _signature({"tool": tool_name, "arguments": arguments})
        result_signature = _signature(result)
        repeated_action = action_signature in self._actions
        repeated_result = result_signature in self._results
        ok = bool(result.get("ok", True)) and not bool(result.get("policy_denied")) if isinstance(result, dict) else True
        state_changing = str(capability_kind) == "write" and ok
        if not ok:
            productive, reason = False, "failed"
        elif repeated_action and repeated_result:
            productive, reason = False, "repeated_action_and_result"
        elif repeated_action and not state_changing:
            productive, reason = False, "repeated_read_action"
        elif repeated_result and not state_changing:
            productive, reason = False, "repeated_result"
        else:
            productive = True
            reason = "state_change" if repeated_action else "novel_result"

        self._actions.add(action_signature)
        self._results.add(result_signature)
        self.steps += 1
        if productive:
            self.productive_steps += 1
            self._stagnant = 0
            self._warned = False
        else:
            self._stagnant += 1
        decision: str | None = None
        if self._stagnant >= self.stop_steps:
            decision = "stop"
        elif self._stagnant >= self.warning_steps and not self._warned:
            self._warned = True
            decision = "warn"
        receipt = ProgressReceipt(
            tool=tool_name,
            action_signature=action_signature,
            result_signature=result_signature,
            ok=ok,
            state_changing=state_changing,
            productive=productive,
            reason=reason,
            stagnant_steps=self._stagnant,
        )
        return receipt, decision


__all__ = ["ProgressLedger", "ProgressReceipt"]
