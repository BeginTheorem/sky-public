"""Typed errors raised by the self-improvement gate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


class SelfImprovementError(RuntimeError):
    """Failure carrying an optional durable reason code.

    The reason code keeps a stale anchor apart from an ambiguous one: once
    tool-call transport drops the match count, both share the
    "patch anchor must match exactly once" prefix and text matching alone
    cannot separate them.
    """

    def __init__(
        self,
        message: str,
        *,
        reason_code: str = "",
        match_count: int | None = None,
        previous_proposal: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.match_count = match_count
        self.previous_proposal = dict(previous_proposal) if previous_proposal else None


class ProtectedPathWarning(SelfImprovementError):
    """A proposal touches the gate's own inputs and is warned on first sight.

    The deny is only a warning: the change is recorded as ``warned_protected``
    (its worktree is kept) and the model must re-submit the identical proposal.
    The identical fingerprint is then acknowledged and proceeds through the full
    gate. It is never a hard rejection, and a different diff gets a fresh
    warning.
    """

    def __init__(self, offenders: Sequence[str], fingerprint: str, message: str) -> None:
        super().__init__(message, reason_code="protected_path")
        self.offenders = list(offenders)
        self.fingerprint = fingerprint
