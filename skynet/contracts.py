"""Stable contracts shared by the harness core, providers and extensions.

The tool and provider protocols used to live inside ``skynet.providers``: the
core imported its own tool contract from the provider package, and a plugin
author had to know that. Here they are interfaces a consumer can type against
without importing the implementation packages. ``providers.provider`` re-exports
everything under the old names, so existing imports keep working.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from skynet.core.models import ModelTurn
from skynet.core.storage import Storage as Storage

Message = dict[str, Any]

ToolSchema = dict[str, Any]

CAPABILITY_KINDS = frozenset({"read", "write"})


class LLMProvider(Protocol):
    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        tools: Sequence[ToolSchema] = (),
    ) -> ModelTurn:
        """Return one model turn.

        A per-call ``timeout_seconds`` override is deliberately *not* part of
        this contract: it is an optional capability. A provider that honours it
        sets ``accepts_timeout_override = True`` and widens its own signature;
        the fallback strike ladder checks that flag before passing the keyword.

        Forcing one tool is the same shape of contract: a provider that can honour
        ``tool_choice`` sets ``accepts_tool_choice = True`` and takes that keyword, and the caller
        checks the flag first. The closing turn uses it to be a call rather than prose.
        Requiring it here made every fake provider in the suite protocol-
        incompatible without changing behaviour.
        """
        ...


class Tool(Protocol):
    name: str

    @property
    def schema(self) -> ToolSchema:
        ...

    def execute(self, arguments: dict[str, object], *, idempotency_key: str) -> dict[str, object]:
        ...


def tool_capability(tool: object) -> str:
    """The declared capability of one tool: ``read`` when it declares none.

    The house convention (``react.py``) is that a tool without a kind is read;
    anything else must say exactly ``read`` or ``write``. The planning pass
    relies on that vocabulary, so a typo must fail at registration instead of
    silently making a writer look like a reader.
    """
    declared = getattr(tool, "capability_kind", "read")
    kind = str(declared or "read").strip().lower()
    if kind not in CAPABILITY_KINDS:
        raise ValueError(f"capability_kind must be one of {sorted(CAPABILITY_KINDS)}, got {declared!r}")
    return kind


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """One registered tool: the object plus the metadata the framework needs.

    ``families`` groups tools for the request-side catalogue (senses, memory,
    self-improvement); ``source`` names where the tool came from (``builtin``,
    ``mcp``, ``extension``, ``meta``) for diagnostics and collision reports.
    """

    name: str
    tool: Tool = field(repr=False)
    capability_kind: str | None = None
    families: tuple[str, ...] = ()
    source: str = "builtin"

    def capability(self) -> str:
        if self.capability_kind is not None:
            kind = str(self.capability_kind).strip().lower()
            if kind not in CAPABILITY_KINDS:
                raise ValueError(f"capability_kind must be one of {sorted(CAPABILITY_KINDS)}, got {self.capability_kind!r}")
            return kind
        return tool_capability(self.tool)
