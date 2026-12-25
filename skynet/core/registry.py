"""The tool registry: one named surface instead of hand-built dicts.

The tool mapping used to be assembled by hand in three places (``Reactor``,
``cli``, ``plan_toolset``) with ad-hoc name checks. A registry makes the
surface explicit: ``register`` refuses a silent redefinition unless the caller
asks for it, ``select`` filters by capability or family, and the registry is
itself the ``Mapping`` the runner and the meta tools consume.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from skynet.contracts import Tool, ToolSpec, tool_capability


class ToolRegistry(Mapping[str, Tool]):
    """Named tools with conflict detection and capability-based selection."""

    def __init__(self, specs: Iterable[ToolSpec] = ()) -> None:
        self._specs: dict[str, ToolSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: ToolSpec, *, override: bool = False) -> None:
        if not isinstance(spec.name, str) or not spec.name.strip():
            raise ValueError("a tool needs a non-empty name")
        if spec.name in self._specs and not override:
            raise ValueError(f"tool name collision: {spec.name!r} is already registered (override=True replaces it)")
        # Validate the capability now, not when the planning pass walks the map.
        spec.capability()
        self._specs[spec.name] = spec

    def spec(self, name: str) -> ToolSpec:
        return self._specs[name]

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(self._specs.values())

    def names(self) -> list[str]:
        return list(self._specs)

    def capability(self, name: str) -> str:
        return self._specs[name].capability()

    def select(
        self,
        *,
        capability: str | None = None,
        family: str | None = None,
        exclude: Iterable[str] = (),
    ) -> dict[str, Tool]:
        """The tools matching a capability/family filter, keyed as the model sees them."""
        skip = set(exclude)
        chosen: dict[str, Tool] = {}
        for name, spec in self._specs.items():
            if name in skip:
                continue
            if capability is not None and spec.capability() != capability:
                continue
            if family is not None and family not in spec.families:
                continue
            chosen[name] = spec.tool
        return chosen

    # -- Mapping protocol -----------------------------------------------------

    def __getitem__(self, name: str) -> Tool:
        return self._specs[name].tool

    def __iter__(self) -> Iterator[str]:
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)

    def get(self, name: str, default: Any = None) -> Any:
        spec = self._specs.get(name)
        return spec.tool if spec is not None else default


def register_named(registry: ToolRegistry, name: str, tool: Any, *, families: tuple[str, ...] = (), source: str = "builtin", override: bool = False) -> None:
    """Register a tool under an explicit name (the catalogue reads ``name`` from the spec).

    The spec's name is authoritative: a renamed MCP sensor keeps its original
    ``tool.name`` while the model reaches it under ``mcp_<name>``.
    """
    registry.register(ToolSpec(name=name, tool=tool, families=families, source=source), override=override)
    tool_capability(tool)
