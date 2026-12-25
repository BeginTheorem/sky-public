"""Embedding SDK: one declarative AgentSpec and a runtime that assembles it.

The runtime exposes the same composition root the CLI uses (validated settings,
tool build order, open store) without starting the reactor, so an embedder or
a test can construct the pieces and choose how to drive them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skynet.bootstrap import build_tools
from skynet.config import Settings
from skynet.contracts import Tool
from skynet.core.channels import OwnerChannelService as OwnerChannelService
from skynet.core.channels import Transport as Transport
from skynet.core.event_bus import EventBus
from skynet.core.store import StateStore


@dataclass(frozen=True, slots=True)
class AgentSpec:
    """Declarative description of one SkyNet agent instance."""

    settings: Settings
    name: str = "skynet"
    root: Path | None = None

    @classmethod
    def from_env(
        cls,
        *,
        name: str = "skynet",
        state_path: str | Path | None = None,
        root: str | Path | None = None,
        interval: float | None = None,
    ) -> AgentSpec:
        settings = Settings.from_env(state_path=state_path, root=root, interval=interval)
        settings.validate()
        return cls(settings=settings, name=name, root=Path(root).resolve() if root is not None else None)


class SkynetRuntime:
    """Assembled (but not started) agent: settings, tools and store access."""

    def __init__(self, spec: AgentSpec) -> None:
        self.spec = spec
        self.settings = spec.settings
        self._tools: dict[str, Tool] | None = None

    def build_tools(self, mcp_tools: Mapping[str, Tool] | None = None) -> dict[str, Tool]:
        """Build the tool map in framework order: builtins → MCP → extensions → meta."""
        extensions = str(self.settings.extensions_dir) if self.settings.extensions_dir else None
        tools, _collisions = build_tools(dict(mcp_tools or {}), extensions_dir=extensions, settings=self.settings)
        self._tools = tools
        return tools

    @property
    def tools(self) -> dict[str, Tool]:
        if self._tools is None:
            raise RuntimeError("tools are not built yet; call build_tools() first")
        return self._tools

    def open_store(self, *, event_bus: EventBus | None = None) -> StateStore:
        return StateStore(self.settings.reactor.state_path, event_bus=event_bus)

    def api_server(self, host: str = "127.0.0.1", port: int = 0) -> Any:
        """A read-only JSON/SSE HTTP server over the configured state database."""
        from skynet.clients.common.runtime_api import build_api_server

        return build_api_server(host, port, Path(self.settings.reactor.state_path), name=self.spec.name)
