"""Compose the harness from settings: tools, extensions, the provider chain.

The CLI used to assemble the tool dict inline (builtins, then MCP sensors with
a collision rename, then the meta tools). This module owns that assembly so
the entrypoint reads as wiring, and so the same composition can be reused by a
future library caller or the test suite.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from skynet.contracts import Tool, ToolSpec
from skynet.core.finish_tool import FINISH_TOOL_NAME, FinishTool
from skynet.core.registry import ToolRegistry, register_named
from skynet.core.tool_catalog import INVOKE_TOOL_NAME, DescribeTool, InvokeTool
from skynet.core.tools import default_tools
from skynet.extensions.loader import ExtensionContext, load_extensions

log = logging.getLogger("skynet.bootstrap")


def builtin_tool_registry() -> ToolRegistry:
    """The builtin tool surface (``default_tools``) as a registry."""
    registry = ToolRegistry()
    for name, tool in default_tools().items():
        register_named(registry, name, tool, source="builtin")
    return registry


def merge_mcp_tools(registry: ToolRegistry, discovered: Mapping[str, Any]) -> list[str]:
    """Register MCP sensor tools; a collision with a builtin is renamed, never silent.

    Returns the sorted list of renamed sensor names (the caller logs them and
    records a durable ``tool_name_collision`` event). A sensor must never
    silently replace ``bash`` or ``propose_self_improvement``: a shadowed tool
    changes what the organism is without any trace.
    """
    collisions: list[str] = []
    for name, tool in discovered.items():
        target = name
        if target in registry:
            target = f"mcp_{name}"
            collisions.append(name)
            while target in registry:
                target = f"mcp_{target}"
        register_named(registry, target, tool, families=("senses",), source="mcp")
    return sorted(collisions)


def register_meta_tools(registry: ToolRegistry) -> None:
    """Register the catalogue meta tools and the finish tool over the registry.

    The catalogue names tools whose schemas are not in the request; these three
    are how one of them is described, invoked and how a Finish Report is
    routed. They see the registry live, so a tool registered later (an
    extension, a sensor) is reachable by ``invoke_tool`` without re-wiring.
    """
    register_named(registry, "describe_tool", DescribeTool(registry), families=("meta",), source="meta")
    register_named(registry, INVOKE_TOOL_NAME, InvokeTool(registry), families=("meta",), source="meta")
    registry.register(ToolSpec(name=FINISH_TOOL_NAME, tool=FinishTool(), families=("meta",), source="meta"))


def build_tools(
    discovered_mcp: Mapping[str, Any] | None = None,
    *,
    extensions_dir: str | None = None,
    settings: Any = None,
) -> tuple[dict[str, Tool], list[str]]:
    """The complete tool mapping for a Supervisor plus the MCP collision names.

    Order: builtins, MCP sensors (collision renamed ``mcp_<name>``), extensions
    from ``extensions_dir`` (each ``*.py`` exposing ``register(ctx)``; a broken
    plugin is logged and skipped), then the meta tools over the final registry.

    Kept as a plain dict return because the runner and the tests consume the
    mapping directly; the registry is the assembly mechanism, not a new type
    boundary.
    """
    registry = builtin_tool_registry()
    collisions = merge_mcp_tools(registry, discovered_mcp or {})
    if extensions_dir:
        context = ExtensionContext(tools=registry, settings=settings)
        loaded = load_extensions(extensions_dir, context)
        if loaded:
            log.info("extensions loaded: %s", ", ".join(loaded))
    register_meta_tools(registry)
    return dict(registry), collisions
