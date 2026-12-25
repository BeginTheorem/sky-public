"""Tiered tool schemas: the block shrinks, every tool stays reachable.

The saving this exists for is measured (2026-10-18/19: 52 schemas were 17,956 tokens on
every request, 30% of the epoch's prompt tokens, while a run called a median of seven
tools and 21 of the 52 were never called). These tests pin the other half of the bargain:
a stub carries the name and the argument names, `describe_tool` answers with the real
schema for anything in the registry, and a sense server this module does not know is left
full rather than guessed at.
"""

from __future__ import annotations

import json
import unittest
from typing import Any

from skynet.core.tool_catalog import (
    INVOKE_TOOL_NAME,
    InvokeTool,
    select_tool_schemas,
    tool_surface,
)


class _FakeClient:
    """The one attribute the catalog reads off an MCP tool."""

    def __init__(self, server_name: str) -> None:
        self.server_name = server_name


class _SenseTool:
    """Stands in for `skynet.core.mcp.MCPTool`: a tool that belongs to a server."""

    def __init__(
        self,
        name: str,
        server: str,
        *,
        description: str = "MCP tool",
        properties: tuple[str, ...] = (),
        required: tuple[str, ...] = (),
        padding: int = 0,
    ) -> None:
        self.name = name
        self.description = description
        self.client = _FakeClient(server)
        self.input_schema: dict[str, Any] = {
            "type": "object",
            "properties": {key: {"type": "string", "description": "x" * padding} for key in properties},
            "required": list(required),
            "additionalProperties": False,
        }

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }

    def execute(self, arguments: dict[str, object], *, idempotency_key: str) -> dict[str, object]:
        return {"ok": True}


class _HouseTool:
    """A builtin: no client, so no sense family, so never a stub."""

    def __init__(self, name: str = "house_tool") -> None:
        self.name = name

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": "house tool",
                "parameters": {"type": "object", "properties": {"action": {"type": "string"}}},
            },
        }

    def execute(self, arguments: dict[str, object], *, idempotency_key: str) -> dict[str, object]:
        return {"ok": True}


def _registry(*, with_describe: bool = True) -> dict[str, Any]:
    registry: dict[str, Any] = {
        "house": _HouseTool("house"),
        "search_papers": _SenseTool(
            "search_papers",
            "arxiv",
            description="Search arXiv for papers\nsecond line that must not travel",
            properties=("query", "max_results"),
            required=("query",),
            padding=3000,
        ),
        "list_issues": _SenseTool(
            "list_issues",
            "github",
            properties=("owner", "repo"),
            required=("owner", "repo"),
            padding=1500,
        ),
        "search": _SenseTool("search", "ddg", properties=("query",), required=("query",)),
    }
    if with_describe:
        # Both halves of the escape hatch have to exist for a catalogue to be honest:
        # `describe_tool` to hand over the schema, `invoke_tool` to make the call.
        registry["describe_tool"] = _HouseTool("describe_tool")
        registry[INVOKE_TOOL_NAME] = InvokeTool()
    return registry


def _by_name(schemas: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {schema["function"]["name"]: schema for schema in schemas}


def _size(schema: dict[str, Any]) -> int:
    return len(json.dumps(schema, ensure_ascii=False))


class SchemaSizeTests(unittest.TestCase):
    pass






class SelectionTests(unittest.TestCase):

    def test_an_unasked_sense_family_is_named_in_the_catalogue_not_sent(self) -> None:
        surface = tool_surface(_registry(), "refactor the memory store", enabled=True)
        names = [schema["function"]["name"] for schema in surface.schemas]
        self.assertNotIn("search_papers", names, "an unarmed sense costs nothing as a schema entry")
        self.assertIn("search_papers", surface.catalogue)
        self.assertIn('MCP server "arxiv"', surface.catalogue)
        self.assertIn("NOT a tool", surface.catalogue)




    def test_every_tool_stays_reachable_exactly_once(self) -> None:
        """Reachability, not presence: a catalogued sense is named once and still callable."""
        registry = _registry()
        surface = tool_surface(registry, "something", enabled=True)
        names = [schema["function"]["name"] for schema in surface.schemas]
        self.assertEqual(len(names), len(set(names)))
        catalogued = [name for name in registry if name not in names]
        self.assertEqual(sorted(catalogued), ["list_issues", "search", "search_papers"])
        for name in catalogued:
            self.assertEqual(surface.catalogue.count(f"- {name} ("), 1, f"{name} must be named once")
            self.assertIn(name, registry, "and still present in the registry it is called through")
        for name in names:
            self.assertIn(name, registry)

    def test_no_escape_hatch_means_no_catalogue(self) -> None:
        """A catalogue whose calls cannot be dispatched would trade a capability for tokens."""
        registry = _registry(with_describe=False)
        surface = tool_surface(registry, "refactor the memory store", enabled=True)
        self.assertEqual(surface.catalogue, "")
        schemas = _by_name(surface.schemas)
        for name, tool in registry.items():
            self.assertEqual(schemas[name], tool.schema, name)

    def test_disabled_tiering_is_the_unmodified_request(self) -> None:
        registry = _registry()
        self.assertEqual(
            select_tool_schemas(registry, "Read a paper", enabled=False),
            [tool.schema for tool in registry.values()],
        )



class CatalogueTests(unittest.TestCase):
    pass






class InvokeToolTests(unittest.TestCase):
    pass



class IntentionTextTests(unittest.TestCase):
    pass




class DescribeToolTests(unittest.TestCase):
    pass





class EnablementTests(unittest.TestCase):
    pass




if __name__ == "__main__":
    unittest.main()
