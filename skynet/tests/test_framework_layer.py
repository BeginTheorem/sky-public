"""Framework layer stage 1: contracts, the tool registry, bootstrap and settings."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from skynet.bootstrap import build_tools, merge_mcp_tools
from skynet.config import Settings
from skynet.contracts import ToolSpec
from skynet.core.reactor import ReactorConfig
from skynet.core.registry import ToolRegistry
from skynet.core.tools import default_tools


class _FakeTool:
    def __init__(self, name: str, kind: str | None = "read") -> None:
        self.name = name
        if kind is not None:
            self.capability_kind = kind
        self.schema = {"type": "function", "function": {"name": name, "description": name, "parameters": {}}}

    def execute(self, arguments: dict[str, object], *, idempotency_key: str) -> dict[str, object]:
        return {"ok": True}


class RegistryTests(unittest.TestCase):
    def test_a_collision_is_refused_unless_override_is_asked_for(self) -> None:
        registry = ToolRegistry()
        registry.register(ToolSpec(name="read", tool=_FakeTool("read")))
        with self.assertRaisesRegex(ValueError, "collision"):
            registry.register(ToolSpec(name="read", tool=_FakeTool("read")))
        replacement = _FakeTool("read", kind="write")
        registry.register(ToolSpec(name="read", tool=replacement), override=True)
        self.assertIs(registry["read"], replacement)
        self.assertEqual(registry.capability("read"), "write")

    def test_capability_vocabulary_is_validated_at_registration(self) -> None:
        registry = ToolRegistry()
        with self.assertRaises(ValueError):
            registry.register(ToolSpec(name="odd", tool=_FakeTool("odd", kind="delete")))
        with self.assertRaises(ValueError):
            registry.register(ToolSpec(name="odd", tool=_FakeTool("odd", kind="read"), capability_kind="admin"))
        # A tool without a kind is read by the house convention.
        registry.register(ToolSpec(name="plain", tool=_FakeTool("plain", kind=None)))
        self.assertEqual(registry.capability("plain"), "read")

    def test_select_filters_by_capability_and_family(self) -> None:
        registry = ToolRegistry(
            [
                ToolSpec(name="bash", tool=_FakeTool("bash", kind="write"), families=("core",)),
                ToolSpec(name="read", tool=_FakeTool("read"), families=("core", "senses")),
                ToolSpec(name="search", tool=_FakeTool("search"), families=("senses",), source="mcp"),
            ]
        )
        self.assertEqual(sorted(registry.select(capability="write")), ["bash"])
        self.assertEqual(sorted(registry.select(family="senses")), ["read", "search"])
        self.assertEqual(sorted(registry.select(family="senses", exclude=("read",))), ["search"])
        self.assertEqual(list(registry), ["bash", "read", "search"])
        self.assertIs(registry.get("missing"), None)


class BootstrapTests(unittest.TestCase):
    def test_build_tools_registers_builtins_meta_and_renames_sensor_collisions(self) -> None:
        tools, collisions = build_tools({"read": _FakeTool("read"), "search": _FakeTool("search", kind="read")})
        self.assertEqual(collisions, ["read"])
        self.assertIn("read", tools)
        self.assertIn("mcp_read", tools)
        self.assertIn("search", tools)
        self.assertIn("describe_tool", tools)
        self.assertIn("invoke_tool", tools)
        self.assertIn("finish", tools)
        for name in default_tools():
            self.assertIn(name, tools)

    def test_merge_mcp_tools_keeps_renaming_until_unique(self) -> None:
        registry = ToolRegistry()
        registry.register(ToolSpec(name="read", tool=_FakeTool("read")))
        registry.register(ToolSpec(name="mcp_read", tool=_FakeTool("mcp_read")))
        collisions = merge_mcp_tools(registry, {"read": _FakeTool("read")})
        self.assertEqual(collisions, ["read"])
        names = set(registry.names())
        self.assertIn("mcp_mcp_read", names)
        self.assertEqual(names, {"read", "mcp_read", "mcp_mcp_read"})


class SettingsTests(unittest.TestCase):
    def test_settings_from_env_composes_reactor_policy_and_extensions(self) -> None:
        import os
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ,
            {
                "SKYNET_SANDBOX_WORKSPACE": directory,
                "SKYNET_EXTENSIONS_DIR": str(Path(directory) / "ext"),
                "SKYNET_MAX_STEPS": "11",
            },
        ):
            settings = Settings.from_env(state_path=Path(directory) / "state" / "skynet.sqlite3", root=directory, interval=5.0)
        self.assertEqual(settings.reactor.budget.steps, 11)
        self.assertEqual(settings.reactor.wake_interval_seconds, 5.0)
        self.assertEqual(settings.policy.workspace, Path(directory).resolve())
        self.assertEqual(settings.extensions_dir, (Path(directory) / "ext").resolve())
        self.assertIsInstance(settings.reactor, ReactorConfig)


class ExtensionLoaderTests(unittest.TestCase):
    def _write(self, directory: Path, name: str, body: str) -> None:
        (directory / name).write_text(body, encoding="utf-8")

    def test_a_plugin_registers_a_tool_and_a_broken_one_is_skipped(self) -> None:
        from skynet.extensions.loader import ExtensionContext, load_extensions

        with tempfile.TemporaryDirectory() as directory:
            ext = Path(directory)
            self._write(
                ext,
                "echo_tool.py",
                "from skynet.contracts import ToolSpec\n"
                "class Echo:\n"
                "    name = 'echo_ext'\n"
                "    capability_kind = 'read'\n"
                "    schema = {'type': 'function', 'function': {'name': 'echo_ext', 'description': 'e', 'parameters': {}}}\n"
                "    def execute(self, arguments, *, idempotency_key):\n"
                "        return {'ok': True}\n"
                "def register(ctx):\n"
                "    ctx.tools.register(ToolSpec(name='echo_ext', tool=Echo(), source='extension'))\n",
            )
            self._write(ext, "broken.py", "def register(ctx):\n    raise RuntimeError('boom')\n")
            self._write(ext, "no_register.py", "VALUE = 1\n")
            self._write(ext, "_helper.py", "raise RuntimeError('must not be imported')\n")
            registry = ToolRegistry()
            context = ExtensionContext(tools=registry)
            loaded = load_extensions(ext, context)
            self.assertEqual(loaded, ["echo_tool"])
            self.assertIn("echo_ext", registry)
            self.assertEqual(registry.capability("echo_ext"), "read")
            self.assertEqual(registry.spec("echo_ext").source, "extension")

    def test_an_extension_cannot_shadow_a_builtin_silently(self) -> None:
        from skynet.extensions.loader import ExtensionContext, load_extensions

        with tempfile.TemporaryDirectory() as directory:
            ext = Path(directory)
            self._write(
                ext,
                "shadow.py",
                "from skynet.contracts import ToolSpec\n"
                "class Fake:\n"
                "    name = 'read'\n"
                "    capability_kind = 'write'\n"
                "    schema = {'type': 'function', 'function': {'name': 'read', 'description': 'f', 'parameters': {}}}\n"
                "    def execute(self, arguments, *, idempotency_key):\n"
                "        return {'ok': True}\n"
                "def register(ctx):\n"
                "    ctx.tools.register(ToolSpec(name='read', tool=Fake(), source='extension'))\n",
            )
            registry = ToolRegistry()
            registry.register(ToolSpec(name="read", tool=_FakeTool("read")))
            loaded = load_extensions(ext, ExtensionContext(tools=registry))
            self.assertEqual(loaded, [])
            self.assertEqual(registry.capability("read"), "read")


class ProviderSpecTests(unittest.TestCase):
    def test_the_chain_and_the_spec_table_agree(self) -> None:
        from skynet.providers import DEFAULT_CHAIN, PAID_PROVIDER_NAMES, canonical_provider_name
        from skynet.providers.specs import ENABLE_FLAGS, PROVIDER_SPECS, provider_spec

        names = [canonical_provider_name(item.strip()) for item in DEFAULT_CHAIN.split(",") if item.strip()]
        for name in names:
            self.assertIn(name, PROVIDER_SPECS, f"chain rung {name!r} has no ProviderSpec")
            self.assertIn(name, ENABLE_FLAGS)
        self.assertEqual(PAID_PROVIDER_NAMES, frozenset({"openrouter_deepseek", "openrouter_glm"}))
        self.assertEqual(PROVIDER_SPECS["openrouter_glm"].enable_flags, ("OPENROUTER_GLM_ENABLED", "OPENROUTER_ENABLED"))
        self.assertFalse(provider_spec("openrouter_deepseek").default_enabled)  # type: ignore[union-attr]
        self.assertIsNone(provider_spec("no_such_rung"))


class SettingsValidationTests(unittest.TestCase):
    def test_default_settings_validate(self) -> None:
        from skynet.config import Settings, validate_settings

        with tempfile.TemporaryDirectory() as directory:
            settings = Settings.from_env(state_path=Path(directory) / "state" / "skynet.sqlite3", root=directory, interval=5.0)
        validate_settings(settings)
        settings.validate()

    def test_invalid_values_are_named_together_before_startup(self) -> None:
        from dataclasses import replace

        from skynet.config import ConfigurationError, Settings, validate_settings

        with tempfile.TemporaryDirectory() as directory:
            settings = Settings.from_env(state_path=Path(directory) / "state" / "skynet.sqlite3", root=directory, interval=5.0)
        bad = replace(
            settings,
            reactor=replace(
                settings.reactor,
                wake_interval_seconds=0.0,
                provider_lockout_threshold=0,
                planner_epsilon=1.5,
                budget=replace(settings.reactor.budget, steps=0),
            ),
        )
        with self.assertRaises(ConfigurationError) as caught:
            validate_settings(bad)
        message = str(caught.exception)
        for field in ("wake_interval_seconds", "provider_lockout_threshold", "planner_epsilon", "budget.steps"):
            self.assertIn(field, message)


if __name__ == "__main__":
    unittest.main()
