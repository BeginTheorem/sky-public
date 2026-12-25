"""The planning pass's read-only senses: what it may run, and what it may never run."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from skynet.core.memory_tool import MemoryTool
from skynet.core.plan_tools import plan_toolset, refusal_reason
from skynet.core.store import StateStore


class ReadOnlyBashTest(unittest.TestCase):

    def test_writes_and_root_are_refused(self) -> None:
        cases = {
            "rm -rf state": "refused token",
            "echo hi > out.txt": "refused token",
            "ls | tee listing.txt": "refused token",
            "git commit -m 'x'": "read-only git",
            "git add -A": "read-only git",
            "git clean -fdx": "read-only git",
            "git branch new-branch": "read-only git",
            "git tag v1": "read-only git",
            "git diff --output=patch.diff": "refused token",
            "sudo ls /root": "refused token",
            "chmod 777 file": "refused token",
            "cat $(pwd)/file": "command substitution",
            "cat `whoami`": "command substitution",
            "ls && rm x": "refused token",
            "python3 -c 'import os'": "allowlist",
            "curl http://example.com": "allowlist",
            "env": "allowlist",
            "find . -delete": "would write",
            "find . -fprint /tmp/x": "would write",
            "sort -o /tmp/out /etc/hostname": "would write",
            "date -s '2020-01-01'": "would write",
        }
        for command, fragment in cases.items():
            reason = refusal_reason(command)
            self.assertIsNotNone(reason, f"{command!r} must be refused")
            assert reason is not None
            self.assertIn(fragment, reason, command)

    def test_credential_files_and_proc_environ_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config" / "deploy").mkdir(parents=True)
            (root / "config" / "skynet.env").write_text("SECRET=1\n", encoding="utf-8")
            (root / "config" / "deploy" / "skynet.service.in").write_text("[Service]\n", encoding="utf-8")
            for command in (
                "cat config/skynet.env",
                "head config/skynet.env",
                "grep -r . config/",
                "cat config/*.env",
                "cat /proc/self/environ",
            ):
                self.assertIsNotNone(refusal_reason(command, root=root), command)
            self.assertIsNone(refusal_reason("cat config/deploy/skynet.service.in", root=root))
            self.assertIsNone(refusal_reason("git log --oneline -5", root=root))
            self.assertIn("environment", str(refusal_reason("ps eww -p 1", root=root)))
            self.assertIsNone(refusal_reason("ps -ef", root=root))





class _MCPToolDouble:
    """A sensor tool as the plan toolset sees one: a read-only tool with a server name."""

    capability_kind = "read"

    def __init__(self, name: str, server: str) -> None:
        self.name = name
        self.client = _ClientDouble(server)
        self.schema: dict[str, Any] = {"type": "function", "function": {"name": name, "description": f"{server} {name}", "parameters": {}}}

    def execute(self, arguments: dict[str, object], *, idempotency_key: str) -> dict[str, object]:
        return {"ok": True}


class _ClientDouble:
    """What the toolset reads off an MCP client: the server's name."""

    def __init__(self, server_name: str) -> None:
        self.server_name = server_name


class _OwnToolDouble:
    """An own tool as the plan toolset sees one."""

    def __init__(self, name: str, *, kind: str = "read") -> None:
        self.name = name
        self.capability_kind = kind
        self.schema: dict[str, Any] = {"type": "function", "function": {"name": name, "description": name, "parameters": {}}}

    def execute(self, arguments: dict[str, object], *, idempotency_key: str) -> dict[str, object]:
        return {"ok": True}


class PlanToolsetTest(unittest.TestCase):
    @staticmethod
    def _own(name: str, *, kind: str = "read") -> _OwnToolDouble:
        return _OwnToolDouble(name, kind=kind)

    def test_the_toolset_is_read_only_and_named_as_the_model_sees_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            available: dict[str, Any] = {name: self._own(name) for name in ("webfetch", "read", "grep", "structure", "bash", "write")}
            available["search"] = _MCPToolDouble("search", "ddg")
            available["fetch_content"] = _MCPToolDouble("fetch_content", "ddg")
            available["get_abstract"] = _MCPToolDouble("get_abstract", "arxiv")
            described = plan_toolset(available, memory_tool=MemoryTool(store, actions=("search",)), root=directory)
            self.assertEqual(sorted(described), ["bash_readonly", "fetch_content", "grep", "memory", "read", "search", "structure", "webfetch"])
            self.assertNotIn("bash", described, "the writing shell is not the plan pass's shell")
            self.assertNotIn("write", described)
            self.assertNotIn("get_abstract", described, "only the named sensor serves the plan pass")
            for tool in described.values():
                self.assertEqual(str(getattr(tool, "capability_kind", "read")), "read", f"{getattr(tool, 'name', '?')} must be read-only")
            self.assertEqual(described["memory"].schema["function"]["parameters"]["properties"]["action"]["enum"], ["search"])
            store.close()

    def test_a_write_capable_tool_in_the_map_is_a_construction_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            available: dict[str, Any] = {name: self._own(name) for name in ("webfetch", "read", "grep", "structure")}
            available["read"] = self._own("read", kind="write")
            with self.assertRaises(ValueError):
                plan_toolset(available, memory_tool=MemoryTool(store, actions=("search",)), root=directory)
            store.close()




if __name__ == "__main__":
    unittest.main()
