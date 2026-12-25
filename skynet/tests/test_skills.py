"""Skill files: discover, read, write with history, usage counters and limits."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

from skynet.core import skills


def _ok(tool: skills.SkillTool, arguments: dict[str, object]) -> dict[str, Any]:
    outcome = tool.execute(arguments, idempotency_key="t")
    assert outcome["ok"] is True, outcome
    return cast(dict[str, Any], outcome["result"])


def _error(tool: skills.SkillTool, arguments: dict[str, object]) -> str:
    outcome = tool.execute(arguments, idempotency_key="t")
    assert outcome["ok"] is False, outcome
    return str(outcome["error"])


class SkillToolTests(unittest.TestCase):

    def test_write_read_list_and_overwrite_history(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writable = root / "skills"
            tool = skills.SkillTool(root, writable_root=writable)
            result = _ok(tool, {"action": "write", "name": "deploy-note", "description": "how to deploy", "body": "# Steps\n1. run"})
            self.assertFalse(result["updated"])
            listed = _ok(tool, {"action": "list"})
            names = [cast(dict[str, Any], item)["name"] for item in cast(list[object], listed["skills"])]
            self.assertIn("deploy-note", names)
            read = _ok(tool, {"action": "read", "name": "deploy-note"})
            self.assertIn("# Steps", str(read["body"]))
            self.assertEqual(read["reads"], 1)
            overwritten = _ok(tool, {"action": "write", "name": "deploy-note", "description": "updated", "body": "# New"})
            self.assertTrue(overwritten["updated"])
            self.assertTrue(Path(str(overwritten["snapshot"])).is_file())
            usage = skills.read_skill_usage(writable)
            self.assertEqual(usage["deploy-note"]["reads"], 1)
            self.assertEqual(usage["deploy-note"]["writes"], 2)

    def test_invalid_names_empty_bodies_and_limits_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tool = skills.SkillTool(root, writable_root=root / "skills", max_skills=1)
            self.assertIn("invalid skill name", _error(tool, {"action": "write", "name": "Bad Name!", "body": "x"}))
            self.assertIn("body is required", _error(tool, {"action": "write", "name": "ok-name", "body": "   "}))
            _ok(tool, {"action": "write", "name": "first", "body": "first body"})
            self.assertIn("limit", _error(tool, {"action": "write", "name": "second", "body": "second body"}))
            self.assertIn("unknown skill", _error(tool, {"action": "read", "name": "missing"}).lower())
            self.assertIn("action must be", _error(tool, {"action": "bogus"}))

    def test_discover_skips_symlinks_hidden_files_and_readme(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "skills"
            base.mkdir()
            (base / "real.md").write_text("---\nname: real\ndescription: real skill\n---\n\nbody\n", encoding="utf-8")
            (base / "README.md").write_text("readme\n", encoding="utf-8")
            (base / "_private.md").write_text("hidden\n", encoding="utf-8")
            (base / ".dot.md").write_text("dot\n", encoding="utf-8")
            outside = root / "outside.md"
            outside.write_text("outside\n", encoding="utf-8")
            (base / "linked.md").symlink_to(outside)
            found = skills.discover(root, writable_root=base)
            self.assertEqual([item.name for item in found], ["real"])
            block = skills.index_block(root, writable_root=base)
            self.assertIn("real", block)
            self.assertIn("real skill", block)


if __name__ == "__main__":
    unittest.main()
