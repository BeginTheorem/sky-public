"""MemoryTool: search/remember/forget/pin/unpin/correct against the store."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from skynet.core.memory_tool import MemoryTool, _run_context_from_effect_key
from skynet.core.store import StateStore


class _LegacyStore:
    """A half-integrated store: search has no include_inactive, remember no source_run."""

    def search_memories(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        return [{"content": query, "limit": limit}]

    def remember_memory(self, content: str, **kwargs: Any) -> str:
        self.saved = (content, kwargs)
        return "mem-legacy"


class MemoryToolTests(unittest.TestCase):

    def _tool(self, directory: str) -> tuple[MemoryTool, StateStore]:
        store = StateStore(Path(directory) / "state.sqlite3")
        self.addCleanup(store.close)
        return MemoryTool(store), store

    def test_restricted_instance_is_read_only_and_validates_actions(self) -> None:
        tool = MemoryTool.__new__(MemoryTool)
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            self.addCleanup(store.close)
            restricted = MemoryTool(store, actions=("search",))
            self.assertEqual(restricted.capability_kind, "read")
            full = MemoryTool(store)
            self.assertEqual(full.capability_kind, "write")
            self.assertEqual(
                full.execute({"action": "search", "query": ""}, idempotency_key="k"),
                {"ok": False, "error": "query must not be empty"},
            )
            self.assertIn("not available", str(restricted.execute({"action": "remember", "content": "x"}, idempotency_key="k")["error"]))
            with self.assertRaises(ValueError):
                MemoryTool(store, actions=("bogus",))
        del tool

    def test_remember_search_pin_unpin_forget_and_correct_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tool, store = self._tool(directory)
            remembered = tool.execute(
                {"action": "remember", "content": "NASDAQ rose 2% today", "kind": "observation", "confidence": 0.9, "pinned": True},
                idempotency_key="run1:2:call1",
            )
            self.assertTrue(remembered["ok"], remembered)
            memory_id = str(remembered["memory_id"])
            row = store.connection.execute("SELECT * FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
            self.assertIsNotNone(row)
            assert row is not None
            self.assertEqual(row["source_run"], "run1")
            self.assertEqual(int(row["pinned"]), 1)

            found = tool.execute({"action": "search", "query": "NASDAQ", "limit": 5}, idempotency_key="s")
            self.assertTrue(found["ok"], found)
            self.assertTrue(found["memories"])

            self.assertTrue(tool.execute({"action": "unpin", "memory_id": memory_id}, idempotency_key="u")["updated"])
            self.assertTrue(tool.execute({"action": "pin", "memory_id": memory_id}, idempotency_key="p")["updated"])

            corrected = tool.execute(
                {"action": "correct", "memory_id": memory_id, "content": "NASDAQ fell 1% today", "evidence": "price feed"},
                idempotency_key="run2:1:call2",
            )
            self.assertTrue(corrected["ok"], corrected)
            self.assertNotEqual(corrected["memory_id"], memory_id)
            self.assertEqual(store.connection.execute("SELECT status FROM memories WHERE memory_id=?", (memory_id,)).fetchone()[0], "superseded")

            self.assertTrue(tool.execute({"action": "forget", "memory_id": memory_id}, idempotency_key="f")["forgotten"])
            self.assertFalse(tool.execute({"action": "forget", "memory_id": memory_id}, idempotency_key="f2")["forgotten"])

    def test_remember_clamps_notes_and_validates_required_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tool, _store = self._tool(directory)
            self.assertEqual(tool.execute({"action": "remember", "content": "  "}, idempotency_key="k"), {"ok": False, "error": "content must not be empty"})
            long_content = "x" * (MemoryTool.MAX_CONTENT_CHARS + 50)
            result = tool.execute({"action": "remember", "content": long_content, "kind": "reading", "confidence": 7}, idempotency_key="k2")
            self.assertTrue(result["ok"], result)
            self.assertTrue(result["truncated"])
            self.assertEqual(result["confidence"], 1.0)
            self.assertIn("kind", " ".join(result.get("notes", [])))
            self.assertEqual(tool.execute({"action": "forget", "memory_id": ""}, idempotency_key="k3")["error"], "memory_id must not be empty")
            self.assertEqual(tool.execute({"action": "pin", "memory_id": ""}, idempotency_key="k4")["error"], "memory_id must not be empty")
            self.assertEqual(tool.execute({"action": "correct", "memory_id": "", "content": "x", "evidence": "e"}, idempotency_key="k5")["error"], "memory_id must not be empty")
            self.assertEqual(tool.execute({"action": "correct", "memory_id": "m", "content": "", "evidence": "e"}, idempotency_key="k6")["error"], "content must not be empty")
            self.assertEqual(tool.execute({"action": "correct", "memory_id": "m", "content": "x", "evidence": ""}, idempotency_key="k7")["error"], "evidence must not be empty")
            self.assertIn("not available", str(tool.execute({"action": "bogus"}, idempotency_key="k8")["error"]))

    def test_legacy_store_and_missing_methods_degrade_gracefully(self) -> None:
        legacy = _LegacyStore()
        tool = MemoryTool(legacy)  # type: ignore[arg-type]
        searched = tool.execute({"action": "search", "query": "hello", "limit": 999, "include_inactive": "yes"}, idempotency_key="s")
        self.assertTrue(searched["ok"])
        self.assertEqual(searched["memories"][0]["limit"], MemoryTool.MAX_SEARCH_LIMIT)
        remembered = tool.execute({"action": "remember", "content": "fact", "pinned": "true"}, idempotency_key="r")
        self.assertTrue(remembered["ok"])
        self.assertEqual(remembered["memory_id"], "mem-legacy")
        self.assertTrue(legacy.saved[1]["pinned"])
        self.assertIn("not expose forget_memory", str(tool.execute({"action": "forget", "memory_id": "m"}, idempotency_key="f")["error"]))
        self.assertIn("not expose set_memory_pinned", str(tool.execute({"action": "pin", "memory_id": "m"}, idempotency_key="p")["error"]))
        self.assertIn("not expose correct_memory", str(tool.execute({"action": "correct", "memory_id": "m", "content": "c", "evidence": "e"}, idempotency_key="c")["error"]))

    def test_effect_key_context_and_helper_clamps(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            self.addCleanup(store.close)
            self.assertEqual(_run_context_from_effect_key(store, "run9:3:call"), ("run9", 3))
            self.assertEqual(_run_context_from_effect_key(store, "not-a-key"), (None, None))
        self.assertEqual(MemoryTool._clamp_int("bad", default=10, low=1, high=50), 10)
        self.assertEqual(MemoryTool._clamp_int(-5, default=10, low=1, high=50), 1)
        self.assertEqual(MemoryTool._clamp_float("bad", default=0.6, low=0.0, high=1.0), 0.6)
        self.assertEqual(MemoryTool._clamp_float(9, default=0.6, low=0.0, high=1.0), 1.0)
        self.assertTrue(MemoryTool._as_bool("YES"))
        self.assertFalse(MemoryTool._as_bool("no"))
        self.assertTrue(MemoryTool._as_bool(1))
        self.assertTrue(MemoryTool._as_bool(None, default=True))


if __name__ == "__main__":
    unittest.main()
