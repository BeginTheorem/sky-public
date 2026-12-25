"""Split from the former monolithic CoreTests suite."""

from __future__ import annotations

import json
import time
import unittest
from pathlib import Path
from typing import cast

from skynet.core.memory import MemoryLoop
from skynet.core.models import AgentRunResult, ModelTurn, RunStatus, ToolCall
from skynet.core.store import StateStore


def _seed_memories(store: StateStore, rows: list[tuple[str, str, str, float, str]]) -> None:
    for memory_id, kind, content, confidence, updated_at in rows:
        store.connection.execute(
            "INSERT INTO memories(memory_id,kind,content,confidence,source_run,updated_at) VALUES(?,?,?,?,NULL,?)",
            (memory_id, kind, content, confidence, updated_at),
        )
        assert store.memory_store is not None
        store.memory_store.index_memory(memory_id, kind, content)
    store.connection.commit()


class CoreTests(unittest.TestCase):
    def test_memory_loop_provider_timeout_degrades_without_blocking(self) -> None:
        class HangingProvider:
            def complete(self, messages, *, max_tokens, tools=()):
                time.sleep(0.05)
                return ModelTurn(text="{}")

        started = time.monotonic()
        result = MemoryLoop(HangingProvider(), timeout_seconds=0.001).consolidate(
            [], AgentRunResult(RunStatus.COMPLETED, "done"), "system"
        )
        self.assertLess(time.monotonic() - started, 0.04)
        self.assertEqual(result.evaluation["status"], "degraded")


    def test_memory_loop_degrades_on_non_json_provider_response(self) -> None:
        from skynet.core.memory import MemoryLoop

        class InvalidMemoryProvider:
            def complete(self, messages, *, max_tokens, tools=()):
                return ModelTurn(text="not json")

        result = MemoryLoop(InvalidMemoryProvider()).consolidate([], AgentRunResult(RunStatus.COMPLETED, "ok"), "system")
        self.assertEqual(result.evaluation["status"], "degraded")
    def test_memory_loop_caps_re_asks_at_three(self) -> None:
        class AlwaysToolCall:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages, *, max_tokens, tools=()):
                self.calls += 1
                return ModelTurn(tool_calls=[ToolCall("bash", {})])

        provider = AlwaysToolCall()
        result = MemoryLoop(provider).consolidate([], AgentRunResult(RunStatus.COMPLETED, "ok"), "system")
        self.assertEqual(result.evaluation["status"], "degraded")
        # Initial reply plus MAX_MODEL_REASKS re-asks, then it stops.
        self.assertEqual(provider.calls, 4)
    def test_memory_loop_still_degrades_when_no_section_is_usable(self) -> None:
        from skynet.core.memory import MemoryLoop

        class StaticProvider:
            def __init__(self, text: str) -> None:
                self.text = text

            def complete(self, messages, *, max_tokens, tools=()):
                return ModelTurn(text=self.text)

        payload = {"memory_candidates": "wrong type", "next_plan": "wrong type", "initial_prompt": 7}
        result = MemoryLoop(StaticProvider(json.dumps(payload))).consolidate(
            [], AgentRunResult(RunStatus.COMPLETED, "ok"), "system"
        )
        self.assertEqual(result.evaluation.get("status"), "degraded")




class MemoryRetrievalTests(unittest.TestCase):
    pass














class FallbackOrderTests(unittest.TestCase):
    """The fallback reader must return one page per logical corpus.

    ``_fallback_search`` is the route that runs when the durable FTS projection
    is missing or unreadable, and its score is built by hand: measured on the
    live ledger it lands on two decimals or coarser, so the ``(score,
    confidence)`` key it used to carry tied on 171 of 182 frozen planner
    queries.  ``sorted`` leaves equal keys in the row order of the 500-row pool,
    and that pool was ordered by ``updated_at DESC`` alone, so the same logical
    corpus returned different pages from two ledgers whose rows were inserted in
    different orders.  Both tests below fail on that reader and pass once the
    order is decided by the stable external memory id.
    """

    BODY = "frozen envelope recall validation procedure " * 8
    QUERY = "frozen envelope recall validation procedure frozen recall"

    def _store(self, directory: str, rows: list[tuple[str, str, str, float, str]]) -> StateStore:
        store = StateStore(Path(directory) / "state.sqlite3")
        for memory_id, kind, content, confidence, updated_at in rows:
            store.connection.execute(
                "INSERT INTO memories(memory_id,kind,content,confidence,source_run,updated_at) VALUES(?,?,?,?,NULL,?)",
                (memory_id, kind, content, confidence, updated_at),
            )
        store.connection.commit()
        assert store.memory_store is not None
        store.memory_store.fts_available = False  # exercise the fallback route
        return store

    def _page(self, store: StateStore, limit: int) -> list[str]:
        return [item["memory_id"] for item in store.search_memories(self.QUERY, limit=limit)]




class MemoryPromptTests(unittest.TestCase):
    pass



class MemoryDigestTests(unittest.TestCase):
    """The digested payload: outcomes, identifiers and errors in, bulk out.

    Measured 2026-10-19: 74 memory calls, 4.69M prompt tokens, 100% fresh (a one-shot prompt
    cannot be cached), 23.8% of the epoch's whole fresh input at 4% of its volume. The payload
    is dominated by raw tool_result rows (4,100 chars each) and a run_started envelope of
    ~17,000, so the consolidator was paying for bulk it never needed.
    """

    def _payload(self, episode, *, chat_history=None, **kwargs):
        from skynet.core.memory import MemoryLoop

        class CapturingProvider:
            def __init__(self) -> None:
                self.payload = None

            def complete(self, messages, *, max_tokens, tools=()):
                self.payload = json.loads(messages[1]["content"])
                return ModelTurn(text='{"memory_candidates": [], "next_plan": {}}')

        provider = CapturingProvider()
        MemoryLoop(provider, **kwargs).consolidate(
            episode,
            AgentRunResult(RunStatus.COMPLETED, "report"),
            "system",
            chat_history=chat_history or [],
        )
        return cast(dict, provider.payload)











