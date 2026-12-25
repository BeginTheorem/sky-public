"""Durable token/cost/cache usage ledger and its metrics counter."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skynet.core import metrics
from skynet.core.models import ModelTurn
from skynet.core.store import StateStore
from skynet.providers.errors import ProviderError
from skynet.providers.fallback import FallbackProvider
from skynet.providers.openrouter import OpenRouterProvider


class _NamedProvider:
    def __init__(self, name: str, model: str, turn: ModelTurn) -> None:
        self.name = name
        self.model = model
        self.turn = turn

    def complete(self, messages, *, max_tokens: int, tools=()) -> ModelTurn:
        del messages, max_tokens, tools
        return self.turn


class UsageCounterTests(unittest.TestCase):
    def test_each_successful_call_is_ledgered_with_tokens_cache_and_paid_cost(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                paid = _NamedProvider(
                    "openrouter_deepseek",
                    "~deepseek/deepseek-flash-latest",
                    ModelTurn(
                        text="ok",
                        usage_tokens=120,
                        prompt_tokens=100,
                        completion_tokens=20,
                        cached_tokens=60,
                        cost_usd=0.00123,
                        finish_reason="stop",
                    ),
                )
                free = _NamedProvider(
                    "nvidia_super",
                    "nvidia/nemotron-3.5-super-vl-120b-a12b",
                    ModelTurn(
                        text="ok",
                        usage_tokens=50,
                        prompt_tokens=40,
                        completion_tokens=10,
                        cached_tokens=0,
                        finish_reason="stop",
                    ),
                )
                for provider in (paid, free):
                    chain = FallbackProvider([provider], event_logger=store.record_provider_event)
                    chain.complete([{"role": "user", "content": "hi"}], max_tokens=10)
                rows = [dict(row) for row in store.connection.execute(
                    "SELECT provider, model, paid, prompt_tokens, completion_tokens, cached_tokens, total_tokens, cost_usd "
                    "FROM llm_usage ORDER BY usage_id"
                )]
                self.assertEqual([row["provider"] for row in rows], ["openrouter_deepseek", "nvidia_super"])
                self.assertEqual(rows[0]["paid"], 1)
                self.assertEqual(rows[1]["paid"], 0)
                self.assertEqual(rows[0]["prompt_tokens"], 100)
                self.assertEqual(rows[0]["cached_tokens"], 60)
                self.assertAlmostEqual(rows[0]["cost_usd"], 0.00123)
                self.assertEqual(rows[1]["cost_usd"], 0.0)
                with patch.dict(os.environ, {"SKYNET_USD_RUB_RATE": "100"}, clear=False):
                    summary = metrics.usage_summary(store.connection, None)
                self.assertEqual(summary["calls"], 2)
                self.assertEqual(summary["total_tokens"], 170)
                self.assertEqual(summary["cached_tokens"], 60)
                self.assertEqual(summary["cache_hit_rate"], round(60 / 140, 4))
                self.assertEqual(summary["cached_call_share"], 0.5)
                self.assertEqual(summary["paid_calls"], 1)
                self.assertEqual(summary["free_calls"], 1)
                self.assertAlmostEqual(summary["paid_cost_usd"], 0.00123)
                self.assertAlmostEqual(summary["paid_cost_rub"], 0.123)
                by_provider = {item["provider"]: item for item in summary["by_provider"]}
                self.assertEqual(by_provider["openrouter_deepseek"]["cache_hit_rate"], 0.6)
                snapshot = metrics.snapshot(store, since_days=1.0)
                self.assertEqual(snapshot["usage_lifetime"]["total_tokens"], 170)
                self.assertIn("usage: calls=2", metrics.format_report(snapshot))
                self.assertEqual(snapshot["usage_lifetime"]["calls"], 2)
            finally:
                store.close()

    def test_failed_strike_with_usage_is_ledgered_as_error(self) -> None:
        class FailingProvider:
            name = "openrouter_deepseek"
            model = "alias"

            def complete(self, messages, *, max_tokens: int, tools=()) -> ModelTurn:
                del messages, max_tokens, tools
                raise ProviderError(
                    "ceiling stop with no visible content",
                    category="response_quality",
                    retryable=True,
                    cooldown_seconds=2.0,
                    provider=self.name,
                    model=self.model,
                    usage={
                        "prompt_tokens": 500,
                        "completion_tokens": 16000,
                        "cached_tokens": 400,
                        "total_tokens": 16500,
                        "cost_usd": 0.02,
                    },
                )

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                chain = FallbackProvider([FailingProvider()], event_logger=store.record_provider_event)
                with self.assertRaises(ProviderError):
                    chain.complete([{"role": "user", "content": "hi"}], max_tokens=10)
                row = dict(store.connection.execute(
                    "SELECT provider, paid, outcome, error_category, prompt_tokens, completion_tokens, cached_tokens, total_tokens, cost_usd "
                    "FROM llm_usage"
                ).fetchone())
                self.assertEqual(row["outcome"], "error")
                self.assertEqual(row["error_category"], "response_quality")
                self.assertEqual(row["paid"], 1)
                self.assertEqual(row["prompt_tokens"], 500)
                self.assertEqual(row["total_tokens"], 16500)
                self.assertAlmostEqual(row["cost_usd"], 0.02)
                with patch.dict(os.environ, {"SKYNET_USD_RUB_RATE": "100"}, clear=False):
                    summary = metrics.usage_summary(store.connection, None)
                self.assertEqual(summary["calls"], 1)
                self.assertEqual(summary["ok_calls"], 0)
                self.assertEqual(summary["failed_calls"], 1)
                self.assertEqual(summary["failed_tokens"], 16500)
                self.assertAlmostEqual(summary["failed_cost_usd"], 0.02)
                self.assertAlmostEqual(summary["paid_cost_usd"], 0.02)
            finally:
                store.close()

    def test_usage_report_renders_window_and_lifetime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                store.connection.execute(
                    "INSERT INTO llm_usage(provider, model, paid, prompt_tokens, completion_tokens, cached_tokens, total_tokens, cost_usd, created_at) "
                    "VALUES ('openrouter_deepseek', 'alias', 1, 1000, 100, 800, 1100, 0.01, ?)",
                    ("2000-01-01T00:00:00Z",),
                )
                report = metrics.usage_report(store, since_days=1.0)
                self.assertEqual(report["lifetime"]["calls"], 1)
                self.assertEqual(report["window"]["calls"], 0)
                text = metrics.format_usage(report)
                self.assertIn("window: calls=0", text)
                self.assertIn("lifetime: calls=1", text)
                self.assertIn("cache_hit=80.0%", text)
            finally:
                store.close()

    def test_openrouter_stream_parses_usage_cost(self) -> None:
        class Response:
            def __iter__(self):
                return iter([
                    b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
                    b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"total_tokens":120,"prompt_tokens":100,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":60},"cost":0.00123}}\n\n',
                    b"data: [DONE]\n\n",
                ])

        provider = OpenRouterProvider(base_url="https://example.invalid", api_key="k", model="alias")
        turn = provider._parse_sse(Response(), idle_seconds=1.0)
        self.assertEqual(turn.prompt_tokens, 100)
        self.assertEqual(turn.cached_tokens, 60)
        self.assertAlmostEqual(turn.cost_usd, 0.00123)
        self.assertEqual(turn.text, "ok")

    def test_openrouter_parse_error_carries_usage_for_the_ledger(self) -> None:
        class Response:
            def __iter__(self):
                return iter([
                    b'data: {"choices":[{"delta":{"reasoning":"thinking hard"}}]}\n\n',
                    b'data: {"choices":[{"delta":{},"finish_reason":"length"}],"usage":{"total_tokens":16500,"prompt_tokens":500,"completion_tokens":16000,"prompt_tokens_details":{"cached_tokens":400},"cost":0.02}}\n\n',
                ])

        provider = OpenRouterProvider(base_url="https://example.invalid", api_key="k", model="alias")
        with self.assertRaises(ProviderError) as raised:
            provider._parse_sse(Response(), idle_seconds=1.0)
        self.assertEqual(raised.exception.category, "response_quality")
        self.assertEqual(raised.exception.usage["total_tokens"], 16500)
        self.assertEqual(raised.exception.usage["cached_tokens"], 400)
        self.assertAlmostEqual(float(raised.exception.usage["cost_usd"]), 0.02)


if __name__ == "__main__":
    unittest.main()
