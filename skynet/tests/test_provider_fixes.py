"""Provider regressions from the 2026-12-24 audit.

Pins the contracts that had drifted: a non-retryable fault gets one strike and
the same cooldown floor in both cycles, Ollama keeps auth chain-fatal, the trim
honours its limit, the SSE stream parser matches the base parser's quality
guards, and the rung's own timeout is not dead.
"""

from __future__ import annotations

import unittest
from collections.abc import Sequence
from typing import Any, ClassVar
from unittest.mock import patch

from skynet.core.model_contracts import trim_to_limit
from skynet.core.models import ModelTurn
from skynet.providers.errors import ProviderError
from skynet.providers.fallback import BILLING_PROVIDER_COOLDOWN_SECONDS, FallbackProvider
from skynet.providers.ollama import OllamaCloudProvider
from skynet.providers.openai_compatible import OpenAICompatibleProvider
from skynet.providers.openrouter import OpenRouterProvider


class _Paid:
    name = "paid"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
        self.calls += 1
        raise ProviderError("insufficient balance", category="billing", retryable=False, cooldown_seconds=0.0)


class NonRetryableAndFloorTests(unittest.TestCase):
    def test_patient_gives_a_non_retryable_fault_one_strike_and_the_billing_floor(self) -> None:
        paid = _Paid()
        fallback = FallbackProvider(
            [paid], attempts_per_provider=3, attempt_waits=(0.0, 0.0), provider_block_seconds=300.0, dead_passes=1,
        )
        with self.assertRaises(ProviderError):
            fallback.complete([], max_tokens=1, patient=True)
        self.assertEqual(paid.calls, 1, "billing must not be retried across the grouped strikes")
        remaining = fallback._blocked_remaining()["paid"]
        self.assertGreaterEqual(remaining, BILLING_PROVIDER_COOLDOWN_SECONDS - 1.0)

    def test_sequential_gives_one_strike_and_the_billing_floor(self) -> None:
        paid = _Paid()
        fallback = FallbackProvider([paid], attempts_per_provider=4, attempt_waits=(0.0, 0.0, 0.0))
        with self.assertRaises(ProviderError) as raised:
            fallback.complete([], max_tokens=1)
        self.assertIn("after 1 attempts", str(raised.exception))
        self.assertEqual(paid.calls, 1)
        remaining = fallback._blocked_remaining()["paid"]
        self.assertGreaterEqual(remaining, BILLING_PROVIDER_COOLDOWN_SECONDS - 1.0)

    def test_an_unexpected_exception_still_cools_the_rung(self) -> None:
        class Crashy:
            name = "crashy"

            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                raise RuntimeError("socket exploded")

        fallback = FallbackProvider([Crashy()])
        with self.assertRaises(ProviderError):
            fallback.complete([], max_tokens=1)
        self.assertIn("crashy", fallback._blocked_remaining())


class ActiveSetTests(unittest.TestCase):
    def test_an_explicitly_empty_active_set_is_not_the_full_chain(self) -> None:
        class Ok:
            name = "ok"

            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                return ModelTurn(text="answer")

        fallback = FallbackProvider([Ok()], active_names=list)
        with self.assertRaisesRegex(ProviderError, "no active provider"):
            fallback.complete([], max_tokens=1)

    def test_empty_active_set_with_an_unmatchable_name_is_also_refused(self) -> None:
        class Ok:
            name = "ok"

            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                return ModelTurn(text="answer")

        fallback = FallbackProvider([Ok()], active_names=lambda: ["renamed"])
        with self.assertRaisesRegex(ProviderError, "no active provider"):
            fallback.complete([], max_tokens=1)


class TimeoutPolicyTests(unittest.TestCase):
    def test_a_rung_timeout_is_not_overridden_by_the_global_budget(self) -> None:
        class Tight:
            name = "tight"
            timeout_seconds = 120.0
            accepts_timeout_override = True
            seen: ClassVar[list[float | None]] = []

            def complete(self, *_args: object, timeout_seconds: float | None = None, **_kwargs: object) -> ModelTurn:
                self.seen.append(timeout_seconds)
                raise ProviderError("busy", category="server", retryable=True)

        class Streamer:
            name = "streamer"
            streams = True
            chunk_timeout_seconds = 900.0
            accepts_timeout_override = True
            seen: ClassVar[list[float | None]] = []

            def complete(self, *_args: object, timeout_seconds: float | None = None, **_kwargs: object) -> ModelTurn:
                self.seen.append(timeout_seconds)
                raise ProviderError("busy", category="server", retryable=True)

        tight, streamer = Tight(), Streamer()
        fallback = FallbackProvider([tight, streamer], attempt_timeout_seconds=900.0, stream_idle_seconds=120.0, dead_passes=1)
        with self.assertRaises(ProviderError):
            fallback.complete([], max_tokens=1, patient=True)
        self.assertEqual(tight.seen, [120.0], "the rung's own whole-wait timeout caps the global budget")
        self.assertEqual(streamer.seen, [900.0], "a streamer keeps its own silence budget")


class OllamaAuthTests(unittest.TestCase):
    def test_all_keys_rejected_is_a_chain_fatal_auth_error(self) -> None:
        provider = OllamaCloudProvider(base_url="http://127.0.0.1:1", keys=["k1", "k2"], model="m", max_attempts=2)
        auth = ProviderError("bad key", category="auth", retryable=False, provider="ollama_gemma", model="m")
        with patch.object(OpenAICompatibleProvider, "complete", side_effect=auth), self.assertRaises(ProviderError) as raised:
            provider.complete([], max_tokens=10)
        self.assertEqual(raised.exception.category, "auth")
        self.assertFalse(raised.exception.retryable)


class TrimLimitTests(unittest.TestCase):
    def test_trim_never_exceeds_the_limit(self) -> None:
        samples = (
            "abcdefghi. x",
            "word " * 30,
            "x" * 300,
            "Sentence one. Sentence two. Sentence three.",
            "a" * 11 + ".",
        )
        for text in samples:
            for limit in range(1, 25):
                trimmed = trim_to_limit(text, limit)
                self.assertLessEqual(len(trimmed), limit, (text[:20], limit, len(trimmed)))


class _FakeResponse:
    def __init__(self, lines: Sequence[bytes]) -> None:
        self._lines = list(lines)

    def __iter__(self) -> Any:
        return iter(self._lines)


class OpenRouterParityTests(unittest.TestCase):
    def _provider(self) -> OpenRouterProvider:
        return OpenRouterProvider(base_url="https://example.invalid", api_key="k", model="m")

    def test_finish_reason_error_is_a_quality_failure(self) -> None:
        response = _FakeResponse([b'data: {"choices":[{"delta":{},"finish_reason":"error"}]}\n\n', b"data: [DONE]\n\n"])
        with self.assertRaises(ProviderError) as raised:
            self._provider()._parse_sse(response, idle_seconds=1.0)
        self.assertEqual(raised.exception.category, "response_quality")

    def test_a_non_object_chunk_is_invalid_response_not_a_crash(self) -> None:
        response = _FakeResponse([b"data: []\n\n", b"data: [DONE]\n\n"])
        with self.assertRaises(ProviderError) as raised:
            self._provider()._parse_sse(response, idle_seconds=1.0)
        self.assertEqual(raised.exception.category, "invalid_response")

    def test_empty_streamed_tool_arguments_are_a_malformed_call(self) -> None:
        response = _FakeResponse([
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"f","arguments":""}}]}}]}\n\n',
            b"data: [DONE]\n\n",
        ])
        with self.assertRaises(ProviderError) as raised:
            self._provider()._parse_sse(response, idle_seconds=1.0)
        self.assertEqual(raised.exception.category, "invalid_response")


if __name__ == "__main__":
    unittest.main()
