from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar, cast
from unittest.mock import patch
from urllib import request

from skynet.core.models import ModelTurn
from skynet.providers.errors import ProviderError
from skynet.providers.fallback import FallbackProvider, is_chain_dead_terminal
from skynet.providers.key_rotator import KeyRotator
from skynet.providers.ollama import OllamaCloudProvider
from skynet.providers.openai_compatible import OpenAICompatibleProvider
from skynet.providers.openrouter import OpenRouterProvider

#: Both provider-switch paths are the OWNER's phone controls. When
#: ``state/provider-prefs.json`` exists, ``active_chain_names()`` filters the chain
#: by what the last tick applied -- so one real tap silently changed what the
#: assertions below saw (measured 2026-10-17: a live prefs file turned seven
#: assertions here into ``[] != [the environment's chain]``, while the module was
#: only ever meant to test the environment). Pin both paths to a file that never
#: exists for the whole module; the switch mechanism has its own suite.
_OWNER_SWITCH_ABSENT = Path(tempfile.gettempdir()) / "skynet-tests-no-owner-switches.json"
_SWITCH_PATH_PATCHERS: list[Any] = []


def setUpModule() -> None:
    for target in ("skynet.providers.provider_prefs_path", "skynet.providers.provider_applied_path"):
        patcher = patch(target, return_value=_OWNER_SWITCH_ABSENT)
        patcher.start()
        _SWITCH_PATH_PATCHERS.append(patcher)


def tearDownModule() -> None:
    for patcher in _SWITCH_PATH_PATCHERS:
        patcher.stop()
    _SWITCH_PATH_PATCHERS.clear()


class _Handler(BaseHTTPRequestHandler):
    statuses: ClassVar[list[int]] = []
    bodies: ClassVar[list[str]] = []
    auths: ClassVar[list[str]] = []
    payloads: ClassVar[list[dict[str, Any]]] = []
    reasoning_response = False

    def do_POST(self) -> None:
        _Handler.auths.append(self.headers.get("Authorization", ""))
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            _Handler.payloads.append(cast(dict[str, Any], json.loads(raw.decode())) if raw else {})
        except ValueError:
            _Handler.payloads.append({})
        status = _Handler.statuses.pop(0) if _Handler.statuses else 200
        override = _Handler.bodies.pop(0) if _Handler.bodies else None
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        message = {"content": "ok", "tool_calls": []}
        if _Handler.reasoning_response:
            message = {"content": "We need to analyze this first.", "reasoning_content": "hidden reasoning"}
        body = {"choices": [{"message": message}], "usage": {"total_tokens": 3}}
        payload = override if override is not None else json.dumps(body if status == 200 else {"error": "failed"})
        self.wfile.write(payload.encode())

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"data": []}')

    def log_message(self, format: str, *args: object) -> None:
        del format, args


class ProviderTests(unittest.TestCase):
    def test_http_529_is_retryable_overload(self) -> None:
        self.assertEqual(OpenAICompatibleProvider._classify_status(529), ("server", True, 10.0))
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}/v1"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self) -> None:
        _Handler.statuses = []
        _Handler.bodies = []
        _Handler.auths = []
        _Handler.payloads = []
        _Handler.reasoning_response = False



    def test_fallback_moves_to_next_provider(self) -> None:
        class Failed:
            name = "failed"
            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                from skynet.providers.errors import ProviderError
                raise ProviderError("down", category="network", retryable=True)
        class Good:
            name = "good"
            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                return ModelTurn(text="fallback")
        self.assertEqual(FallbackProvider([Failed(), Good()]).complete([], max_tokens=1).text, "fallback")


    def test_provider_failure_reaches_the_durable_event_log(self) -> None:
        # A provider strike and the whole chain going into cooldown used to be
        # written only to state/runtime.jsonl, so a failed run left no durable
        # post-mortem. The reactor wires the store's record_provider_event as
        # the provider hook; prove the promoted kinds land in event_log.
        from skynet.core.store import StateStore

        class Failed:
            name = "openrouter"
            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                raise ProviderError("down", category="network", retryable=True, cooldown_seconds=30)

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                fallback = FallbackProvider([Failed()])
                fallback.set_event_logger(store.record_provider_event)
                with self.assertRaisesRegex(Exception, "all providers failed"):
                    fallback.complete([], max_tokens=1)
                with self.assertRaisesRegex(Exception, "all providers failed"):
                    fallback.complete([], max_tokens=1)
                kinds = {
                    str(row[0])
                    for row in store.connection.execute(
                        "SELECT kind FROM event_log WHERE kind IN ('fallback_failure', 'fallback_all_cooling')"
                    )
                }
            finally:
                store.close()
        self.assertIn("fallback_failure", kinds)
        self.assertIn("fallback_all_cooling", kinds)


    def test_fallback_skips_provider_during_cooldown(self) -> None:
        from skynet.providers.errors import ProviderError

        class DeepSeek:
            name = "nvidia_deepseek"
            calls = 0
            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                self.calls += 1
                raise ProviderError("rate limited", category="rate_limit", retryable=True, cooldown_seconds=60)

        provider = DeepSeek()
        fallback = FallbackProvider([provider])
        with self.assertRaisesRegex(Exception, "all providers failed"):
            fallback.complete([], max_tokens=1)
        with self.assertRaisesRegex(Exception, "all providers failed"):
            fallback.complete([], max_tokens=1)
        self.assertEqual(provider.calls, 1)

    def test_chain_wide_cooldown_is_waited_out_when_the_horizon_is_short(self) -> None:
        """The live shape: every provider cooling, earliest horizon ~0.5s.

        Measured on state/skynet.sqlite3: 5 of the 21 needs_recovery runs died
        with ZERO strikes purely because the whole chain was inside a cooldown
        whose earliest recorded recovery was 12.2-30.0s away -- two of them
        after 22 and 41 verified steps. A horizon the chain itself declared is
        not a reason to discard an episode that has not tried anything yet.
        """
        class Healthy:
            name = "healthy"
            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                return ModelTurn(text="ok")

        fallback = FallbackProvider([Healthy()], max_wait_for_cooldown_seconds=5.0)
        fallback._blocked_until = {"healthy": time.time() + 0.5}
        started = time.monotonic()
        with self.assertLogs("skynet.providers.fallback", level="INFO") as captured:
            result = fallback.complete([], max_tokens=1)
        self.assertEqual(result.text, "ok")
        self.assertGreaterEqual(time.monotonic() - started, 0.4)
        self.assertTrue(any("fallback_cooldown_wait" in line for line in captured.output))

    def test_a_long_chain_wide_cooldown_is_not_waited_out(self) -> None:
        # The bound exists so a chain that is down for minutes is not waited on
        # inside one call: that decision belongs to the reactor's cross-run
        # backoff, which has its own escalation and jitter.
        class Down:
            name = "down"
            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                raise ProviderError("down", category="network", retryable=True, cooldown_seconds=300)

        fallback = FallbackProvider([Down()], max_wait_for_cooldown_seconds=5.0)
        with self.assertRaisesRegex(Exception, "all providers failed"):
            fallback.complete([], max_tokens=1)
        started = time.monotonic()
        with self.assertRaisesRegex(Exception, "all providers failed"):
            fallback.complete([], max_tokens=1)
        self.assertLess(time.monotonic() - started, 1.0)



    def test_reasoning_leakage_is_retryable(self) -> None:
        _Handler.reasoning_response = True
        provider = OpenAICompatibleProvider(
            name="nvidia",
            base_url=self.base_url,
            api_key="key",
            model="test-model",
            reject_reasoning_leakage=True,
        )
        with self.assertRaisesRegex(ProviderError, "reasoning leakage") as raised:
            provider.complete([{"role": "user", "content": "hard task"}], max_tokens=100)
        self.assertEqual(raised.exception.category, "response_quality")
        self.assertTrue(raised.exception.retryable)




    def test_quota_429_gets_next_day_cooldown(self) -> None:
        noon = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
        with patch("skynet.providers.openai_compatible.utc_datetime_now", return_value=noon):
            category, retryable, cooldown = OpenAICompatibleProvider._classify_status(
                429, '{"error":{"message":"you have reached your monthly usage limit, upgrade for higher limits"}}'
            )
        self.assertEqual(category, "quota")
        self.assertTrue(retryable)
        # The cooldown ends at the next UTC midnight.
        self.assertEqual(cooldown, 12 * 60 * 60)

    def test_plain_429_keeps_the_minute_cooldown(self) -> None:
        category, retryable, cooldown = OpenAICompatibleProvider._classify_status(429, '{"error":{"message":"rate limit exceeded"}}')
        self.assertEqual(category, "rate_limit")
        self.assertTrue(retryable)
        self.assertEqual(cooldown, 60.0)




    def test_openrouter_stream_deadline_is_retryable(self) -> None:
        class Response:
            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
                time.sleep(0.02)
                yield b'data: [DONE]\n\n'

        provider = OpenRouterProvider(
            base_url=self.base_url,
            api_key="openrouter-secret",
            model="openai/gpt-5.6-luna",
            timeout_seconds=0.01,
        )
        with self.assertRaisesRegex(ProviderError, "timed out") as raised:
            provider._parse_sse(Response(), idle_seconds=60.0, deadline=time.monotonic() + 0.01)
        self.assertEqual(raised.exception.category, "network")
        self.assertTrue(raised.exception.retryable)



    def test_openrouter_stream_with_neither_terminator_stays_retryable(self) -> None:
        class Response:
            def __iter__(self):
                return iter([b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'])

        provider = OpenRouterProvider(base_url=self.base_url, api_key="openrouter-secret", model="openai/gpt-5.6-luna")
        with self.assertRaisesRegex(ProviderError, "before \\[DONE\\]") as raised:
            provider._parse_sse(Response(), idle_seconds=60.0)
        self.assertEqual(raised.exception.category, "network")
        self.assertTrue(raised.exception.retryable)

    def test_openrouter_length_stop_with_empty_text_is_retryable(self) -> None:
        """A ceiling stop with no visible content must strike, not "succeed".

        Measured: the planner asked for 16384 tokens, openrouter stopped at
        2240 with an empty text and ``finish_reason='length'``, and the ladder
        returned it as a success -- so no retry or fallback ever ran.
        """
        class Response:
            def __iter__(self):
                return iter([
                    b'data: {"choices":[{"delta":{"reasoning":"thinking hard"}}]}\n\n',
                    b'data: {"choices":[{"delta":{},"finish_reason":"length"}],"usage":{"total_tokens":2240}}\n\n',
                ])

        provider = OpenRouterProvider(base_url=self.base_url, api_key="openrouter-secret", model="openai/gpt-5.6-luna")
        with self.assertRaises(ProviderError) as raised:
            provider._parse_sse(Response(), idle_seconds=60.0)
        self.assertEqual(raised.exception.category, "response_quality")
        self.assertTrue(raised.exception.retryable)







    def test_length_stop_with_empty_text_is_a_retryable_provider_error(self) -> None:
        """The output-ceiling guard: no visible content means no usable answer.

        Returning an empty ``length`` turn as success is what let the
        ceiling freeze the planner for seven hours.
        """
        from skynet.providers.errors import ProviderError

        provider = OpenAICompatibleProvider(name="nemotron", base_url=self.base_url, api_key="key", model="m")
        with self.assertRaises(ProviderError) as raised:
            provider._parse(
                {"choices": [{"message": {"content": "", "reasoning_content": "thinking"}, "finish_reason": "length"}]}
            )
        self.assertEqual(raised.exception.category, "response_quality")
        self.assertTrue(raised.exception.retryable)


    def test_proxy_403_is_a_fatal_auth_error(self) -> None:
        """With no Tor circuit to rotate, a proxy 403 is a fatal auth error."""
        provider = OpenAICompatibleProvider(
            name="nemotron", base_url=self.base_url, api_key="key", model="m", proxy_url="socks5://127.0.0.1:10808"
        )
        _Handler.statuses = [403]
        with (
            patch.object(OpenAICompatibleProvider, "_urlopen", lambda self, req, timeout: request.urlopen(req, timeout=timeout)),
            self.assertRaises(ProviderError) as raised,
        ):
            provider.complete([{"role": "user", "content": "hello"}], max_tokens=10)
        self.assertEqual(raised.exception.category, "auth")
        self.assertFalse(raised.exception.retryable)
        self.assertEqual(_Handler.statuses, [], "a 403 must not spend a second request")

    def test_a_successful_strike_clears_the_provider_cooldown(self) -> None:
        """A provider that just answered must not stay cooling down.

        Measured on the live switch: a 500 on one step put nemotron in
        a 30s cooldown, the same step's retry then succeeded, and the following
        step was skipped as still cooling down -- aborting the run and, after
        three such aborts, escalating to provider_lockout while the provider was
        actively answering.
        """
        class Flaky:
            name = "flaky"

            def __init__(self) -> None:
                self.calls = 0

            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                self.calls += 1
                if self.calls == 1:
                    raise ProviderError("boom", category="server", retryable=True, cooldown_seconds=30.0)
                return ModelTurn(text="ok", finish_reason="stop")

        captured: list[tuple[str, dict[str, object]]] = []
        provider = FallbackProvider([Flaky()], attempts_per_provider=2, attempt_waits=(0.0,))
        provider.set_event_logger(lambda event, payload: captured.append((event, payload)))
        self.assertEqual(provider.complete([], max_tokens=1, patient=True).text, "ok")
        self.assertEqual(provider._blocked_remaining(), {}, "a success must clear the cooldown it disproved")
        # The next step of the same run must reach the provider, not skip it.
        self.assertEqual(provider.complete([], max_tokens=1, patient=True).text, "ok")
        self.assertFalse(any(event == "fallback_skipped" for event, _ in captured))





    def test_patient_locks_a_provider_after_its_last_strike(self) -> None:
        from skynet.providers.errors import ProviderError

        class Down:
            name = "down"

            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                raise ProviderError("down", category="server", retryable=True, cooldown_seconds=10.0)

        events: list[tuple[str, dict[str, object]]] = []
        fallback = FallbackProvider([Down()], attempts_per_provider=2, attempt_waits=(0.0,), provider_block_seconds=300.0)
        fallback.set_event_logger(lambda event, payload: events.append((event, payload)))
        with self.assertRaisesRegex(Exception, "dead passes"):
            fallback.complete([], max_tokens=1, patient=True)
        remaining = fallback._blocked_remaining()["down"]
        # The provider's own 10s cooldown does not shorten the owner's 5-minute
        # block: a category/countdown number is not the provider's word.
        self.assertGreaterEqual(remaining, 299.0)
        self.assertTrue(any(event == "fallback_provider_blocked" for event, _ in events))


    def test_patient_ends_after_the_configured_dead_passes(self) -> None:
        from skynet.providers.errors import ProviderError

        seen: list[str] = []

        class Down:
            name = "a"

            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                seen.append(self.name)
                # A provider-stated short cooldown wins over the category floor
                # (the owner's rule), so the test does not sleep out the 30s
                # network floor between passes.
                raise ProviderError("down", category="network", retryable=True, cooldown_seconds=0.01, cooldown_explicit=True)

        fallback = FallbackProvider(
            [Down()],
            attempts_per_provider=1,
            provider_block_seconds=0.05,
            dead_passes=3,
            call_deadline_seconds=0.0,
        )
        events: list[str] = []
        fallback.set_event_logger(lambda event, _payload: events.append(event))
        with self.assertRaises(ProviderError) as raised:
            fallback.complete([], max_tokens=1, patient=True)
        self.assertTrue(is_chain_dead_terminal(str(raised.exception)))
        # Three whole-chain passes, each provider struck once per pass.
        self.assertEqual(seen, ["a", "a", "a"])
        self.assertEqual(events.count("fallback_dead_pass"), 2)



    def test_patient_aborts_at_once_on_a_broken_request(self) -> None:
        from skynet.providers.errors import ProviderError

        class Broken:
            name = "broken"
            calls = 0

            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                self.calls += 1
                raise ProviderError("bad request", category="invalid_request", retryable=False)

        broken = Broken()
        fallback = FallbackProvider([broken], attempts_per_provider=4, attempt_waits=(0.0, 0.0, 0.0))
        with self.assertRaises(ProviderError):
            fallback.complete([], max_tokens=1, patient=True)
        self.assertEqual(broken.calls, 1, "a broken request must not be retried across the ladder")

    def test_patient_uses_idle_budget_for_streamers_and_whole_wait_otherwise(self) -> None:
        from skynet.providers.errors import ProviderError

        class Streamer:
            name = "streamer"
            streams = True
            accepts_timeout_override = True
            seen: ClassVar[list[float | None]] = []

            def complete(self, *_args: object, timeout_seconds: float | None = None, **_kwargs: object) -> ModelTurn:
                self.seen.append(timeout_seconds)
                raise ProviderError("busy", category="server", retryable=True)

        class Silent:
            name = "silent"
            accepts_timeout_override = True
            seen: ClassVar[list[float | None]] = []

            def complete(self, *_args: object, timeout_seconds: float | None = None, **_kwargs: object) -> ModelTurn:
                self.seen.append(timeout_seconds)
                raise ProviderError("busy", category="server", retryable=True)

        streamer, silent = Streamer(), Silent()
        fallback = FallbackProvider(
            [streamer, silent],
            attempts_per_provider=1,
            provider_block_seconds=0.0,
            dead_passes=1,
            stream_idle_seconds=120.0,
            attempt_timeout_seconds=900.0,
        )
        with self.assertRaises(ProviderError):
            fallback.complete([], max_tokens=1, patient=True)
        self.assertEqual(streamer.seen, [120.0], "a streamer is bounded by silence between chunks")
        self.assertEqual(silent.seen, [900.0], "a silent provider gets the whole-think budget")


    def test_openrouter_stream_deadline_still_bounds_a_runaway_stream(self) -> None:
        class Response:
            def __enter__(self) -> Response:
                return self

            def __exit__(self, *_exc: object) -> bool:
                return False

            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
                time.sleep(0.05)
                yield b'data: [DONE]\n\n'

        provider = OpenRouterProvider(
            base_url=self.base_url,
            api_key="openrouter-secret",
            model="m",
            timeout_seconds=5.0,
            stream_deadline_seconds=0.01,
            max_attempts=1,
        )
        with patch("skynet.providers.openrouter.request.urlopen", return_value=Response()), self.assertRaisesRegex(Exception, "timed out"):
            provider.complete([], max_tokens=1)







































    def test_all_keys_permanent_gives_positive_backoff_and_message(self) -> None:
        rotator = KeyRotator(["one", "two"], permanent_backoff_seconds=1800.0)
        rotator.mark_failed(0, permanent=True)
        rotator.mark_failed(1, permanent=True)
        self.assertGreater(rotator.earliest_available_in(), 0.0)
        self.assertEqual(rotator.total, 2)

        provider = OllamaCloudProvider(self.base_url, ["one", "two"], "test-model")
        provider._rotator.mark_failed(0, permanent=True)
        provider._rotator.mark_failed(1, permanent=True)
        with self.assertRaises(ProviderError) as raised:
            provider.complete([{"role": "user", "content": "hi"}], max_tokens=5)
        tail = str(raised.exception).split("exhausted:", 1)[1].strip()
        self.assertTrue(tail)
        self.assertGreater(raised.exception.cooldown_seconds, 0.0)






    def test_call_deadline_ends_the_patient_cycle(self) -> None:
        class Slow:
            name = "slow"
            calls = 0

            def complete(self, *_args: object, **_kwargs: object) -> ModelTurn:
                self.calls += 1
                time.sleep(0.05)
                raise ProviderError("busy", category="server", retryable=True, cooldown_seconds=0.0)

        slow = Slow()
        fallback = FallbackProvider(
            [slow],
            attempts_per_provider=3,
            attempt_waits=(0.05, 0.05),
            provider_block_seconds=0.05,
            dead_passes=3,
            call_deadline_seconds=0.01,
        )
        with self.assertRaises(ProviderError):
            fallback.complete([], max_tokens=1, patient=True)
        self.assertEqual(slow.calls, 1)











