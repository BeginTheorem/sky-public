"""Session naming: title parsing, fallbacks and the bounded provider request."""

from __future__ import annotations

import os
import time
import unittest
from typing import cast
from unittest import mock

from skynet.core import session_title
from skynet.core.models import ModelTurn
from skynet.providers.provider import LLMProvider


class _FixedProvider:
    supports_call_deadline = False

    def __init__(self, text: str | None = None, *, raise_error: bool = False, sleep: float = 0.0) -> None:
        self.text = text
        self.raise_error = raise_error
        self.sleep = sleep

    def complete(self, messages, *, max_tokens, deadline=None):
        del messages, max_tokens
        if self.sleep:
            time.sleep(self.sleep)
        if self.raise_error:
            raise RuntimeError("provider down")
        return ModelTurn(text=self.text or "", usage_tokens=1)

    def complete_with_deadline(self, messages, *, max_tokens, deadline):
        return self.complete(messages, max_tokens=max_tokens, deadline=deadline)


def _provider(text: str | None = None, *, raise_error: bool = False, sleep: float = 0.0) -> LLMProvider:
    return cast(LLMProvider, _FixedProvider(text, raise_error=raise_error, sleep=sleep))


class SessionTitleTests(unittest.TestCase):

    def test_environment_and_first_clause(self) -> None:
        with mock.patch.dict(os.environ, {"SKYNET_SESSION_NAMING": "yes"}):
            self.assertTrue(session_title.naming_enabled())
        with mock.patch.dict(os.environ, {"SKYNET_SESSION_NAMING": "", "SKYNET_SESSION_NAMING_TIMEOUT": "bad"}):
            self.assertFalse(session_title.naming_enabled())
            self.assertEqual(session_title.naming_timeout_seconds(), session_title.DEFAULT_TIMEOUT_SECONDS)
        self.assertEqual(session_title.first_clause("Cycle 1 -- sentence"), "Cycle 1")
        self.assertEqual(session_title.first_clause("Cycle 2 — long"), "Cycle 2")
        self.assertEqual(session_title.first_clause("Short"), "Short")

    def test_build_messages_and_title_parsing(self) -> None:
        messages = session_title.build_messages(
            {"title": "Investigate"}, {"task": {"title": "Do X"}, "goal": {"title": "G"}}
        )
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Do X", messages[1]["content"])
        self.assertIsNone(session_title.parse_title(""))
        self.assertIsNone(session_title.parse_title("{not json"))
        self.assertIsNone(session_title.parse_title('{"title": ""}'))
        self.assertIsNone(session_title.parse_title("a"))
        self.assertEqual(session_title.parse_title('{"title": "Fresh name."}'), "Fresh name")
        self.assertEqual(session_title.parse_title('  "Quoted name" '), "Quoted name")
        self.assertEqual(session_title.fallback_title({"title": "Cycle 1 -- sentence"}, None), "Cycle 1")
        self.assertEqual(session_title.fallback_title(None, {"task": {"title": "Task name"}}), "Task name")
        self.assertEqual(session_title.fallback_title(None, None), "session")

    def test_propose_session_title_success_error_and_fallback(self) -> None:
        intention = {"title": "Fallback -- detail"}
        self.assertEqual(
            session_title.propose_session_title(_provider('{"title": "Deep dive"}'), intention, None, timeout_seconds=2.0),
            "Deep dive",
        )
        self.assertEqual(
            session_title.propose_session_title(_provider(raise_error=True), intention, None, timeout_seconds=2.0),
            "Fallback",
        )
        self.assertEqual(
            session_title.propose_session_title(_provider(""), intention, None, timeout_seconds=2.0),
            "Fallback",
        )

    def test_a_slow_provider_times_out_to_the_fallback_and_releases_the_lock(self) -> None:
        with mock.patch.object(session_title, "_IN_FLIGHT") as lock_mock:
            lock_mock.acquire.return_value = False
            self.assertEqual(session_title.propose_session_title(_provider("x"), {"title": "Busy"}, None), "Busy")
            lock_mock.acquire.assert_called_once_with(blocking=False)
        started = time.monotonic()
        title = session_title.propose_session_title(_provider("Slow", sleep=0.4), {"title": "Slow cycle"}, None, timeout_seconds=0.05)
        self.assertEqual(title, "Slow cycle")
        self.assertLess(time.monotonic() - started, 0.35)
        time.sleep(0.5)


if __name__ == "__main__":
    unittest.main()
