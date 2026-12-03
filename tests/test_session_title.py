"""The bounded request that names a cycle, like a chat titles a thread.

The WebUI shows a session name, so the reactor asks the chain once per cycle for a
short title. These tests pin the reply parsing, the fallback, and that a broken or
too-slow provider never raises -- a name is decoration, not a lifecycle step.
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from skynet import session_title
from skynet.models import ModelTurn


class _Provider:
    def __init__(self, *, text: str = "", error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.calls = 0

    def complete(self, messages, *, max_tokens, tools=()):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return ModelTurn(text=self.text)


class ParseTitleTests(unittest.TestCase):
    def test_reads_a_json_title(self) -> None:
        self.assertEqual(session_title.parse_title('{"title": "NASDAQ Composite"}'), "NASDAQ Composite")

    def test_strips_quotes_and_a_trailing_period(self) -> None:
        self.assertEqual(session_title.parse_title('"Syft CPE gap."'), "Syft CPE gap")

    def test_plain_text_is_accepted(self) -> None:
        self.assertEqual(session_title.parse_title("Log4Shell reproduction"), "Log4Shell reproduction")

    def test_degenerate_replies_have_no_title(self) -> None:
        self.assertIsNone(session_title.parse_title(""))
        self.assertIsNone(session_title.parse_title("{not json"))
        self.assertIsNone(session_title.parse_title("a"))

    def test_only_the_first_line_is_kept(self) -> None:
        self.assertEqual(session_title.parse_title('{"title": "One"}\nsecond'), "One")


class FallbackTitleTests(unittest.TestCase):
    def test_uses_the_first_clause_of_the_intention(self) -> None:
        self.assertEqual(session_title.fallback_title({"title": "Audit grype -- and more"}, None), "Audit grype")

    def test_uses_the_task_title_when_the_intention_is_empty(self) -> None:
        self.assertEqual(session_title.fallback_title({}, {"task": {"title": "Reproduce Log4Shell"}}), "Reproduce Log4Shell")

    def test_never_returns_empty(self) -> None:
        self.assertEqual(session_title.fallback_title(None, None), "session")


class ProposeTitleTests(unittest.TestCase):
    def test_returns_the_model_title(self) -> None:
        provider = _Provider(text='{"title": "Syft CPE mismatch"}')
        self.assertEqual(session_title.propose_session_title(provider, {"title": "fallback"}, None), "Syft CPE mismatch")
        self.assertEqual(provider.calls, 1)

    def test_falls_back_when_the_provider_errors(self) -> None:
        provider = _Provider(error=RuntimeError("chain dead"))
        self.assertEqual(session_title.propose_session_title(provider, {"title": "Audit grype -- x"}, None), "Audit grype")

    def test_falls_back_on_a_degenerate_reply(self) -> None:
        provider = _Provider(text="")
        self.assertEqual(session_title.propose_session_title(provider, {"title": "Named work"}, None), "Named work")

    def test_naming_is_off_by_default(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(session_title.naming_enabled())

    def test_naming_turns_on_with_the_env(self) -> None:
        with patch.dict(os.environ, {"SKYNET_SESSION_NAMING": "1"}):
            self.assertTrue(session_title.naming_enabled())


if __name__ == "__main__":
    unittest.main()
