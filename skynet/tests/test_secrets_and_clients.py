"""Secrets and owner-channel regressions from the 2026-12-24 audit."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skynet.clients.telegram.outbox import OutboxDrainer, OutboxRateLimitError
from skynet.core.owner_channel import answer_owner_question
from skynet.core.prompts import validate as validate_prompt
from skynet.core.redaction import redact
from skynet.core.store import StateStore
from skynet.core.system_probe import SystemProbe, SystemProbeLog


class RedactionTests(unittest.TestCase):
    def test_one_table_covers_every_secret_shape(self) -> None:
        cases = (
            "sk-" + "abcdefghijklmnop" + "1234",
            "Bearer eyJhbGciOi.payload.sig",
            '123456789:AA' + 'HdqTcvCH1vGWJxfSeofSAs0K5PALDsaw',
            "api_key=supersecretvalue",
            "token=abc123",
            '{"api_key": "value-in-json"}',
            '"token":"value-in-json"',
            "ghp_" + "abcdefghijklmnopqrstuvwxyz0123",
            "Authorization: Basic dXNlcjpwYXNz",
        )
        for text in cases:
            cleaned = redact(text)
            self.assertNotEqual(cleaned, text, f"secret survived redaction: {text}")
            self.assertTrue("[REDACTED]" in cleaned or "[redacted]" in cleaned or "[bot-token]" in cleaned, cleaned)


class SystemProbeSecretsTests(unittest.TestCase):
    def test_probe_log_redacts_secrets_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "probe.jsonl"
            SystemProbeLog(log_path).write({"processes": {"top": [{"cmdline": "python -c api_key=sk-supersecret123456"}]}})
            written = log_path.read_text(encoding="utf-8")
            self.assertNotIn("sk-supersecret123456", written)
            self.assertIn("[redacted]", written.lower())

    def test_bash_history_lines_are_redacted_at_the_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            (home / ".bash_history").write_text("export TOKEN=tok_secret_value\nls -la\n", encoding="utf-8")
            probe = SystemProbe(home, services=[])
            with patch.dict(os.environ, {"HOME": str(home)}):
                history = probe._bash_history()
            # Two different ways the secret could be spelled: either redacted
            # with the shared table or the file is absent; never the raw token.
            joined = "\n".join(history)
            self.assertNotIn("tok_secret_value", joined)


class OwnerAnswerTests(unittest.TestCase):
    def test_one_validator_decides_every_channel(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                question_id = store.ask_question("Proceed?", options=["yes", "no"], ttl_seconds=3600)
                bad = answer_owner_question(store, question_id, "maybe", source="webui", enforce_options=True)
                self.assertFalse(bad["ok"])
                self.assertEqual(bad["status"], "invalid")
                free_text = answer_owner_question(store, question_id, "да, но осторожно", source="telegram", enforce_options=False)
                self.assertTrue(free_text["ok"], free_text)
                again = answer_owner_question(store, question_id, "yes", source="webui", enforce_options=True)
                self.assertFalse(again["ok"])
                self.assertEqual(again["status"], "closed")
                unknown = answer_owner_question(store, "nope", "yes", source="webui")
                self.assertEqual(unknown["status"], "unknown")
            finally:
                store.close()

    def test_expired_question_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                question_id = store.ask_question("Proceed?", options=["yes", "no"], ttl_seconds=60)
                store.connection.execute("UPDATE user_questions SET expires_at='2000-01-01T00:00:00Z' WHERE question_id=?", (question_id,))
                result = answer_owner_question(store, question_id, "yes", source="webui")
                self.assertFalse(result["ok"])
                self.assertEqual(result["status"], "expired")
            finally:
                store.close()


class PromptBatchTests(unittest.TestCase):
    def test_validate_rejects_the_same_shapes_without_writing(self) -> None:
        with self.assertRaises(ValueError):
            validate_prompt("roadmap_tasks", [{"title": "missing fact"}])
        with self.assertRaises(ValueError):
            validate_prompt("canonical_memories", "not a list")
        validate_prompt("roadmap_tasks", [{"title": "t", "expected_fact": "f"}])
        validate_prompt("canonical_memories", ["a fact"])


class _AlwaysRateLimited:
    def __init__(self) -> None:
        self.calls = 0

    def send(self, text: str) -> None:
        self.calls += 1
        raise OutboxRateLimitError(1.0)


class OutboxRateLimitTests(unittest.TestCase):
    def test_exhausted_retries_defer_instead_of_spending_an_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                store.add_outbox("agent_response", {"run_id": "r1", "status": "completed", "report": "{}"})
                transport = _AlwaysRateLimited()
                drainer = OutboxDrainer(store, transport, sleep=lambda _s: None, block_on_rate_limit=True, max_attempts=3)
                drainer.drain()
                row = store.connection.execute("SELECT delivery_state, last_error FROM outbox").fetchone()
                self.assertEqual(row["delivery_state"], "pending", "a channel limit is not a message failure")
                self.assertIn("deferred", str(row["last_error"]))
                self.assertGreaterEqual(transport.calls, 2)
            finally:
                store.close()

    def test_backlog_suppression_never_drops_a_critical_alert_or_question(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                critical = store.add_outbox("alert", {"kind": "host_down", "severity": "critical", "message": "down"})
                question = store.add_outbox("user_question", {"question": "Proceed?", "question_id": "q1"})
                for index in range(5):
                    store.add_outbox("agent_response", {"run_id": f"r{index}", "status": "completed", "report": "{}"})
                store.connection.execute("UPDATE outbox SET created_at='2020-01-01T00:00:00Z' WHERE message_id IN (?, ?)", (critical, question))
                drainer = OutboxDrainer(store, _AlwaysRateLimited(), backlog_limit=2, sleep=lambda _s: None, block_on_rate_limit=True, max_attempts=1)
                drainer._suppress_backlog()
                protected = store.connection.execute(
                    "SELECT COUNT(*) FROM outbox WHERE message_id IN (?, ?) AND delivery_state='pending' AND last_error IS NULL",
                    (critical, question),
                ).fetchone()[0]
                self.assertEqual(protected, 2)
                self.assertGreaterEqual(store.connection.execute("SELECT COUNT(*) FROM outbox WHERE delivery_state='dead'").fetchone()[0], 1)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
