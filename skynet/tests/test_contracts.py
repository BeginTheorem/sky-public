"""Split from the former monolithic CoreTests suite."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from skynet.core.models import ModelTurn, RunStatus
from skynet.core.reactor import Reactor, ReactorConfig
from skynet.providers.errors import ProviderError


class CoreTests(unittest.TestCase):



    def test_provider_error_classification(self) -> None:
        self.assertFalse(ProviderError("auth", category="auth").retryable)
        self.assertTrue(ProviderError("busy", category="rate_limit", retryable=True).retryable)
    def test_finish_contract_rejects_missing_evidence(self) -> None:
        from skynet.core.model_contracts import FINISH_REPORT_SCHEMA, parse_json_object, validate_shape
        with self.assertRaises(ValueError):
            validate_shape(parse_json_object('{"status":"COMPLETED"}'), FINISH_REPORT_SCHEMA)












    def test_integer_schema_rejects_string(self) -> None:
        from skynet.core.model_contracts import validate_shape
        schema = {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"], "additionalProperties": False}
        validate_shape({"count": 3}, schema)
        with self.assertRaises(ValueError):
            validate_shape({"count": "3"}, schema)
        with self.assertRaises(ValueError):
            validate_shape({"count": True}, schema)
    def test_model_finish_report_does_not_mutate_orchestration_state(self) -> None:
        class ReportProvider:
            def complete(self, messages, *, max_tokens, tools=()):
                if len(messages) == 2:
                    return ModelTurn(text=json.dumps({"status": "completed", "new_goals": [{"title": "must not be applied"}], "evaluation": {"value_estimate": 1.0}}))
                return ModelTurn(text="plain report")

        with tempfile.TemporaryDirectory() as directory:
            reactor = Reactor(ReportProvider(), {}, ReactorConfig(state_path=Path(directory) / "state.sqlite3"))
            # The claim is COMPLETED, but no tool evidence verifies progress, so
            # the durable verdict (and tick's return) is BLOCKED: the model's
            # report never decides the orchestration status by itself.
            self.assertEqual(reactor.tick("report-test"), RunStatus.BLOCKED)
            self.assertIsNone(reactor.store.connection.execute("SELECT title FROM goals WHERE title='must not be applied'").fetchone())
            reactor.close()
