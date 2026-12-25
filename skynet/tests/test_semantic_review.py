"""Semantic review gate: parsing, fail-closed manager wiring and digest binding."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

from skynet.core.models import ModelTurn
from skynet.core.self_improvement import SEMANTIC_REVIEW_REJECTED, SEMANTIC_REVIEW_UNAVAILABLE, SelfImprovementError, SelfImprovementManager
from skynet.core.semantic_review import ProviderSemanticReviewer, build_review_messages, parse_semantic_verdict
from skynet.tests.helpers import commit_all, git_repo

HYPOTHESIS = {
    "problem": "value is wrong",
    "expected_behavior": "value becomes two",
    "evidence": "module.py:1",
    "validation": "run the smoke test",
    "rollback_condition": "revert if the gate fails",
}


class SemanticParseTest(unittest.TestCase):
    def test_a_plain_json_verdict_parses(self) -> None:
        verdict = parse_semantic_verdict('{"verdict":"approve","reason":"focused fix","digest":"abc"}')
        self.assertEqual((verdict.verdict, verdict.reason, verdict.digest), ("approve", "focused fix", "abc"))


    def test_malformed_or_incomplete_replies_raise(self) -> None:
        for text in ("", "not json", '{"verdict":"maybe","reason":"x"}', '{"verdict":"approve"}', '{"verdict":"approve","reason":""}'):
            with self.assertRaises(ValueError, msg=text):
                parse_semantic_verdict(text)

    def test_messages_are_bounded_and_carry_the_digest(self) -> None:
        messages = build_review_messages(
            {
                "proposal_id": "p1",
                "paths": ["module.py"],
                "digest": "deadbeef",
                "diff": "x" * 500,
                "hypothesis": HYPOTHESIS,
            },
            max_diff_chars=100,
        )
        self.assertEqual(messages[0]["role"], "system")
        payload = json.loads(messages[1]["content"])
        self.assertEqual(payload["digest"], "deadbeef")
        self.assertEqual(payload["problem"], "value is wrong")
        self.assertIn("diff truncated at 100 chars", payload["diff"])

    def test_messages_serialise_the_staged_change_before_the_proposer_claim(self) -> None:
        messages = build_review_messages(
            {
                "proposal_id": "p1",
                "paths": ["module.py"],
                "digest": "deadbeef",
                "diff": "@@ -1 +1 @@\n-value = 1\n+value = 2\n",
                "hypothesis": HYPOTHESIS,
            }
        )
        content = str(messages[1]["content"])
        order = [content.index(key) for key in ('"paths"', '"digest"', '"diff"', '"problem"', '"evidence"')]
        self.assertEqual(order, sorted(order))
        self.assertIn("+value = 2", content)
        self.assertIn("value is wrong", content)

    def test_provider_reviewer_returns_the_parsed_verdict(self) -> None:
        class Fake:
            def complete(self, messages: Any, *, max_tokens: int, tools: Any = ()) -> ModelTurn:
                return ModelTurn(text='{"verdict":"approve","reason":"ok","digest":"d1"}')

        result = ProviderSemanticReviewer(Fake())({"digest": "d1", "diff": "", "hypothesis": {}, "paths": []})  # type: ignore[arg-type]
        self.assertEqual(result, {"verdict": "approve", "reason": "ok", "digest": "d1"})

    def test_provider_reviewer_falls_back_to_reasoning_content_when_text_is_empty(self) -> None:
        """A reasoning model that spends max_tokens thinking returns text="" and the verdict in reasoning_content."""

        class Fake:
            def complete(self, messages: Any, *, max_tokens: int, tools: Any = ()) -> ModelTurn:
                return ModelTurn(
                    text="",
                    reasoning_content='{"verdict":"approve","reason":"ok","digest":"d1"}',
                    finish_reason="length",
                )

        result = ProviderSemanticReviewer(Fake())({"digest": "d1", "diff": "", "hypothesis": {}, "paths": []})  # type: ignore[arg-type]
        self.assertEqual(result, {"verdict": "approve", "reason": "ok", "digest": "d1"})

    def test_provider_reviewer_takes_max_tokens_from_the_env_override(self) -> None:
        """DEFAULT_MAX_TOKENS is 4096 (512 starved reasoning models); an operator can override it."""
        seen: list[int] = []
        request: dict[str, object] = {"digest": "d1", "diff": "", "hypothesis": {}, "paths": []}

        class Fake:
            def complete(self, messages: Any, *, max_tokens: int, tools: Any = ()) -> ModelTurn:
                seen.append(max_tokens)
                return ModelTurn(text='{"verdict":"approve","reason":"ok","digest":"d1"}')

        with patch.dict(os.environ, {"SKYNET_SEMANTIC_REVIEW_MAX_TOKENS": "2048"}):
            ProviderSemanticReviewer(Fake())(request)  # type: ignore[arg-type]
        with patch.dict(os.environ, {"SKYNET_SEMANTIC_REVIEW_MAX_TOKENS": "not-a-number"}):
            ProviderSemanticReviewer(Fake())(request)  # type: ignore[arg-type]
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SKYNET_SEMANTIC_REVIEW_MAX_TOKENS", None)
            ProviderSemanticReviewer(Fake())(request)  # type: ignore[arg-type]
        self.assertEqual(seen, [2048, 4096, 4096])


    def test_provider_reviewer_forwards_the_token_budget(self) -> None:
        """The reviewer forwards DEFAULT_MAX_TOKENS (or a constructor override) to provider.complete
        and returns the parsed JSON verdict; a 512-token budget starved reasoning models (2026-12-23)."""
        from skynet.core.semantic_review import DEFAULT_MAX_TOKENS

        seen: list[int] = []

        class Fake:
            def complete(self, messages: Any, *, max_tokens: int, tools: Any = ()) -> ModelTurn:
                seen.append(max_tokens)
                return ModelTurn(text='{"verdict":"approve","reason":"ok","digest":"d1"}')

        ProviderSemanticReviewer(Fake())({"digest": "d1", "diff": "", "hypothesis": {}, "paths": []})  # type: ignore[arg-type]
        self.assertEqual(seen, [DEFAULT_MAX_TOKENS])

        seen.clear()
        ProviderSemanticReviewer(Fake(), max_tokens=1024)({"digest": "d1", "diff": "", "hypothesis": {}, "paths": []})  # type: ignore[arg-type]
        self.assertEqual(seen, [1024])


class SemanticGateManagerTest(unittest.TestCase):
    def _repo(self, root: Path) -> None:
        git_repo(root)
        (root / "module.py").write_text("value = 1\n", encoding="utf-8")
        commit_all(root, "base")

    def _propose(self, manager: SelfImprovementManager, reviewer: Any = None) -> dict[str, object]:
        if reviewer is not None:
            manager.set_semantic_reviewer(reviewer)
        change = [{"path": "module.py", "operation": "replace", "old": "value = 1", "new": "value = 2"}]
        return manager.propose_files({}, (sys.executable, "-c", "pass"), changes=change, metadata={"hypothesis": HYPOTHESIS})

    def test_approved_review_is_recorded_and_bound_to_the_digest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            self._repo(root)
            manager = SelfImprovementManager(root, root.parent / "worktrees")
            seen: list[dict[str, object]] = []

            def reviewer(request: Any) -> dict[str, object]:
                seen.append(dict(request))
                return {"verdict": "approve", "reason": "focused fix", "digest": request["digest"]}

            result = self._propose(manager, reviewer)
            self.assertTrue(result["ok"], result)
            self.assertEqual(len(seen), 1)
            self.assertIn("value = 2", cast(str, seen[0]["diff"]))
            self.assertEqual(seen[0]["hypothesis"], HYPOTHESIS)
            record = manager._read_proposals()[str(result["proposal_id"])]
            review = cast(dict[str, object], record["semantic_review"])
            self.assertEqual(review["verdict"], "approve")
            self.assertEqual(review["digest"], seen[0]["digest"])

    def test_rejected_review_refuses_the_proposal_before_the_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            self._repo(root)
            manager = SelfImprovementManager(root, root.parent / "worktrees")

            def reviewer(request: Any) -> dict[str, object]:
                return {"verdict": "reject", "reason": "unrelated change", "digest": request["digest"]}

            with self.assertRaisesRegex(SelfImprovementError, "semantic review rejected"):
                self._propose(manager, reviewer)
            record = next(iter(manager._read_proposals().values()))
            self.assertEqual(record["failure_class"], SEMANTIC_REVIEW_REJECTED)
            self.assertEqual(record["status"], "rejected")

    def test_a_broken_reviewer_is_fail_closed_and_retryable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            self._repo(root)
            manager = SelfImprovementManager(root, root.parent / "worktrees")

            def broken(request: Any) -> dict[str, object]:
                raise RuntimeError("provider down")

            with self.assertRaisesRegex(SelfImprovementError, "semantic review unavailable"):
                self._propose(manager, broken)
            record = next(iter(manager._read_proposals().values()))
            self.assertEqual(record["failure_class"], SEMANTIC_REVIEW_UNAVAILABLE)
            self.assertEqual(record["status"], "blocked_by_environment")

    def test_a_mismatched_digest_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            self._repo(root)
            manager = SelfImprovementManager(root, root.parent / "worktrees")
            with self.assertRaisesRegex(SelfImprovementError, "semantic review unavailable"):
                self._propose(manager, lambda request: {"verdict": "approve", "reason": "ok", "digest": "other"})

    def test_an_empty_digest_is_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            self._repo(root)
            manager = SelfImprovementManager(root, root.parent / "worktrees")
            with self.assertRaisesRegex(SelfImprovementError, "semantic review unavailable"):
                self._propose(manager, lambda request: {"verdict": "approve", "reason": "ok"})

    def test_promotion_refuses_a_stale_review_digest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            self._repo(root)
            manager = SelfImprovementManager(root, root.parent / "worktrees")
            result = self._propose(manager, lambda request: {"verdict": "approve", "reason": "ok", "digest": request["digest"]})
            worktree = Path(str(result["worktree"]))
            (worktree / "module.py").write_text("value = 9\n", encoding="utf-8")
            with self.assertRaisesRegex(SelfImprovementError, "semantic review is stale"):
                manager.promote_pending(str(result["proposal_id"]), {"ok": True})

    def test_oversized_proposal_is_pruned_before_the_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            self._repo(root)
            manager = SelfImprovementManager(root, root.parent / "worktrees")
            change = [{"path": "big.txt", "operation": "create", "content": "".join(f"line {i}\n" for i in range(30))}]
            with patch.dict(os.environ, {"SKYNET_MAX_PROPOSAL_LINES": "10"}), self.assertRaisesRegex(SelfImprovementError, "pruned"):
                manager.propose_files({}, (sys.executable, "-c", "pass"), changes=change, metadata={"hypothesis": HYPOTHESIS})
            record = next(iter(manager._read_proposals().values()))
            self.assertEqual(record["failure_class"], "proposal_too_large")


if __name__ == "__main__":
    unittest.main()
