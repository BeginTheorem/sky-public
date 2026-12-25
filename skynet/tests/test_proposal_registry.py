"""Proposal registry audits and the environment-block sweep."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from skynet.core import proposal_registry as reg
from skynet.core import proposal_store


class ProposalRegistryTests(unittest.TestCase):

    def test_audit_promotion_liveness_names_only_undecidable_free_violations(self) -> None:
        proposals = {
            "ok": {"status": "accepted", "promoted_commit": "aaa"},
            "gone": {"status": "awaiting_reboot", "commit": "bbb"},
            "unknown": {"status": "promoting", "promoted_commit": "ccc"},
            "no-commit": {"status": "accepted"},
            "rejected": {"status": "rejected", "promoted_commit": "ddd"},
            "not-a-record": "junk",
        }
        answers = {"aaa": True, "bbb": False, "ccc": None}
        violations = reg.audit_promotion_liveness(proposals, lambda commit: answers.get(commit))
        self.assertEqual([item["proposal_id"] for item in violations], ["gone"])
        self.assertEqual(violations[0]["commit"], "bbb")

    def test_audit_promotion_registry_reads_store_and_git(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "T"], cwd=root, check=True)
            (root / "a.txt").write_text("a\n", encoding="utf-8")
            subprocess.run(["git", "add", "a.txt"], cwd=root, check=True)
            subprocess.run(["git", "commit", "-qm", "base"], cwd=root, check=True)
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
            (root / "b.txt").write_text("b\n", encoding="utf-8")
            subprocess.run(["git", "add", "b.txt"], cwd=root, check=True)
            subprocess.run(["git", "commit", "-qm", "second"], cwd=root, check=True)
            dropped = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
            subprocess.run(["git", "reset", "--hard", head], cwd=root, check=True)
            registry = root / "self-improvement-proposals.json"
            proposal_store.save(
                registry,
                {
                    "live": {"status": "accepted", "promoted_commit": head},
                    "dead": {"status": "accepted", "promoted_commit": dropped},
                    "undecidable": {"status": "accepted", "promoted_commit": "unknown-ref"},
                },
            )
            violations = reg.audit_promotion_registry(registry, root)
            self.assertEqual([item["proposal_id"] for item in violations], ["dead"])
            self.assertEqual(reg.audit_promotion_registry(root / "missing.json", root), [])
            corrupt = root / "corrupt.json"
            corrupt.write_text("not json", encoding="utf-8")
            self.assertEqual(reg.audit_promotion_registry(corrupt, root), [])

    def test_resolve_exhausted_environment_blocks_by_own_attempts_and_sibling(self) -> None:
        proposals = {
            "own": {"status": "blocked_by_environment", "environment_attempts": 3, "failure_class": "environment_unavailable", "change_fingerprint": "fp-own"},
            "sibling": {"status": "blocked_by_environment", "environment_attempts": 1, "failure_class": "x", "change_fingerprint": "fp-sib"},
            "terminal": {"status": "rejected", "change_fingerprint": "fp-sib"},
            "fresh": {"status": "blocked_by_environment", "environment_attempts": 1, "change_fingerprint": "fp-fresh"},
            "legacy": {"status": "blocked_by_environment", "change_fingerprint": "fp-legacy"},
            "validated": {"status": "validated", "promoted_commit": "abc"},
            "junk": 42,
        }
        updated, resolved = reg.resolve_exhausted_environment_blocks(proposals, max_attempts=3, timestamp="2026-12-24T00:00:00Z")
        ids = {item["proposal_id"] for item in resolved}
        self.assertEqual(ids, {"own", "sibling"})
        self.assertEqual(updated["own"]["status"], "rejected")
        self.assertEqual(updated["own"]["failure_class"], reg.EXHAUSTED_FAILURE_CLASS)
        self.assertEqual(updated["own"]["resolution"]["resolved_at"], "2026-12-24T00:00:00Z")
        own = next(item for item in resolved if item["proposal_id"] == "own")
        self.assertTrue(own["spent_by_own_attempts"])
        sib = next(item for item in resolved if item["proposal_id"] == "sibling")
        self.assertFalse(sib["spent_by_own_attempts"])
        self.assertIn("sibling", updated["sibling"]["failure"])
        self.assertEqual(updated["fresh"]["status"], reg.BLOCKED_STATUS)
        self.assertEqual(updated["legacy"]["status"], reg.BLOCKED_STATUS)
        self.assertEqual(updated["junk"], 42)

    def test_spent_attempts_and_fingerprint_helpers(self) -> None:
        self.assertEqual(reg._spent_attempts({}), 1)
        self.assertEqual(reg._spent_attempts({"environment_attempts": True}), 1)
        self.assertEqual(reg._spent_attempts({"environment_attempts": "x"}), 1)
        self.assertEqual(reg._spent_attempts({"environment_attempts": -2}), 0)
        self.assertEqual(reg._fingerprint({"change_fingerprint": "abc"}), "abc")
        self.assertEqual(reg._fingerprint({"change_fingerprint": ""}), "")
        self.assertEqual(reg._fingerprint({}), "")

    def test_sweep_environment_blocks_round_trip_and_skips_unresolved_or_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = root / "proposals.json"
            proposal_store.save(
                registry,
                {
                    "one": {"status": "blocked_by_environment", "environment_attempts": 9, "failure_class": "x"},
                    "keep": {"status": "blocked_by_environment", "environment_attempts": 0},
                },
            )
            resolved = reg.sweep_environment_blocks(registry, max_attempts=3, timestamp="2026-12-24T00:00:00Z")
            self.assertEqual([item["proposal_id"] for item in resolved], ["one"])
            stored = proposal_store.load(registry)
            self.assertEqual(stored["one"]["status"], "rejected")
            self.assertEqual(stored["keep"]["status"], reg.BLOCKED_STATUS)
            self.assertEqual(reg.sweep_environment_blocks(registry, max_attempts=3), [])
            corrupt = root / "bad.json"
            corrupt.write_text("[1, 2]", encoding="utf-8")
            self.assertEqual(reg.sweep_environment_blocks(corrupt), [])


if __name__ == "__main__":
    unittest.main()
