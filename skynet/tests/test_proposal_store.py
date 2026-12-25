"""Contracts for the versioned proposal registry store (schema + lock)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from skynet.core import proposal_store


class ProposalStoreTests(unittest.TestCase):
    def test_saved_registry_is_versioned_and_legacy_files_still_load(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            typed = Path(directory) / "proposals.json"
            proposal_store.save(typed, {"p1": {"status": "accepted"}})
            raw = json.loads(typed.read_text(encoding="utf-8"))
            self.assertEqual(raw["schema_version"], 1)
            self.assertEqual(raw["proposals"], {"p1": {"status": "accepted"}})
            self.assertEqual(proposal_store.load(typed), {"p1": {"status": "accepted"}})

            legacy = Path(directory) / "legacy.json"
            legacy.write_text(json.dumps({"p2": {"status": "rejected"}, "junk": 1}), encoding="utf-8")
            self.assertEqual(proposal_store.load(legacy), {"p2": {"status": "rejected"}, "junk": 1})
            self.assertEqual(proposal_store.outcome_counts(legacy), {"rejected": 1})
            self.assertEqual(proposal_store.outcome_counts(typed), {"accepted": 1})
            self.assertEqual(proposal_store.outcome_counts(Path(directory) / "missing.json"), {})

    def test_registry_lock_serializes_read_modify_write_across_threads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proposals.json"
            proposal_store.save(path, {})
            barrier = threading.Barrier(4)

            def add(worker: int) -> None:
                barrier.wait(timeout=5)
                for index in range(15):
                    with proposal_store.registry_lock(path):
                        records = proposal_store.load(path)
                        records[f"w{worker}-{index}"] = {"status": "validated"}
                        proposal_store.save(path, records)

            threads = [threading.Thread(target=add, args=(worker,)) for worker in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
            self.assertEqual(len(proposal_store.load(path)), 60, "a concurrent writer overwrote another's record")

    def test_a_non_object_registry_is_a_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proposals.json"
            path.write_text("[1, 2]", encoding="utf-8")
            with self.assertRaises(ValueError):
                proposal_store.load(path)


if __name__ == "__main__":
    unittest.main()
