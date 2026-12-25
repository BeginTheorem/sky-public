"""Idea-archive scoring and classification helpers."""

from __future__ import annotations

import math
import unittest

from skynet.core import idea_archive as ia


class IdeaArchiveTests(unittest.TestCase):

    def test_cell_key_and_classify_rules(self) -> None:
        self.assertEqual(ia.cell_key("reactor", "prompt-edit", "paper"), "reactor|prompt-edit|paper")
        subsystem, change_type, evidence = ia.classify(
            scope=["skynet/core/reactor.py"], kind="x", validation="measured benchmark", inspiration_ref="https://arxiv.org/abs/2406.04268"
        )
        self.assertEqual((subsystem, change_type, evidence), ("reactor", "prompt-edit", "paper"))
        self.assertEqual(ia.classify(scope=["skynet/core/tools.py"], kind="x", validation="x", inspiration_ref="https://example.com/a")[1:], ("new-tool", "web"))
        self.assertEqual(ia.classify(scope=["skynet/core/memory_store.py"], kind="x", validation="x", inspiration_ref="")[1], "memory-structure")
        self.assertEqual(ia.classify(scope=["skynet/core/heartbeat.py"], kind="x", validation="snapshot diff", inspiration_ref="")[1:], ("control-logic", "internal-benchmark"))
        self.assertEqual(ia.classify(scope=["skynet/core/chat.py"], kind="x", validation="x", inspiration_ref="")[1:], ("workflow", "own-repo"))
        self.assertEqual(ia.classify(scope=[], kind="x", validation="x", inspiration_ref="")[0], "general")

    def test_learnability_defect_gates(self) -> None:
        good = {"title": "Cache results", "expected_new_fact": "search replies twice as fast", "validation": "benchmark p95 latency in ms", "kind": "improvement"}
        self.assertIsNone(ia.learnability_defect(good))
        self.assertIn("restates", ia.learnability_defect({**good, "expected_new_fact": "Cache results"}) or "")
        self.assertIn("no measurement", ia.learnability_defect({**good, "validation": "tests pass"}) or "")
        self.assertIn("observable signal", ia.learnability_defect({**good, "validation": "too short"}) or "")
        self.assertIn("cites no", ia.learnability_defect({**good, "kind": "research"}) or "")

    def test_descriptor_novelty_weights_and_diversity(self) -> None:
        candidate = {"title": "Alpha beta gamma", "hypothesis": "delta epsilon", "expected_new_fact": "zeta eta", "validation": "theta iota kappa lambda"}
        self.assertEqual(ia.descriptor_text(candidate), "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda")
        other = dict(candidate)
        self.assertLess(ia.novelty_against_archive(candidate, [other]), ia.novelty_against_archive(candidate, [{"title": "Completely different text here", "hypothesis": "", "expected_new_fact": "", "validation": ""}]))
        self.assertEqual(ia.lexical_uniqueness(["only one"]), 1.0)
        self.assertGreater(ia.parent_weight(0.9, 0), ia.parent_weight(0.9, 3))
        self.assertTrue(math.isfinite(ia.parent_weight(1e6, 0)))
        self.assertEqual(ia.effective_modes([]), 0.0)
        self.assertAlmostEqual(ia.effective_modes([5]), 1.0)
        self.assertGreater(ia.effective_modes([1, 1, 1]), 2.0)
        self.assertEqual(ia.structural_disorder(["same words"]), 1.0)
        self.assertGreaterEqual(ia.structural_disorder(["alpha beta", "alpha gamma"]), 0.0)
        self.assertEqual(ia._norm("Hello, WORLD!_42"), "hello world _42")
        self.assertEqual(list(ia._ngrams("a b", 3)), ["a b"])
        self.assertEqual(list(ia._ngrams("", 3)), [])


if __name__ == "__main__":
    unittest.main()
