"""Source attribution verifier: citations, source checks and target-aware rubric."""

from __future__ import annotations

import unittest

from skynet.core.source_attribution_verifier import SourceAttributionVerifier


class SourceAttributionVerifierTests(unittest.TestCase):

    def setUp(self) -> None:
        self.verifier = SourceAttributionVerifier()

    def test_extract_citations_shapes_and_dedup(self) -> None:
        self.assertEqual(self.verifier.extract_citations(None), [])
        self.assertEqual(self.verifier.extract_citations(123), [])
        citations = self.verifier.extract_citations(["url: https://example.com/a", "url: https://example.com/a", "commit: abc123", "bare text"])
        self.assertEqual([item["type"] for item in citations], ["url", "commit", "bare"])
        self.assertEqual(citations[0]["id"], "url:https://example.com/a")

    def test_empty_content_and_unverifiable_sources(self) -> None:
        verdict, breakdown = self.verifier.verify({"content": "  "}, None)
        self.assertEqual(verdict, "Hallucination")
        self.assertEqual(breakdown["reason"], "empty candidate content")
        candidate = {"content": "The Nasdaq Composite rose 2% on 2026-12-24", "evidence": ["url: https://example.com/page"]}
        verdict, breakdown = self.verifier.verify(candidate, {"url:https://example.com/page": {"accessible": False}})
        self.assertEqual(verdict, "unverifiable_link")
        self.assertFalse(breakdown["sources"][0]["link_works"])

    def test_correct_relevance_low_and_contradiction(self) -> None:
        candidate = {"content": "The Nasdaq Composite rose 2% on 2026-12-24", "evidence": ["url: https://example.com/page"]}
        sid = "url:https://example.com/page"
        supportive = {"accessible": True, "content": "Nasdaq Composite rose 2% on 2026-12-24"}
        verdict, breakdown = self.verifier.verify(candidate, {sid: supportive})
        self.assertEqual(verdict, "Correct", breakdown)
        self.assertTrue(breakdown["evals"][sid]["link_works"])
        # Same key facts, but the claim is mostly words the source never says: relevance < 0.2
        wordy_claim = {
            "content": "The Nasdaq Composite rose 2% on 2026-12-24 according to several analysts who reviewed many quarterly reports yesterday and published lengthy commentary concerning broad market movements across multiple exchanges worldwide",
            "evidence": ["url: https://example.com/page"],
        }
        minimal_source = {"accessible": True, "content": "Nasdaq Composite 2 2026-12-24"}
        verdict, breakdown = self.verifier.verify(wordy_claim, {sid: minimal_source})
        self.assertEqual(verdict, "RelevanceLow", breakdown)
        self.assertLess(breakdown["evals"][sid]["relevance"], 0.2)
        contradicting = {"accessible": True, "content": "Nasdaq Composite fell 5% on 2025-01-01"}
        verdict, breakdown = self.verifier.verify(candidate, {sid: contradicting})
        self.assertEqual(verdict, "Hallucination", breakdown)
        self.assertTrue(breakdown["sources"][0]["fact_check"] is False)

    def test_target_aware_rubric_branches(self) -> None:
        sid = "url:https://example.com/page"
        source = {sid: {"accessible": True, "content": "Nasdaq rose 2% on 2026-12-24"}}
        candidate = {
            "content": "Nasdaq rose 2% on 2026-12-24",
            "evidence": ["url: https://example.com/page"],
            "target_content": "Nasdaq rose 2% on 2026-12-24",
        }
        verdict, _ = self.verifier.verify(candidate, source)
        self.assertEqual(verdict, "Correct")
        # Unsupported novel fact
        novel = {**candidate, "content": "Nasdaq rose 2% on 2026-12-24 in Tokyo by 99 analysts"}
        verdict, breakdown = self.verifier.verify(novel, source)
        self.assertEqual(verdict, "Hallucination")
        self.assertIn("unsupported", breakdown["reason"])
        # Missing target field
        missing = {**candidate, "content": "Nasdaq rose 2%", "target_content": "Nasdaq rose 2% in New York"}
        verdict, breakdown = self.verifier.verify(missing, source)
        self.assertEqual(verdict, "Hallucination")
        self.assertIn("omits target key fields", breakdown["reason"])
        # Retains field removed from target
        removed = {**candidate, "content": "Nasdaq rose 2% on 2026-12-24 Tokyo", "target_content": "Nasdaq rose 2% on 2026-12-24"}
        source_with_old = {sid: {"accessible": True, "content": "Nasdaq rose 2% on 2026-12-24 Tokyo"}}
        verdict, breakdown = self.verifier.verify(removed, source_with_old)
        self.assertEqual(verdict, "Hallucination")
        self.assertIn("retains fields removed", breakdown["reason"])
        # A contradiction authorized by the target is not a Hallucination
        updated = {
            "content": "Nasdaq rose 3% on 2026-12-25",
            "evidence": ["url: https://example.com/page"],
            "target_content": "Nasdaq rose 3% on 2026-12-25",
        }
        source_update = {sid: {"accessible": True, "content": "Nasdaq rose 2% on 2026-12-24"}}
        verdict, breakdown = self.verifier.verify(updated, source_update)
        self.assertNotEqual(verdict, "Hallucination", breakdown)


if __name__ == "__main__":
    unittest.main()
