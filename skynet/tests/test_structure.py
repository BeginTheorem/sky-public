"""structure: pyscn bridge resolves relative roots and summarizes reports."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from skynet.core import structure

REPO_ROOT = Path(__file__).resolve().parents[2]


class StructureAnalyzeTests(unittest.TestCase):

    def test_relative_root_is_resolved_before_the_subprocess(self) -> None:
        if structure.pyscn_binary() is None:
            self.skipTest("pyscn is not installed")
        previous = Path.cwd()
        try:
            os.chdir(REPO_ROOT)
            result = structure.analyze(Path("."))
        finally:
            os.chdir(previous)
        self.assertTrue(result["available"], result)
        self.assertIsInstance(result["report"], dict)


class StructureSummarizeTests(unittest.TestCase):

    def test_summarize_renders_health_complexity_clones_and_architecture(self) -> None:
        report = {
            "summary": {
                "health_score": 91,
                "grade": "A",
                "average_complexity": 3.2,
                "high_complexity_count": 4,
                "dead_code_count": 0,
                "clone_groups": 2,
                "code_duplication_percentage": 1.1,
                "high_coupling_classes": 1,
                "average_coupling": 1.2,
            },
            "system": {"architecture_analysis": {"compliance_score": 0.95, "total_violations": 2}},
            "complexity": {
                "functions": [
                    {"file_path": "/repo/skynet/core/x.py", "start_line": 10, "name": "big", "metrics": {"complexity": 25}},
                    {"file_path": "/repo/skynet/core/x.py", "start_line": 40, "name": "small", "metrics": {"complexity": 3}},
                ]
            },
            "clone": {
                "clone_pairs": [
                    {
                        "similarity": 0.9,
                        "clone1": {"location": {"file_path": "/repo/skynet/core/a.py", "start_line": 1, "end_line": 5}},
                        "clone2": {"location": {"file_path": "/repo/skynet/core/b.py", "start_line": 2, "end_line": 6}},
                    }
                ]
            },
        }
        text = structure.summarize(report, REPO_ROOT, top=1)
        self.assertIn("health 91/100 (A)", text)
        self.assertIn("architecture compliance 95%", text)
        self.assertIn("big (25)", text)
        self.assertNotIn("small (3)", text)
        self.assertIn("sim 0.9", text)
        self.assertIn("a.py", text)

    def test_structure_tool_returns_an_honest_unavailable_without_pyscn(self) -> None:
        from unittest.mock import patch

        from skynet.core.structure import StructureTool

        with patch("skynet.core.structure.pyscn_binary", return_value=None):
            result = StructureTool(REPO_ROOT).execute({}, idempotency_key="s")
        self.assertFalse(result["ok"])
        self.assertIn("pyscn", str(result.get("error", "")))


if __name__ == "__main__":
    unittest.main()
