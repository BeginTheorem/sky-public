"""Prompt seeds and runtime prompt files.

The tracked seed ships in ``skynet/seeds``; runtime ``prompts/`` and ``SOUL.md``
are editable matter created on start and reset on clean start.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skynet.core import prompts


class PromptRegistryTests(unittest.TestCase):

    def test_a_missing_file_is_an_error_not_a_default(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"SKYNET_PROMPTS_DIR": directory}),
            self.assertRaises(FileNotFoundError),
        ):
            prompts.load_text("bootstrap_goal")

    def test_runtime_files_are_seeded_once_and_reset_on_clean_start(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {"SKYNET_ROOT": directory}):
                prompts.ensure_runtime_files(root)
                self.assertTrue((root / "prompts" / "bootstrap_goal.txt").is_file())
                self.assertTrue((root / "SOUL.md").is_file())
                self.assertTrue(prompts.load_text("bootstrap_goal"))
                self.assertGreater(len(prompts.load("roadmap_tasks")), 0)
                self.assertGreater(len(prompts.load("canonical_memories")), 0)
                (root / "prompts" / "bootstrap_goal.txt").write_text("edited\n", encoding="utf-8")
                prompts.ensure_runtime_files(root)
                self.assertEqual((root / "prompts" / "bootstrap_goal.txt").read_text(encoding="utf-8"), "edited\n")
                prompts.reset_runtime_files(root)
                self.assertNotEqual((root / "prompts" / "bootstrap_goal.txt").read_text(encoding="utf-8"), "edited\n")
                self.assertTrue((root / "skills").is_dir())

    def test_the_roadmap_seed_only_names_files_that_exist(self) -> None:
        """A stale agenda hands the agent broken tasks every round (2026-12-24 audit)."""
        import re

        repo_root = Path(__file__).resolve().parents[2]
        seed = repo_root / "skynet" / "seeds" / "prompts" / "roadmap_tasks.json"
        text = seed.read_text(encoding="utf-8")
        named = set(re.findall(r"skynet/[A-Za-z0-9_/.]+\.(?:py|sh|json|md)", text))
        self.assertTrue(named)
        for relative in sorted(named):
            self.assertTrue((repo_root / relative).exists(), f"roadmap seed names a missing file: {relative}")


if __name__ == "__main__":
    unittest.main()
