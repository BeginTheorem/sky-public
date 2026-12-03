"""The prompt files: they are the source, and the shapes the WebUI writes.

There is no built-in copy of a prompt -- ``prompts/`` holds the text the organism
reads. ``SKYNET_PROMPTS_DIR`` points every test at a throwaway directory, never the
real ``prompts/``.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from skynet import prompts


class PromptRegistryTests(unittest.TestCase):
    def test_registry_covers_the_owner_named_prompts(self) -> None:
        names = {spec.name for spec in prompts.SPECS}
        expected = {
            "system",
            "soul",
            "bootstrap_goal",
            "bootstrap_task",
            "roadmap_tasks",
            "canonical_memories",
            "planner_instruction",
            "plan_instruction",
            "react_loop_role_suffix",
            "fallback_task",
            "fallback_expected_fact",
            "external_seek_task",
            "external_seek_expected_fact",
        }
        self.assertEqual(names, expected)

    def test_a_missing_file_is_an_error_not_a_default(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"SKYNET_PROMPTS_DIR": directory}),
            self.assertRaises(FileNotFoundError),
        ):
            prompts.load_text("bootstrap_goal")

    def test_text_file_round_trips(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"SKYNET_PROMPTS_DIR": directory}):
            prompts.save("bootstrap_goal", "НОВАЯ ЦЕЛЬ")
            self.assertEqual(prompts.load_text("bootstrap_goal"), "НОВАЯ ЦЕЛЬ")
            self.assertEqual(prompts.file_path("bootstrap_goal").name, "bootstrap_goal.txt")

    def test_roadmap_file_is_a_list_of_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"SKYNET_PROMPTS_DIR": directory}):
            prompts.save("roadmap_tasks", [{"title": "T", "expected_fact": "F"}])
            self.assertEqual(prompts.load("roadmap_tasks"), (("T", "F"),))
            api = prompts.to_api(prompts.spec("roadmap_tasks"), prompts.load("roadmap_tasks"))
            self.assertEqual(api, [{"title": "T", "expected_fact": "F"}])

    def test_memories_file_is_a_list_of_strings(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"SKYNET_PROMPTS_DIR": directory}):
            prompts.save("canonical_memories", ["one", "two"])
            self.assertEqual(prompts.load("canonical_memories"), ("one", "two"))

    def test_bad_shapes_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"SKYNET_PROMPTS_DIR": directory}):
            with self.assertRaises(ValueError):
                prompts.save("roadmap_tasks", [{"title": "no fact"}])
            with self.assertRaises(ValueError):
                prompts.save("canonical_memories", [1, 2])
            with self.assertRaises(KeyError):
                prompts.save("nope", "x")

    def test_the_shipped_files_load(self) -> None:
        """The real prompts/ directory is well-formed: the code binds from it at import."""
        self.assertTrue(prompts.load_text("bootstrap_goal"))
        self.assertGreater(len(prompts.load("roadmap_tasks")), 0)
        self.assertGreater(len(prompts.load("canonical_memories")), 0)


if __name__ == "__main__":
    unittest.main()
