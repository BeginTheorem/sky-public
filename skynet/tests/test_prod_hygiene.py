"""Small production-hygiene contracts: goal diet, idea archive, system probe, judge health."""

from __future__ import annotations

import math
import sqlite3
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from skynet.core import idea_archive
from skynet.core.goal_diet import normalise_task_title, template_repeat_count
from skynet.core.judge_health import check_judge_health, planner_success_rate
from skynet.core.store import StateStore
from skynet.core.system_probe import _LISTING_LINES, SystemProbe


class GoalDietTests(unittest.TestCase):
    def test_template_repeat_count_groups_generation_copies_case_and_spacing(self) -> None:
        connection = sqlite3.connect(":memory:")
        self.addCleanup(connection.close)
        connection.execute("CREATE TABLE tasks (title TEXT NOT NULL, created_at TEXT NOT NULL)")
        rows = [
            ("Do the thing [generation 1]", "2026-12-24T10:00:00Z"),
            ("  do   the THING  ", "2026-12-24T10:01:00Z"),
            ("Do the thing [generation 7]", "2026-12-24T10:02:00Z"),
            ("Unrelated task", "2026-12-24T10:03:00Z"),
            ("Do the thing [generation 2]", "2020-01-01T00:00:00Z"),
        ]
        connection.executemany("INSERT INTO tasks VALUES (?, ?)", rows)
        now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
        self.assertEqual(template_repeat_count(connection, "Do the thing [generation 9]", days=30.0, now=now), 3)
        self.assertEqual(template_repeat_count(connection, "Unrelated task", days=30.0, now=now), 1)
        self.assertEqual(template_repeat_count(connection, "   ", days=30.0, now=now), 0)
        self.assertEqual(
            template_repeat_count(connection, "Do the thing [generation 9]", days=30.0, now=now),
            template_repeat_count(connection, "Do the thing", days=30.0, now=now),
            "the cached normaliser must stay deterministic across calls",
        )

    def test_normalise_task_title_is_idempotent(self) -> None:
        once = normalise_task_title("Find   bugs [generation 12]")
        self.assertEqual(once, "find bugs")
        self.assertEqual(normalise_task_title(once), once)


class IdeaArchiveTests(unittest.TestCase):
    def test_parent_weight_stays_finite_for_extreme_quality(self) -> None:
        self.assertEqual(idea_archive.parent_weight(1e9, 0), 1.0)
        self.assertEqual(idea_archive.parent_weight(float("inf"), 0), 1.0)
        low = idea_archive.parent_weight(-1e9, 0)
        self.assertTrue(math.isfinite(low))
        self.assertLess(low, 1e-300)
        self.assertGreaterEqual(low, 0.0)
        self.assertTrue(math.isfinite(idea_archive.parent_weight(float("-inf"), 0)))
        # The children penalty is untouched by the clamp.
        self.assertAlmostEqual(idea_archive.parent_weight(0.5, 1), 0.5 * 0.5)
        self.assertAlmostEqual(idea_archive.parent_weight(0.5, 0), 0.5)


class SystemProbeListingTests(unittest.TestCase):
    def test_listing_uses_scandir_without_spawning_ls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "aaa-file.txt").write_text("a", encoding="utf-8")
            (root / "aab-dir").mkdir()
            (root / "aac-link").symlink_to(root / "aaa-file.txt")
            for index in range(_LISTING_LINES + 5):
                (root / f"zzz-{index:02d}").write_text("x", encoding="utf-8")
            probe = SystemProbe(root, services=[])
            with patch.object(probe, "_run", side_effect=AssertionError("listing must not spawn a subprocess")):
                rows = probe._listing(root)
            self.assertEqual(len(rows), _LISTING_LINES)
            names = [row.split()[-1] for row in rows]
            self.assertEqual(names, sorted(names))
            self.assertTrue(any(name == "aaa-file.txt" and row.startswith("-") for name, row in zip(names, rows, strict=True)))
            self.assertTrue(any(name == "aab-dir" and row.startswith("d") for name, row in zip(names, rows, strict=True)))
            self.assertTrue(any(name == "aac-link" and row.startswith("l") for name, row in zip(names, rows, strict=True)))
            self.assertEqual(probe._listing(root / "missing"), [])


class SystemProbeServiceTests(unittest.TestCase):
    def test_services_are_batched_into_one_systemctl_call_per_bus(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            probe = SystemProbe(Path(directory), services=["skynet.service", "ssh.service", "cron.service"])
            calls: list[list[str]] = []

            def fake_run(args: list[str]) -> str:
                calls.append(list(args))
                return (
                    "skynet.service loaded active running SkyNet\n"
                    "ssh.service loaded inactive dead OpenBSD\n"
                    "system.slice loaded active active -\n"
                )

            with patch.object(probe, "_service_buses", return_value=[["systemctl"]]), patch.object(probe, "_run", side_effect=fake_run):
                rows = probe._services()
            self.assertEqual(len(calls), 1, "one batched call per bus instead of is-active/is-failed per unit")
            self.assertEqual(calls[0][:3], ["systemctl", "list-units", "--all"])
            self.assertEqual(rows, [
                {"name": "skynet.service", "active": True, "failed": False},
                {"name": "ssh.service", "active": False, "failed": False},
                {"name": "cron.service", "active": False, "failed": False},
            ])

    def test_a_failed_unit_and_an_unavailable_bus_are_reported_as_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            probe = SystemProbe(Path(directory), services=["skynet.service"])
            with patch.object(probe, "_service_buses", return_value=[["systemctl"]]), patch.object(probe, "_run", return_value=None):
                self.assertEqual(probe._services(), [{"name": "skynet.service", "active": None, "failed": None}])
            with (
                patch.object(probe, "_service_buses", return_value=[["systemctl"]]),
                patch.object(probe, "_run", return_value="skynet.service loaded failed failed SkyNet\n"),
            ):
                self.assertEqual(probe._services(), [{"name": "skynet.service", "active": False, "failed": True}])


class JudgeHealthUnknownTests(unittest.TestCase):
    def test_unknown_finished_status_is_counted_as_a_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                for _ in range(5):
                    attempt_id = store.start_planner_attempt(1, "test")
                    store.finish_planner_attempt(attempt_id, "typo_status")
                observation = planner_success_rate(store, window=12)
                self.assertEqual(observation["decided"], 0)
                self.assertEqual(observation["failed"], 5)
                self.assertEqual(observation["unknown_status"], 5)
                self.assertEqual(observation["samples"], 5)
                self.assertEqual(observation["success_rate"], 0.0)
                health = check_judge_health(store, window=12, min_samples=5, threshold=0.5)
                self.assertTrue(health["degraded"])
                alerts = store.pending_alerts()
                self.assertTrue(any(alert["kind"] == "planner_judge_degraded" for alert in alerts))
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
