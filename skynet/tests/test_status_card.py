"""Owner status card: host facts, formatting helpers and full card rendering."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from skynet.clients.telegram import status_card
from skynet.core.models import Budget, RunRecord, RunStatus
from skynet.core.store import StateStore


class StatusCardHelpersTests(unittest.TestCase):

    def test_span_countdown_number_and_clip(self) -> None:
        self.assertEqual(status_card._span_seconds("1h 2min 3s"), 3723.0)
        self.assertEqual(status_card._span_seconds("30s"), 30.0)
        self.assertIsNone(status_card._span_seconds("infinity"))
        self.assertEqual(status_card._countdown(30), "меньше минуты")
        self.assertEqual(status_card._countdown(600), "10м")
        self.assertEqual(status_card._countdown(3660), "1ч01м")
        self.assertEqual(status_card._number("42"), 42)
        self.assertEqual(status_card._number("x"), 0)
        self.assertEqual(status_card._clip("a" * 300), "a" * (status_card.SUBJECT_LIMIT - 1) + "…")

    def test_sensor_names_reads_children_cmdline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            (proc / "100" / "task" / "100").mkdir(parents=True)
            (proc / "100" / "task" / "100" / "children").write_text("201 202\n", encoding="utf-8")
            (proc / "201").mkdir()
            (proc / "201" / "cmdline").write_bytes(b"python\x00-m\x00ddg_mcp\x00")
            (proc / "202").mkdir()
            (proc / "202" / "cmdline").write_bytes(b"github-mcp-server\x00")
            found = status_card.sensor_names(100, proc, sensors=(("ddg_mcp", "ddg"), ("github", "github")))
            self.assertEqual(found, ["ddg", "github"])
            self.assertEqual(status_card.sensor_names(0, proc, sensors=()), [])
            self.assertEqual(status_card.sensor_names(999, proc, sensors=()), [])

    def test_deploy_state_and_revive_seconds_with_fake_probe(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            (repo / ".deployed-commit").write_text("abc123456\n", encoding="utf-8")

            def probe(argv: list[str]) -> str:
                if argv[:2] == ["git", "-C"]:
                    return "def456789\n"
                if "NextElapseUSecMonotonic" in argv:
                    return "NextElapseUSecMonotonic=16min 40s\n"
                return ""

            deployed, head = status_card._deploy_state(repo, probe)
            self.assertEqual((deployed, head), ("abc1234", "def4567"))
            seconds, armed = status_card._revive_seconds(probe, 1000.0)
            self.assertEqual(armed, True)
            self.assertEqual(seconds, 0.0)
            self.assertEqual(status_card._revive_seconds(lambda _a: "NextElapseUSecMonotonic=infinity\n", 10.0), (None, False))
            self.assertEqual(status_card._revive_seconds(lambda _a: "", 10.0), (None, None))

    def test_expected_sensors_and_money_boost(self) -> None:
        sensors = status_card.expected_sensors({"SKYNET_MCP_DDG_COMMAND": "ddg-mcp", "SKYNET_MCP_GITHUB_COMMAND": "/bin/github-mcp-server"})
        names = [name for _, name in sensors]
        self.assertIn("ddg", names)
        self.assertIn("github", names)
        with mock.patch("skynet.clients.telegram.status_card.money_boost_state_path") as path_mock:
            path_mock.return_value = Path("/nonexistent/money.json")
            self.assertFalse(status_card._money_boost_enabled())


class StatusCardRenderTests(unittest.TestCase):

    def test_card_renders_active_reactor_with_history_failures_and_waiting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proc = root / "proc"
            (proc / "123" / "task" / "123").mkdir(parents=True)
            (proc / "123" / "task" / "123" / "children").write_text("", encoding="utf-8")
            (proc / "uptime").write_text("10000.0 0.0\n", encoding="utf-8")
            repo = root / "repo"
            repo.mkdir()
            (repo / ".deployed-commit").write_text("abc1234\n", encoding="utf-8")
            store = StateStore(root / "state.sqlite3")
            try:
                store.create_run(
                    RunRecord("run-done", 1, RunStatus.RUNNING, "2026-12-24T09:00:00Z", Budget())
                )
                store.finish_run("run-done", RunStatus.COMPLETED)
                store.create_run(
                    RunRecord("run-mem", 1, RunStatus.RUNNING, "2026-12-24T09:05:00Z", Budget(), kind="memory")
                )
                store.finish_run("run-mem", RunStatus.COMPLETED)
                store.create_run(
                    RunRecord("run-plan", 1, RunStatus.RUNNING, "2026-12-24T09:06:00Z", Budget(), kind="plan")
                )
                store.finish_run("run-plan", RunStatus.NEEDS_RECOVERY)
                store.append_event("run_started", {"intention": {"title": "Check sources"}}, run_id="run-done")
                store.append_event("fallback_failure", {"provider": "nvidia_ultra"})
                store.append_event("provider_chain_reloaded", {"providers": ["a", "b"]})
                store.ask_question("Proceed?")
                store.raise_alert("broken", {"message": "x"}, severity="warning", dedup_key="d1")

                def probe(argv: list[str]) -> str:
                    if "show" in argv and "skynet.service" in argv:
                        return (
                            "ActiveState=active\nSubState=running\nMainPID=123\n"
                            "ActiveEnterTimestampMonotonic=5000000000\n"
                        )
                    if "show" in argv and status_card.TIMER_UNIT in argv:
                        return "NextElapseUSecMonotonic=10min\n"
                    if argv[:2] == ["git", "-C"]:
                        return "fff9999\n"
                    return ""

                now = time.time()
                text = status_card.card(
                    store,
                    service="skynet.service",
                    repo=repo,
                    state_dir=root,
                    probe=probe,
                    proc_root=proc,
                    now=now,
                    uptime=10000.0,
                    sensors=(("ddg_mcp", "ddg"),),
                )
            finally:
                store.close()
        self.assertIn("активна", text)
        self.assertIn("простаивает", text)
        self.assertIn("Деплой:", text)
        self.assertIn("код разошёлся", text)
        self.assertIn("Провайдеры:", text)
        self.assertIn("отказов за час", text)
        self.assertIn("Ждёт тебя:", text)
        self.assertIn("Тик воскрешения:", text)

    def test_card_survives_inactive_unit_and_missing_timer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proc = root / "proc"
            proc.mkdir()
            (proc / "uptime").write_text("100.0 0\n", encoding="utf-8")
            store = StateStore(root / "state.sqlite3")
            try:
                text = status_card.card(
                    store,
                    service="skynet.service",
                    repo=root,
                    state_dir=root,
                    probe=lambda _argv: "",
                    proc_root=proc,
                    uptime=100.0,
                    sensors=(),
                )
            finally:
                store.close()
        self.assertIn("Деплой:", text)
        self.assertIn("Тик воскрешения:", text)
        self.assertIn("Сенсоры:", text)


if __name__ == "__main__":
    unittest.main()
