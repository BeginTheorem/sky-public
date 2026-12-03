"""The session read-model: an append-only mirror that outlives the live store.

The WebUI needs every cycle's monologue, but the live store prunes a run's
transcript once it leaves the run-count window and trims the event log to a day.
These tests pin the two properties that make the archive trustworthy: it mirrors
the live schema and rows exactly, and it never loses a row to the live store's
retention -- a projection is idempotent and incremental, and a row already copied
stays after the source prunes it.
"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from helpers import FakeProvider

from skynet.models import Budget, RunRecord, RunStatus
from skynet.reactor import Reactor, ReactorConfig
from skynet.session_archive import (
    APPEND_TABLES,
    MIRRORED_TABLES,
    SessionArchive,
    archive_enabled,
    archive_path_for,
    configured_archive_path,
    project_session_archive,
)
from skynet.store import StateStore
from skynet.time import utc_now


def _seed_run(store: StateStore, run_id: str, *, text: str = "hello") -> None:
    store.create_run(RunRecord(run_id=run_id, attempt=1, status=RunStatus.RUNNING, started_at=utc_now(), budget=Budget()))
    store.append_event("run_started", {"run_id": run_id}, run_id)
    store.append_transcript("provider_response", {"step": 0, "text": text}, run_id)
    store.finish_run(run_id, RunStatus.COMPLETED)
    store.commit_run_result(run_id, RunStatus.COMPLETED, "done", 1, 5, "")


class SessionArchiveTests(unittest.TestCase):
    def _live(self, directory: str) -> StateStore:
        return StateStore(Path(directory) / "state.sqlite3")

    def test_projection_mirrors_every_session_table(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            live = self._live(directory)
            _seed_run(live, "run-1")
            live.connection.execute(
                "INSERT INTO capability_effects(idempotency_key, capability, arguments_hash, result, status, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                ("run-1:0:call", "bash", "h", '{"ok": true}', "applied", utc_now()),
            )
            live.connection.execute(
                "INSERT INTO evaluations(run_id, status, summary, evaluation, created_at) VALUES (?, ?, ?, ?, ?)",
                ("run-1", "completed", "s", "{}", utc_now()),
            )
            archive_path = Path(directory) / "sessions.sqlite3"
            counts = project_session_archive(live, archive_path)
            self.assertEqual(counts["new_runs"], 1)

            archive = sqlite3.connect(archive_path)
            archive.row_factory = sqlite3.Row
            try:
                for table in MIRRORED_TABLES:
                    expected = live.connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                    got = archive.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                    self.assertEqual(got, expected, f"{table} row count")
                self.assertEqual(archive.execute("SELECT text FROM (SELECT json_extract(payload, '$.text') AS text FROM transcript)").fetchone()[0], "hello")
            finally:
                archive.close()
            live.close()

    def test_projection_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            live = self._live(directory)
            _seed_run(live, "run-1")
            archive_path = Path(directory) / "sessions.sqlite3"
            first = project_session_archive(live, archive_path)
            second = project_session_archive(live, archive_path)
            # Nothing new on the second pass, and no run appears twice.
            self.assertEqual(second["new_runs"], 0)
            self.assertEqual(second["transcript"], 0)
            self.assertEqual(second["event_log"], 0)
            self.assertEqual(first["new_runs"], 1)
            archive = sqlite3.connect(archive_path)
            try:
                self.assertEqual(archive.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 1)
                self.assertEqual(archive.execute("SELECT COUNT(*) FROM transcript").fetchone()[0], 1)
            finally:
                archive.close()
            live.close()

    def test_pruned_transcript_survives_in_the_archive(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            live = self._live(directory)
            _seed_run(live, "run-1")
            archive_path = Path(directory) / "sessions.sqlite3"
            project_session_archive(live, archive_path)
            # Retention takes the transcript and the run row out of the live store.
            live.connection.execute("DELETE FROM transcript WHERE run_id='run-1'")
            live.connection.execute("DELETE FROM runs WHERE run_id='run-1'")
            self.assertEqual(live.connection.execute("SELECT COUNT(*) FROM transcript").fetchone()[0], 0)
            project_session_archive(live, archive_path)
            archive = sqlite3.connect(archive_path)
            try:
                self.assertEqual(archive.execute("SELECT COUNT(*) FROM transcript WHERE run_id='run-1'").fetchone()[0], 1)
                self.assertEqual(archive.execute("SELECT COUNT(*) FROM runs WHERE run_id='run-1'").fetchone()[0], 1)
            finally:
                archive.close()
            live.close()

    def test_append_cursor_copies_only_new_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            live = self._live(directory)
            _seed_run(live, "run-1")
            archive_path = Path(directory) / "sessions.sqlite3"
            project_session_archive(live, archive_path)
            live.append_transcript("provider_response", {"step": 1, "text": "more"}, "run-1")
            counts = project_session_archive(live, archive_path)
            self.assertEqual(counts["transcript"], 1)
            self.assertEqual(counts["event_log"], 0)
            live.close()

    def test_archive_columns_match_the_live_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            live = self._live(directory)
            _seed_run(live, "run-1")
            archive = SessionArchive(Path(directory) / "sessions.sqlite3")
            try:
                archive.project(live.connection)
                for table in MIRRORED_TABLES:
                    live_columns = {str(row["name"]) for row in archive._columns(live.connection, table)}
                    archived = {str(row["name"]) for row in archive._columns(archive.connection, table)}
                    self.assertEqual(archived, live_columns, f"{table} columns drifted")
            finally:
                archive.close()
                live.close()

    def test_every_append_table_has_a_cursor_column(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            live = self._live(directory)
            try:
                for table, cursor_column in APPEND_TABLES.items():
                    if cursor_column == "rowid":
                        continue
                    columns = {str(row["name"]) for row in SessionArchive._columns(live.connection, table)}
                    self.assertIn(cursor_column, columns, f"{table} has no {cursor_column}")
            finally:
                live.close()

    def test_archive_path_for_sits_beside_the_state(self) -> None:
        self.assertEqual(archive_path_for("/srv/skynet/state/skynet.sqlite3"), Path("/srv/skynet/state/sessions.sqlite3"))


class ArchiveConfigTests(unittest.TestCase):
    def test_enabled_by_default(self) -> None:
        self.assertTrue(archive_enabled(None))
        self.assertTrue(archive_enabled("/tmp/custom.sqlite3"))

    def test_off_values_disable(self) -> None:
        for value in ("", "0", "off", "FALSE", "no"):
            self.assertFalse(archive_enabled(value), value)

    def test_configured_path_resolution(self) -> None:
        self.assertEqual(configured_archive_path("/tmp/a.sqlite3", "/tmp/fallback"), Path("/tmp/a.sqlite3"))
        self.assertEqual(configured_archive_path(None, "/tmp/fallback"), Path("/tmp/fallback"))
        self.assertIsNone(configured_archive_path("off", "/tmp/fallback"))
        self.assertIsNone(configured_archive_path(None, None))


class ReactorProjectionTests(unittest.TestCase):
    def _reactor(self, root: Path) -> Reactor:
        return Reactor(FakeProvider(), {}, ReactorConfig(state_path=root / "state.sqlite3", self_improvement_root=root))

    def test_reactor_projects_the_cycle_and_announces_a_new_session(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reactor = self._reactor(root)
            try:
                _seed_run(reactor.store, "run-1")
                reactor._project_session_archive()
                archive_path = root / "sessions.sqlite3"
                self.assertTrue(archive_path.exists())
                archive = sqlite3.connect(archive_path)
                try:
                    self.assertEqual(archive.execute("SELECT COUNT(*) FROM runs WHERE run_id='run-1'").fetchone()[0], 1)
                finally:
                    archive.close()
                announced = reactor.store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='session_archived'").fetchone()[0]
                self.assertEqual(announced, 1)
                # A second projection with nothing new announces nothing.
                reactor._project_session_archive()
                announced = reactor.store.connection.execute("SELECT COUNT(*) FROM event_log WHERE kind='session_archived'").fetchone()[0]
                self.assertEqual(announced, 1)
            finally:
                reactor.close()

    def test_projection_can_be_switched_off(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reactor = self._reactor(root)
            try:
                reactor.config.session_archive_path = "off"
                _seed_run(reactor.store, "run-1")
                reactor._project_session_archive()
                self.assertFalse((root / "sessions.sqlite3").exists())
            finally:
                reactor.close()


if __name__ == "__main__":
    unittest.main()
