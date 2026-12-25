"""Contracts for online state backups and restore."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from skynet.core.state_backup import backup_if_due, backup_state, restore_state
from skynet.core.store import StateStore


class StateBackupTests(unittest.TestCase):
    def _store(self, path: Path) -> StateStore:
        store = StateStore(path)
        store.append_event("memory_event", {"note": "backed-up-fact"})
        return store

    def test_backup_is_consistent_verified_and_rotated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state.sqlite3"
            store = self._store(state)
            store.close()
            moment = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
            written = [backup_state(state, keep=2, now=moment + timedelta(hours=hour)) for hour in range(4)]
            backups = [item for item in written if item is not None]
            self.assertEqual(len(backups), 4)
            self.assertEqual(sorted(path.name for path in (root / "backups").glob("skynet-*.sqlite3")), [backups[2].name, backups[3].name])
            connection = sqlite3.connect(backups[3])
            try:
                payloads = [row[0] for row in connection.execute("SELECT payload FROM event_log")]
            finally:
                connection.close()
            self.assertTrue(any("backed-up-fact" in payload for payload in payloads))
            self.assertIsNone(backup_state(root / "missing.sqlite3"))

    def test_backup_if_due_uses_the_durable_marker(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state.sqlite3"
            store = self._store(state)
            store.close()
            start = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
            first = backup_if_due(state, interval_hours=24.0, now=start)
            assert first is not None
            self.assertIsNone(backup_if_due(state, interval_hours=24.0, now=start + timedelta(hours=23)))
            second = backup_if_due(state, interval_hours=24.0, now=start + timedelta(hours=25))
            assert second is not None
            self.assertGreater(second.stat().st_mtime, 0)

    def test_restore_replaces_the_state_and_drops_stale_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state.sqlite3"
            store = self._store(state)
            store.close()
            backup = backup_state(state, now=datetime(2026, 12, 24, 12, 0, tzinfo=UTC))
            assert backup is not None
            # Damage the live store after the backup; restore must bring the old row back.
            store = StateStore(state)
            store.connection.execute("DELETE FROM event_log")
            store.connection.commit()
            store.close()
            Path(str(state) + "-wal").write_bytes(b"stale-wal-garbage")
            restored = restore_state(backup, state)
            self.assertEqual(restored, state)
            self.assertFalse(Path(str(state) + "-wal").exists())
            store = StateStore(state)
            try:
                payloads = [row[0] for row in store.connection.execute("SELECT payload FROM event_log")]
            finally:
                store.close()
            self.assertTrue(any("backed-up-fact" in payload for payload in payloads))

    def test_restore_refuses_a_foreign_or_corrupt_database(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corrupt = root / "corrupt.sqlite3"
            corrupt.write_bytes(b"not a sqlite database")
            with self.assertRaises(sqlite3.DatabaseError):
                restore_state(corrupt, root / "state.sqlite3")
            foreign = root / "foreign.sqlite3"
            connection = sqlite3.connect(foreign)
            connection.execute("CREATE TABLE unrelated (x INTEGER)")
            connection.commit()
            connection.close()
            with self.assertRaises(ValueError):
                restore_state(foreign, root / "state.sqlite3")


    def test_restore_refuses_while_the_reactor_lock_is_held_without_force(self) -> None:
        from skynet.core.lock import ProcessLock

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state.sqlite3"
            store = self._store(state)
            store.close()
            backup = backup_state(state, now=datetime(2026, 12, 24, 12, 0, tzinfo=UTC))
            assert backup is not None
            lock = ProcessLock(state.with_suffix(".lock"))
            lock.acquire()
            try:
                with self.assertRaisesRegex(RuntimeError, "state lock"):
                    restore_state(backup, state)
                forced = restore_state(backup, state, force=True)
                self.assertEqual(forced, state)
            finally:
                lock.release()

    def test_backup_if_due_writes_its_marker_via_temp_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state.sqlite3"
            store = self._store(state)
            store.close()
            start = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
            written = backup_if_due(state, interval_hours=24.0, now=start)
            assert written is not None
            marker = root / "backups" / "last-backup.json"
            payload = json.loads(marker.read_text(encoding="utf-8"))
            self.assertEqual(payload["file"], written.name)
            self.assertEqual(list(marker.parent.glob(".*.tmp")), [])

    def test_cli_backup_and_restore_commands_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state.sqlite3"
            store = self._store(state)
            store.close()
            workdir = Path(__file__).resolve().parents[2]
            backup = subprocess.run(
                [sys.executable, "-m", "skynet", "--state", str(state), "backup"],
                cwd=workdir, capture_output=True, text=True, check=False,
            )
            self.assertEqual(backup.returncode, 0, backup.stderr)
            backup_path = Path(json.loads(backup.stdout)["backup"])
            self.assertTrue(backup_path.is_file())
            connection = sqlite3.connect(state)
            connection.execute("DELETE FROM event_log")
            connection.commit()
            connection.close()
            restored = subprocess.run(
                [sys.executable, "-m", "skynet", "--state", str(state), "restore", str(backup_path)],
                cwd=workdir, capture_output=True, text=True, check=False,
            )
            self.assertEqual(restored.returncode, 0, restored.stderr)
            store = StateStore(state)
            try:
                payloads = [row[0] for row in store.connection.execute("SELECT payload FROM event_log")]
            finally:
                store.close()
            self.assertTrue(any("backed-up-fact" in payload for payload in payloads))


if __name__ == "__main__":
    unittest.main()
