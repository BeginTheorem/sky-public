"""schema_health must cover every table the schema creates."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from skynet.core.store import REQUIRED_SCHEMA_TABLES, StateStore, schema_health


class SchemaHealthTests(unittest.TestCase):

    def test_fresh_database_is_healthy_and_covers_every_schema_table(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                report = schema_health(store.connection)
                self.assertTrue(report["ok"], report)
                self.assertEqual(report["missing"], [])
                tables = {
                    str(row[0])
                    for row in store.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
                }
                real = {name for name in tables - {"sqlite_sequence"} if not name.startswith("memories_fts_")}
                self.assertEqual(REQUIRED_SCHEMA_TABLES, real)
            finally:
                store.close()

    def test_a_missing_table_is_named(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                store.connection.execute("DROP TABLE memories")
                report = schema_health(store.connection)
                self.assertFalse(report["ok"])
                self.assertEqual(report["missing"], ["memories"])
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
