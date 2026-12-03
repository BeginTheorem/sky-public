"""A durable, append-only read-model of the organism's whole session history.

The live store is deliberately bounded: ``prune_run_history`` drops a run's
transcript once it leaves the run-count window and retention trims the event log
to a day, so the monologue of an old cycle is gone from ``state/skynet.sqlite3``.
The WebUI needs the opposite -- every cycle, forever -- so the reactor projects
the session-relevant rows into a separate SQLite file
(``state/sessions.sqlite3``) that is never pruned. The live store keeps its
retention; the archive is the long tail.

The projection is incremental and idempotent: append-only tables advance a
per-table cursor and copy only the rows past it, while tables whose rows are
updated in place are re-upserted whole (they are small). The archive schema is
derived from the live schema on every projection, so the two can never drift:
the mirrored ``CREATE TABLE`` text and any added column are copied across.

The reactor -- the single lifecycle owner -- is the only writer. ``skynet.webui``
opens the same file read-only.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any, Protocol

from .time import utc_now

log = logging.getLogger("skynet.session_archive")

ARCHIVE_NAME = "sessions.sqlite3"

# Tables whose rows are appended once and never edited: the projection advances a
# cursor per table and copies only the rows past it. ``rowid`` is a pseudo-column,
# so a table keyed by it is copied by row identity.
APPEND_TABLES: dict[str, str] = {
    "transcript": "sequence",
    "event_log": "sequence",
    "evaluations": "evaluation_id",
    "capability_effects": "rowid",
}

# Tables whose rows are updated in place (a run's status, a proposal's verdict):
# re-upserting the whole table every cycle is cheap at their size and needs no
# change tracking.
UPSERT_TABLES: tuple[str, ...] = (
    "runs",
    "run_results",
    "memories",
    "memory_consolidations",
    "planner_attempts",
    "planner_proposals",
    "planner_decisions",
)

MIRRORED_TABLES: tuple[str, ...] = (*UPSERT_TABLES, *APPEND_TABLES)

# The projection is off when the path is explicitly emptied or switched off, so
# an operator can turn the read-model off without a code change.
_DISABLED = {"", "0", "off", "false", "no"}

_META_TABLE = "_archive_meta"


class LiveStore(Protocol):
    """The slice of ``StateStore`` the projector reads."""

    path: Path
    connection: sqlite3.Connection


def archive_path_for(state_path: str | Path) -> Path:
    """The archive that belongs beside a given state database."""
    return Path(state_path).with_name(ARCHIVE_NAME)


class SessionArchive:
    """The read-model database: opened, reconciled against the live schema, fed."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, isolation_level=None)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA busy_timeout=5000")
        # WAL so the WebUI can read while the reactor writes. ``synchronous`` is
        # the documented trade-off the live store already takes: durability across
        # a process crash is kept, only a power loss can drop the last commit.
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute(
            f"CREATE TABLE IF NOT EXISTS {_META_TABLE} ("
            "table_name TEXT PRIMARY KEY, cursor INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL)"
        )

    def close(self) -> None:
        self.connection.close()

    def ensure_schema(self, live: sqlite3.Connection) -> None:
        """Create the mirrored tables from the live schema, and reconcile columns.

        Reading the live ``sqlite_master.sql`` (rather than duplicating the DDL
        here) means a column added to the source reaches the archive without a
        second edit. ``CREATE TABLE IF NOT EXISTS`` will not add a column to a
        table that already exists, so a column the live table gained since the
        archive was created is added explicitly.
        """
        for table in MIRRORED_TABLES:
            row = live.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
            if row is None or not row["sql"]:
                continue
            # The stored ``CREATE`` text is not guaranteed to carry
            # ``IF NOT EXISTS``, so existence is checked explicitly rather than
            # relying on the source statement.
            exists = self.connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
            if exists is None:
                self.connection.execute(str(row["sql"]))
            self._reconcile_columns(live, table)

    def _reconcile_columns(self, live: sqlite3.Connection, table: str) -> None:
        archived = {str(column["name"]) for column in self._columns(self.connection, table)}
        for column in self._columns(live, table):
            name = str(column["name"])
            if name in archived:
                continue
            declaration = str(column["type"] or "")
            default = column["dflt_value"]
            if default is not None:
                declaration = f"{declaration} DEFAULT {default}"
            self.connection.execute(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {declaration}')

    @staticmethod
    def _columns(connection: sqlite3.Connection, table: str) -> list[sqlite3.Row]:
        return list(connection.execute(f'PRAGMA table_info("{table}")'))

    def _cursor(self, table: str) -> int:
        row = self.connection.execute(f"SELECT cursor FROM {_META_TABLE} WHERE table_name=?", (table,)).fetchone()
        return int(row["cursor"]) if row is not None else 0

    def _set_cursor(self, table: str, value: int) -> None:
        self.connection.execute(
            f"INSERT INTO {_META_TABLE}(table_name, cursor, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(table_name) DO UPDATE SET cursor=excluded.cursor, updated_at=excluded.updated_at",
            (table, int(value), utc_now()),
        )

    def project(self, live: sqlite3.Connection, *, append_only: bool = False) -> dict[str, int]:
        """Mirror every session-relevant row the archive does not have yet.

        ``append_only`` mirrors only the append tables (transcript, event log,
        capabilities) and leaves the upsert tables alone. That is the mid-episode
        projection: it makes the running cycle's monologue visible in the WebUI
        without copying the run row, so the checkpoint projection still sees the
        new run and announces it exactly once.

        Returns the number of rows written per table plus ``new_runs``, the count
        of run rows the archive did not have before -- the signal a cycle
        boundary uses to announce a new session (always ``0`` when append-only).
        """
        self.ensure_schema(live)
        before = self._run_count()
        counts: dict[str, int] = {}
        self.connection.execute("BEGIN")
        try:
            if not append_only:
                for table in UPSERT_TABLES:
                    counts[table] = self._copy_upsert(live, table)
            for table, cursor_column in APPEND_TABLES.items():
                counts[table] = self._copy_append(live, table, cursor_column)
            self.connection.execute(
                f"INSERT INTO {_META_TABLE}(table_name, cursor, updated_at) VALUES ('__archive__', 0, ?) "
                "ON CONFLICT(table_name) DO UPDATE SET updated_at=excluded.updated_at",
                (utc_now(),),
            )
            self.connection.execute("COMMIT")
        except BaseException:
            self.connection.execute("ROLLBACK")
            raise
        counts["new_runs"] = 0 if append_only else max(0, self._run_count() - before)
        return counts

    def _run_count(self) -> int:
        row = self.connection.execute('SELECT COUNT(*) FROM "runs"').fetchone()
        return int(row[0]) if row is not None else 0

    def _copy_upsert(self, live: sqlite3.Connection, table: str) -> int:
        columns = [str(column["name"]) for column in self._columns(live, table)]
        if not columns:
            return 0
        column_list = ", ".join(f'"{column}"' for column in columns)
        rows = live.execute(f'SELECT {column_list} FROM "{table}"').fetchall()
        if not rows:
            return 0
        placeholders = ", ".join("?" for _ in columns)
        self.connection.executemany(
            f'INSERT OR REPLACE INTO "{table}" ({column_list}) VALUES ({placeholders})',
            [tuple(row[column] for column in columns) for row in rows],
        )
        return len(rows)

    def _copy_append(self, live: sqlite3.Connection, table: str, cursor_column: str) -> int:
        columns = [str(column["name"]) for column in self._columns(live, table)]
        if not columns:
            return 0
        cursor = self._cursor(table)
        column_list = ", ".join(f'"{column}"' for column in columns)
        # ``rowid`` is a pseudo-column, so it is not in ``table_info``; select it
        # under an alias when it is the cursor, and read it back by that alias.
        selected = f'rowid AS "__rowid", {column_list}' if cursor_column == "rowid" else column_list
        rows = live.execute(
            f'SELECT {selected} FROM "{table}" WHERE {cursor_column} > ? ORDER BY {cursor_column}',
            (cursor,),
        ).fetchall()
        if not rows:
            return 0
        placeholders = ", ".join("?" for _ in columns)
        self.connection.executemany(
            f'INSERT OR REPLACE INTO "{table}" ({column_list}) VALUES ({placeholders})',
            [tuple(row[column] for column in columns) for row in rows],
        )
        last = rows[-1]
        self._set_cursor(table, int(last["__rowid"] if cursor_column == "rowid" else last[cursor_column]))
        return len(rows)


def project_session_archive(live_store: LiveStore, path: str | Path | None = None, *, append_only: bool = False) -> dict[str, int]:
    """Project the live store's session rows into its archive, one shot.

    ``path`` defaults to ``sessions.sqlite3`` beside the state database. The
    archive connection is short-lived on purpose: the projection is a step of the
    reactor's housekeeping, not a second long-running writer. ``append_only`` is
    the mid-episode projection (see ``SessionArchive.project``).
    """
    archive_path = Path(path) if path is not None else archive_path_for(live_store.path)
    archive = SessionArchive(archive_path)
    try:
        return archive.project(live_store.connection, append_only=append_only)
    finally:
        archive.close()


def archive_enabled(configured: str | None) -> bool:
    """Whether an explicit ``SKYNET_SESSION_ARCHIVE`` value leaves the archive on."""
    return configured is None or configured.strip().lower() not in _DISABLED


def configured_archive_path(configured: str | None, fallback: Any) -> Path | None:
    """Resolve the archive path from the env override and the config fallback.

    An explicit non-empty override wins; a value that means "off" returns
    ``None``; otherwise the configured fallback (or ``None``) is used.
    """
    if configured is not None and configured.strip().lower() in _DISABLED:
        return None
    if configured is not None and configured.strip():
        return Path(configured.strip())
    return Path(fallback) if fallback else None
