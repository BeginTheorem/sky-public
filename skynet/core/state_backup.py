"""Online SQLite backups and restore for the durable state database.

The live store is WAL-mode and is written by the reactor every cycle; a plain
file copy can capture a db without its ``-wal`` sidecar and restore as an old
or torn snapshot. ``backup_state`` uses the sqlite3 online backup API, verifies
``PRAGMA integrity_check`` on the copy and only then replaces the target; the
newest ``keep`` copies are retained. ``restore_state`` validates the backup and
replaces the live file together with its stale WAL/SHM sidecars; it is meant to
be run while the reactor is stopped.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from skynet.core.lock import ProcessLock
from skynet.core.time import utc_datetime_now

DEFAULT_KEEP = 7
DEFAULT_INTERVAL_HOURS = 24.0
MARKER_NAME = "last-backup.json"


def _timestamp(now: datetime | None) -> datetime:
    current = now or utc_datetime_now()
    if current.tzinfo is None:
        return current.replace(tzinfo=UTC)
    return current.astimezone(UTC)


def _verify(path: Path) -> None:
    connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True, timeout=5.0)
    try:
        result = connection.execute("PRAGMA integrity_check").fetchone()
    finally:
        connection.close()
    verdict = str(result[0]) if result else ""
    if verdict != "ok":
        raise sqlite3.DatabaseError(f"backup integrity check failed: {verdict or 'unknown'}")


def backup_state(
    state_path: str | Path,
    backup_dir: str | Path | None = None,
    *,
    keep: int = DEFAULT_KEEP,
    now: datetime | None = None,
) -> Path | None:
    """Write one consistent, verified backup of ``state_path``; None when absent."""
    source = Path(state_path)
    if not source.is_file():
        return None
    target_dir = Path(backup_dir) if backup_dir is not None else source.parent / "backups"
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = _timestamp(now).strftime("%Y%m%dT%H%M%SZ")
    target = target_dir / f"skynet-{stamp}.sqlite3"
    temporary = target.with_name(f".{target.name}.tmp")
    source_connection = sqlite3.connect(str(source), timeout=5.0)
    try:
        source_connection.execute("PRAGMA busy_timeout=5000")
        destination = sqlite3.connect(str(temporary))
        try:
            source_connection.backup(destination)
        finally:
            destination.close()
    finally:
        source_connection.close()
    try:
        _verify(temporary)
        os.replace(temporary, target)
        with contextlib.suppress(OSError):
            target.chmod(0o600)
    finally:
        if temporary.exists():
            temporary.unlink()
    backups = sorted(target_dir.glob("skynet-*.sqlite3"))
    for stale in backups[: max(0, len(backups) - max(1, int(keep)))]:
        stale.unlink(missing_ok=True)
    return target


def _write_marker(path: Path, payload: dict[str, object]) -> None:
    """Replace the small marker atomically (tmp + fsync + rename)."""
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(json.dumps(payload) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def backup_if_due(
    state_path: str | Path,
    backup_dir: str | Path | None = None,
    *,
    keep: int = DEFAULT_KEEP,
    interval_hours: float = DEFAULT_INTERVAL_HOURS,
    now: datetime | None = None,
) -> Path | None:
    """Back up only when the interval since the last successful backup elapsed."""
    source = Path(state_path)
    target_dir = Path(backup_dir) if backup_dir is not None else source.parent / "backups"
    marker = target_dir / MARKER_NAME
    current = _timestamp(now)
    try:
        stored = json.loads(marker.read_text(encoding="utf-8"))
        last = datetime.fromisoformat(str(stored.get("at", "")))
        if last.tzinfo is None:
            last = last.replace(tzinfo=UTC)
    except (OSError, ValueError, TypeError, AttributeError):
        last = None
    if last is not None and current - last < timedelta(hours=max(0.0, float(interval_hours))):
        return None
    written = backup_state(source, target_dir, keep=keep, now=current)
    if written is None:
        return None
    _write_marker(marker, {"at": current.isoformat().replace("+00:00", "Z"), "file": written.name})
    return written


def restore_state(backup_path: str | Path, state_path: str | Path, *, force: bool = False) -> Path:
    """Replace the live store with a verified backup; stop the reactor first.

    The backup is verified before anything on disk changes, then copied next to
    the target and swapped in one rename. The old ``-wal``/``-shm`` sidecars are
    removed so a stale WAL cannot be replayed onto the restored database. The
    supervisor's process lock is probed first: if a live reactor holds it the
    restore is refused unless ``force`` is passed, because swapping the file
    under a running WAL connection corrupts it.
    """
    source = Path(backup_path)
    target = Path(state_path)
    lock = ProcessLock(target.with_suffix(".lock"))
    try:
        lock.acquire()
    except RuntimeError:
        if not force:
            raise RuntimeError(
                f"the reactor owns the state lock ({lock.path}): stop the service first, or pass --force"
            ) from None
    else:
        lock.release()
    if not source.is_file():
        raise FileNotFoundError(f"backup not found: {source}")
    _verify(source)
    check = sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True, timeout=5.0)
    try:
        table = check.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='agent_state'").fetchone()
    finally:
        check.close()
    if table is None:
        raise ValueError(f"{source} is not a SkyNet state database (no agent_state table)")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.restore.tmp")
    try:
        temporary.write_bytes(source.read_bytes())
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(target) + suffix)
            sidecar.unlink(missing_ok=True)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target
