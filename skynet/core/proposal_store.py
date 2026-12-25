"""Versioned durable storage for the self-improvement proposal registry.

The registry used to be a bare ``{proposal_id: record}`` JSON object rewritten
wholesale by every state transition: no version to migrate on, no lock between
a read-modify-write in two processes, and every reader (metrics, retrospective,
the liveness audit) had to know the shape. One store owns the format now:
``{"schema_version": 1, "proposals": {...}}`` on disk, while readers still
accept the legacy flat object so a pre-upgrade file is readable before its
first write.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import tempfile
import threading
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.RLock] = {}
_LOCAL = threading.local()


def _thread_lock_for(target: Path) -> threading.RLock:
    key = str(target.resolve())
    with _LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.RLock())


@contextlib.contextmanager
def registry_lock(path: Path | str) -> Iterator[None]:
    """Exclusive cross-process and cross-thread lock for a registry transaction.

    Reentrant inside one thread: a decorated public operation calls
    ``_read_proposals``/``_write_proposals`` which enter the lock again without
    opening a second file description (a second ``flock`` on the same file from
    the same process would deadlock against the first).
    """
    target = Path(path)
    key = str(target.resolve())
    held: dict[str, int] = getattr(_LOCAL, "held", None) or {}
    _LOCAL.held = held
    if held.get(key, 0) > 0:
        held[key] += 1
        try:
            yield
        finally:
            held[key] -= 1
        return
    with _thread_lock_for(target):
        target.parent.mkdir(parents=True, exist_ok=True)
        lock_path = target.with_name(target.name + ".lock")
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            held[key] = 1
            try:
                yield
            finally:
                held.pop(key, None)
                fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def _decode(raw: str) -> dict[str, Any]:
    data = json.loads(raw)
    if not isinstance(data, dict):
        # ValueError is the contract every caller already catches (a corrupt
        # registry is quarantined, not overwritten).
        raise ValueError("proposal registry must be a JSON object")  # noqa: TRY004
    if isinstance(data.get("proposals"), dict) and "schema_version" in data:
        return data["proposals"]
    return data


def load(path: Path | str) -> dict[str, Any]:
    """The proposal records; accepts the legacy flat object.

    Raises ``OSError`` (missing/unreadable) and ``ValueError`` (corrupt JSON or
    wrong shape) so the owner can quarantine the file instead of overwriting it.
    """
    return _decode(Path(path).read_text(encoding="utf-8"))


def save(path: Path | str, proposals: dict[str, Any]) -> None:
    """Write the versioned envelope atomically with a directory fsync."""
    target = Path(path)
    with registry_lock(target):
        target.parent.mkdir(parents=True, exist_ok=True)
        document = {"schema_version": SCHEMA_VERSION, "proposals": proposals}
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(document, stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
            directory = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def outcome_counts(path: Path | str) -> dict[str, int]:
    """Proposal counts by status; a missing or corrupt registry is empty."""
    try:
        proposals = load(path)
    except (OSError, ValueError):
        return {}
    counts: Counter[str] = Counter()
    for record in proposals.values():
        if isinstance(record, dict):
            counts[str(record.get("status", "unknown"))] += 1
    return dict(sorted(counts.items()))
