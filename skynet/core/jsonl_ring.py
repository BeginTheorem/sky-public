"""Bounded append-only JSONL files.

Three writers kept their own copy of the same policy: ``runtime.jsonl`` rotated
numbered backups, ``verbose.jsonl`` compacted a byte ring, and
``system-probe.jsonl`` kept a record-count and byte ring rewritten via temp
file + replace. ``JsonlRing`` owns the shared mechanics: one lock, append with
an optional private file mode, size rotation with numbered backups, a
count/byte ring, and optional redaction of the serialised line.
"""

from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path
from threading import Lock
from typing import Any

from skynet.core.redaction import redact


class JsonlRing:
    def __init__(
        self,
        path: str | Path,
        *,
        max_bytes: int = 0,
        max_records: int = 0,
        backups: int = 0,
        kinds: set[str] | None = None,
        redact_text: bool = False,
        file_mode: int | None = None,
        lock: Lock | None = None,
    ) -> None:
        self.path = Path(path)
        self.max_bytes = max(0, int(max_bytes))
        self.max_records = max(0, int(max_records))
        self.backups = max(0, int(backups))
        self.kinds = set(kinds or ())
        self.redact_text = redact_text
        self.file_mode = file_mode
        self._lock = lock if lock is not None else Lock()

    def write(self, record: Any, *, kind: str | None = None) -> None:
        """Serialise one record, honour the kind allowlist and append it."""
        if kind is not None and self.kinds and kind not in self.kinds:
            return
        line = json.dumps(record, ensure_ascii=False, default=str, separators=(",", ":")) + "\n"
        if self.redact_text:
            line = redact(line)
        self.write_line(line)

    def write_line(self, line: str) -> None:
        size = len(line.encode("utf-8"))
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if self.backups:
                    self._rotate(size)
                    self._append(line)
                else:
                    self._append(line)
                    if self.max_records or self.max_bytes:
                        self._enforce_ring()
            except OSError:
                # Operational/crash logging must not prevent a provider or tool action.
                return

    def _append(self, line: str) -> None:
        if self.file_mode is None:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line)
                stream.flush()
            return
        existed = self.path.exists()
        descriptor = os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, self.file_mode)
        try:
            os.write(descriptor, line.encode("utf-8"))
        finally:
            os.close(descriptor)
        if not existed:
            os.chmod(self.path, self.file_mode)

    def _rotate(self, incoming_size: int) -> None:
        if not self.max_bytes or not self.path.exists() or self.path.stat().st_size + incoming_size <= self.max_bytes:
            return
        for index in range(self.backups, 0, -1):
            source = self.path.with_name(f"{self.path.name}.{index - 1}") if index > 1 else self.path
            target = self.path.with_name(f"{self.path.name}.{index}")
            if source.exists():
                source.replace(target)

    def _read_lines(self) -> list[str]:
        try:
            text = self.path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        return [line + "\n" for line in text.splitlines() if line.strip()]

    def _fit(self, lines: list[str]) -> list[str]:
        """Newest suffix whose UTF-8 size fits ``max_bytes`` (at least one line)."""
        if not self.max_bytes:
            return lines
        kept: deque[str] = deque()
        total = 0
        for line in reversed(lines):
            size = len(line.encode("utf-8"))
            if kept and total + size > self.max_bytes:
                break
            kept.appendleft(line)
            total += size
        return list(kept)

    def _enforce_ring(self) -> None:
        lines = self._read_lines()
        rewrite = False
        if self.max_records and len(lines) > self.max_records:
            lines = lines[-self.max_records :]
            rewrite = True
        if self.max_bytes and sum(len(item.encode("utf-8")) for item in lines) > self.max_bytes:
            lines = self._fit(lines)
            rewrite = True
        if not rewrite:
            return
        temporary = self.path.with_name(f".{self.path.name}.tmp")
        temporary.write_text("".join(lines), encoding="utf-8")
        if self.file_mode is not None:
            os.chmod(temporary, self.file_mode)
        os.replace(temporary, self.path)
