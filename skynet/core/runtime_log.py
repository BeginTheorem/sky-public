from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Lock
from typing import Any

from skynet.core.jsonl_ring import JsonlRing
from skynet.core.time import utc_now

_VERBOSE_MAX_BYTES = 50_000_000
_VERBOSE_FILE_MODE = 0o600
_VERBOSE_TRUTHY = {"1", "true", "yes", "on"}
_verbose_lock = Lock()


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in _VERBOSE_TRUTHY


def _state_path(base_path: str | Path | None) -> Path:
    if base_path is not None:
        return Path(base_path)
    return Path(os.getenv("SKYNET_STATE", "state/skynet.sqlite3"))


def verbose_enabled(base_path: str | Path | None = None) -> bool:
    """Whether full provider dumps are requested.

    The env var is the runtime override; ``verbose.json`` next to the state
    database is the hot-reload toggle written by ``skynet verbose on``. Both
    are read lazily so a running service picks up the file without a restart.
    """
    if _truthy(os.getenv("SKYNET_VERBOSE_PROVIDER")):
        return True
    try:
        data = json.loads(_state_path(base_path).with_name("verbose.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return False
    return bool(data.get("enabled", False)) if isinstance(data, dict) else False


def verbose_write(
    kind: str,
    payload: Any,
    *,
    base_path: str | Path,
    run_id: str | None = None,
    max_bytes: int | None = None,
) -> None:
    """Append one full provider dump, redacted, to ``verbose.jsonl``.

    Disabled unless :func:`verbose_enabled` is true. The file is a byte ring:
    when it grows past the cap it is rewritten with the newest records that
    fit. Logging failures never propagate to the provider path.
    """
    try:
        if not verbose_enabled(base_path):
            return
        path = Path(base_path).with_name("verbose.jsonl")
        record = {"timestamp": utc_now(), "kind": kind, "run_id": run_id, "payload": payload}
        limit = _VERBOSE_MAX_BYTES if max_bytes is None else max(0, int(max_bytes))
        JsonlRing(path, max_bytes=limit, redact_text=True, file_mode=_VERBOSE_FILE_MODE, lock=_verbose_lock).write(record)
    except Exception:
        # Verbose diagnostics must not prevent a provider/tool action.
        return


class RuntimeLog:
    """Append-only JSONL journal for operational and model-facing analysis."""

    def __init__(self, path: str | Path, *, max_bytes: int = 25_000_000, backups: int = 3, kinds: str | None = None) -> None:
        self.path = Path(path)
        self.max_bytes = max(0, max_bytes)
        self.backups = max(0, backups)
        # An optional allowlist of kinds (SKYNET_RUNTIME_LOG_KINDS). The event log
        # is the durable source of truth; this file is a projection, and on a busy
        # day it is 25 MB of mostly tool chatter.
        self.kinds = {item.strip() for item in (kinds or "").split(",") if item.strip()}
        self._ring = JsonlRing(self.path, max_bytes=self.max_bytes, backups=self.backups, kinds=self.kinds)

    def write(self, kind: str, payload: Any, *, run_id: str | None = None) -> None:
        record = {
            "timestamp": utc_now(),
            "kind": kind,
            "run_id": run_id,
            "payload": payload,
        }
        self._ring.write(record, kind=kind)
