"""Goal-diet helpers: recognise the same task template across generations.

The retrospective found 154 copies of one external-seek prompt over 15 days,
each carrying a fresh ``[generation N]`` suffix so exact-title dedup never saw
it. This module normalises those titles and counts repeats in a rolling
window; the autonomous planner and the outward-seek valve use it as a
deterministic template budget.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Any

_GENERATION_SUFFIX = re.compile(r"\s*\[generation\s+\d+\]\s*$", re.IGNORECASE)


def _cutoff(days: float, now: datetime | None = None) -> str:
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    return (current - timedelta(days=max(0.0, float(days)))).astimezone(UTC).isoformat().replace("+00:00", "Z")


@lru_cache(maxsize=4096)
def _template_key(title: str) -> str:
    value = _GENERATION_SUFFIX.sub("", title)
    return " ".join(value.split()).casefold()


def normalise_task_title(title: str) -> str:
    """Group the same template across ``[generation N]`` task copies.

    Normalisation is a regex and lives in Python; the repeat counter calls it
    on every task in the window on every planner pass, so the per-title result
    is cached (task titles are immutable) and the scan only pays for new ones.
    """
    return _template_key(str(title or ""))


def template_repeat_count(
    connection: Any,
    title: str,
    *,
    days: float = 30.0,
    now: datetime | None = None,
) -> int:
    """How many tasks in the window share this title template."""
    key = normalise_task_title(title)
    if not key:
        return 0
    rows = connection.execute(
        "SELECT title FROM tasks WHERE created_at >= ?",
        (_cutoff(days, now),),
    ).fetchall()
    return sum(1 for row in rows if normalise_task_title(str(row[0] if not isinstance(row, dict) else row["title"])) == key)


__all__ = ["normalise_task_title", "template_repeat_count"]
