"""Seed self-directed work: a scaffolding goal, its tasks and canonical memories.

The organism can plan, propose and promote, but nothing told it what the project
needs. Without a seed its only goal is the genesis bootstrap task, so
"autonomous goal setting" stayed declarative. This module gives the harness a
reproducible handoff: one scaffolding goal, a bounded task per genuinely open
item, and pinned memories that survive every retrieval.

The task list is curated here, one entry per standing item, and each task
carries its own acceptance criterion. Some tasks require external evidence, so
an acceptance may name a citation rather than a code change. The seed is
scaffolding, not an order: the organism may outrank it with a goal of its own.
The handoff is idempotent, so re-running it only adds what is new -- and, for an
entry that has already had its round, what has come round again: the curated
items rotate rather than drain once (``ROADMAP_ROTATION_HOURS``), because an
agenda that empties itself after a day leaves the organism with nothing to do
but polish its own harness.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from skynet.core import prompts
from skynet.core.planner import hypothesis_fingerprint, structural_fingerprint
from skynet.core.time import parse_timestamp, utc_datetime_now, utc_now

ROADMAP_GOAL_TITLE = "Live and do work that matters"
ROADMAP_AREA = "roadmap"
# Scaffolding, not an order: the seed exists so the organism is not idle, but it
# must be able to outrank it with a goal of its own. The autonomous planner's
# self-set proposals score around 0.5, so a seed near 1.0 wins only a tie and
# can never structurally dominate the organism's own choices.
ROADMAP_GOAL_PRIORITY = 1.0

# The curated agenda rotates instead of draining once. Each entry is a standing
# question, so after a round the item rests and comes round again -- but the
# agenda as a whole turns over slowly: one round leaves per
# ``ROADMAP_ROTATION_HOURS / len(ROADMAP_TASKS)``, measured from the newest round
# of any item. That paces the wheel (no burst of re-asked items) and bounds how
# far any single item can be from its own next round (no item starves).
#
# Measured 2026-10-21, before this: the seven items were seeded once on
# 2026-10-18, every round was completed inside that day, and `seedable_items()`
# offered nothing for the next three days -- the outward agenda was empty while
# the planner fell back on harness work, and nothing reported it.
ROADMAP_ROTATION_HOURS = 48.0

# A status that means "a round of this item is out there right now". `blocked`
# is deliberately absent: the top-up arm counts a block as visible-and-past, so a
# blocked round must not hold the item behind it forever.
_LIVE_TASK_STATUSES = ("pending", "running")

# One entry per standing item: (title, expected_new_fact). Each task is
# self-describing; the fact is its acceptance criterion, so a task cannot be
# closed on a report alone.
#
# The agenda is SOFTWARE SECURITY. Owner decision, 2026-11-27: she hunts real defects
# in software he may lawfully test -- public open-source code, published advisories and
# his own gear. Every acceptance below names its target at a commit and
# is verified by a reproduction (a stored result plus the one command that rebuilds
# it), because a security claim is the easiest kind to fool yourself with: the failure
# modes are a finding that never reproduced, a version range taken from the advisory
# instead of the code, and a "not vulnerable" verdict with no check behind it, and one
# entry below is the audit of exactly those.
ROADMAP_TASKS: tuple[tuple[str, str], ...] = prompts.load("roadmap_tasks")

CANONICAL_MEMORIES: tuple[str, ...] = prompts.load("canonical_memories")


def _roadmap_rounds(store: Any, title: str) -> list[dict[str, Any]]:
    """Every round this standing item has had, newest first."""
    return [
        dict(row)
        for row in store.connection.execute(
            "SELECT task_id, status, created_at FROM tasks WHERE area=? AND title=? ORDER BY created_at DESC",
            (ROADMAP_AREA, title),
        ).fetchall()
    ]


def _wheel_interval_seconds(rotation_hours: float) -> float:
    """How long the agenda waits between two rounds, in SECONDS.

    The unit is in the name because the first version of this returned hours while the gate
    compared it against a difference in seconds: ``total_seconds() >= 6.857`` is true for any
    agenda whose newest round is seven seconds old, so the gate was open effectively always.
    Measured on the live epoch 2026-10-21 to 2026-10-22: 65 rounds in 14.1 hours, 4.6 an hour,
    against one per turn intended -- 55.8M tokens, and every item re-asked eight to twelve
    times until she refused to work and slept. The tests missed it because each fixture sat far
    from the boundary in the same direction; there is now one that sits next to it.
    """
    return max(0.0, float(rotation_hours)) * 3600.0 / max(1, len(ROADMAP_TASKS))


def _wheel_open(store: Any, *, rotation_hours: float) -> bool:
    """Whether the agenda may hand out its next round yet.

    Paced, not free-running: without this the seven items would be re-asked as
    fast as rounds complete, which is the burst the rotation exists to prevent.
    An agenda with no rows at all is open, so a fresh store still seeds whole.
    """
    row = store.connection.execute(
        "SELECT created_at FROM tasks WHERE area=? ORDER BY created_at DESC LIMIT 1", (ROADMAP_AREA,)
    ).fetchone()
    if row is None:
        return True
    try:
        newest = parse_timestamp(str(row["created_at"]))
    except (ValueError, TypeError):
        return True
    return (utc_datetime_now() - newest).total_seconds() >= _wheel_interval_seconds(rotation_hours)


def seedable_items(
    store: Any, *, rotation_hours: float = ROADMAP_ROTATION_HOURS, limit: int | None = None
) -> list[tuple[str, str]]:
    """Curated items whose next round is due now, least recently worked first.

    An entry is due when it has no live round of its own and either it has never
    been worked (the bootstrap pass seeds them all at once) or the wheel has come
    round since the last round of any item -- and at most ONE rotated entry is due
    per call, whatever ``limit`` the caller passes: the pace belongs to the wheel,
    not to the caller. Each round carries its own identity (see
    ``_roadmap_fingerprints``): the round that comes round again is new work, not a
    spent fingerprint wearing the old one, which is what the per-cycle status repair
    would cancel within a tick.
    """
    wheel_open = _wheel_open(store, rotation_hours=rotation_hours)
    fresh: list[tuple[int, str, str]] = []
    rotated: list[tuple[str, int, str, str]] = []
    for index, (title, expected_new_fact) in enumerate(ROADMAP_TASKS):
        rounds = _roadmap_rounds(store, title)
        if any(str(row["status"]) in _LIVE_TASK_STATUSES for row in rounds):
            continue
        if not rounds:
            fresh.append((index, title, expected_new_fact))
            continue
        if wheel_open:
            rotated.append((str(rounds[0]["created_at"] or ""), index, title, expected_new_fact))
    rotated.sort(key=lambda item: (item[0], item[1]))
    due = [(title, fact) for _, title, fact in fresh] + [(title, fact) for _, _, title, fact in rotated[:1]]
    return due[: int(limit)] if limit is not None else due


def _roadmap_fingerprints(title: str, expected_new_fact: str, *, round_index: int = 0) -> tuple[str, str]:
    """The identity of ONE round of a standing item.

    The round is part of the identity on purpose, and this is the trap the first version
    of the rotation fell into. An item's previous round stays in the ledger as a completed
    task, and `store.repair_status_consistency` -- which runs every cycle -- marks *every*
    ready hypothesis whose fingerprint has a completed task as completed. So a re-asked
    round that reused the old fingerprint would be flipped back to terminal within one
    cycle, and the same repair's cancel branch would then cancel the pending task as work
    nothing can select: the rotation would look alive for a tick and be dead after it.
    A round is new work, so it gets its own identity; the old round keeps its own and
    stays in the ledger as the round it was.
    """
    selector = () if round_index == 0 else (f"roadmap-round:{round_index}",)
    kind = "roadmap" if round_index == 0 else f"roadmap:{round_index}"
    return (
        hypothesis_fingerprint(area=ROADMAP_AREA, problem=title, expected_behavior=expected_new_fact, selector=selector),
        structural_fingerprint(area=ROADMAP_AREA, target=title, behavior_kind=kind),
    )


def seed(
    store: Any,
    *,
    root: str | Path | None = None,
    rotation_hours: float = ROADMAP_ROTATION_HOURS,
    limit: int | None = None,
) -> dict[str, Any]:
    """Create the roadmap goal, its tasks and the pinned canonical memories.

    Idempotent: an entry with a live round of its own is skipped, and the goal is
    reused by title. An entry whose round is done comes round again once the wheel
    has turned (``rotation_hours``), which is the rotation -- so a second call
    right after the first adds nothing, and a call a turn later re-asks the
    standing question. ``limit`` caps how many entries one call may open, which is
    how the standing arm hands out a single round at a time.
    Returns a summary suitable for an operator or an event.
    """
    root_path = Path(root) if root is not None else Path.cwd()
    state_path = getattr(store, "state_path", None) or getattr(store, "path", None)
    state_dir = Path(state_path).parent if state_path is not None else root_path / "state"

    existing_goal = store.connection.execute(
        "SELECT goal_id FROM goals WHERE title=? AND status='active' LIMIT 1", (ROADMAP_GOAL_TITLE,)
    ).fetchone()
    constraints = {
        "source": "skynet handoff",
        "rule": "one genuinely open item per task; the expected_new_fact is the acceptance criterion",
    }
    if existing_goal is not None:
        goal_id = str(existing_goal["goal_id"])
        goal_created = False
        # Converge on re-run: without this a corrected priority never reached an
        # existing goal and the planner kept preferring an incidental task.
        store.connection.execute(
            "UPDATE goals SET priority=?, constraints=?, updated_at=? WHERE goal_id=?",
            (ROADMAP_GOAL_PRIORITY, json.dumps(constraints, ensure_ascii=False), utc_now(), goal_id),
        )
    else:
        # Seeded just above an incidental task so the organism is not idle, but
        # below the point where scaffolding would dominate its own priorities.
        goal_id = store.add_goal(ROADMAP_GOAL_TITLE, priority=ROADMAP_GOAL_PRIORITY, constraints=constraints)
        goal_created = True

    # A pending roadmap task whose goal is terminal is invisible to the
    # scheduler: ``task_work`` returns a task only while its goal is active, so an
    # organism that closed its last goal leaves its still-open curated items
    # orphaned -- present in the table, unselectable in practice. Re-home them
    # onto the goal this seed just resolved. Scoped to area=ROADMAP_AREA (only
    # this module writes it) and to ``pending``, because a ``running`` task
    # belongs to an episode already in flight. Terminal goals only: a blocked
    # goal is live, and its tasks must stay put for the scheduler to revive.
    rehomed = store.connection.execute(
        "UPDATE tasks SET goal_id=?, updated_at=? WHERE area=? AND status='pending' "
        "AND goal_id IN (SELECT goal_id FROM goals WHERE status IN ('completed','cancelled'))",
        (goal_id, utc_now(), ROADMAP_AREA),
    ).rowcount

    created: list[str] = []
    rotated: list[str] = []
    skipped: list[str] = []
    due_titles = {title for title, _ in seedable_items(store, rotation_hours=rotation_hours, limit=limit)}
    for title, expected_new_fact in ROADMAP_TASKS:
        if title not in due_titles:
            skipped.append(title)
            continue
        round_index = len(_roadmap_rounds(store, title))
        hypothesis, structural = _roadmap_fingerprints(title, expected_new_fact, round_index=round_index)
        if round_index:
            rotated.append(title)
        task_id = store.add_task(
            title,
            goal_id,
            expected_new_fact=expected_new_fact,
            hypothesis_fingerprint=hypothesis,
            structural_fingerprint=structural,
            area=ROADMAP_AREA,
        )
        created.append(task_id)

    # Idempotency alone was not enough. A task seeded by an earlier revision of
    # ROADMAP_TASKS kept its `pending` status after its entry was deleted, so
    # the planner went on selecting work whose acceptance criterion was already
    # met: the doom-loop task stayed pending after its tests landed. Only this
    # module writes area=ROADMAP_AREA, so the scope is exactly the seeded set,
    # and only `pending` is retired because a `running` task belongs to an
    # episode already in flight.
    current_titles = {title for title, _ in ROADMAP_TASKS}
    retired = 0
    if current_titles:
        placeholders = ", ".join("?" for _ in current_titles)
        retired = store.connection.execute(
            f"UPDATE tasks SET status='cancelled', updated_at=? "
            f"WHERE area=? AND status='pending' AND title NOT IN ({placeholders})",
            (utc_now(), ROADMAP_AREA, *sorted(current_titles)),
        ).rowcount

    # The canonical set is seeded as ordinary searchable rows, never pinned. The
    # prompt's pinned injection is reserved for what the organism pins for the
    # next cycle (a pin is one-shot), and these facts already live in the system
    # prompt, so the model needs them only when it searches. They are immune to
    # decay (``reactor._run_maintenance``), so they persist without ever entering
    # the prompt. Absence is checked by content across all kinds, so a canonical
    # fact the model happened to store itself is not duplicated.
    existing_contents = {str(row["content"]) for row in store.connection.execute("SELECT content FROM memories")}
    new_memories = [content for content in CANONICAL_MEMORIES if content not in existing_contents]
    if new_memories:
        store.consolidate(
            f"handoff-{store.state().generation}",
            [{"kind": "procedure", "content": content, "confidence": 0.95} for content in new_memories],
        )

    store.append_event(
        "roadmap_seeded",
        {
            "goal_id": goal_id,
            "goal_created": goal_created,
            "tasks_created": len(created),
            "tasks_rotated": len(rotated),
            "tasks_skipped": len(skipped),
            "tasks_retired": retired,
            "tasks_rehomed": rehomed,
            "memories_upserted": len(new_memories),
        },
    )
    return {
        "goal_id": goal_id,
        "goal_created": goal_created,
        "tasks_created": len(created),
        "tasks_rotated": len(rotated),
        "tasks_skipped": len(skipped),
        "tasks_retired": retired,
        "tasks_rehomed": rehomed,
        "memories_upserted": len(new_memories),
        "state_dir": str(state_dir),
    }
