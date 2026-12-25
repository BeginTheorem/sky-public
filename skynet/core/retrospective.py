"""Deterministic retrospective over recent runs, failures and task templates.

Weakness mining in Self-Harness (arXiv:2606.09498) starts from execution
traces: find the model-specific failure patterns before proposing a harness
change. This module is the read-only, model-free half of that loop for SkyNet:
it clusters recent build failures, exposes task titles that keep coming back
under new generation numbers, and reports the self-improvement proposal
outcome mix. It never writes state; ``skynet retro`` exposes it to the owner
(the model-facing tool was removed: 25 days measured 0 calls).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from skynet.core import proposal_store
from skynet.core.goal_diet import normalise_task_title

_GENERATION_SUFFIX = re.compile(r"\s*\[generation\s+\d+\]\s*$", re.IGNORECASE)
_HEX_TOKEN = re.compile(r"\b[0-9a-f]{8,}\b", re.IGNORECASE)
_NUMBER = re.compile(r"\d+")
_QUOTED = re.compile(r"'[^']*'")

# Only these statuses describe a fault. A completed or blocked episode also
# carries a close reason in ``run_results.failure`` ("finish tool", "time
# budget", "owner_stop"); counting those as failures made the top retrospective
# entry was "finish tool" 375 times -- an episode's normal ending reported as its
# fault. The fault ledger is kept apart from the close reason the same way
# ``skynet/reporting.py`` already does.
FAILURE_STATUSES = frozenset({"needs_recovery", "failed"})

# AHE's component observability (arXiv:2604.25850) in its smallest form: every
# failure is attributed to one editable harness surface so a weakness report
# points at what can be changed (prompt/contract, tool, provider, budget...)
# instead of only naming a raw error string.
_COMPONENT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("finish_contract", ("finish report", "finish tool", "evidence must be array", "summary is too long", "citations[", "actions must be array")),
    ("self_improvement", ("proposal", "patch", "gate stage", "semantic review", "anchor", "worktree", "change review")),
    ("planner", ("planner", "plan pass", "plan attempt")),
    ("memory", ("memory", "consolidat")),
    ("context_budget", ("time budget", "step budget", "context budget", "context threshold", "token")),
    ("workflow", ("doom loop", "stagnation", "repeated", "owner_stop", "process_restart", "interrupted")),
    ("verification", ("success criteria", "verification", "criteria failed")),
    ("tools", ("unknown tool", "not resolved", "policy", "denied", "does not exist", "not a file", "webfetch failed", "tool")),
    ("provider", ("request failed", "all providers failed", "provider", " http ", "http error", "name resolution", "invalid model", "network")),
)


def classify_component(text: str) -> str:
    """Attribute one failure string to a harness component (deterministic)."""
    lowered = f" {str(text or '').lower()} "
    for component, markers in _COMPONENT_RULES:
        if any(marker in lowered for marker in markers):
            return component
    return "other"


def _since_iso(since_days: float, now: datetime | None = None) -> str:
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    return (current - timedelta(days=max(0.0, float(since_days)))).astimezone(UTC).isoformat().replace("+00:00", "Z")


def normalise_failure(text: str) -> str:
    """Collapse volatile identifiers so equal failures cluster together."""
    value = " ".join(str(text or "").split())
    value = _QUOTED.sub("'<value>'", value)
    value = _HEX_TOKEN.sub("<hex>", value)
    value = _NUMBER.sub("<n>", value)
    return value[:180]


def _proposal_outcomes(registry_path: Path | str | None) -> dict[str, int]:
    if registry_path is None:
        return {}
    return proposal_store.outcome_counts(registry_path)


def build_report(
    store: Any,
    *,
    since_days: float = 7.0,
    limit: int = 10,
    registry_path: Path | str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """One read-only retrospective report over the durable store."""
    since = _since_iso(since_days, now)
    previous_since = _since_iso(max(0.0, float(since_days)) * 2, now)
    connection = store.connection
    run_rows = list(
        connection.execute(
            "SELECT rr.status AS status, rr.failure AS failure, rr.created_at AS created_at "
            "FROM run_results rr JOIN runs r ON r.run_id = rr.run_id "
            "WHERE r.kind = 'build' AND rr.created_at >= ?",
            (since,),
        )
    )
    previous_rows = list(
        connection.execute(
            "SELECT rr.status AS status FROM run_results rr JOIN runs r ON r.run_id = rr.run_id "
            "WHERE r.kind = 'build' AND rr.created_at >= ? AND rr.created_at < ?",
            (previous_since, since),
        )
    )
    outcome_counts: Counter[str] = Counter()
    failure_counts: Counter[str] = Counter()
    close_reasons: Counter[str] = Counter()
    for row in run_rows:
        status = str(row["status"])
        outcome_counts[status] += 1
        failure = str(row["failure"] or "").strip()
        if not failure:
            continue
        if status in FAILURE_STATUSES:
            failure_counts[normalise_failure(failure)] += 1
        else:
            close_reasons[normalise_failure(failure)] += 1
    previous_outcomes: Counter[str] = Counter(str(row["status"]) for row in previous_rows)
    current_rate = outcome_counts.get("completed", 0) / len(run_rows) if run_rows else None
    previous_rate = previous_outcomes.get("completed", 0) / len(previous_rows) if previous_rows else None
    delta = (
        round(current_rate - previous_rate, 4)
        if current_rate is not None and previous_rate is not None
        else None
    )

    task_rows = list(
        connection.execute(
            "SELECT title, status FROM tasks WHERE created_at >= ?",
            (since,),
        )
    )
    grouped: dict[str, dict[str, Any]] = {}
    for row in task_rows:
        raw_title = str(row["title"] or "")
        key = normalise_task_title(raw_title)
        if not key:
            continue
        entry = grouped.setdefault(key, {"title": " ".join(_GENERATION_SUFFIX.sub("", raw_title).split()), "count": 0, "statuses": Counter()})
        entry["count"] += 1
        entry["statuses"][str(row["status"])] += 1
    repeated = sorted(
        (item for item in grouped.values() if item["count"] > 1),
        key=lambda item: (-item["count"], item["title"]),
    )[: max(1, int(limit))]
    repeated_payload = [
        {"title": item["title"], "count": item["count"], "statuses": dict(sorted(item["statuses"].items()))}
        for item in repeated
    ]
    tool_failure_counts: Counter[tuple[str, str]] = Counter()
    try:
        tool_rows = list(
            connection.execute(
                "SELECT payload FROM event_log WHERE kind='tool_result' AND created_at >= ?",
                (since,),
            )
        )
    except Exception:
        tool_rows = []
    for row in tool_rows:
        try:
            payload = json.loads(row["payload"])
        except (KeyError, TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        call = payload.get("call")
        result = payload.get("result")
        if not isinstance(call, dict) or not isinstance(result, dict) or result.get("ok") is not False:
            continue
        tool_name = str(call.get("tool_name") or "unknown")
        error = result.get("error") or result.get("failure_class") or "failed"
        tool_failure_counts[(tool_name, normalise_failure(str(error)))] += 1
    top_failures = [
        {"failure": failure, "count": count, "component": classify_component(failure)}
        for failure, count in sorted(failure_counts.items(), key=lambda pair: (-pair[1], pair[0]))[: max(1, int(limit))]
    ]
    top_close_reasons = [
        {"reason": reason, "count": count}
        for reason, count in sorted(close_reasons.items(), key=lambda pair: (-pair[1], pair[0]))[: max(1, int(limit))]
    ]
    def _tool_component(error: str) -> str:
        component = classify_component(error)
        return "tools" if component == "other" else component

    top_tool_failures = [
        {"tool": tool_name, "error": error, "count": count, "component": _tool_component(error)}
        for (tool_name, error), count in sorted(
            tool_failure_counts.items(), key=lambda pair: (-pair[1], pair[0][0], pair[0][1])
        )[: max(1, int(limit))]
    ]
    component_failures: Counter[str] = Counter()
    for failure, count in failure_counts.items():
        component_failures[classify_component(failure)] += count
    for (_tool_name, error), count in tool_failure_counts.items():
        component_failures[_tool_component(error)] += count
    return {
        "window_days": float(since_days),
        "since": since,
        "build_runs": {
            "total": len(run_rows),
            "outcomes": dict(sorted(outcome_counts.items())),
        },
        "failure_classes": top_failures,
        "close_reasons": top_close_reasons,
        "component_failures": dict(sorted(component_failures.items(), key=lambda pair: (-pair[1], pair[0]))),
        "tool_failures": top_tool_failures,
        "task_templates": {
            "total": len(task_rows),
            "distinct": len(grouped),
            "repeated": repeated_payload,
        },
        "gain": {
            "previous_runs": len(previous_rows),
            "previous_outcomes": dict(sorted(previous_outcomes.items())),
            "current_completed_rate": round(current_rate, 4) if current_rate is not None else None,
            "previous_completed_rate": round(previous_rate, 4) if previous_rate is not None else None,
            "completed_rate_delta": delta,
            "regressed": delta is not None and delta <= -0.05,
        },
        "proposals": _proposal_outcomes(registry_path),
    }


def format_report(report: dict[str, Any]) -> str:
    """Short plain-Russian owner-facing rendering of a retrospective report."""
    lines: list[str] = []
    runs = report.get("build_runs", {})
    outcomes = runs.get("outcomes", {})
    outcome_text = ", ".join(f"{name} {count}" for name, count in outcomes.items()) or "нет"
    lines.append(f"Ретроспектива за {report.get('window_days', 0):g} сут: прогонов сборки {runs.get('total', 0)} ({outcome_text}).")
    failures = report.get("failure_classes", [])
    if failures:
        lines.append("Частые сбои:")
        lines.extend(
            f"  {item['count']}× [{item.get('component', 'other')}] {item['failure']}"
            for item in failures[:5]
        )
    else:
        lines.append("Частых сбоев нет.")
    components = report.get("component_failures", {})
    if components:
        lines.append("Сбои по компонентам harness: " + ", ".join(f"{name} {count}" for name, count in components.items()))
    tool_failures = report.get("tool_failures", [])
    if tool_failures:
        lines.append("Сбои инструментов:")
        lines.extend(
            f"  {item['count']}× [{item.get('component', 'other')}] {item['tool']}: {item['error']}"
            for item in tool_failures[:5]
        )
    close_reasons = report.get("close_reasons", [])
    if close_reasons:
        lines.append(
            "Штатные окончания прогонов (не сбои): "
            + ", ".join(f"{item['count']}× {item['reason']}" for item in close_reasons[:5])
        )
    templates = report.get("task_templates", {})
    repeated = templates.get("repeated", [])
    if repeated:
        lines.append(f"Повторяющиеся шаблоны задач ({len(repeated)}):")
        lines.extend(
            f"  {item['count']}× {item['title']} [{', '.join(f'{name} {count}' for name, count in item.get('statuses', {}).items())}]"
            for item in repeated[:5]
        )
    else:
        lines.append("Повторяющихся шаблонов задач нет.")
    gain = report.get("gain", {})
    if gain.get("completed_rate_delta") is not None:
        current = round(100 * float(gain["current_completed_rate"]), 1)
        previous = round(100 * float(gain["previous_completed_rate"]), 1)
        delta = round(100 * float(gain["completed_rate_delta"]), 1)
        marker = " [регрессия]" if gain.get("regressed") else ""
        lines.append(f"К прошлому окну: completion {previous}% → {current}% ({delta:+.1f} п.п.){marker}.")
    proposals = report.get("proposals", {})
    if proposals:
        lines.append("Предложения самомодификации: " + ", ".join(f"{name} {count}" for name, count in proposals.items()) + ".")
    return "\n".join(lines)


__all__ = ["build_report", "classify_component", "format_report", "normalise_failure", "normalise_task_title"]
