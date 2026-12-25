"""Owner-facing outbox message rendering shared by every channel.

Pure text rendering lives in the core so the durable outbox and the core's
channel contract never depend on a concrete client; Telegram and WebUI paint
these strings and add their own interactive envelopes.
"""

from __future__ import annotations

import json
from typing import Any

JSON_RENDER_LIMIT = 8000
AGENT_RESPONSE_SUMMARY_LIMIT = 400
AGENT_RESPONSE_LOGS_HINT = "Полный отчёт доступен командой /logs"


def _compact_json(value: Any, limit: int = JSON_RENDER_LIMIT) -> str:
    try:
        rendered = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        rendered = str(value)
    return rendered if len(rendered) <= limit else rendered[:limit] + "…"


SEVERITY_WORDS = {
    "critical": "🔴 КРИТИЧНО",
    "warning": "🟡 ВНИМАНИЕ",
    "info": "ℹ️ ИНФО",
}


def _alert_facts(payload: Any, limit: int = 4) -> str:
    """Payload as one ``key=value`` line — no braces, no quotes, no nesting ceremony."""
    if not isinstance(payload, dict) or not payload:
        return ""
    parts: list[str] = []
    for key, value in list(payload.items())[:limit]:
        if isinstance(value, (dict, list)):
            value = _compact_json(value, 200)
        text = " ".join(str(value).split())
        parts.append(f"{key}={text if len(text) <= 160 else text[:160] + chr(8230)}")
    return " · ".join(parts)


def render_alert(payload: dict[str, Any]) -> str:
    """A raised condition in the owner's language and dense.

    The old shape was ``[WARNING] kind x3`` plus a raw JSON dump — braces and quotes
    around a handful of facts. Now the severity is a word, the repeat count reads as
    a count, and the payload arrives as ``key=value`` on a single line. The full
    record still lives in ``event_log``; this is only the signal.
    """
    severity = str(payload.get("severity", "warning")).lower()
    kind = str(payload.get("kind", "alert"))
    head = f"{SEVERITY_WORDS.get(severity, severity.upper())} · {kind}"
    try:
        occurrences = int(payload.get("occurrences", 1) or 1)
    except (TypeError, ValueError):
        occurrences = 1
    if occurrences > 1:
        head += f" · повторов {occurrences}"
    facts = _alert_facts(payload.get("payload"))
    return f"{head}\n{facts}" if facts else head


def render_agent_response(payload: dict[str, Any]) -> str:
    run_id = str(payload.get("run_id", "unknown"))
    status = str(payload.get("status", "unknown"))
    report = payload.get("report")
    summary = ""
    if isinstance(report, str):
        try:
            parsed = json.loads(report)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, dict):
            candidate = parsed.get("summary")
            if isinstance(candidate, str) and candidate.strip():
                summary = candidate.strip()
        if not summary:
            summary = report
    elif isinstance(report, dict):
        candidate = report.get("summary")
        summary = candidate.strip() if isinstance(candidate, str) and candidate.strip() else _compact_json(report)
    else:
        summary = _compact_json(report)
    summary = " ".join(summary.split())
    if len(summary) > AGENT_RESPONSE_SUMMARY_LIMIT:
        summary = summary[:AGENT_RESPONSE_SUMMARY_LIMIT].rstrip() + "…"
    return f"run={run_id} status={status}\n{summary}\n{AGENT_RESPONSE_LOGS_HINT}"


def render_user_question(payload: dict[str, Any]) -> str:
    question_id = str(payload.get("question_id", ""))[:8]
    question = str(payload.get("question", "")).strip()
    options = payload.get("options")
    lines = [f"[QUESTION {question_id}] {question}"]
    if isinstance(options, list) and options:
        lines.append("варианты: " + ", ".join(str(item) for item in options[:8]))
    lines.append("ответить: /answer <текст>  или  /answer " + question_id + " <текст>")
    return "\n".join(lines)


def render_agent_message(payload: dict[str, Any]) -> str:
    severity = str(payload.get("severity", "info")).upper()
    return f"[{severity}] {str(payload.get('message', '')).strip()}"


def render_outbox_message(kind: str, payload: dict[str, Any]) -> str:
    if kind == "alert":
        return render_alert(payload)
    if kind == "agent_response":
        return render_agent_response(payload)
    if kind == "user_question":
        return render_user_question(payload)
    if kind == "agent_message":
        return render_agent_message(payload)
    return f"{kind}\n{_compact_json(payload)}"
