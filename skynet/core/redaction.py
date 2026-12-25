"""One secret redactor for every operator-visible output channel.

Two regex sets used to guard different channels (the Telegram bot's and the
verbose provider dump's) and each caught what the other missed: the bot did
not redact ``sk-...`` keys or ``Bearer`` tokens, the verbose ring did not
redact Telegram bot tokens or ``key: value`` spellings. A secret visible in
one channel and not the other is a leak by whichever channel the operator
actually reads, so all of them share this one table.
"""

from __future__ import annotations

import re

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Telegram bot tokens: <digits>:<long base64url secret>.
    (re.compile(r"\d{8,12}:[A-Za-z0-9_-]{30,}"), "[bot-token]"),
    # Provider keys of the OpenAI/Anthropic/OpenRouter shape.
    (re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_\-]{6,}"), "[REDACTED]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]+"), "Bearer [REDACTED]"),
    # key=value / key: value / Authorization: <scheme value> in plain text and
    # headers. JSON-quoted keys ("api_key": "...") are handled below, because
    # the closing quote sits between the key and the colon here.
    (
        re.compile(
            r"(?i)\b(token|api[_-]?key|password|secret|authorization)(\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s\"',;]+)"
        ),
        r"\1\2[redacted]",
    ),
    (re.compile(r'(?i)"api_key"\s*:\s*"[^"]*"'), '"api_key":"[REDACTED]"'),
    (re.compile(r'(?i)"token"\s*:\s*"[^"]*"'), '"token":"[REDACTED]"'),
    # Common cloud/VCS token prefixes.
    (re.compile(r"(?i)\b(?:ghp|gho|ghu|ghs|github_pat|xox[baprs])_[A-Za-z0-9_\-]{10,}"), "[REDACTED]"),
)


def redact(text: str) -> str:
    """Replace credential-shaped spans with visible placeholders."""
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text
