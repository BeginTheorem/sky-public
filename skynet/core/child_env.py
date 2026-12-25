"""Filtered environment for child shells spawned by the agent's bash tools.

``BashTool`` and ``PlanBashTool`` used to inherit the whole process environment,
which in production holds the Telegram bot token, provider API keys and every
``SKYNET_*`` switch. A plain ``env`` / ``printenv`` / ``echo $SKYNET_...`` then
printed credentials into the tool output and from there into the transcript.
The child keeps the ordinary process environment (PATH, HOME, locale, TZ,
proxy variables) and loses everything that names a credential.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

#: Variable names that are never passed to a child shell. ``SKYNET_*`` is the
#: harness's own namespace (tokens, provider chain, switches); the patterns
#: catch provider keys and other tool credentials (OPENROUTER_API_KEY,
#: TELEGRAM_BOT_TOKEN, GITHUB_TOKEN, AWS_SECRET_ACCESS_KEY, ...).
_DENY_SKYNET = "SKYNET_"
_DENY_NAME = re.compile(r"(TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|_KEY$|CREDENTIAL)", re.IGNORECASE)


def _kept(name: str) -> bool:
    return not (name.startswith(_DENY_SKYNET) or _DENY_NAME.search(name))


def sanitized_child_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """A copy of the environment without credentials, for a child shell."""
    source = os.environ if base is None else base
    return {name: value for name, value in source.items() if _kept(name)}
