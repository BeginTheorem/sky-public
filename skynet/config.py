"""One typed settings object for the harness entrypoints.

Config was spread across inline ``os.getenv`` calls in the CLI, the policy, the
provider factory and the clients. This is the composition root for the parts
that have been unified so far: the reactor config (``ReactorConfig.from_env``),
the execution policy (``ExecutionPolicy.from_environment``) and the optional
extensions directory. As more env knobs migrate, they appear as fields here
instead of new call sites of ``os.getenv`` in the dispatchers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from skynet.core.policy import ExecutionPolicy
from skynet.core.reactor import ReactorConfig

# (field, rule) pairs validated at startup: a bad env value must fail before a
# process opens the store or starts scheduling, with the field named.
_STRICTLY_POSITIVE_INT_FIELDS = (
    "memory_input_tokens",
    "planner_output_tokens",
    "transcript_retention_runs",
    "task_giveup_failures",
    "restart_failure_limit",
    "provider_lockout_threshold",
    "livelock_streak_limit",
    "affect_valence_window",
    "external_seek_every_generations",
    "fallback_repeat_generations",
    "criterion_epoch_generations",
    "max_active_goals",
    "event_retention_days",
    "effect_retention_days",
)
_NON_NEGATIVE_INT_FIELDS = (
    "pinned_memory_limit",
    "memory_inject_limit",
    "external_seek_template_limit",
    "fallback_daily_limit",
    "outward_starvation_suppressions",
    "archive_parent_k",
)
_NON_NEGATIVE_FLOAT_FIELDS = (
    "memory_loop_timeout_seconds",
    "run_progress_seconds",
    "wake_interval_seconds",
    "watchdog_timeout_seconds",
    "reboot_window_max_age_seconds",
    "provider_lockout_seconds",
    "hypothesis_ttl_days",
    "external_seek_cooldown_seconds",
    "external_seek_template_window_days",
    "fallback_repeat_seconds",
    "fallback_daily_window_hours",
    "stranded_task_hours",
    "outward_starvation_hours",
    "roadmap_rotation_hours",
    "roadmap_starvation_hours",
    "stall_alert_seconds",
    "external_seek_min_seconds",
)
_STRICTLY_POSITIVE_FLOAT_FIELDS = (
    "memory_loop_timeout_seconds",
    "wake_interval_seconds",
    "watchdog_timeout_seconds",
    "reboot_window_max_age_seconds",
    "provider_lockout_seconds",
    "external_seek_template_window_days",
    "fallback_daily_window_hours",
    "outward_starvation_hours",
    "roadmap_rotation_hours",
)
_UNIT_INTERVAL_FIELDS = (
    "planner_epsilon",
    "affect_valence_tilt_weight",
    "cell_scarcity_weight",
    "outward_weight",
    "archive_parent_alpha0",
)


class ConfigurationError(ValueError):
    """Invalid configuration values detected before any process starts."""


def validate_reactor_config(reactor: ReactorConfig) -> list[str]:
    """Every problem with ``reactor`` as a list of ``field: message`` strings."""
    problems: list[str] = []
    if not str(reactor.state_path).strip():
        problems.append("state_path: must not be empty")
    elif Path(reactor.state_path).is_dir():
        problems.append(f"state_path: {reactor.state_path} is a directory, expected a sqlite file")
    budget = reactor.budget
    for name, minimum in (("steps", 1), ("tokens", 1), ("seconds", 1), ("output_tokens", 1)):
        value = getattr(budget, name)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < minimum:
            problems.append(f"budget.{name}: must be >= {minimum} (got {value!r})")
    for name in _STRICTLY_POSITIVE_INT_FIELDS:
        value = getattr(reactor, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            problems.append(f"{name}: must be an integer >= 1 (got {value!r})")
    for name in _NON_NEGATIVE_INT_FIELDS:
        value = getattr(reactor, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            problems.append(f"{name}: must be a non-negative integer (got {value!r})")
    for name in _STRICTLY_POSITIVE_FLOAT_FIELDS:
        value = getattr(reactor, name)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            problems.append(f"{name}: must be > 0 (got {value!r})")
    for name in _NON_NEGATIVE_FLOAT_FIELDS:
        if name in _STRICTLY_POSITIVE_FLOAT_FIELDS:
            continue
        value = getattr(reactor, name)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            problems.append(f"{name}: must be >= 0 (got {value!r})")
    for name in _UNIT_INTERVAL_FIELDS:
        value = getattr(reactor, name)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1:
            problems.append(f"{name}: must be within [0, 1] (got {value!r})")
    return problems


def validate_settings(settings: Settings) -> None:
    """Raise :class:`ConfigurationError` naming every invalid field at once."""
    problems = validate_reactor_config(settings.reactor)
    if problems:
        raise ConfigurationError("; ".join(problems))


def _extensions_dir() -> Path | None:
    configured = os.getenv("SKYNET_EXTENSIONS_DIR", "").strip()
    return Path(configured).expanduser().resolve() if configured else None


@dataclass(frozen=True, slots=True)
class Settings:
    """The harness's configured surface: what runs, where, and under which policy."""

    reactor: ReactorConfig
    policy: ExecutionPolicy
    extensions_dir: Path | None = None

    @classmethod
    def from_env(
        cls,
        *,
        state_path: str | Path | None = None,
        root: str | Path | None = None,
        interval: float | None = None,
    ) -> Settings:
        return cls(
            reactor=ReactorConfig.from_env(state_path=state_path, self_improvement_root=root, wake_interval_seconds=interval),
            policy=ExecutionPolicy.from_environment(),
            extensions_dir=_extensions_dir(),
        )

    def validate(self) -> None:
        validate_settings(self)
