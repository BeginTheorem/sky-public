from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from importlib import resources
from pathlib import Path
from threading import Lock, current_thread, main_thread
from typing import Any, cast
from uuid import uuid4

from skynet.core import metrics, prompts
from skynet.core.autonomous_planner import AutonomousPlanner
from skynet.core.chat import open_owner_messages
from skynet.core.checkpoints import CheckpointError, CheckpointManager
from skynet.core.dialogue import AskUserTool
from skynet.core.git_hygiene import clear_stale_index_lock, read_only_git
from skynet.core.goal_diet import template_repeat_count
from skynet.core.judge_health import (
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_MIN_SAMPLES,
    DEFAULT_REJECT_STREAK,
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW,
    check_judge_health,
    restart_boundary,
)
from skynet.core.memory import MemoryLoop, MemoryResult, memory_digest_enabled
from skynet.core.memory_audit import checkpoint_memory_audit
from skynet.core.memory_store import MemoryStore
from skynet.core.memory_tool import MemoryTool
from skynet.core.model_contracts import MAX_MODEL_REASKS, SYSTEM, SYSTEM_MEMORY, SYSTEM_REACT
from skynet.core.models import AgentRunResult, AgentState, Budget, LifecycleState, ModelTurn, RunRecord, RunStatus, StartEnvelope
from skynet.core.plan_tool import PLAN_OBSERVATION_EVENT_KIND, latest_recorded_plan, plan_preceded_first_mutation
from skynet.core.plan_tools import plan_toolset
from skynet.core.planner import PortfolioPlanner, hypothesis_fingerprint, structural_fingerprint
from skynet.core.react import ReActConfig, ReActRunner
from skynet.core.runtime_tools import build_runtime_tools
from skynet.core.self_improvement import SelfImprovementManager, SelfImprovementTool
from skynet.core.session_archive import configured_archive_path, project_session_archive
from skynet.core.session_title import naming_enabled, propose_session_title
from skynet.core.skills import index_block
from skynet.core.state_backup import backup_if_due
from skynet.core.store import StateStore
from skynet.core.time import parse_timestamp, utc_datetime_now, utc_now
from skynet.core.tool_catalog import tool_catalog_enabled
from skynet.providers import apply_provider_prefs, context_ceiling_chars, context_ceiling_tokens, provider_class
from skynet.providers.fallback import is_chain_dead_terminal, is_chain_fatal, is_chain_wide_cooldown_abort
from skynet.providers.provider import LLMProvider, Message, Tool, ToolSchema

log = logging.getLogger("skynet.core.reactor")

SOUL_BLOCK_MARKER = "\n\n[SKYNET SOUL BEGIN]\n"
SENSES_BLOCK_MARKER = "\n\n[SKYNET SENSES BEGIN]\n"
SKILLS_BLOCK_MARKER = "\n\n[SKYNET SKILLS BEGIN]\n"


def run_logs_to_telegram_enabled() -> bool:
    """Whether finished runs and their progress notes are pushed to the owner unprompted.

    Owner decision (2026-10-15): they are not. Every run and every report stays durable —
    ``/logs`` renders them on demand — but the owner channel carries only what needs his
    hand: alerts, questions, and whatever the organism chooses to say. ``SKYNET_RUN_LOGS_TO_TELEGRAM=1``
    brings the automatic flow back for a debugging session.
    """
    return os.getenv("SKYNET_RUN_LOGS_TO_TELEGRAM", "0").strip().lower() in {"1", "true", "yes", "on"}


def load_soul_text(runtime_root: Path) -> str | None:
    """Return the identity document, from whichever location is available.

    A live deployment keeps ``SOUL.md`` in its run root (``--root``/``SKYNET_ROOT``)
    and an editable checkout keeps it beside ``reactor.py``'s grandparent, so both
    win over the copy shipped inside the wheel. The packaged copy is last on
    purpose: without it a ``pip install``ed harness would start identity-less,
    because ``Path(__file__).parent.parent`` is then ``site-packages``.
    """
    for candidate in (runtime_root / "SOUL.md", Path(__file__).resolve().parents[2] / "SOUL.md"):
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    with suppress(Exception):
        packaged = resources.files("skynet").joinpath("seeds/SOUL.md")
        if packaged.is_file():
            return packaged.read_text(encoding="utf-8")
    return None


def mcp_senses_line(tools: Mapping[str, Tool]) -> str:
    """Name every configured MCP sense and its exact tools from the live map.

    The prompt must enumerate the senses explicitly -- a generic "schemas are
    runtime-provided" phrasing left the model ignoring them -- but a second
    hardcoded copy drifts whenever a server's toolset changes. Building the list
    from the discovered tools keeps the enumeration explicit and honest.
    """
    servers: dict[str, set[str]] = {}
    for tool in tools.values():
        client = getattr(tool, "client", None)
        server = str(getattr(client, "server_name", "") or "")
        if not server:
            continue
        remote = str(getattr(tool, "remote_name", "") or getattr(tool, "name", ""))
        if remote:
            servers.setdefault(server, set()).add(remote)
    if not servers:
        return ""
    return "SENSES: " + "; ".join(
        f"{name} ({', '.join(sorted(servers[name]))})" for name in sorted(servers)
    )


REACT_LOOP_ROLE_SUFFIX = prompts.load_text("react_loop_role_suffix")

# A1-lite plan artifact: the model records a brief plan before its first durable
# change, and the next cycle's StartEnvelope carries it. This is instrumentation,
# not enforcement -- a missing plan never blocks, fails or downgrades a run
# (AGENTS.md: the success criterion is procedural; there is no numeric benchmark
# to reward-hack). Kept to two sentences.
# Tools that always leave a `capability_effects` row (`react.py:398` records one
# per executed call). A Finish Report `actions` entry naming one of these as the
# instrument of the action, with no row for the run, is a contradicted claim and
# not a summary style choice -- measured: run 6c5567e5 claimed
# send_message_to_user with zero ledger rows while every truthful claim had one.
UNVERIFIED_CLAIM_TOOLS = frozenset({
    "send_message_to_user",
    "ask_user",
    "sudo_exec",
    "propose_self_improvement",
})
UNVERIFIED_CLAIM_PATTERNS = {
    tool: re.compile(rf"\b(?:via|through|using|with)\s+{re.escape(tool)}\b", re.IGNORECASE)
    for tool in UNVERIFIED_CLAIM_TOOLS
}

# A Finish Report `changes` entry is a claim about the repository only when it
# names a path with a slash and a file extension. The schema allows arbitrary
# strings and the ReAct instruction tells the model NOT to list scratch
# prototypes, so prose like "No durable code change: propose_self_improvement
# was not called" is a denial, not a claim. Measured: all four live
# `uncaptured_changes` events were exactly such prose denials and two finished
# tasks were reopened for them.
_REPO_PATH_PATTERN = re.compile(r"(?:^|[\s(])(/?(?:[\w.-]+/)+[\w.-]+\.[A-Za-z0-9]+)(?::\d+)?")


# Measured 2026-09-26 (generation 242): the scratch directory is the
# organism's own ledger-copy bench and its usual artifact is a 241-289 MB copy
# of state/skynet.sqlite3. On this host /tmp is a 3.9 GB tmpfs, so ~13 stale
# per-generation copies filled it to 100% and the next cp/sqlite3 a run staged
# failed with ENOSPC -- one line after the prompt had pointed at that directory
# as the place to work. A full scratch is not a missing tool: it raises an
# environment error the run can only misreport as its own failure. Two measured
# ledger copies of headroom is the point at which the next probe cannot be
# staged, so that is the floor.
SCRATCH_LOW_HEADROOM_BYTES = 512 * 1024 * 1024


def _scratch_root() -> Path:
    """The one scratch root, from the same variable the policy boundary reads.

    This fact used to be built from a hardcoded ``/tmp/skynet-scratch`` while
    ``policy.ExecutionPolicy`` authorised ``SKYNET_SCRATCH_DIR``, so the
    envelope could advertise a directory bash was not allowed to touch.
    """
    return Path(os.getenv("SKYNET_SCRATCH_DIR", "/tmp/skynet-scratch").strip() or "/tmp/skynet-scratch")


def _scratch_headroom_facts(scratch: Path) -> dict[str, Any]:
    """Free and total bytes of the filesystem holding ``scratch``.

    The envelope told the model *where* scratch was but never whether it could
    hold anything, so exhaustion surfaced only as a refused write. The flag is
    present only in the low case, so a healthy run's facts keep the same keys
    the pinned liveness test asserts.
    """
    try:
        usage = shutil.disk_usage(scratch)
    except OSError:
        return {}
    facts: dict[str, Any] = {
        "scratch_headroom_bytes": usage.free,
        "scratch_budget_bytes": usage.total,
    }
    if usage.free <= SCRATCH_LOW_HEADROOM_BYTES:
        facts["scratch_low_headroom"] = True
    return facts


def _is_scratch_path(path: str) -> bool:
    scratch = str(_scratch_root()).rstrip("/")
    return path == scratch or path.startswith((scratch + "/", "/tmp/"))

PLAN_INSTRUCTION = prompts.load_text("plan_instruction")

HEALTHY_LIFECYCLES = frozenset({
    LifecycleState.BOOT, LifecycleState.RECOVER, LifecycleState.PLAN, LifecycleState.SLEEP,
    LifecycleState.START, LifecycleState.REACT, LifecycleState.CONSOLIDATE, LifecycleState.CHECKPOINT,
})


class TurnShapeRecorder:
    """Record the shape of a model turn the planner is blind to.

    The autonomous planner is the only model caller that kept no record of the
    turn it received: skynet/react.py:748 writes ``reasoning_chars`` for the ReAct
    loop and skynet/memory.py:150 writes ``text_chars``/``completion_tokens`` for
    the memory loop, but the planner parses only ``turn.text``. Measured on the
    live ledger: attempts ff4de96e (generation 76) and 2352db7e both
    ended in ``planner_invalid_response`` with "reply preview: '', 0 chars" for
    the call AND its repair retry, and the post-mortem could not say whether the
    model returned nothing or spent its tokens on the provider's reasoning
    channel -- the exact blind spot 8c6c13fa closed for the ReAct loop.

    The planner is gate-protected (``GATE_PROTECTED_PATHS``, asserted by
    skynet/tests/test_contracts.py), so this sits at the seam it shares with
    every other caller: the provider object. The wrapper is a pure pass-through
    that returns the inner provider's ``ModelTurn`` untouched and captures only
    the four scalar fields that describe its shape -- never the reasoning text.

    It deliberately does NOT write to the store. The planner calls its provider
    inside a worker thread (autonomous_planner.py:37-45) and skynet/store.py:549
    opens sqlite3 without ``check_same_thread=False``, so a write from that
    thread would raise; the shape is captured on the worker thread and emitted
    by the calling thread after ``generate()`` returns, exactly as
    skynet/memory.py already does.
    """

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider
        self.last_shape: dict[str, Any] | None = None
        # Running totals for the pass, cleared by ``reset()``: the reactor opens a run
        # for each planning pass and the row has to state what the pass cost, which
        # only this seam can measure (the planner runs its provider on a worker thread
        # and never reports usage back).
        self.calls = 0
        self.usage_tokens = 0

    def reset(self) -> None:
        """Drop the previous shape so a call that never reaches the provider emits nothing."""
        self.last_shape = None
        self.calls = 0
        self.usage_tokens = 0

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        tools: Sequence[ToolSchema] = (),
        deadline: float | None = None,
    ) -> ModelTurn:
        # The wrapper delegates ``supports_call_deadline`` from the inner provider
        # through ``__getattr__``, so ``call_with_deadline`` will pass ``deadline``
        # whenever the chain supports it: accept it and forward it only to a
        # provider that declares the capability.
        call = cast(Any, self._provider.complete)
        if deadline is not None and getattr(self._provider, "supports_call_deadline", False):
            turn = call(messages, max_tokens=max_tokens, tools=tools, deadline=deadline)
        else:
            turn = call(messages, max_tokens=max_tokens, tools=tools)
        total = int(getattr(turn, "total_tokens", 0) or 0)
        self.calls += 1
        self.usage_tokens += total
        self.last_shape = {
            "text_chars": len(turn.text),
            "reasoning_chars": len(turn.reasoning_content),
            "completion_tokens": turn.completion_tokens,
            "prompt_tokens": turn.prompt_tokens,
            "total_tokens": total,
            "cached_tokens": turn.cached_tokens,
            "finish_reason": turn.finish_reason,
        }
        return turn

    def __getattr__(self, name: str) -> Any:
        # The fallback ladder reads optional provider capabilities
        # (``accepts_timeout_override``, ``name``) off the object it is handed;
        # delegating unknown attributes keeps the wrapped provider's own
        # capability contract intact instead of silently dropping it.
        return getattr(self._provider, name)


class WatchdogTimeout(BaseException):
    """Raised in the main thread to interrupt a run that made no durable progress.

    Inherits from BaseException on purpose: it must fly through the ordinary
    ``except Exception`` blocks inside tools and providers and be handled only
    by the Reactor lifecycle boundary.
    """

BOOTSTRAP_GOAL_TITLE = prompts.load_text("bootstrap_goal")

BOOTSTRAP_TASK_TITLE = prompts.load_text("bootstrap_task")
FALLBACK_TASK_TITLE = prompts.load_text("fallback_task")

# The plan pass's own reason when it could not reach a provider at all. The
# fallback task below must not be manufactured for it: a planner that could not
# CALL the model has said nothing about the portfolio, and the work it would
# invent then dies on the same dead chain (see ``_run_had_provider_failure``).
PLANNER_PROVIDER_ERROR = "planner_provider_error"

# The live projection cadence: the running cycle's session is mirrored into the
# archive while the episode executes, throttled to this interval so a projection
# that re-upserts the small tables never runs on every ReAct step.
ARCHIVE_STEP_INTERVAL_SECONDS = 15.0
FALLBACK_EXPECTED_FACT = prompts.load_text("fallback_expected_fact")
# The outward look asks a question about SOFTWARE SECURITY. It has been repointed three times
# and each move taught the same lesson: a valve is only as outward as its question. Until
# 2026-10-21 it asked for "a concrete SkyNet bottleneck", so every round the valve fired --
# 3, 10, 20, 13 creations a day across four days, each completed inside the hour -- sent a
# model to arXiv to read about its own planner, memory and supervisor: the source was
# external and the subject was not. Measured with the attention instrument: outward 0% of
# tokens, inward 97%. The framings after that one are past subjects; owner decision
# 2026-11-27 made the standing subject software security -- real defects in
# software he may lawfully test, which is public code, published advisories and his own gear,
# and never a system he does not control. The title is what the fingerprints are derived
# from, so each framing is its own family and the earlier instances stay in the ledger as
# the rounds of the earlier ones.
EXTERNAL_SEEK_TASK_TITLE = prompts.load_text("external_seek_task")
EXTERNAL_SEEK_EXPECTED_FACT = prompts.load_text("external_seek_expected_fact")
# Stable fingerprints for the two generic templates. The display title still
# carries a generation suffix, but the fingerprint must not: a churning
# fingerprint is why the same diagnostic could be recreated without limit.
_FALLBACK_FINGERPRINTS = (
    hypothesis_fingerprint(area="recovery", problem=FALLBACK_TASK_TITLE, expected_behavior=FALLBACK_EXPECTED_FACT),
    structural_fingerprint(area="recovery", target=FALLBACK_TASK_TITLE, behavior_kind="recovery"),
)
_EXTERNAL_SEEK_FINGERPRINTS = (
    hypothesis_fingerprint(area="research", problem=EXTERNAL_SEEK_TASK_TITLE, expected_behavior=EXTERNAL_SEEK_EXPECTED_FACT),
    structural_fingerprint(area="research", target=EXTERNAL_SEEK_TASK_TITLE, behavior_kind="research"),
)
# Both templates are safety nets that stay pending with a terminal fingerprint
# and are selected directly, so status repair must never cancel them. Exposed
# publicly because the per-cycle repair (reactor) and the startup repair
# (supervisor) both need the exclusions, and store must not import reactor.
SAFETY_NET_FINGERPRINTS = _FALLBACK_FINGERPRINTS + _EXTERNAL_SEEK_FINGERPRINTS



# How many instances of the same safety-net template may be live at once. The
# valve is cadence-driven and its cooldown bounds the interval between firings,
# not how many copies stay outstanding, so it used to stack them: measured on the
# live ledger (2026-09-25, read-only copy), the valve fired 56 times in six days
# and at the moment of EVERY firing a prior external-seek task was still live
# under these same stable fingerprints, so "one outstanding instance" would have
# suppressed 56 of 56 creations and starved nothing. Seven were simultaneously
# pending, the oldest four days old, against a mean 0.9 h from creation to a
# terminal state. The rule is the one the SRE overload literature states for a
# client whose requests are not being served: stop issuing the ones the backend
# cannot serve (Google SRE Book, ch. 21 "Handling Overload" -- client-side
# adaptive throttling, requests above the cap "fail locally without even
# reaching the network"), rather than retrying them blind. Scope is by stable
# template fingerprints, not by title: the display title carries a generation
# suffix and 11 distinct fingerprints sit on this one title because the template
# text itself was edited, so a title match would miss exactly the copies that
# share the template identity.
EXTERNAL_SEEK_LIVE_LIMIT = 1

# Terminal for the task selector: a row in one of these never becomes work again.
_TERMINAL_TASK_STATUSES = ("completed", "cancelled", "failed", "blocked")


def _live_external_seek_tasks(connection: Any, goal_id: str | None = None) -> list[dict[str, Any]]:
    """Outward looks that are still selectable, newest first.

    A bounded read: the family is small by construction (its own limit is what
    this exists to enforce), and every caller needs either the count or the
    single instance that is holding the valve shut.
    """
    hypothesis, structural = _EXTERNAL_SEEK_FINGERPRINTS
    sql = (
        "SELECT task_id, status, created_at, area, goal_id FROM tasks "
        "WHERE (hypothesis_fingerprint=? OR structural_fingerprint=?) "
        "AND status NOT IN (?, ?, ?, ?)"
    )
    params: list[Any] = [hypothesis, structural, *_TERMINAL_TASK_STATUSES]
    if goal_id is not None:
        sql += " AND goal_id=?"
        params.append(goal_id)
    sql += " ORDER BY created_at DESC"
    return [dict(row) for row in connection.execute(sql, params).fetchall()]


# An owner message is a notification the organism may act on, never an order and
# never an auto-created task: see `_inbox_notifications`.

@dataclass(slots=True)
class _EpisodeStart:
    start: StartEnvelope
    run: RunRecord
    memory_query: str
    memory_context: list[dict[str, Any]]
    pinned_memories: list[dict[str, Any]]
    session_title: str | None
    reboot_outcome: dict[str, Any]


@dataclass(slots=True)
class _MemoryPass:
    memory_result: MemoryResult
    snapshot: dict[str, Any]
    episode: list[dict[str, Any]]
    memory_run_id: str
    memory_succeeded: bool
    memory_failure: str
    memory_degraded: bool
    memory_capture_pending: bool


@dataclass(slots=True)
class ReactorConfig:
    state_path: Path | str = Path("state/skynet.sqlite3")
    system_prompt: str = SYSTEM
    budget: Budget = field(default_factory=Budget)
    memory_input_tokens: int = 50_000
    # The Memory Loop runs after Finish, outside the ReAct episode budget, and a
    # slow provider degrades it silently. 180s was hardcoded and too tight for a
    # full episode prompt; the operator can widen it without a code change.
    memory_loop_timeout_seconds: float = 300.0
    # The autonomous planner's own output ceiling, deliberately separate from the
    # ReAct ``Budget.output_tokens``. A hard ``min(4096, ...)`` at the planner
    # construction site meant raising SKYNET_OUTPUT_TOKENS never helped it: the
    # provider's reasoning channel consumed the whole 4096 and the reply carried
    # no content, so decoding failed while ReAct and Memory had room to finish.
    planner_output_tokens: int = 16_384
    # A two-hour run would otherwise leave the owner channel silent until Finish, so a
    # short factual progress note can be emitted at most once per this interval of model
    # time; 0 disables it. Off by owner decision (2026-10-15) together with the per-run
    # finish report: the automatic run chatter is not pushed to Telegram unless
    # ``SKYNET_RUN_LOGS_TO_TELEGRAM=1``; the record stays durable and /logs renders it.
    # The runner enforces the interval and the per-run cap, and this reactor is still the
    # only writer of the owner outbox.
    run_progress_seconds: float = 3600.0
    wake_interval_seconds: float = 60.0
    self_improvement_root: Path | str | None = None
    watchdog_timeout_seconds: float = 1800.0
    transcript_retention_runs: int = 200
    # The WebUI reads a separate, append-only read-model of the session history
    # (``state/sessions.sqlite3``): the live store is bounded, so a run's
    # transcript is pruned once it leaves the run-count window and the event log
    # is trimmed to a day. The reactor -- the single lifecycle owner -- projects
    # the session-relevant rows there every cycle. ``SKYNET_SESSION_ARCHIVE``
    # overrides the path; an empty or off value disables the projection.
    session_archive_path: Path | str | None = None
    task_giveup_failures: int = 3
    restart_failure_limit: int = 3
    reboot_window_max_age_seconds: float = 86_400.0
    # A provider lockout is an external condition that used to burn cycles
    # silently: after this many consecutive all-provider failures the organism
    # escalates once and backs off for a long interval instead of retrying.
    provider_lockout_threshold: int = 3
    provider_lockout_seconds: float = 1800.0
    livelock_streak_limit: int = 3
    pinned_memory_limit: int = 32
    memory_inject_limit: int = 3
    metrics_snapshot_enabled: bool = True
    # Exploration is required to evaluate the ranking at all: without it the
    # planner always takes the top candidate and a bad score function is
    # indistinguishable from a good one.
    planner_epsilon: float = 0.1
    # The valence channel is charged from the newest terminal runs and tilted
    # into the exploration threshold. The window is both the lookback and the
    # draw count, so it is one number rather than two that can disagree.
    affect_valence_window: int = 20
    # How far the channel may move the exploration threshold. This is the one
    # number that sets the channel's whole reach: the reachable interval is
    # `valence_decidable_band` = [base * (1 - weight), base * (1 + weight)], so
    # at the shipped 0.5 and planner_epsilon 0.1 only draws inside [0.05, 0.15]
    # can ever decide differently -- 1 of the 66 decisions the live journal has
    # recorded. The default is unchanged (it is the shipped constant, so the
    # deployment's own decisions are unaffected); it is exposed because the
    # falsifier's sample size is a joint function of this amplitude and the
    # base, and a verdict about the channel has to be run at a reach that can
    # actually produce one.
    affect_valence_tilt_weight: float = 0.5
    hypothesis_ttl_days: float = 30.0
    # Quality-diversity: an empty descriptor cell outranks a crowded one. Small
    # on purpose, so it can never dominate a genuinely more critical task.
    cell_scarcity_weight: float = 0.20
    # Owner-directed exploration bias: curated outward ("roadmap") work is a
    # seed at goal priority 1.0, so on criticality alone it loses to a 4.0
    # harness goal on every cycle and the organism only ever polishes its own
    # skeleton. This lifts an outward candidate back into contention; it stays
    # below the criticality weight (0.40) so a fresh critical harness task still
    # outranks a third variation of outward work. Set 0.0 to disable.
    outward_weight: float = 0.40
    # Opening the boundary: when internal work is exhausted the organism looks
    # outward instead of parking in sleep. A closed system either cycles or
    # thermalizes; a flux across the boundary is what keeps it far from
    # equilibrium. These knobs own that flux.
    external_seek_enabled: bool = True
    external_seek_every_generations: int = 4
    external_seek_cooldown_seconds: float = 3600.0
    # Goal diet for the outward valve: after this many copies of the same
    # normalized prompt in the rolling window, stop minting fresh copies.
    # 0 disables the budget.
    external_seek_template_limit: int = 12
    external_seek_template_window_days: float = 30.0
    # The bounded diagnostic fallback is a safety net, not the plan. Its title
    # carries a generation suffix, so without a cap the same template was
    # recreated every cycle; it may reappear only after this many generations.
    fallback_repeat_generations: int = 4
    # The generation counter only advances after a *completed* run, so on the
    # no-work path (planner failing, fallback capped) it freezes and a
    # generation-only window can never expire. That locked the safety net out
    # of the stall for seven hours. A wall-clock ceiling guarantees
    # the cap releases even when the generation is stuck.
    fallback_repeat_seconds: float = 900.0
    # The generation window above bounds the *interval* between bounded diagnostics, not
    # their count: with ~80 generations a day a four-generation window still allowed one
    # every few minutes, and the ledger shows 17 instances of the same self-diagnosis in a
    # day -- 31.3M tokens, 29% of that epoch, the single largest sink in it. This is the
    # wall-clock ceiling on top of it (0 disables).
    fallback_daily_limit: int = 3
    fallback_daily_window_hours: float = 24.0
    # Pending work that was never attempted and whose hypothesis is already terminal is
    # cancelled after this many hours (0 disables). Measured 2026-10-19: two of three
    # non-terminal tasks were 10.0 and 21.4 hours old with attempts=0, and the older one
    # held the outward valve shut the whole time.
    stranded_task_hours: float = 6.0
    # The outward valve's starvation signal: this many suppressions inside
    # `outward_starvation_hours` means an outstanding outward look is not being selected, so
    # the pool is not refreshing. It was true for 21 hours and told the owner nothing.
    outward_starvation_suppressions: int = 12
    outward_starvation_hours: float = 24.0
    # The curated outward agenda rotates: one round leaves per
    # `roadmap_rotation_hours / len(handoff.ROADMAP_TASKS)`, so the whole agenda
    # turns over in about this long and no single entry is far from its next turn.
    # It was one-shot until 2026-10-21: all seven rounds completed on 2026-10-18
    # and the agenda stayed empty for three days.
    roadmap_rotation_hours: float = 48.0
    # The agenda's own starvation signal, the counterpart of the valve's: the
    # roadmap goal is active, no round is live, and no new round has been handed
    # out for this long. A healthy wheel cannot reach it (a turn is under 7 hours),
    # so it fires only when the agenda has genuinely stopped -- the failure that
    # went unnoticed from 2026-10-18 to 2026-10-21. Zero disables the check.
    roadmap_starvation_hours: float = 24.0
    # The watchdog only ever watched an *active* run, so "process alive but no
    # run ever starts" had no observer: the stall ran seven hours
    # with zero alerts. This is the wall-clock budget after which a live process
    # that has completed no run since the last restart is escalated to the
    # owner. A non-positive value disables the check.
    stall_alert_seconds: float = 3600.0
    # The outward valve was cadence-gated by the generation modulus alone, and
    # the generation freezes on the no-work path exactly like the fallback cap
    # did. A wall-clock floor opens the boundary even when no run completes, so
    # a stalled organism can still be pulled out by an external look.
    external_seek_min_seconds: float = 3600.0
    # A criterion epoch fixes what "good" means for a span of generations. The
    # boundary is only recorded for now: it gives a later, non-stationary
    # utility an anchor without changing the criterion itself.
    criterion_epoch_generations: int = 100
    archive_parent_k: int = 2
    archive_parent_lambda: float = 10.0
    archive_parent_alpha0: float = 0.5
    max_active_goals: int = 8
    # Retention and GC run on every cycle against a 24-hour window; nothing
    # reaches back further (runs are reconciled inside the 1-day reboot window).
    event_retention_days: int = 1
    # The tool-call idempotency ledger ages out on the same 24-hour window as the
    # events that pin it, so the two cannot disagree about which rows still have
    # a surviving pointer.
    effect_retention_days: int = 1


    @classmethod
    def from_env(
        cls,
        *,
        state_path: str | Path | None = None,
        self_improvement_root: str | Path | None = None,
        wake_interval_seconds: float | None = None,
    ) -> ReactorConfig:
        """Build the config from ``SKYNET_*`` env with the historical CLI defaults.

        This block used to sit inline in ``cli.main``: every knob was an
        ``os.getenv`` in the dispatcher, so the config could only be built by
        the CLI and tests had to pass a full ReactorConfig by hand.
        """
        return cls(
            state_path=state_path if state_path is not None else Path(os.getenv("SKYNET_STATE", "state/skynet.sqlite3")),
            self_improvement_root=self_improvement_root,
            wake_interval_seconds=wake_interval_seconds if wake_interval_seconds is not None else 60.0,
            budget=Budget(
                steps=int(os.getenv("SKYNET_MAX_STEPS", "100")),
                tokens=int(os.getenv("SKYNET_REACT_INPUT_TOKENS", "150000")),
                seconds=float(os.getenv("SKYNET_MAX_SECONDS", "3600")),
                output_tokens=int(os.getenv("SKYNET_OUTPUT_TOKENS", "8192")),
            ),
            memory_input_tokens=int(os.getenv("SKYNET_MEMORY_INPUT_TOKENS", "50000")),
            memory_loop_timeout_seconds=float(os.getenv("SKYNET_MEMORY_LOOP_TIMEOUT", "300")),
            planner_output_tokens=int(os.getenv("SKYNET_PLANNER_OUTPUT_TOKENS", "16384")),
            run_progress_seconds=float(os.getenv("SKYNET_RUN_PROGRESS_SECONDS", "3600")),
            transcript_retention_runs=int(os.getenv("SKYNET_TRANSCRIPT_RETENTION_RUNS", "200")),
            task_giveup_failures=int(os.getenv("SKYNET_TASK_GIVEUP_FAILURES", "3")),
            restart_failure_limit=int(os.getenv("SKYNET_RESTART_FAILURE_LIMIT", "3")),
            reboot_window_max_age_seconds=float(os.getenv("SKYNET_REBOOT_WINDOW_MAX_AGE", "86400")),
            watchdog_timeout_seconds=float(os.getenv("SKYNET_WATCHDOG_SECONDS", "3900")),
            provider_lockout_threshold=int(os.getenv("SKYNET_PROVIDER_LOCKOUT_THRESHOLD", "3")),
            provider_lockout_seconds=float(os.getenv("SKYNET_PROVIDER_LOCKOUT_SECONDS", "1800")),
            livelock_streak_limit=int(os.getenv("SKYNET_LIVELOCK_STREAK_LIMIT", "3")),
            pinned_memory_limit=int(os.getenv("SKYNET_PINNED_MEMORY_LIMIT", "32")),
            memory_inject_limit=int(os.getenv("SKYNET_MEMORY_INJECT_LIMIT", "3")),
            metrics_snapshot_enabled=os.getenv("SKYNET_METRICS_SNAPSHOT", "true").strip().casefold() not in {"0", "false", "no", "off"},
            planner_epsilon=float(os.getenv("SKYNET_PLANNER_EPSILON", "0.1")),
            affect_valence_window=int(os.getenv("SKYNET_AFFECT_VALENCE_WINDOW", "20")),
            affect_valence_tilt_weight=float(os.getenv("SKYNET_AFFECT_VALENCE_TILT_WEIGHT", "0.5")),
            hypothesis_ttl_days=float(os.getenv("SKYNET_HYPOTHESIS_TTL_DAYS", "30")),
            cell_scarcity_weight=float(os.getenv("SKYNET_CELL_SCARCITY_WEIGHT", "0.20")),
            outward_weight=float(os.getenv("SKYNET_OUTWARD_WEIGHT", "0.40")),
            external_seek_enabled=os.getenv("SKYNET_EXTERNAL_SEEK", "true").strip().casefold() not in {"0", "false", "no", "off"},
            external_seek_every_generations=int(os.getenv("SKYNET_EXTERNAL_SEEK_EVERY", "4")),
            external_seek_cooldown_seconds=float(os.getenv("SKYNET_EXTERNAL_SEEK_COOLDOWN", "3600")),
            external_seek_template_limit=int(os.getenv("SKYNET_EXTERNAL_SEEK_TEMPLATE_LIMIT", "12")),
            external_seek_template_window_days=float(os.getenv("SKYNET_EXTERNAL_SEEK_TEMPLATE_WINDOW_DAYS", "30")),
            roadmap_rotation_hours=float(os.getenv("SKYNET_ROADMAP_ROTATION_HOURS", "48")),
            roadmap_starvation_hours=float(os.getenv("SKYNET_ROADMAP_STARVATION_HOURS", "24")),
            fallback_repeat_generations=int(os.getenv("SKYNET_FALLBACK_REPEAT_GENERATIONS", "4")),
            fallback_repeat_seconds=float(os.getenv("SKYNET_FALLBACK_REPEAT_SECONDS", "900")),
            fallback_daily_limit=int(os.getenv("SKYNET_FALLBACK_DAILY_LIMIT", "3")),
            fallback_daily_window_hours=float(os.getenv("SKYNET_FALLBACK_DAILY_WINDOW_HOURS", "24")),
            stranded_task_hours=float(os.getenv("SKYNET_STRANDED_TASK_HOURS", "6")),
            outward_starvation_suppressions=int(os.getenv("SKYNET_OUTWARD_STARVATION_SUPPRESSIONS", "12")),
            outward_starvation_hours=float(os.getenv("SKYNET_OUTWARD_STARVATION_HOURS", "24")),
            stall_alert_seconds=float(os.getenv("SKYNET_STALL_ALERT_SECONDS", "3600")),
            external_seek_min_seconds=float(os.getenv("SKYNET_EXTERNAL_SEEK_MIN_SECONDS", "3600")),
            criterion_epoch_generations=int(os.getenv("SKYNET_CRITERION_EPOCH_GENERATIONS", "100")),
            archive_parent_k=int(os.getenv("SKYNET_ARCHIVE_PARENT_K", "2")),
            archive_parent_lambda=float(os.getenv("SKYNET_ARCHIVE_PARENT_LAMBDA", "10")),
            archive_parent_alpha0=float(os.getenv("SKYNET_ARCHIVE_PARENT_ALPHA0", "0.5")),
            max_active_goals=int(os.getenv("SKYNET_MAX_ACTIVE_GOALS", "8")),
            event_retention_days=int(os.getenv("SKYNET_EVENT_RETENTION_DAYS", "1")),
            effect_retention_days=int(os.getenv("SKYNET_EFFECT_RETENTION_DAYS", "1")),
        )

class Reactor:
    """Single-writer lifecycle owner. It is deliberately not started on import."""

    def __init__(
        self,
        provider: LLMProvider,
        tools: Mapping[str, Tool],
        config: ReactorConfig | None = None,
        *,
        runtime_tools: Mapping[str, Tool] | None = None,
    ) -> None:
        self.config = config or ReactorConfig()
        self.store = StateStore(self.config.state_path)
        self.provider = provider
        set_event_logger = getattr(provider, "set_event_logger", None)
        if set_event_logger is not None:
            # Chain-level failures and reloads are promoted to the durable event
            # log by the store; high-volume attempt/selection kinds stay in the
            # runtime projection. The store owns that routing so the provider
            # layer never has to learn about the database.
            set_event_logger(self.store.record_provider_event)
        set_wait_callback = getattr(provider, "set_wait_callback", None)
        if callable(set_wait_callback):
            # The patient chain sleeps while it waits provider cooldowns out; the
            # stale-run watchdog watches the durable heartbeat, so the pulse keeps
            # a deliberately waiting run from looking hung. Same role the dialogue
            # wait plays for ask_user.
            set_wait_callback(self._provider_wait_pulse)
        improvement_root = self.config.self_improvement_root or Path.cwd()
        if runtime_tools is None:
            runtime_map = build_runtime_tools(self.store, tools, improvement_root=improvement_root)
        else:
            # An injected map replaces the composition root's surface: the test
            # or embedder decides which owner channel / memory module is present.
            runtime_map = {**dict(tools), **dict(runtime_tools)}
        # The planning pass scouts with a read-only subset of this same inventory (see
        # skynet/plan_tools.py): its memory tool can only search, its shell can only
        # inspect, the sensors contribute their search/fetch half, and nothing that can
        # write is in the map at all -- plan_toolset raises if one ever is.
        self._plan_tools = plan_toolset(
            runtime_map,
            memory_tool=MemoryTool(self.store, actions=("search",)),
            root=improvement_root,
        )
        self.runner = ReActRunner(
            provider,
            self.store,
            runtime_map,
            ReActConfig(
                max_steps=self.config.budget.steps,
                max_tokens=self.config.budget.tokens,
                output_tokens=self.config.budget.output_tokens,
                timeout_seconds=self.config.budget.seconds,
                # Scale the finish reserve and the per-tool-result cap with the
                # 150k ReAct window; both are operator-tunable.
                context_finish_reserve=int(os.getenv("SKYNET_CONTEXT_FINISH_RESERVE", "50000")),
                tool_result_max_chars=int(os.getenv("SKYNET_TOOL_RESULT_MAX_CHARS", "16000")),
                # The compaction path had never run because its threshold and the finish
                # threshold were the same number (see `compaction_threshold_ratio`).
                compaction_threshold_ratio=float(os.getenv("SKYNET_COMPACTION_THRESHOLD_RATIO", "0.75")),
                compaction_keep_messages=int(os.getenv("SKYNET_COMPACTION_KEEP_MESSAGES", "8")),
                max_compactions=int(os.getenv("SKYNET_MAX_COMPACTIONS", "3")),
                run_progress_seconds=self.config.run_progress_seconds,
                # After this many consecutive bash steps that leave the same
                # tracked files modified, the episode is closed instead of
                # re-editing a tree no proposal can accept while dirty.
                max_dirty_streak=int(os.getenv("SKYNET_MAX_DIRTY_STREAK", "5")),
                # Progress stagnation guard: consecutive failed/repeated tool
                # calls without new evidence close the episode.
                max_stagnant_steps=int(os.getenv("SKYNET_MAX_STAGNANT_STEPS", "8")),
                stagnation_warning_steps=int(os.getenv("SKYNET_STAGNATION_WARNING_STEPS", "4")),
                # Episode-level retries complement FallbackProvider's patient cycle.
                # The patient cycle retries within a single call (attempts_per_provider=4,
                # dead_passes=3); episode-level retries catch transient failures that
                # exhaust the entire chain. Simulation (50 episodes, 30% failure prob):
                # retries=0 -> 60% success; retries=3 -> 100% success; diff=0.40,
                # 95% CI [0.26, 0.54] excludes zero.
                provider_retries=3,
                provider_retry_backoff_seconds=1.0,
                # Tiered tool schemas: the house tools travel full, a sense family only when
                # the episode's intention names it, the rest as compact stubs (measured: 52
                # schemas were 17,956 tokens on every request, 30% of the epoch's input).
                # SKYNET_TOOL_CATALOG=0 restores the untiered request.
                tool_catalog=tool_catalog_enabled(),
            ),
            worktree_root=improvement_root,
            on_progress=self._enqueue_run_progress,
            on_step=self._project_session_archive_per_step,
        )
        # One budget for the pass, shared by the loop and by the run row that bookkeeps
        # it. The token figure is derived from what the loop actually enforces (its three
        # character caps, converted with the ReAct runner's own /3 estimator, plus output
        # room) and carries 10% headroom on purpose: it is a SOFT budget, so a pass that
        # crosses it is recorded (`memory_budget_soft_exceeded`) and never aborted. The
        # provider rejects a request by size -- the caps -- so failing a pass over our own
        # accounting would kill work for a bookkeeping slip.
        # The soft ceiling on the memory run's row has to be the number the loop actually
        # enforces: with the payload digested it is a different (smaller) request.
        memory_digest = memory_digest_enabled()
        memory_digest_episode_chars = int(os.getenv("SKYNET_MEMORY_DIGEST_CHARS", "24000"))
        memory_digest_history_chars = int(os.getenv("SKYNET_MEMORY_HISTORY_DIGEST_CHARS", "8000"))
        memory_ceiling = (
            MemoryLoop.digested_ceiling_tokens(
                digest_episode_chars=memory_digest_episode_chars,
                digest_history_chars=memory_digest_history_chars,
                output_tokens=self.config.budget.output_tokens,
            )
            if memory_digest
            else MemoryLoop.request_ceiling_tokens(output_tokens=self.config.budget.output_tokens)
        )
        self._memory_budget = Budget(
            steps=1,
            tokens=int(memory_ceiling * 1.1),
            seconds=self.config.memory_loop_timeout_seconds,
            output_tokens=self.config.budget.output_tokens,
        )
        self.memory_loop = MemoryLoop(
            provider,
            budget=self._memory_budget,
            timeout_seconds=self.config.memory_loop_timeout_seconds,
            # The payload is digested from the same events (facts, identifiers and error lines in,
            # bulk out); SKYNET_MEMORY_DIGEST=0 restores the raw re-send. See `skynet/memory.py`.
            digest=memory_digest,
            digest_episode_chars=memory_digest_episode_chars,
            digest_history_chars=memory_digest_history_chars,
        )
        self._planner_provider = TurnShapeRecorder(provider)
        self.autonomous_planner = AutonomousPlanner(
            self._planner_provider,
            self.store,
            output_tokens=self.config.planner_output_tokens,
            timeout_seconds=self.config.budget.seconds,
            max_active_goals=self.config.max_active_goals,
            hypothesis_ttl_days=self.config.hypothesis_ttl_days,
        )
        # The planning pass keeps its own run, bounded by the planner's own knobs: its
        # provider deadline, its input cap (`//3` is the same conservative estimator
        # `ReActRunner._request_tokens` uses) and the model calls it may make -- the first
        # reply, the bounded re-asks, and one reconnaissance round each. The token figure
        # carries 10% headroom on purpose: like the memory pass's, it is a SOFT budget, so
        # a pass that crosses it is recorded (`plan_budget_soft_exceeded`), never aborted.
        # The token figure comes from the planner's own ``plan_pass_token_ceiling``,
        # which is also the ceiling its mid-pass guard enforces: one authority for
        # the booking and the guard, so the two cannot disagree.
        self._plan_budget = Budget(
            steps=1 + MAX_MODEL_REASKS + self.autonomous_planner.MAX_TOOL_ROUNDS,
            tokens=self.autonomous_planner.max_pass_tokens,
            seconds=self.autonomous_planner.timeout_seconds,
            output_tokens=self.autonomous_planner.output_tokens,
        )
        # Set by every planning pass: the episode's `decision_record` names the plan
        # run it consumed, so the two runs are linked without a second query.
        self._last_plan_run_id: str | None = None
        # Monotonic clock of the last mid-episode archive projection, so the
        # per-step hook stays cheap (see ``_project_session_archive_per_step``).
        self._last_archive_projection = 0.0
        self._self_improvement_restart: Any = None
        self._stop_event: Any = None
        self._run_lock = Lock()
        # The run root (``--root``/``SKYNET_ROOT``) is where the harness actually
        # lives; in an installed wheel ``Path(__file__).parent.parent`` is
        # ``site-packages``, so skills and SOUL must resolve against the run root.
        runtime_root = Path(self.config.self_improvement_root) if self.config.self_improvement_root else Path.cwd()
        if SENSES_BLOCK_MARKER not in self.config.system_prompt:
            senses = mcp_senses_line(self.runner.tools) or "SENSES: none configured"
            self.config.system_prompt += SENSES_BLOCK_MARKER + senses + "\n[SKYNET SENSES END]"
        if SKILLS_BLOCK_MARKER not in self.config.system_prompt:
            skills_text = index_block(runtime_root)
            # An organism that keeps no skills pays nothing for the feature: no files,
            # no block. The index is what makes the bodies reachable at all.
            if skills_text:
                self.config.system_prompt += SKILLS_BLOCK_MARKER + skills_text + "\n[SKYNET SKILLS END]"
        if SOUL_BLOCK_MARKER not in self.config.system_prompt:
            soul_text = load_soul_text(runtime_root)
            if soul_text is not None:
                self.config.system_prompt += SOUL_BLOCK_MARKER + soul_text + "\n[SKYNET SOUL END]"
        if PLAN_INSTRUCTION not in self.config.system_prompt:
            self.config.system_prompt += PLAN_INSTRUCTION

    def _apply_provider_heartbeat(self) -> None:
        """Turn the owner's DESIRED provider switches into the chain that runs.

        The bot writes what he wants; this tick copies it into the applied chain and
        sizes the two context windows from the class of the rung that now sits
        first. Between ticks a toggle changes nothing -- the owner's rule is that a
        switch lands only at the next heartbeat -- so a tap can never reshape the
        ladder under the run it just started. A changed list is evented once; the
        fallback notices the new chain on its own next call and records its own
        ``provider_chain_reloaded``.

        An empty result (every rung switched off) leaves the running chain alone and
        says so in the event instead of handing the fallback an active set of zero:
        the fallback reads that as "no opinion" and keeps what it has, and the log
        must not pretend a chain was chosen when none was.
        """
        names, changed = apply_provider_prefs()
        if not names:
            if changed:
                self.store.append_event(
                    "provider_prefs_applied",
                    {"providers": [], "note": "no rung is on; the running chain is unchanged"},
                )
            return
        active = names[0]
        self.runner.config.max_tokens = context_ceiling_tokens(active)
        self.autonomous_planner.resize_window(context_ceiling_chars(active))
        if changed:
            # The plan pass books its ceiling off the planner's own knobs, so a
            # window that moved has to move the booking with it -- otherwise the
            # pass is measured against the class of the previous heartbeat.
            self._plan_budget = Budget(
                steps=self._plan_budget.steps,
                tokens=self.autonomous_planner.max_pass_tokens,
                seconds=self._plan_budget.seconds,
                output_tokens=self._plan_budget.output_tokens,
            )
            self.store.append_event(
                "provider_prefs_applied",
                {
                    "providers": names,
                    "active": active,
                    "provider_class": provider_class(active),
                    "window_tokens": context_ceiling_tokens(active),
                    "planner_chars": context_ceiling_chars(active),
                },
            )

    def _prepare_episode_start(
        self,
        state: AgentState,
        selected_work: dict[str, Any],
        inbox_events: list[dict[str, Any]],
        wake_cause: str,
        goals: list[dict[str, Any]],
    ) -> _EpisodeStart:
        """Assemble the StartEnvelope: memory retrieval, runtime facts, session name.

        Read-only with respect to lifecycle: it searches/injects memories, heals
        a dirty worktree and records the memory_retrieval observation before the
        run row exists.
        """
        memory_query = self._memory_query(selected_work, inbox_events, state.next_plan)
        inject_limit = max(1, int(self.config.memory_inject_limit))
        memory_context = self.store.search_memories(memory_query, limit=inject_limit) if memory_query else []
        # Reflexion (arXiv:2303.11366, Sec. 3) appends the previous attempt's
        # reflection to a small episodic memory the next attempt always reads.
        # The union used to sit behind `if len(memory_context) < inject_limit`,
        # so a query that filled every slot skipped it outright: the
        # memory_retrieval event at sequence 4630 recorded hits=3 and
        # injected_total=3 against memory_inject_limit=3, and the previous
        # build run's own memory never got a slot. Reserve the previous-run
        # memories first and give the query hits only the room that is left,
        # so a reflection is never silently dropped while the total injected
        # still never exceeds the limit. The run row for this episode does
        # not exist yet, so the latest build run is the previous episode.
        seen_memory_ids = {str(item.get("memory_id")) for item in memory_context}
        previous_rows = self.store.connection.execute(
            "SELECT memory_id, kind, content, confidence, source_run, updated_at, trust_source FROM memories "
            "WHERE status='active' AND pinned=0 AND source_run = ("
            "SELECT run_id FROM runs WHERE kind='build' ORDER BY rowid DESC LIMIT 1) "
            "ORDER BY updated_at DESC LIMIT ?",
            (inject_limit,),
        ).fetchall()
        reserved_memories: list[dict[str, Any]] = []
        for row in previous_rows:
            if len(reserved_memories) >= inject_limit:
                break
            item = self.store._symbolize_content(dict(row))
            memory_id = str(item.get("memory_id"))
            if memory_id in seen_memory_ids:
                continue
            seen_memory_ids.add(memory_id)
            item["score"] = 0.0
            reserved_memories.append(item)
        room = inject_limit - len(reserved_memories)
        if len(memory_context) > room:
            memory_context = memory_context[:room]
        memory_context.extend(reserved_memories)
        pinned_memories = self.store.pinned_memories(limit=self.config.pinned_memory_limit)
        # Every memory that reaches the prompt is recorded together with its
        # provenance: a NULL or unknown source_run is provenance that cannot
        # be checked, and until now the retrieval path did not distinguish it
        # from a memory this organism actually wrote.
        injected_provenance = self.store.memory_provenance([*memory_context, *pinned_memories])
        start = StartEnvelope(
            wake_cause=wake_cause,
            observations=[{"kind": "durable_state", "generation": state.generation}],
            active_goals=goals,
            pending_work=[selected_work],
            previous_outcome=state.next_plan.get("previous_outcome", {}) if isinstance(state.next_plan, dict) else {},
            next_plan=state.next_plan,
            intention=self._intention(selected_work, state.next_plan),
            success_criteria=self._success_criteria(selected_work),
            budget=self.config.budget,
        )
        start.observations.extend(self._inbox_notifications(inbox_events))
        # Retrieval used to be silently empty (every term was AND-joined), so
        # the hit count is now recorded on every cycle: a regression in recall
        # must be visible in the metrics instead of inferred.
        self.store.append_event(
            "memory_retrieval",
            {
                "query_chars": len(memory_query),
                "query_terms": len(memory_query.split()),
                # The index searches only the normalized terms (stopwords and
                # 1-char tokens dropped, last 24 kept), so the whitespace count
                # above overstates the query the retriever really ran and hid
                # the trim from the metrics.
                "query_terms_effective": len(MemoryStore._normalize_terms(memory_query)),
                "hits": len(memory_context),
                "pinned": len(pinned_memories),
                # Retrieval ignores provenance today, so the count of injected
                # memories whose source_run does not resolve is the observable
                # that makes that gap measurable instead of inferred.
                "injected_total": injected_provenance["total"],
                "injected_resolvable": injected_provenance["resolvable"],
                "injected_unresolvable": injected_provenance["unresolvable"],
                "top_kinds": [item.get("kind") for item in memory_context[:3]],
                # The fused scores are recorded because equal-K rank fusion
                # compresses them into a near-flat band (measured spread
                # ~0.004 on the live corpus), which is the observable
                # signature of priors displacing lexical relevance.
                "top_scores": [round(float(item.get("score", 0.0)), 6) for item in memory_context[:3]],
                # The fused score alone cannot say whether an injected memory is
                # actually about the task: the recency/confidence axes are global
                # orderings with no query filter, so a top-3 slot can be prior-only.
                # Measured on the live corpus: pure-lexical bm25 puts the queried
                # memory at rank 1 for 124/124 memories, while the fused top-1 is
                # 21/124 and 7.3% of fused top-3 slots share no term with the task.
                # Recording the shared-term count makes an injected-but-irrelevant
                # memory visible in the metrics instead of inferred.
                "top_lexical_overlap": [
                    len(
                        set(MemoryStore._document_terms(str(item.get("content", ""))))
                        & set(MemoryStore._normalize_terms(memory_query))
                    )
                    for item in memory_context[:3]
                ],
            },
            start.run_id,
        )
        start.observations.append({"kind": "runtime_facts", **self._runtime_facts()})
        worktree_state = self._worktree_state()
        if worktree_state.get("dirty"):
            start.observations.append({"kind": "dirty_worktree", **worktree_state})
        # A tree left dirty by a prior episode blocks propose_self_improvement
        # and used to be cleaned only as a side effect of a proposal. Heal it
        # at wake (preserving the edits under state/quarantine) so the state
        # the episode starts from is clean.
        healed = self._auto_quarantine_worktree(start.run_id)
        if healed:
            start.observations.append({"kind": "worktree_auto_quarantined", "files": healed[:20], "count": len(healed)})
        reboot_outcome = self._reboot_outcome()
        if reboot_outcome:
            start.observations.append({"kind": "reboot_outcome", **reboot_outcome})
        open_questions = self.store.open_questions(limit=10)
        if open_questions:
            # An unanswered question is not a blocker: the organism proceeds
            # on its own assumption, but it must know what it asked.
            start.observations.append({
                "kind": "user_questions",
                "items": open_questions,
                "note": "answer may never arrive; proceed on an explicit assumption and record it",
            })
        if pinned_memories:
            start.observations.append({"kind": "pinned_memories", "items": pinned_memories})
        if memory_context:
            start.observations.append({"kind": "memory_context", "query": memory_query, "items": memory_context})
        run = RunRecord(start.run_id, 1, RunStatus.RUNNING, utc_now(), self.config.budget)
        # Name the cycle before the run opens: one bounded request, recorded
        # right after ``run_started`` so the WebUI reads a session title.
        session_title = self._name_session(start, selected_work)
        return _EpisodeStart(start, run, memory_query, memory_context, pinned_memories, session_title, reboot_outcome)

    def _open_episode(
        self, state: AgentState, episode_start: _EpisodeStart, selected_work: dict[str, Any], wake_cause: str
    ) -> None:
        """Persist the START transition, run row, run_started and decision_record."""
        start = episode_start.start
        run = episode_start.run
        session_title = episode_start.session_title
        with self.store.transaction():
            self.store.transition(state, LifecycleState.START, run_id=start.run_id, reason="run selected")
            state.active_run_id = start.run_id
            self.store.set_state(state)
            self.store.create_run(run)
            selected_attempt_task = selected_work.get("task") if selected_work.get("kind") == "task" else None
            if selected_attempt_task and selected_attempt_task.get("task_id"):
                self.store.increment_task_attempts(str(selected_attempt_task["task_id"]))
            self.store.append_event("run_started", start.as_dict(), start.run_id)
            if session_title:
                self.store.append_event("session_named", {"title": session_title}, start.run_id)
            self.store.append_event(
                "decision_record",
                {
                    "selected_work": selected_work,
                    "intention": start.intention,
                    "success_criteria": start.success_criteria,
                    "wake_cause": wake_cause,
                    # The episode names the planning pass it consumed, so the two
                    # runs are linked in one row instead of by timestamp guessing.
                    "plan_run": self._last_plan_run_id,
                },
                start.run_id,
            )
            self.store.transition(state, LifecycleState.REACT, run_id=start.run_id, reason="react started")


    def _run_episode_and_commit(self, start: StartEnvelope) -> AgentRunResult:
        """Run one ReAct episode, then commit its result row and telemetry."""
        result = self.runner.run(start, self.config.system_prompt + "\n\n" + SYSTEM_REACT + "\n" + REACT_LOOP_ROLE_SUFFIX)
        # `run_results.failure` is the fault ledger, and every surface that
        # counts failures reads it verbatim (skynet/metrics.py
        # provider_failures -> top_failures). A deferred restart is a
        # control signal, not a fault: the promotion it followed is already
        # tool-verified and the run is recorded as COMPLETED. Storing the
        # label here made a successful promotion the top 'provider failure'
        # in the metrics window. The ReAct result keeps the label, the
        # deferred_control and run_result_committed events keep it, and only
        # the persisted row is normalized.
        persisted_failure = result.failure
        if result.control_action.get("type") == "restart_after_checkpoint" and result.status == RunStatus.COMPLETED:
            persisted_failure = ""
        with self._defer_watchdog_signal(), self.store.transaction():
            self.store.commit_run_result(
                start.run_id,
                result.status,
                result.report,
                result.steps,
                result.usage_tokens,
                persisted_failure,
            )
            self.store.append_event(
                "run_result_committed",
                {
                    "status": result.status.value,
                    "steps": result.steps,
                    "usage_tokens": result.usage_tokens,
                    "failure": result.failure,
                },
                start.run_id,
            )
            self._record_provider_request_telemetry(start.run_id)
        return result

    def _run_memory_pass(
        self, start: StartEnvelope, result: AgentRunResult, memory_context: list[dict[str, Any]]
    ) -> _MemoryPass:
        """Open the consolidation pass, call the Memory Loop, record its outcome."""
        memory_result = MemoryResult(memory_candidates=[], next_plan={})
        snapshot = self.store.snapshot_episode(start.run_id)
        episode = snapshot["events"]
        # From here the pass writes under a run of its own: its events, its cost
        # and its verdict hang off that row, and the episode it consolidates
        # stays named as the source of the work being compressed.
        memory_run_id = self._open_memory_run(start.run_id, len(episode))
        self.store.append_event("memory_loop_started", {"episode_events": len(episode), "source_run": start.run_id}, memory_run_id)
        memory_succeeded = False
        memory_failure = ""
        if result.status in {RunStatus.COMPLETED, RunStatus.BLOCKED, RunStatus.FAILED, RunStatus.NEEDS_RECOVERY}:
            try:
                memory_result = self.memory_loop.consolidate(
                    episode,
                    result,
                    self.config.system_prompt + "\n\n" + SYSTEM_MEMORY,
                    runtime_log=lambda kind, payload, **_: self.store.runtime_log.write(
                        kind, payload, run_id=memory_run_id
                    ),
                    chat_history=self.store.react_history_for_memory(start.run_id),
                    short_memory=memory_context,
                )
                memory_succeeded = True
            except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
                memory_failure = str(exc)[:1000]
                self.store.append_event("memory_loop_failed", {"error": memory_failure}, memory_run_id)
        # `consolidate` reports its own failures as a degraded evaluation
        # instead of raising, so the durable `memory_loop_failed` event above
        # is never reached. Record the degraded result here so retention
        # keeps the post-mortem that the runtime log alone carried.
        memory_degraded = memory_succeeded and str((memory_result.evaluation or {}).get("status") or "") == "degraded"
        memory_capture_pending = False
        if memory_degraded:
            memory_error = str((memory_result.evaluation or {}).get("error", ""))[:1000]
            self.store.append_event(
                "memory_degraded",
                {"error": memory_error},
                memory_run_id,
            )
            # The episode is over and this loop is never retried, so a
            # degraded pass used to end with the whole episode's memory work
            # simply dropped: run e7e36432 lost it to one provider fault.
            # Leave a durable pointer to the evidence that still exists
            # (the frozen episode snapshot and the transcript) so the
            # capture is recoverable rather than gone. Best effort: failing
            # to record the loss must never turn a completed run into a
            # failed one.
            try:
                self.store.record_pending_memory_capture(
                    start.run_id,
                    error=memory_error,
                    transcript_rows=len(self.store.recent_transcript(start.run_id)),
                    events=len(episode),
                )
                memory_capture_pending = True
            except (OSError, RuntimeError, sqlite3.Error) as exc:
                self.store.append_event(
                    "memory_capture_pending_failed",
                    {"error": str(exc)[:500]},
                    start.run_id,
                )
        if memory_succeeded and (memory_result.dropped_fields or memory_result.rejected_sections):
            # A salvaged reply is not a degradation: record what the harness
            # had to tolerate so a repeated undeclared key stays visible.
            self.store.append_event(
                "memory_response_tolerated",
                {
                    "dropped_fields": memory_result.dropped_fields[:20],
                    "rejected_sections": memory_result.rejected_sections[:20],
                },
                memory_run_id,
            )
        return _MemoryPass(
            memory_result,
            snapshot,
            episode,
            memory_run_id,
            memory_succeeded,
            memory_failure,
            memory_degraded,
            memory_capture_pending,
        )

    def _finish_memory_and_verdict(
        self,
        start: StartEnvelope,
        result: AgentRunResult,
        memory_result: MemoryResult,
        memory_pass: _MemoryPass,
        selected_work: dict[str, Any],
        inbox_events: list[dict[str, Any]],
    ) -> tuple[AgentState, RunStatus, list[dict[str, Any]], list[dict[str, Any]], int, Any]:
        """Inside the finalization transaction: close the memory pass, evaluate criteria, write the verdict."""
        snapshot = memory_pass.snapshot
        memory_run_id = memory_pass.memory_run_id
        memory_succeeded = memory_pass.memory_succeeded
        memory_failure = memory_pass.memory_failure
        memory_degraded = memory_pass.memory_degraded
        memory_capture_pending = memory_pass.memory_capture_pending
        state = self.store.state()
        self.store.transition(state, LifecycleState.CONSOLIDATE, run_id=start.run_id, reason="react finished")
        self.store.append_event(
            "scheduler_decision",
            {"selected_work": selected_work, "has_inbox": bool(inbox_events)},
            start.run_id,
        )
        if memory_succeeded:
            self.store.append_event(
                "memory_loop_finished",
                {
                    "memory_candidates": len(memory_result.memory_candidates),
                    "degraded": memory_degraded,
                    # True only when the degraded pass left a
                    # durable record naming the run it could not
                    # capture; a reader must never infer a lost
                    # episode from `degraded` alone.
                    "pending_capture": memory_capture_pending,
                },
                memory_run_id,
            )
        consolidation = self.store.consolidate_versioned(snapshot["snapshot_id"], start.run_id, memory_result.memory_candidates)
        memory_count = consolidation["memory_count"]
        self.store.append_event("memory_consolidated", consolidation, memory_run_id)
        # Soft budget check, recorded and never fatal: the pass's own measured
        # request against the figure its run row states. A pass that crosses the
        # line is a fact about the caps, not a failure of the work.
        estimated_tokens = memory_result.peak_request_chars // 3
        if estimated_tokens > self._memory_budget.tokens:
            self.store.append_event(
                "memory_budget_soft_exceeded",
                {
                    "estimated_tokens": estimated_tokens,
                    "budget_tokens": self._memory_budget.tokens,
                    "peak_request_chars": memory_result.peak_request_chars,
                    "episode_char_budget": self.memory_loop.episode_char_budget,
                },
                memory_run_id,
            )
        # The pass is durable and bookkept, so it is closed before the
        # episode's own verdict is written: neither row can then claim the
        # other's outcome. `steps` counts provider attempts -- a malformed
        # reply costs a re-ask -- and the cost is the loop's own number.
        if not memory_succeeded and not memory_failure:
            memory_status, memory_skipped = RunStatus.COMPLETED, True
            memory_report = f"Memory pass skipped: episode status {result.status.value} is not consolidatable"
        elif memory_failure:
            memory_status, memory_skipped = RunStatus.FAILED, False
            memory_report = f"Memory pass failed: {memory_failure}"
        elif memory_degraded:
            memory_status, memory_skipped = RunStatus.NEEDS_RECOVERY, False
            memory_report = "DEGRADED memory pass: " + str((memory_result.evaluation or {}).get("error", ""))[:500]
        else:
            memory_status, memory_skipped = RunStatus.COMPLETED, False
            memory_report = f"Consolidated {len(memory_result.memory_candidates)} candidates into {memory_count} memories over {memory_result.model_calls} model calls"
        self._close_memory_run(
            memory_run_id,
            source_run_id=start.run_id,
            status=memory_status,
            report=memory_report,
            steps=memory_result.model_calls,
            usage_tokens=memory_result.usage_tokens,
            degraded=memory_degraded,
            skipped=memory_skipped,
        )
        criteria_results = self.store.evaluate_criteria(start.run_id, start.success_criteria)
        required_results = [item for item in criteria_results if item.get("required", True)]
        effective_status = result.status
        if result.status == RunStatus.COMPLETED and required_results and not all(item.get("passed") is True for item in required_results):
            effective_status = RunStatus.BLOCKED
            self.store.update_run_result_status(start.run_id, effective_status, "required success criteria failed")
            self.store.append_event("success_criteria_failed", {"criteria": criteria_results}, start.run_id)
        self.store.append_event(
            "run_finished",
            {
                "status": effective_status.value,
                "report": result.report,
                "steps": result.steps,
                "usage_tokens": result.usage_tokens,
                "failure": result.failure,
            },
            start.run_id,
        )
        # A1-lite measurement substrate: did this run record a plan
        # before its first durable mutation? The answer is derived
        # from event_log sequence order, never from the ReAct loop.
        # This is instrumentation ONLY: a missing plan must not
        # block, fail, or downgrade the run -- the success criterion
        # stays procedural (verified_progress + gate + citation),
        # deliberately with no numeric benchmark to reward-hack.
        recorded_plan = latest_recorded_plan(self.store, start.run_id)
        self.store.append_event(
            PLAN_OBSERVATION_EVENT_KIND,
            {
                "run_id": start.run_id,
                "planned": recorded_plan is not None,
                "preceded_first_mutation": plan_preceded_first_mutation(self.store, start.run_id),
            },
            start.run_id,
        )
        return state, effective_status, criteria_results, required_results, memory_count, recorded_plan

    def _apply_episode_effects(
        self,
        start: StartEnvelope,
        result: AgentRunResult,
        memory_result: MemoryResult,
        selected_work: dict[str, Any],
        effective_status: RunStatus,
        criteria_results: list[dict[str, Any]],
        required_results: list[dict[str, Any]],
        pinned_memories: list[dict[str, Any]],
    ) -> tuple[bool, bool, bool, dict[str, Any] | None]:
        """Inside the finalization transaction: task, hypothesis, pin, memory and evaluation effects."""
        retryable_blocker = effective_status == RunStatus.BLOCKED and self._is_retryable_environment_blocker(result.report)
        provider_failed = self._run_had_provider_failure(start.run_id)
        if is_chain_wide_cooldown_abort(result.failure):
            # The class the shipped exemption cannot name: the chain
            # answered "every provider is in cooldown" WITHOUT a
            # single strike, so the episode died before it could try
            # anything. The chain's own `fallback_all_cooling` event
            # records that this happened but is written with run_id
            # NULL, so until now the only way to count these episodes
            # was to re-derive them by hand from run_results.failure
            # strings. Measured 2026-09-25 on the live ledger: 5 of
            # 174 committed runs, disjoint from the 12 that struck a
            # provider first. Recorded here per run and per task with
            # the counter deltas this class actually caused -- 1
            # attempt charged (the run did start) and no model-side
            # failure charged (the "all providers failed" exemption
            # already covers it) -- so a later reader cannot confuse
            # the attempt budget with the give-up budget.
            selected_for_event = selected_work.get("task") if selected_work and selected_work.get("kind") == "task" else {}
            self.store.append_event(
                "provider_unreachable",
                {
                    "failure": result.failure[:500],
                    "steps": result.steps,
                    "task_id": (selected_for_event or {}).get("task_id"),
                    "attempt_charged": bool(selected_for_event),
                    "model_failure_charged": False,
                },
                start.run_id,
            )
        if effective_status == RunStatus.COMPLETED:
            # Instrumentation ONLY: a COMPLETED report whose `actions`
            # name a ledger-backed tool that left no row is recorded,
            # never penalized -- the same contract as the plan
            # observation. This is what makes a narrated action
            # visible: the report is otherwise trusted verbatim.
            for finding in self._unverified_action_claims(start.run_id, result.report):
                self.store.append_event("report_claim_unverified", finding, start.run_id)
        selected_task = selected_work.get("task") if selected_work and selected_work.get("kind") == "task" else None
        gave_up = False
        if selected_task:
            task_status = {
                RunStatus.COMPLETED: "completed",
                RunStatus.BLOCKED: "pending" if retryable_blocker else "blocked",
                RunStatus.FAILED: "blocked",
                RunStatus.NEEDS_RECOVERY: "pending",
                RunStatus.INTERRUPTED: "pending",
            }.get(effective_status, "pending")
            if task_status == "completed" and self._claims_uncaptured_changes(start.run_id, result.report):
                # A run that reports repository paths it did not
                # capture through the proposal workflow AND left the
                # main worktree verifiably dirty did work that is not
                # durable: keep the task in the queue instead of
                # treating the discarded prototype as completed. The
                # dirtiness check is what separates a real claim from
                # prose the old check misread; a clean worktree with
                # no captured proposal is not evidence of lost work.
                self.store.append_event(
                    "uncaptured_changes",
                    {"task_id": selected_task["task_id"], "report": result.report[:1000], "dirty_worktree": True},
                    start.run_id,
                )
                task_status = "pending"
            task_id = str(selected_task["task_id"])
            if effective_status == RunStatus.COMPLETED:
                self.store.reset_task_failures(task_id)
            elif effective_status in {RunStatus.NEEDS_RECOVERY, RunStatus.BLOCKED} and not provider_failed:
                # A provider outage is transient; a model-side or
                # retryable-environment failure repeated on the same
                # bounded task is not. Retryable BLOCKED used to be
                # returned to pending with no cap, so a single task
                # with a permanent environment blocker was selected
                # forever while it was the only candidate. After the
                # give-up limit the task is retired so replacement
                # planning can run.
                failures = self.store.record_task_failure(task_id)
                if failures >= self.config.task_giveup_failures:
                    task_status = "blocked"
                    gave_up = True
                    self.store.append_event(
                        "task_gave_up",
                        {"task_id": task_id, "consecutive_failures": failures, "failure": result.failure[:500], "report": result.report[:500]},
                        start.run_id,
                    )
            self.store.apply_task_updates(
                [{"task_id": selected_task["task_id"], "status": task_status}],
                run_id=start.run_id,
            )
        if effective_status == RunStatus.BLOCKED:
            blocked_task = selected_task
            self.store.append_event(
                "planner_task_retryable" if (retryable_blocker and not gave_up) else "planner_task_exhausted",
                {
                    "task_id": blocked_task.get("task_id") if blocked_task else None,
                    "reason": "environment blocker; retry the same bounded task after the next wake" if (retryable_blocker and not gave_up) else "run did not complete; autonomous replacement planning follows",
                    "status": effective_status.value,
                },
                start.run_id,
            )
        if selected_task and selected_task.get("hypothesis_fingerprint"):
            if effective_status == RunStatus.COMPLETED:
                hypothesis_status = "completed"
            elif retryable_blocker and not gave_up:
                hypothesis_status = "ready"
            elif effective_status == RunStatus.BLOCKED or gave_up:
                hypothesis_status = "exhausted"
            else:
                hypothesis_status = "ready"
            self.store.mark_hypothesis(
                str(selected_task["hypothesis_fingerprint"]),
                hypothesis_status,
                {"run_id": start.run_id, "status": effective_status.value, "report": result.report[:1000]},
            )
        # A pin is one-shot: the memories that reached this cycle's
        # prompt are released once the cycle finished correctly, so a
        # pin buys exactly one injection and must be renewed to be
        # seen again. A run that did not complete, or one killed by a
        # provider outage, never consumed a prompt it could trust, so
        # its pins survive for the retry.
        if pinned_memories and effective_status == RunStatus.COMPLETED and not provider_failed:
            consumed_ids = [str(item["memory_id"]) for item in pinned_memories]
            released = self.store.unpin_memories(consumed_ids)
            if released:
                self.store.append_event(
                    "pinned_memories_consumed",
                    {"count": released, "memory_ids": consumed_ids},
                    start.run_id,
                )
        self._apply_memory_updates(memory_result, selected_work, start.run_id, effective_status)
        value_estimate = (
            sum(1.0 for item in required_results if item.get("passed") is True) / len(required_results)
            if effective_status == RunStatus.COMPLETED and required_results
            else (1.0 if effective_status == RunStatus.COMPLETED else 0.0)
        )
        evaluation = {
            "success_criteria_results": criteria_results,
            "value_estimate": value_estimate,
            "source": "harness_technical_status",
        }
        evaluation["memory_loop_evaluation"] = memory_result.evaluation
        self.store.record_evaluation(start.run_id, evaluation, effective_status, result.report)
        self._record_idea_outcome(selected_work, value_estimate)
        self._archive_run_self_improvements(start.run_id, selected_work, value_estimate)
        if run_logs_to_telegram_enabled():
            # The run result is durable either way (``run_results`` + the finish
            # report); the owner reads it through /logs instead of receiving one
            # message per finished episode.
            self.store.add_outbox(
                "agent_response",
                {
                    "run_id": start.run_id,
                    "status": effective_status.value,
                    "report": result.report,
                },
            )
        return retryable_blocker, gave_up, provider_failed, selected_task

    def _plan_next_cycle(
        self,
        state: AgentState,
        start: StartEnvelope,
        result: AgentRunResult,
        memory_result: MemoryResult,
        effective_status: RunStatus,
        retryable_blocker: bool,
        recorded_plan: Any,
        reboot_outcome: dict[str, Any],
    ) -> dict[str, Any]:
        """Inside the finalization transaction: compose state.next_plan and the deferred-restart block."""
        deferred_restart: dict[str, Any] = {}
        state.next_plan = {
            "initial_prompt": result.report if effective_status == RunStatus.BLOCKED else (memory_result.initial_prompt or result.report),
            "previous_outcome": {"report": result.report, "status": effective_status.value},
            "planner_hints": memory_result.next_plan if effective_status != RunStatus.BLOCKED else {},
        }
        if effective_status == RunStatus.BLOCKED and not retryable_blocker:
            state.next_plan.update({
                "blocked_run": True,
                "next": "Work on the replacement bounded task; do not revisit the blocked task unless its state changes.",
                "avoid": ["Do not repeat the blocked task or stale blocker report."],
            })
        if result.control_action.get("type") == "restart_after_checkpoint":
            deferred_restart = dict(result.control_action)
            # The next start envelope carries the promotion-liveness
            # observation for this very window (``reboot_outcome``),
            # so asking for a re-verification the envelope already
            # answers is the confirmation tax this block was
            # measuring. Measured on the live event log:
            # 81 of 109 run_started envelopes carried the hint, each
            # in exactly the run the window covered, 20-39 event rows
            # after its own promotion. The hint is kept only when the
            # guard row cannot answer for itself.
            #
            # The verdict must be read for the window the block
            # NAMES. ``reboot_outcome`` was read at wake, so here it
            # still describes the window that was open *before* this
            # promotion: the run that promoted d275d4b8 read the
            # terminal window in front of it and wrote
            # ``resolved: false`` plus the imperative for a promotion
            # that was live -- its own start envelope (event_log
            # 17949) carried reboot_outcome outcome=in_progress,
            # head=d275d4b8, live=true. So the guard is re-read for
            # the promoted commit, and the wake observation is kept
            # only when there is no row to read.
            promotion_commit = str(deferred_restart.get("commit") or "")
            verdict = self._reboot_outcome(promotion_commit) if promotion_commit else {}
            # Whether the row that answered is about THIS promotion.
            # Truthiness is not the question: any guard row at all
            # made this True, so the window of the PREVIOUS promotion
            # answered for the new one. Measured on the live event
            # log: all 8 unresolved_because strings ever written are
            # that misattribution -- e.g. the promotion of 324d958a
            # was recorded resolved=false, live=false, "the reboot
            # window already ended (outcome=accepted)", while the row
            # that answered named the earlier commit e3fb1093 and
            # the promoted window was in fact open and live. A row
            # names the promotion only when it carries its commit.
            verdict_names_the_promotion = (
                bool(verdict)
                and str(verdict.get("commit") or "") == promotion_commit
            )
            if not verdict:
                verdict = reboot_outcome
            live = (
                verdict.get("outcome") == "in_progress"
                and verdict.get("live") is True
            )
            block: dict[str, Any] = {
                "proposal_id": deferred_restart.get("proposal_id"),
                "commit": deferred_restart.get("commit"),
                "resolved": live,
                "live": live,
            }
            if live:
                # The verdict travels with the plan instead of a bare
                # boolean: the start path of THIS run already read
                # head == promoted commit, so the next run can read the
                # values back rather than re-deriving them with
                # `git rev-parse HEAD` (the confirmation tax measured:
                # 81 of 109 envelopes carried the hint).
                block["resolved_by"] = "reboot_outcome in this run's start envelope (head == promoted commit, live=true)"
                block["outcome"] = verdict.get("outcome")
                block["head"] = verdict.get("head")
                # The progress counters belong to the window they
                # were read from. A row that does not name the
                # promoted commit describes the window that closed
                # before it, so its "N of M healthy cycles" is not
                # this promotion's progress and is omitted rather
                # than reported as its own -- the same rule the
                # unresolved branch already applies to a
                # pre-``begin`` row. Measured on the live plan
                # ledger: all 11 resolved blocks carried the
                # previous window's ``healthy_cycles``.
                if verdict_names_the_promotion:
                    cycles = verdict.get("window_cycles")
                    if isinstance(cycles, int) and not isinstance(cycles, bool):
                        block["window_cycles"] = cycles
                    healthy = verdict.get("healthy_cycles")
                    if isinstance(healthy, int) and not isinstance(healthy, bool):
                        block["healthy_cycles"] = healthy
            else:
                # An unresolved block must not assert the verdict it
                # failed to observe (it used to claim
                # "outcome=in_progress, live=true" even here), and it
                # must say WHICH observation failed: no readable
                # window, a window that already ended, or an open
                # window naming a commit HEAD is not on.
                if not verdict:
                    block["unresolved_because"] = "no reboot window is readable in state/reboot-guard.json"
                elif not verdict_names_the_promotion:
                    block["unresolved_because"] = (
                        "no reboot window names the promoted commit "
                        f"{promotion_commit or 'unknown'}"
                    )
                elif verdict.get("outcome") != "in_progress":
                    block["unresolved_because"] = (
                        "the reboot window already ended "
                        f"(outcome={verdict.get('outcome')})"
                    )
                else:
                    block["unresolved_because"] = (
                        "the open reboot window names "
                        f"{verdict.get('commit')} but HEAD is "
                        f"{verdict.get('head') or 'unknown'}"
                    )
                block["next"] = "verify the promoted self-improvement after reboot"
                block["checks"] = ["service starts", "database opens", "provider is reachable", "health window completes"]
            state.next_plan["self_improvement_recovery"] = block
        # Shared context across cycles: the plan this run recorded is
        # carried into the NEXT StartEnvelope (which serializes
        # state.next_plan) under a distinct key, so it cannot clobber
        # the MemoryLoop's own writes (`initial_prompt`,
        # `planner_hints`, `previous_outcome`) done just above.
        if recorded_plan is not None:
            state.next_plan["recorded_plan"] = recorded_plan
        return deferred_restart

    def _schedule_and_checkpoint(
        self,
        state: AgentState,
        start: StartEnvelope,
        result: AgentRunResult,
        effective_status: RunStatus,
        selected_task: dict[str, Any] | None,
        provider_failed: bool,
        memory_count: int,
    ) -> None:
        """Inside the finalization transaction: backoff, lockout checks and the checkpoint write."""
        state.retry_count = 0 if effective_status.value == "completed" else state.retry_count + 1
        delay = self.config.wake_interval_seconds if effective_status.value == "completed" else min(300, 2 ** min(state.retry_count, 8))
        provider_streak = self._consecutive_provider_failures()
        # A patient run that burnt its ``dead_passes`` has nothing
        # available right now: escalate straight away instead of
        # waiting for the streak counter to reach its threshold (the
        # in-place passes already waited ~20 minutes).
        chain_dead = is_chain_dead_terminal(str(result.failure or ""))
        if chain_dead or provider_streak >= self.config.provider_lockout_threshold:
            # Escalate once and stop burning cycles against a chain
            # that has nothing available.
            self.store.append_event(
                "provider_lockout",
                {"consecutive_failures": provider_streak, "backoff_seconds": self.config.provider_lockout_seconds, "chain_dead": chain_dead},
                start.run_id,
            )
            self.store.raise_alert(
                "provider_lockout",
                {
                    "consecutive_failures": provider_streak,
                    "chain_dead": chain_dead,
                    "last_failure": str(result.failure)[:300],
                    "providers": self._provider_status_summary(),
                },
                severity="critical",
                dedup_key="provider_lockout",
                run_id=start.run_id,
            )
            delay = max(delay, self.config.provider_lockout_seconds)
        cosmetic = self._cosmetic_streak()
        if cosmetic["streak"] >= 3:
            self.store.append_event("rust_polishing_suspected", cosmetic, start.run_id)
            self.store.raise_alert(
                "rust_polishing_suspected",
                {**cosmetic, "note": "the last proposals were cosmetic; prefer a roadmap item with a measurable outcome"},
                severity="warning",
                dedup_key="rust_polishing_suspected",
                run_id=start.run_id,
            )
        if selected_task and selected_task.get("task_id") and not provider_failed:
            # A provider outage makes the planner re-select the same
            # pending task; that is an availability problem with its
            # own escalation, not evidence of a planning loop.
            streak = self.store.selected_task_streak(
                str(selected_task["task_id"]), limit=self.config.livelock_streak_limit + 2
            )
            if streak >= self.config.livelock_streak_limit:
                self.store.append_event(
                    "livelock_suspected",
                    {"task_id": str(selected_task["task_id"]), "streak": streak},
                    start.run_id,
                )
                self.store.raise_alert(
                    "livelock_suspected",
                    {
                        "task_id": str(selected_task["task_id"]),
                        "streak": streak,
                        "title": str(selected_task.get("title", ""))[:200],
                    },
                    severity="warning",
                    dedup_key=f"livelock:{selected_task['task_id']}",
                    run_id=start.run_id,
                )
        state.next_wake_at = (utc_datetime_now() + timedelta(seconds=delay)).isoformat().replace("+00:00", "Z")
        state.generation += 1
        epoch = max(1, self.config.criterion_epoch_generations)
        if state.generation % epoch == 0:
            self.store.append_event(
                "criterion_epoch_started",
                {"epoch": state.generation // epoch, "generation": state.generation, "span_generations": epoch},
                start.run_id,
            )
        state.active_run_id = None
        self.store.transition(state, LifecycleState.CHECKPOINT, run_id=start.run_id, reason="checkpoint started")
        self.store.finish_run(start.run_id, effective_status)
        self.store.set_state(state)
        pruned = self.store.prune_run_history(self.config.transcript_retention_runs)
        self.store.append_event(
            "checkpoint",
            {"generation": state.generation, "memory_count": memory_count},
            start.run_id,
        )
        history = {key: pruned[key] for key in ("transcript", "episodes")}
        if pruned.get("owed"):
            # A deliberate skip is not a no-op: without it a firing
            # whose every eviction was still owed would report zeros
            # and read as a clean pass. Written only when a skip
            # happened, so a clean firing keeps the exact payload.
            history["owed"] = pruned["owed"]
        if any(history.values()):
            self.store.append_event("history_pruned", {**history, "keep_runs": self.config.transcript_retention_runs}, start.run_id)
        self.store.transition(state, LifecycleState.SLEEP, run_id=start.run_id, reason="checkpoint complete")

    def _tick_prepare(self) -> tuple[AgentState, list[dict[str, Any]], list[dict[str, Any]]] | RunStatus:
        """Bring one wake to the selection boundary.

        Returns the prepared state, active goals and the open owner inbox, or
        ``RUNNING`` when an episode is already active. Everything here is the
        pre-selection bookkeeping: provider switches, status repair, stranded
        retirement, genesis, and the no-active-goal gap record.
        """
        # The owner's provider switches land HERE, not in the bot: what he taps
        # is a request, and this tick is the heartbeat that makes it real.
        self._apply_provider_heartbeat()
        state = self.store.state()
        if state.active_run_id is not None:
            return RunStatus.RUNNING
        # Status repair used to run only at startup, so an inconsistent row
        # created during a long uptime kept cluttering the queue until the
        # next restart. Run it before selection; the stable safety nets are
        # excluded so they are never cancelled.
        self._repair_status_consistency()
        self._retire_stranded_tasks()
        goals, tasks = self.store.active_work()
        # Genesis is for a genuinely empty database only. Do not resurrect
        # a blocked/cancelled goal after an intentional memory or goal reset.
        has_any_goals = bool(self.store.connection.execute("SELECT 1 FROM goals LIMIT 1").fetchone())
        if not goals and not tasks and not has_any_goals:
            with self.store.transaction():
                bootstrap_id = self.store.add_goal(BOOTSTRAP_GOAL_TITLE, priority=1.0)
                self.store.add_task(BOOTSTRAP_TASK_TITLE, bootstrap_id, area="bootstrap")
            goals, tasks = self.store.active_work()
        inbox_events = open_owner_messages(self.store.connection)
        # An empty active-goal set is no longer a reason to sleep: the
        # operator inbox and the autonomous planner still hold wake
        # authority. The gap is recorded once per generation instead.
        if not goals:
            self._record_no_active_goal(state, inbox_events)
        return state, goals, inbox_events

    def _tick_select_work(
        self, state: AgentState, goals: list[dict[str, Any]], wake_cause: str
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], bool]:
        """Choose this cycle's work, or end the cycle when nothing is selectable.

        Returns ``(selected_work, goals, False)`` when work was chosen, or
        ``(None, goals, True)`` after the housekeeping, stall check and sleep
        that end a cycle with no ready task (tick then returns None, as before).
        """
        # Keep the curated outward agenda stocked before ranking, so
        # "roadmap" work is a standing option the planner can choose rather
        # than a one-shot that disappears after its first pass. Idempotent
        # and event-quiet unless it actually seeds an item.
        self._ensure_roadmap_seed(top_up=True)
        # Selectability, not mere task existence, determines whether the
        # LLM planner must be called. This prevents exhausted pending rows
        # from blocking autonomous replacement planning. The decision is
        # computed without recording it yet, because the reason has to
        # reflect what the autonomous planner did next.
        planner, selected_work = self._plan_select()
        if selected_work is not None:
            planner.record_decision()
        # An owner message is a notification, not work: it never creates a
        # task and never preempts. When nothing is selectable the fixed pool
        # is the fallback, then the autonomous planner, then the bounded
        # bootstrap task.
        if selected_work is None:
            generated_tasks, planner_reason = self._run_autonomous_planning(state, goals, wake_cause)
            goals, _tasks = self.store.active_work()
            if generated_tasks:
                selected_work = self.store.task_work(generated_tasks[0])
            # One decision per cycle: the reason now says whether the
            # autonomous planner proposed work, produced nothing, or
            # failed to parse, instead of the old duplicate "no novel work".
            planner.record_decision(reason="autonomous_planner_proposed" if selected_work is not None else planner_reason)
            if selected_work is None:
                # A planner that could not CALL a provider has said nothing about
                # the portfolio, so manufacturing work here would invent a verdict
                # it never reached -- and that work then dies on the same dead
                # chain, which is how the treadmill started: measured 2026-10-16
                # on an empty wallet, every plan pass ended
                # ``planner_provider_error``, the fixed diagnostic was minted,
                # three zero-step casualties blocked it, and a fresh twin
                # appeared every ~15 minutes (generations 20/23/26). The safety
                # net exists for an empty PORTFOLIO; a dead chain is what the
                # lockout above is for.
                if planner_reason == PLANNER_PROVIDER_ERROR:
                    self.store.append_event(
                        "planner_fallback_skipped",
                        {
                            "generation": state.generation,
                            "reason": planner_reason,
                            "note": "the plan pass never reached a provider; no work is invented for it",
                        },
                    )
                else:
                    fallback_id = self._create_planner_fallback(goals, state.generation)
                    if fallback_id:
                        selected_work = self.store.task_work(fallback_id)
            # Last resort before sleeping: re-seed the curated roadmap so an
            # organism whose last goal closed still has bootstrap work.
            if selected_work is None and not goals and self._ensure_roadmap_seed():
                goals, _ = self.store.active_work()
                selected_work = self._select_work()
        # The boundary valve is cadence-driven, not exhaustion-driven: the
        # bounded fallback above always produces something, so waiting for an
        # empty portfolio meant external_seek could never fire.
        # Genesis is never preempted: the first cycle bootstraps, and
        # generation zero satisfies every modulus.
        if state.generation > 0 and self._external_seek_due(state) and self._external_senses():
            external_work = self._seek_external_evidence(state, goals, reason="periodic outward look")
            if external_work is not None:
                selected_work = external_work
        if selected_work is None:
            # Internal exhaustion is a signal to look outward, not to stop.
            selected_work = self._seek_external_evidence(state, goals, reason="internal exhaustion")
        if selected_work is None:
            # Per-cycle housekeeping and the judge check used to live only
            # after a completed run, so a cycle that selected no work
            # returned early and skipped them: the stall produced
            # no judge event, no maintenance and no metrics for seven hours.
            # Each is idempotent (daily markers, alert dedup), so running
            # them here is safe and never double-runs within a cycle. The
            # progress check is the one observer for "alive but not
            # working", which the run watchdog structurally cannot see.
            self._run_per_cycle_housekeeping()
            self._check_progress_stall(state)
            self._sleep_without_work(state, "autonomous planner and bounded fallback produced no ready task")
            return None, goals, True
        return selected_work, goals, False

    def tick(self, wake_cause: str = "timer") -> RunStatus | None:
        if not self._run_lock.acquire(blocking=False):
            return None
        try:
            prepared = self._tick_prepare()
            if isinstance(prepared, RunStatus):
                return prepared
            state, goals, inbox_events = prepared
            selected_work, goals, slept = self._tick_select_work(state, goals, wake_cause)
            if slept:
                return None
            if selected_work is None:
                raise RuntimeError("work selection returned no work and no terminal status")
            episode_start = self._prepare_episode_start(state, selected_work, inbox_events, wake_cause, goals)
            start = episode_start.start
            self._open_episode(state, episode_start, selected_work, wake_cause)
            result = self._run_episode_and_commit(start)
            memory_pass = self._run_memory_pass(episode_start.start, result, episode_start.memory_context)
            memory_result = memory_pass.memory_result
            pinned_memories = episode_start.pinned_memories
            reboot_outcome = episode_start.reboot_outcome
            deferred_restart: dict[str, Any] = {}
            with self._defer_watchdog_signal(), self.store.transaction():
                state, effective_status, criteria_results, required_results, memory_count, recorded_plan = self._finish_memory_and_verdict(
                    start, result, memory_result, memory_pass, selected_work, inbox_events
                )
                retryable_blocker, _gave_up, provider_failed, selected_task = self._apply_episode_effects(
                    start, result, memory_result, selected_work, effective_status, criteria_results, required_results, pinned_memories
                )
                deferred_restart = self._plan_next_cycle(
                    state, start, result, memory_result, effective_status, retryable_blocker, recorded_plan, reboot_outcome
                )
                self._schedule_and_checkpoint(state, start, result, effective_status, selected_task, provider_failed, memory_count)
            self._run_per_cycle_housekeeping()
            # The memory audit is metadata-only and append-only: it records the
            # fact, the time and the size of every memory change and never the
            # content, so a change made outside this process is observable
            # without the log becoming a channel back into the mind. It runs
            # after maintenance so a decay pass is inside the checkpoint too,
            # and an episode killed before reaching this line is exactly the
            # case the next startup reports as a change.
            audit = checkpoint_memory_audit(
                self.store.connection,
                Path(self.config.state_path).parent,
                reason="episode_end",
                run_id=start.run_id,
                generation=state.generation,
            )
            if audit.get("status") != "recorded" or audit.get("chain_broken_at") is not None:
                log.warning("memory audit checkpoint anomaly: %s", audit)
                self.store.append_event("memory_audit_anomaly", audit, start.run_id)
            if deferred_restart:
                self._request_self_improvement_restart(deferred_restart)
            # The durable verdict, not the model's claim: a COMPLETED downgraded
            # to BLOCKED by the criteria must reach heartbeat and logs as BLOCKED.
            return effective_status
        except WatchdogTimeout:
            reason = "owner_stop" if self._stop_event is not None and self._stop_event.is_set() else "watchdog_timeout"
            interrupted = self.interrupt_stale_run(reason=reason, force=True)
            return interrupted if interrupted is not None else RunStatus.INTERRUPTED
        except Exception as exc:
            # The recovery write must not be torn by the very signal that caused
            # the failure, so it runs with the interrupt signals deferred.
            with self._defer_watchdog_signal(), self.store.transaction():
                state = self.store.state()
                failed_run_id = state.active_run_id
                if failed_run_id is not None:
                    self.store.finish_run(failed_run_id, RunStatus.INTERRUPTED)
                    self.store.append_event(
                        "run_interrupted",
                        {"reason": "reactor_exception", "error": str(exc)[:1000]},
                        failed_run_id,
                    )
                self.store.transition(state, LifecycleState.FAILED, run_id=failed_run_id, reason="reactor exception")
                state.retry_count += 1
                state.active_run_id = None
                state.next_plan = {
                    **state.next_plan,
                    "recovery": {"error": str(exc)[:1000], "retry_count": state.retry_count},
                }
                state.next_wake_at = (utc_datetime_now() + timedelta(seconds=min(300, 2 ** min(state.retry_count, 8)))).isoformat().replace("+00:00", "Z")
                self.store.set_state(state)
                self.store.append_event("run_failure", {"error": str(exc)[:1000], "retry_count": state.retry_count}, failed_run_id)
            raise
        finally:
            self._run_lock.release()

    def _open_run(self, *, budget: Budget, kind: str, phase: str, event: str, payload: dict) -> str:
        """Open a named pass as a run of its own, carrying its own bounds.

        Every pass that deserves its own durable row goes through here: generate
        the id, open a transaction, create the running run, touch it with the
        phase, and append the pass-started event. ``state.active_run_id`` is
        deliberately left to the caller, so the busy guard and the stall watchdog
        keep reading the cycle exactly as before.
        """
        run_id = str(uuid4())
        with self.store.transaction():
            self.store.create_run(
                RunRecord(run_id=run_id, attempt=1, status=RunStatus.RUNNING, started_at=utc_now(), budget=budget, kind=kind)
            )
            self.store.touch_run(run_id, phase)
            self.store.append_event(event, payload, run_id)
        return run_id

    def _open_memory_run(self, source_run_id: str, episode_events: int) -> str:
        """Open the consolidation pass as a run of its own.

        The pass used to be bookkept inside the episode's run: what it cost was
        indistinguishable from the work that had already finished, and a degraded
        pass left no row any reader could count. The row carries the loop's own
        budget. ``state.active_run_id`` deliberately keeps pointing at the episode,
        so the busy guard and the stall watchdog read the cycle exactly as before;
        making the active pointer follow the phase is the next step of the split,
        and this one only makes the accounting honest.
        """
        return self._open_run(
            budget=self._memory_budget,
            kind="memory",
            phase="consolidate",
            event="memory_run_started",
            payload={"source_run": source_run_id, "episode_events": episode_events},
        )

    def _close_memory_run(
        self,
        run_id: str,
        *,
        source_run_id: str,
        status: RunStatus,
        report: str,
        steps: int,
        usage_tokens: int,
        degraded: bool,
        skipped: bool = False,
    ) -> None:
        """Give the pass its own durable verdict.

        ``run_results.failure`` stays empty whatever happened: that column is the
        fault ledger the provider-failure metrics read verbatim, and a memory pass
        that degraded is not a provider strike to charge to the chain. The
        degradation is named in the report and in the ``memory_degraded`` event; a
        degraded pass is recorded ``needs_recovery`` because its evidence is
        preserved on purpose (``memory_capture_pending``) and it is never retried
        automatically.

        Called from inside the caller's transaction -- the pass's own bookkeeping --
        so it opens none of its own.
        """
        # The running totals first, exactly as the ReAct loop keeps them: the card
        # and the stall watchdog read `runs`, while `run_results` is the verdict.
        self.store.touch_run(run_id, "consolidate", steps=steps, usage_tokens=usage_tokens)
        self.store.commit_run_result(run_id, status, report, steps, usage_tokens, "")
        self.store.append_event(
            "memory_run_finished",
            {"source_run": source_run_id, "status": status.value, "steps": steps, "usage_tokens": usage_tokens, "degraded": degraded, "skipped": skipped},
            run_id,
        )
        self.store.finish_run(run_id, status)

    def _apply_memory_updates(self, memory_result: MemoryResult, selected_work: dict[str, Any], run_id: str, result_status: RunStatus) -> None:
        task = selected_work.get("task") if selected_work.get("kind") == "task" else None
        goal = selected_work.get("goal") if selected_work.get("kind") == "goal" else None
        task_id = task.get("task_id") if isinstance(task, dict) else None
        goal_id = task.get("goal_id") if isinstance(task, dict) else (goal.get("goal_id") if isinstance(goal, dict) else None)
        safe_goal_updates = []
        for update in memory_result.goal_updates:
            if not isinstance(update, dict) or update.get("goal_id") != goal_id:
                continue
            if update.get("status") == "completed" and result_status != RunStatus.COMPLETED:
                continue
            safe_goal_updates.append(update)
        safe_task_updates = []
        for update in memory_result.task_updates:
            if not isinstance(update, dict) or update.get("task_id") != task_id:
                continue
            if update.get("status") == "completed" and result_status != RunStatus.COMPLETED:
                continue
            # The task was already written to "completed" earlier in this same
            # run; a Memory-Loop update must not reopen it to "pending".
            if result_status == RunStatus.COMPLETED and update.get("status") == "pending":
                continue
            safe_task_updates.append(update)
        self.store.apply_goal_updates(safe_goal_updates, run_id=run_id)
        self.store.apply_task_updates(safe_task_updates, run_id=run_id)

    def _external_senses(self) -> list[str]:
        """Which configured senses are actually alive right now.

        The reactor never holds the MCP client list (it lives in cli.main), but
        every MCP tool carries its client, so liveness is observable from here.
        Guessing would let the organism schedule research it cannot perform.
        """
        senses: set[str] = set()
        for tool in self.runner.tools.values():
            client = getattr(tool, "client", None)
            alive = getattr(client, "alive", None)
            if callable(alive):
                try:
                    if alive():
                        senses.add(str(getattr(client, "server_name", "") or "mcp"))
                except Exception:
                    log.debug("MCP sense liveness check failed", exc_info=True)
                    continue
        if "webfetch" in self.runner.tools:
            senses.add("webfetch")
        return sorted(senses)

    def _live_external_seek_task(self) -> dict[str, Any] | None:
        """The outstanding outward look, if one is already waiting.

        Read-only and goal-independent on purpose. The task previously created
        for one goal is the same question for every goal -- "consult one external
        source about a concrete bottleneck" -- so scoping this by goal would
        still allow one copy per active goal, which is how the backlog reached
        seven identical pending rows. It is not a selection change: the valve
        stays cadence-driven and still fires while work is ready, it just stops
        creating an instance the organism cannot get to.
        """
        live = _live_external_seek_tasks(self.store.connection)
        return live[0] if len(live) >= EXTERNAL_SEEK_LIVE_LIMIT else None

    def _external_seek_due(self, state: AgentState) -> bool:
        """Cadence plus a durable cooldown: no in-memory counter to lose on restart.

        The generation modulus alone freezes on the no-work path, where the
        counter never advances, so the valve is also opened by a wall-clock
        floor. That is the same deadlock the fallback cap hit: a
        cadence keyed on a counter that stops moving never expires, so a stalled
        organism could never look outward. The cooldown still gates both paths.
        """
        cadence = max(1, self.config.external_seek_every_generations)
        row = self.store.connection.execute(
            "SELECT created_at FROM event_log WHERE kind='external_seek_created' ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return state.generation % cadence == 0
        try:
            last = datetime.fromisoformat(str(row["created_at"]).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            return True
        elapsed = (utc_datetime_now() - last).total_seconds()
        if elapsed < self.config.external_seek_cooldown_seconds:
            return False
        return state.generation % cadence == 0 or elapsed >= self.config.external_seek_min_seconds

    def _seek_external_evidence(self, state: AgentState, goals: list[dict[str, Any]], *, reason: str = "internal exhaustion") -> dict[str, Any] | None:
        """The harness opens the boundary on a cadence or on internal exhaustion.

        Without this valve the hypothesis space stays closed: the bounded
        fallback always produces something, so an exhaustion-only trigger never
        fired and the organism never consulted an external source on its own.
        """
        if not self.config.external_seek_enabled:
            return None
        senses = self._external_senses()
        if not senses:
            self.store.append_event("external_senses_unavailable", {
                "generation": state.generation,
                "reason": "no MCP sense is alive and webfetch is absent",
            })
            return None
        if not self._external_seek_due(state):
            return None
        live = self._live_external_seek_task()
        if live is not None:
            hypothesis, structural = _EXTERNAL_SEEK_FINGERPRINTS
            if self.store.fingerprint_is_terminal(
                hypothesis, structural, ttl_days=self.config.hypothesis_ttl_days
            ):
                # The outstanding look cannot be selected: its template's hypothesis reads
                # terminal, so `planner_candidates` gives it novelty 0.0 and the planner
                # drops it -- while this very check read the same row as work in flight and
                # kept the valve shut behind it. Measured 2026-10-19: the look created at
                # 13:15 sat pending for 21 hours, the valve recorded 90 suppressions, and
                # the planner never once offered that task as a candidate. Re-asking an
                # outward question is exactly what this valve is for, so it opens the row
                # instead of blocking on it, and hands the existing instance to the cycle.
                revived = self.store.revive_hypothesis(hypothesis, structural)
                self.store.append_event("external_seek_revived", {
                    "generation": state.generation,
                    "task_id": str(live["task_id"]),
                    "live_created_at": live["created_at"],
                    "hypothesis_rows_revived": revived,
                    "reason": reason,
                })
                return self.store.task_work(str(live["task_id"]))
            # Suppression is recorded under its own kind, not as a silent return:
            # "the valve was due and did nothing" and "the valve was not due" are
            # different facts, and only one of them is a duplicate refused.
            self.store.append_event("external_seek_suppressed", {
                "generation": state.generation,
                "live_task_id": live["task_id"],
                "live_status": live["status"],
                "live_created_at": live["created_at"],
                "live_area": live["area"],
                "reason": reason,
            })
            self._alert_if_outward_starved()
            return None
        if self.config.external_seek_template_limit > 0:
            repeats = template_repeat_count(
                self.store.connection,
                EXTERNAL_SEEK_TASK_TITLE,
                days=self.config.external_seek_template_window_days,
            )
            if repeats >= self.config.external_seek_template_limit:
                self.store.append_event("external_seek_template_budget", {
                    "generation": state.generation,
                    "template_repeats": repeats,
                    "limit": self.config.external_seek_template_limit,
                    "window_days": self.config.external_seek_template_window_days,
                    "reason": reason,
                })
                return None
        goal = goals[0] if goals else None
        if goal is None:
            return None
        title = f"{EXTERNAL_SEEK_TASK_TITLE} [generation {state.generation}]"
        expected = EXTERNAL_SEEK_EXPECTED_FACT
        hypothesis, structural = _EXTERNAL_SEEK_FINGERPRINTS
        with self.store.transaction():
            task_id = self.store.add_task(
                title,
                str(goal["goal_id"]),
                expected_new_fact=expected,
                hypothesis_fingerprint=hypothesis,
                structural_fingerprint=structural,
                area="research",
            )
            self.store.append_event("external_seek_created", {
                "task_id": task_id,
                "goal_id": str(goal["goal_id"]),
                "generation": state.generation,
                "senses": senses,
                "reason": reason,
            })
        return self.store.task_work(task_id)


    def _alert_if_outward_starved(self) -> None:
        """One durable alert when the outward valve has been shut for a whole window.

        The suppressions were durable and invisible: 90 of them over 21 hours while no
        outward look ran, and nothing told the owner. A count over a rolling window is the
        cheapest honest signal, and the alert's own dedup window is the rate limit, so a long
        starvation is one message and not one per cycle.
        """
        threshold = int(self.config.outward_starvation_suppressions)
        if threshold <= 0:
            return
        since = (utc_datetime_now() - timedelta(hours=self.config.outward_starvation_hours)).isoformat().replace("+00:00", "Z")
        row = self.store.connection.execute(
            "SELECT COUNT(*) FROM event_log WHERE kind='external_seek_suppressed' AND created_at >= ?",
            (since,),
        ).fetchone()
        suppressed = int(row[0]) if row else 0
        if suppressed < threshold:
            return
        self.store.raise_alert(
            "outward_pool_starved",
            {
                "suppressed_events": suppressed,
                "window_hours": self.config.outward_starvation_hours,
                "message": (
                    "the outward valve has been suppressed for a whole window: an outstanding "
                    "outward look is not being selected, so the pool is not refreshing"
                ),
            },
            severity="warning",
            dedup_key="outward_pool_starved",
        )

    def _alert_if_roadmap_agenda_starved(self) -> None:
        """One durable alert when the curated outward agenda has stopped handing out rounds.

        The agenda was one-shot: seven rounds on 2026-10-18, all completed the same
        day, and then nothing for three days while the planner fell back on harness
        work. Nothing reported it -- the valve's own starvation signal only watches
        *suppressions*, and a valve that fires happily into a void looks healthy.
        A healthy wheel is silent for under one turn (``rotation_hours / len(items)``
        is about seven hours), so this threshold cannot fire on the ordinary rest
        between rounds, and ``raise_alert``'s own dedup window is the rate limit.

        The check deliberately does not exempt a *live* round: a round that has been
        pending for the whole window is not work in progress but work nothing will
        select -- the shape measured on 2026-10-19, when an outward look sat pending
        for 21 hours while the valve read it as in flight and stayed shut.
        """
        threshold = float(self.config.roadmap_starvation_hours)
        if threshold <= 0:
            return
        from skynet.core.handoff import ROADMAP_AREA, ROADMAP_GOAL_TITLE

        goal = self.store.connection.execute(
            "SELECT 1 FROM goals WHERE title=? AND status='active' LIMIT 1", (ROADMAP_GOAL_TITLE,)
        ).fetchone()
        if goal is None:
            return
        row = self.store.connection.execute(
            "SELECT created_at FROM tasks WHERE area=? ORDER BY created_at DESC LIMIT 1", (ROADMAP_AREA,)
        ).fetchone()
        # An active roadmap goal with no round at all is the stall itself.
        idle_hours = threshold
        if row is not None:
            try:
                idle_hours = (utc_datetime_now() - parse_timestamp(str(row["created_at"]))).total_seconds() / 3600.0
            except (ValueError, TypeError):
                return
            if idle_hours < threshold:
                return
        self.store.raise_alert(
            "roadmap_agenda_starved",
            {
                "idle_hours": round(idle_hours, 1),
                "window_hours": threshold,
                "rotation_hours": float(self.config.roadmap_rotation_hours),
                "message": (
                    "the curated outward agenda has handed out no round for a whole window "
                    "while its goal is active and nothing is live: the agenda has stopped, "
                    "so the organism has nothing outward left to do"
                ),
            },
            severity="warning",
            dedup_key="roadmap_agenda_starved",
        )

    def _retire_stranded_tasks(self) -> None:
        """Per-cycle: retire pending work nothing can select and nothing retires.

        ``repair_status_consistency`` already cancels unselectable rows, but it exempts the
        safety-net templates by design, and that exemption is what left a 21-hour-old outward
        look holding the valve shut. This path closes the gap for every *other* stranded row
        (measured 2026-10-19: a 10-hour-old validation task with no attempt), and leaves the
        safety nets to the valve, which opens them instead of retiring them.
        """
        try:
            retired = self.store.retire_stranded_tasks(
                older_than_hours=self.config.stranded_task_hours,
                exclude_fingerprints=SAFETY_NET_FINGERPRINTS,
            )
        except Exception as exc:
            log.warning("stranded-task retirement failed: %s", exc, exc_info=True)
            return
        if retired:
            log.info("retired %d stranded task(s) never selected: %s", len(retired), retired)

    def _archive_proposal(self, proposal: dict[str, Any]) -> None:
        """Every accepted proposal becomes a stepping stone with a descriptor."""
        from skynet.core.idea_archive import cell_key, classify
        try:
            subsystem, change_type, source = classify(
                scope=proposal.get("scope") or [],
                kind=str(proposal.get("kind", "")),
                validation=str(proposal.get("validation", "")),
                inspiration_ref=str(proposal.get("inspiration_ref", "") or ""),
            )
            self.store.archive_idea({
                "title": proposal["title"],
                "problem_description": proposal.get("problem", ""),
                "hypothesis": proposal.get("hypothesis", ""),
                "expected_new_fact": proposal.get("expected_new_fact", ""),
                "validation": proposal.get("validation", ""),
                "inspiration_ref": proposal.get("inspiration_ref", ""),
                "subsystem": subsystem,
                "change_type": change_type,
                "evidence_source": source,
                "cell_key": cell_key(subsystem, change_type, source),
                # Quality 0.5 means "not measured yet" (the run path passes the
                # measured value); novelty is deliberately *absent* so the store
                # measures it against the live archive. Declaring a constant here
                # is what flattened the cell rule onto a single axis.
                "quality": float(proposal.get("quality", 0.5) or 0.5),
                "task_id": proposal.get("task_id"),
                "proposal_id": proposal.get("proposal_id"),
            })
        except Exception as exc:
            self.store.append_event("idea_archive_rejected", {
                "reason": f"archive failed: {exc}",
                "title": str(proposal.get("title", ""))[:200],
            })

    def _archive_run_self_improvements(self, run_id: str, selected_work: dict[str, Any] | None, value_estimate: float) -> None:
        """Archive proposals that went through the tool, not only planner ideas.

        The archive was fed exclusively by `_run_autonomous_planning`, so the
        organism's real self-improvement traffic never became a stepping stone:
        nine promoted commits left `idea_archive` empty. Quality is the run's
        measured value, so a promoted change outranks an untested one.
        """
        task_id = None
        if isinstance(selected_work, dict):
            task = selected_work.get("task")
            if isinstance(task, dict):
                task_id = task.get("task_id")
        quality = max(0.5, min(float(value_estimate), 1.0))
        for event in self.store.recent_run_events(run_id, limit=None):
            if event.get("kind") != "tool_result":
                continue
            payload = event.get("payload")
            if not isinstance(payload, dict):
                continue
            call = payload.get("call")
            result = payload.get("result")
            if not isinstance(call, dict) or call.get("tool_name") != "propose_self_improvement":
                continue
            if not isinstance(result, dict) or result.get("ok") is not True:
                continue
            raw_arguments = call.get("arguments")
            arguments: dict[str, Any] = raw_arguments if isinstance(raw_arguments, dict) else {}
            raw_hypothesis = arguments.get("hypothesis")
            if isinstance(raw_hypothesis, dict):
                hypothesis: dict[str, Any] = raw_hypothesis
            else:
                problem_text = str(arguments.get("problem") or "").strip()
                hypothesis = {
                    "problem": problem_text,
                    "expected_behavior": str(arguments.get("expected_behavior") or f"the problem is fixed: {problem_text[:200]}"),
                    "evidence": str(arguments.get("evidence") or ""),
                    "validation": str(arguments.get("validation") or "the repository gate passes and the change matches the stated problem"),
                    "rollback_condition": str(arguments.get("rollback_condition") or "revert if the gate fails or the behaviour regresses"),
                }
            problem = str(hypothesis.get("problem") or "").strip()
            self._archive_proposal({
                "title": problem[:300] or "self-improvement proposal",
                "problem": problem,
                "hypothesis": str(hypothesis.get("expected_behavior") or ""),
                "expected_new_fact": str(hypothesis.get("expected_behavior") or ""),
                "validation": str(hypothesis.get("validation") or ""),
                "inspiration_ref": str(arguments.get("inspiration_ref") or ""),
                "scope": self._proposal_scope(arguments),
                "kind": "improvement",
                "quality": quality,
                "task_id": task_id,
                "proposal_id": result.get("proposal_id"),
            })

    @staticmethod
    def _proposal_scope(arguments: dict[str, Any]) -> list[str]:
        """The paths a proposal touches, from either edit form."""
        scope: list[str] = []
        changes = arguments.get("changes")
        if isinstance(changes, list):
            scope.extend(
                change["path"]
                for change in changes
                if isinstance(change, dict) and isinstance(change.get("path"), str)
            )
        files = arguments.get("files")
        if isinstance(files, dict):
            scope.extend(str(path) for path in files)
        flat_path = arguments.get("path")
        if isinstance(flat_path, str) and flat_path.strip():
            scope.append(flat_path.strip())
        return scope

    def _record_idea_outcome(self, selected_work: dict[str, Any] | None, value_estimate: float) -> None:
        """Close the loop: the archived idea behind a task learns how it went."""
        task_id = None
        if isinstance(selected_work, dict):
            task = selected_work.get("task")
            if isinstance(task, dict):
                task_id = task.get("task_id")
        if not task_id:
            return
        row = self.store.connection.execute(
            "SELECT idea_id FROM idea_archive WHERE task_id=? AND status IN ('active','materialized') LIMIT 1",
            (str(task_id),),
        ).fetchone()
        if row is None:
            return
        self.store.record_idea_outcome(
            str(row["idea_id"]),
            quality=max(0.0, min(float(value_estimate), 1.0)),
            status="validated" if float(value_estimate) >= 1.0 else "active",
        )

    def _sleep_without_work(self, state: AgentState, reason: str) -> None:
        with self.store.transaction():
            state = self.store.state()
            if state.lifecycle != LifecycleState.SLEEP:
                self.store.transition(state, LifecycleState.SLEEP, reason=reason)
            state.active_run_id = None
            state.retry_count += 1
            delay = min(600.0, max(self.config.wake_interval_seconds, 2 ** min(state.retry_count, 9)))
            state.next_wake_at = (utc_datetime_now() + timedelta(seconds=delay)).isoformat().replace("+00:00", "Z")
            state.next_plan = {"next": "run autonomous planning on next wake", "reason": reason}
            self.store.set_state(state)
            self.store.append_event("planner_backoff", {"reason": reason, "retry_count": state.retry_count, "delay_seconds": delay})

    def _progress_stall_seconds(self) -> float | None:
        """Seconds since the last completed episode, or since the process started.

        The reference is the later of this process's own start (the durable
        ``supervisor_start`` event, falling back to the restart boundary) and the
        last *completed build run*; only an episode counts as progress, so a run
        that keeps starting and failing is a stall, and memory/plan passes cannot
        mask a stagnant episode loop. ``None`` means no boundary can be
        established yet -- neither the process nor any episode.
        """
        def _parse(value: Any) -> datetime | None:
            if value is None:
                return None
            try:
                parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            except (TypeError, ValueError):
                return None
            return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)

        started = self.store.connection.execute(
            "SELECT created_at FROM event_log WHERE kind='supervisor_start' ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        process_start = _parse(started["created_at"]) if started is not None else None
        if process_start is None:
            process_start = _parse(restart_boundary(Path(self.config.state_path).parent))
        completed = self.store.connection.execute(
            "SELECT finished_at FROM runs WHERE status='completed' AND kind='build' AND finished_at IS NOT NULL ORDER BY finished_at DESC LIMIT 1"
        ).fetchone()
        moments = [
            moment
            for moment in (process_start, _parse(completed["finished_at"]) if completed is not None else None)
            if moment is not None
        ]
        if not moments:
            return None
        return (utc_datetime_now() - max(moments)).total_seconds()

    def _check_progress_stall(self, state: AgentState) -> None:
        """Escalate a live process that has stopped completing runs.

        The run watchdog only ever watches an *active* run, so a process that
        never starts one has no observer at all: the stall ran for
        seven hours with no alert and no judge event. This is the wall-clock
        complement.

        The reference is the later of this process's own start and the last
        *completed* run. The process start comes from the durable
        ``supervisor_start`` event, not from ``reboot-guard.json``: the guard is
        written only for an organism-initiated reboot, so after a normal restart
        it is left stale (measured: a guard from 03:06 while the process started
        at 13:46), and using it would fire the alert on the first cycle of every
        restart after an hour of downtime. A reactor driven without the
        supervisor falls back to the guard and then to "no boundary". Only a
        completed run counts as progress: runs that keep starting and failing
        never complete, and that gap is exactly what this observer must close.
        The alert's durable dedup window is the rate limit, so a stall cannot
        spam the owner even though the check runs every no-work cycle.
        """
        if self.config.stall_alert_seconds <= 0:
            return
        elapsed = self._progress_stall_seconds()
        if elapsed is None or elapsed < self.config.stall_alert_seconds:
            return
        self.store.raise_alert(
            "no_progress_stall",
            {
                "seconds_since_progress": round(elapsed, 1),
                "threshold_seconds": self.config.stall_alert_seconds,
                "generation": state.generation,
                "retry_count": state.retry_count,
            },
            severity="warning",
            dedup_key="no-progress-stall",
            dedup_window_seconds=max(3600.0, self.config.stall_alert_seconds),
        )

    def _planner_exploration(self) -> dict[str, Any] | None:
        """A stall directive for the single planner, or ``None`` while live.

        The planner prompt already prefers empty descriptor cells; under a stall
        that preference is strengthened with the explicit untried list, so a
        search that has collapsed onto one direction is pushed outward instead of
        reworked. This is a directive to the one planner -- never a second
        selection contour -- and a reply that ignores it is still accepted, because
        the harness does not fabricate proposals.
        """
        if self.config.stall_alert_seconds <= 0:
            return None
        elapsed = self._progress_stall_seconds()
        if elapsed is None or elapsed < self.config.stall_alert_seconds:
            return None
        return {"stalled": True, "seconds_since_progress": round(elapsed, 1)}

    def _record_no_active_goal(self, state: AgentState, inbox_events: list[dict[str, Any]]) -> None:
        """Record an active-goal gap once per generation, never every tick.

        The gap used to park the organism in sleep before the inbox or the
        autonomous planner could run. It is now only a durable observation; the
        generation check keeps a persistent gap from spamming the event log.
        """
        previous = self.store.connection.execute(
            "SELECT payload FROM event_log WHERE kind='no_active_goal' ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        if previous is not None:
            try:
                payload = json.loads(previous[0])
            except (TypeError, json.JSONDecodeError):
                payload = {}
            if payload.get("generation") == state.generation:
                return
        self.store.append_event(
            "no_active_goal",
            {
                "generation": state.generation,
                "unanswered_owner_messages": len(inbox_events),
                "note": "no active goal; the inbox and autonomous planner still have wake authority",
            },
        )

    def _record_provider_request_telemetry(self, run_id: str) -> None:
        """Re-emit the assembled per-request identity as a durable event.

        The ReAct runner already computes ``tool_count`` and ``request_chars``
        for every provider request and stores them in the transcript; copying
        the last one into the event log lets the daily metrics snapshot weigh
        the MCP tool surface against the request size without re-serializing
        any payload.
        """
        meta: dict[str, Any] = {}
        row = self.store.connection.execute(
            "SELECT payload FROM transcript WHERE run_id=? AND kind='provider_request' ORDER BY sequence DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        if row is not None:
            try:
                parsed = json.loads(row[0])
            except (TypeError, json.JSONDecodeError):
                parsed = {}
            if isinstance(parsed, dict):
                meta = parsed
        tool_count = meta.get("tool_count")
        if not isinstance(tool_count, int):
            tool_count = len(self.runner.tools)
        request_chars = meta.get("request_chars")
        self.store.append_event(
            "provider_request",
            {
                "tool_count": tool_count,
                "request_chars": request_chars if isinstance(request_chars, int) else None,
                "model": str(meta.get("model") or self._provider_model()),
                "step": meta.get("step"),
            },
            run_id,
        )

    def _enqueue_run_progress(self, progress: dict[str, Any]) -> None:
        """Queue one short mid-run progress note on the existing owner channel.

        The Reactor stays the only writer of the outbox; the runner only hands
        over the facts it already owns. ``agent_message`` is the kind the owner
        channel already renders (``outbox.render_agent_message``) and the same
        kind ``send_message_to_user`` uses, so no new delivery path is added.
        Suppressed unless ``SKYNET_RUN_LOGS_TO_TELEGRAM`` is on (owner decision
        2026-10-15): the owner asked to stop receiving automatic session logs.
        """
        message = str(progress.get("message", "")).strip()
        if not message or not run_logs_to_telegram_enabled():
            # No push, no "reported" event: the note never left, so recording it as sent
            # would be the exact kind of claim this harness refuses elsewhere.
            return
        self.store.add_outbox("agent_message", {"message": message, "severity": "info"})
        self.store.append_event(
            "run_progress_reported",
            {
                "run_id": progress.get("run_id"),
                "step": progress.get("step"),
                "model_seconds": progress.get("model_seconds"),
                "last_tool": progress.get("last_tool"),
            },
            str(progress.get("run_id") or "") or None,
        )

    def _provider_model(self) -> str:
        """Best-effort model identity without a network probe.

        A single provider exposes ``model`` directly; a fallback chain is
        represented by its first configured model so the event stays a scalar.
        """
        model = getattr(self.provider, "model", None)
        if isinstance(model, str) and model:
            return model
        chain = getattr(self.provider, "providers", None)
        if isinstance(chain, (list, tuple)):
            for item in chain:
                candidate = getattr(item, "model", None)
                if isinstance(candidate, str) and candidate:
                    return candidate
        return type(self.provider).__name__

    @staticmethod
    def _is_retryable_environment_blocker(report: str) -> bool:
        """Keep transient worktree/tool environment failures retryable."""
        try:
            payload = json.loads(report)
        except (TypeError, json.JSONDecodeError):
            return False
        if not isinstance(payload, dict) or str(payload.get("status", "")).upper() != "BLOCKED":
            return False
        text = " ".join(str(payload.get(key, "")) for key in ("blocker", "summary", "next_hypothesis")).casefold()
        markers = (
            "dirty worktree",
            "worktree",
            "untracked file",
            "modified tracked",
            "environment",
            "executable is unavailable",
            "file or directory not found",
            "permission denied",
        )
        return any(marker in text for marker in markers)

    def _run_had_provider_failure(self, run_id: str) -> bool:
        """Report whether the provider chain, not the model, ended the run.

        Only a run that died because no provider answered is exempt from the
        task's give-up budget. Merely having retried a provider along the way is
        not enough: a run that consumed its own time or token budget after a few
        provider retries is a model-side failure, and treating it as an outage
        made a task retry forever on the live server (attempts grew while the
        give-up budget never moved).

        The chain marker alone is too narrow, because a CHAIN-FATAL provider error
        is re-raised straight from the rung and the surviving text names the model,
        never the chain. Measured 2026-10-16: with an empty wallet the failure text
        read ``openrouter request failed: HTTP 402: {"error":{"message":
        "Недостаточно средств"}}``, this method said "not a provider failure", and
        the outage was charged to the TASK -- three zero-step casualties blocked the
        bounded diagnostic, and the reactor minted a fresh twin every ~15 minutes
        (generations 20/23/26). So a run that never produced a single step and whose
        own stream carries a chain-FATAL classification died at the chain, whatever
        the text says. The verdict is asked of ``fallback.is_chain_fatal``, the same
        authority the ladder aborts on: a merely retryable strike is still charged to
        the task, which is the rule this method was written for.
        """
        failure = ""
        steps: int | None = None
        fatal_classification = False
        for event in self.store.recent_run_events(run_id, limit=None):
            kind = str(event.get("kind") or "")
            payload = event.get("payload") or {}
            if kind == "run_result_committed":
                failure = str(payload.get("failure") or "")
                steps = int(payload.get("steps") or 0)
            elif kind == "provider_error_classified":
                # Written per run (unlike ``fallback_failure``, which carries no
                # run_id), which is what makes a zero-step run attributable to the
                # chain rather than to the task.
                fatal_classification = fatal_classification or is_chain_fatal(
                    str(payload.get("category") or ""), retryable=bool(payload.get("retryable"))
                )
        if "all providers failed" in failure:
            return True
        if steps is None or steps > 0:
            return False
        return fatal_classification

    def _provider_wait_pulse(self, seconds: float) -> None:
        """Keep the run heartbeat fresh while the provider chain waits.

        A patient model turn can sleep for minutes waiting provider cooldowns
        out; the stale-run watchdog interrupts a run whose durable heartbeat went
        quiet, so a deliberately waiting run must keep beating. Same shape as the
        dialogue wait (``dialogue.AskUserTool._wait_for_answer``), and the store
        owns the write so the provider layer never learns about the database.
        """
        try:
            run_id = self.store.state().active_run_id
            if run_id:
                self.store.touch_run(str(run_id), "waiting_for_provider")
        except Exception:
            log.warning("provider wait pulse failed", exc_info=True)

    def _consecutive_provider_failures(self) -> int:
        """Count trailing runs that died because no provider answered.

        A streak, not a total: one run with any other outcome resets it. This is
        the signal that stayed invisible while 89 runs failed in a row on an
        empty ollama error with a recorded cooldown of zero.
        """
        rows = self.store.connection.execute(
            "SELECT rr.status, rr.failure FROM run_results rr LEFT JOIN runs r ON r.run_id = rr.run_id "
            "WHERE COALESCE(r.kind, 'build') = 'build' ORDER BY rr.created_at DESC, rr.run_id DESC LIMIT ?",
            (max(1, self.config.provider_lockout_threshold),),
        ).fetchall()
        streak = 0
        for row in rows:
            if str(row["status"]) == RunStatus.NEEDS_RECOVERY.value and "all providers failed" in str(row["failure"] or ""):
                streak += 1
            else:
                break
        return streak

    def _provider_status_summary(self) -> dict[str, Any]:
        """Compact provider state for the escalation alert, never a network call."""
        probe = getattr(self.provider, "health_probe", None)
        if not callable(probe):
            return {}
        try:
            result = probe()
        except Exception as exc:
            return {"probe_error": str(exc)[:300]}
        if not isinstance(result, dict):
            return {}
        summary: dict[str, Any] = {"ok": result.get("ok"), "active_provider": result.get("active_provider")}
        providers = result.get("providers")
        if isinstance(providers, dict):
            summary["blocked"] = {
                name: detail.get("cooldown_remaining_seconds")
                for name, detail in providers.items()
                if isinstance(detail, dict) and detail.get("blocked")
            }
        return summary

    def _runtime_facts(self) -> dict[str, Any]:
        """Canonical environment facts the model kept rediscovering the hard way.

        Seven production bash calls failed with "/usr/bin/python3: No module
        named pytest" while a 0.95-confidence memory recorded the working
        command that retrieval never returned.
        """
        root = Path(self.config.self_improvement_root or Path.cwd())
        venv_python = root / ".venv" / "bin" / "python"
        scratch = _scratch_root()
        facts: dict[str, Any] = {
            "workspace": str(root),
            "test_command": f"{venv_python} -m pytest -q" if venv_python.exists() else f"{sys.executable} -m pytest -q",
            "python": sys.executable,
            "tool_count": len(self.runner.tools),
            "state_database": f"{self.config.state_path} (query it read-only with the db tool; never guess a table name)",
            "durable_code_change": "only propose_self_improvement makes a code change durable; editing the main worktree is quarantined",
            "scratch_directory": str(scratch),
        }
        try:
            scratch.mkdir(parents=True, exist_ok=True)
        except OSError:
            facts.pop("scratch_directory", None)
        facts.update(_scratch_headroom_facts(scratch))
        # The model repeatedly queried tables that do not exist (`events` instead
        # of `event_log`, `planner_proposals` instead of `planner_attempts`), so
        # the schema is injected instead of being rediscovered by failure.
        with suppress(Exception):
            facts["tables"] = sorted(
                row[0]
                for row in self.store.connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                )
            )
        missing = [binary for binary in ("sqlite3", "jq") if shutil.which(binary) is None]
        if missing:
            facts["missing_binaries"] = missing
        return facts

    def _cosmetic_streak(self) -> dict[str, Any]:
        """Read the self-improvement registry for a run of cosmetic changes."""
        root = self.config.self_improvement_root or Path.cwd()
        try:
            manager = SelfImprovementManager(root, state_dir=Path(self.config.state_path).parent)
            return manager.cosmetic_streak()
        except Exception as exc:
            log.debug("cosmetic streak check failed: %s", exc)
            return {"streak": 0}

    def _worktree_state(self) -> dict[str, Any]:
        """Report modified tracked files at wake, before any work is chosen.

        The dirty-worktree refusal used to arrive ten steps into a proposal; the
        organism now knows the state of its own tree before it starts.
        """
        root = Path(self.config.self_improvement_root or Path.cwd())
        if not (root / ".git").exists():
            return {}
        # Own the debris before reading the tree: a lock left by a killed refresh refuses
        # every later write, and nothing under .git/ can be cleared from inside the
        # organism's own bash (hard-denied) or through sudo (NoNewPrivileges on the unit).
        swept = clear_stale_index_lock(root)
        if swept is not None:
            log.warning("cleared a stale git index lock before the worktree check: %s", swept)
        try:
            completed = read_only_git(["status", "--porcelain", "--untracked-files=no"], root)
        except (OSError, subprocess.SubprocessError):
            return {}
        if completed.returncode:
            return {}
        files = [line[3:].strip().strip('"') for line in completed.stdout.splitlines() if line.strip()]
        if not files:
            return {"dirty": False}
        return {
            "dirty": True,
            "files": files[:20],
            "count": len(files),
            "note": "modified tracked files block a proposal and are quarantined; revert or quarantine them before proposing",
        }

    def _auto_quarantine_worktree(self, run_id: str) -> list[str]:
        """Preserve and clean a dirty main worktree before new work is chosen.

        Tracked edits left by a prior episode block ``propose_self_improvement``
        and used to be cleaned only as a side effect of a proposal, so an episode
        that never proposed left the tree dirty across wakes. ``quarantine`` moves
        the edits under ``state/quarantine`` and restores the tracked files; the
        untracked sweep runs too, because scratch left in the tree (measured:
        7 report files, two ``.bak`` copies and four prototype modules) is the
        other half of the same pollution. A non-git root or a git failure heals
        nothing rather than failing the cycle.
        """
        # The heal owns only the root it was explicitly given. A reactor with no
        # self-improvement root must not quarantine whatever directory the
        # process happens to run in: a test run inside this repository put the
        # developer's own edits into quarantine and reverted them.
        if not self.config.self_improvement_root:
            return []
        root = Path(self.config.self_improvement_root)
        if not (root / ".git").exists():
            return []
        state_dir = Path(self.config.state_path).parent
        try:
            relative_state = state_dir.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            relative_state = ""
        # When the database sits at the repo root, every untracked file is next
        # to the state and none may be swept; a nested state/ is excluded by the
        # manager already, and its relative name protects a relocated one.
        include_untracked = relative_state not in ("", ".")
        exclude = [relative_state] if include_untracked else []
        try:
            manager = SelfImprovementManager(root, state_dir=Path(self.config.state_path).parent)
            manager.set_store(self.store)
            healed = manager.quarantine_dirty_worktree(include_untracked=include_untracked, exclude=exclude)
        except Exception as exc:
            log.warning("worktree auto-quarantine failed: %s", exc)
            return []
        if healed:
            self.store.append_event(
                "worktree_auto_quarantined",
                {"files": healed[:20], "count": len(healed)},
                run_id,
            )
        return healed

    def _reboot_outcome(self, expected_commit: str | None = None) -> dict[str, Any]:
        """Report how the organism's own last promotion ended.

        An open window is reported as ``in_progress``, and the promoted commit
        is checked against the tree actually running. Measured on
        the live event log: of 81 promotions carrying a restart, 55 produced
        no reboot_observation row at all and only 2 ever produced a terminal
        one, yet 80 of 108 run envelopes carried the "verify the promoted
        self-improvement after reboot" hint. The window was durable but
        anonymous, so every cycle paid a re-verification it could not answer
        from state.

        ``RebootGuard.begin`` now writes ``active`` explicitly, which is what
        makes the ``in_progress`` branch reachable: before that, an open guard
        had no ``active`` key, so the branch could never fire and the organism
        was never told a promotion was mid-window. ``head`` is read from the
        same worktree the proposal path uses, so a ``stale`` window -- the
        guard naming a commit the tree has moved past -- is visible rather than
        inferred by re-checking git by hand each cycle.
        """
        state_dir = Path(self.config.state_path).parent
        guard_path = state_dir / "reboot-guard.json"
        try:
            guard = json.loads(guard_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(guard, dict):
            return {}
        if guard.get("completed_at"):
            outcome = "accepted"
        elif guard.get("rolled_back"):
            outcome = "rolled_back"
        elif guard.get("failed"):
            outcome = "health_failed"
        elif guard.get("active"):
            outcome = "in_progress"
        else:
            return {}
        result: dict[str, Any] = {
            "outcome": outcome,
            "proposal_id": guard.get("proposal_id"),
            "commit": guard.get("commit"),
            "healthy_cycles": guard.get("healthy_cycles"),
        }
        cycles = guard.get("window_cycles")
        if isinstance(cycles, int) and not isinstance(cycles, bool):
            result["window_cycles"] = cycles
        head = self._head_commit()
        if head:
            result["head"] = head
        # ``expected_commit`` lets a caller ask about a window that is being
        # opened right now: at that moment the row read above still describes
        # the previous window, so the commit under test has to be named by the
        # caller. ``result["commit"]`` keeps naming the row it actually read.
        row_commit = str(guard.get("commit") or "")
        commit = str(expected_commit or row_commit)
        if expected_commit and expected_commit != row_commit:
            result["promotion_commit"] = expected_commit
        if commit and head:
            # Equality is what "live" means here; ancestry is deliberately
            # not decided in this observation, because a later promotion
            # legitimately moves HEAD past an older accepted commit.
            result["live"] = head == commit
            if outcome == "in_progress" and head != commit:
                result["stale"] = True
        if guard.get("rollback_error"):
            result["rollback_error"] = str(guard["rollback_error"])[:500]
        return result

    def _head_commit(self) -> str:
        """The commit the worktree is on, or "" when git cannot answer.

        Reuses the same reader the rollback path uses rather than shelling out
        a second time; a non-git root or a failing git call is reported as
        "unknown" and never as a commit.
        """
        root = Path(self.config.self_improvement_root or Path.cwd())
        if not (root / ".git").exists():
            return ""
        try:
            return CheckpointManager(root).current_commit()
        except (CheckpointError, OSError, subprocess.SubprocessError):
            return ""

    def _run_per_cycle_housekeeping(self) -> None:
        """Metrics, maintenance and the judge check, on every cycle.

        These used to run only after a completed run, so a cycle that selected
        no work returned before reaching them and skipped all three. The
        stall produced no judge event, no maintenance and no metrics
        for seven hours because of that placement. Retention and decay are
        maintenance, not metrics, so they are never gated on the snapshot flag.
        Maintenance runs every cycle, not once a UTC day: the state is trimmed
        against a 24-hour window instead of a 30-day one, and the per-pass
        idempotence is carried by the data (``decayed_at`` for decay, the age
        cutoff for retention), not by a daily sidecar marker. The judge check is
        per-cycle too: a broken planner contract must not degrade silently for a
        day, and its durable alert dedup window is the rate limit.
        """
        self._project_session_archive()
        if self.config.metrics_snapshot_enabled:
            self._record_daily_metrics()
        self._close_orphan_runs()
        self._reconcile_pending_captures()
        self._run_maintenance()
        self._backup_state_daily()
        self._check_judge_health()

    def _backup_state_daily(self) -> None:
        """One verified online backup of the state database per interval.

        ``SKYNET_STATE_BACKUP=0`` disables it; ``SKYNET_STATE_BACKUP_KEEP`` is
        the number of copies retained. A backup failure is logged and evented,
        never fatal to the cycle, and the marker means a failing day retries on
        the next cycle instead of being skipped for 24 hours.
        """
        raw = os.getenv("SKYNET_STATE_BACKUP", "1").strip().casefold()
        if raw in {"0", "false", "no", "off"}:
            return
        try:
            keep = max(1, int(os.getenv("SKYNET_STATE_BACKUP_KEEP", "7")))
        except ValueError:
            keep = 7
        try:
            written = backup_if_due(self.config.state_path, keep=keep)
        except Exception as exc:
            log.warning("state backup failed: %s", exc, exc_info=True)
            with suppress(Exception):
                self.store.append_event("state_backup_failed", {"error": str(exc)[:500]})
            return
        if written is not None:
            log.info("state backup written: %s", written)

    def _session_archive_path(self) -> Path | None:
        """Resolve where the session read-model lives, or ``None`` when off."""
        configured = os.getenv("SKYNET_SESSION_ARCHIVE")
        value = configured if configured is not None else self.config.session_archive_path
        if value is None:
            return Path(self.config.state_path).with_name("sessions.sqlite3")
        return configured_archive_path(str(value), None)

    def _project_session_archive(self, *, append_only: bool = False) -> None:
        """Mirror this cycle's session rows into the append-only read-model.

        The live store prunes a run's transcript once it leaves the run-count
        window and trims the event log to a day; the WebUI needs the whole
        monologue. The projection is incremental and idempotent, and a failure
        here is recorded and swallowed -- a read-model only the owner reads must
        never break the cycle. A projection that adds a run row announces the new
        session once; the per-cycle row churn stays out of the event log.
        """
        path = self._session_archive_path()
        if path is None:
            return
        try:
            counts = project_session_archive(self.store, path, append_only=append_only)
        except Exception as exc:
            log.warning("session archive projection failed: %s", exc, exc_info=True)
            self._record_maintenance_failure("session_archive_projection", exc)
            return
        if counts.get("new_runs", 0) > 0:
            self.store.append_event("session_archived", {"new_runs": counts["new_runs"]})

    def _project_session_archive_per_step(self, _step: int = 0) -> None:
        """Project the archive during an episode, so the live session fills in.

        The per-cycle projection runs at the checkpoint, so the *running* cycle's
        session stayed empty in the WebUI for its whole life. This hook rides the
        ReAct step callback; it is throttled because the projection re-upserts the
        small tables and a step arrives every few seconds. Best-effort -- a
        read-model must never break a run -- so it delegates to the same
        failure-swallowing projection.
        """
        now = time.monotonic()
        if now - self._last_archive_projection < ARCHIVE_STEP_INTERVAL_SECONDS:
            return
        self._last_archive_projection = now
        self._project_session_archive(append_only=True)

    def _close_orphan_runs(self) -> None:
        """Close pass rows a dead process left ``running``, every cycle.

        Startup recovery (``Reactor.recover``) repairs a process that died
        between cycles; this one covers the same fault *inside* a long-lived
        process, where the watchdog signal closes the episode but leaves the
        memory or plan pass row open for the rest of the process's life.

        The bound is the watchdog window doubled: a pass whose heartbeat is
        older than that is one the watchdog itself would have killed, while a
        pass genuinely in flight can never be reached here (both call sites run
        when no pass of this cycle is open). A failure is logged and the cycle
        continues: a bookkeeping repair must never take work down.
        """
        window = max(3600.0, 2.0 * float(self.config.watchdog_timeout_seconds))
        stale_before = (utc_datetime_now() - timedelta(seconds=window)).isoformat().replace("+00:00", "Z")
        try:
            state = self.store.state()
            closed = self.store.close_orphan_running_runs(keep=state.active_run_id, stale_before=stale_before)
        except Exception as exc:
            log.warning("orphan running-row sweep failed: %s", exc, exc_info=True)
            return
        if closed:
            log.warning("closed %d orphan running row(s): %s", len(closed), closed[:10])

    def _record_daily_metrics(self) -> None:
        """Persist one reproducible snapshot per UTC day into evaluations."""
        state_dir = Path(self.config.state_path).parent
        try:
            written = metrics.record_daily_snapshot(
                self.store,
                since_days=1.0,
                registry_path=state_dir / "self-improvement-proposals.json",
                state_dir=state_dir,
            )
        except Exception as exc:
            log.warning("daily metrics snapshot failed: %s", exc, exc_info=True)
            return
        if written is None:
            return
        self.store.append_event(
            "metrics_snapshot",
            {"window_days": written.get("window_days"), "marker": metrics.daily_marker()},
        )

    def _repair_status_consistency(self) -> None:
        """Cancel unselectable task rows every cycle, not only at startup.

        The safety-net templates are passed as exclusions because they stay
        pending with a terminal fingerprint by design. ``store`` emits
        ``status_repair`` only when it actually changed a row, and a repair
        failure is logged rather than allowed to abort the cycle.
        """
        try:
            repaired = self.store.repair_status_consistency(exclude_fingerprints=SAFETY_NET_FINGERPRINTS)
        except Exception as exc:
            log.warning("per-cycle status repair failed: %s", exc, exc_info=True)
            return
        if repaired["hypotheses"] or repaired["tasks"]:
            log.info("per-cycle status repair changed rows: %s", repaired)

    def _check_judge_health(self) -> None:
        """Surface a broken planner contract to the owner instead of degrading silently.

        Runs every cycle, not once a day: the incident degraded for a
        full day, and a daily check would have stayed blind for most of it. The
        alert's durable dedup window is the rate limit, so a per-cycle check
        cannot spam the owner. It reads ``planner_attempts`` only and never
        gates retention or decay, so a degraded judge cannot stop maintenance.
        """
        try:
            check_judge_health(
                self.store,
                window=int(os.getenv("SKYNET_JUDGE_HEALTH_WINDOW", str(DEFAULT_WINDOW))),
                min_samples=int(os.getenv("SKYNET_JUDGE_HEALTH_MIN_SAMPLES", str(DEFAULT_MIN_SAMPLES))),
                threshold=float(os.getenv("SKYNET_JUDGE_HEALTH_THRESHOLD", str(DEFAULT_THRESHOLD))),
                cooldown_seconds=float(os.getenv("SKYNET_JUDGE_HEALTH_COOLDOWN_SECONDS", str(DEFAULT_COOLDOWN_SECONDS))),
                min_streak=int(os.getenv("SKYNET_JUDGE_HEALTH_REJECT_STREAK", str(DEFAULT_REJECT_STREAK))),
                # A window that reaches back before the last restart judges the
                # previous process's code: the promoted planner
                # fix could not clear the alert because the pre-fix failures
                # were still the newest rows. A missing guard yields None ("no
                # boundary"), which keeps the whole window.
                since=restart_boundary(Path(self.config.state_path).parent),
            )
        except (TypeError, ValueError) as exc:
            # A malformed env override must not crash the cycle either; the
            # watchdog itself is already guarded, this covers the parsing.
            log.warning("judge health settings invalid: %s", exc)

    def _record_maintenance_failure(self, pass_name: str, exc: BaseException) -> None:
        """Make a swallowed maintenance/retention failure durable.

        The four maintenance passes (retain/decay/compact) each catch their own
        exception and only ``log.warning``.
        The deployed unit sends the process log to journald
        (``config/deploy/skynet.service.in: StandardOutput=journal``), so a failed or
        silently-releasing pass left no durable record at all: measured on the
        live store, 0 event_log rows name any retention failure. A single
        durable event per failed pass keeps the class observable from the
        organism's own history instead of only from a probe.
        """
        try:
            self.store.append_event(
                "maintenance_failed",
                {
                    "pass": pass_name,
                    "error_class": type(exc).__name__,
                    "error": str(exc)[:500],
                },
            )
        except Exception:  # a record failure must never abort the pass
            log.warning("maintenance failure could not be recorded: %s", pass_name, exc_info=True)
    def _reconcile_pending_captures(self) -> None:
        """Give a pending memory capture a bounded lifetime.

        ``memory_capture_pending`` exists because a transient provider fault in
        the Memory Loop made ``consolidate`` return a degraded result with zero
        candidates and the loop is never retried, so a whole episode's durable
        observations used to be dropped. The pointer recorded the loss -- but
        nothing ever resolved it. Measured (generation 177, read-only on the
        live ledger): 27 pointers, 0 naming any disposition, all 27 still naming
        a resolvable snapshot and transcript, and no code path that reads
        ``snapshot_id`` or the pending ``run_id``. The pointer was permanent, so
        a fault lasting one episode left a forever-pending row and kept its
        evidence past every retention window (11.72 MB behind 25 pointers,
        generation 173).

        This pass gives it a lifetime: at most one unresolved pointer left by an
        *earlier* cycle is re-attempted through the Memory Loop. The recovery
        uses its own episode id because the degraded pass already wrote a
        zero-candidate ``memory_consolidations`` row for the original snapshot,
        and ``consolidate_versioned`` would otherwise report ``replayed`` and
        silently add nothing. A success records ``recaptured``; a second
        degradation records ``unrecoverable``; a pointer whose evidence has left
        the run-count window records ``expired``. Every disposition ends the
        pending status, so the attempt happens at most once per pointer. The
        episode that just finished is skipped: its pointer was written by this
        cycle and its fault was already observed once.
        """
        try:
            pending = self.store.pending_memory_captures(limit=1)
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            self._record_maintenance_failure("pending_memory_capture_lookup", exc)
            return
        if not pending:
            return
        row = pending[0]
        latest_started = self.store.connection.execute(
            "SELECT MAX(sequence) FROM event_log WHERE kind='run_started'"
        ).fetchone()[0]
        if latest_started is not None and int(row["sequence"]) > int(latest_started):
            return
        run_id = str(row["payload"].get("run_id") or row["run_id"])
        evidence = self.store.pending_capture_evidence(run_id)
        if evidence["snapshots"] <= 0:
            self.store.dispose_pending_memory_capture(
                run_id,
                disposition="expired" if evidence["transcript_rows"] == 0 else "unrecoverable",
                detail=f"no usable snapshot (transcript_rows={evidence['transcript_rows']})",
                keep_runs=self.config.transcript_retention_runs,
            )
            return
        try:
            snapshot = self.store.snapshot_episode(run_id)
            record = self.store.run_result(run_id) or {}
            raw_status = str(record.get("status") or RunStatus.COMPLETED.value)
            try:
                stored_status = RunStatus(raw_status)
            except ValueError:
                stored_status = RunStatus.COMPLETED
            finish = AgentRunResult(
                status=stored_status,
                report=str(record.get("report") or ""),
                steps=int(record.get("steps") or 0),
                usage_tokens=int(record.get("usage_tokens") or 0),
                failure=str(record.get("failure") or ""),
            )
            recaptured = self.memory_loop.consolidate(
                snapshot["events"],
                finish,
                self.config.system_prompt + "\n\n" + SYSTEM_MEMORY,
                runtime_log=lambda kind, event_payload, **_: self.store.runtime_log.write(kind, event_payload),
                chat_history=self.store.react_history_for_memory(run_id),
            )
        except Exception as exc:
            self._record_maintenance_failure("pending_memory_capture_recapture", exc)
            return
        evaluation = recaptured.evaluation or {}
        if str(evaluation.get("status") or "") == "degraded":
            self.store.dispose_pending_memory_capture(
                run_id,
                disposition="unrecoverable",
                detail=str(evaluation.get("error", ""))[:500],
                keep_runs=self.config.transcript_retention_runs,
            )
            return
        try:
            with self.store.transaction():
                outcome = self.store.consolidate_versioned(
                    f"recapture:{snapshot['snapshot_id']}",
                    run_id,
                    list(recaptured.memory_candidates),
                )
                self.store.dispose_pending_memory_capture(
                    run_id,
                    disposition="recaptured",
                    detail=f"memory_candidates={len(recaptured.memory_candidates)}",
                    memories=int(outcome.get("memory_count") or 0),
                    keep_runs=self.config.transcript_retention_runs,
                )
        except Exception as exc:
            self._record_maintenance_failure("pending_memory_capture_consolidation", exc)

    def _prune_retention(
        self,
        pass_name: str,
        warning: str,
        label: str,
        retention_days: int,
        prune: Any,
    ) -> None:
        """Run one retention pass, record its pruned count, and log its failures."""
        try:
            pruned = prune()
            if pruned:
                self.store.append_event(
                    "history_pruned",
                    {label: pruned, "retention_days": retention_days},
                )
        except Exception as exc:
            log.warning(warning, exc, exc_info=True)
            self._record_maintenance_failure(pass_name, exc)

    def _run_maintenance(self) -> None:
        """Retention and GC, every cycle, so the state cannot grow forever.

        The windows are short (24 hours by default): each pass keeps only the
        recent tail of the routine logs, while ``PROTECTED_EVENT_KINDS`` still
        outlives every window. Idempotence is data-driven, so running this on
        every cycle is safe: retention deletes only rows older than the cutoff,
        and ``decay_memory_confidence`` subtracts once per stale window via
        ``decayed_at``.
        """
        # A non-positive window is not "keep everything": it silently turns the
        # pass into a no-op while ``prune_event_log`` returns 0, exactly the
        # result a clean pass reports, so the deviation disappears into a
        # success. Measured over 83 generations and the 46 published reboot
        # requests: no ``SKYNET_EVENT_RETENTION_DAYS`` appears in the service
        # unit or the module defaults, so this guard has never fired here -- it
        # exists so that a generation cannot end with retention silently off.
        for name, value in (
            ("event_retention_days", self.config.event_retention_days),
            ("effect_retention_days", self.config.effect_retention_days),
            ("transcript_retention_runs", self.config.transcript_retention_runs),
        ):
            if int(value) <= 0:
                self.store.append_event(
                    "history_retention_unverified",
                    {"setting": name, "value": int(value), "reason": "non-positive retention window disables this pass"},
                )
        self._prune_retention(
            "event_log_retention",
            "event log retention failed: %s",
            "event_log",
            self.config.event_retention_days,
            lambda: self.store.prune_event_log(self.config.event_retention_days),
        )
        self._prune_retention(
            "capability_effects_retention",
            "effect ledger retention failed: %s",
            "capability_effects",
            self.config.effect_retention_days,
            lambda: self.store.prune_capability_effects(self.config.effect_retention_days),
        )
        try:
            # The curated canonical memories are the organism's constitution and
            # are seeded as ordinary searchable rows, not pins. They are immune
            # to decay so they keep existing without ever entering the prompt.
            from skynet.core.handoff import CANONICAL_MEMORIES

            decayed = self.store.decay_memory_confidence(protected_contents=CANONICAL_MEMORIES)
            if decayed["faded"] or decayed["dropped"]:
                self.store.append_event("memory_confidence_decayed", decayed)
            else:
                # A healthy pass that changes nothing and a pass that never ran
                # used to be the same zero rows and zero events. Record the idle
                # pass: always in the runtime journal (a fresh store with no
                # event_log row keeps test_reactor.py's exact kind sequence), and
                # as a durable event once a stale-eligible row exists.
                cutoff = (utc_datetime_now() - timedelta(days=1.0)).isoformat().replace("+00:00", "Z")
                eligible = int(
                    self.store.connection.execute(
                        "SELECT COUNT(*) FROM memories WHERE pinned=0 AND updated_at < ?",
                        (cutoff,),
                    ).fetchone()[0]
                )
                payload = {"faded": decayed["faded"], "dropped": decayed["dropped"], "stale_eligible": eligible}
                self.store.runtime_log.write("memory_confidence_decay_idle", payload)
                seen = self.store.connection.execute(
                    "SELECT 1 FROM event_log WHERE kind='memory_confidence_decay_idle' AND created_at >= ? LIMIT 1",
                    (cutoff,),
                ).fetchone()
                if eligible and seen is None:
                    self.store.append_event("memory_confidence_decay_idle", payload)
        except Exception as exc:
            log.warning("memory confidence decay failed: %s", exc, exc_info=True)
            self._record_maintenance_failure("memory_confidence_decay", exc)
        try:
            compacted = self.store.compact_episode_snapshots()
            if compacted["snapshots"]:
                self.store.append_event("history_compacted", compacted)
        except Exception as exc:
            log.warning("episode snapshot compaction failed: %s", exc, exc_info=True)
            self._record_maintenance_failure("episode_snapshot_compaction", exc)
        try:
            # The curated agenda's own health, every cycle. It is the one outward
            # supply that is not a safety net, and its stall is silent otherwise:
            # the valve's signal watches *suppressions*, and a valve firing happily
            # into a void looks healthy. Measured 2026-10-18 to 2026-10-21: three
            # days with the agenda empty and nothing said.
            self._alert_if_roadmap_agenda_starved()
        except Exception as exc:
            log.warning("roadmap agenda starvation check failed: %s", exc, exc_info=True)

    def _unverified_action_claims(self, run_id: str, report: str) -> list[dict[str, str]]:
        """Report `actions` that name a ledger-backed tool with no ledger row.

        Instrumentation ONLY, in the same spirit as the plan observation: it
        records a contradicted claim and never blocks, fails, or downgrades the
        run. A report is a model statement, but for the few tools that always
        leave a `capability_effects` row an absent row is evidence the action was
        narrated rather than executed -- the failure a trusted self-report cannot
        expose (arXiv:2607.22798v1's independent finish gate, arXiv:2607.13716v1's
        canonical action object).
        """
        try:
            payload = json.loads(report)
        except (TypeError, json.JSONDecodeError):
            return []
        if not isinstance(payload, dict):
            return []
        actions = payload.get("actions")
        if not isinstance(actions, list):
            return []
        claimed = self.store.run_effect_capabilities(run_id)
        findings: list[dict[str, str]] = []
        for tool in sorted(UNVERIFIED_CLAIM_TOOLS):
            # Only a claim that names the tool as the INSTRUMENT of the action
            # ("... via send_message_to_user"). A bare mention can be a plan, a
            # rationale, or a description of the tool itself; measured on the
            # live corpus, the instrument form matched 10 claims of which 9 had a
            # ledger row and the tenth was the known false claim, while a bare
            # mention flagged four truthful reports.
            pattern = UNVERIFIED_CLAIM_PATTERNS.get(tool)
            if pattern is None or not any(pattern.search(str(item)) for item in actions):
                continue
            if claimed.get(tool):
                continue
            findings.append({
                "run_id": run_id,
                "tool": tool,
                "reported_summary": str(payload.get("summary", ""))[:300],
            })
        return findings

    @staticmethod
    def _has_repository_path(changes: list[Any]) -> bool:
        """True only for a `changes` entry that names a non-scratch repo path."""
        for item in changes:
            match = _REPO_PATH_PATTERN.search(str(item))
            if match is None:
                continue
            if not _is_scratch_path(match.group(1)):
                return True
        return False

    def _main_worktree_dirty(self) -> bool:
        """Whether the repository itself has modified tracked files.

        The verifiable half of the uncaptured-changes check: a scratch prototype
        leaves the main worktree untouched, while a direct edit through ``bash``
        does not. A non-git root or a git failure is treated as "not dirty" so a
        broken probe can never reopen a finished task on its own.
        """
        root = self.config.self_improvement_root or Path.cwd()
        try:
            result = read_only_git(["status", "--porcelain", "--untracked-files=no"], root)
        except (OSError, subprocess.SubprocessError):
            return False
        if result.returncode:
            return False
        return bool(result.stdout.strip())

    def _claims_uncaptured_changes(self, run_id: str, report: str) -> bool:
        """Detect a COMPLETED report that claims repository changes nothing captured.

        Code changes are only durable through the self-improvement proposal
        workflow; a prototype edited in a scratch directory leaves the main
        worktree untouched. Only a path-like, non-scratch `changes` entry counts
        as a claim: the schema permits arbitrary strings and the instruction
        tells the model not to list prototypes, so a prose denial must not look
        like a claim. The claim must also be verifiable -- the main worktree has
        to be dirty -- so a lone path string cannot reopen a finished task.
        """
        try:
            payload = json.loads(report)
        except (TypeError, json.JSONDecodeError):
            return False
        if not isinstance(payload, dict):
            return False
        changes = payload.get("changes")
        if not isinstance(changes, list) or not self._has_repository_path(changes):
            return False
        captured = {"propose_self_improvement"}
        for event in self.store.recent_run_events(run_id, limit=None):
            if event["kind"] != "tool_result":
                continue
            result = event.get("payload", {})
            tool_name = result.get("call", {}).get("tool_name")
            if tool_name in captured and result.get("result", {}).get("ok") is True:
                return False
        return self._main_worktree_dirty()

    def _open_plan_run(self, generation: int, trigger: str) -> str:
        """Open the planning pass as a run of its own.

        Planning used to leave no pass-level row at all: a provider storm during the
        call was charged to the episode that followed, and a parse failure was visible
        only as an attempt row. The run carries the planner's own bounds, so what the
        pass cost and how it ended are one record.

        ``state.active_run_id`` is deliberately untouched: the pass runs before any
        episode exists, and making the pointer follow the phase is a later stage of
        this split, not part of the accounting.
        """
        return self._open_run(
            budget=self._plan_budget,
            kind="plan",
            phase="plan",
            event="plan_run_started",
            payload={"generation": generation, "trigger": trigger},
        )

    def _close_plan_run(self, run_id: str, *, planner_status: str, proposals: int, report: str) -> None:
        """Give the planning pass its own durable verdict.

        A pass that reached no decision -- a parse failure, a truncated reply, a
        provider error, or a call that spent its deadline -- is recorded
        ``needs_recovery`` with the planner's own status word in the report, the way
        an episode that lost its chain is. An unexpected raise is ``failed``. As with
        the memory pass, ``run_results.failure`` stays empty: that column is the fault
        ledger the provider-failure metrics read verbatim.
        """
        if planner_status == "raised":
            status = RunStatus.FAILED
        elif planner_status in {"", "invalid_response", "output_truncated", "provider_error"}:
            status = RunStatus.NEEDS_RECOVERY
        else:
            status = RunStatus.COMPLETED
        # The running totals first (the card and the stall watchdog read `runs`),
        # then the verdict row, exactly as the ReAct loop and the memory pass do.
        steps = self._planner_provider.calls
        usage_tokens = self._planner_provider.usage_tokens
        with self.store.transaction():
            self.store.touch_run(run_id, "plan", steps=steps, usage_tokens=usage_tokens)
            self.store.commit_run_result(run_id, status, report, steps, usage_tokens, "")
            self.store.append_event(
                "plan_run_finished",
                {"status": status.value, "planner_status": planner_status, "proposals": proposals, "steps": steps, "usage_tokens": usage_tokens},
                run_id,
            )
            # Soft budget check, recorded and never fatal -- the same rule the memory pass
            # follows: the provider bounds a request by size, so a pass that crosses our
            # own accounting is a fact to record, not work to kill.
            if usage_tokens > self._plan_budget.tokens:
                self.store.append_event(
                    "plan_budget_soft_exceeded",
                    {
                        "usage_tokens": usage_tokens,
                        "budget_tokens": self._plan_budget.tokens,
                        "steps": steps,
                        "budget_steps": self._plan_budget.steps,
                    },
                    run_id,
                )
            self.store.finish_run(run_id, status)

    def _run_autonomous_planning(self, state: AgentState, goals: list[dict[str, Any]], trigger: str) -> tuple[list[str], str]:
        """Run one bounded planner call as a pass with a run of its own.

        The planner's internal events (``planner_turn``, ``planner_memory_recall``,
        ``planner_exploration_directed``) hang off this run, so a planning failure and
        the episode that followed it are never one story.
        """
        plan_run_id = self._open_plan_run(state.generation, trigger)
        self._last_plan_run_id = plan_run_id
        try:
            task_ids, reason = self._autonomous_planning_pass(state, goals, trigger, plan_run_id)
        except BaseException:
            # The pass must not take the cycle down: an unexpected raise is recorded as
            # a failed pass and re-raised to the caller unchanged.
            self._close_plan_run(plan_run_id, planner_status="raised", proposals=0, report="Planning pass failed: unexpected error")
            raise
        planner_status = self.autonomous_planner.last_status
        calls = self._planner_provider.calls
        if planner_status == "completed":
            report = f"Planning pass completed: {len(task_ids)} proposal(s) accepted over {calls} model call(s)"
        elif planner_status in {"no_proposals", "all_deduplicated", "all_rejected", "no_work"}:
            report = f"Planning pass {planner_status}: nothing selectable proposed over {calls} model call(s)"
        else:
            report = f"Planning pass {planner_status or 'unknown'}: no decision reached over {calls} model call(s)"
        self._close_plan_run(plan_run_id, planner_status=planner_status, proposals=len(task_ids), report=report)
        return task_ids, reason

    def _autonomous_planning_pass(self, state: AgentState, goals: list[dict[str, Any]], trigger: str, plan_run_id: str) -> tuple[list[str], str]:
        """Run one bounded planner call and report both tasks and the reason.

        The empty list alone cannot say whether the model crashed or genuinely
        proposed nothing, so the attempt status is translated into a decision
        reason the caller records. That is what de-masks a planner failure from
        an empty portfolio.
        """
        with self.store.transaction():
            current = self.store.state()
            self.store.transition(current, LifecycleState.PLAN, reason="no ready work; autonomous planning")
        # `updated_at` is not unique (the live ledger holds a five-row group
        # sharing one stamp), and the physical row order decided ranks 18, 19,
        # 21 and 22 of this window: two ledgers holding the same 184 tasks in
        # opposite insertion orders handed the planner four different rows, and
        # when such a group straddles the 40-row PAYLOAD_TASK_WINDOW cut the two
        # builds carried different rows entirely. The stable id terminates the
        # key, so the window is a function of the corpus and not of its layout.
        tasks = [dict(row) for row in self.store.connection.execute("SELECT * FROM tasks ORDER BY updated_at DESC, task_id LIMIT 100")]
        planner_query = self._planner_memory_query(state, goals)
        memories = self.store.search_memories(planner_query, limit=20)
        # The planner's recall query is the input the planning decision is made
        # from, and until now no durable row carried it: measured on the live
        # ledger, 206 `memory_retrieval` rows describe the OTHER assembler
        # (`Reactor._memory_query`) and 0 rows of any kind carried this one. The
        # consequence is not cosmetic -- a part-order question about THIS query
        # could not be audited after the fact, so every later run rebuilt the
        # query from the StartEnvelope's `next_plan`, and the rebuild's own
        # choices change the answer. Measured this generation: at the code's own
        # per-part cap the moved order [ip,next,const,report,goal] reads h@5 0.248
        # against the shipped 0.211 on the 133-case g222 ledger, while at a
        # 200-char front cap the same order reads 0.173 -- the figure a recorded
        # verdict was published on -- and the shipped order itself reads 0.211 or
        # 0.200 depending only on which ledger copy is used. The row is written
        # here, on the calling thread, because the planner runs its provider on a
        # worker thread and the store connection is not thread-shared (the same
        # reason the `planner_turn` row is emitted here).
        self._record_planner_recall(planner_query, memories, state, goals, plan_run_id)
        previous = state.next_plan if isinstance(state.next_plan, dict) else {}
        self._planner_provider.reset()
        exploration = self._planner_exploration()
        proposals = self.autonomous_planner.generate(
            generation=state.generation,
            goals=goals,
            tasks=tasks,
            memories=memories,
            previous=previous,
            trigger=trigger,
            exploration=exploration,
            # One big Plan: the pass scouts with its read-only set (search/fetch the web,
            # read and grep this tree, consult the structural mirror, search memory, run a
            # read-only shell command) before it proposes, and its reconnaissance events
            # and budget belong to its own run.
            tools=self._plan_tools,
            run_id=plan_run_id,
        )
        if exploration is not None:
            # The directive is durable, so a later reader can tell "the planner
            # was pushed toward untried cells" from "it was not".
            with self.store.transaction():
                self.store.append_event(
                    "planner_exploration_directed",
                    {**exploration, "generation": state.generation, "trigger": trigger},
                    plan_run_id,
                )
        # Emitted here, on the calling thread, because the planner invokes its
        # provider from a worker thread and the store connection is not
        # thread-shared. One row per model call: a repaired retry leaves two.
        shape = self._planner_provider.last_shape
        if shape is not None:
            with self.store.transaction():
                self.store.append_event(
                    "planner_turn",
                    {**shape, "attempt_status": self.autonomous_planner.last_status},
                    plan_run_id,
                )
        for proposal in proposals:
            self._archive_proposal(proposal)
        status = self.autonomous_planner.last_status
        reason = {
            "invalid_response": "planner_invalid_response",
            "provider_error": "planner_provider_error",
            "output_truncated": "planner_output_truncated",
        }.get(status, "no novel work")
        return [str(item["task_id"]) for item in proposals if item.get("task_id")], reason

    def _record_planner_recall(
        self,
        query: str,
        memories: list[dict[str, Any]],
        state: AgentState,
        goals: list[dict[str, Any]],
        plan_run_id: str,
    ) -> None:
        """Write the planner's searched query durably, with the previous-outcome part measured.

        The query string is recorded verbatim because a later run must be able to
        read what was searched instead of re-deriving it: the assembler is
        sensitive to choices (the per-part front cap, the ledger copy) that change
        a part-order verdict without changing the code. ``previous_outcome_terms``
        is the count of terms the previous-outcome part actually puts INSIDE the
        recall window, measured by differencing the real query against the same
        query with that part blanked -- the same ablation the planner-recall
        analyses of generations 191-223 did by hand. On the live shapes this is
        the number that says whether the part is alive at all: it sits first in
        the list and ``MemoryStore._normalize_terms`` keeps only the LAST 24
        terms, so replaying this writer over the 181 live envelopes reports a mean
        of 0.12 added terms for it, non-zero on only 3 of them, while the parts
        after it supply the whole window.
        """
        indexable = " ".join(term.replace('"', '""') for term in MemoryStore._normalize_terms(query))
        previous_terms = 0
        for candidate in self._planner_query_without_previous_outcome(state, goals):
            previous_terms = len(
                set(MemoryStore._normalize_terms(query)) - set(MemoryStore._normalize_terms(candidate))
            )
        self.store.append_event(
            "planner_memory_recall",
            {
                "query": query,
                "query_chars": len(query),
                "query_terms_effective": len(MemoryStore._normalize_terms(query)),
                # Counted rather than assumed from the assembly: a whitespace
                # count would overstate the query the index actually ran.
                "terms": len(indexable.split()),
                "hits": len(memories),
                "previous_outcome_terms": previous_terms,
                "goal_title_terms": len(MemoryStore._document_terms(
                    str((goals[0] if goals else {}).get("title", ""))
                )),
            },
            plan_run_id,
        )

    @staticmethod
    def _planner_query_without_previous_outcome(state: AgentState, goals: list[dict[str, Any]]) -> list[str]:
        """The planner query with the previous-outcome part blanked, as a one-element list.

        Returned as a list so an unavailable previous outcome yields no candidate
        at all instead of a candidate identical to the real query, which would
        report every term as contributed by the part. The blanked candidate is
        assembled from the same parts the real query uses, in the same order, so
        the difference between the two windows is attributable to that part.
        """
        next_plan = state.next_plan if isinstance(state.next_plan, dict) else {}
        previous = next_plan.get("previous_outcome")
        if not isinstance(previous, dict):
            return []
        if not str(previous.get("report") or previous.get("summary") or ""):
            return []
        return [
            Reactor._join_query_parts(
                [
                    str(next_plan.get("initial_prompt", "")),
                    str(next_plan.get("next", "")),
                    "autonomous planning",
                    *([str(goals[0].get("title", ""))] if goals else []),
                ]
            )
        ]

    @staticmethod
    def _inbox_notifications(inbox_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Surface unanswered owner messages as notifications, not as orders.

        The organism decides what to do with each one: act with its own tools or
        reply. Nothing is consumed here and no task is created; a message stays
        in the open group until an agent turn follows it, so it repeats on the
        next wake while unanswered.
        """
        notifications: list[dict[str, Any]] = []
        for event in inbox_events:
            text = str(event.get("text", ""))
            if not text:
                payload = event.get("payload")
                if isinstance(payload, dict):
                    for key in ("text", "answer", "message"):
                        candidate = payload.get(key)
                        if isinstance(candidate, str) and candidate.strip():
                            text = candidate
                            break
            notifications.append({
                "kind": "inbox_notification",
                "event_id": str(event.get("id", "")),
                "message_kind": str(event.get("kind", "user_message")),
                "text": text[:4000],
                "note": (
                    "A new owner message since your last reply. Decide what to do with it: act with "
                    "your own tools or answer with send_message_to_user/ask_user; once you reply the "
                    "group closes. chat(groups=N) reads older exchanges."
                ),
            })
        return notifications

    def _ensure_roadmap_seed(self, *, top_up: bool = False) -> bool:
        """Re-seed the curated roadmap pool.

        Two arms share one idempotent writer (``handoff.seed``, the only writer
        of ``area='roadmap'``), so neither can duplicate a task:

        * the fallback arm (``top_up=False``) refills a genuinely empty goal
          table, instead of letting the organism sleep with nothing to do;
        * the standing arm (``top_up=True``) keeps the outward agenda turning
          while the roadmap goal is active: it hands out one round at a time, and
          only when no curated item is already pending or running. The agenda
          rotates (``handoff.ROADMAP_ROTATION_HOURS``), so an item finished today
          comes round again later; before the rotation these tasks were one-shot
          and vanished after their first pass, which left the planner harness work
          and nothing else. A *blocked* item does not suppress a top-up: the block
          stays visible in its own row, and a new open item masks nothing the
          scheduler would otherwise revive.
        """
        from skynet.core.handoff import ROADMAP_AREA, ROADMAP_GOAL_TITLE, seed, seedable_items

        # Live means active, or blocked and awaiting scheduler revival -- a
        # working state, not an empty one. Only a table with no live goal at all
        # is re-seeded, so an organism whose last goal closed still gets fresh
        # bootstrap work instead of sleeping forever. Keying on "any row" was the
        # bug: a completed goal blocked every safety net, because re-seeding was
        # refused for a table that was not literally empty.
        live_goal = self.store.connection.execute(
            "SELECT 1 FROM goals WHERE status IN ('active', 'blocked') LIMIT 1"
        ).fetchone() is not None
        if top_up:
            goal = self.store.connection.execute(
                "SELECT 1 FROM goals WHERE title=? AND status='active' LIMIT 1", (ROADMAP_GOAL_TITLE,)
            ).fetchone()
            if goal is None:
                return False
            live = self.store.connection.execute(
                "SELECT 1 FROM tasks WHERE area=? AND status IN ('pending', 'running') LIMIT 1", (ROADMAP_AREA,)
            ).fetchone()
            if live is not None:
                return False
            try:
                due = seedable_items(
                    self.store, rotation_hours=self.config.roadmap_rotation_hours, limit=1
                )
            except Exception:
                log.exception("roadmap top-up check failed; continuing without it")
                return False
            if not due:
                # The agenda has nothing to hand out: either the rest between rounds
                # (healthy, under one turn) or a stopped wheel. The stall itself is
                # reported by the per-cycle check, not from here -- this branch is
                # only reached while no round is live, so it cannot see the stuck
                # round the alarm exists to catch.
                return False
        elif live_goal:
            # A merely blocked goal is revived by the scheduler; creating roadmap
            # work here would mask it. A completed or cancelled goal is terminal
            # and does not count as live, so it never blocks the re-seed.
            return False
        root = Path(self.config.self_improvement_root or Path.cwd())
        try:
            summary = seed(
                self.store,
                root=root,
                rotation_hours=self.config.roadmap_rotation_hours,
                limit=1 if top_up else None,
            )
        except Exception:
            log.exception("roadmap re-seed failed; continuing without it")
            return False
        if not isinstance(summary, dict):
            return False
        # Any of these three is a change the caller can turn into selectable
        # work: a created task is directly selectable, a re-homed orphan is
        # selectable again, and a fresh active goal lets the planner attach
        # proposals on the next tick. `tasks_created` alone under-reported the
        # closed-goal case, where every curated fingerprint was already occupied
        # and the only useful act was re-homing the orphaned pending rows.
        return bool(summary.get("tasks_created") or summary.get("tasks_rehomed") or summary.get("goal_created"))

    def _create_planner_fallback(self, goals: list[dict[str, Any]], generation: int) -> str | None:
        goal = goals[0] if goals else None
        if not goal:
            return None
        goal_id = str(goal["goal_id"])
        existing = self.store.connection.execute(
            "SELECT task_id, status FROM tasks WHERE goal_id=? AND title LIKE ? ORDER BY created_at DESC LIMIT 1",
            (goal_id, FALLBACK_TASK_TITLE + "%"),
        ).fetchone()
        if existing and existing["status"] in {"pending", "running"}:
            return str(existing["task_id"])
        if self._fallback_repeat_blocked(generation):
            self.store.append_event(
                "planner_fallback_capped",
                {"goal_id": goal_id, "generation": generation, "window": self.config.fallback_repeat_generations},
            )
            return None
        if self._fallback_daily_capped():
            # The generation window bounds the interval, not the count. Measured on the live
            # ledger 2026-10-18/19: 17 instances of this one diagnostic in a day, 31.3M
            # tokens, 29% of the epoch's whole spend -- the largest sink in it. The cap is per
            # rolling window, read back from durable events, and a capped cycle still has the
            # outward valve and the planner's own work ahead of it.
            self.store.append_event(
                "planner_fallback_capped",
                {
                    "goal_id": goal_id,
                    "generation": generation,
                    "limit": self.config.fallback_daily_limit,
                    "window_hours": self.config.fallback_daily_window_hours,
                    "reason": "daily limit",
                },
            )
            return None
        # The previous fallback finished and the window elapsed, so a fresh
        # bounded diagnostic keeps the organism alive instead of parking it in
        # sleep. The title carries the generation for display, but the
        # fingerprints are the stable template identity: a churning fingerprint
        # was why the same diagnostic could be recreated without limit.
        title = f"{FALLBACK_TASK_TITLE} [generation {generation}]"
        hypothesis, structural = _FALLBACK_FINGERPRINTS
        with self.store.transaction():
            task_id = self.store.add_task(
                title,
                goal_id=goal_id,
                expected_new_fact=FALLBACK_EXPECTED_FACT,
                hypothesis_fingerprint=hypothesis,
                structural_fingerprint=structural,
                area="recovery",
            )
            self.store.append_event(
                "planner_fallback_created",
                {"task_id": task_id, "goal_id": goal_id, "generation": generation, "reason": "planner produced no ready task"},
            )
        return task_id

    def _fallback_daily_capped(self) -> bool:
        """Whether the bounded diagnostic has already been minted its fill for this window.

        The generation window above bounded the interval, not the count, so with ~80
        generations a day the same self-diagnosis could be recreated every few minutes -- 17
        instances and 29% of an epoch, measured 2026-10-18/19. The count is read back from the
        durable creation events, so it survives a restart without a new column.
        """
        limit = int(self.config.fallback_daily_limit)
        if limit <= 0:
            return False
        since = (utc_datetime_now() - timedelta(hours=self.config.fallback_daily_window_hours)).isoformat().replace("+00:00", "Z")
        row = self.store.connection.execute(
            "SELECT COUNT(*) FROM event_log WHERE kind='planner_fallback_created' AND created_at >= ?",
            (since,),
        ).fetchone()
        return int(row[0] if row else 0) >= limit

    def _fallback_repeat_blocked(self, generation: int) -> bool:
        """Whether the bounded diagnostic fallback is inside its repeat window.

        The generation is read back from the durable creation event, so the cap
        survives a restart and needs no extra task column. A missing or
        unreadable event means no recent fallback, which is the safe default:
        the safety net is allowed.
        """
        window = self.config.fallback_repeat_generations
        if window <= 0:
            return False
        row = self.store.connection.execute(
            "SELECT payload, created_at FROM event_log WHERE kind='planner_fallback_created' ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return False
        try:
            last_generation = int(json.loads(row["payload"]).get("generation"))
        except (TypeError, ValueError, json.JSONDecodeError):
            return False
        if generation - last_generation >= window:
            return False
        # The generation counter is frozen while no work is selected, so a
        # generation-only window would never expire and the safety net would be
        # locked out for good. Expire the cap by wall clock as well, or fail
        # open if the timestamp is unreadable -- the safety net must not be
        # silenceable by a bad event row.
        try:
            last = datetime.fromisoformat(str(row["created_at"]).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return False
        return (utc_datetime_now() - last).total_seconds() < self.config.fallback_repeat_seconds

    def _plan_select(self) -> tuple[PortfolioPlanner, dict[str, Any] | None]:
        """Compute a portfolio decision without writing it yet.

        The reactor records it once the autonomous planner outcome is known, so
        one cycle produces one decision whose reason is accurate.

        The valence channel is charged once per selection, from the same window
        the charge and the reader share (``StateStore.charge_affect_valence``),
        and the reading tilts the exploration threshold through
        ``valence_tilt``. The channel influences the ONE actuator that already
        existed and is inert by construction: a window with no finished runs
        leaves the threshold at ``planner_epsilon`` exactly, so a fresh or
        disabled channel cannot change a single decision.
        """
        charge = self.store.charge_affect_valence(window=self.config.affect_valence_window)
        planner = PortfolioPlanner(
            self.store,
            epsilon=self.config.planner_epsilon,
            hypothesis_ttl_days=self.config.hypothesis_ttl_days,
            cell_scarcity_weight=self.config.cell_scarcity_weight,
            outward_weight=self.config.outward_weight,
            valence=(float(charge["valence"]), int(charge["draws"])),
            tilt_weight=self.config.affect_valence_tilt_weight,
        )
        return planner, planner.select(record=False)

    def _select_work(self) -> dict[str, Any] | None:
        planner, work = self._plan_select()
        planner.record_decision()
        return work

    def _request_self_improvement_restart(self, deferred_restart: dict[str, Any]) -> None:
        """Request a process restart after a completed promotion, without failing the cycle.

        The reboot request file written during promotion stays on disk, so a
        missed call is recoverable: the supervisor observes a pending request
        with no open window on the next cycle and retries the restart. Repeated
        failures escalate through a durable event counter and an outbox alert
        instead of being swallowed.
        """
        if self._self_improvement_restart is None:
            with self.store.transaction():
                self.store.append_event("restart_skipped", {"reason": "no restart callback configured", **deferred_restart})
            return
        try:
            self._self_improvement_restart()
        except Exception as exc:
            self.store.record_restart_failure(
                proposal_id=str(deferred_restart.get("proposal_id", "")),
                commit=str(deferred_restart.get("commit", "")),
                error=str(exc),
                limit=self.config.restart_failure_limit,
                source="reactor",
            )

    def set_self_improvement_health(self, health_check: Any) -> None:
        tool = self.runner.tools.get("propose_self_improvement")
        if isinstance(tool, SelfImprovementTool):
            tool.health_check = health_check

    def set_self_improvement_reviewer(self, reviewer: Any) -> None:
        tool = self.runner.tools.get("propose_self_improvement")
        if isinstance(tool, SelfImprovementTool):
            tool.manager.set_semantic_reviewer(reviewer)

    def set_self_improvement_restart(self, restart: Any) -> None:
        self._self_improvement_restart = restart

    def set_stop_event(self, stop_event: Any) -> None:
        """Let a blocking owner-dialogue wait end when the process stops.

        The event is also remembered so a ``WatchdogTimeout`` delivered to
        ``tick`` can tell a clean owner shutdown (``owner_stop``) from a real
        stale-run watchdog (``watchdog_timeout``).
        """
        self._stop_event = stop_event
        tool = self.runner.tools.get("ask_user")
        if isinstance(tool, AskUserTool):
            tool.set_stop_event(stop_event)

    @staticmethod
    @contextmanager
    def _defer_watchdog_signal() -> Iterator[None]:
        """Keep interrupt signals pending until the durable accounting commits.

        A watchdog or shutdown signal that lands in the middle of the post-run
        transaction would roll back memory consolidation, criteria evaluation,
        task updates, and the checkpoint. Deferring the signal keeps that work
        atomic; the signal is delivered right after the transaction commits.
        """
        if current_thread() is not main_thread():
            yield
            return
        deferred = {signal.SIGALRM, signal.SIGTERM, signal.SIGINT}
        try:
            signal.pthread_sigmask(signal.SIG_BLOCK, deferred)
        except (AttributeError, OSError, ValueError):
            yield
            return
        try:
            yield
        finally:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, deferred)

    def watchdog(self) -> bool:
        """Mark a run stale when its durable heartbeat exceeded the watchdog window."""
        if not self._run_lock.acquire(blocking=False):
            return False
        try:
            cutoff = (utc_datetime_now() - timedelta(seconds=self.config.watchdog_timeout_seconds)).isoformat().replace("+00:00", "Z")
            run_id = self.store.stale_active_run(cutoff)
            if run_id is None:
                return False
            self._interrupt_run(run_id, "watchdog_timeout")
            return True
        finally:
            self._run_lock.release()

    def _interrupted_report(self, run_id: str, sentence: str, reason: str) -> str:
        """Name the work an interrupted episode had already executed.

        An interrupt happens while the ReAct loop is running, so its in-memory
        message history dies with the process: ``ReActRunner._succeeded_tool_names``
        -- the carrier every early exit inside the loop uses -- cannot be reached
        from here. The episode's own durable rows can be, and they are the same
        evidence under the same predicate, so the carrier is rebuilt on
        ``StateStore.run_executed_tool_names``.

        Measured on the live ledger (read-only, generation 238): 5 of 221 runs
        are ``interrupted`` (4 ``owner_stop``, 1 ``watchdog_timeout``) and each
        stored the bare 50- or 63-character sentence as its ``run_results.report``
        while its events held 9, 15, 20, 42 and 56 successful tool results -- 142
        in total, the count the run's own ``capability_effects`` rows with
        ``status='applied'`` independently confirm, and not one of them named in
        any report. This is the fifth and sixth site of the erasure class closed
        inside ``skynet/react.py`` (time budget, step budget, harness stop,
        unreadable finish, provider death, deferred restart).

        Only the report changes. The run's status, its ``failure`` label and the
        ``owner_stop``/``watchdog_timeout``/``process_restart`` distinction are
        untouched, and an episode that executed nothing keeps the bare sentence
        verbatim -- the same control every other carrier site uses.
        """
        executed = self.store.run_executed_tool_names(run_id)
        if not executed:
            return sentence
        report = json.dumps(
            {
                "status": "INTERRUPTED",
                "summary": (
                    f"{sentence} {len(executed)} tool call(s) had already executed, so their "
                    "evidence is kept in this report instead of being discarded."
                ),
                "evidence": [f"executed tool: {name}" for name in executed],
                "actions": [f"tool call: {name}" for name in executed],
                "changes": [],
                "tests": [],
                "blocker": f"the {reason} interrupt ended the episode before it returned a Finish Report",
                "next_hypothesis": "retry the interrupted episode; the work it already ran is listed above",
            },
            ensure_ascii=False,
        )
        self.store.append_event(
            "finish_evidence_carried",
            {"tool_calls": len(executed), "tools": executed[:20], "reason": reason, "site": "reactor.interrupt"},
            run_id,
        )
        return report

    def _interrupt_run(self, run_id: str, reason: str) -> None:
        with self.store.transaction():
            state = self.store.state()
            if state.active_run_id != run_id:
                return
            self.store.finish_run(run_id, RunStatus.INTERRUPTED)
            usage = self.store.run_usage(run_id)
            report = self._interrupted_report(run_id, "Run interrupted by the harness before a Finish Report.", reason)
            self.store.commit_run_result(run_id, RunStatus.INTERRUPTED, report, usage["steps"], usage["usage_tokens"], reason)
            # The clean owner shutdown and the stale-run watchdog share this
            # path but are not the same event. An unknown reason keeps the old
            # kind so a caller that only knows "interrupted" stays auditable.
            payload = {"run_id": run_id, "reason": reason}
            if reason == "owner_stop":
                self.store.append_event("owner_stop", payload, run_id)
            else:
                self.store.append_event("watchdog_timeout", payload, run_id)
            state.active_run_id = None
            self.store.transition(state, LifecycleState.RECOVERING, run_id=run_id, reason=reason)
            state.next_plan = {**state.next_plan, "recovery": {"reason": reason, "run_id": run_id}}
            self.store.set_state(state)

    def interrupt_stale_run(self, *, reason: str = "watchdog_timeout", force: bool = False) -> RunStatus | None:
        """Interrupt the active run from the watchdog boundary.

        Unlike :meth:`watchdog`, this is safe to call while ``tick()`` is
        blocked inside a tool call (from a SIGALRM handler): it does not touch
        the run lock. Unless ``force`` is set, the run is only interrupted when
        its durable heartbeat is actually stale.
        """
        state = self.store.state()
        run_id = state.active_run_id
        if run_id is None:
            return None
        if not force:
            cutoff = (utc_datetime_now() - timedelta(seconds=self.config.watchdog_timeout_seconds)).isoformat().replace("+00:00", "Z")
            if self.store.stale_active_run(cutoff) != run_id:
                return None
        self._interrupt_run(run_id, reason)
        return RunStatus.INTERRUPTED

    def recover(self) -> None:
        """Mark an interrupted run and preserve its bounded episode for recovery."""
        with self.store.transaction():
            state = self.store.state()
            if state.active_run_id is not None:
                interrupted_run_id = state.active_run_id
                episode = self.store.recent_run_events(interrupted_run_id, limit=None)
                classification = self.store.classify_recovery(interrupted_run_id)
                recovery_status = RunStatus.NEEDS_RECOVERY if classification["status"] == "result_committed" else RunStatus.INTERRUPTED
                self.store.finish_run(interrupted_run_id, recovery_status)
                usage = self.store.run_usage(interrupted_run_id)
                self.store.commit_run_result(
                    interrupted_run_id,
                    recovery_status,
                    self._interrupted_report(
                        interrupted_run_id,
                        "Run interrupted by a process restart before a Finish Report.",
                        "process_restart",
                    ),
                    usage["steps"],
                    usage["usage_tokens"],
                    "process_restart",
                )
                started_event = next((event for event in episode if event["kind"] == "run_started"), None)
                if started_event and isinstance(started_event["payload"].get("pending_work"), list):
                    for work in started_event["payload"]["pending_work"]:
                        task = work.get("task") if isinstance(work, dict) else None
                        if isinstance(task, dict) and isinstance(task.get("task_id"), str):
                            self.store.apply_task_updates([{"task_id": task["task_id"], "status": "pending"}], run_id=interrupted_run_id)
                self.store.append_event(
                    "run_interrupted",
                    {"reason": "process_restart", "episode_events": len(episode), "classification": classification},
                    interrupted_run_id,
                )
                state.next_plan = {
                    **state.next_plan,
                    "recovery": {
                        "reason": "process_restart",
                        "run_id": interrupted_run_id,
                        "episode_event_count": len(episode),
                        "episode_snapshot_id": self.store.snapshot_episode(interrupted_run_id)["snapshot_id"],
                        "classification": classification,
                    },
                }
            # A pass that died with the process is nobody's active run: only the
            # episode is tracked in ``state.active_run_id`` (see
            # ``_open_memory_run``), so a memory or plan row killed by a watchdog
            # signal, an owner stop or a kill used to stay ``running`` forever.
            # Measured 2026-11-29: ``07aa87ab`` (kind=memory, opened 2026-10-29,
            # 0 steps, 0 events) sat ``running`` for a month and no reader could
            # see it. ``keep`` protects the episode repaired just above.
            closed = self.store.close_orphan_running_runs(keep=state.active_run_id)
            if closed:
                log.warning("closed %d orphan running row(s) at recovery: %s", len(closed), closed[:10])
            state.active_run_id = None
            self.store.transition(state, LifecycleState.RECOVER, run_id=state.active_run_id, reason="process restart recovery")

    # `MemoryStore._normalize_terms` keeps only the *last* `_MAX_QUERY_TERMS`
    # (24) normalized terms, so a long `next_plan["initial_prompt"]` (measured at
    # 4342 characters in the live envelope) silently evicted the goal and task
    # words: on the live selected task d2277e5e the searched terms were the
    # previous run's pytest bookkeeping and `replace`, `fixed`, `planner`,
    # `memory` and `roadmap` never reached the index. Each part is capped by its
    # term budget so the situation-defining parts (goal, autonomous planning,
    # next step, initial prompt) retain their terms in the 24-term window.
    _MEMORY_QUERY_PART_CHARS = 300  # retained for _memory_query compatibility

    @staticmethod
    def _cap_terms(text: str, max_terms: int, context: str | None = None) -> str:
        """Return text capped to at most max_terms, weighted by context overlap.

        Uses MemoryStore._normalize_terms to extract terms. When context is provided,
        prefers terms that appear in both the text and the context (goal title +
        initial_prompt), implementing the ERMAR (arXiv:2503.14800) finding that
        dynamic relevance scoring based on contextual alignment improves long-context
        retrieval precision. Falls back to tail truncation when no context or no overlap.
        """
        terms = MemoryStore._normalize_terms(text)
        if len(terms) <= max_terms:
            return text
        if context:
            context_terms = set(MemoryStore._normalize_terms(context))
            # Score terms: those in context get higher priority
            scored = [(t, 2 if t in context_terms else 1) for t in terms]
            # Sort by score desc, then by original position desc (recency tiebreaker)
            scored.sort(key=lambda x: (x[1], terms.index(x[0])), reverse=True)
            selected = [t for t, _ in scored[:max_terms]]
            # Restore original order for the selected terms
            selected.sort(key=lambda t: terms.index(t))
            return " ".join(selected)
        return " ".join(terms[-max_terms:])

    @staticmethod
    def _join_query_parts(parts: list[str]) -> str:
        bounded = [str(part)[:Reactor._MEMORY_QUERY_PART_CHARS] for part in parts if part]
        return " ".join(bounded).strip()[:1000]

    @staticmethod
    def _planner_memory_query(state: AgentState, goals: list[dict[str, Any]]) -> str:
        """Derive the planner's recall query instead of searching a fixed phrase.

        The fixed string "autonomous planning next bounded work" recalled nothing
        useful about the actual situation; the goal title, the previous outcome
        and the intended next step are what the planning decision depends on.

        Which key carries the previous outcome is decided by the writer, not by
        this reader's assumption. The reactor records a run's outcome as
        ``{"report": <the run's Finish Report>, "status": <status>}`` where it
        commits the result, so asking for ``"summary"`` alone left this part
        EMPTY on every live planner call: measured over the 180 ``run_started``
        envelopes that carry a previous outcome, ``report`` is non-empty on
        180/180 and ``summary`` on 0/180. Both keys are read and the writer's
        wins, so an envelope from an older summary-only writer still works.

        The part stays first in the list. Moving it would change which memories
        are recalled on nearly every case -- measured with the key already
        repaired, blanking this part alters the 24-term window on 130/133
        labelled cases when the part is next to last and on 2/133 when it stays
        first, because the parts after it supply 23.77 terms against a window of
        24 -- and that is a separate question this fix does not answer.
        """
        from skynet.core.memory_store import _MAX_QUERY_TERMS, MemoryStore

        next_plan = state.next_plan if isinstance(state.next_plan, dict) else {}
        previous = next_plan.get("previous_outcome")
        parts: list[str] = []
        # The weight travels with its part instead of living in a positional list:
        # `report_text` and `goal_title` are only appended when they exist, so a
        # fixed `[0.15, 0.15, 0.10, 0.10, 0.50]` shifted every later weight onto
        # the wrong part and left the goal title with the report's 0.15 (measured
        # 2026-11-29: with no `previous_outcome` the goal title kept 4 of its 6
        # words and the query carried 16 terms instead of 21; with no goals it
        # carried 12 of the 24-term window). The weights are the importance of
        # the part, so they are written where the part is written.
        weights: list[float] = []
        if isinstance(previous, dict):
            report_text = str(previous.get("report") or previous.get("summary") or "")
            parts.append(report_text)
            weights.append(0.15)
        initial_prompt = str(next_plan.get("initial_prompt", ""))
        parts.append(initial_prompt)
        weights.append(0.15)
        parts.append(str(next_plan.get("next", "")))
        weights.append(0.10)
        parts.append("autonomous planning")
        weights.append(0.10)
        if goals:
            goal_title = str(goals[0].get("title", ""))
            parts.append(goal_title)
            weights.append(0.50)
        else:
            goal_title = ""

        # Compute context for ERMAR-based term weighting
        context = (goal_title + " " + initial_prompt).strip()

        # Calculate term counts for each part
        term_counts = []
        total_terms = 0
        for part in parts:
            if part:
                terms = MemoryStore._normalize_terms(part)
                count = len(terms)
                term_counts.append(count)
                total_terms += count
            else:
                term_counts.append(0)

        # Dynamic term budget adjustment: allocate based on importance weights
        # (goal_title 0.50, initial_prompt 0.15, report_text 0.15, next 0.10,
        # autonomous planning 0.10). The weights were carried with their parts
        # above; this only blends them with how much each part overlaps the
        # context.
        allocated_weights = list(weights)
        if total_terms > 0:
            # Compute relevance scores for each part (overlap with context)
            context_terms_set = set(MemoryStore._normalize_terms(context)) if context else set()
            relevance_scores = []
            for part in parts:
                if not part:
                    relevance_scores.append(0)
                else:
                    part_terms = set(MemoryStore._normalize_terms(part))
                    overlap = len(part_terms & context_terms_set)
                    relevance_scores.append(overlap)
            total_relevance = sum(relevance_scores)
            if total_relevance > 0:
                relevance_weights = [score / total_relevance for score in relevance_scores]
                # Blend fixed weights (70%) with relevance weights (30%) to preserve constant phrases
                blend_factor = 0.3
                # `strict=True` is the invariant the old positional list broke: one
                # importance for one part, always the same count.
                allocated_weights = [
                    (1 - blend_factor) * fw + blend_factor * rw
                    for fw, rw in zip(weights, relevance_weights, strict=True)
                ]

        capped_parts = []
        for i, (part, count) in enumerate(zip(parts, term_counts, strict=True)):
            if count == 0:
                # A part with no terms contributes nothing; `_cap_terms` needs no
                # fallback for it, and `total_terms` cannot be 0 here for a part
                # that has one.
                capped_parts.append("")
                continue
            weight = allocated_weights[i] if i < len(allocated_weights) else 0.10
            allocated = max(1, round(weight * _MAX_QUERY_TERMS))
            capped_parts.append(Reactor._cap_terms(part, allocated, context))

        return Reactor._join_query_parts(capped_parts)

    @staticmethod
    def _memory_query(selected_work: dict[str, Any] | None, inbox_events: list[dict[str, Any]], next_plan: dict[str, Any]) -> str:
        # `selected_work` is `task_work()`'s envelope, so the title lives under
        # `task`/`goal`; reading `selected_work["title"]` returned an empty string
        # for every task, which made the query empty and recall silently dead.
        parts: list[str] = []
        for event in inbox_events[:3]:
            text = str(event.get("text", "")).strip()
            payload = event.get("payload", {})
            if not text and isinstance(payload, dict):
                text = str(payload.get("text", ""))
            parts.append(text)
        parts.append(str(next_plan.get("initial_prompt", "")))
        parts.append(str(next_plan.get("next", "")))
        if selected_work:
            raw_task = selected_work.get("task")
            raw_goal = selected_work.get("goal")
            task: dict[str, Any] = raw_task if isinstance(raw_task, dict) else {}
            goal: dict[str, Any] = raw_goal if isinstance(raw_goal, dict) else {}
            # The acceptance criterion is the longest part and contributes the
            # most terms, but it is generic ("memory entry", "specific",
            # "recorded"): appended last it filled the whole tail-24 recall
            # window and evicted the situation words. Measured on the live
            # database, the searched terms were then acceptance boilerplate and
            # 8 of 24 matched no memory at all. The situation-defining parts go
            # last so the window keeps them, and the goal title is the very last:
            # the task title is often longer, so appending it after the goal
            # title left 0 of 66 goal-title terms inside the window.
            parts.append(str(task.get("expected_new_fact", "")))
            title = task.get("title") or goal.get("title") or selected_work.get("title", "")
            parts.append(str(title))
            # The task envelope nests the goal title under `task["goal_title"]`:
            # `pending_work[i]` carries only the keys `kind` and `task`, so the
            # former `goal.get("title", "")` appended an EMPTY string on all 66
            # live envelopes carrying a previous_outcome and the goal title never
            # reached the recall window (full goal-title set retained 0/66,
            # 39/255 individual goal terms; with this key it is 66/66 and
            # 255/255). The goal title stays the very last part so the tail-24
            # window keeps it.
            parts.append(str(task.get("goal_title") or goal.get("title", "")))
        return Reactor._join_query_parts(parts)

    def close(self) -> None:
        self.store.close()

    def _name_session(self, start: StartEnvelope, selected_work: dict[str, Any] | None) -> str | None:
        """One bounded request for a short cycle name, or ``None`` when naming is off.

        The request is best-effort (see ``skynet.core.session_title``): a dead chain, a
        timeout or an unreadable reply all yield the intention title, which the
        view falls back to, so a cycle is never delayed past the request's own
        deadline by naming it.
        """
        if not naming_enabled():
            return None
        return propose_session_title(self.provider, start.intention, selected_work)

    @staticmethod
    def _intention(selected_work: dict[str, Any] | None, next_plan: dict[str, Any]) -> dict[str, Any]:
        if selected_work:
            title = selected_work.get("task", {}).get("title") or selected_work.get("goal", {}).get("title") or "selected work"
        else:
            title = "inspect durable state and choose useful work"
        return {"title": str(title), "why_now": str(next_plan.get("initial_prompt", "continue the highest-priority work"))}

    @staticmethod
    def _success_criteria(selected_work: dict[str, Any] | None) -> list[dict[str, Any]]:
        if selected_work:
            title = selected_work.get("task", {}).get("title") or selected_work.get("goal", {}).get("title") or "selected work"
        else:
            title = "selected work"
        return [{
            "criterion": f"produce verified evidence for the selected work: {title}",
            "kind": "verified_progress",
            "required": True,
        }]
