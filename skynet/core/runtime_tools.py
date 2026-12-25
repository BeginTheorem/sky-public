"""Composition root for the Reactor's runtime tools.

``Reactor.__init__`` used to append its own tools (owner dialogue, sudo gate,
memory, planner record, skills, self-improvement) to the incoming tool map in
place. Assembling them here makes the tool surface an input to the reactor: a
caller can swap the owner channel, the memory module or the self-improvement
tool without editing the reactor.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from skynet.contracts import Tool
from skynet.core.dialogue import AskUserTool, ChatTool, SendMessageToUserTool
from skynet.core.memory_tool import MemoryTool
from skynet.core.plan_tool import RecordPlanTool
from skynet.core.self_improvement import SelfImprovementManager, SelfImprovementTool
from skynet.core.skills import SkillTool
from skynet.core.store import StateStore
from skynet.core.sudo_gate import SudoExecTool


def build_runtime_tools(
    store: StateStore,
    tools: Mapping[str, Tool],
    *,
    improvement_root: str | Path,
) -> dict[str, Tool]:
    """Base tools plus the runtime tools the reactor always offers."""
    runtime_tools = dict(tools)
    root = Path(improvement_root)
    if (root / ".git").exists():
        improvement_manager = SelfImprovementManager(root, state_dir=Path(store.path).parent)
        # The manager must reach the durable store so a protected-path warning
        # lands in the event log and the owner outbox, not only in the advanced
        # runtime log.
        improvement_manager.set_store(store)
        runtime_tools["propose_self_improvement"] = SelfImprovementTool(improvement_manager)
    # The owner dialogue is always available: it is how the organism asks a
    # question it cannot answer and how it reports without waiting.
    runtime_tools["ask_user"] = AskUserTool(store)
    runtime_tools["send_message_to_user"] = SendMessageToUserTool(store)
    runtime_tools["chat"] = ChatTool(store)
    # Root is reached through the owner, not through bash: the gate asks him in
    # Telegram and runs the command only on his own yes (skynet/sudo_gate.py).
    runtime_tools["sudo_exec"] = SudoExecTool(store)
    runtime_tools["memory"] = MemoryTool(store)
    runtime_tools["record_plan"] = RecordPlanTool(store)
    # Procedures live as files; the prompt carries only their index. Authoring
    # targets SKYNET_SKILLS_DIR outside the read-only repository (falling back
    # to the repo's skills/ when unset), so the tool is offered even when the
    # index is empty -- that is how the first skill gets written.
    runtime_tools["skill"] = SkillTool(root)
    return runtime_tools


__all__ = ["build_runtime_tools"]
