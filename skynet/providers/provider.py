"""Provider protocols live in ``skynet.contracts`` since the framework split.

Re-exported under the historical names so every existing import and test
keeps working.
"""

from __future__ import annotations

from skynet.contracts import LLMProvider, Message, Tool, ToolSchema

__all__ = ["LLMProvider", "Message", "Tool", "ToolSchema"]
