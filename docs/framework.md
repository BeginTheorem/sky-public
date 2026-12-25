# SkyNet framework layer

SkyNet is a durable autonomous-agent harness. The framework layer exposes the
parts an integrator needs without importing the reactor implementation.

## Contracts (`skynet/contracts.py`)

- `Tool` — `name`, `capability_kind` (`read`/`write`), `schema`, `execute(arguments, idempotency_key)`.
- `LLMProvider` — `complete(messages, *, max_tokens, tools=()) -> ModelTurn`.
- `ToolSpec` — a registered tool plus its source (`builtin`, `mcp`, `extension`).
- `Storage` — re-export of `skynet.core.storage.Storage`.

## Registry and bootstrap

```python
from skynet.config import Settings
from skynet.bootstrap import build_tools
from skynet.core.registry import ToolRegistry

settings = Settings.from_env()          # reactor config + policy + extensions dir
settings.validate()                     # ConfigurationError names every bad field
tools, collisions = build_tools(
    mcp_tools,                          # name -> Tool from SKYNET_MCP_<NAME>_COMMAND
    extensions_dir=str(settings.extensions_dir) if settings.extensions_dir else None,
    settings=settings,
)
```

`ToolRegistry` rejects silent collisions (same name needs `override=True`),
validates `capability_kind`, and selects tools by capability/family
(`registry.select(capability="read")`). `build_tools` order is builtins → MCP
(renamed `mcp_<name>` on collision) → extensions → meta tools
(`describe_tool`, `invoke_tool`, `finish`).

## Extensions

`SKYNET_EXTENSIONS_DIR/*.py` each expose `register(ctx)`. `ctx` is
`ExtensionContext(tools=ToolRegistry, settings=Settings)`. A module without
`register`, a plugin that raises, or a tool that tries to shadow a builtin is
logged and skipped; capability validation still applies.

## Provider specs

`skynet/providers/specs.py` holds the declarative `ProviderSpec` table
(`enable_flags`, `default_enabled`, `paid`). `skynet/providers/__init__.py`
derives `_ENABLE_FLAGS`, `_DEFAULT_ENABLED` and `PAID_PROVIDER_NAMES` from it.

## Storage and events

`skynet/core/storage.py` defines narrow `Protocol`s (`EventStore`, `RunStore`,
`OutboxStore`, `QuestionStore`, `EffectStore`, `MemoryStoreProtocol`) and the
composite `Storage`. `StateStore` satisfies all of them; repositories live in
`skynet/core/{store,effect_store,question_store}.py`.

`skynet/core/event_bus.py` is an in-process publish/subscribe over the durable
event log:

```python
from skynet.core.event_bus import EventBus
from skynet.core.store import StateStore

bus = EventBus()
stop = bus.subscribe("proposal_validated", lambda kind, payload: print(kind, payload))
store = StateStore("state/skynet.sqlite3", event_bus=bus)
store.append_event("proposal_validated", {"proposal_id": "p1"})
stop()
```

A failing subscriber is logged and isolated; the durable `event_log` remains
the source of truth.

## Model-facing structured calls

`skynet/core/structured_call.py` is the one bounded parse-then-re-ask loop
(`MAX_MODEL_REASKS`) shared by Finish repair, the Memory Loop and the
autonomous planner. Phases supply their provider call, parser and hooks
(reconnaissance rounds, custom correction wording, events).
