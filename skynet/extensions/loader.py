"""Load user extensions: Python modules that register tools on the harness.

An extension is one ``*.py`` file in the extensions directory exposing
``register(ctx)``. ``ctx`` is an :class:`ExtensionContext` with the live
``ToolRegistry`` and the active ``Settings``. Every extension runs under the
ordinary registry rules: a name collision is refused unless the extension
passes ``override=True``, and the capability vocabulary is validated at
registration, so an extension cannot smuggle a writer into the read-only
planning path by omitting its kind (an undeclared capability is ``read`` by
convention, and a declared one must be ``read`` or ``write``).

A broken extension is logged and skipped: a plugin that raises must not stop
the organism from starting. Loading is explicit (the CLI/bootstrap calls it);
nothing is imported from the environment behind the harness's back.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from skynet.core.registry import ToolRegistry

log = logging.getLogger("skynet.extensions")


@dataclass(slots=True)
class ExtensionContext:
    """What an extension may touch: the tool registry and the settings."""

    tools: ToolRegistry
    settings: Any = None
    loaded: list[str] = field(default_factory=list)


def load_extensions(directory: Path | str | None, context: ExtensionContext) -> list[str]:
    """Execute ``register(ctx)`` from every ``*.py`` in ``directory``.

    Files are loaded in sorted order for determinism. Returns the module names
    that registered without error; a file without a callable ``register`` or
    one that raises is logged and skipped.
    """
    if directory is None:
        return []
    root = Path(directory)
    if not root.is_dir():
        return []
    loaded: list[str] = []
    for path in sorted(root.glob("*.py")):
        if path.name.startswith("_"):
            continue
        module_name = f"skynet_extension_{path.stem}"
        try:
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                log.warning("extension %s has no importable spec; skipped", path.name)
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            register = getattr(module, "register", None)
            if not callable(register):
                log.warning("extension %s has no register(ctx) callable; skipped", path.name)
                continue
            register(context)
        except Exception:
            log.warning("extension %s failed to load; skipped", path.name, exc_info=True)
            continue
        loaded.append(path.stem)
        context.loaded.append(path.stem)
    return loaded
