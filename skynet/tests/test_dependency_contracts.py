"""Hard structural invariants that are about correctness, not tidiness.

These are the layering rules AGENTS.md states as invariants. A regression here
is a design break, not a style nit, so this is a real gate. The tree is parsed
with ``ast`` rather than imported, so the check needs no third-party dependency
and cannot be fooled by import side effects.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
import unittest
from importlib.metadata import packages_distributions
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKYNET = REPO_ROOT / "skynet"
PYPROJECT = REPO_ROOT / "pyproject.toml"

# Runnable benchmark modules are intentionally not imported by the runtime; every
# other file under skynet/ must be reachable from a real entry point.
RUNNABLE_MODULES = {"recall_ablation", "recall_envelopes", "recall_scorecard"}
# Static package loaded as data by skynet.clients.webui.app, not imported as code.
STATIC_PACKAGES = {"clients.webui.assets"}


def _module_name(path: Path) -> str:
    relative = path.relative_to(SKYNET).with_suffix("")
    parts = [part for part in relative.parts if part != "__init__"]
    return ".".join(parts)


def _imported_modules(path: Path, module: str) -> set[str]:
    """All internal module names imported by ``path`` (absolute or relative)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    known = {_module_name(item) for item in SKYNET.rglob("*.py")}
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("skynet."):
                    found.add(alias.name.removeprefix("skynet."))
                    prefix = alias.name.removeprefix("skynet.")
                    while "." in prefix:
                        prefix = prefix.rsplit(".", 1)[0]
                        found.add(prefix)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                parts = module.split(".")
                if path.name != "__init__.py":
                    parts = parts[:-1]
                if node.level > 1:
                    parts = parts[: -(node.level - 1)]
                if node.module:
                    parts += node.module.split(".")
                target = ".".join(parts)
            elif node.module and node.module.startswith("skynet."):
                target = node.module.removeprefix("skynet.")
            else:
                continue
            if target in known:
                found.add(target)
            for alias in node.names:
                candidate = f"{target}.{alias.name}" if target else alias.name
                if candidate in known:
                    found.add(candidate)
    return found


def _internal_imports(path: Path) -> set[str]:
    """Top-level ``skynet`` submodules imported by ``path`` (relative or absolute)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level and node.module:
                found.add(node.module.split(".")[0])
            elif node.module and node.module.startswith("skynet."):
                parts = node.module.split(".")
                found.add(parts[-1] if parts[1] in {"core", "clients"} and len(parts) > 2 else parts[1])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("skynet."):
                    parts = alias.name.split(".")
                    found.add(parts[-1] if parts[1] in {"core", "clients"} and len(parts) > 2 else parts[1])
    return found


def _module(name: str) -> Path:
    return SKYNET / "core" / f"{name}.py"


class DependencyContractTests(unittest.TestCase):
    def test_providers_stay_leaves(self) -> None:
        """A provider must not reach into the store, the lifecycle, or the app."""
        forbidden = {"store", "reactor", "react", "cli", "memory", "self_improvement", "supervisor"}
        offenders: dict[str, list[str]] = {}
        for path in sorted((SKYNET / "providers").glob("*.py")):
            hit = _internal_imports(path) & forbidden
            if hit:
                offenders[path.name] = sorted(hit)
        self.assertEqual(offenders, {}, f"providers must not import store/reactor/...: {offenders}")

    def test_memory_does_not_import_the_store(self) -> None:
        """memory is store-free by design -- which is why it cannot emit durable events."""
        self.assertNotIn("store", _internal_imports(_module("memory")))

    def test_store_does_not_import_the_reactor(self) -> None:
        """The reactor owns the lifecycle; the store must not depend on it."""
        self.assertNotIn("reactor", _internal_imports(_module("store")))

    def test_judge_health_is_a_pure_reader(self) -> None:
        """judge_health reads planner_attempts through arguments, not imports."""
        self.assertEqual(_internal_imports(_module("judge_health")), set())

    def test_third_party_imports_are_declared_dependencies(self) -> None:
        """Every non-stdlib import must be declared in pyproject dependencies.

        A module that imports a package installed ad hoc on the server passes the
        gate there and fails in a clean checkout (identity_channel.py imported
        cryptography that nobody had declared). The distribution map turns an
        import name such as ``socks`` into its distribution ``pysocks``.
        """
        project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
        declared = {re.split(r"[<>=!~;\[\s]", item, maxsplit=1)[0].lower().replace("_", "-") for item in project["dependencies"]}
        distributions = packages_distributions()
        stdlib = sys.stdlib_module_names | {"__future__"}
        offenders: dict[str, list[str]] = {}
        for path in sorted(SKYNET.rglob("*.py")):
            if "tests" in path.parts or "__pycache__" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, ast.Import):
                    names = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module.split(".")[0]]
                for name in names:
                    if name in stdlib or name == "skynet":
                        continue
                    providers = [item.lower().replace("_", "-") for item in distributions.get(name, [])]
                    if not any(item in declared for item in providers):
                        offenders.setdefault(name, []).append(str(path.relative_to(SKYNET)))
        self.assertEqual(offenders, {}, f"undeclared third-party imports: {offenders}")

    def test_every_runtime_module_is_reachable_from_an_entry_point(self) -> None:
        """Detect orphan modules before they accumulate (scheduler/restore/identity).

        Starting from the three console-script entry points and ``__main__``,
        walk internal imports and fail if any non-benchmark module is unreachable.
        """
        modules = {_module_name(path): path for path in SKYNET.rglob("*.py") if "tests" not in path.parts and "__pycache__" not in path.parts}
        # ``clients.telegram.external_probe`` is a standalone systemd timer entry point
        # (``python -m skynet.clients.telegram.external_probe``).
        roots = {"__main__", "cli", "clients.telegram.bot", "clients.webui.app", "clients.telegram.external_probe", "core.verify"}
        reachable: set[str] = set()
        queue = sorted(roots & set(modules))
        while queue:
            name = queue.pop()
            if name in reachable:
                continue
            reachable.add(name)
            for target in _imported_modules(modules[name], name):
                if target in modules and target not in reachable:
                    queue.append(target)
        orphans = sorted(name for name in set(modules) - reachable - RUNNABLE_MODULES - STATIC_PACKAGES - {"__init__"} if name)
        # A package's __init__ is reachable when any of its modules is: imports
        # name `extensions.loader`, not the package itself.
        orphans = [name for name in orphans if not any(other.startswith(name + ".") for other in reachable)]
        self.assertEqual(orphans, [], f"orphan runtime modules not reachable from an entry point: {orphans}")


if __name__ == "__main__":
    unittest.main()
