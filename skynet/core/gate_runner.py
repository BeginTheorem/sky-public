"""Harness-owned verification stages of the self-improvement gate.

The static stages (selfcheck, compileall, import-smoke, ruff, pyright) and
their timeouts live here; SelfImprovementManager delegates to a GateRunner and
keeps its own thin wrapper methods so existing callers and test spies keep
working. A failing stage is a verdict, a missing binary is an environment
failure (fail-closed), never a silent skip.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from skynet.core.improvement_errors import SelfImprovementError

# The gate runs the whole suite now, and on a slow host with real git fixtures
# that can take minutes; the knob exists so an operator can raise it without
# editing code (the old 600s timeouts came from the model choosing one heavy test
# file as its entire gate).
TEST_COMMAND_TIMEOUT_SECONDS = float(os.getenv("SKYNET_GATE_TIMEOUT", "600"))
STATIC_STAGE_TIMEOUT_SECONDS = 300.0
GATE_STAGE_TIMEOUT_SECONDS = 120.0

# The gate must prove WHICH tree it tested. With `cwd=worktree`, `import skynet`
# resolves to the worktree, but a runner that leaves cwd out of sys.path (a
# console `pytest`, `tox`, `uv run pytest`, `--import-mode=importlib`) silently
# falls through to the editable-install finder and validates the MAIN tree while
# still returning rc=0 - a class of quiet false accepts that no log reveals.
# Import every module of the package from the worktree. A proposal can break an
# import that no test touches; pytest would still pass while the organism fails
# to start after the promotion.
GATE_IMPORT_SMOKE_SNIPPET = """
import importlib, pkgutil, skynet
mods = sorted(m.name for m in pkgutil.walk_packages(skynet.__path__, "skynet."))
errors = []
for name in mods:
    try:
        importlib.import_module(name)
    except Exception as exc:
        errors.append(f"{name}: {type(exc).__name__}: {exc}")
if errors:
    print("\\n".join(errors))
    raise SystemExit(1)
print("import-smoke-ok", len(mods), "modules")
"""

GATE_SELFCHECK_SNIPPET = (
    "import os, sys, skynet;"
    "wt = os.path.realpath(os.environ['SKYNET_PROPOSAL_WORKTREE']);"
    "src = getattr(skynet, '__file__', None) or next(iter(getattr(skynet, '__path__', [])), wt);"
    "real = os.path.realpath(src);"
    "assert real.startswith(wt + os.sep) or real.startswith(wt), "
    "'gate would test the main tree, not the proposal worktree: ' + real;"
    "print('gate-selfcheck-ok', real)"
)


class GateRunner:
    """Runs the harness-owned stages from a proposal worktree."""

    def __init__(self, runtime_log: Any | None = None) -> None:
        self.runtime_log = runtime_log

    def run_ruff_stage(self, worktree: Path) -> None:
        """The project's ruff config, run from the proposal worktree.

        Ruff discovers ``pyproject.toml`` from the worktree, so the ruleset is
        exactly what ``devtools/test.sh`` enforces locally. The tree is clean, so
        any finding is a regression: unlike the retired mypy stage there is no
        baseline. An absent binary is a broken gate environment and refuses the
        proposal (fail-closed), never a silent skip.
        """
        executable = Path(sys.executable).parent / "ruff"
        if not executable.exists():
            # A missing linter is a broken gate environment, not a free pass:
            # the gate's promise is ruff -> pyright -> pytest, and silently
            # skipping a stage would promote code the local mirror rejects.
            raise SelfImprovementError(
                "gate stage ruff could not run: ruff is not installed in the gate environment",
                reason_code="environment_failure",
            )
        if not (worktree / "pyproject.toml").exists():
            # A minimal fixture worktree has no project config; judging it by
            # ruff's broad defaults would fail on fixture spacing, not on the
            # proposal. The real worktree always carries pyproject.toml (it is a
            # gate-protected file).
            if self.runtime_log is not None:
                self.runtime_log.write("gate_stage_skipped", {"stage": "ruff", "reason": "no pyproject.toml in the worktree"})
            return
        try:
            completed = subprocess.run(
                [str(executable), "check", str(worktree)],
                cwd=worktree, capture_output=True, text=True, check=False,
                timeout=STATIC_STAGE_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise SelfImprovementError(f"gate stage ruff could not run: {exc}") from exc
        if completed.returncode:
            output = (completed.stdout or completed.stderr)[-1500:]
            raise SelfImprovementError(f"gate stage ruff failed: {output}")

    def run_pyright_stage(self, worktree: Path, package: Path) -> None:
        """Fail on any pyright error: the editor's language server is the bar.

        pyright is a dev dependency; an absent binary is a broken gate
        environment and refuses the proposal (fail-closed). When present the
        tree is expected to be clean, so unlike mypy there is no baseline: any
        diagnostic is a regression. ``--pythonpath`` pins import resolution to
        this venv even though a proposal worktree has no ``.venv`` of its own.
        """
        executable = Path(sys.executable).parent / "pyright"
        if not executable.exists():
            raise SelfImprovementError(
                "gate stage pyright could not run: pyright is not installed in the gate environment",
                reason_code="environment_failure",
            )
        if not any(package.rglob("*.py")):
            # A minimal fixture worktree that touches only a shell script has
            # nothing to typecheck; starting pyright there spent ~6s per fixture
            # on a vacuous 0-error verdict. A real proposal worktree carries the
            # full package, so this skip cannot hide a diagnostic.
            if self.runtime_log is not None:
                self.runtime_log.write("gate_stage_skipped", {"stage": "pyright", "reason": "no python files in the package"})
            return
        try:
            completed = subprocess.run(
                [str(executable), "--pythonpath", sys.executable, str(package)],
                cwd=worktree, capture_output=True, text=True, check=False,
                timeout=STATIC_STAGE_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise SelfImprovementError(f"gate stage pyright could not run: {exc}") from exc
        if completed.returncode:
            output = (completed.stdout or completed.stderr)[-1500:]
            raise SelfImprovementError(f"gate stage pyright failed: {output}")

    def run_gate_stage(
        self,
        stage: str,
        argv: Sequence[str],
        worktree: Path,
        *,
        timeout: float = GATE_STAGE_TIMEOUT_SECONDS,
        env: dict[str, str] | None = None,
    ) -> None:
        """Run one harness-owned gate stage; a failure is a verdict, not a crash."""
        try:
            completed = subprocess.run(
                list(argv), cwd=worktree, capture_output=True, text=True,
                check=False, timeout=timeout, env=env,
            )
        except FileNotFoundError as exc:
            raise SelfImprovementError(
                f"gate stage {stage} executable is unavailable: {argv[0]!r}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise SelfImprovementError(f"gate stage {stage} timed out after {timeout:g}s") from exc
        if completed.returncode:
            output = completed.stderr[-1000:] or completed.stdout[-1000:]
            raise SelfImprovementError(f"gate stage {stage} failed: {output}")
