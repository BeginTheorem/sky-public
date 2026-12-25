"""Local verification mirror of the self-improvement gate.

The gate runs static stages (selfcheck, compileall, import-smoke) before ruff,
pyright and the full pytest suite. A local run has to reject exactly what the
gate rejects, so the import-smoke snippet is reused from
``skynet.core.self_improvement`` and the selfcheck proves that ``import skynet``
resolves to this checkout (a console ``pytest`` that falls through to an
installed copy would validate another tree while returning rc=0).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from skynet.core.self_improvement import GATE_IMPORT_SMOKE_SNIPPET, gate_suite_environment

VERIFY_SELFCHECK_SNIPPET = (
    "import os, skynet;"
    "root = os.path.realpath(os.environ['SKYNET_VERIFY_ROOT']);"
    "src = getattr(skynet, '__file__', None) or next(iter(getattr(skynet, '__path__', [])), root);"
    "real = os.path.realpath(src);"
    "assert real == root or real.startswith(root + os.sep), "
    "'local verify would test another tree, not this checkout: ' + real;"
    "print('verify-selfcheck-ok', real)"
)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[2]
    python = os.getenv("PYTHON", str(root / ".venv" / "bin" / "python"))
    ruff = os.getenv("RUFF", str(root / ".venv" / "bin" / "ruff"))
    pyright = os.getenv("PYRIGHT", str(root / ".venv" / "bin" / "pyright"))
    os.chdir(root)
    static_env = {**os.environ, "SKYNET_VERIFY_ROOT": str(root)}
    stages = (
        ("selfcheck", [python, "-c", VERIFY_SELFCHECK_SNIPPET], static_env),
        ("compileall", [python, "-m", "compileall", "-q", str(root / "skynet")], None),
        ("import-smoke", [python, "-c", GATE_IMPORT_SMOKE_SNIPPET], None),
        ("ruff", [ruff, "check", "skynet"], None),
        ("pyright", [pyright, "--pythonpath", python, "skynet"], None),
    )
    for name, command, env in stages:
        print(f"== {name} ==", flush=True)
        if subprocess.run(command, env=env, check=False).returncode:
            return 1
    if "--coverage" in args:
        print("== pytest with coverage ==", flush=True)
        env = gate_suite_environment()
        env.setdefault("COVERAGE_FILE", "/tmp/skynet.coverage")
        if subprocess.run([python, "-m", "coverage", "run", "--branch", "--source=skynet", "-m", "pytest", "-q"], env=env, check=False).returncode:
            return 1
        return subprocess.run([python, "-m", "coverage", "report", "--sort=cover"], env=env, check=False).returncode
    print("== pytest ==", flush=True)
    # Same suite environment as the gate: deployment env must not decide a code verdict.
    return subprocess.run([python, "-m", "pytest", "-q"], env=gate_suite_environment(), check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
