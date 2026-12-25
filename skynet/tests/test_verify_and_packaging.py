"""Contracts for the production wheel and the local gate mirror."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = REPO_ROOT / "pyproject.toml"


class PackagingContractTests(unittest.TestCase):
    def test_the_wheel_ships_runtime_assets_and_leaves_the_tests_behind(self) -> None:
        data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
        find = data["tool"]["setuptools"]["packages"]["find"]
        self.assertEqual(find["include"], ["skynet*"])
        self.assertIn("skynet.tests*", find.get("exclude", []))
        package_data = data["tool"]["setuptools"]["package-data"]["skynet"]
        self.assertIn("core/*.sh", package_data)
        self.assertIn("clients/telegram/*.sh", package_data)
        self.assertIn("py.typed", package_data)
        self.assertTrue((REPO_ROOT / "skynet" / "py.typed").is_file())
        scripts = sorted((REPO_ROOT / "skynet" / "core").glob("*.sh"))
        self.assertTrue(scripts, "the rollback scripts moved or disappeared")
        self.assertEqual(
            [path.name for path in scripts],
            ["rollback.sh", "skynet-startup-rollback.sh"],
        )
        client_scripts = sorted((REPO_ROOT / "skynet" / "clients" / "telegram").glob("*.sh"))
        self.assertEqual([path.name for path in client_scripts], ["alert.sh"])


class VerifyMirrorTests(unittest.TestCase):
    def _run(self, **overrides: str) -> subprocess.CompletedProcess[str]:
        env = {key: value for key, value in os.environ.items() if key not in {"SKYNET_ROOT", "SKYNET_PROMPTS_DIR"}}
        env.update(overrides)
        return subprocess.run(
            [sys.executable, "-m", "skynet.core.verify"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    def test_the_mirror_runs_the_same_static_stages_in_the_same_order(self) -> None:
        result = self._run(PYTHON="/bin/true", RUFF="/bin/true", PYRIGHT="/bin/true")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        headers = [line.strip() for line in result.stdout.splitlines() if line.startswith("== ")]
        self.assertEqual(headers, ["== selfcheck ==", "== compileall ==", "== import-smoke ==", "== ruff ==", "== pyright ==", "== pytest =="])

    def test_a_failing_static_stage_stops_the_mirror_before_linters(self) -> None:
        result = self._run(PYTHON="/bin/false", RUFF="/bin/true", PYRIGHT="/bin/true")
        self.assertEqual(result.returncode, 1)
        self.assertIn("== selfcheck ==", result.stdout)
        self.assertNotIn("== ruff ==", result.stdout)


if __name__ == "__main__":
    unittest.main()
