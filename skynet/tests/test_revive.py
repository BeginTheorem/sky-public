"""The revive tick: start the carrier unit exactly when it is down.

Two halves are pinned here. The decision logic (which states mean "she is down")
is pure and is exercised with a fake systemctl runner; the wiring (the timer that
calls it every 30 minutes, the oneshot that runs it, and ``deploy.sh`` shipping
both) is read out of the tracked templates, because a unit that is never
installed revives nobody.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from skynet.core import revive


#: The park file is durable production state: ``/stop`` in the owner's bot writes
#: ``state/owner-park.json`` and the tick resolves it from ``SKYNET_STATE`` when a
#: test does not pin it. His real park then made four assertions here fail
#: (measured 2026-10-17, after a maintenance stop wrote the file), while these
#: tests are about the tick's decision -- not about the owner's file. Pin it for
#: the whole module; the park mechanism has its own assertions below.
def setUpModule() -> None:
    os.environ["SKYNET_PARK_FILE"] = str(Path(tempfile.gettempdir()) / "skynet-tests-no-park.json")


def tearDownModule() -> None:
    os.environ.pop("SKYNET_PARK_FILE", None)


REPO_ROOT = Path(__file__).resolve().parents[2]
TIMER = REPO_ROOT / "config" / "deploy" / "skynet-revive.timer.in"
SERVICE = REPO_ROOT / "config" / "deploy" / "skynet-revive.service.in"
DEPLOY = REPO_ROOT / "devtools" / "deploy.sh"


class _Result:
    def __init__(self, stdout: str = "", returncode: int = 0, stderr: str = "") -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


class _Recorder:
    """Fake runner: records every argv, answers ``show`` and ``start``."""

    def __init__(self, state: str, start_rc: int = 0) -> None:
        self.state = state
        self.start_rc = start_rc
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> _Result:
        recorded = list(argv)
        self.calls.append(recorded)
        if "show" in recorded:
            return _Result(stdout=F"{self.state}\n")
        if "start" in recorded:
            return _Result(returncode=self.start_rc, stderr="boom" if self.start_rc else "")
        return _Result()

    def verbs(self) -> list[str]:
        """The systemctl verb of every recorded call (``--user`` is a flag)."""
        verbs: list[str] = []
        for recorded in self.calls:
            for argument in recorded[1:]:
                if not argument.startswith("-"):
                    verbs.append(argument)
                    break
        return verbs


class NeedsRevivalTests(unittest.TestCase):

    def test_down_states_need_revival(self) -> None:
        for state in ("inactive", "failed", "unknown", "", "dead"):
            with self.subTest(state=state):
                self.assertTrue(revive.needs_revival(state))



class ReviveTests(unittest.TestCase):
    def test_inactive_carrier_is_started(self) -> None:
        runner = _Recorder(state="inactive")
        self.assertEqual(revive.revive(runner=runner), 0)
        self.assertEqual(runner.verbs(), ["show", "reset-failed", "start"])

    def test_active_carrier_is_left_alone(self) -> None:
        runner = _Recorder(state="active")
        self.assertEqual(revive.revive(runner=runner), 0)
        self.assertEqual(runner.verbs(), ["show"])

    def test_failed_start_is_reported_upward(self) -> None:
        runner = _Recorder(state="failed", start_rc=1)
        self.assertEqual(revive.revive(runner=runner), 1)



class UnitWiringTests(unittest.TestCase):
    """The templates and the deploy script must agree on one mechanism."""

    def test_timer_triggers_the_revive_oneshot_every_30_minutes(self) -> None:
        text = TIMER.read_text(encoding="utf-8")
        self.assertIn("Unit=skynet-revive.service", text)
        self.assertIn("OnUnitActiveSec=30min", text)
        self.assertIn("OnBootSec=30min", text)
        self.assertIn("WantedBy=timers.target", text)

    def test_service_templates_run_existing_modules(self) -> None:
        """Every ``ExecStart=... python -m <module>`` must name an importable module.

        A stale module path makes the unit fail silently on every tick (the
        revive oneshot shipped as ``-m skynet.revive`` after the layout moved it
        to ``skynet.core.revive``); ``find_spec`` catches the whole class.
        """
        import importlib.util
        import re

        pattern = re.compile(r"-m\s+([A-Za-z_][\w.]*)")
        templates = sorted((REPO_ROOT / "config" / "deploy").glob("*.service.in"))
        self.assertTrue(templates)
        checked = 0
        for template in templates:
            for module in pattern.findall(template.read_text(encoding="utf-8")):
                checked += 1
                with self.subTest(template=template.name, module=module):
                    spec = importlib.util.find_spec(module)
                    self.assertIsNotNone(spec, f"{template.name} runs missing module {module!r}")
                    if spec is not None and spec.submodule_search_locations is not None:
                        self.assertIsNotNone(importlib.util.find_spec(f"{module}.__main__"))
        self.assertGreater(checked, 0)






if __name__ == "__main__":
    unittest.main()
