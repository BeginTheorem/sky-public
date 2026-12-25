"""Split from the former monolithic CoreTests suite."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

from skynet.cli import _clean_start_command as clean_start
from skynet.cli import main
from skynet.core.lock import ProcessLock
from skynet.core.store import StateStore


class CoreTests(unittest.TestCase):

    def _clean_state(self, directory):
        state = Path(directory) / "state" / "skynet.sqlite3"
        state.parent.mkdir(parents=True, exist_ok=True)
        return state

    def test_cli_clean_start_archives_state_and_restarts_services(self) -> None:
        import tarfile

        with tempfile.TemporaryDirectory() as directory:
            state = self._clean_state(directory)
            (state.parent / "runtime.jsonl").write_text("{}\n", encoding="utf-8")
            (state.parent / "money-boost.json").write_text('{"enabled": true}\n', encoding="utf-8")
            (state.parent / "skynet.lock").write_text("", encoding="utf-8")
            (state.parent / "owner-park.json").write_text('{"parked": true}\n', encoding="utf-8")
            (state.parent / "unrelated.txt").write_text("keep me\n", encoding="utf-8")
            (state.parent / "backups").mkdir()
            (state.parent / "backups" / "skynet-20261224T000000Z.sqlite3").write_bytes(b"old")
            (state.parent / "backups" / "last-backup.json").write_text('{"at": "2026-12-24T00:00:00Z"}\n', encoding="utf-8")
            for name in ("telegram-seen.json", "telegram-receipts.json", "telegram-offset.json", "webui-apply.json"):
                (state.parent / name).write_text("{}\n", encoding="utf-8")
            store = StateStore(state)
            store.close()
            actions: list[tuple[str, list[str]]] = []

            def fake(action, services):
                actions.append((action, list(services)))
                return subprocess.CompletedProcess(["systemctl", action], 0, "", "")

            with patch("skynet.cli._systemctl_action", side_effect=fake):
                code = clean_start(str(state), "skynet.service", "skynet-telegram.service", "skynet-webui.service")
            self.assertEqual(code, 0)
            self.assertEqual([action for action, _ in actions], ["stop", "enable", "start"])
            self.assertFalse((state.parent / "runtime.jsonl").exists())
            self.assertFalse((state.parent / "money-boost.json").exists())
            self.assertFalse((state.parent / "skynet.lock").exists())
            self.assertFalse((state.parent / "owner-park.json").exists())
            self.assertFalse((state.parent / "backups").exists())
            for name in ("telegram-seen.json", "telegram-receipts.json", "telegram-offset.json", "webui-apply.json"):
                self.assertFalse((state.parent / name).exists(), name)
            self.assertTrue((state.parent / "unrelated.txt").exists())
            self.assertTrue(state.exists())
            archives = list((state.parent / "archive").glob("full-reset-before-*.tar.gz"))
            self.assertEqual(len(archives), 1)
            with tarfile.open(archives[0]) as archive:
                names = archive.getnames()
            self.assertTrue(any(name.endswith("runtime.jsonl") for name in names))
            reopened = StateStore(state)
            self.assertIsNotNone(reopened.state().lifecycle)
            reopened.close()

    def test_cli_clean_start_aborts_when_stop_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = self._clean_state(directory)
            with patch("skynet.cli._systemctl_action", return_value=subprocess.CompletedProcess(["systemctl"], 3, "", "stop failed")):
                self.assertEqual(clean_start(str(state), "skynet.service", "skynet-telegram.service", "skynet-webui.service"), 3)
            self.assertFalse((state.parent / "archive").exists())

    def test_cli_reset_dispatcher_cancels_work_and_keeps_durable_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = self._clean_state(directory)
            store = StateStore(state)
            goal_id = store.add_goal("keep me", priority=1.0)
            store.add_task("pending work", goal_id=goal_id)
            store.connection.execute("INSERT INTO memories(memory_id,kind,content,confidence,source_run,updated_at) VALUES('m1','fact','durable memory',1.0,NULL,?)", ("2026-01-01T00:00:00Z",))
            store.connection.commit()
            store.close()
            with patch.object(sys, "argv", ["skynet", "--state", str(state), "reset-dispatcher"]):
                self.assertEqual(main(), 0)
            reopened = StateStore(state)
            self.assertEqual(reopened.connection.execute("SELECT status FROM tasks").fetchone()[0], "cancelled")
            self.assertEqual(reopened.connection.execute("SELECT COUNT(*) FROM goals").fetchone()[0], 1)
            self.assertEqual(reopened.connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 1)
            reopened.close()

    def test_cli_start_stop_propagate_systemctl_failure(self) -> None:
        with patch("skynet.cli._systemctl_action", return_value=subprocess.CompletedProcess(["systemctl"], 0, "", "")) as action:
            with patch.object(sys, "argv", ["skynet", "--service", "skynet.service", "start"]):
                self.assertEqual(main(), 0)
            action.assert_called_once_with("start", ["skynet.service", "skynet-telegram.service", "skynet-webui.service"])
        with patch("skynet.cli._systemctl_action", return_value=subprocess.CompletedProcess(["systemctl"], 5, "", "boom")), \
             patch.object(sys, "argv", ["skynet", "--service", "skynet.service", "stop"]):
            self.assertEqual(main(), 5)

    def _fake_supervisor(self, events, interruptions, on_interrupt=None, captured=None):
        class FakeStatus:
            value = "interrupted"

        class FakeStore:
            def append_event(self, event, *args, **kwargs):
                events.append(event)

            def state(self):
                class State:
                    active_run_id = None
                    next_wake_at = None
                    lifecycle = type("Lifecycle", (), {"value": "sleep"})()

                return State()

        class FakeReactor:
            def __init__(self):
                self.store = FakeStore()

            def set_self_improvement_restart(self, callback):
                del callback

            def set_self_improvement_health(self, callback):
                del callback

            def set_stop_event(self, stop_event):
                del stop_event

            def interrupt_stale_run(self, *, reason, force):
                interruptions.append(reason)
                if on_interrupt is not None:
                    on_interrupt()
                return FakeStatus()

        class FakeSupervisor:
            def __init__(self, *args, **kwargs):
                if captured is not None and len(args) >= 3:
                    captured["config"] = args[2]
                del kwargs
                self.reactor = FakeReactor()

            def start(self):
                if captured is not None:
                    captured["sigterm_at_start"] = signal.getsignal(signal.SIGTERM)

            def stop(self):
                pass

            def set_restart_callback(self, callback):
                del callback

            def restart_service(self, service):
                del service

            def observe_reboot(self):
                pass

            def health_check(self):
                return {"ok": True, "checks": {"provider_reachable": True}, "details": {}}

        return FakeSupervisor

    def test_cli_loop_survives_a_failing_cycle(self) -> None:
        events: list[str] = []
        stop = threading.Event()
        supervisor = self._fake_supervisor(events, [])

        def release_stop():
            # Stop only after the loop journaled the failed cycle, so the
            # assertion observes the failure path instead of racing a fixed
            # sleep against it.
            deadline = time.monotonic() + 5.0
            while "cycle_error" not in events and time.monotonic() < deadline:
                time.sleep(0.01)
            stop.set()

        threading.Thread(target=release_stop, daemon=True).start()
        with tempfile.TemporaryDirectory() as directory, patch.object(
            sys, "argv", ["skynet", "--state", str(Path(directory) / "state.sqlite3"), "--interval", "0.05", "run"]
        ), patch("skynet.cli.build_provider", return_value=object()), patch(
            "skynet.bootstrap.default_tools", return_value={}
        ), patch("skynet.cli.Supervisor", supervisor), patch(
            "skynet.cli.heartbeat_wake", side_effect=RuntimeError("boom")
        ), patch("skynet.cli.StaleRunWatchdog", MagicMock()), patch(
            "skynet.cli._stop_event", return_value=stop
        ):
            code = main()
        self.assertEqual(code, 0)
        self.assertEqual(events.count("cycle_error"), 1)

    def test_stop_event_seam_is_not_shared_with_unrelated_threads(self) -> None:
        # Regression guard: MCPStdioClient starts a stderr drain thread during
        # the same startup window as the loop. Replacing the loop's stop event
        # must not hand that event to Thread.__init__, or the worker thread's
        # own start would set the loop's stop flag.
        stop = threading.Event()
        with patch("skynet.cli._stop_event", return_value=stop):
            worker = threading.Thread(target=lambda: None, daemon=True)
            worker.start()
            worker.join(timeout=2)
        self.assertFalse(stop.is_set())

    def test_cli_sigterm_interrupts_the_running_cycle(self) -> None:
        events: list[str] = []
        interruptions: list[str] = []
        supervisor = self._fake_supervisor(events, interruptions)

        def wake_then_hang(*args, **kwargs):
            del args, kwargs
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)
            return

        started = time.monotonic()
        try:
            with tempfile.TemporaryDirectory() as directory, patch.object(
                sys, "argv", ["skynet", "--state", str(Path(directory) / "state.sqlite3"), "--interval", "0.05", "run"]
            ), patch("skynet.cli.build_provider", return_value=object()), patch(
                "skynet.bootstrap.default_tools", return_value={}
            ), patch("skynet.cli.Supervisor", supervisor), patch(
                "skynet.cli.heartbeat_wake", side_effect=wake_then_hang
            ), patch("skynet.cli.StaleRunWatchdog", MagicMock()):
                code = main()
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
        self.assertEqual(code, 0)
        # A SIGTERM is a clean owner stop, not a stale-run watchdog timeout.
        self.assertIn("owner_stop", interruptions)
        self.assertLess(time.monotonic() - started, 3.0)












    def test_cli_installs_signal_handlers_before_supervisor_start(self) -> None:
        captured: dict[str, object] = {}
        supervisor = self._fake_supervisor([], [], captured=captured)
        try:
            with tempfile.TemporaryDirectory() as directory, patch.object(
                sys, "argv", ["skynet", "--state", str(Path(directory) / "state.sqlite3"), "--once", "run"]
            ), patch("skynet.cli.build_provider", return_value=object()), patch(
                "skynet.bootstrap.default_tools", return_value={}
            ), patch("skynet.cli.Supervisor", supervisor), patch(
                "skynet.cli.heartbeat_wake", return_value=None
            ), patch("skynet.cli.StaleRunWatchdog", MagicMock()):
                code = main()
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
        self.assertEqual(code, 0)
        self.assertIsNot(captured["sigterm_at_start"], signal.SIG_DFL)
        self.assertIsNot(captured["sigterm_at_start"], signal.SIG_IGN)





    def test_cli_reset_force_stops_resets_and_restarts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = self._clean_state(directory)
            store = StateStore(state)
            store.add_task("pending work")
            store.close()
            calls = Path(directory) / "systemctl.calls"
            fake = Path(directory) / "systemctl"
            fake.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> {calls}\n", encoding="utf-8")
            fake.chmod(0o755)
            attempts = {"count": 0}
            real_acquire = ProcessLock.acquire

            def first_attempt_fails(self) -> None:
                attempts["count"] += 1
                if attempts["count"] == 1:
                    raise RuntimeError("Another SkyNet process owns the lock")
                return real_acquire(self)

            with patch.dict(os.environ, {"SKYNET_SYSTEMCTL": str(fake)}), patch.object(
                ProcessLock, "acquire", first_attempt_fails
            ), patch.object(
                sys, "argv", ["skynet", "--state", str(state), "--service", "skynet.service", "--force", "reset-dispatcher"]
            ):
                self.assertEqual(main(), 0)
            self.assertEqual(calls.read_text(encoding="utf-8").splitlines(), ["stop skynet.service", "start skynet.service"])
            reopened = StateStore(state)
            self.assertEqual(reopened.connection.execute("SELECT status FROM tasks").fetchone()[0], "cancelled")
            reopened.close()

    def test_cli_start_and_stop_include_the_telegram_and_webui_units(self) -> None:
        with patch("skynet.cli._systemctl_action", return_value=subprocess.CompletedProcess(["systemctl"], 0, "", "")) as action:
            with patch.object(sys, "argv", ["skynet", "--service", "skynet.service", "--telegram-service", "skynet-telegram.service", "start"]):
                self.assertEqual(main(), 0)
            action.assert_called_once_with("start", ["skynet.service", "skynet-telegram.service", "skynet-webui.service"])
        with patch("skynet.cli._systemctl_action", return_value=subprocess.CompletedProcess(["systemctl"], 0, "", "")) as action:
            with patch.object(sys, "argv", ["skynet", "--service", "skynet.service", "--telegram-service", "skynet-telegram.service", "stop"]):
                self.assertEqual(main(), 0)
            action.assert_called_once_with("stop", ["skynet.service", "skynet-telegram.service", "skynet-webui.service"])




    def _stub_reporting(self, renderer):
        # reporting.py is created in parallel; injecting a stub keeps this test
        # independent of its import while still exercising the render_recent call.
        import types

        import skynet

        module = types.ModuleType("skynet.core.reporting")
        cast(Any, module).render_recent = renderer
        return patch.dict(sys.modules, {"skynet.core.reporting": module}), patch.object(
            skynet, "reporting", module, create=True
        )





