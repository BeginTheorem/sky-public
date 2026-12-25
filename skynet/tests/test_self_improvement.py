"""Split from the former monolithic CoreTests suite."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest.mock import patch

from skynet.core.recovery import RebootGuard, RecoveryError
from skynet.core.self_improvement import (
    ImprovementProposal,
    SelfImprovementError,
    SelfImprovementManager,
    SelfImprovementTool,
    gate_suite_environment,
)
from skynet.tests.helpers import commit_all, git_repo


def _manager(root: Path) -> SelfImprovementManager:
    """A manager whose worktrees live inside the test root.

    The default for a repository under /tmp is the shared
    /tmp/.skynet-improvements, which a root-run organism leaves root-owned; that
    made these tests fail on the server while passing locally.
    """
    return SelfImprovementManager(root, root / "worktrees")


class CoreTests(unittest.TestCase):
    def test_gate_suite_environment_drops_service_flags_and_operator_paths(self) -> None:
        environment = {
            "OLLAMA_ENABLED": "false",
            "NVIDIA_ENABLED": "false",
            "DEEPSEEK_ENABLED": "false",
            "SKYNET_MONEY_BOOST": "true",
            "SKYNET_STATE": "~/.skynet/state/skynet.sqlite3",
            "SKYNET_WORKTREE_ROOT": "~/.skynet/worktrees",
            "SKYNET_SKILLS_DIR": "~/.skynet/skills",
            "PATH": "/usr/bin",
        }
        with patch.dict(os.environ, environment, clear=True):
            gate_env = gate_suite_environment()
        for name in (
            "OLLAMA_ENABLED",
            "NVIDIA_ENABLED",
            "DEEPSEEK_ENABLED",
            "SKYNET_MONEY_BOOST",
            "SKYNET_STATE",
            "SKYNET_WORKTREE_ROOT",
            "SKYNET_SKILLS_DIR",
        ):
            self.assertNotIn(name, gate_env)
        self.assertEqual(gate_env.get("PATH"), "/usr/bin")




    def test_proposal_budget_stops_a_run_after_the_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "module.py").write_text("value = 1\n", encoding="utf-8")
            manager = SelfImprovementManager(root)
            tool = SelfImprovementTool(manager)
            payload: dict[str, object] = {"problem": "p", "evidence": "e", "path": "module.py", "old": "value = 1", "new": "value = 2"}
            with patch.dict(os.environ, {"SKYNET_MAX_PROPOSALS_PER_RUN": "2"}), patch.object(
                manager, "propose_files", return_value={"ok": True, "proposal_id": "p"}
            ) as propose:
                self.assertTrue(tool.execute(payload, idempotency_key="b1")["ok"])
                self.assertTrue(tool.execute(payload, idempotency_key="b2")["ok"])
                blocked = tool.execute(payload, idempotency_key="b3")
                self.assertFalse(blocked["ok"])
                self.assertEqual(blocked["failure_class"], "proposal_budget")
                self.assertEqual(propose.call_count, 2)
                tool.reset_run_scope()
                self.assertTrue(tool.execute(payload, idempotency_key="b4")["ok"])


    def test_self_improvement_isolated_worktree(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            import subprocess
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
            (root / "README.md").write_text("one\n", encoding="utf-8")
            (root / "tests").mkdir()
            (root / "tests" / "__init__.py").write_text("\n", encoding="utf-8")
            (root / "tests" / "test_smoke.py").write_text("import unittest\n\nclass Smoke(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(True)\n", encoding="utf-8")
            subprocess.run(["git", "add", "README.md", "tests"], cwd=root, check=True)
            subprocess.run(["git", "commit", "-qm", "initial"], cwd=root, check=True)
            manager = SelfImprovementManager(root, root.parent / "worktrees")
            proposal = manager.propose()
            manager.apply_files(proposal, {"notes.txt": "proposal\n"})
            # A valid module: this test is about worktree isolation, and the
            # harness gate now (correctly) refuses a tree with a broken import.
            manager.apply_files(proposal, {"skynet/module.py": "value = 1\n"})
            commit = manager.validate_and_commit(proposal, ("python", "-c", "pass"))
            manager.promote(proposal, commit, {"ok": True, "verified": True})
            request = json.loads((root / "state" / "reboot-request.json").read_text(encoding="utf-8"))
            self.assertEqual(request["commit"], commit)
            self.assertEqual(request["rollback_commit"], proposal.base_commit)
            self.assertEqual(request["health"]["commit"], commit)
            self.assertTrue((root / "notes.txt").exists())
            manager.discard(proposal)
    def test_self_improvement_applies_exact_patch_and_rejects_ambiguous_anchor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
            source = root / "module.py"
            source.write_text("value = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "module.py"], cwd=root, check=True)
            subprocess.run(["git", "commit", "-qm", "initial"], cwd=root, check=True)
            manager = SelfImprovementManager(root, root.parent / "worktrees")
            proposal = manager.propose()
            manager.apply_changes(proposal, [{"path": "module.py", "operation": "replace", "old": "value = 1", "new": "value = 2"}])
            self.assertEqual((proposal.worktree / "module.py").read_text(encoding="utf-8"), "value = 2\n")
            (proposal.worktree / "module.py").write_text("value = 2\nvalue = 2\n", encoding="utf-8")
            with self.assertRaisesRegex(SelfImprovementError, "match exactly once"):
                manager.apply_changes(proposal, [{"path": "module.py", "operation": "replace", "old": "value", "new": "x"}])
            manager.discard(proposal)



    def test_orphan_sweep_never_follows_a_symlinked_child(self) -> None:
        """A symlinked child is skipped: the sweep must not delete through a link."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
            (root / "module.py").write_text("value = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "module.py"], cwd=root, check=True)
            subprocess.run(["git", "commit", "-qm", "initial"], cwd=root, check=True)
            manager = SelfImprovementManager(root, root / "worktrees")
            manager.worktree_root.mkdir(parents=True, exist_ok=True)
            victim = root / "outside" / "victim"
            victim.mkdir(parents=True)
            (victim / "keep.txt").write_text("must survive", encoding="utf-8")
            link = manager.worktree_root / "linked"
            link.symlink_to(victim, target_is_directory=True)

            removed = manager.prune_orphan_worktrees()

            self.assertEqual(removed, [])
            self.assertTrue(link.is_symlink())
            self.assertTrue((victim / "keep.txt").exists())




    def test_corrupt_patch_is_refused_as_a_damaged_payload(self) -> None:
        hypothesis = {"problem": "p", "expected_behavior": "e", "evidence": "v", "validation": "v", "rollback_condition": "r"}
        truncated = "diff --git a/module.py b/module.py\n--- a/module.py\n+++ b/module.py\n@@ -1 +1 @@\n-one\n+two"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git_repo(root)
            (root / "module.py").write_text("one\n", encoding="utf-8")
            commit_all(root, "base")
            manager = SelfImprovementManager(root, root.parent / "worktrees")
            with self.assertRaises(SelfImprovementError) as caught:
                manager.propose_files({}, ("python", "-c", "pass"), patch=truncated, metadata={"hypothesis": hypothesis})
            self.assertEqual(caught.exception.reason_code, "patch_payload_corrupt")
            self.assertIn("not terminated", str(caught.exception))

    def test_the_tool_refuses_the_removed_legacy_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manager = SelfImprovementManager(Path(directory))
            tool = SelfImprovementTool(manager)
            result = tool.execute({"files": {"notes.txt": "x\n"}, "hypothesis": {"problem": "p"}}, idempotency_key="legacy")
            self.assertFalse(result["ok"])
            self.assertEqual(result["failure_class"], "invalid_payload")
            self.assertIn("flat contract", str(result["error"]))

    def test_the_tool_refuses_undeclared_keys_including_test_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manager = SelfImprovementManager(Path(directory))
            tool = SelfImprovementTool(manager)
            payload: dict[str, object] = {"problem": "p", "evidence": "e", "path": "module.py", "old": "x", "new": "y"}
            for extra in ({"test_command": ["/bin/bash", "-c", "id"]}, {"on_dirty": "refuse"}, {"validation": "anything"}):
                result = tool.execute({**payload, **extra}, idempotency_key="extra")
                self.assertFalse(result["ok"], extra)
                self.assertEqual(result["failure_class"], "invalid_payload")
                self.assertIn("exactly five fields", str(result["error"]))
                self.assertEqual(tool._run_proposals, 0, "rejected arguments must not spend proposal budget")

    def test_reboot_guard_requires_health_window_and_explicit_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request = root / "reboot-request.json"
            request.write_text(json.dumps({"commit": "abc1234", "rollback_commit": "def1234", "proposal_id": "p1"}), encoding="utf-8")
            guard = RebootGuard(root, health_window_cycles=2)
            self.assertIsNotNone(guard.begin(request))
            self.assertEqual(guard.observe({"ok": True})["healthy_cycles"], 1)
            self.assertTrue(guard.observe({"ok": True})["completed"])

            request.write_text(json.dumps({"commit": "def4567", "rollback_commit": "abc4567"}), encoding="utf-8")
            guard.begin(request)
            with self.assertRaises(RecoveryError):
                guard.observe({"ok": False, "error": "broken"})
            rolled_back: list[str] = []
            request.write_text(json.dumps({"commit": "abc7890", "rollback_commit": "def7890"}), encoding="utf-8")
            guard.begin(request)
            result = guard.observe({"ok": False}, rolled_back.append)
            self.assertTrue(result["rolled_back"])
            self.assertEqual(rolled_back, ["def7890"])
            self.assertFalse(guard.observe({"ok": False})["active"])
    def test_reboot_guard_persists_failure_before_rollback_callback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request = root / "reboot-request.json"
            request.write_text(json.dumps({"commit": "abc1234", "rollback_commit": "def1234"}), encoding="utf-8")
            guard = RebootGuard(root)
            guard.begin(request)
            with self.assertRaisesRegex(RuntimeError, "rollback failed"):
                guard.observe({"ok": False, "error": "broken"}, lambda _commit: (_ for _ in ()).throw(RuntimeError("rollback failed")))
            persisted = json.loads((root / "reboot-guard.json").read_text(encoding="utf-8"))
            self.assertTrue(persisted["failed"])
            self.assertFalse(persisted.get("rolled_back", False))

    def test_self_improvement_proposal_automatically_promotes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
            (root / "README.md").write_text("one\n", encoding="utf-8")
            (root / "tests").mkdir()
            (root / "tests" / "__init__.py").write_text("\n", encoding="utf-8")
            (root / "tests" / "test_smoke.py").write_text("import unittest\n\nclass Smoke(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(True)\n", encoding="utf-8")
            subprocess.run(["git", "add", "README.md", "tests"], cwd=root, check=True)
            subprocess.run(["git", "commit", "-qm", "initial"], cwd=root, check=True)
            manager = SelfImprovementManager(root, root.parent / "worktrees")
            tool = SelfImprovementTool(manager, lambda: {"ok": True}, ("python", "-c", "pass"))
            result = tool.execute({"problem": "missing note", "evidence": "test fixture", "path": "notes.txt", "old": "", "new": "automatic\n"}, idempotency_key="auto-1")
            result_map = cast(dict[str, object], result)
            self.assertTrue(result_map["ok"], result_map)
            self.assertFalse(result_map["promotion_required"])
            self.assertTrue(cast(dict[str, object], result_map["promotion"])["reboot_requested"])
            record = manager._read_proposals()[str(result_map["proposal_id"])]
            manager.discard(ImprovementProposal(str(record["proposal_id"]), Path(str(record["worktree"])), str(record["base_commit"])))
    def test_self_improvement_test_timeout_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git_repo(root)
            (root / "README.md").write_text("one\n", encoding="utf-8")
            base = commit_all(root, "base")
            (root / "README.md").write_text("changed\n", encoding="utf-8")
            manager = _manager(root)
            proposal = ImprovementProposal("p", root, base)
            real_run = subprocess.run

            def timeout_unless_git(argv, *args, **kwargs):
                # The worktree must stay readable so the protected-path guard
                # runs; only the gate command itself times out.
                if isinstance(argv, (list, tuple)) and argv and str(argv[0]).endswith("git"):
                    return real_run(argv, *args, **kwargs)
                raise subprocess.TimeoutExpired("gate", 600)

            with patch("skynet.core.self_improvement.subprocess.run", side_effect=timeout_unless_git), \
                 self.assertRaisesRegex(SelfImprovementError, "timed out"):
                manager.validate_and_commit(proposal, (sys.executable, "-c", "pass"))

    def test_self_improvement_reconciles_a_rolled_back_reboot_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git_repo(root)
            (root / "a.txt").write_text("a\n", encoding="utf-8")
            base = commit_all(root, "base")
            (root / "a.txt").write_text("b\n", encoding="utf-8")
            gone = commit_all(root, "rolled-back")
            subprocess.run(["git", "reset", "--hard", base], cwd=root, check=True)
            state = root / "state"
            state.mkdir(exist_ok=True)
            (state / "self-improvement-proposals.json").write_text(json.dumps({
                "p1": {"status": "awaiting_reboot", "promoted_commit": gone, "worktree": ""},
            }), encoding="utf-8")
            (state / "reboot-guard.json").write_text(json.dumps({
                "commit": gone, "rollback_commit": base, "proposal_id": "p1",
                "failed": True, "rolled_back": True, "active": False,
            }), encoding="utf-8")
            manager = _manager(root)
            resolved = manager.reconcile_awaiting_reboot()
            self.assertEqual(resolved, [{"proposal_id": "p1", "status": "rolled_back"}])
            self.assertEqual(manager._read_proposals()["p1"]["status"], "rolled_back")





    def test_self_improvement_environment_failure_is_blocked_not_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git_repo(root)
            (root / "README.md").write_text("one\n", encoding="utf-8")
            commit_all(root, "base")
            manager = SelfImprovementManager(root, root.parent / "worktrees")
            with self.assertRaisesRegex(SelfImprovementError, "executable is unavailable"):
                manager.propose_files({}, ("/nonexistent/skynet-runner",), changes=[{"path": "README.md", "operation": "replace", "old": "one", "new": "two"}])
            record = next(iter(manager._read_proposals().values()))
            self.assertEqual(record["status"], "blocked_by_environment")
            self.assertEqual(record["failure_class"], "environment_failure")

    def test_promotion_and_reboot_require_a_passing_health_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager = _manager(root)
            proposal = ImprovementProposal("p", root / "worktree", "base")
            with self.assertRaisesRegex(SelfImprovementError, "passing health gate"):
                manager.promote(proposal, "commit", {"ok": False})
            with self.assertRaisesRegex(SelfImprovementError, "passing health gate"):
                manager.request_reboot(proposal, "commit", {"ok": False})
            self.assertFalse((root / "state" / "reboot-request.json").exists())



    def test_open_window_withholds_only_its_own_proposal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git_repo(root)
            (root / "a.txt").write_text("a\n", encoding="utf-8")
            commit = commit_all(root, "base")
            state = root / "state"
            state.mkdir(exist_ok=True)
            (state / "self-improvement-proposals.json").write_text(json.dumps({
                "p1": {"status": "awaiting_reboot", "promoted_commit": commit, "worktree": ""},
                "p2": {"status": "awaiting_reboot", "promoted_commit": commit, "worktree": ""},
            }), encoding="utf-8")
            (state / "reboot-guard.json").write_text(json.dumps({
                "commit": commit, "rollback_commit": commit, "proposal_id": "p1",
                "healthy_cycles": 1, "failed": False,
            }), encoding="utf-8")
            manager = _manager(root)
            self.assertEqual(manager.reconcile_awaiting_reboot(), [{"proposal_id": "p2", "status": "accepted"}])
            proposals = manager._read_proposals()
            self.assertEqual(proposals["p1"]["status"], "awaiting_reboot")
            self.assertEqual(proposals["p2"]["status"], "accepted")


    def test_promoting_record_recreates_lost_reboot_request(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git_repo(root)
            (root / "tracked.txt").write_text("base\n", encoding="utf-8")
            commit = commit_all(root, "base")
            state = root / "state"
            state.mkdir()
            (state / "self-improvement-proposals.json").write_text(json.dumps({
                "p1": {"status": "promoting", "commit": commit, "base_commit": commit, "worktree": ""},
            }), encoding="utf-8")
            manager = _manager(root)
            resolved = manager.reconcile_awaiting_reboot()
            self.assertEqual(resolved[0]["status"], "awaiting_reboot")
            request = json.loads((state / "reboot-request.json").read_text(encoding="utf-8"))
            self.assertEqual(request["proposal_id"], "p1")
            self.assertEqual(manager._read_proposals()["p1"]["status"], "awaiting_reboot")

    def _proposal_metadata(self) -> dict[str, object]:
        return {"hypothesis": {"problem": "p", "expected_behavior": "e", "evidence": "v", "validation": "v", "rollback_condition": "r"}}









    def test_control_characters_in_test_command_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manager = SelfImprovementManager(Path(directory))
            with self.assertRaisesRegex(SelfImprovementError, "control characters"):
                manager._coerce_test_command(("python", "-c", "bad\nvalue"))




    def test_dirty_tracked_file_is_quarantined_and_proposal_proceeds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git_repo(root)
            (root / ".gitignore").write_text("state/\n", encoding="utf-8")
            (root / "module.py").write_text("original\n", encoding="utf-8")
            commit_all(root, "base")
            (root / "module.py").write_text("prototype\n", encoding="utf-8")
            manager = SelfImprovementManager(root, root.parent / "worktrees")
            proposal = manager.propose()
            try:
                self.assertEqual(manager.last_quarantined, ["module.py"])
                self.assertEqual((root / "module.py").read_text(encoding="utf-8"), "original\n")
                quarantined = list((root / "state" / "quarantine").glob("worktree-*/module.py"))
                self.assertEqual(len(quarantined), 1)
                self.assertEqual(quarantined[0].read_text(encoding="utf-8"), "prototype\n")
                events = [json.loads(line)["kind"] for line in (root / "state" / "runtime.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertIn("worktree_quarantined", events)
            finally:
                manager.discard(proposal)


    def test_modified_state_file_is_refused_not_quarantined(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git_repo(root)
            (root / "state").mkdir()
            (root / "state" / "keep.txt").write_text("a\n", encoding="utf-8")
            commit_all(root, "base")
            (root / "state" / "keep.txt").write_text("b\n", encoding="utf-8")
            manager = SelfImprovementManager(root, root.parent / "worktrees")
            with self.assertRaisesRegex(SelfImprovementError, "refusing to quarantine organism state"):
                manager.propose()
            self.assertEqual((root / "state" / "keep.txt").read_text(encoding="utf-8"), "b\n")





    def test_gate_selfcheck_proves_which_tree_is_tested(self) -> None:
        # A runner that leaves cwd out of sys.path silently falls through to the
        # editable-install finder and validates the MAIN tree while returning
        # rc=0. The selfcheck stage makes that class of quiet false accepts
        # impossible: it asserts that `skynet` resolves inside the worktree.
        import sys as _sys

        from skynet.core.self_improvement import GATE_SELFCHECK_SNIPPET

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            worktree = root / "wt"
            (worktree / "skynet").mkdir(parents=True)
            (worktree / "skynet" / "__init__.py").write_text("", encoding="utf-8")
            manager = _manager(root)
            # Positive: the worktree carries the package, so the stage passes.
            manager._run_gate_stage(
                "selfcheck",
                [_sys.executable, "-c", GATE_SELFCHECK_SNIPPET],
                worktree,
                env={**os.environ, "SKYNET_PROPOSAL_WORKTREE": str(worktree)},
            )
            # Negative: a worktree that does not contain the package is refused,
            # instead of silently testing whatever the finder resolves to.
            empty = root / "empty"
            empty.mkdir()
            with self.assertRaises(SelfImprovementError) as caught:
                manager._run_gate_stage(
                    "selfcheck",
                    [_sys.executable, "-c", GATE_SELFCHECK_SNIPPET],
                    empty,
                    env={**os.environ, "SKYNET_PROPOSAL_WORKTREE": str(empty)},
                )
            self.assertIn("gate stage selfcheck failed", str(caught.exception))


    def test_a_weak_test_command_cannot_replace_the_harness_suite(self) -> None:
        # The registry showed proposals declaring `grep -q`, a `python3 -c` mock
        # or an import as their "test". The harness suite must still run: a
        # model-chosen command can only add a bounded stage.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git_repo(root)
            (root / "README.md").write_text("one\n", encoding="utf-8")
            (root / "skynet").mkdir()
            (root / "skynet" / "__init__.py").write_text("", encoding="utf-8")
            commit_all(root, "base")

            ran: list[list[str]] = []
            manager = SelfImprovementManager(root, root.parent / "worktrees", gate_suite=(sys.executable, "-c", "print('harness-suite-ran')"))
            original = manager._run_gate_stage

            def spy(stage, argv, worktree, **kwargs):
                ran.append([stage, *argv])
                return original(stage, argv, worktree, **kwargs)

            manager._run_gate_stage = spy  # type: ignore[method-assign]
            # A trivially weak "test" that cannot validate code is supplied as
            # the model's command; it passes, so only the harness suite stands
            # between this proposal and a promotion.
            manager.propose_files(
                {},
                ["grep", "-q", "one", "README.md"],
                changes=[{"path": "skynet/mod.py", "operation": "create", "content": "value = 1\n"}],
                metadata=self._proposal_metadata(),
            )
            stages = [entry[0] for entry in ran]
            self.assertIn("selfcheck", stages)
            self.assertIn("compileall", stages)
            self.assertIn("suite", stages, "the harness suite must run even when the model supplies its own command")

    def test_import_smoke_catches_a_broken_import(self) -> None:
        # pytest passes while an import no test touches is broken; the promoted
        # code then fails to start. The import-smoke stage closes that gap.
        import sys as _sys

        from skynet.core.self_improvement import GATE_IMPORT_SMOKE_SNIPPET

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "skynet"
            package.mkdir()
            (package / "__init__.py").write_text("", encoding="utf-8")
            (package / "ok.py").write_text("value = 1\n", encoding="utf-8")
            manager = _manager(root)
            manager._run_gate_stage(
                "import-smoke", [_sys.executable, "-c", GATE_IMPORT_SMOKE_SNIPPET], root
            )
            (package / "broken.py").write_text("import definitely_not_a_module\n", encoding="utf-8")
            with self.assertRaises(SelfImprovementError) as caught:
                manager._run_gate_stage(
                    "import-smoke", [_sys.executable, "-c", GATE_IMPORT_SMOKE_SNIPPET], root
                )
            self.assertIn("gate stage import-smoke failed", str(caught.exception))
            self.assertIn("definitely_not_a_module", str(caught.exception))







    def test_corrupt_registry_is_quarantined_and_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state"
            state.mkdir()
            manager = _manager(root)
            manager._write_proposals({"old": {"proposal_id": "old", "change_fingerprint": "fingerprint-old", "status": "rejected"}})
            registry = state / "self-improvement-proposals.json"
            registry.write_text(registry.read_text(encoding="utf-8") + "{not json", encoding="utf-8")
            self.assertEqual(manager._read_proposals(), {})
            quarantined = list((state / "quarantine").glob("self-improvement-proposals-*.json"))
            self.assertEqual(len(quarantined), 1)
            self.assertIn("fingerprint-old", quarantined[0].read_text(encoding="utf-8"))
            manager._write_proposals({"fresh": {"proposal_id": "fresh", "status": "rejected"}})
            self.assertNotIn("fingerprint-old", registry.read_text(encoding="utf-8"))
            self.assertEqual(list(manager._read_proposals()), ["fresh"])



    def test_proposal_cannot_edit_the_gate_inputs(self) -> None:
        # The gate runs the suite from the worktree the proposal edits, so a
        # proposal that rewrites tests/, conftest.py, the pytest config or the
        # meta-loop is warned on first submission: it is NOT applied to the main
        # worktree and the model must re-submit the identical change to proceed.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git_repo(root)
            (root / "module.py").write_text("value = 1\n", encoding="utf-8")
            (root / "tests").mkdir()
            (root / "tests" / "test_sample.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
            commit_all(root, "base")
            manager = SelfImprovementManager(root, root.parent / "worktrees")
            metadata = self._proposal_metadata()
            for path in (
                "conftest.py", "tests/test_new.py", "skynet/tests/test_new.py", "skynet/tests/conftest.py",
                "pyproject.toml", "pytest.ini", "tox.ini", "setup.cfg", "skynet/core/self_improvement.py",
            ):
                result = manager.propose_files(
                    {},
                    (sys.executable, "-c", "pass"),
                    changes=[{"path": path, "operation": "create", "content": "x\n"}],
                    metadata=metadata,
                )
                self.assertFalse(result["ok"], path)
                self.assertTrue(result["warned"], path)
                self.assertTrue(result["awaiting_resubmission"], path)
                self.assertEqual(result["status"], "warned_protected", path)
                protected = result["protected_paths"]
                if not isinstance(protected, list):
                    self.fail(f"protected_paths is not a list: {protected!r}")
                self.assertIn(path, protected, path)
            # Every warning keeps its worktree and carries no failure verdict.
            for record in manager._read_proposals().values():
                self.assertEqual(record["status"], "warned_protected")
                self.assertEqual(record["failure_class"], "")
            # A warning still denies: nothing was applied to the main worktree.
            self.assertFalse((root / "conftest.py").exists())
            self.assertFalse((root / "tests" / "test_new.py").exists())
            self.assertEqual((root / "module.py").read_text(encoding="utf-8"), "value = 1\n")


    def _protected_repo(self, directory: str) -> tuple[SelfImprovementManager, dict[str, object]]:
        root = Path(directory)
        git_repo(root)
        (root / "module.py").write_text("value = 1\n", encoding="utf-8")
        (root / "tests").mkdir()
        (root / "tests" / "test_sample.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
        commit_all(root, "base")
        return SelfImprovementManager(root, root.parent / "worktrees"), self._proposal_metadata()




    def test_an_unreadable_worktree_is_refused_not_assumed_safe(self) -> None:
        # A git failure used to yield an empty change set, which silently
        # disabled the protected-path guard. An unknown change set is now a
        # rejection instead of a free pass.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text("one\n", encoding="utf-8")
            manager = SelfImprovementManager(root, root / "worktrees")
            proposal = ImprovementProposal("p", root, "base")
            with self.assertRaisesRegex(SelfImprovementError, "could not determine"):
                manager.validate_and_commit(proposal, (sys.executable, "-c", "pass"))



    def test_reconcile_does_not_re_promote_an_undecidable_interrupted_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git_repo(root)
            (root / "a.txt").write_text("a\n", encoding="utf-8")
            commit_all(root, "base")
            subprocess.run(["git", "checkout", "-q", "--orphan", "orph"], cwd=root, check=True)
            (root / "b.txt").write_text("x\n", encoding="utf-8")
            subprocess.run(["git", "add", "b.txt"], cwd=root, check=True)
            subprocess.run(["git", "commit", "-qm", "orphan"], cwd=root, check=True)
            orphan = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            subprocess.run(["git", "checkout", "-q", "master"], cwd=root, check=True)
            state = root / "state"
            state.mkdir()
            (state / "self-improvement-proposals.json").write_text(json.dumps({
                "p1": {"status": "promoting", "promoted_commit": orphan, "base_commit": orphan, "worktree": ""},
            }), encoding="utf-8")
            manager = _manager(root)
            resolved = manager.reconcile_awaiting_reboot()
            self.assertEqual(resolved, [])
            self.assertEqual(manager._read_proposals()["p1"]["status"], "promoting")




