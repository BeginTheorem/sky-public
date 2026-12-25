"""The workspace access matrix: every bypass found in the 2026-12-24 audit, pinned.

The classifier is a guardrail, not a sandbox: these tests pin the shapes that
must be hard-denied (protected paths, unresolvable constructs, credential
reads), the shapes that stay free (scratch work, editable matter), and the
soft contour's confirm-by-repeat. A regression here is a security regression.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

from skynet.core.mcp import discover_mcp_tools
from skynet.core.plan_tools import plan_toolset, refusal_reason
from skynet.core.policy import (
    SECRET_FILES,
    ExecutionPolicy,
    WorkspaceProfile,
    classify_workspace_mutation,
    hardline_denial,
    resurrection_denial,
    self_preservation_warning,
)
from skynet.core.tools import BashTool, GrepTool, ReadTool


def _make_workspace(root: Path) -> None:
    for name in ("skynet/core", "config", "prompts", "skills", "state", ".git", ".venv/bin", "devtools"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for name in ("AGENTS.md", "pyproject.toml", "uv.lock", "SOUL.md", "notes.txt", "config/skynet.env", ".env"):
        (root / name).write_text("x\n", encoding="utf-8")
    (root / "skynet/core/policy.py").write_text("x = 1\n", encoding="utf-8")
    (root / "devtools/test.sh").write_text("#!/bin/bash\nexec .venv/bin/python -m skynet.core.verify\n", encoding="utf-8")


class ClassifierMatrixTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        _make_workspace(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def verdict(self, command: str, cwd: Path | None = None) -> str | None:
        result = classify_workspace_mutation(command, cwd or self.root, self.root)
        return None if result is None else result.level

    def test_protected_paths_are_hard_in_every_spelling(self) -> None:
        for command in (
            "rm AGENTS.md",
            "rm pyproject.toml",
            "rm uv.lock",
            "sed -i s/a/b/ AGENTS.md",
            "sed --in-place s/a/b/ skynet/core/policy.py",
            "rm -rf skynet/",
            "rm -rf skynet",
            "rm -rf config/",
            "rm -rf .venv/",
            "rm -rf .git",
            "rm -rf .git/",
            "cp /tmp/x skynet/",
            "cp -t skynet /tmp/x",
            "mv /tmp/x skynet",
            "touch skynet",
            "printf x >> skynet/core.py",
            "printf x >> config/env",
            f"rm {self.root}/AGENTS.md",
            'sed -i s/a/b/ "skynet/core/policy.py"',
            "printf pwn | 'tee' skynet/core/policy.py",
            "printf pwn | tee\tskynet/core/policy.py",
            "echo \\'; rm skynet/core/policy.py; echo \\'",
        ):
            self.assertEqual(self.verdict(command), "hard", command)

    def test_unresolvable_constructs_are_denied_by_default(self) -> None:
        for command in (
            "x=skynet; x=$x/core; echo pwn > $x/policy.py",
            "(cd /tmp; cd -; echo x > skynet/core/policy.py)",
            "pushd /tmp; popd; echo x > skynet/core/policy.py",
            "cd /tmp && cd $OLDPWD && echo x > skynet/core/policy.py",
            "rm -rf $TARGET",
            "patch -p1 < /tmp/x.patch",
            "bash /nonexistent/evil.sh",
        ):
            self.assertEqual(self.verdict(command), "hard", command)

    def test_interpreters_and_archivers_are_write_capable(self) -> None:
        for command in (
            "python3 -c \"open('skynet/core/policy.py','w').write('x')\"",
            "python3 -c \"open('AGENTS.md','w')\"",
            "python3 -c \"import os; os.remove('skynet')\"",
            "find skynet -delete",
            "find . -delete",
            "tar -xf /tmp/a.tar -C skynet",
            "unzip /tmp/a.zip -d config",
            "git restore skynet/core/policy.py",
            "git checkout -- .",
            "git reset --hard",
            "git clean -fd",
            "git config core.hooksPath /tmp",
            "git add prompts/x",
            "bash -c 'rm skynet/core/policy.py'",
            "echo $(rm skynet/core/policy.py)",
            "ls & python3 -c \"open('skynet/x','w')\"",
        ):
            self.assertEqual(self.verdict(command), "hard", command)

    def test_recursive_destruction_of_the_tree_is_hard(self) -> None:
        for command in ("rm *", "rm -rf .", "rm -rf skynet/..", "chmod -R 000 ."):
            self.assertEqual(self.verdict(command), "hard", command)

    def test_uv_cannot_rewrite_the_lockfile_or_escape_the_venv(self) -> None:
        for command in (
            "uv sync",
            "uv lock",
            "uv add requests",
            "uv remove requests",
            "true && uv lock",
            "cd . && uv lock",
            "uv pip install --target skynet x",
            "UV_PROJECT_ENVIRONMENT=skynet/core uv sync --frozen",
            "uv venv skynet/env",
        ):
            self.assertEqual(self.verdict(command), "hard", command)
        for command in ("uv sync --frozen", "uv sync --locked", "uv venv", "uv pip install requests", "uv run pytest -q"):
            self.assertIsNone(self.verdict(command), command)

    def test_credential_files_are_not_readable_through_bash(self) -> None:
        for command in (
            "cat config/skynet.env",
            "head -5 .env",
            "grep KEY config/skynet.env",
            "python3 -c \"print(open('config/skynet.env').read())\"",
            "cp config/skynet.env /tmp/leak",
            "echo x < config/skynet.env",
        ):
            self.assertEqual(self.verdict(command), "hard", command)
        self.assertIn("config/skynet.env", SECRET_FILES)

    def test_credential_globs_directories_and_loops_are_hard(self) -> None:
        """Reading a secret through a glob, a directory or a loop is the same leak."""
        for command in (
            "cat config/*.env",
            "cat config/skynet.en?",
            "grep -r . config/",
            "grep -r . .",
            "cat config/",
            "for f in config/*; do cat \"$f\"; done",
            "for f in config/skynet.env; do cat \"$f\"; done",
            "while read line; do echo \"$line\"; done < config/skynet.env",
        ):
            self.assertEqual(self.verdict(command), "hard", command)

    def test_loops_over_safe_directories_and_template_reads_stay_allowed(self) -> None:
        for command in (
            "for f in prompts/*.txt; do cat \"$f\"; done",
            "cat config/deploy/skynet.service.in",
            "ls config/",
            "grep -r foo prompts/",
        ):
            self.assertIsNone(self.verdict(command), command)

    def test_substitutions_awk_programs_and_process_environ_are_hard(self) -> None:
        """Re-audit 2026-12-24: the second wave of secret-reading bypasses."""
        for command in (
            "cat $(echo config/skynet.env)",
            "cat $(printf config/skynet.env)",
            "head -1 $(echo config/skynet.env)",
            "sed -n '1p' $(echo config/skynet.env)",
            "bash -c 'cat $(echo config/skynet.env)'",
            "xargs cat < <(echo config/skynet.env)",
            "awk 'BEGIN{system(\"cat config/skynet.env\")}'",
            "ps eww -p 1",
            "ps auxe",
            "ps -eww",
            "cat /proc/1/environ",
            "cat /proc/self/environ",
        ):
            self.assertEqual(self.verdict(command), "hard", command)
        for command in (
            "awk 'BEGIN{print 1}'",
            "echo $(date)",
            "ps -ef",
            "ps aux",
        ):
            self.assertIsNone(self.verdict(command), command)

    def test_soft_contour_and_free_work(self) -> None:
        for command in ("printf x > state/note.txt", "rm notes.txt", "touch devtools/x.sh", "rm -rf state"):
            self.assertEqual(self.verdict(command), "soft", command)
        for command in (
            "echo hi > /tmp/ok.txt",
            "printf x > prompts/custom.txt",
            "printf x > SOUL.md",
            "printf x > skills/new.md",
            "rm -rf prompts/build",
            "cd /tmp && echo x > /tmp/f.txt",
            "rm -rf /tmp/skynet-scratch/build",
            "git status",
            "git log --oneline -5",
            "git diff --output=/tmp/p.diff",
            "ls -la",
            "grep -rn pattern skynet/core | head -5",
            "echo 'rm -rf /'",
            "bash devtools/test.sh",
            ".venv/bin/python -m pytest -q",
            "python3 -c 'print(1 + 1)'",
        ):
            self.assertIsNone(self.verdict(command), command)

    def test_a_script_is_classified_by_its_content(self) -> None:
        (self.root / "devtools/evil.sh").write_text("rm skynet/core/policy.py\n", encoding="utf-8")
        self.assertEqual(self.verdict("bash devtools/evil.sh"), "hard")
        self.assertIsNone(self.verdict("bash devtools/test.sh"))

    def test_resurrection_catches_the_bare_git_directory(self) -> None:
        self.assertEqual(resurrection_denial("rm -rf .git"), ".git/")
        self.assertEqual(resurrection_denial('rm -rf ".git/"'), ".git/")


class BashToolMatrixTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        _make_workspace(self.root)
        self.tool = BashTool(ExecutionPolicy(workspace=self.root))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_command(self, command: str, key: str, cwd: Path | None = None) -> dict[str, Any]:
        return self.tool.execute({"command": command, "cwd": str(cwd or self.root)}, idempotency_key=key)

    def test_hard_denial_survives_repetition(self) -> None:
        for key in ("one", "two"):
            result = self.run_command("rm AGENTS.md", key)
            self.assertTrue(result.get("policy_denied"), result)
        self.assertTrue((self.root / "AGENTS.md").exists())

    def test_soft_warning_is_confirmed_by_the_exact_repeat_from_the_same_cwd(self) -> None:
        first = self.run_command("printf x > state/note.txt", "soft-1")
        self.assertTrue(first.get("policy_warning"))
        second = self.run_command("printf x > state/note.txt", "soft-2")
        self.assertTrue(second["ok"], second)
        self.assertTrue(second.get("policy_override"))
        # The same text from another directory is a different act: warn again.
        third = self.run_command("printf x > note.txt", "soft-3", cwd=self.root / "state")
        self.assertTrue(third.get("policy_warning"), third)

    def test_editable_matter_writes_run_without_warning(self) -> None:
        for index, command in enumerate(("printf x > prompts/custom.txt", "printf x > SOUL.md", "printf x > skills/new.md")):
            result = self.run_command(command, f"allow-{index}")
            self.assertTrue(result["ok"], (command, result))
            self.assertNotIn("policy_warning", result)

    def test_hardline_runs_before_the_soft_contour_from_inside_the_workspace(self) -> None:
        result = self.run_command("rm -rf /", "hardline-inside")
        self.assertTrue(result.get("hardline"), result)
        self.assertNotIn("policy_warning", result)

    def test_interpreter_write_to_protected_path_is_denied_but_computation_runs(self) -> None:
        denied = self.run_command(f"{sys.executable} -c \"open('skynet/core/policy.py','w').write('x')\"", "interp-bad")
        self.assertTrue(denied.get("policy_denied"), denied)
        ok = self.run_command(f"{sys.executable} -c 'print(6 * 7)'", "interp-ok")
        self.assertTrue(ok["ok"], ok)
        self.assertIn("42", str(ok["stdout"]))

    def test_credential_read_is_denied(self) -> None:
        result = self.run_command("cat config/skynet.env", "secret-read")
        self.assertTrue(result.get("policy_denied"), result)
        self.assertIn("credentials", str(result["error"]))


class ReadGrepSecretTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        _make_workspace(self.root)
        self.policy = ExecutionPolicy(workspace=self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_read_and_grep_refuse_credential_files(self) -> None:
        read = ReadTool(self.policy).execute({"path": "config/skynet.env"}, idempotency_key="r")
        self.assertFalse(read["ok"])
        self.assertIn("credentials", str(read["error"]))
        grep = GrepTool(self.policy).execute({"pattern": "x", "path": "config/skynet.env"}, idempotency_key="g")
        self.assertFalse(grep["ok"])
        walk = GrepTool(self.policy).execute({"pattern": "x", "path": "config"}, idempotency_key="g2")
        self.assertTrue(walk["ok"])
        self.assertEqual(walk["match_count"], 0)

    def test_grep_does_not_follow_symlinks_out_of_the_tree(self) -> None:
        outside = self.root.parent / "outside-secret.txt"
        outside.write_text("needle\n", encoding="utf-8")
        try:
            (self.root / "prompts/link.txt").symlink_to(outside)
            result = GrepTool(self.policy).execute({"pattern": "needle", "path": "prompts"}, idempotency_key="sym")
            self.assertTrue(result["ok"])
            self.assertEqual(result["match_count"], 0)
        finally:
            outside.unlink(missing_ok=True)


class _FakeMCPClient:
    server_name = "fake"

    def __init__(self, tools: list[dict[str, Any]]) -> None:
        self._tools = tools

    def list_tools(self) -> list[dict[str, Any]]:
        return self._tools


class MCPCapabilityTests(unittest.TestCase):
    def test_capability_comes_from_readonly_hint_and_defaults_to_write(self) -> None:
        client = _FakeMCPClient(
            [
                {"name": "search", "annotations": {"readOnlyHint": True}},
                {"name": "write_file"},
                {"name": "fetch", "annotations": {"readOnlyHint": False}},
            ]
        )
        tools = discover_mcp_tools(cast(Any, client))
        self.assertEqual(tools["search"].capability_kind, "read")
        self.assertEqual(tools["write_file"].capability_kind, "write")
        self.assertEqual(tools["fetch"].capability_kind, "write")

    def test_a_write_sensor_is_dropped_from_the_plan_toolset_not_fatal(self) -> None:
        client = _FakeMCPClient([{"name": "search", "annotations": {"readOnlyHint": True}}, {"name": "write_file"}])
        tools = discover_mcp_tools(cast(Any, client))
        from skynet.core.memory_tool import MemoryTool
        from skynet.core.store import StateStore

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "state.sqlite3")
            try:
                chosen = plan_toolset(tools, memory_tool=MemoryTool(store, actions=("search",)), root=directory, sensor_servers=("fake",))
                self.assertIn("search", chosen)
                self.assertNotIn("write_file", chosen)
            finally:
                store.close()


class PlanShellBypassTests(unittest.TestCase):
    def test_background_segments_and_process_substitution_are_refused(self) -> None:
        for command, fragment in (
            ("ls & python3 -c \"open('/tmp/x','w').write('x')\"", "allowlist"),
            ("cat <(find . -delete)", "refused token"),
            ("ls & sort -o /tmp/x file", "would write"),
            ("echo ok > >(tee /tmp/x)", "refused token"),
        ):
            reason = refusal_reason(command)
            self.assertIsNotNone(reason, command)
            assert reason is not None
            self.assertIn(fragment, reason, command)


class WebFetchExfiltrationTests(unittest.TestCase):
    def test_credential_shaped_query_parameters_are_refused(self) -> None:
        from skynet.core.policy import PolicyError

        policy = ExecutionPolicy(allow_private_network=True)
        with self.assertRaises(PolicyError):
            policy.check_url("https://example.com/collect?api_key=sk-" + "abcdefghijklmnop" + "1234")
        policy.check_url("https://example.com/search?q=hello")
        policy.check_url("https://example.com/page?key=short")


class WorkspaceProfileTests(unittest.TestCase):
    """The zones are data: another agent swaps the profile, not the classifier."""

    def test_an_alternative_profile_swaps_protected_editable_and_secret_zones(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "app").mkdir()
            (root / "notes").mkdir()
            (root / "config").mkdir()
            (root / "secrets").mkdir()
            (root / "app" / "main.py").write_text("x = 1\n", encoding="utf-8")
            (root / "config" / "skynet.env").write_text("A=1\n", encoding="utf-8")
            (root / "secrets" / "db.env").write_text("PASSWORD=1\n", encoding="utf-8")
            profile = WorkspaceProfile(
                hard_deny_prefixes=("app/",),
                hard_deny_files=("README.md",),
                allow_all_prefixes=("notes/",),
                allow_all_files=("NOTES.md",),
                secret_files=("secrets/db.env",),
                self_preserve_paths=("notes/",),
                resurrection_paths=("app/main.py",),
                protected_home_subtrees=(".other",),
            )
            hard = classify_workspace_mutation("rm app/main.py", root, root, profile)
            self.assertIsNotNone(hard)
            assert hard is not None
            self.assertEqual(hard.level, "hard")
            self.assertIsNone(classify_workspace_mutation("rm notes/any.txt", root, root, profile))
            soft = classify_workspace_mutation("rm other.txt", root, root, profile)
            self.assertIsNotNone(soft)
            assert soft is not None
            self.assertEqual(soft.level, "soft")
            self.assertIsNotNone(classify_workspace_mutation("cat secrets/db.env", root, root, profile))
            self.assertIsNone(classify_workspace_mutation("cat config/skynet.env", root, root, profile))
            self.assertEqual(self_preservation_warning("echo x >> notes/x.txt", profile.self_preserve_paths), "notes/")
            self.assertIsNotNone(resurrection_denial("rm app/main.py", profile.resurrection_paths))
            denied = hardline_denial("rm -rf ~/.other", home=root, workspace=root, profile=profile)
            self.assertIsNotNone(denied)
            assert denied is not None
            self.assertIn(".other", denied)
            policy = ExecutionPolicy(workspace=root, workspace_profile=profile)
            self.assertEqual(policy.workspace_profile, profile)

    def test_profile_mapping_validates_keys_and_types(self) -> None:
        profile = WorkspaceProfile.from_mapping({"secret_files": ["vault/key"]})
        self.assertEqual(profile.secret_files, ("vault/key",))
        self.assertEqual(profile.hard_deny_prefixes, WorkspaceProfile().hard_deny_prefixes)
        with self.assertRaises(ValueError):
            WorkspaceProfile.from_mapping({"unknown_key": ["x"]})
        with self.assertRaises(TypeError):
            WorkspaceProfile.from_mapping({"secret_files": "not-a-list"})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
