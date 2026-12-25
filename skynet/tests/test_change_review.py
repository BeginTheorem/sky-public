"""The deterministic change review rejects degeneracy and warns otherwise.

Measured motivation: the dead helper ``_parse_finish_report_with_error`` and the
dead flag ``use_portfolio_planner`` were both promoted by the gate and reverted
by hand, and comment-only edits have claimed mechanisms. The review is the
deterministic core of RRSI's critic (arXiv:2609.24972): no model, no benchmark.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from skynet.core.change_review import FileChange, review_change
from skynet.core.self_improvement import SelfImprovementManager
from skynet.tests.helpers import commit_all, git_repo


class ReviewUnitTests(unittest.TestCase):
    def _review(self, change: FileChange, *, files: dict[str, str] | None = None) -> list:
        with tempfile.TemporaryDirectory() as directory:
            worktree = Path(directory)
            for name, content in (files or {}).items():
                path = worktree / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            return review_change([change], worktree=worktree)

    def test_comment_only_python_edit_is_rejected(self) -> None:
        findings = self._review(FileChange("mod.py", "# note\n", "# changed\n"))
        self.assertEqual([f.code for f in findings if f.severity == "reject"], ["degenerate_change"])










    def test_new_private_symbol_without_a_reference_is_rejected(self) -> None:
        text = "def _dead():\n    return 1\n"
        findings = self._review(FileChange("pkg.py", None, text), files={"pkg.py": text})
        rejected = [f for f in findings if f.severity == "reject"]
        self.assertEqual([f.code for f in rejected], ["unused_symbol"])
        self.assertIn("_dead", rejected[0].detail)











def _repo(root: Path) -> None:
    git_repo(root)
    (root / "module.py").write_text("value = 1\n# note\n", encoding="utf-8")
    commit_all(root, "base")


class GateIntegrationTests(unittest.TestCase):


    def test_a_real_change_passes_the_review(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _repo(root)
            manager = SelfImprovementManager(root, root / "worktrees", gate_suite=(sys.executable, "-c", "pass"))
            proposal = manager.propose()
            try:
                manager.apply_changes(proposal, [{"path": "module.py", "operation": "replace", "old": "value = 1", "new": "value = 2"}])
                commit = manager.validate_and_commit(proposal, (sys.executable, "-c", "pass"), applied_paths=["module.py"], fingerprint="f")
                self.assertNotEqual(commit, proposal.base_commit)
            finally:
                manager.discard(proposal)


if __name__ == "__main__":
    unittest.main()
