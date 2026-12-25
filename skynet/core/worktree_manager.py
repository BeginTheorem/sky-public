"""Proposal worktree lifecycle: cleanup, orphan pruning, dirty quarantine, quota.

The class operates on the owning SelfImprovementManager for root/git/registry
access; SelfImprovementManager keeps thin delegating methods so existing
callers and tests keep working.
"""

from __future__ import annotations

import contextlib
import fnmatch
import logging
import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from skynet.core.git_hygiene import read_only_git
from skynet.core.improvement_errors import SelfImprovementError
from skynet.core.time import utc_now

log = logging.getLogger("skynet.core.worktree_manager")

TERMINAL_PROPOSAL_STATUSES = frozenset({"accepted", "rolled_back", "rejected", "blocked_by_environment"})
WARNED_PROTECTED = "warned_protected"
DEFAULT_MAX_WORKTREES = 8
ORPHAN_SWEEP_EXEMPT_ENV = "SKYNET_KEEP_WORKTREES"


class WorktreeManager:
    def __init__(self, manager: Any) -> None:
        self._manager = manager

    def cleanup(self, worktree: str) -> None:
        path = Path(worktree)
        if not worktree or not path.exists():
            return
        with contextlib.suppress(SelfImprovementError):
            self._manager._git(["worktree", "remove", "--force", str(path)])

    def prune_orphans(self) -> list[str]:
        """Delete stale directories under the worktree root that git no longer tracks.

        Failed or interrupted proposals can leave orphaned checkouts behind
        (each one carries a full copy of the tree), so startup sweeps them.
        The same startup pass expires validated proposals that were never
        promoted, since their worktrees are otherwise never reclaimed.

        ``root`` is derived, not chosen: ``__init__`` walks up from the
        organism's own root to the nearest ``.skynet-improvements`` directory
        and otherwise takes ``root.parent / ".skynet-improvements"``. When the
        organism runs from inside that collection (every gate worktree does, and
        the collection then holds ``skynet/`` itself), the derived root is the
        collection, so a durable artifact parked beside it is inside the swept
        tree. A plain directory the organism created has no ``.git`` entry while
        a real checkout does, and ``Path.is_dir`` follows symbolic links, so the
        two rules below keep that boundary honest and both err towards
        preserving bytes:

        * a child is skipped when it is a symlink, or when it has no ``.git``
          file or directory: a directory the organism itself created is not a
          stale checkout, and deleting one silently destroys evidence;
        * a child whose name matches a pattern named in
          ``SKYNET_KEEP_WORKTREES`` (comma-separated ``fnmatch`` patterns, e.g.
          ``skynet-scratch*``) is never deleted, so a named durable directory
          can be pinned without editing and redeploying this module.

        A skipped child is logged at INFO with the rule that spared it.
        """
        self._manager.sweep_stale_proposals()
        root = self._manager.worktree_root
        if root == self._manager.root or not root.is_dir():
            return []
        try:
            listed = self._manager._git(["worktree", "list", "--porcelain"])
        except SelfImprovementError:
            log.warning("cannot list worktrees; skipping the orphan sweep", exc_info=True)
            return []
        known = {line.split(" ", 1)[1].strip() for line in listed.splitlines() if line.startswith("worktree ")}
        if not known:
            return []
        exempt = tuple(
            pattern.strip() for pattern in os.getenv(ORPHAN_SWEEP_EXEMPT_ENV, "").split(",") if pattern.strip()
        )
        removed: list[str] = []
        for child in sorted(root.iterdir()):
            if child == self._manager.root:
                continue
            if child.is_symlink():
                log.info("orphan sweep spared %s: symbolic link", child)
                continue
            if not child.is_dir():
                continue
            if str(child) in known:
                continue
            if not (child / ".git").exists():
                log.info("orphan sweep spared %s: no .git entry, so not a checkout", child)
                continue
            if any(fnmatch.fnmatch(child.name, pattern) for pattern in exempt):
                log.info("orphan sweep spared %s: matched %s", child, ORPHAN_SWEEP_EXEMPT_ENV)
                continue
            shutil.rmtree(child, ignore_errors=True)
            if not child.exists():
                removed.append(str(child))
        if removed:
            try:
                self._manager._git(["worktree", "prune"])
            except SelfImprovementError:
                log.warning("worktree prune failed after removing orphans", exc_info=True)
        return removed

    def modified_tracked_paths(self) -> list[str]:
        # ``_git`` strips leading whitespace, which erases the porcelain status
        # column of the first line, so the raw subprocess output is parsed here.
        try:
            result = read_only_git(["status", "--porcelain", "--untracked-files=no"], self._manager.root)
        except (OSError, subprocess.SubprocessError) as exc:
            raise SelfImprovementError(f"git status failed: {exc}") from exc
        if result.returncode:
            raise SelfImprovementError(result.stderr.strip() or "git status failed")
        paths: list[str] = []
        for line in result.stdout.splitlines():
            relative = line[3:].strip()
            if not relative:
                continue
            if " -> " in relative:
                relative = relative.split(" -> ", 1)[1]
            paths.append(relative.strip('"'))
        return paths

    def quarantine_dirty(self) -> list[str]:
        """Preserve modified tracked files, then restore a clean main worktree.

        A model that edits sources directly through ``bash`` leaves the main
        tree dirty and would otherwise be refused at the proposal boundary. The
        prototype is moved into ``state/quarantine`` rather than discarded, and
        only tracked files are touched: untracked files and the organism's own
        ``state/`` tree are never moved.
        """
        entries = self.modified_tracked_paths()
        if not entries:
            return []
        for relative in entries:
            if relative == "state" or relative.startswith("state/"):
                raise SelfImprovementError(
                    f"refusing to quarantine organism state: {relative}; commit or revert it manually before proposing"
                )
        stamp = utc_now().replace("-", "").replace(":", "").replace(".", "")
        quarantine_dir = self._manager.state_dir / "quarantine" / f"worktree-{stamp}"
        deleted = [relative for relative in entries if not (self._manager.root / relative).exists()]
        moved: list[tuple[str, Path, Path]] = []
        try:
            moved = self._move_to_quarantine(entries, quarantine_dir)
            restore_paths = [relative for relative, _, _ in moved] + deleted
            if restore_paths:
                self._manager._git(["checkout", "--", *restore_paths])
        except Exception as exc:
            for _relative, source, destination in moved:
                if destination.exists() and not source.exists():
                    source.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(destination), str(source))
            raise SelfImprovementError(
                f"could not quarantine dirty worktree ({exc}); commit or revert the modified tracked files manually"
            ) from exc
        quarantined = [relative for relative, _, _ in moved] + deleted
        if quarantined and self._manager.runtime_log is not None:
            self._manager.runtime_log.write("worktree_quarantined", {"files": quarantined, "quarantine": str(quarantine_dir)})
        return quarantined

    def _move_to_quarantine(
        self, entries: Sequence[str], quarantine_dir: Path
    ) -> list[tuple[str, Path, Path]]:
        """Move every existing entry under ``quarantine_dir``.

        Returns the list of ``(relative, source, destination)`` triples moved.
        Entries whose source no longer exists are skipped. If any move fails,
        every already-moved file is moved back to its source before the
        original exception is re-raised, so a mid-loop failure leaves no
        partially swept tree behind.
        """
        moved: list[tuple[str, Path, Path]] = []
        try:
            for relative in entries:
                source = self._manager.root / relative
                if not source.exists():
                    continue
                destination = quarantine_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source), str(destination))
                moved.append((relative, source, destination))
        except BaseException:
            for _relative, source, destination in moved:
                if destination.exists() and not source.exists():
                    source.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(destination), str(source))
            raise
        return moved

    def untracked_paths(self, exclude: Sequence[str] = ()) -> list[str]:
        """Untracked files under the tree, excluding the organism's own state.

        ``--untracked-files=all`` lists the entries git would not commit;
        ignored paths (``.venv``) are not among them. ``state/`` is excluded
        explicitly, because it holds the quarantine directory this sweep writes
        into; ``exclude`` carries the configured state directory when it is not
        ``state/``, so an operational file next to a relocated database is not
        mistaken for scratch.
        """
        try:
            result = read_only_git(["status", "--porcelain", "--untracked-files=all"], self._manager.root)
        except (OSError, subprocess.SubprocessError):
            return []
        if result.returncode:
            return []
        protected = ["state", *(entry.replace("\\", "/").removeprefix("./") for entry in exclude)]
        paths: list[str] = []
        for line in result.stdout.splitlines():
            if not line.startswith("?? "):
                continue
            relative = line[3:].strip().strip('"')
            normalized = relative.replace("\\", "/").removeprefix("./")
            if not normalized or normalized == ".git" or normalized.startswith(".git/"):
                continue
            if any(normalized == entry or normalized.startswith(entry + "/") for entry in protected if entry):
                continue
            paths.append(relative)
        return paths

    def quarantine_untracked(self, exclude: Sequence[str] = ()) -> list[str]:
        """Preserve untracked files, then leave the tree free of them."""
        entries = self.untracked_paths(exclude)
        if not entries:
            return []
        stamp = utc_now().replace("-", "").replace(":", "").replace(".", "")
        quarantine_dir = self._manager.state_dir / "quarantine" / f"worktree-{stamp}-untracked"
        moved: list[tuple[str, Path, Path]] = []
        try:
            moved = self._move_to_quarantine(entries, quarantine_dir)
        except OSError as exc:
            raise SelfImprovementError(
                f"could not quarantine untracked worktree ({exc}); commit or revert the untracked files manually"
            ) from exc
        moved_names = [relative for relative, _, _ in moved]
        if moved_names and self._manager.runtime_log is not None:
            self._manager.runtime_log.write("worktree_untracked_quarantined", {"files": moved_names, "quarantine": str(quarantine_dir)})
        return moved_names

    def quarantine_worktree(self, *, include_untracked: bool = False, exclude: Sequence[str] = ()) -> list[str]:
        """Preserve a dirty main worktree and restore it to a clean state.

        The public entry the Reactor calls at wake: a tree left dirty by a prior
        episode blocks ``propose_self_improvement`` and used to be cleaned only
        as a side effect of a proposal, so an episode that never proposed left it
        dirty across wakes (10 284 ``worktree_dirty_after_bash`` rows on the
        deployed organism). Healing at wake makes the terminal state clean while
        preserving the edits under ``state/quarantine``. Tracked files are always
        restored; untracked files are swept only when asked (``exclude`` protects
        a relocated state directory), because a stray file under the tree may
        still be operational.
        """
        moved = self.quarantine_dirty()
        if include_untracked:
            moved += self.quarantine_untracked(exclude)
        return moved

    def enforce_quota(self) -> None:
        """Keep the registered worktree collection below a hard cap.

        A warned proposal holds a worktree only so the identical resubmission
        can run the gate without being re-applied. Those records are reclaimed
        (worktree removed, record dropped) before the quota can ever refuse new
        work: since the gate's own inputs are warn-only, a run that edits tests
        or the meta-loop must not be able to fill the quota with un-resubmitted
        warnings and wedge self-improvement. A reclaimed warning is simply
        re-issued if the same change is proposed again.
        """
        try:
            cap = int(os.getenv("SKYNET_MAX_WORKTREES", str(DEFAULT_MAX_WORKTREES)))
        except ValueError:
            cap = DEFAULT_MAX_WORKTREES
        if cap <= 0:
            return
        proposals = self._manager._read_proposals()

        def active(record: Mapping[str, object]) -> bool:
            return bool(record.get("worktree")) and record.get("status") not in TERMINAL_PROPOSAL_STATUSES

        if sum(1 for record in proposals.values() if active(record)) < cap:
            return
        for record in proposals.values():
            if record.get("status") in TERMINAL_PROPOSAL_STATUSES and record.get("worktree"):
                self.cleanup(str(record.get("worktree", "")))
        warned = sorted(
            ((proposal_id, record) for proposal_id, record in proposals.items() if active(record) and record.get("status") == WARNED_PROTECTED),
            key=lambda item: str(item[1].get("warned_at") or item[1].get("created_at") or ""),
        )
        reclaimed: list[str] = []
        for proposal_id, record in warned:
            if sum(1 for item in proposals.values() if active(item)) < cap:
                break
            self.cleanup(str(record.get("worktree", "")))
            proposals.pop(proposal_id, None)
            reclaimed.append(proposal_id)
        if reclaimed:
            self._manager._write_proposals(proposals)
            if self._manager.runtime_log is not None:
                self._manager.runtime_log.write("warned_worktrees_reclaimed", {"proposals": reclaimed, "cap": cap})
        active_records = [record for record in proposals.values() if active(record)]
        if len(active_records) >= cap:
            raise SelfImprovementError(
                f"worktree quota reached ({len(active_records)} active of {cap}); promote or discard a proposal first",
                reason_code="worktree_quota",
            )
