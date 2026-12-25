"""File-backed proposal registry reader/writer with quarantine of corrupt files."""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from skynet.core import proposal_store
from skynet.core.time import utc_now

log = logging.getLogger("skynet.core.proposal_file")


class ProposalFileRegistry:
    def __init__(self, path: Path, state_dir: Path, emit: Callable[[str, dict[str, Any]], None]) -> None:
        self.path = path
        self.state_dir = state_dir
        self._emit = emit

    def read(self) -> dict[str, dict[str, object]]:
        try:
            return proposal_store.load(self.path)
        except FileNotFoundError:
            return {}
        except OSError as exc:
            self.quarantine(f"unreadable registry: {exc}")
            return {}
        except ValueError as exc:
            self.quarantine(f"invalid registry json: {exc}")
            return {}

    def quarantine(self, reason: str) -> None:
        """Preserve a corrupt registry instead of letting the next write erase it."""
        stamp = utc_now().replace("-", "").replace(":", "").replace(".", "")
        target = self.state_dir / "quarantine" / f"self-improvement-proposals-{stamp}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.move(str(self.path), str(target))
        except OSError:
            log.warning("could not quarantine corrupt self-improvement registry", exc_info=True)
            return
        log.warning("quarantined corrupt self-improvement registry to %s (%s)", target, reason)
        # Registry corruption is a cycle-level deviation: route it through the
        # durable store when one is injected, not only the runtime projection.
        self._emit("registry_corrupted", {"quarantined": str(target), "reason": reason})

    def write(self, proposals: dict[str, dict[str, object]]) -> None:
        proposal_store.save(self.path, proposals)
