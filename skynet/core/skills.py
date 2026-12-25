"""Procedures kept as files: the prompt carries an index, the body comes on demand.

A procedure learned in one run had nowhere to live but a memory row: ``procedure``
memories average 255 characters and compete for the same 24-term recall window as
facts. This module gives procedures a file, the way ``SOUL.md`` is a file -- the
index is appended to the system prompt behind a marker, and ``skill(action='read')``
returns the body only when the work actually needs it, so a long procedure costs
nothing until it is used.

Nothing is injected when the directory is empty: an organism that keeps no skills
pays nothing for the feature.

The organism authors skills through ``skill(action='write')``. Skills are
editable runtime matter: the default directory is the checkout's own
``skills/`` (``SKYNET_SKILLS_DIR`` overrides it, ``os.pathsep``-separated: the
first entry is the writable target, any further entries are read-only
sources), outside git and freely writable by the organism and the owner. The
prompt carries only the index, which is why reading a body needs a tool.

A skill file is markdown with optional front matter:

    ---
    name: restart-a-unit
    description: How to restart a user unit without cutting a reply short.
    ---
    ## Steps
    ...

Without front matter the file still counts: the stem becomes the name and the first
meaningful line becomes the description. ``README.md`` and ``_``-prefixed files are
documentation, not skills, and are skipped -- as are dotfiles.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SKILLS_DIRNAME = "skills"
SKILLS_DIR_ENV = "SKYNET_SKILLS_DIR"
SKILLS_MAX_COUNT_ENV = "SKYNET_SKILLS_MAX_COUNT"
SKILL_HISTORY_DIRNAME = ".history"
SKILL_USAGE_FILENAME = ".usage.json"
MAX_SKILLS_DEFAULT = 64
MAX_HISTORY_VERSIONS = 10
SKILL_SUFFIX = ".md"
MAX_DESCRIPTION_CHARS = 200
# The index is paid for on every step, the body only when it is read: the caps are
# deliberately asymmetric.
MAX_INDEX_CHARS = 2400
MAX_BODY_CHARS = 8000
SKILL_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
SKIP_STEMS = frozenset({"readme", "index"})
_FRONT_MATTER_FENCE = "---"


class SkillError(RuntimeError):
    """A skill could not be read: unknown name, malformed file, or a refused path."""


@dataclass(frozen=True)
class Skill:
    """One procedure file: what the index shows and where the body lives."""

    name: str
    description: str
    path: Path


def skills_root(root: str | Path) -> Path:
    """The repository's built-in procedures directory, relative to the run root."""
    return Path(root) / SKILLS_DIRNAME


def _configured_skill_roots(root: str | Path, environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """Skill directories named by ``SKYNET_SKILLS_DIR`` (``os.pathsep``-separated).

    The first entry is the writable authoring directory; relative entries resolve
    against the run root so a deployment can write ``../skills`` and mean the
    durable home directory next to the repository.
    """
    source = os.environ if environ is None else environ
    raw = str(source.get(SKILLS_DIR_ENV, "") or "").strip()
    roots: list[Path] = []
    for item in raw.split(os.pathsep):
        item = item.strip()
        if not item:
            continue
        path = Path(item).expanduser()
        if not path.is_absolute():
            path = Path(root) / path
        path = path.resolve()
        if path not in roots:
            roots.append(path)
    return tuple(roots)


def skills_directories(
    root: str | Path,
    *,
    writable_root: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[Path, ...]:
    """Every directory skills are discovered in, in precedence order.

    The writable authoring directory comes first so a saved skill can replace a
    built-in of the same name; the repository's ``skills/`` is always an
    additional read-only source.
    """
    candidates: list[Path] = []
    if writable_root is not None:
        candidate = Path(writable_root).expanduser()
        if not candidate.is_absolute():
            candidate = Path(root) / candidate
        candidates.append(candidate)
    candidates.extend(_configured_skill_roots(root, environ))
    candidates.append(skills_root(root))
    directories: list[Path] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in directories:
            directories.append(resolved)
    return tuple(directories)


def writable_skills_root(
    root: str | Path,
    *,
    writable_root: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Where ``skill(action='write')`` stores files.

    Explicit argument wins, then the first ``SKYNET_SKILLS_DIR`` entry, then the
    repository's ``skills/`` as a legacy fallback for local runs without env.
    """
    if writable_root is not None:
        candidate = Path(writable_root).expanduser()
        if not candidate.is_absolute():
            candidate = Path(root) / candidate
        return candidate.resolve()
    configured = _configured_skill_roots(root, environ)
    if configured:
        return configured[0]
    return skills_root(root).resolve()


def _split_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Return (fields, body). Without front matter the fields are empty.

    Only a file that *starts* with a ``---`` fence is treated as having front matter;
    a ``---`` later in the body is a horizontal rule or a table, not metadata.
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != _FRONT_MATTER_FENCE:
        return {}, text
    for index in range(1, len(lines)):
        if lines[index].strip() == _FRONT_MATTER_FENCE:
            fields: dict[str, str] = {}
            for line in lines[1:index]:
                key, _, value = line.partition(":")
                if key.strip() and value.strip():
                    fields[key.strip().lower()] = value.strip().strip("\"'")
            return fields, "\n".join(lines[index + 1 :]).lstrip("\n")
    return {}, text


def _first_meaningful_line(body: str) -> str:
    """The first line of prose: markdown headings lose their hashes, quotes stay."""
    for line in body.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if stripped:
            return stripped
    return ""


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def load_skill(path: Path) -> Skill | None:
    """Read one candidate file, or ``None`` when it is not a skill we would index."""
    # A symlink could point outside the skill roots (measured: a *.md link to
    # /etc/shadow); skills are real files inside the directories, never pointers.
    if path.is_symlink():
        return None
    stem = path.stem
    if not stem or stem.startswith((".", "_")) or stem.lower() in SKIP_STEMS:
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    fields, body = _split_front_matter(text)
    name = (fields.get("name") or stem).strip().lower()
    if not SKILL_NAME_PATTERN.match(name):
        return None
    description = (fields.get("description") or _first_meaningful_line(body)).strip()
    if not description:
        # A file with no name and no prose is not a procedure; indexing it would only
        # spend prompt budget on an empty line.
        return None
    return Skill(name=name, description=_clip(description, MAX_DESCRIPTION_CHARS), path=path)


def discover(
    root: str | Path,
    *,
    writable_root: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[Skill, ...]:
    """Every skill across the skill directories, sorted by name.

    A missing directory is not an error. One name is published once; the
    precedence of :func:`skills_directories` decides which file wins.
    """
    skills: dict[str, Skill] = {}
    for directory in skills_directories(root, writable_root=writable_root, environ=environ):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob(f"*{SKILL_SUFFIX}")):
            if not path.is_file():
                continue
            skill = load_skill(path)
            if skill is not None and skill.name not in skills:
                skills[skill.name] = skill
    return tuple(skills[name] for name in sorted(skills))


def read_skill(
    root: str | Path,
    name: str,
    *,
    max_chars: int = MAX_BODY_CHARS,
    writable_root: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """The body of one skill, without its front matter.

    The name must be one this root actually publishes: the lookup is against the
    discovered set, never against a path the caller assembled, so ``../`` in a name
    cannot reach outside the directory.
    """
    wanted = (name or "").strip().lower()
    if not SKILL_NAME_PATTERN.match(wanted):
        raise SkillError(f"not a skill name: {name!r}")
    found = discover(root, writable_root=writable_root, environ=environ)
    for skill in found:
        if skill.name == wanted:
            _, body = _split_front_matter(skill.path.read_text(encoding="utf-8"))
            if not body.strip():
                raise SkillError(f"skill {wanted} has no body")
            if len(body) > max_chars:
                return body[:max_chars].rstrip() + f"\n[truncated at {max_chars} chars]"
            return body
    known = ", ".join(skill.name for skill in found) or "none"
    raise SkillError(f"unknown skill {wanted!r}; known: {known}")


def index_block(
    root: str | Path,
    *,
    writable_root: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """The prompt block naming every skill, or ``""`` when there are none.

    The index is what makes the bodies reachable; it must stay cheap, so descriptions
    are already clipped per skill and the whole block is clipped again here.
    """
    skills = discover(root, writable_root=writable_root, environ=environ)
    if not skills:
        return ""
    directories = ", ".join(str(path) for path in skills_directories(root, writable_root=writable_root, environ=environ))
    lines = [f"SKILLS: {len(skills)} in {directories}; read one with skill(action='read', name=...), save a reusable one with skill(action='write', name=..., description=..., body=...)"]
    lines.extend(f"- {skill.name}: {skill.description}" for skill in skills)
    text = "\n".join(lines)
    if len(text) > MAX_INDEX_CHARS:
        text = text[:MAX_INDEX_CHARS].rstrip() + f"\n[index truncated at {MAX_INDEX_CHARS} chars]"
    return text


def usage_path(directory: str | Path) -> Path:
    """Durable usage ledger kept beside the authored skills."""
    return Path(directory) / SKILL_USAGE_FILENAME


def read_skill_usage(directory: str | Path) -> dict[str, dict[str, Any]]:
    """Per-skill counters (reads/writes/last use) from the ledger; tolerant of damage."""
    path = usage_path(directory)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return {}
    if not isinstance(raw, Mapping):
        return {}
    usage: dict[str, dict[str, Any]] = {}
    for name, record in raw.items():
        if not isinstance(name, str) or not isinstance(record, Mapping):
            continue
        reads = record.get("reads", 0)
        writes = record.get("writes", 0)
        usage[name] = {
            "reads": reads if isinstance(reads, int) and not isinstance(reads, bool) else 0,
            "writes": writes if isinstance(writes, int) and not isinstance(writes, bool) else 0,
            "last_read_at": str(record.get("last_read_at") or ""),
            "last_written_at": str(record.get("last_written_at") or ""),
        }
    return usage


def write_skill_usage(directory: str | Path, usage: Mapping[str, Mapping[str, Any]]) -> bool:
    """Atomically persist the usage ledger; a ledger failure never breaks the tool."""
    target = usage_path(directory)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".usage-", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(dict(usage), stream, ensure_ascii=False, indent=2, sort_keys=True)
                stream.write("\n")
            os.replace(temporary, target)
        except OSError:
            Path(temporary).unlink(missing_ok=True)
            return False
    except OSError:
        return False
    return True


class SkillTool:
    """List, read and author the durable procedures kept as skill files."""

    name = "skill"
    # It can write skill files (durable runtime matter), so the planning pass
    # must never carry it; plan_toolset picks by name and checks this kind.
    capability_kind = "write"

    ACTIONS = ("list", "read", "write")
    MAX_LIST_ITEMS = 200

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        writable_root: str | Path | None = None,
        max_body_chars: int = MAX_BODY_CHARS,
        max_skills: int | None = None,
    ) -> None:
        self.root = Path(root) if root is not None else Path.cwd()
        self.writable_root = Path(writable_root) if writable_root is not None else None
        self.max_body_chars = max_body_chars
        self.max_skills = max_skills

    @property
    def writable_path(self) -> Path:
        """The directory action='write' targets (env override or repo fallback)."""
        return writable_skills_root(self.root, writable_root=self.writable_root)

    @property
    def skill_limit(self) -> int:
        if self.max_skills is not None:
            return self.max_skills
        raw = os.getenv(SKILLS_MAX_COUNT_ENV, "").strip()
        if not raw:
            return MAX_SKILLS_DEFAULT
        try:
            return int(raw)
        except ValueError:
            return MAX_SKILLS_DEFAULT

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "List, read or write the durable procedures kept in this organism's skills directory. "
                    "The prompt carries only an index of them, so action='list' shows every skill with its "
                    "description and action='read' returns one body in full -- do that before re-deriving a "
                    "procedure that may already be written down. action='write' saves a new procedure or "
                    f"replaces an existing skill file in {self.writable_path} (durable runtime matter, editable "
                    "and not git-tracked): pass name, optional description and body markdown. Save a skill when you "
                    "derive a repeatable procedure worth reusing; keep it short and concrete."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": list(self.ACTIONS)},
                        "name": {"type": "string", "description": "Skill name (lowercase letters, digits, . _ -); required for action='read' and action='write'."},
                        "description": {"type": "string", "description": "One-line summary shown in the prompt index (action='write'); derived from the first line when omitted."},
                        "body": {"type": "string", "description": "Full procedure body in markdown (action='write')."},
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
        }

    def _record_usage(self, name: str, action: str) -> dict[str, Any]:
        """Bump one skill's durable usage counters (PluginRSI/Memento-Skills feedback)."""
        directory = self.writable_path
        usage = read_skill_usage(directory)
        entry = usage.setdefault(name, {"reads": 0, "writes": 0, "last_read_at": "", "last_written_at": ""})
        now = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
        if action == "read":
            entry["reads"] = int(entry.get("reads") or 0) + 1
            entry["last_read_at"] = now
        else:
            entry["writes"] = int(entry.get("writes") or 0) + 1
            entry["last_written_at"] = now
        write_skill_usage(directory, usage)
        return entry

    def execute(self, arguments: dict[str, object], *, idempotency_key: str) -> dict[str, object]:
        action = str(arguments.get("action") or "").strip().lower()
        if action not in self.ACTIONS:
            return {"ok": False, "error": f"action must be one of {', '.join(self.ACTIONS)}"}
        if action == "list":
            directories = skills_directories(self.root, writable_root=self.writable_root)
            skills = discover(self.root, writable_root=self.writable_root)[: self.MAX_LIST_ITEMS]
            usage = read_skill_usage(self.writable_path)
            return {
                "ok": True,
                "result": {
                    "root": str(self.writable_path),
                    "directories": [str(path) for path in directories],
                    "count": len(skills),
                    "skills": [
                        {
                            "name": skill.name,
                            "description": skill.description,
                            "reads": int((usage.get(skill.name) or {}).get("reads") or 0),
                            "writes": int((usage.get(skill.name) or {}).get("writes") or 0),
                            "last_read_at": str((usage.get(skill.name) or {}).get("last_read_at") or ""),
                        }
                        for skill in skills
                    ],
                },
            }
        if action == "write":
            return self._write(arguments)
        name = str(arguments.get("name") or "").strip()
        if not name:
            return {"ok": False, "error": "name is required for action='read'"}
        try:
            body = read_skill(self.root, name, max_chars=self.max_body_chars, writable_root=self.writable_root)
        except SkillError as error:
            return {"ok": False, "error": str(error)}
        except OSError as error:
            return {"ok": False, "error": f"could not read {name}: {error}"}
        normalized = name.strip().lower()
        usage_entry = self._record_usage(normalized, "read")
        return {
            "ok": True,
            "result": {
                "name": normalized,
                "chars": len(body),
                "body": body,
                "reads": int(usage_entry.get("reads") or 0),
            },
        }

    def _write(self, arguments: dict[str, object]) -> dict[str, object]:
        name = str(arguments.get("name") or "").strip().lower()
        if not name or not SKILL_NAME_PATTERN.match(name) or name in SKIP_STEMS:
            return {"ok": False, "error": f"invalid skill name: {arguments.get('name')!r}; use lowercase letters, digits, dots, underscores or dashes"}
        body = arguments.get("body")
        if not isinstance(body, str) or not body.strip():
            return {"ok": False, "error": "body is required for action='write'"}
        if len(body) > self.max_body_chars:
            return {"ok": False, "error": f"body is too long ({len(body)} chars; limit {self.max_body_chars})"}
        description_arg = arguments.get("description")
        if description_arg is not None and not isinstance(description_arg, str):
            return {"ok": False, "error": "description must be a string"}
        description = (description_arg or "").strip().replace("\n", " ")
        if not description:
            description = _first_meaningful_line(body)
        description = _clip(description, MAX_DESCRIPTION_CHARS)
        if not description:
            return {"ok": False, "error": "body has no prose to describe the skill; pass description"}
        directory = self.writable_path
        skill_limit = self.skill_limit
        try:
            existing_skills = discover(self.root, writable_root=self.writable_root)
            if skill_limit > 0 and name not in {skill.name for skill in existing_skills} and len(existing_skills) >= skill_limit:
                return {"ok": False, "error": f"skill limit reached ({skill_limit}); consolidate or replace an existing skill instead of adding a new one"}
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"{name}{SKILL_SUFFIX}"
            existed = target.exists()
            snapshot = ""
            if existed:
                history = directory / SKILL_HISTORY_DIRNAME / name
                history.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
                snapshot_path = history / f"{stamp}{SKILL_SUFFIX}"
                snapshot_path.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
                snapshot = str(snapshot_path)
                for stale in sorted(history.glob(f"*{SKILL_SUFFIX}"))[:-MAX_HISTORY_VERSIONS]:
                    stale.unlink(missing_ok=True)
            content = f"---\nname: {name}\ndescription: {description}\n---\n\n{body.strip()}\n"
            target.write_text(content, encoding="utf-8")
        except OSError as error:
            return {"ok": False, "error": f"could not write skill {name}: {error}"}
        lowered = description.casefold()
        warnings = [
            f"similar skill exists: {other.name}"
            for other in existing_skills
            if other.name != name and other.description.casefold() == lowered
        ]
        self._record_usage(name, "write")
        result: dict[str, object] = {"name": name, "path": str(target), "description": description, "chars": len(body), "updated": existed}
        if snapshot:
            result["snapshot"] = snapshot
        if warnings:
            result["warnings"] = warnings
        return {"ok": True, "result": result}
