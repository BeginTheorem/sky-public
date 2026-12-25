"""Owner-editable prompts, stored as files at the run root.

``prompts/`` is the single source of the text the organism reads: a scalar in
``<name>.txt``, the agenda and the canonical memories in ``<name>.json``. There is no
built-in copy -- the files *are* the prompts. They are tracked in git, so an edit is
versioned and the worktree stays clean (a dirty tracked file is quarantined at the
next wake, which would undo it).

``SOUL.md`` is not copied here: it is already a file at the run root and is edited in
place.

Readers call :func:`load`; the module constants bind from it at import, so an edit
takes effect on the next process start.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TEXT = "text"
ROADMAP = "roadmap"
MEMORIES = "memories"
SOUL = "soul"


@dataclass(frozen=True)
class PromptSpec:
    """One prompt file: its name, its label and its shape."""

    name: str
    label: str
    kind: str


SPECS: tuple[PromptSpec, ...] = (
    PromptSpec("system", "SYSTEM", TEXT),
    PromptSpec("soul", "SOUL.md", SOUL),
    PromptSpec("bootstrap_goal", "Bootstrap · цель", TEXT),
    PromptSpec("bootstrap_task", "Bootstrap · задача", TEXT),
    PromptSpec("plan_instruction", "Plan-инструкция", TEXT),
    PromptSpec("react_loop_role_suffix", "Роль ReAct-эпизода", TEXT),
    PromptSpec("planner_instruction", "Промпт планировщика", TEXT),
    PromptSpec("fallback_task", "Fallback · задача", TEXT),
    PromptSpec("fallback_expected_fact", "Fallback · критерий", TEXT),
    PromptSpec("external_seek_task", "External-seek · задача", TEXT),
    PromptSpec("external_seek_expected_fact", "External-seek · критерий", TEXT),
    PromptSpec("roadmap_tasks", "Повестка (ROADMAP_TASKS)", ROADMAP),
    PromptSpec("canonical_memories", "Канонические памятки", MEMORIES),
)

BY_NAME: dict[str, PromptSpec] = {spec.name: spec for spec in SPECS}


def root_dir() -> Path:
    """The run root: ``SKYNET_ROOT``, else the checkout this module sits in."""
    configured = os.getenv("SKYNET_ROOT", "").strip()
    return Path(configured) if configured else Path(__file__).resolve().parents[2]


def seeds_dir() -> Path:
    """Tracked seed files shipped inside the package."""
    return Path(__file__).resolve().parents[1] / "seeds"


def ensure_runtime_files(root: Path | None = None) -> None:
    """Materialize missing runtime prompt/SOUL files from the packaged seeds.

    Existing runtime files are never overwritten: prompts and SOUL.md are the
    organism's editable matter, and a clean start is the explicit reset path.
    """
    root = Path(root) if root is not None else root_dir()
    prompts = root / "prompts"
    prompts.mkdir(parents=True, exist_ok=True)
    seed_prompts = seeds_dir() / "prompts"
    if seed_prompts.is_dir():
        for item in seed_prompts.iterdir():
            if not item.is_file():
                continue
            target = prompts / item.name
            if not target.exists():
                target.write_bytes(item.read_bytes())
    soul = root / "SOUL.md"
    seed_soul = seeds_dir() / "SOUL.md"
    if not soul.exists() and seed_soul.is_file():
        soul.write_bytes(seed_soul.read_bytes())


def reset_runtime_files(root: Path | None = None) -> None:
    """Recreate the editable prompt, SOUL.md and skills matter from the seeds."""
    import shutil

    root = Path(root) if root is not None else root_dir()
    prompts = root / "prompts"
    if prompts.exists():
        shutil.rmtree(prompts)
    soul = root / "SOUL.md"
    if soul.exists():
        soul.unlink()
    skills = root / "skills"
    if skills.exists():
        shutil.rmtree(skills)
    skills.mkdir(parents=True, exist_ok=True)
    ensure_runtime_files(root)


def prompts_dir() -> Path:
    """Where the prompt files live (``SKYNET_PROMPTS_DIR`` overrides the default)."""
    configured = os.getenv("SKYNET_PROMPTS_DIR", "").strip()
    return Path(configured) if configured else root_dir() / "prompts"


def spec(name: str) -> PromptSpec:
    if name not in BY_NAME:
        raise KeyError(f"unknown prompt: {name}")
    return BY_NAME[name]


def file_path(name: str) -> Path:
    """The file a prompt is read from and written to."""
    entry = spec(name)
    if entry.kind == SOUL:
        return root_dir() / "SOUL.md"
    return prompts_dir() / f"{entry.name}.{'txt' if entry.kind == TEXT else 'json'}"


def _seed_file_path(name: str) -> Path | None:
    entry = spec(name)
    if entry.kind == SOUL:
        candidate = seeds_dir() / "SOUL.md"
    else:
        filename = f"{entry.name}.{'txt' if entry.kind == TEXT else 'json'}"
        candidate = seeds_dir() / "prompts" / filename
    return candidate if candidate.is_file() else None


def _decode(entry: PromptSpec, text: str) -> Any:
    """Turn a file's bytes into the value readers expect."""
    if entry.kind == TEXT:
        return text
    data = json.loads(text)
    if entry.kind == ROADMAP:
        if not isinstance(data, list):
            raise ValueError("roadmap_tasks must be a JSON list")
        return tuple((str(item["title"]), str(item["expected_fact"])) for item in data)
    if entry.kind == MEMORIES:
        if not isinstance(data, list):
            raise ValueError("canonical_memories must be a JSON list")
        return tuple(str(item) for item in data)
    raise ValueError(f"unknown prompt kind: {entry.kind}")


def load(name: str) -> Any:
    """The prompt's value, read from its runtime file or the packaged seed."""
    entry = spec(name)
    path = file_path(name)
    if not path.exists():
        explicit = os.getenv("SKYNET_PROMPTS_DIR", "").strip() if entry.kind != SOUL else os.getenv("SKYNET_ROOT", "").strip()
        if not explicit:
            seed = _seed_file_path(name)
            if seed is not None:
                path = seed
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"prompt file is missing: {path}") from exc
    return text if entry.kind == SOUL else _decode(entry, text)


def load_text(name: str) -> str:
    """``load`` for the scalar prompts, which is all the text ones."""
    return str(load(name))


def to_api(entry: PromptSpec, value: Any) -> Any:
    """The JSON-able shape the WebUI reads and writes (lists become objects)."""
    if entry.kind == ROADMAP:
        return [{"title": title, "expected_fact": fact} for title, fact in value]
    if entry.kind == MEMORIES:
        return [str(item) for item in value]
    return value


def validate(name: str, value: Any) -> None:
    """Raise the same errors ``save`` would, without touching disk.

    The WebUI validates the whole batch before writing the first file: a
    half-saved prompt set (first edit valid, second rejected) was the state
    the old per-file loop left behind.
    """
    entry = spec(name)
    if entry.kind == ROADMAP and (not isinstance(value, list) or not all(isinstance(item, dict) and "title" in item and "expected_fact" in item for item in value)):
        raise ValueError("roadmap_tasks must be a list of {title, expected_fact}")
    if entry.kind == MEMORIES and (not isinstance(value, list) or not all(isinstance(item, str) for item in value)):
        raise ValueError("canonical_memories must be a list of strings")
    if entry.kind in {TEXT, SOUL} and not isinstance(value, str):
        raise ValueError(f"{name} must be a string")


def save(name: str, value: Any) -> Path:
    """Write a prompt file atomically, validating the shape of the list prompts."""
    entry = spec(name)
    path = file_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    validate(name, value)
    payload = str(value) if entry.kind in {TEXT, SOUL} else json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, path)
    return path


def read_all() -> list[dict[str, Any]]:
    """Every prompt with its current value, for the WebUI."""
    return [
        {"name": entry.name, "label": entry.label, "kind": entry.kind, "value": to_api(entry, load(entry.name))}
        for entry in SPECS
    ]
