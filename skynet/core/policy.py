from __future__ import annotations

import contextlib
import fnmatch
import ipaddress
import json
import os
import re
import shlex
import socket
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path


class PolicyError(PermissionError):
    pass


@dataclass(frozen=True, slots=True)
class WorkspaceProfile:
    """Declarative access zones of one workspace.

    The policy classifier used to read module-level constants hard-wired to the
    SkyNet tree. A different agent (or a test) swaps the profile instead of
    patching the classifier: deny/allow zones, credential files and the
    self-preservation/rollback paths are data.
    """

    hard_deny_prefixes: tuple[str, ...] = ("skynet/", ".git/", "config/", ".venv/")
    hard_deny_files: tuple[str, ...] = ("AGENTS.md", "pyproject.toml", "uv.lock")
    allow_all_prefixes: tuple[str, ...] = ("prompts/", "skills/")
    allow_all_files: tuple[str, ...] = ("SOUL.md",)
    # Credential files: reading them through a tool is as denied as writing them.
    # The keys inside belong to the provider chain, and tool output reaches the model.
    secret_files: tuple[str, ...] = ("config/skynet.env", "config/deploy.env", ".env")
    # Soft contour inside the tree: touching these needs an explicit repeat.
    self_preserve_paths: tuple[str, ...] = ("state/", "config/skynet.env", "devtools/")
    # The resurrection mechanism is a hard deny: repetition never overrides it.
    resurrection_paths: tuple[str, ...] = (
        ".git/",
        "skynet/core/skynet-startup-rollback.sh",
        "skynet/core/rollback.sh",
        ".env",
    )
    # Home-relative directories a destructive shell command must never touch.
    protected_home_subtrees: tuple[str, ...] = (".skynet", ".ssh", ".gnupg", ".config/systemd")

    @property
    def hard_deny_dirs(self) -> tuple[str, ...]:
        return tuple(item.rstrip("/") for item in self.hard_deny_prefixes)

    @property
    def allow_all_dirs(self) -> tuple[str, ...]:
        return tuple(item.rstrip("/") for item in self.allow_all_prefixes)

    @classmethod
    def from_mapping(cls, data: dict[str, object]) -> WorkspaceProfile:
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown workspace profile keys: {', '.join(unknown)}")
        values: dict[str, tuple[str, ...]] = {}
        for key, value in data.items():
            if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
                raise TypeError(f"workspace profile field {key!r} must be a list of strings")
            values[key] = tuple(value)
        return cls(**values)

    @classmethod
    def from_file(cls, path: str | Path) -> WorkspaceProfile:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TypeError("workspace profile file must contain a JSON object")
        return cls.from_mapping(data)


DEFAULT_WORKSPACE_PROFILE = WorkspaceProfile()


# Soft contour inside the tree: touching these is not blocked; it requires an
# explicit confirmation by re-running the exact same command. Code, config and
# tests are hard-denied by the zone classifier below, prompts/SOUL/skills are
# free, and these few paths are the reminder layer beside the classifier.
SELF_PRESERVE_PATHS: tuple[str, ...] = DEFAULT_WORKSPACE_PROFILE.self_preserve_paths
RESURRECTION_PATHS: tuple[str, ...] = DEFAULT_WORKSPACE_PROFILE.resurrection_paths

MUTATING_TOKENS: tuple[str, ...] = (
    "rm ", "rm -", "mv ", "cp ", "tee ", "touch ", "mkdir ", "rmdir ", "ln ", "install ",
    "sed -i", "truncate", "dd ", "unlink",
    "shred", "chmod", "chown", ">", ">>", "git reset", "git clean", "git checkout",
    "git push", "git rm", "worktree remove", "worktree prune",
)

_CD_TARGET_PATTERN = re.compile(
    r"(?:^|[;&|()\s])(?:cd|pushd)\s+(?P<target>\"[^\"]*\"|'[^']*'|[^\s;&|()]+)"
)

_QUOTED_PATTERN = re.compile(r"'[^']*'|\"[^\"]*\"")
_QUOTE_CHARS = re.compile(r"['\"]")
# `>&` is a redirect too: in bash `>&file` sends stdout+stderr to file, while
# `2>&1` only duplicates a descriptor and writes nothing. Redirects are matched
# on the de-quoted text, so a quoted destination cannot hide behind its quotes.
_REDIRECT_PATTERN = re.compile(r"(?P<op>>>?|>&)\s*(?P<target>[^\s;&|()>]+)")
_SAFE_REDIRECT_TARGETS = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr"})

# An absolute path named as an argument (``rm /tmp/x``, ``cp a /tmp/b``). Relative arguments
# are deliberately not collected: telling a source from a destination is shell parsing this
# guard does not attempt, and a bare relative write from inside the tree stays denied anyway.
_ABSOLUTE_PATH_TOKEN = re.compile(r"(?<![\w./\-])/[A-Za-z0-9._/\-]+")
_REDIRECT_TOKENS = (">", ">>", ">&")
_DESTRUCTIVE_TOKENS = tuple(token for token in MUTATING_TOKENS if token not in _REDIRECT_TOKENS)

# A protected path is matched on path boundaries, not as a bare substring. The
# credential entry ``.env`` is a substring of ``skynet.env`` (the config file,
# which sits in the *soft* contour) and of any ``*.env`` name, so a substring
# test hard-denied a command that merely named the config file: all 181 live
# ``policy_denied`` rows carried ``protected_path: ".env"``. A directory entry
# that already ends in ``/`` is a prefix and may be followed by anything, so
# ``state/`` matches ``state/db`` while still excluding ``prostate/``.
_BOUNDARY_BEFORE = r"(?<![A-Za-z0-9_.\-])"
_BOUNDARY_AFTER = r"(?![A-Za-z0-9_.\-])"


def protected_path_present(path: str, text: str) -> bool:
    """Whether ``path`` occurs in ``text`` on path boundaries, not as a fragment.

    A directory entry (``.git/``) also matches the bare name (``rm -rf .git``):
    the trailing slash is how the entry is written, not a requirement on the
    command. The boundary guards still keep ``prostate/`` and ``foo.git`` out.
    """
    haystack = text.casefold()
    needles = [path.casefold()]
    if path.endswith("/"):
        needles.append(path[:-1].casefold())
    for needle in needles:
        suffix = "" if needle.endswith("/") else _BOUNDARY_AFTER
        if re.search(_BOUNDARY_BEFORE + re.escape(needle) + suffix, haystack) is not None:
            return True
    return False


def _redirect_targets(text: str) -> tuple[str, ...]:
    """File destinations of every `>`/`>>`/`>&`; descriptor dups (`2>&1`) excluded."""
    targets: list[str] = []
    for match in _REDIRECT_PATTERN.finditer(text):
        target = match.group("target")
        if match.group("op") == ">&" and target.isdigit():
            continue
        if target in _SAFE_REDIRECT_TARGETS:
            continue
        targets.append(target)
    return tuple(targets)


def mutation_tokens(text: str) -> tuple[str, ...]:
    """Return the tokens in ``text`` that would really mutate a file.

    Two refinements over a plain substring test, both measured on the live
    event log, where 76 of 149 recorded denials were false positives:

    * a quoted span is data, not shell syntax, so a command that merely greps
      for the literal name of a protected file is not a mutation;
    * a redirect counts only when its target is outside /dev/null, so the
      stderr operators 2>&1 and 2>/dev/null are not mutations.

    Redirects are matched on the de-quoted text, because a quoted destination
    (`> "state/skynet.sqlite3"`, `>> 'config/skynet.env'`) is still a write and
    must not slip through; destructive command names are matched on the text
    with quoted spans removed, so a quoted word is never read as a command.
    """
    unquoted = _QUOTED_PATTERN.sub(" ", text)
    dequoted = _QUOTE_CHARS.sub("", text)
    tokens = [token for token in _DESTRUCTIVE_TOKENS if token in unquoted]
    for match in _REDIRECT_PATTERN.finditer(dequoted):
        op = match.group("op")
        target = match.group("target")
        if op == ">&" and target.isdigit():
            continue
        if target in _SAFE_REDIRECT_TARGETS:
            continue
        tokens.append(">" if op == ">&" else op)
    return tuple(tokens)


def self_preservation_warning(command: str, protected: Sequence[str] = SELF_PRESERVE_PATHS) -> str | None:
    """Return the critical path a command would mutate, if any.

    Only the combination of a protected path and a real mutation is flagged.
    A protected path counts when it appears outside quotes, when it is the
    destination of a redirect (quoted or not), or when a destructive command
    name is present and the path appears anywhere once quotes are removed
    (the command's target may itself be quoted or split across quotes).
    Reading a protected path, or merely naming it inside a quoted pattern, is
    observation and is not flagged.
    """
    text = command.casefold()
    unquoted = _QUOTED_PATTERN.sub(" ", text)
    dequoted = _QUOTE_CHARS.sub("", text)
    targets = _redirect_targets(dequoted)
    destructive = any(token in unquoted for token in _DESTRUCTIVE_TOKENS)
    hit = next(
        (
            path
            for path in protected
            if protected_path_present(path, unquoted)
            or any(protected_path_present(path, target) for target in targets)
            or (destructive and protected_path_present(path, dequoted))
        ),
        None,
    )
    if hit is None:
        return None
    if not mutation_tokens(text):
        return None
    return hit


def resurrection_denial(command: str, protected: Sequence[str] = RESURRECTION_PATHS) -> str | None:
    """Return a hard-denied resurrection path a command would mutate."""
    return self_preservation_warning(command, protected)


# Root is not reached through bash: it goes through the sudo gate, which asks the owner
# first. A second path to root would make that gate decorative — the account holds
# NOPASSWD sudo, so nothing but this refusal stands between a stray command and root.
_SUDO_INVOCATION = re.compile(
    r"(?:^|[;&|(\n]|\$\(|&&|\|\|)\s*(?:(?P<word>sudo|doas|pkexec)\s|su(?:\s+-|\s+root\b|\s*$))",
    re.IGNORECASE,
)


def sudo_denial(command: str) -> str | None:
    """The word that should have gone to the sudo gate instead of bash.

    A word-boundary match in command position, on the literal text: it does not see
    through variables, aliases, ``xargs`` or ``env``, so this is a guardrail against the
    obvious path, not a proof that bash cannot reach root. Mentioning ``sudo`` inside a
    quote (a grep pattern, a document) is not an invocation and stays allowed.
    """
    match = _SUDO_INVOCATION.search(command)
    if match is None:
        return None
    return match.group("word") or "su"


# Host-level catastrophe patterns (Hermes-style hardline): no confirmation, no repeat
# override. SkyNet runs as a local user without a container, so a shell mistake could
# destroy the host, her home, or her own service. These commands are refused outright.
_CMD_START = r"(?:^|[;&|(\n]|\$\(|`|\s-c\s+)\s*"

_HARDLINE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            _CMD_START
            + r"(?:mkfs(?:\.[a-z0-9]+)?|fdisk|sfdisk|parted|wipefs|blkdiscard|cryptsetup|mdadm|losetup)\b"
        ),
        "disk or block-device manipulation",
    ),
    (
        re.compile(
            _CMD_START
            + r"dd\b[^;&|\n]*\bof=/dev/(?!(?:null|zero|stdout|stderr|fd/|tty)\b)"
        ),
        "raw write to a device with dd",
    ),
    (
        re.compile(
            _CMD_START + r"(?:shutdown|reboot|poweroff|halt)\b"
        ),
        "host power control",
    ),
    (
        re.compile(_CMD_START + r"(?:init|telinit)\s+[06]\b"),
        "host runlevel change",
    ),
    (
        re.compile(
            _CMD_START
            + r"(?:sudo\s+)?systemctl\b[^;&|\n]*\b"
            + r"(?:poweroff|reboot|halt|kexec|suspend|hibernate|isolate|rescue|emergency|"
            + r"stop|restart|kill|disable|mask|unmask)\b"
        ),
        "systemd unit or host power control",
    ),
    (
        re.compile(
            _CMD_START + r":\s*\(\s*\)\s*\{[^}]*:\s*\|\s*:",
        ),
        "fork bomb",
    ),
    (
        re.compile(
            _CMD_START
            + r"(?:curl|wget|fetch)\b[^|;\n]*\|\s*(?:sudo\s+)?"
            + r"(?:/[\w./-]+/)?(?:(?:ba|z|da|k)?sh|python3?|perl|ruby|node)\b"
        ),
        "piping remote content directly into an interpreter",
    ),
    (
        re.compile(
            _CMD_START + r"(?:bash|sh|zsh|dash)\s+<\(\s*(?:curl|wget)\b"
        ),
        "running remote content through process substitution",
    ),
    (
        re.compile(
            _CMD_START + r"(?:nc|ncat|netcat)\b[^;&|\n]*\s-e\s"
        ),
        "netcat execution shell",
    ),
    (
        re.compile(
            _CMD_START + r"bash\b[^;&|\n]*>\s*/dev/(?:tcp|udp)/"
        ),
        "reverse shell over /dev/tcp",
    ),
    (
        re.compile(
            _CMD_START
            + r"(?:kill|pkill|killall)\b[^;&|\n]*(?:\$PPID|\$\(\s*pgrep|(?:^|\s)-1(?:\s|$)|\s1(?:\s|$))"
        ),
        "killing the parent or a whole process table",
    ),
    (
        re.compile(_CMD_START + r"killall5\b"),
        "killing every process",
    ),
    (
        re.compile(_CMD_START + r"(?:pkill|killall)\b[^;&|\n]*\bskynet\b"),
        "killing the organism's own processes by name",
    ),
    (
        re.compile(
            _CMD_START
            + r"xargs\b[^;&|\n]*\b(?:rm|shred|truncate)\b"
        ),
        "piping arbitrary input into a destructive command",
    ),
)

_HARDLINE_SYSTEM_SUBTREES = (
    "/etc",
    "/usr",
    "/var",
    "/boot",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/proc",
    "/sys",
    "/dev",
    "/root",
    "/opt",
    "/srv",
)
_HARDLINE_EXACT_ROOTS = ("/", "/home", "/tmp")
_HARDLINE_DESTRUCTIVE = re.compile(
    _CMD_START
    + r"(?P<cmd>rm|find|chmod|chown|mv|cp|install|touch|mkdir|rmdir|ln|truncate|shred|tee|sed|dd)\b(?P<args>[^;&|\n]*)"
)


def _hardline_args(raw: str) -> list[str]:
    try:
        return shlex.split(raw, posix=True)
    except ValueError:
        return raw.split()


def _unresolved_variable(raw: str, cwd: Path, home: Path) -> bool:
    """A target still carrying a shell variable after the known expansions.

    ``rm -rf $D`` cannot be classified: the variable may name anything, so a
    destructive command with such a target is refused outright (deny-by-default).
    """
    expanded = (
        raw.replace("${HOME}", str(home))
        .replace("$HOME", str(home))
        .replace("${PWD}", str(cwd))
        .replace("$PWD", str(cwd))
    )
    return "$" in expanded


def _resolve_destructive_target(raw: str, cwd: Path, home: Path) -> tuple[Path, bool] | None:
    text = raw.strip()
    if not text:
        return None
    text = (
        text.replace("${HOME}", str(home))
        .replace("$HOME", str(home))
        .replace("${PWD}", str(cwd))
        .replace("$PWD", str(cwd))
    )
    if text == "~":
        text = str(home)
    elif text.startswith("~/"):
        text = str(home / text[2:])
    globbed = any(char in text for char in "*?[")
    base = re.split(r"[*?\[]", text, maxsplit=1)[0] if globbed else text
    if globbed and (not base or base.endswith("/")):
        base = base or "/"
    path = Path(base) if base else Path(".")
    if not path.is_absolute():
        path = cwd / path
    with contextlib.suppress(OSError):
        path = path.resolve()
    return path, globbed


def _hardline_target(
    path: Path, globbed: bool, cwd: Path, home: Path, workspace: Path | None,
    profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE,
) -> str | None:
    root = Path("/")
    if path == root:
        return "/"
    for raw_root in _HARDLINE_EXACT_ROOTS[1:]:
        exact = Path(raw_root)
        if path == exact or _is_within(exact, path):
            return raw_root
    if path == home or _is_within(home, path):
        return "~"
    protected_subtrees = [home / item for item in profile.protected_home_subtrees]
    for subtree in protected_subtrees:
        if path == subtree or _is_within(path, subtree) or _is_within(subtree, path):
            return str(subtree)
    if workspace is not None:
        # The workspace itself (or an ancestor of it) is catastrophic; ordinary
        # files inside it are classified by classify_workspace_mutation instead.
        workspace_root = workspace.resolve()
        if path == workspace_root or _is_within(workspace_root, path):
            return str(workspace_root)
    for item in _HARDLINE_SYSTEM_SUBTREES:
        subtree = Path(item)
        if path == subtree or _is_within(path, subtree) or _is_within(subtree, path):
            return str(subtree)
    if globbed and (_is_within(path, home) or _is_within(home, path)):
        return "~"
    if globbed and path == cwd.resolve():
        return str(path)
    return None


def _hardline_destructive_targets(cmd: str, args: list[str]) -> list[str] | None:
    """Paths a destructive command names, or None when the segment is harmless."""
    if cmd == "sed":
        if not any(arg == "-i" or arg.startswith(("-i", "--in-place=")) or arg == "--in-place" for arg in args):
            return None
        targets = [arg for arg in args if not arg.startswith("-")]
        return targets[1:] if targets else []
    if cmd == "dd":
        return [arg[3:] for arg in args if arg.startswith("of=")]
    return [arg for arg in args if not arg.startswith("-")]


def _hardline_scan_targets(
    cmd: str,
    targets: Sequence[str],
    cwd_path: Path,
    home_path: Path,
    workspace_path: Path | None,
    *,
    redirect: bool = False,
    profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE,
) -> str | None:
    for raw in targets:
        if raw in {">", ">>", "&>", "2>&1"}:
            continue
        if not redirect and _unresolved_variable(raw, cwd_path, home_path):
            return f"destructive {cmd} with an unresolved variable target '{raw}'"
        resolved = _resolve_destructive_target(raw, cwd_path, home_path)
        if resolved is None:
            continue
        label = _hardline_target(resolved[0], resolved[1], cwd_path, home_path, workspace_path, profile)
        if label is not None:
            return f"{'redirect into' if redirect else 'destructive ' + cmd + ' on'} protected path '{label}'"
    return None


def _hardline_find_verdict(
    args: list[str], cwd_path: Path, home_path: Path, workspace_path: Path | None,
    profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE,
) -> str | None:
    destructive = "-delete" in args or (
        any(arg.startswith("-exec") for arg in args)
        and any(token in {"rm", "shred", "truncate", "unlink"} for token in args)
    )
    if not destructive:
        return None
    paths: list[str] = []
    for arg in args:
        if arg.startswith(("-", "(", "!")):
            break
        paths.append(arg)
    if not paths:
        paths = ["."]
    for raw in paths:
        if _unresolved_variable(raw, cwd_path, home_path):
            return f"destructive find with an unresolved variable target '{raw}'"
        resolved = _resolve_destructive_target(raw, cwd_path, home_path)
        if resolved is None:
            continue
        label = _hardline_target(resolved[0], resolved[1], cwd_path, home_path, workspace_path, profile)
        if label is not None:
            return f"destructive find on protected path '{label}'"
    return None


def hardline_denial(
    command: str,
    *,
    cwd: Path | None = None,
    workspace: Path | None = None,
    home: Path | None = None,
    profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE,
) -> str | None:
    """Unconditional refusal for commands that could end SkyNet or damage the host.

    Local user, no container: this is still a command-layer guardrail, not a kernel
    sandbox. It blocks what a shell mistake usually reaches -- disk/device destruction,
    host power control, fork bombs, remote ``| sh``, reverse shells, killing the parent,
    and recursive destruction of system roots, the agent's home, its workspace, or the
    durable state inside the checkout. Unlike the soft self-preserve denylist, repeating the
    command never overrides it. Returns the category or path label on a block.
    """
    if not command or not command.strip():
        return None
    cwd_path = Path(cwd or os.getcwd()).resolve()
    home_path = Path(home or Path.home()).resolve()
    workspace_path = workspace.resolve() if workspace is not None else None
    text = command.casefold()
    dequoted = _QUOTE_CHARS.sub("", text)

    # Pattern rules run on the de-quoted text so quotes cannot hide a dangerous word;
    # command position still prevents a quoted mention inside `printf` from matching.
    for pattern, reason in _HARDLINE_PATTERNS:
        if pattern.search(dequoted):
            return reason

    for match in _HARDLINE_DESTRUCTIVE.finditer(dequoted):
        cmd = match.group("cmd").casefold()
        args = _hardline_args(match.group("args"))
        if cmd == "find":
            verdict = _hardline_find_verdict(args, cwd_path, home_path, workspace_path, profile)
            if verdict is not None:
                return verdict
            continue
        targets = _hardline_destructive_targets(cmd, args)
        if targets is None:
            continue
        verdict = _hardline_scan_targets(cmd, targets, cwd_path, home_path, workspace_path, profile=profile)
        if verdict is not None:
            return verdict
    # Also catch redirect destinations to protected subtrees (state, ssh keys, systemd units).
    verdict = _hardline_scan_targets(
        "redirect", _redirect_targets(dequoted), cwd_path, home_path, workspace_path, redirect=True, profile=profile
    )
    if verdict is not None:
        return verdict
    return None


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


# ── Workspace access zones ─────────────────────────────────────────────────────
# Protected code/config is hard-denied (the self-improvement contour owns it),
# editable matter is free, and the rest of the tree asks once. The classifier
# parses the shell line into segments and words -- quotes, escapes and tabs
# included -- instead of matching substrings: a guard that cannot see a write
# must not wave it through. It is still a guardrail, not a sandbox: obfuscated
# interpreter code can hide a write, so unresolvable constructs (variables in a
# target, an unknown directory after `cd -`, an unreadable script) are denied by
# default when they could land inside the tree.

HARD_DENY_PREFIXES: tuple[str, ...] = DEFAULT_WORKSPACE_PROFILE.hard_deny_prefixes
HARD_DENY_FILES: tuple[str, ...] = DEFAULT_WORKSPACE_PROFILE.hard_deny_files
ALLOW_ALL_PREFIXES: tuple[str, ...] = DEFAULT_WORKSPACE_PROFILE.allow_all_prefixes
ALLOW_ALL_FILES: tuple[str, ...] = DEFAULT_WORKSPACE_PROFILE.allow_all_files
SECRET_FILES: tuple[str, ...] = DEFAULT_WORKSPACE_PROFILE.secret_files

_MUTATION_HEADS = frozenset(
    {
        "rm", "mv", "cp", "tee", "touch", "mkdir", "rmdir", "ln", "install",
        "truncate", "shred", "unlink", "chmod", "chown", "rsync", "tar", "unzip",
        "zip", "cpio", "gzip", "bzip2", "xz", "zstd",
    }
)
_FIND_DESTRUCTIVE_OPTIONS = frozenset(
    {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls"}
)
_INTERPRETER_HEADS = frozenset({"python", "python3", "perl", "ruby", "node", "nodejs", "php", "lua"})
_SHELL_HEADS = frozenset({"bash", "sh", "zsh", "dash", "ksh"})
_WRAPPER_HEADS = frozenset({"env", "nohup", "time", "timeout", "setsid", "command", "exec", "nice", "ionice", "stdbuf"})
_READ_FILE_HEADS = frozenset(
    {
        "cat", "head", "tail", "less", "more", "nl", "od", "xxd", "strings", "tac", "bat",
        "source", ".", "grep", "egrep", "fgrep", "rg", "awk", "sed", "cut", "jq", "diff",
        "comm", "wc", "base64", "md5sum", "sha256sum", "sort", "uniq", "tr", "column",
        "fold", "paste", "join", "expand", "unexpand", "csplit", "split", "look",
    }
)
_GREP_HEADS = frozenset({"grep", "egrep", "fgrep", "rg"})
_GIT_READ_SUBCOMMANDS = frozenset(
    {
        "blame", "cat-file", "describe", "diff", "grep", "log", "ls-files", "ls-tree",
        "rev-parse", "shortlog", "show", "status", "version", "help",
    }
)
_GIT_LOCAL_WRITE_SUBCOMMANDS = frozenset(
    {
        "add", "am", "apply", "bisect", "checkout", "cherry-pick", "clean", "commit",
        "fetch", "merge", "mv", "pull", "push", "rebase", "reset", "restore", "revert",
        "rm", "stash", "switch", "worktree", "gc", "prune", "repack", "update-ref",
        "symbolic-ref", "maintenance", "multi-pack-index", "commit-graph",
    }
)
_UV_LOCK_SUBCOMMANDS = frozenset({"add", "remove", "lock", "upgrade", "init"})
_KNOWN_EXTENSIONS = frozenset(
    {
        "py", "sh", "bash", "md", "txt", "json", "toml", "lock", "env", "sqlite3", "sqlite",
        "db", "html", "js", "css", "yaml", "yml", "cfg", "ini", "log", "csv", "xml", "so",
        "whl", "tar", "gz", "zip", "bz2", "xz", "png", "jpg", "pdf", "service", "timer",
        "socket", "in", "conf", "pem", "key", "crt", "example", "jsonl",
    }
)
_SEGMENT_BREAKS = frozenset({";", "&&", "||", "|", "&", "\n", "(", ")"})
_REDIRECT_OPS = frozenset({">", ">>", "&>", "&>>", ">&", ">|"})
_INPUT_REDIRECT_OPS = frozenset({"<", "<<", "<<<", "<&"})
_CREDENTIAL_PARAMS = frozenset({"api_key", "apikey", "key", "token", "secret", "password", "authorization", "access_token"})
_MAX_PARSE_DEPTH = 3
_MAX_SCRIPT_BYTES = 256 * 1024
_CLEAN_NAME = re.compile(r"[A-Za-z0-9_.\-]+")
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*", re.DOTALL)


@dataclass(frozen=True, slots=True)
class PathVerdict:
    level: str
    path: str


def _shell_words(command: str) -> list[str] | None:
    """Quote/escape-aware words; ``None`` when the line does not parse at all."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars="();<>|&\n")
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError:
        return None


def _balanced_paren(text: str, open_index: int) -> tuple[str, int]:
    depth = 0
    for index in range(open_index, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return text[open_index + 1:index], index + 1
    return text[open_index + 1:], len(text)


def _substitution_spans(text: str) -> list[tuple[int, int, str]]:
    """``$(...)``, backtick and ``<(...)``/``>(...)`` spans with their inner text.

    Single-quoted spans are literal in bash and are skipped; double-quoted spans
    still expand, so they are scanned.
    """
    spans: list[tuple[int, int, str]] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "'":
            closing = text.find("'", index + 1)
            index = closing + 1 if closing != -1 else len(text)
            continue
        if char == "`":
            closing = text.find("`", index + 1)
            if closing != -1:
                spans.append((index, closing + 1, text[index + 1:closing]))
                index = closing + 1
                continue
        if char == "$" and index + 1 < len(text) and text[index + 1] == "(":
            inner, end = _balanced_paren(text, index + 1)
            spans.append((index, end, inner))
            index = end
            continue
        if char in "<>" and index + 1 < len(text) and text[index + 1] == "(":
            inner, end = _balanced_paren(text, index + 1)
            spans.append((index, end, inner))
            index = end
            continue
        index += 1
    return spans


def _resolve_target(raw: str, effective: Path) -> tuple[Path | None, bool]:
    """(resolved path, globbed); ``None`` when the target cannot be resolved."""
    if "$" in raw or "`" in raw:
        return None, False
    text = raw
    if text == "~":
        text = str(Path.home())
    elif text.startswith("~/"):
        text = str(Path.home() / text[2:])
    globbed = any(char in text for char in "*?[")
    base = re.split(r"[*?\[]", text, maxsplit=1)[0] if globbed else text
    if globbed and (not base or base.endswith("/")):
        base = base or "."
    candidate = Path(base) if base else Path(".")
    if not candidate.is_absolute():
        candidate = effective / candidate
    try:
        return candidate.resolve(), globbed
    except OSError:
        return None, globbed


def _classify_target(target: Path, root: Path, profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE) -> PathVerdict:
    rel = target.relative_to(root).as_posix()
    if rel in profile.hard_deny_files or rel in profile.hard_deny_dirs:
        return PathVerdict("hard", rel)
    if rel.startswith(profile.hard_deny_prefixes):
        return PathVerdict("hard", rel)
    if rel in profile.allow_all_files or rel in profile.allow_all_dirs or rel.startswith(profile.allow_all_prefixes):
        return PathVerdict("allow", rel)
    return PathVerdict("soft", rel or ".")


def _secret_verdict(target: Path, root: Path, profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE) -> PathVerdict | None:
    try:
        rel = target.relative_to(root).as_posix()
    except ValueError:
        return None
    return PathVerdict("hard", rel) if rel in profile.secret_files else None


def _secret_pattern_verdict(raw: str, effective: Path, root: Path, profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE) -> PathVerdict | None:
    """Hard when ``raw`` reads a credential file: exact path, glob or directory.

    ``_secret_verdict`` alone compared the *resolved* target with
    ``SECRET_FILES``: a glob resolved to its base directory (``config/*.env``
    -> ``config``), an incomplete prefix stayed a non-matching name
    (``config/skynet.en?``) and a directory never matched at all, so
    ``cat config/*.env``, ``cat config/skynet.en?`` and ``grep -r . config/``
    were allowed while the plain ``cat config/skynet.env`` was denied.
    """
    if not raw or raw in {"-", "/dev/null", "/dev/stdout", "/dev/stderr"}:
        return None
    if "$" in raw or "`" in raw:
        return None
    resolved, globbed = _resolve_target(raw, effective)
    if resolved is not None:
        secret = _secret_verdict(resolved, root, profile)
        if secret is not None:
            return secret
        if resolved.is_dir():
            for secret_rel in profile.secret_files:
                secret_abs = root / secret_rel
                if secret_abs.is_file() and _is_within(secret_abs.resolve(), resolved):
                    return PathVerdict("hard", secret_rel)
    if globbed or any(char in raw for char in "*?["):
        pattern = raw
        if pattern == "~":
            pattern = str(Path.home())
        elif pattern.startswith("~/"):
            pattern = str(Path.home() / pattern[2:])
        if not Path(pattern).is_absolute():
            pattern = str(effective / pattern)
        for secret_rel in profile.secret_files:
            secret_abs = root / secret_rel
            candidate = str(secret_abs.resolve()) if secret_abs.exists() else str(secret_abs)
            if fnmatch.fnmatchcase(candidate, pattern) or fnmatch.fnmatchcase(str(secret_abs), pattern):
                return PathVerdict("hard", secret_rel)
    return None


def secret_target_verdict(
    raw: str, cwd: Path, workspace: Path | None, profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE
) -> PathVerdict | None:
    """Public probe: would reading ``raw`` from ``cwd`` reach a credential file?"""
    if workspace is None or not raw:
        return None
    try:
        effective = cwd.resolve()
    except OSError:
        effective = cwd
    return _secret_pattern_verdict(raw, effective, workspace.resolve(), profile)


_LOOP_HEADS = frozenset({"for", "while", "until"})


_LOOP_BODY_FILLER = frozenset({"do", "done", "then", "else", "elif", "fi"})


def _loop_header_state(segment: Sequence[str], effective: Path, root: Path, profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE) -> int:
    """1 = the loop iterates somewhere provably secret-free, 2 = it may touch secrets.

    A loop body that reads through a variable (``cat "$f"``) cannot be resolved
    by the classifier; the loop header is what tells whether it could hit
    credential files.
    """
    if not segment or segment[0] != "for" or "in" not in segment:
        return 2
    items = [item for item in segment[segment.index("in") + 1:] if item not in _LOOP_BODY_FILLER]
    if not items:
        return 2
    for raw in items:
        if "$" in raw or "`" in raw:
            return 2
        resolved, _ = _resolve_target(raw, effective)
        if resolved is None:
            return 2
        if _secret_pattern_verdict(raw, effective, root, profile) is not None:
            return 2
        if resolved.is_dir():
            for secret_rel in profile.secret_files:
                secret_abs = root / secret_rel
                if secret_abs.is_file() and _is_within(secret_abs.resolve(), resolved):
                    return 2
    return 1


def _segment_reads_unresolved(segment: Sequence[str]) -> bool:
    """True when a loop-body segment reads a file through a variable or substitution."""
    tokens = [word for word in segment if word not in _LOOP_BODY_FILLER]
    index = 0
    while index < len(tokens) and _ASSIGNMENT.fullmatch(tokens[index]):
        index += 1
    tokens = tokens[index:]
    if not tokens:
        return False
    head = os.path.basename(tokens[0]).lower()
    args = tokens[1:]
    reads = head in _READ_FILE_HEADS or any(os.path.basename(word).lower() in _READ_FILE_HEADS for word in args)
    if not reads:
        return False
    return any("$" in arg or "`" in arg for arg in args)


def _is_recursive(args: Sequence[str]) -> bool:
    for arg in args:
        if arg in {"-r", "-R", "--recursive"}:
            return True
        if arg.startswith("-") and not arg.startswith("--") and re.search(r"[rR]", arg[1:]):
            return True
    return False


def _option_value(args: Sequence[str], names: Sequence[str]) -> list[str]:
    """Values of ``--name value`` / ``--name=value`` / short ``-n value`` options."""
    values: list[str] = []
    for index, arg in enumerate(args):
        for name in names:
            if arg == name and index + 1 < len(args):
                values.append(args[index + 1])
            elif arg.startswith(name + "="):
                values.append(arg.split("=", 1)[1])
    return values


def _mutation_arguments(head: str, positional: list[str], args: list[str]) -> list[str]:
    """Every path a mutating command names, sources and destinations alike."""
    if head == "dd":
        return [arg[3:] for arg in args if arg.startswith("of=")]
    if head in {"chmod", "chown"}:
        if any(arg.startswith("--reference") for arg in args):
            return list(positional)
        return positional[1:]
    if head in {"cp", "mv", "install"}:
        return [*_option_value(args, ("--target-directory", "-t")), *positional]
    if head == "tar":
        return [*_option_value(args, ("--file", "-f", "--directory", "-C")), *positional]
    if head == "unzip":
        return [*_option_value(args, ("--directory", "-d")), *positional]
    if head == "tee":
        return [item for item in positional if item != "-"]
    return list(positional)


def _find_paths(positional: list[str]) -> list[str]:
    paths: list[str] = []
    for arg in positional:
        if arg.startswith(("-", "(", "!")):
            break
        paths.append(arg)
    return paths or ["."]


def _sed_targets(positional: list[str], args: list[str]) -> list[str]:
    if any(arg in {"-e", "--expression"} or arg.startswith("--expression=") for arg in args):
        return list(positional)
    return positional[1:]


def _pathlike_tokens(text: str) -> list[str]:
    """String literals and bare words that could name a file, for code scanning."""
    tokens: list[str] = []
    for match in re.finditer(r"'([^']*)'|\"([^\"]*)\"", text):
        literal = match.group(1) if match.group(1) is not None else match.group(2)
        tokens.append(literal)
        tokens.extend(literal.split())
    tokens.extend(re.findall(r"(?<![\w./\-])[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)+", text))
    unique: list[str] = []
    for token in tokens:
        if token and token not in unique:
            unique.append(token)
    return unique


def _looks_like_path(token: str, effective: Path) -> bool:
    if "/" in token:
        return True
    if not _CLEAN_NAME.fullmatch(token):
        return False
    if "." in token and token.rsplit(".", 1)[-1].lower() in _KNOWN_EXTENSIONS:
        return True
    with contextlib.suppress(OSError):
        return (effective / token).exists()
    return False


def _classify_code(code: str, effective: Path, root: Path, profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE) -> PathVerdict | None:
    """Scan interpreter code for path-like targets; interpolation is unresolvable."""
    worst: PathVerdict | None = None
    for token in _pathlike_tokens(code):
        if not _looks_like_path(token, effective):
            continue
        if "$" in token or "{" in token:
            return PathVerdict("hard", f"unresolved path in code: {token[:80]}")
        resolved, _ = _resolve_target(token, effective)
        if resolved is None:
            continue
        secret = _secret_verdict(resolved, root, profile)
        if secret is not None:
            return secret
        if _is_within(resolved, root):
            verdict = _classify_target(resolved, root, profile)
            if verdict.level == "hard":
                return verdict
            if verdict.level == "soft" and worst is None:
                worst = verdict
    return worst


def _read_script(path: Path) -> str | None:
    try:
        if path.is_file() and path.stat().st_size <= _MAX_SCRIPT_BYTES:
            return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return None


def _git_verdict(args: list[str], effective: Path, root: Path) -> tuple[PathVerdict | None, list[str]]:
    """Git: read subcommands pass, local writes are hard, clone/init are target-based."""
    location = effective
    index = 0
    while index < len(args):
        if args[index] == "-C" and index + 1 < len(args):
            raw = args[index + 1]
            candidate = Path(raw)
            location = (candidate if candidate.is_absolute() else effective / candidate).resolve()
            index += 2
            continue
        if args[index].startswith("-"):
            index += 1
            continue
        break
    sub = args[index] if index < len(args) else ""
    rest = args[index + 1:]
    write_targets = [value for value in _option_value(rest, ("--output",)) if value]
    if sub in _GIT_READ_SUBCOMMANDS:
        return None, write_targets
    if sub == "config":
        if any(arg in {"--get", "--get-all", "--get-regexp", "--get-urlmatch", "--list", "-l"} for arg in rest):
            return None, write_targets
        if _is_within(location, root):
            return PathVerdict("hard", ".git/"), []
        return None, write_targets
    if sub in {"branch", "tag", "remote", "stash"}:
        read_flags = {"-l", "--list", "-a", "--all", "-r", "--remotes", "--show-current", "-v", "--verbose", "-n", "--contains", "--points-at", "show", "get-url", "list"}
        if any(arg in read_flags for arg in rest):
            return None, write_targets
        if _is_within(location, root):
            return PathVerdict("hard", ".git/"), []
        return None, write_targets
    if sub in {"clone", "init"}:
        positional = [arg for arg in rest if not arg.startswith("-")]
        if not positional and sub == "init" and _is_within(location, root):
            return PathVerdict("hard", ".git/"), []
        return None, [*positional, *write_targets]
    if sub in _GIT_LOCAL_WRITE_SUBCOMMANDS or sub:
        if _is_within(location, root):
            return PathVerdict("hard", ".git/"), []
        return None, [arg for arg in rest if not arg.startswith("-")]
    return None, write_targets


def _uv_verdict(args: list[str], env: dict[str, str], effective: Path, root: Path, depth: int, profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE) -> PathVerdict | None:
    """uv: lockfile writes are hard, env management is allowed only inside .venv."""
    positional = [arg for arg in args if not arg.startswith("-")]
    sub = positional[0].lower() if positional else ""
    env_target = env.get("UV_PROJECT_ENVIRONMENT", "").strip()
    if env_target:
        resolved, _ = _resolve_target(env_target, effective)
        allowed = env_target in {".venv", "./.venv"} or (resolved is not None and resolved == (root / ".venv").resolve())
        if not allowed and sub in {"sync", "venv", "run", "pip"}:
            return PathVerdict("hard", f"UV_PROJECT_ENVIRONMENT={env_target}")
    if sub in _UV_LOCK_SUBCOMMANDS:
        return PathVerdict("hard", "uv.lock")
    if sub == "sync":
        if "--frozen" not in args and "--locked" not in args:
            return PathVerdict("hard", "uv.lock")
        return None
    if sub == "venv":
        targets = positional[1:]
        if not targets:
            return None
        return _targets_verdict(targets, effective, root, recursive=False, profile=profile)
    if sub == "pip":
        targets = _option_value(args, ("--target", "-t", "--prefix", "--output", "-o", "--output-file"))
        if targets:
            return _targets_verdict(targets, effective, root, recursive=False, profile=profile)
        return None
    if sub == "run":
        inner = args[args.index("run") + 1:] if "run" in args else []
        while inner and inner[0].startswith("-"):
            option = inner.pop(0)
            if option in {"--with", "--with-requirements", "--python", "-p"} and inner:
                inner.pop(0)
        if not inner:
            return PathVerdict("hard", "uv run without a command") if _is_within(effective, root) else None
        verdict, _, _ = _classify_segment(inner, effective, False, root, depth, profile)
        return verdict
    return None


def _targets_verdict(targets: Sequence[str], effective: Path, root: Path, *, recursive: bool, profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE) -> PathVerdict | None:
    worst: PathVerdict | None = None
    for raw in targets:
        if raw in {"-", "/dev/null", "/dev/stdout", "/dev/stderr"}:
            continue
        resolved, globbed = _resolve_target(raw, effective)
        if resolved is None:
            if _is_within(effective, root):
                return PathVerdict("hard", f"unresolved target '{raw[:80]}'")
            continue
        secret = _secret_pattern_verdict(raw, effective, root, profile)
        if secret is not None:
            return secret
        if not _is_within(resolved, root):
            continue
        if (recursive or globbed) and (resolved == root or _is_within(root, resolved)):
            return PathVerdict("hard", "recursive destruction of the workspace tree")
        verdict = _classify_target(resolved, root, profile)
        if verdict.level == "hard":
            return verdict
        if verdict.level == "soft" and worst is None:
            worst = verdict
    return worst


def _consume_assignments(words: list[str]) -> tuple[dict[str, str], list[str]]:
    env: dict[str, str] = {}
    index = 0
    while index < len(words) and _ASSIGNMENT.fullmatch(words[index]):
        name, _, value = words[index].partition("=")
        env[name] = value
        index += 1
    return env, words[index:]


def _classify_cd(
    head: str, args: list[str], effective: Path, dir_unresolved: bool
) -> tuple[PathVerdict | None, Path, bool] | None:
    if head in {"cd", "pushd"}:
        target = args[0] if args and args[0] == "-" else next((arg for arg in args if not arg.startswith("-")), None)
        if target is None or target == "~":
            return None, Path.home(), dir_unresolved
        if target == "-" or "$" in target or "`" in target:
            return None, effective, True
        candidate = Path(target)
        if not candidate.is_absolute():
            candidate = effective / candidate
        try:
            return None, candidate.resolve(), dir_unresolved
        except OSError:
            return None, effective, True
    if head == "popd":
        return None, effective, True
    return None


def _unwrap_wrappers(
    head: str, args: list[str], env: dict[str, str], effective: Path, dir_unresolved: bool
) -> tuple[str, list[str], tuple[PathVerdict | None, Path, bool] | None]:
    while head in _WRAPPER_HEADS and args:
        if head == "env":
            while args and _ASSIGNMENT.fullmatch(args[0]):
                name, _, value = args[0].partition("=")
                env[name] = value
                args = args[1:]
            while args and args[0].startswith("-"):
                option = args.pop(0)
                if option in {"-u", "--unset"} and args:
                    args.pop(0)
        elif head == "timeout":
            while args and args[0].startswith("-"):
                option = args.pop(0)
                if option in {"-k", "--kill-after", "-s", "--signal"} and args:
                    args.pop(0)
            if args:
                args.pop(0)
        else:
            while args and args[0].startswith("-"):
                args.pop(0)
        if not args:
            return head, args, (None, effective, dir_unresolved)
        head = os.path.basename(args[0]).lower()
        args = args[1:]
    return head, args, None


def _xargs_arguments(args: list[str]) -> list[str]:
    inner = list(args)
    while inner and inner[0].startswith("-"):
        option = inner.pop(0)
        if option in {"-n", "-I", "-i", "-a", "-P", "-s", "-d", "-E", "--max-args", "--replace", "--arg-file", "--max-procs", "--max-chars", "--delimiter", "--eof"} and inner:
            inner.pop(0)
    return inner


def _parse_redirects(args: list[str]) -> tuple[list[str], list[str], list[str]]:
    """(write targets, read sources, positional words) from a segment's arguments."""
    write_targets: list[str] = []
    read_sources: list[str] = []
    positional: list[str] = []
    position = 0
    literal_mode = False
    while position < len(args):
        word = args[position]
        if word in _REDIRECT_OPS:
            if position + 1 < len(args):
                nxt = args[position + 1]
                dup = word == ">&" and (nxt.isdigit() or nxt in {"-", "&"})
                if not dup and nxt not in _SAFE_REDIRECT_TARGETS:
                    write_targets.append(nxt)
            position += 2
            continue
        if word in _INPUT_REDIRECT_OPS:
            if word == "<" and position + 1 < len(args):
                read_sources.append(args[position + 1])
            position += 2
            continue
        if word.isdigit() and position + 1 < len(args) and args[position + 1] in _REDIRECT_OPS | _INPUT_REDIRECT_OPS:
            position += 1
            continue
        if word == "--":
            literal_mode = True
            position += 1
            continue
        if not literal_mode and word.startswith("-") and word != "-":
            position += 1
            continue
        positional.append(word)
        position += 1
    return write_targets, read_sources, positional


def _proc_environ_target(raw: str) -> bool:
    """True when a path names a process environment file (``/proc/<pid>/environ``)."""
    text = raw.strip().strip("'\"")
    if not text.startswith("/proc/"):
        return False
    return text.rstrip("/").rsplit("/", 1)[-1] == "environ"


def ps_reads_environment(args: Sequence[str]) -> bool:
    """True when ``ps`` flags ask for the process environment (``eww``, ``auxe``, ``-eww``).

    ``ps eww -p <pid>`` prints the target process's environment; for another process
    of the same user (reactor, bot, WebUI) that is the real credential set even
    though child shells get a sanitized env.
    """
    for arg in args:
        if arg.startswith("--"):
            continue
        if arg.startswith("-"):
            cluster = arg[1:]
            if cluster and "e" in cluster and any(ch not in "efly" for ch in cluster):
                return True
            continue
        if arg.isalpha() and "e" in arg:
            return True
    return False


def _span_secret_verdict(text: str, start: Path, root: Path, profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE) -> PathVerdict | None:
    """Secret-capable names inside a command/process substitution.

    ``cat $(echo config/skynet.env)`` used to pass: the inner ``echo`` is harmless,
    the span was replaced by ``/dev/fd/63`` and the outer read saw no secret path.
    Any word in the substitution that names/globs a credential file is a leak.
    """
    words = _shell_words(text)
    if words is None:
        return PathVerdict("hard", "unparseable substitution")
    for word in words:
        if word in _SEGMENT_BREAKS or word.startswith("-"):
            continue
        secret = _secret_pattern_verdict(word, start, root, profile)
        if secret is not None:
            return secret
    return None


def _secret_read_verdict(
    head: str,
    args: list[str],
    positional: list[str],
    read_sources: list[str],
    effective: Path,
    root: Path,
    profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE,
) -> PathVerdict | None:
    """Credential reads: a named secret file, an input redirect from one, a glob
    that matches one, or a directory that holds one."""
    if head == "ps" and ps_reads_environment(args):
        return PathVerdict("hard", "ps environment dump")
    for raw in read_sources:
        if _proc_environ_target(raw):
            return PathVerdict("hard", "process environment file")
        secret = _secret_pattern_verdict(raw, effective, root, profile)
        if secret is not None:
            return secret
    if head in _READ_FILE_HEADS:
        scan = positional
        if (head in _GREP_HEADS and not any(arg in {"-e", "--regexp"} for arg in args)) or head == "awk":
            scan = positional[1:]
        elif head == "sed":
            scan = _sed_targets(positional, args)
        for raw in scan:
            if _proc_environ_target(raw):
                return PathVerdict("hard", "process environment file")
            secret = _secret_pattern_verdict(raw, effective, root, profile)
            if secret is not None:
                return secret
    if head == "awk":
        for program in ([positional[0]] if positional else []):
            verdict = _classify_code(program, effective, root, profile)
            if verdict is not None and verdict.level == "hard":
                return verdict
        for script in _option_value(args, ("-f",)):
            resolved, _ = _resolve_target(script, effective)
            text = _read_script(resolved) if resolved is not None else None
            if text is not None:
                verdict = _classify_code(text, effective, root, profile)
                if verdict is not None and verdict.level == "hard":
                    return verdict
    return None


@dataclass(slots=True)
class _MutationSpec:
    handled: bool = False
    early_verdict: PathVerdict | None = None
    mutation: bool = False
    unverifiable: bool = False
    targets: list[str] = field(default_factory=list)
    recursive: bool = False


def _simple_mutation(head: str, args: list[str], positional: list[str]) -> _MutationSpec | None:
    if head in _MUTATION_HEADS:
        targets = _mutation_arguments(head, positional, args)
        spec = _MutationSpec(mutation=True, targets=targets, recursive=_is_recursive(args))
        if head == "dd" and not targets:
            spec.mutation = False
        return spec
    if head == "find":
        if any(arg in _FIND_DESTRUCTIVE_OPTIONS or arg.startswith("-exec") for arg in args):
            return _MutationSpec(mutation=True, recursive=True, targets=_find_paths(positional))
        return None
    if head == "sed":
        if any(arg == "-i" or arg.startswith(("-i", "--in-place=")) or arg == "--in-place" for arg in args):
            return _MutationSpec(mutation=True, targets=_sed_targets(positional, args))
        return None
    if head == "sort":
        targets = _option_value(args, ("--output", "-o"))
        return _MutationSpec(mutation=bool(targets), targets=targets)
    if head == "patch":
        return _MutationSpec(mutation=True, unverifiable=True)
    return None


def _interpreter_spec(args: list[str], effective: Path, root: Path, profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE) -> _MutationSpec:
    code: str | None = None
    script: str | None = None
    position = 0
    while position < len(args):
        arg = args[position]
        if arg in {"-c", "-e", "-r"} or arg in {"--eval", "--execute"}:
            code = args[position + 1] if position + 1 < len(args) else ""
            break
        if arg == "-m":
            return _MutationSpec(handled=True, early_verdict=None)
        if arg.startswith("-"):
            position += 1
            continue
        script = arg
        break
    if code is not None:
        return _MutationSpec(handled=True, early_verdict=_classify_code(code, effective, root, profile))
    if script is not None:
        resolved, _ = _resolve_target(script, effective)
        text = _read_script(resolved) if resolved is not None else None
        if text is None:
            return _MutationSpec(handled=True, early_verdict=PathVerdict("hard", f"unverifiable script '{script[:80]}'"))
        return _MutationSpec(handled=True, early_verdict=_classify_code(text, effective, root, profile))
    return _MutationSpec(mutation=True, unverifiable=True)


def _shell_spec(args: list[str], effective: Path, root: Path, depth: int, profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE) -> _MutationSpec:
    for position, arg in enumerate(args):
        if arg == "-c" or (arg.startswith("-") and not arg.startswith("--") and "c" in arg[1:]):
            code = args[position + 1] if position + 1 < len(args) else ""
            if depth >= _MAX_PARSE_DEPTH:
                verdict = PathVerdict("hard", "unverifiable command nesting") if mutation_tokens(code) else None
                return _MutationSpec(handled=True, early_verdict=verdict)
            return _MutationSpec(handled=True, early_verdict=_classify_command(code, effective, root, depth + 1, profile))
    script = next((arg for arg in args if not arg.startswith("-")), None)
    if script is not None:
        resolved, _ = _resolve_target(script, effective)
        text = _read_script(resolved) if resolved is not None else None
        if text is None:
            return _MutationSpec(handled=True, early_verdict=PathVerdict("hard", f"unverifiable script '{script[:80]}'"))
        if depth >= _MAX_PARSE_DEPTH:
            verdict = PathVerdict("hard", "unverifiable command nesting") if mutation_tokens(text) else None
            return _MutationSpec(handled=True, early_verdict=verdict)
        return _MutationSpec(handled=True, early_verdict=_classify_command(text, effective, root, depth + 1, profile))
    return _MutationSpec(mutation=True, unverifiable=True)


def _scripted_mutation(
    head: str, args: list[str], env: dict[str, str], effective: Path, root: Path, depth: int,
    profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE,
) -> _MutationSpec | None:
    if head == "git":
        verdict, extra_targets = _git_verdict(args, effective, root)
        if verdict is not None:
            return _MutationSpec(handled=True, early_verdict=verdict)
        return _MutationSpec(mutation=bool(extra_targets), targets=extra_targets)
    if head == "uv":
        return _MutationSpec(handled=True, early_verdict=_uv_verdict(args, env, effective, root, depth, profile))
    if head in _INTERPRETER_HEADS:
        return _interpreter_spec(args, effective, root, profile)
    if head in _SHELL_HEADS:
        return _shell_spec(args, effective, root, depth, profile)
    return None


def _finish_mutation(
    spec: _MutationSpec,
    segment_soft: PathVerdict | None,
    effective: Path,
    dir_unresolved: bool,
    root: Path,
    profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE,
) -> tuple[PathVerdict | None, Path, bool]:
    if not spec.mutation:
        return segment_soft, effective, dir_unresolved
    if dir_unresolved:
        return PathVerdict("hard", "unresolved working directory"), effective, dir_unresolved
    if spec.unverifiable:
        if _is_within(effective, root):
            return PathVerdict("hard", "unverifiable write from inside the workspace"), effective, dir_unresolved
        return None, effective, dir_unresolved
    if spec.targets:
        verdict = _targets_verdict(spec.targets, effective, root, recursive=spec.recursive, profile=profile)
        if verdict is not None and verdict.level == "hard":
            return verdict, effective, dir_unresolved
        if verdict is not None and verdict.level == "soft":
            segment_soft = segment_soft or verdict
        return segment_soft, effective, dir_unresolved
    # A mutation that names no destination lands where it runs.
    if _is_within(effective, root):
        verdict = _classify_target(effective, root, profile)
        if verdict.level != "allow":
            return verdict, effective, dir_unresolved
    return segment_soft, effective, dir_unresolved


def _classify_segment(
    words: list[str], effective: Path, dir_unresolved: bool, root: Path, depth: int,
    profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE,
) -> tuple[PathVerdict | None, Path, bool]:
    """One shell segment: (verdict, new effective directory, directory unresolved)."""
    env, tokens = _consume_assignments(words)
    if not tokens:
        return None, effective, dir_unresolved
    head = os.path.basename(tokens[0]).lower()
    args = tokens[1:]

    cd_result = _classify_cd(head, args, effective, dir_unresolved)
    if cd_result is not None:
        return cd_result

    head, args, early = _unwrap_wrappers(head, args, env, effective, dir_unresolved)
    if early is not None:
        return early
    if head == "xargs":
        inner = _xargs_arguments(args)
        if not inner:
            return None, effective, dir_unresolved
        return _classify_segment(inner, effective, dir_unresolved, root, depth, profile)

    # Redirects belong to every command, not only the mutating heads.
    write_targets, read_sources, positional = _parse_redirects(args)
    if dir_unresolved and write_targets:
        return PathVerdict("hard", "unresolved working directory"), effective, dir_unresolved

    secret = _secret_read_verdict(head, args, positional, read_sources, effective, root, profile)
    if secret is not None:
        return secret, effective, dir_unresolved

    if write_targets:
        verdict = _targets_verdict(write_targets, effective, root, recursive=False, profile=profile)
        if verdict is not None and verdict.level == "hard":
            return verdict, effective, dir_unresolved
        segment_soft = verdict
    else:
        segment_soft = None

    spec = _simple_mutation(head, args, positional)
    if spec is None:
        spec = _scripted_mutation(head, args, env, effective, root, depth, profile)
    if spec is None:
        return segment_soft, effective, dir_unresolved
    if spec.handled:
        return spec.early_verdict, effective, dir_unresolved
    return _finish_mutation(spec, segment_soft, effective, dir_unresolved, root, profile)


def _classify_command(command: str, start: Path, root: Path, depth: int, profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE) -> PathVerdict | None:
    if depth >= _MAX_PARSE_DEPTH:
        return PathVerdict("hard", "unverifiable command nesting") if mutation_tokens(command) else None
    spans = _substitution_spans(command)
    if spans:
        for _, _, inner in spans:
            verdict = _classify_command(inner, start, root, depth + 1, profile)
            if verdict is not None and verdict.level in {"hard", "soft"}:
                return verdict
            secret = _span_secret_verdict(inner, start, root, profile)
            if secret is not None:
                return secret
        cleaned = command
        for begin, end, _ in reversed(spans):
            cleaned = cleaned[:begin] + "/dev/fd/63" + cleaned[end:]
        command = cleaned
    words = _shell_words(command)
    if words is None:
        return PathVerdict("hard", "unparseable command")
    segments: list[list[str]] = []
    current: list[str] = []
    for word in words:
        if word in _SEGMENT_BREAKS:
            if current:
                segments.append(current)
                current = []
        else:
            current.append(word)
    if current:
        segments.append(current)
    effective = start
    dir_unresolved = False
    worst: PathVerdict | None = None
    loop_state = 0  # 0 = not in a loop, 1 = secret-free iterable, 2 = may touch secrets
    for segment in segments:
        head_word = segment[0] if segment else ""
        if head_word in _LOOP_HEADS:
            loop_state = _loop_header_state(segment, effective, root, profile)
        elif head_word == "done":
            loop_state = 0
        if loop_state == 2 and _segment_reads_unresolved(segment):
            return PathVerdict("hard", "secret read through an unresolvable loop")
        verdict, effective, dir_unresolved = _classify_segment(segment, effective, dir_unresolved, root, depth, profile)
        if verdict is not None:
            if verdict.level == "hard":
                return verdict
            if worst is None:
                worst = verdict
    return worst


def classify_workspace_mutation(
    command: str, cwd: Path, workspace: Path | None, profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE
) -> PathVerdict | None:
    """Classify a shell mutation against the live/protected zones of the repo.

    Returns ``None`` when the command is not a mutation or targets only paths
    outside the workspace. Protected code/config paths are hard-denied, editable
    prompts/SOUL/skills are allowed, and everything else inside the tree is a
    soft warning that the exact repeat confirms. Unresolvable constructs that
    could land inside the tree are hard-denied by default.
    """
    if workspace is None or not command.strip():
        return None
    root = workspace.resolve()
    try:
        start = cwd.resolve()
    except OSError:
        start = cwd
    return _classify_command(command, start, root, 0, profile)

@dataclass(frozen=True, slots=True)
class ExecutionPolicy:
    workspace: Path | None = None
    allow_private_network: bool = False
    allowed_hosts: frozenset[str] = frozenset()
    scratch_root: Path | None = None
    extra_roots: tuple[Path, ...] = ()
    workspace_profile: WorkspaceProfile = DEFAULT_WORKSPACE_PROFILE

    @classmethod
    def from_environment(cls) -> ExecutionPolicy:
        disabled = os.getenv("SKYNET_SANDBOX_WORKSPACE_DISABLED", "").strip().lower() in {"1", "true", "yes", "on"}
        configured = os.getenv("SKYNET_SANDBOX_WORKSPACE")
        if disabled:
            workspace: Path | None = None
        elif configured:
            workspace = Path(configured).resolve()
        else:
            workspace = Path.cwd().resolve()
        hosts = frozenset(item.strip().lower() for item in os.getenv("SKYNET_ALLOWED_HOSTS", "").split(",") if item.strip())
        private = os.getenv("SKYNET_ALLOW_PRIVATE_NETWORK", "").strip().lower() in {"1", "true", "yes", "on"}
        # The seed tells the organism to prototype here; bash, read and grep must
        # agree on the same boundary or the model falls back to cat/sed.
        scratch = os.getenv("SKYNET_SCRATCH_DIR", "/tmp/skynet-scratch").strip()
        scratch_root = Path(scratch).resolve() if scratch else None
        # Roots the owner opened for work *outside* the tree. One scratch path cannot say
        # "my home and /tmp", so this is a list (``:`` or ``,`` separated); the workspace
        # stays readable to every tool and, alone, is the one bash may never write into.
        roots: list[Path] = []
        for item in re.split(r"[:,]", os.getenv("SKYNET_SANDBOX_ROOTS", "")):
            entry = item.strip()
            if entry:
                roots.append(Path(entry).expanduser().resolve())
        profile_path = os.getenv("SKYNET_WORKSPACE_PROFILE", "").strip()
        profile = WorkspaceProfile.from_file(profile_path) if profile_path else DEFAULT_WORKSPACE_PROFILE
        return cls(workspace, private, hosts, scratch_root, tuple(roots), profile)

    def allowed_roots(self) -> tuple[Path, ...]:
        """Workspace, scratch and every extra root: the one boundary all tools share.

        Order is stable and duplicates are dropped, so two calls compare equal; the
        workspace stays first because it is also the write boundary that bash cannot cross.
        """
        candidates: list[Path] = []
        if self.workspace is not None:
            candidates.append(self.workspace.resolve())
        if self.scratch_root is not None:
            candidates.append(self.scratch_root.resolve())
        candidates.extend(root.resolve() for root in self.extra_roots)
        unique: list[Path] = []
        for candidate in candidates:
            if candidate not in unique:
                unique.append(candidate)
        return tuple(unique)

    def check_cwd(self, cwd: str | Path) -> Path:
        resolved = Path(cwd).resolve()
        if self.workspace is None:
            return resolved
        roots = self.allowed_roots()
        if any(_is_within(resolved, root) for root in roots):
            return resolved
        # Naming only the workspace would read as "the tree is the boundary" while a refusal
        # may really be about a root the owner opened; list what is allowed.
        allowed = ", ".join(str(root) for root in roots)
        raise PolicyError(f"cwd outside sandbox workspace: {resolved} is not under {allowed}")

    def check_address(self, address: str, label: str | None = None) -> None:
        if self.allow_private_network:
            return
        ip = ipaddress.ip_address(address)
        # ``is_global`` also refuses shared address space (CGNAT 100.64/10) and
        # unspecified addresses; multicast (224/4) is reported as global by
        # ``ipaddress``, so it is named explicitly.
        if not ip.is_global or ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            raise PolicyError(f"private network target is blocked: {label or address}")

    def check_url(self, url: str) -> None:
        parsed = urllib.parse.urlparse(url)
        hostname = (parsed.hostname or "").lower()
        if not hostname:
            raise PolicyError("URL has no hostname")
        # A credential-shaped query parameter is exfiltration, not navigation:
        # the model must never carry a key out through a fetched URL.
        for name, values in urllib.parse.parse_qs(parsed.query).items():
            if name.lower() in _CREDENTIAL_PARAMS and any(len(value) >= 16 for value in values):
                raise PolicyError(f"URL carries a credential-like parameter '{name}'; secrets must not leave through webfetch")
        if self.allowed_hosts and hostname not in self.allowed_hosts:
            raise PolicyError(f"host is not allowlisted: {hostname}")
        if self.allow_private_network:
            return
        addresses = {item[4][0] for item in socket.getaddrinfo(hostname, parsed.port or 443, type=socket.SOCK_STREAM)}
        for address in addresses:
            self.check_address(str(address), hostname)
