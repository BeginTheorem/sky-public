"""A LAN view of the session archive and the owner chat, for the owner.

The server is deliberately small: the standard library's ``ThreadingHTTPServer``
plus a JSON API over the session archive that the reactor writes. It has no
settings and no lifecycle of its own -- it opens the archive read-only per request
and renders what is there. It binds the address it is told to
(``SKYNET_WEBUI_HOST``) and the owner reaches it at ``http://<host>:<port>/``.

The one write is the chat: a message the owner types becomes the same ``inbox``
row the Telegram bot would queue, so the bot and the page are two windows onto one
conversation. Reading the chat needs the live store (``inbox``/``outbox`` are not
mirrored into the archive); the write is a single short-lived connection.

The access boundary is the network, not the app: the unit binds the LAN address
and ``ufw`` (default deny incoming) admits only the LAN subnet, so nothing here
authenticates. See AGENTS.md, «WebUI».
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

from . import prompts, session_view
from .outbox import render_outbox_message
from .revive import PARK_FILE, clear_park, park_state, set_park
from .session_archive import ARCHIVE_NAME
from .systemctl import systemctl_command
from .time import utc_now

log = logging.getLogger("skynet.webui")

DEFAULT_PORT = 8787
DEFAULT_LIMIT = 200
MAX_LIMIT = 2000
CHAT_LIMIT_DEFAULT = 200
CHAT_LIMIT_MAX = 1000
MAX_CHAT_CHARS = 8000
# The inbox kinds that are the owner talking, and the outbox kinds that are the
# agent talking; everything else on either side is machinery, not conversation.
CHAT_INBOX_KINDS = ("user_message", "user_answer")
# The reactor unit the prompt apply and the Settings actions drive, and the identity
# an owner prompt commit carries (the organism commits as its own name; the owner's
# edits are his, so they are labelled as such).
SERVICE = "skynet.service"
APPLY_STATE_NAME = "webui-apply.json"
GIT_IDENTITY = ("-c", "user.name=SkyNet WebUI", "-c", "user.email=skynet@localhost")
PROMPT_COMMIT_MESSAGE = "Owner: update prompts from the WebUI"
START_CHECK_SECONDS = 25.0
INDEX_PACKAGE = "skynet.webui_assets"
INDEX_NAME = "index.html"


def archive_path_for_state(state_path: str | Path) -> Path:
    """The archive beside a state database, honouring an explicit override."""
    configured = os.getenv("SKYNET_SESSION_ARCHIVE")
    if configured is not None and configured.strip() and configured.strip().lower() not in {"0", "off", "false", "no"}:
        return Path(configured.strip())
    return Path(state_path).with_name(ARCHIVE_NAME)


def _load_index() -> str:
    return resources.files(INDEX_PACKAGE).joinpath(INDEX_NAME).read_text(encoding="utf-8")


def _connect(archive_path: Path) -> sqlite3.Connection | None:
    """A read-only connection to the archive, or ``None`` when it is not there.

    ``mode=ro`` is preferred so the WebUI can never checkpoint or recover the
    WAL the reactor owns. A read-only connection to a WAL database needs the
    ``-shm``/``-wal`` sidecars to exist; when they do not (the reactor parked and
    closed cleanly), the fallback opens the file normally with ``query_only``
    set, which refuses every write at the SQLite level.
    """
    if not archive_path.exists():
        return None
    attempts: list[tuple[str, bool]] = [(f"file:{archive_path}?mode=ro", True), (str(archive_path), False)]
    for target, uri in attempts:
        try:
            connection = sqlite3.connect(target, uri=uri, timeout=5.0)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA busy_timeout=5000")
            if not uri:
                connection.execute("PRAGMA query_only=ON")
            connection.execute("SELECT 1 FROM sqlite_master LIMIT 1")
            return connection
        except sqlite3.Error:
            continue
    return None


def _int_arg(query: dict[str, list[str]], name: str, default: int, *, low: int, high: int) -> int:
    raw = query.get(name, [""])[0]
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def _column_present(connection: sqlite3.Connection, table: str, column: str) -> bool:
    """Whether ``table`` has ``column``.

    The live store is the reactor's; the WebUI only reads it, so it must tolerate a
    store that has not been migrated to the schema this build expects yet.
    """
    return any(row["name"] == column for row in connection.execute(f"PRAGMA table_info({table})"))


def _payload(raw: Any) -> dict[str, Any]:
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _first_text(payload: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _chat_item(role: str, row: sqlite3.Row) -> dict[str, Any]:
    kind = str(row["kind"])
    payload = _payload(row["payload"])
    # The bot's own rendering for agent messages, so the chat shows exactly what
    # Telegram got; the owner's side is the payload's own text/answer.
    text = _first_text(payload, ("text", "answer", "message")) if role == "user" else render_outbox_message(kind, payload)
    return {"id": str(row["id"]), "role": role, "kind": kind, "text": text, "at": row["created_at"], "payload": payload}


def _delivered_event_ids(connection: sqlite3.Connection, event_ids: list[str]) -> set[str]:
    """The subset of ``event_ids`` a ReAct run has already carried into context.

    The reactor records ``inbox_delivered_in_run`` with the ids it put in front of
    the model -- the same signal the bot turns into its read reaction. The event log
    is retention-bounded, so a message old enough to have been pruned reads as
    unread; that is the bot's limit too.
    """
    if not event_ids:
        return set()
    try:
        rows = connection.execute(
            "SELECT DISTINCT delivered.value AS event_id "
            "FROM event_log, json_each(event_log.payload, '$.event_ids') AS delivered, "
            "json_each(?) AS wanted "
            "WHERE event_log.kind='inbox_delivered_in_run' AND delivered.value = wanted.value",
            (json.dumps(list(event_ids)),),
        ).fetchall()
    except sqlite3.Error:
        return set()
    return {str(row["event_id"]) for row in rows}


def chat_messages(connection: sqlite3.Connection, limit: int) -> list[dict[str, Any]]:
    """The owner's and the agent's messages as one time-ordered stream.

    The owner writes into ``inbox`` (``user_message``/``user_answer``) and the agent
    into ``outbox``; neither is mirrored into the archive, so this reads the live
    store. The inbox timestamp is schema v18 -- a store the reactor has not migrated
    yet still answers, ordered by insertion alone.
    """
    inbox_time = "created_at" if _column_present(connection, "inbox", "created_at") else "NULL"
    placeholders = ",".join("?" * len(CHAT_INBOX_KINDS))
    inbox_rows = connection.execute(
        f"SELECT event_id AS id, kind, payload, {inbox_time} AS created_at FROM inbox "
        f"WHERE kind IN ({placeholders}) ORDER BY rowid DESC LIMIT ?",
        (*CHAT_INBOX_KINDS, limit),
    ).fetchall()
    outbox_rows = connection.execute(
        "SELECT message_id AS id, kind, payload, created_at FROM outbox ORDER BY rowid DESC LIMIT ?",
        (limit,),
    ).fetchall()
    messages = [_chat_item("user", row) for row in inbox_rows]
    read_ids = _delivered_event_ids(connection, [str(item["id"]) for item in messages])
    for item in messages:
        item["read"] = item["id"] in read_ids
    messages += [_chat_item("agent", row) for row in outbox_rows]
    messages.sort(key=lambda item: (str(item["at"] or ""), str(item["id"])))
    return messages[-limit:]


def append_owner_message(state_path: Path, text: str) -> dict[str, Any]:
    """Queue one owner message for the organism -- the row the bot writes too.

    A short-lived writer connection: the WebUI is a peer of the bot, not a second
    long-lived owner of the live store, and SQLite serialises the insert.
    """
    event_id = str(uuid4())
    payload = {"text": text, "source": "webui"}
    connection = sqlite3.connect(state_path, timeout=5.0)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=5000")
        if _column_present(connection, "inbox", "created_at"):
            connection.execute(
                "INSERT OR IGNORE INTO inbox(event_id, kind, payload, consumed_at, created_at) VALUES (?, 'user_message', ?, NULL, ?)",
                (event_id, json.dumps(payload), utc_now()),
            )
        else:
            connection.execute(
                "INSERT OR IGNORE INTO inbox(event_id, kind, payload, consumed_at) VALUES (?, 'user_message', ?, NULL)",
                (event_id, json.dumps(payload)),
            )
        connection.commit()
    finally:
        connection.close()
    return {"id": event_id, "role": "user", "kind": "user_message", "text": text, "at": utc_now(), "payload": payload}


def _run(argv: list[str], *, cwd: Path | None = None, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, cwd=str(cwd) if cwd else None, capture_output=True, text=True, timeout=timeout)


def _unit_state() -> str:
    return _run(systemctl_command("is-active", SERVICE), timeout=10).stdout.strip() or "unknown"


# The unit states in which a cycle is running (or about to). ``is-active`` is the
# source: ``activating``/``reloading`` are on their way up, so they count as live.
_ACTIVE_STATES = ("active", "activating", "reloading")


def reactor_status(state_path: Path) -> dict[str, Any]:
    """What the reactor is actually doing: the unit state plus the owner's park.

    The session list alone cannot answer "is she running": the tail after the
    last checkpoint is *always* a session, so a stopped reactor still has a
    newest, empty session. The page asks this and says the truth instead of
    "идёт" over a parked, empty tail -- which is exactly what made a Stop that
    was already in effect look like it did nothing.
    """
    park = park_state(Path(state_path).with_name(PARK_FILE))
    unit = _unit_state()
    return {
        "unit": unit,
        "active": unit in _ACTIVE_STATES,
        "parked": park is not None,
        "reason": str(park.get("reason")) if park and park.get("reason") else None,
    }


def _stop_reactor() -> None:
    """Stop the reactor, however long it takes.

    The unit finishes its in-flight cycle on SIGTERM (``TimeoutStopSec=1200``), so a
    stop is seconds while she sleeps and minutes mid-cycle; the deadline only has to
    outlast systemd's own.
    """
    _run(systemctl_command("stop", SERVICE), timeout=1260)


def _start_and_check(timeout: float = START_CHECK_SECONDS) -> tuple[bool, str]:
    """Start the reactor and hold a few seconds to catch an immediate crash-loop.

    The unit is ``Type=simple``: it is ``active`` the instant it starts, so "active"
    alone proves nothing -- the hold is what separates a healthy start from one that
    dies on the first line of a bad override.
    """
    _run(systemctl_command("reset-failed", SERVICE), timeout=10)
    started = _run(systemctl_command("start", SERVICE), timeout=60)
    if started.returncode != 0:
        return False, started.stderr.strip() or "start failed"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _unit_state() == "active":
            time.sleep(3.0)
            state = _unit_state()
            return state == "active", state
        time.sleep(1.0)
    return False, f"не поднялась за {int(timeout)} с"


def _prompt_paths(root: Path) -> list[str]:
    paths = ["SOUL.md"]
    directory = prompts.prompts_dir()
    if directory.is_dir():
        with suppress(ValueError):
            paths.append(directory.relative_to(root).as_posix())
    return paths


def _commit_prompts() -> str | None:
    """Commit the owner's prompt edits; ``None`` when there was nothing to commit."""
    root = prompts.root_dir()
    _run(["git", "add", "--", *_prompt_paths(root)], cwd=root)
    if _run(["git", "diff", "--cached", "--quiet"], cwd=root).returncode == 0:
        return None
    committed = _run(["git", *GIT_IDENTITY, "commit", "-m", PROMPT_COMMIT_MESSAGE], cwd=root)
    if committed.returncode != 0:
        raise RuntimeError(committed.stderr.strip() or "git commit failed")
    return _run(["git", "rev-parse", "HEAD"], cwd=root).stdout.strip()


def _revert_prompts(commit: str) -> None:
    _run(["git", *GIT_IDENTITY, "revert", "--no-edit", commit], cwd=prompts.root_dir())


def _apply_state_path(state_path: Path) -> Path:
    return Path(state_path).with_name(APPLY_STATE_NAME)


class _Apply:
    """The prompt apply's one-at-a-time state, mirrored to a durable file.

    The work runs on a background thread so the POST returns at once; the page then
    polls :meth:`snapshot`. The file lets a reload -- or a restart of this server --
    see the last outcome instead of a fresh ``idle``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.running = False
        self.state = "idle"
        self.detail = ""
        self.started_at: str | None = None
        self.finished_at: str | None = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self.running,
                "state": self.state,
                "detail": self.detail,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
            }

    def set(self, state: str, detail: str = "", *, path: Path | None = None) -> None:
        with self._lock:
            self.state = state
            self.detail = detail
            if state in {"done", "failed"}:
                self.finished_at = utc_now()
        if path is not None:
            self._persist(path)

    def start(self, state_path: Path) -> bool:
        with self._lock:
            if self.running:
                return False
            self.running = True
            self.state = "committing"
            self.detail = "коммит правок"
            self.started_at = utc_now()
            self.finished_at = None
        self._persist(_apply_state_path(state_path))
        threading.Thread(target=_apply_prompts, args=(state_path,), daemon=True).start()
        return True

    def finish(self) -> None:
        with self._lock:
            self.running = False

    def _persist(self, path: Path) -> None:
        with suppress(OSError):
            path.write_text(json.dumps(self.snapshot(), ensure_ascii=False), encoding="utf-8")


APPLY = _Apply()


def _check_overrides() -> tuple[bool, str]:
    """Validate the overrides in a subprocess: they must parse and the code must load.

    Used when the reactor is not running, so a parked organism is not woken only to be
    stopped again: the check proves the override is well-formed without starting her.
    """
    code = (
        "import skynet.prompts as p\n"
        "import skynet.reactor, skynet.handoff, skynet.autonomous_planner\n"
        "[p.load(spec.name) for spec in p.SPECS]\n"
    )
    result = _run([sys.executable, "-c", code], cwd=prompts.root_dir(), timeout=60)
    if result.returncode == 0:
        return True, "оверрайды загружаются"
    lines = result.stderr.strip().splitlines()
    return False, lines[-1] if lines else "override load failed"


def _apply_prompts(state_path: Path) -> None:
    """Commit the edits, check them, and roll back if the check fails.

    A running reactor is stopped, started and held a few seconds to prove it is healthy;
    a parked one is not woken -- the overrides are validated in a subprocess instead. A
    failure reverts the commit, so a bad override never leaves the organism with prompts
    it cannot load.
    """
    path = _apply_state_path(state_path)
    was_active = _unit_state() == "active"
    try:
        APPLY.set("committing", "коммит правок", path=path)
        commit = _commit_prompts()
        if commit is None:
            APPLY.set("done", "нечего применять", path=path)
            return
        if was_active:
            APPLY.set("stopping", "останавливаю реактор", path=path)
            _stop_reactor()
            APPLY.set("checking", "запускаю и проверяю реактор", path=path)
            healthy, detail = _start_and_check()
        else:
            APPLY.set("checking", "проверяю оверрайды (реактор остановлен)", path=path)
            healthy, detail = _check_overrides()
        if healthy:
            APPLY.set("done", f"готово, коммит {commit[:7]}", path=path)
            return
        APPLY.set("failed", f"проверка не прошла ({detail}); откатываю", path=path)
        _revert_prompts(commit)
        if was_active:
            _stop_reactor()
            _start_and_check()
        APPLY.set("failed", f"откат выполнен ({detail})", path=path)
    except Exception as exc:
        log.exception("prompt apply failed")
        APPLY.set("failed", f"ошибка: {exc}", path=path)
        if was_active:
            with suppress(Exception):
                _start_and_check()
    finally:
        APPLY.finish()


def _clear_chat(state_path: Path) -> dict[str, Any]:
    connection = sqlite3.connect(state_path, timeout=5.0)
    try:
        connection.execute("PRAGMA busy_timeout=5000")
        inbox = connection.execute("DELETE FROM inbox").rowcount
        outbox = connection.execute("DELETE FROM outbox").rowcount
        connection.commit()
    finally:
        connection.close()
    return {"ok": True, "detail": f"удалено: inbox {inbox}, outbox {outbox}"}


def _clear_archive(state_path: Path) -> dict[str, Any]:
    archive = archive_path_for_state(state_path)
    removed: list[str] = []
    for suffix in ("", "-wal", "-shm"):
        target = Path(str(archive) + suffix)
        if target.exists():
            target.unlink()
            removed.append(target.name)
    return {"ok": True, "detail": f"удалено: {', '.join(removed) or 'ничего'}"}


def settings_action(state_path: Path, action: str) -> dict[str, Any]:
    """Run one Settings control and report what happened."""
    root = prompts.root_dir()
    park = Path(state_path).with_name(PARK_FILE)
    if action == "stop":
        set_park("owner stop from the WebUI", park)
        was_active = _unit_state() in _ACTIVE_STATES
        # Non-blocking: the reactor finishes its current cycle before it goes down
        # (TimeoutStopSec=1200), so waiting here would hold the request for minutes.
        result = _run(systemctl_command("stop", "--no-block", SERVICE), timeout=30)
        if result.returncode != 0:
            detail = result.stderr.strip() or "остановка не удалась"
        elif was_active:
            detail = "остановка запрошена; реактор завершит текущий цикл"
        else:
            detail = "реактор уже был остановлен; парк выставлен"
        return {"action": action, "ok": result.returncode == 0, "detail": detail, "reactor": reactor_status(state_path)}
    if action == "start":
        clear_park(park)
        result = _run(systemctl_command("start", SERVICE), timeout=60)
        detail = result.stderr.strip()
        if result.returncode == 0 and _unit_state() not in _ACTIVE_STATES:
            detail = detail or "start не поднял юнит"
        return {"action": action, "ok": result.returncode == 0, "detail": detail, "reactor": reactor_status(state_path)}
    if action == "clean-start":
        subprocess.Popen(
            [sys.executable, "-m", "skynet", "clean-start", "--state", str(state_path)],
            cwd=str(root),
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return {"action": action, "ok": True, "detail": "clean start запущен; сервисы перезапустятся"}
    if action == "reset-memory":
        result = _run([sys.executable, "-m", "skynet", "reset-short-memory", "--state", str(state_path), "--force"], cwd=root, timeout=90)
        return {"action": action, "ok": result.returncode == 0, "detail": (result.stdout or result.stderr).strip()[:600]}
    if action == "reset-chat":
        return {"action": action, **_clear_chat(state_path)}
    if action == "reset-archive":
        return {"action": action, **_clear_archive(state_path)}
    raise ValueError(f"unknown action: {action}")


class _Handler(BaseHTTPRequestHandler):
    server_version = "SkyNetWebUI/1.0"

    archive_path: Path
    state_path: Path
    index_html: str

    def log_message(self, format: str, *args: Any) -> None:
        log.info("%s - %s", self.address_string(), format % args)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        try:
            if path == "/":
                self._send_html(self.index_html)
            elif path == "/api/health":
                self._health()
            elif path == "/api/chat":
                self._chat(query)
            elif path == "/api/prompts":
                self._prompts()
            elif path == "/api/prompts/apply":
                self._prompts_apply_status()
            elif path == "/api/sessions":
                self._sessions()
            elif path.startswith("/api/sessions/"):
                self._session_route(path, query)
            else:
                self._send_json({"error": "not found"}, status=404)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception:  # a read-model must never crash the server
            log.exception("webui request failed: %s", self.path)
            self._send_json({"error": "internal error"}, status=500)

    def do_POST(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            if path == "/api/chat":
                self._chat_post()
            elif path == "/api/prompts":
                self._prompts_post()
            elif path == "/api/settings":
                self._settings_post()
            else:
                self._send_json({"error": "not found"}, status=404)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception:
            log.exception("webui POST failed: %s", self.path)
            self._send_json({"error": "internal error"}, status=500)

    def _chat(self, query: dict[str, list[str]]) -> None:
        limit = _int_arg(query, "limit", CHAT_LIMIT_DEFAULT, low=1, high=CHAT_LIMIT_MAX)
        connection = _connect(self.state_path)
        if connection is None:
            self._send_json({"messages": []})
            return
        try:
            messages = chat_messages(connection, limit)
        finally:
            connection.close()
        self._send_json({"messages": messages})

    def _read_json(self) -> Any:
        """Parse the request body, answering 400 on malformed JSON (and returning ``None``)."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            length = 0
        raw = self.rfile.read(length) if length > 0 else b""
        try:
            return json.loads(raw.decode("utf-8")) if raw else {}
        except (ValueError, UnicodeDecodeError):
            self._send_json({"error": "invalid JSON"}, status=400)
            return None

    def _prompts(self) -> None:
        self._send_json({"prompts": prompts.read_all()})

    def _prompts_apply_status(self) -> None:
        self._send_json(APPLY.snapshot())

    def _prompts_post(self) -> None:
        data = self._read_json()
        if data is None:
            return
        edits = data.get("edits") if isinstance(data, dict) else None
        if not isinstance(edits, dict):
            self._send_json({"error": "expected {edits}"}, status=400)
            return
        try:
            for name, value in edits.items():
                prompts.save(str(name), value)
        except (KeyError, ValueError, OSError) as exc:
            self._send_json({"error": str(exc)}, status=400)
            return
        started = APPLY.start(self.state_path)
        self._send_json({"started": started, "status": APPLY.snapshot()}, status=202 if started else 409)

    def _settings_post(self) -> None:
        data = self._read_json()
        if data is None:
            return
        action = str(data.get("action", "")) if isinstance(data, dict) else ""
        try:
            result = settings_action(self.state_path, action)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
            return
        except Exception:
            log.exception("settings action failed: %s", action)
            self._send_json({"error": "action failed"}, status=500)
            return
        self._send_json(result)

    def _chat_post(self) -> None:
        data = self._read_json()
        if data is None:
            return
        text = str(data.get("text", "")).strip() if isinstance(data, dict) else ""
        if not text:
            self._send_json({"error": "empty message"}, status=400)
            return
        if len(text) > MAX_CHAT_CHARS:
            self._send_json({"error": f"message too long (max {MAX_CHAT_CHARS} characters)"}, status=413)
            return
        try:
            message = append_owner_message(self.state_path, text)
        except sqlite3.Error:
            log.exception("chat write failed")
            self._send_json({"error": "store unavailable"}, status=503)
            return
        self._send_json({"message": message}, status=201)

    def _health(self) -> None:
        connection = _connect(self.archive_path)
        if connection is None:
            self._send_json({"ok": False, "archive": str(self.archive_path), "sessions": 0})
            return
        try:
            sessions = session_view.list_sessions(connection)
        finally:
            connection.close()
        self._send_json({"ok": True, "archive": str(self.archive_path), "sessions": len(sessions)})

    def _sessions(self) -> None:
        connection = _connect(self.archive_path)
        if connection is None:
            self._send_json({"sessions": [], "reactor": reactor_status(self.state_path)})
            return
        try:
            sessions = session_view.list_sessions(connection)
        finally:
            connection.close()
        self._send_json({"sessions": sessions, "reactor": reactor_status(self.state_path)})

    def _session_route(self, path: str, query: dict[str, list[str]]) -> None:
        parts = path.split("/")
        # /api/sessions/<id> or /api/sessions/<id>/messages
        if len(parts) < 4 or not parts[3].isdigit():
            self._send_json({"error": "not found"}, status=404)
            return
        session_id = int(parts[3])
        connection = _connect(self.archive_path)
        if connection is None:
            self._send_json({"error": "no archive yet"}, status=404)
            return
        try:
            if len(parts) == 4:
                detail = session_view.session_detail(connection, session_id)
                if detail is None:
                    self._send_json({"error": "unknown session"}, status=404)
                    return
                self._send_json(detail)
                return
            if len(parts) == 5 and parts[4] == "messages":
                tab = query.get("tab", ["plan"])[0]
                limit = _int_arg(query, "limit", DEFAULT_LIMIT, low=1, high=MAX_LIMIT)
                offset = _int_arg(query, "offset", 0, low=0, high=10**9)
                page = session_view.timeline(connection, session_id, tab, limit=limit, offset=offset)
                if page is None:
                    self._send_json({"error": "unknown session"}, status=404)
                    return
                self._send_json(page)
                return
            self._send_json({"error": "not found"}, status=404)
        finally:
            connection.close()

    def _send_html(self, body: str) -> None:
        payload = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, body: dict[str, Any], *, status: int = 200) -> None:
        payload = json.dumps(body, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)


def build_server(host: str, port: int, archive_path: Path, index_html: str, state_path: Path | None = None) -> ThreadingHTTPServer:
    """A configured server; separated from ``main`` so a test can drive it."""
    live = state_path or archive_path.with_name("skynet.sqlite3")
    handler = type("_BoundHandler", (_Handler,), {"archive_path": archive_path, "index_html": index_html, "state_path": live})
    return ThreadingHTTPServer((host, port), handler)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LAN WebUI over the SkyNet session archive and the owner chat.")
    parser.add_argument("--state", default=os.getenv("SKYNET_STATE", "state/skynet.sqlite3"))
    parser.add_argument("--host", default=os.getenv("SKYNET_WEBUI_HOST", "").strip() or "127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.getenv("SKYNET_WEBUI_PORT", str(DEFAULT_PORT))))
    return parser


def main() -> int:
    logging.basicConfig(level=os.getenv("SKYNET_LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    args = _parser().parse_args()
    archive_path = archive_path_for_state(args.state)
    try:
        index_html = _load_index()
    except (OSError, ModuleNotFoundError) as exc:
        print(f"cannot load the WebUI assets: {exc}", flush=True)
        return 1
    server = build_server(args.host, args.port, archive_path, index_html, Path(args.state))
    if args.host in {"127.0.0.1", "localhost", "::1"}:
        log.warning("bound to %s only; set SKYNET_WEBUI_HOST to the LAN address to reach it from the network", args.host)
    log.info("SkyNet WebUI on http://%s:%s/ reading %s", args.host, args.port, archive_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
