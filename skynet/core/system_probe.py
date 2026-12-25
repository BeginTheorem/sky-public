"""Bounded OS/system sampler for crash forensics.

When the organism dies there is usually no witness: the traceback is gone, the
process table is gone, and the only durable evidence is what some external
observer managed to write down before the lights went out. This module is that
observer. It samples load, memory, disk, network, processes, systemd units and
shell history, and every external command is run with a timeout so a wedged
``systemctl`` can never hang the caller. Failures are captured as data (``None``
or an empty list), never raised.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from threading import Lock
from typing import Any

import psutil

from skynet.core.jsonl_ring import JsonlRing
from skynet.core.redaction import redact
from skynet.core.systemctl import systemctl_command

DEFAULT_SERVICES = [
    "skynet.service",
    "skynet-telegram.service",
    "skynet-webui.service",
    "ssh",
    "systemd-journald",
    "cron",
]

_LISTING_LINES = 30
_HISTORY_LINES = 50
_COMMAND_LINES = 50
_TOP_PROCESSES = 15
_MAX_AGENT_COMMAND_CHARS = 300
_MAX_CMD_LINE_CHARS = 200


def default_services() -> list[str]:
    """The units whose liveness explains most of the organism's behaviour."""
    return list(DEFAULT_SERVICES)


class SystemProbe:
    """Cheap, best-effort sampler; a missing value is data, not an exception."""

    def __init__(
        self,
        workspace: Path,
        *,
        services: Sequence[str] | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.workspace = Path(workspace)
        self.services = list(services) if services is not None else default_services()
        self.timeout = max(0.1, float(timeout))
        # psutil reports 0.0 until it has a baseline; prime it once at
        # construction so the first real sample is a delta, not a zero.
        try:
            psutil.cpu_percent(interval=None)
            psutil.cpu_percent(interval=None, percpu=True)
        except (psutil.Error, OSError):
            pass

    def _run(self, args: Sequence[str]) -> str | None:
        """Run a bounded external command; ``None`` means it did not answer."""
        try:
            completed = subprocess.run(
                list(args),
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            # FileNotFoundError (no systemctl), TimeoutExpired, AccessDenied:
            # all of them are normal on a stripped-down host and all are data.
            return None
        return completed.stdout or ""

    def _listing(self, path: Path) -> list[str]:
        """Bounded directory listing without a fork+exec per sample.

        Crash forensics needs names, types and sizes of the entries; ``ls -la``
        used to spawn a subprocess twice per sample. Names are sorted so the
        capped slice is deterministic, and an unreadable directory is data.
        """
        try:
            with os.scandir(path) as entries:
                rows: list[tuple[str, str, int]] = []
                for entry in entries:
                    try:
                        size = entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        size = 0
                    kind = "l" if entry.is_symlink() else "d" if entry.is_dir(follow_symlinks=False) else "-"
                    rows.append((entry.name, kind, size))
        except OSError:
            return []
        rows.sort(key=lambda row: row[0])
        return [f"{kind}rwx------ {size:>10} {name}" for name, kind, size in rows[:_LISTING_LINES]]

    def _workspace_mount(self) -> Path:
        """Longest partition mountpoint that is a prefix of the workspace."""
        try:
            target = self.workspace.resolve()
        except OSError:
            target = self.workspace
        best: Path | None = None
        try:
            partitions = psutil.disk_partitions(all=False)
        except (psutil.Error, OSError):
            return target
        for partition in partitions:
            mount = Path(partition.mountpoint)
            try:
                target.relative_to(mount)
            except ValueError:
                continue
            if best is None or len(str(mount)) > len(str(best)):
                best = mount
        return best if best is not None else target

    def _disk(self) -> list[dict[str, Any]]:
        mounts: list[Path] = [self._workspace_mount()]
        with contextlib.suppress(psutil.Error, OSError):
            mounts.extend(Path(partition.mountpoint) for partition in psutil.disk_partitions(all=False))
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for mount in mounts:
            key = str(mount)
            if key in seen:
                continue
            seen.add(key)
            try:
                usage = psutil.disk_usage(key)
            except (psutil.Error, OSError):
                continue
            rows.append(
                {
                    "mountpoint": key,
                    "total": usage.total,
                    "used": usage.used,
                    "free": usage.free,
                    "percent": usage.percent,
                }
            )
        return rows

    def _network(self) -> dict[str, Any]:
        network: dict[str, Any] = {
            "bytes_sent": None,
            "bytes_recv": None,
            "packets_sent": None,
            "packets_recv": None,
            "established": None,
        }
        try:
            counters = psutil.net_io_counters()
            network.update(
                {
                    "bytes_sent": counters.bytes_sent,
                    "bytes_recv": counters.bytes_recv,
                    "packets_sent": counters.packets_sent,
                    "packets_recv": counters.packets_recv,
                }
            )
        except (psutil.Error, OSError):
            pass
        try:
            established = 0
            for connection in psutil.net_connections(kind="inet"):
                if connection.status == psutil.CONN_ESTABLISHED:
                    established += 1
            network["established"] = established
        except (psutil.Error, OSError):
            pass
        return network

    def _processes(self) -> dict[str, Any]:
        count = 0
        rows: list[dict[str, Any]] = []
        try:
            iterator = psutil.process_iter(
                ["pid", "name", "cpu_percent", "memory_percent", "memory_info", "cmdline"]
            )
            for process in iterator:
                count += 1
                info = process.info
                if not info:
                    continue
                memory_info = info.get("memory_info")
                rss = int(getattr(memory_info, "rss", 0) or 0)
                command = info.get("cmdline") or []
                cmdline = redact(" ".join(str(part) for part in command))[:_MAX_CMD_LINE_CHARS]
                rows.append(
                    {
                        "pid": info.get("pid"),
                        "name": info.get("name"),
                        "cpu_percent": info.get("cpu_percent"),
                        "memory_percent": info.get("memory_percent"),
                        "rss": rss,
                        "cmdline": cmdline,
                    }
                )
        except (psutil.Error, OSError):
            pass
        rows.sort(key=lambda row: row["rss"], reverse=True)
        return {"count": count, "top": rows[:_TOP_PROCESSES]}

    def _service_buses(self) -> list[list[str]]:
        """The buses a unit may live on: the system bus, and - for a non-root
        caller - its own user bus. In production the organism's units are user
        units while ssh/cron/journald stay system units, so a liveness probe has
        to ask both and reports a unit active if either bus says so.
        """
        primary = systemctl_command()
        if os.getenv("SKYNET_SYSTEMCTL"):
            # An explicit override names the one bus this host uses.
            return [primary]
        buses = [primary]
        if os.geteuid() != 0:
            # The system bus still owns ssh/cron/journald; the user bus owns ours.
            buses.append(["systemctl"])
        return buses

    def _services(self) -> list[dict[str, Any]]:
        """Unit liveness, one batched systemctl call per bus.

        is-active and is-failed per unit per bus was up to 24 fork+execs on the
        default service list, twice per heartbeat. ``list-units --all --plain``
        answers the whole set in one call per bus; a unit absent from the
        listing is inactive and not failed, which is what the old empty-stdout
        answer produced.
        """
        active: dict[str, bool] = {}
        failed: dict[str, bool] = {}
        answered = False
        for bus in self._service_buses():
            output = self._run([*bus, "list-units", "--all", "--plain", "--no-legend", "--no-pager"])
            if output is None:
                continue
            answered = True
            for line in output.splitlines():
                parts = line.split()
                if len(parts) < 3 or not parts[0].endswith(".service"):
                    continue
                name, active_state = parts[0], parts[2]
                if active_state == "active":
                    active[name] = True
                elif active_state == "failed":
                    failed[name] = True
        if not answered:
            return [{"name": name, "active": None, "failed": None} for name in self.services]
        return [
            {"name": name, "active": bool(active.get(name, False)), "failed": bool(failed.get(name, False))}
            for name in self.services
        ]

    def _bash_history(self) -> list[str]:
        try:
            text = (Path.home() / ".bash_history").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        return [redact(line)[:_MAX_AGENT_COMMAND_CHARS] for line in text.splitlines()[-_HISTORY_LINES:]]

    def sample(self, *, agent_commands: Sequence[str] | None = None) -> dict[str, Any]:
        """One bounded snapshot; every section degrades to ``None``/``[]``."""
        errors: list[str] = []

        loadavg: list[float] | None = None
        try:
            loadavg = list(os.getloadavg())
        except (OSError, AttributeError) as exc:
            errors.append(f"loadavg: {type(exc).__name__}")

        cpu_percent: float | None = None
        cpu_per_core: list[float] | None = None
        cpu_count: int | None = None
        try:
            cpu_percent = psutil.cpu_percent(interval=None)
            cpu_per_core = list(psutil.cpu_percent(interval=None, percpu=True))
            cpu_count = psutil.cpu_count()
        except (psutil.Error, OSError) as exc:
            errors.append(f"cpu: {type(exc).__name__}")

        memory: dict[str, Any] = {
            "total": None,
            "available": None,
            "used": None,
            "percent": None,
            "swap": {"total": None, "used": None, "percent": None},
        }
        try:
            virtual = psutil.virtual_memory()
            swap = psutil.swap_memory()
            memory.update(
                {
                    "total": virtual.total,
                    "available": virtual.available,
                    "used": virtual.used,
                    "percent": virtual.percent,
                    "swap": {"total": swap.total, "used": swap.used, "percent": swap.percent},
                }
            )
        except (psutil.Error, OSError) as exc:
            errors.append(f"memory: {type(exc).__name__}")

        try:
            disk = self._disk()
        except (psutil.Error, OSError) as exc:
            errors.append(f"disk: {type(exc).__name__}")
            disk = []

        try:
            network = self._network()
        except (psutil.Error, OSError) as exc:
            errors.append(f"network: {type(exc).__name__}")
            network = {
                "bytes_sent": None,
                "bytes_recv": None,
                "packets_sent": None,
                "packets_recv": None,
                "established": None,
            }

        try:
            processes = self._processes()
        except (psutil.Error, OSError) as exc:
            errors.append(f"processes: {type(exc).__name__}")
            processes = {"count": None, "top": []}

        commands = [str(command)[:_MAX_AGENT_COMMAND_CHARS] for command in (agent_commands or [])]

        return {
            "loadavg": loadavg,
            "cpu_percent": cpu_percent,
            "cpu_per_core": cpu_per_core,
            "cpu_count": cpu_count,
            "memory": memory,
            "disk": disk,
            "network": network,
            "processes": processes,
            "services": self._services(),
            "home_listing": self._listing(Path.home()),
            "tmp_listing": self._listing(Path("/tmp")),
            "agent_commands": commands[-_COMMAND_LINES:],
            "bash_history": self._bash_history(),
            "probe_error": "; ".join(errors) or None,
        }


class SystemProbeLog:
    """JSONL sink for probe snapshots with a count ring and a byte cap.

    Crash forensics must survive the crash, so this writer never raises on
    ``OSError`` (the shared ``JsonlRing`` swallows it). The line is redacted
    with the shared table: the probe records process command lines and shell
    history, which routinely carry keys in arguments. A rewrite goes through a
    temp file + replace so a crash mid-write cannot truncate the durable log.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        max_records: int = 250,
        max_bytes: int = 10_000_000,
    ) -> None:
        self.path = Path(path)
        self._lock = Lock()
        self.max_records = max(1, int(max_records))
        self.max_bytes = max(0, int(max_bytes))
        self._ring = JsonlRing(self.path, max_records=self.max_records, max_bytes=self.max_bytes, redact_text=True, lock=self._lock)

    def write(self, payload: dict[str, Any]) -> None:
        """Append one JSON line, then enforce the ring and the byte cap."""
        self._ring.write(payload)
