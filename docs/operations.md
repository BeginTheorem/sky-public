# SkyNet operations

## Verification

`./devtools/test.sh` runs `skynet.core.verify`: selfcheck → compileall →
import-smoke → ruff → pyright → pytest (≈45 s, ~520 tests). The SI gate runs
the same stages inside a proposal worktree.

## Configuration

`Settings.from_env()` builds the reactor config, policy and extensions dir.
`settings.validate()` runs in `cli.main` before any store or tool opens and
returns exit code 2 listing every invalid field (budget, timeouts, limits,
[0,1] weights, state path). See `skynet/config.py` for the field lists.

## State backups and restore

Housekeeping writes one verified online backup per day
(`backup_state(..., keep=N)` uses the sqlite3 backup API, checks
`PRAGMA integrity_check`, swaps atomically, keeps the newest copies).

- Directory: `<state dir>/backups/skynet-YYYYMMDDTHHMMSSZ.sqlite3`
- Disable: `SKYNET_STATE_BACKUP=0`
- Retention: `SKYNET_STATE_BACKUP_KEEP` (default 7)
- Marker: `backups/last-backup.json` (a failed day retries next cycle)
- Failure: logged and durable `state_backup_failed` event

Restore (with the reactor stopped):

```python
from skynet.core.state_backup import restore_state
restore_state("state/backups/skynet-...sqlite3", "state/skynet.sqlite3")
```

`restore_state` verifies the backup, requires the `agent_state` table, and
removes stale `-wal`/`-shm` sidecars before replacing the live database.

## Layout migration (~/.skynet → repo/state)

The pre-layout checkout stored durable state in `~/.skynet/{state,skills,worktrees}`
and tracked `prompts/`, `SOUL.md` and `skills/` inside the repository. The current
layout keeps everything under the checkout and gitignores it. Moving the state is a
separate explicit step — `deploy.sh` overwrites `config/skynet.env` with the local
(relative-path) copy and restarts the units immediately, so a bare redeploy would
start an empty database.

1. `devtools/migrate_state.sh` — dry run: prints the detected old paths on the
   host and the plan; changes nothing. Check that the local `SKYNET_STATE`,
   `SKYNET_SKILLS_DIR` etc. are repo-relative (a warning is printed otherwise).
2. `devtools/migrate_state.sh --apply` — stop units → tar backup
   `~/.skynet-backup-<ts>.tar.gz` → stage `prompts/`, `SOUL.md`, `skills/` in
   `~/.skynet/migration-runtime` and clean the tracked copies so the push applies
   → copy the state dir into `state/` and skills into `skills/` → sqlite
   `integrity_check`. `~/.skynet` is kept untouched as a cold copy.
3. `devtools/deploy.sh` — push, editable install, unit re-render, env upload,
   restart; restores the staged runtime matter into the gitignored paths,
   re-runs the revive oneshot (`skynet-revive.service`) and prints `skynet health`
   and `skynet status` as post-deploy smoke.
4. Verify by hand: `systemctl --user is-active` on all three units, `skynet health`
   reports the migrated row counts, Telegram `/status` answers, the WebUI archive
   shows the old sessions.
5. Rollback: stop the units, restore `config/skynet.env` from the tar backup (the
   `~/.skynet/*` paths), start the units from the previous checkout (still
   intact). The migrated data in `state/` can stay; nothing is deleted.

## Health and observability

- `event_log` is the durable truth; `runtime.jsonl`/`verbose.jsonl`/
  `system-probe.jsonl` are bounded JSONL rings (`skynet/core/jsonl_ring.py`).
- `system-probe` snapshot includes batched `systemctl list-units` services;
  probe lines are redacted (`skynet/core/redaction.py`).
- WebUI `/api/health` reports archive readability and session count.
- Judge health (`skynet/core/judge_health.py`) escalates planner degradation
  and all-rejected streaks as owner alerts.

## Clients

- Telegram: long-poll loop only accepts updates; a worker thread runs commands
  in arrival order with its own StateStore connection, per-request proxy
  routing (`skynet/core/proxy.py`) and a durable update_id ring
  (`state/telegram-seen.json`).
- WebUI: LAN-only read model + chat; body cap 1 MiB, prompts batch validation,
  one apply at a time, narrow writer for answers.
