# prompts/

The prompts the organism reads. **These files are the single source** -- there is no
built-in copy in the code. `skynet/prompts.py` reads and writes them, and the module
constants (`model_contracts.SYSTEM`, `reactor.BOOTSTRAP_GOAL_TITLE`,
`handoff.ROADMAP_TASKS`, `planner_contract.PLANNER_INSTRUCTION`, ...) bind from them
at import.

The WebUI's **Prompts** tab reads and writes these files. They are tracked in git: an
edit made there is committed before the reactor restarts, so the change is versioned
and the worktree stays clean -- a dirty tracked file is quarantined at the next wake,
which would undo it.

Shapes:

- a scalar prompt is `<name>.txt` (raw text);
- the agenda is `roadmap_tasks.json` (a list of `{title, expected_fact}`);
- the canonical memories are `canonical_memories.json` (a list of strings).

`SOUL.md` is not here: it is already a file at the run root and is edited in place.
