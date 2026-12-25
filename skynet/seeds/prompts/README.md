# prompts/

The prompts the organism reads at runtime. **These files are the single source** --
there is no built-in copy in the code. `skynet/core/prompts.py` reads and writes
them, and the module constants (`model_contracts.SYSTEM`,
`reactor.BOOTSTRAP_GOAL_TITLE`, `handoff.ROADMAP_TASKS`,
`planner_contract.PLANNER_INSTRUCTION`, ...) bind from them at import.

Defaults ship in `skynet/seeds/prompts/`; on start they are materialized into the
runtime prompts directory (gitignored, editable matter). A clean start resets the
runtime files from the seeds.

The WebUI's **Prompts** tab reads and writes the runtime files: applying an edit
writes it, loads it in a subprocess, restarts the reactor and checks health.

Shapes:

- a scalar prompt is `<name>.txt` (raw text);
- the agenda is `roadmap_tasks.json` (a list of `{title, expected_fact}` naming
  existing `skynet/...` paths);
- the canonical memories are `canonical_memories.json` (a list of strings).

`SOUL.md` is not here: it is already a file at the run root and is edited in place.
