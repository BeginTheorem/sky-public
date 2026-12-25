# SkyNet

> **Warning:** 1 % inspiration and 99 % vibe coding. This README was written by an AI.

**A continuously living agent on a single server.** One process that wakes on a
schedule, works in bounded episodes, remembers, picks its own next task, and edits
its own code — through the same checks a human change would pass.

An engineering experiment, not a product. The question: can a modern model hold a
long-lived process with memory, goals and self-modification without decaying over
weeks.

**It is** a harness: the layer around the model that owns lifecycle, durable state,
scheduling, evaluation, checkpointing and recovery. The model owns only the work
inside an episode. **It is not** a chat bot (the owner channel is soft — she may
read, answer, defer or ignore), not a multi-agent system (one process, one planner,
one owner of the lifecycle), not a benchmark (promotion is procedural, not a score),
and not production-ready.

## One cycle

```
wake → perceive → (planning) → one bounded ReAct episode
     → Finish → Memory Loop → evaluation → checkpoint → sleep
```

The **reactor** owns the lifecycle — the only one. Memory, planner and background
services never start competing loops. Passes are split by kind — `build` (the
episode), `memory` (consolidation), `plan` (one planner pass) — and every aggregate
must filter `kind='build'` or it counts other passes.

## Layout

| Path | What |
| --- | --- |
| `skynet/core/` | the harness: reactor lifecycle, ReAct, planner, memory, store, self-improvement gate, policy and prompts |
| `skynet/providers/` | model chain and its failure handling |
| `skynet/clients/telegram/`, `skynet/clients/webui/` | owner interfaces |
| `skynet/seeds/` | packaged defaults for the runtime prompts and `SOUL.md`; the runtime files are created from these on first start (never committed) |
| `skynet/tests/` | 533 tests; ruff and pyright blocking |
| `config/skynet.env.example` | template for the runtime configuration |
| `config/deploy/` | systemd unit templates |

## What keeps it from falling apart

**The criterion is procedural.** A task counts as done only on `verified_progress`
— a successful tool call with `ok=true`. "Done" without it is downgraded to
"blocked" automatically, inside the reactor.

**Self-modification goes through a gate.** A direct edit does not count. A proposal
passes a deterministic critic (it rejects a change of comments only, a new unused
private symbol, the removal of a safety token), then an isolated worktree, then
blocking ruff → pyright → pytest. Fail, and it rolls back.

**Three levels of authority.** An ordinary change applies by itself. A change to
the tests, the gate or the planner returns a warning and only applies when
resubmitted. A change to the owner's own levers — deploy, rollback, the units — is
parked awaiting his explicit yes in Telegram; silence is a refusal.

**The repository is read-only to her.** Prototypes, findings and experiments live
outside the tree; editing code is the only channel, and it is behind the gate.

**Root only by asking the owner.** Reading logs is pre-approved, destructive
commands are refused outright, everything else is a question in Telegram. One
answer is one command; nothing is remembered.

## Memory

One SQLite store: facts, relations, episodes, full-text search. Entries decay and
are deleted if nobody confirms them; pinned ones survive everything. The audit is
append-only and hash-chained — it decides nothing and repairs nothing.

Memory survives restarts, not the loss of the disk. A read-only session archive
keeps the full history of every cycle (the live ledger is pruned, the archive never
is) — a one-way read model, not a backup: there is no restore path in the code yet.

## Models

The chain comes from the environment, not from code. Retries belong to one layer —
`FallbackProvider`; duplicating them turns one provider's failure into an avalanche.

Nine live rungs on three vendors: NVIDIA NIM carries five (MiniMax M3.1 Flash, three
Nemotron tiers, Muse Glimmer), Z.ai two, Mistral two. No paid tier is in the chain:
a paid rung needs three conditions at once, and the switch governing them can only
*exclude* paid rungs, never add them.

## Interfaces

**Telegram** — status, metrics, provider switching, logs on request, questions with
buttons, root approvals. **WebUI** — the owner's window on the local network: the
session tree (a session is a cycle), live chat, a prompt editor that applies an
edit with a restart and health check, lifecycle control. No authentication — the boundary is
the network, not the app; never expose it to the internet.

## Status, 3 December 2026

- **1,631 commits** since 12 September 2026, **1,241** of them promoted through the
  gate.
- **533 tests**, ruff and pyright blocking; the tree is clean — a new diagnostic
  is a regression, not a baseline.
- Longest unattended stretch: **about three weeks** (September 2026) — and it showed
  the main weakness: quality decayed, memory and planning drifting while the process
  stayed alive. Longest run without a critical failure: **46 h 42 min**; in roughly
  12 % of forcibly interrupted cycles the work continued on the next wake.
- The standing agenda is now survival: map what keeps this body alive, make the
  state portable as one archive, restore a copy in a clean directory, prove it
  answers. Done so far — a survival map of the host, a portable bundle of memory and
  configuration, a three-level portability experiment (chat only, chat plus files,
  full state).
- Given internet, root on request and arbitrary code, she has acted only on targets
  the owner named — his own router, his server, public code under audit — and once
  read a garbled message as permission to enable the paid tier, which cost about $20
  before it was caught. Both facts are the design: a system the owner does not
  control is never a target, and a paid capability should not exist in the system at
  all until he says yes with a named sum.

## Limits

Quality is bounded by the model: changes beyond small fixes are not yet conceptual,
and whether that is the prompt or the model is open. Long runs decay, with no
automatic detector for the drift. One host, one process, no standby copy; keys and
database have no off-host backup. `docs/` holds notes on protocols, not a manual. No
benchmark, so no numbers comparable with other systems — deliberately.

## Running it

Linux, Python 3.13+; better on a separate server you do not mind losing. The full
feature set wants sudo.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

Then copy `config/skynet.env.example` to `config/skynet.env` and fill in the keys,
install the MCP sensors you want (arXiv, DuckDuckGo, GitHub, okama), render the units
from `config/deploy/`, and start `python -m skynet`. On first start the runtime
`SOUL.md`, `prompts/` and `skills/` are created from `skynet/seeds/` (they stay
outside git). Without `loginctl enable-linger` the units will not survive logout.

Written for personal use. The easiest path is to hand it to your coding agent: let
it study the tree, fix it for your machine, deploy it. Out-of-the-box operation for
third parties is not a priority.

## Tests

```bash
.venv/bin/python -m skynet.core.verify   # selfcheck, compileall, import smoke, ruff, pyright, pytest
.venv/bin/python -m pytest -q            # pytest only
```

The local mirror of the gate: the same stages, the same budget.

## Directions

Portability of state — one archive carrying identity, memory and configuration,
restored into a clean directory and alive again. Survival of the host — recovery
without the owner's hands. Planner quality — fewer repairs of its own harness, more
work on substance.

## License

Released under the [MIT License](LICENSE). You may freely study, use, and
redistribute it, including for machine learning and for creating similar
projects.

## Acknowledgments

Many projects are similar to this one to varying degrees. The following were
studied as sources of ideas — concepts and patterns only, with no code copied:

- [OpenCode](https://github.com/sst/opencode) — used as the coding agent while
  building this project; the `bash` and `webfetch` tools and the MCP client were
  inspired by it. (MIT)
- [Hermes Agent](https://github.com/NousResearch/hermes-agent) — the idea of the
  Heartbeat Cycle. (MIT)
- [Darwin Gödel Machine](https://github.com/jennyzzt/dgm) — a kindred
  self-improving project; its experience was taken into account, though this
  project pursues a different goal and implements many things differently.
  (Apache-2.0)
- [Anima](https://github.com/huodebing-alt/anima) — the sleep/consolidation,
  forgetting, and identity patterns. (MIT)
- [Kiri](https://github.com/T-80BVVD/kiri) — bounded tool-calling and ordinary
  message semantics. (AGPL-3.0)
- [alive](https://github.com/marchantdev/alive) — the minimal, transparent
  wake loop. (MIT)
- [Letta Code](https://github.com/letta-ai/letta-code) — persistent memory and
  cognitive state. (Apache-2.0)
- [Alkaline](https://github.com/davccavalcante/alkaline) — durable execution:
  replay, retries, and recovery. (Apache-2.0)
- [AgentOS](https://github.com/Roxmix/agentos-mcp) — memory, goals, and reflection
  as separate data, plus event patterns. (MIT)
- [Google RRSI](https://github.com/google-research/rrsi) — regularized recursive
  self-improvement of agent harnesses (arXiv:2609.24972; Apache-2.0). Two ideas were
  taken: a deterministic critic that screens a proposed change before the gate spends
  time on it, and pointing a stalled planner at the archive's untried cells instead of
  asking it again for generic work. Its benchmark, evolve/holdout split and numeric
  objective are deliberately not taken — the criterion here stays procedural.
- [Project Chrysalis](https://developers.googleblog.com/architecting-governed-self-evolving-ai-agents-on-gemini-agent-platform/)
  (Google Cloud, October 2026; read together with
  [this independent analysis](https://www.harelasaf.com/articles/google-project-chrysalis-self-evolving-sre-agent-reference-architecture)) —
  a self-evolving SRE reference architecture on the Gemini Agent Platform / ADK. The
  pattern taken is its governance chain, narrowed to the one that matters here: a change
  touching the owner's own levers is parked for his explicit approval — the
  "dual-custody human approval" boundary, kept in the house shape (a durable Telegram
  question, silence as refusal). Its headline speed figures come from a simulated demo
  and are not taken.

During development we also distilled many arXiv papers, both to test our own
hypotheses and to find ideas. Grouped by what they informed:

- **self-improvement and its safety** —
  [STOP 2310.02304](https://arxiv.org/abs/2310.02304),
  [Darwin Gödel Machine 2505.22954](https://arxiv.org/abs/2505.22954),
  [RLVR reward hacking 2604.15149](https://arxiv.org/abs/2604.15149),
  [1-bit danger signals 2604.23210](https://arxiv.org/abs/2604.23210),
  [RRSI 2609.24972](https://arxiv.org/abs/2609.24972),
  [A Self-Improving Coding Agent 2504.15228](https://arxiv.org/abs/2504.15228);
- **open-endedness and quality-diversity** —
  [Voyager 2305.16291](https://arxiv.org/abs/2305.16291),
  [POET 1901.01753](https://arxiv.org/abs/1901.01753),
  [OMNI 2306.01711](https://arxiv.org/abs/2306.01711),
  [Open-Endedness is Essential for ASI 2406.04268](https://arxiv.org/abs/2406.04268),
  [AlphaEvolve 2506.13131](https://arxiv.org/abs/2506.13131);
- **memory and context** —
  [MemGPT 2310.08560](https://arxiv.org/abs/2310.08560),
  [Generative Agents 2304.03442](https://arxiv.org/abs/2304.03442),
  [TiMem 2601.02845](https://arxiv.org/abs/2601.02845),
  [HaluMem 2511.03506](https://arxiv.org/abs/2511.03506),
  [ContextBudget 2604.01664](https://arxiv.org/abs/2604.01664);
- **reliability and governance of agent systems** —
  [LLMs Cannot Self-Correct Reasoning Yet 2310.01798](https://arxiv.org/abs/2310.01798),
  [Verified Tool Calls 2608.02645](https://arxiv.org/abs/2608.02645),
  [Resume Means Resume 2608.03836](https://arxiv.org/abs/2608.03836),
  [CiteGuard 2510.17853](https://arxiv.org/abs/2510.17853),
  [Retry Amplification 2608.25403](https://arxiv.org/abs/2608.25403).

Many more were cited across the tree while the subsystems were designed — among
them ERMAR (2503.14800), DualView (2607.03821), INFUSE (2610.20776), CAVA
(2607.13716), StateAct (2607.22798), AgentChaos (2608.06790), durable
authorization state (2608.01710), ROPE (1903.03153), the Whittle-index load
balancing (1810.07782) and ADORE (2606.13905).

No inspiration project is a dependency of SkyNet, and none of their code was
copied — only ideas and patterns were reused.
