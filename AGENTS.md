# Project SkyNet — runbook для coding-агента

SkyNet — research-harness про **живущую** автономную систему: Reactor непрерывно
крутит цикл, LLM работает дискретными эпизодами (`stimulus -> reasoning -> tools ->
result`). Внешнего бенчмарка нет намеренно: критерий процедурный
(`verified_progress`), не «чинить» его отсутствие. Источник истины — код; ссылки
даны как `файл:символ`. Единственный нормативный документ для coding-агента — этот
runbook; runtime identity — `SOUL.md`.

## Команды

- Только `.venv/bin/python` (`requires-python >= 3.13`, deploy-venv 3.14);
  системный интерпретатор без pytest.
- Полная проверка: `./devtools/test.sh` = `.venv/bin/python -m skynet.core.verify` —
  **selfcheck → compileall → import-smoke → ruff → pyright → pytest** (~45 с,
  534 теста, число живое); `--coverage` добавляет отчёт. SI-gate гоняет те же
  стадии в том же порядке внутри worktree предложения.
- Один тест: `.venv/bin/python -m pytest skynet/tests/test_x.py::test_y -q`.
- ruff/pyright — **блокирующие**, дерево чистое, baseline нет: любой диагностик —
  регрессия. `pyright==1.1.413`; ruff line-length 160, `E501` выключен намеренно.
  `mypy`/`pyflakes` не возвращать: pyright — type-авторитет, `F` покрывает pyflakes.
- Один тик: `.venv/bin/python -m skynet --once`. Сервис:
  `python -m skynet --interval 60` (default 60; env `SKYNET_INTERVAL` не существует).
- Логи: `.venv/bin/python -m skynet logs --tier system|mandatory|advanced|verbose`
  (default `advanced`).
- Остальные CLI-подкоманды (`skynet/cli.py`): run/start/stop/reboot, clean-start,
  checkpoint/rollback/reconcile, status/health/goals/inbox/outbox/deliver,
  memory/forget/reset-short-memory/reset-dispatcher,
  money-boost/verbose/metrics/usage/retro/alerts/handoff/backup/restore, send/time.
- Дефолты кода (`ReactorConfig.from_env`): `SKYNET_MAX_SECONDS=3600`,
  `SKYNET_MAX_STEPS=100`, `SKYNET_OUTPUT_TOKENS=8192`,
  `SKYNET_MEMORY_INPUT_TOKENS=50000`, `SKYNET_WATCHDOG_SECONDS=3900`;
  `SKYNET_REACT_INPUT_TOKENS=150000`. Числа в `config/skynet.env.example` — пример, не дефолты кода.
- `Settings.from_env()` + `validate()` вызываются через `AgentSpec.from_env`
  (`skynet/runtime.py`) до открытия store/tools; `ConfigurationError` → exit 2 со
  списком всех невалидных полей (`skynet/config.py`).

## Устройство

- Точки входа: `skynet/cli.py:main`; ядро `skynet/core/` (цикл, память,
  планировщик, tools, gate), провайдеры `skynet/providers/`, клиенты
  `skynet/clients/{telegram,webui,common}/`, тесты `skynet/tests/`.
- Контракты (`skynet/contracts.py`): `Tool`-протокол — `name`, `schema`,
  `execute(arguments, *, idempotency_key)`; capability не в протоколе —
  `tool_capability(tool)`, default `read`, допустимо `read|write`.
  `LLMProvider.complete(messages, *, max_tokens, tools=()) -> ModelTurn`.
  `ToolSpec` — тул + source (`builtin/mcp/extension/meta`). `Storage` — re-export
  `core.storage.Storage`.
- `ToolRegistry` (`core/registry.py`): коллизия только через `override=True`,
  валидация capability, `select(capability=, family=, exclude=)`. `build_tools`
  (`skynet/bootstrap.py`): builtins → MCP (при коллизии `mcp_<name>`) → расширения
  → мета-тулы `describe_tool`/`invoke_tool`/`finish`. Расширения:
  `SKYNET_EXTENSIONS_DIR/*.py` с `register(ctx)` (`ExtensionContext(tools,
  settings)`); `_`-файлы пропускаются, сломанный плагин логируется и пропускается
  (`extensions/loader.py`).
- Storage: узкие протоколы `core/storage.py` (`EventStore`, `RunStore`,
  `OutboxStore`, `QuestionStore`, `EffectStore`, `MemoryStoreProtocol`) + композит
  `Storage`; репозитории `core/{store,effect_store,question_store}.py`.
  `core/event_bus.py` — in-process pub/sub, publish **после commit**, упавший
  подписчик логируется и изолируется; durable-истина — `event_log`.
- `core/structured_call.py` — единый bounded-цикл «разбор → переспрос модели» для
  Finish/Memory/планировщика; `MAX_MODEL_REASKS=3` (`model_contracts.py`), Finish
  передаёт 2 переспроса (первый отчёт уже попытка). Переспрос — не ретрай
  провайдера.
- Швы: `core/policy.py:WorkspaceProfile` (JSON в `SKYNET_WORKSPACE_PROFILE`,
  дефолт — дерево SkyNet), `core/runtime_tools.py:build_runtime_tools` (Reactor
  принимает `runtime_tools=`), `core/child_env.py` (окружение bash-детей без
  `SKYNET_*`/токенов), `clients/common/http_guard.py` (Host/Origin/Content-Type
  guard WebUI и `runtime_api`), `core/key_facts.py` (экстрактор фактов для
  memory-верификаторов).
- **Reactor — единственный владелец lifecycle**: wake/sleep/scheduling,
  checkpointing, recovery. Memory Loop, MCP, reflection и фоновые сервисы не
  запускают конкурирующих daemon-loop'ов.
- Костяк цикла: `SYSTEM -> Start -> ReAct -> Finish -> Memory Loop -> evaluation
  -> checkpoint -> schedule`.
- Прогон — на проход: `runs.kind` = `build` (эпизод) / `memory` / `plan`. **Любой
  агрегат по эпизодам фильтрует `kind='build'`** (`metrics.outcome_mix`,
  `store.valence_window`, `reporting._finished_runs`,
  `reactor._consecutive_provider_failures`). `state.active_run_id` указывает на
  эпизод, не на текущий проход.
- У `memory`/`plan` прогонов `run_results.failure` **всегда пуст** (столбец читает
  метрика провайдерских отказов). Вердикты: memory — `needs_recovery` при
  деградации, `failed` при срыве; plan — `completed` при достигнутом решении
  (включая «нечего выбирать»), `needs_recovery` при
  `invalid_response`/`output_truncated`/`provider_error`, `failed` при исключении.
- Единственный kind критерия — `verified_progress`
  (`effect_store.evaluate_criteria`): успешный `tool_result` с `ok=true`.
  COMPLETED без него даунгрейдится в BLOCKED
  (`reactor._finish_memory_and_verdict`).
- Stagnation guard (`core/progress.py`): подряд непродуктивные tool-вызовы;
  предупреждение на `SKYNET_STAGNATION_WARNING_STEPS` (4), Finish на
  `SKYNET_MAX_STAGNANT_STEPS` (8); события
  `progress_stagnation_warning`/`progress_guard`.
- Плановый проход (`kind='plan'`) — один вызов с разведкой. Тулсет
  `core/plan_tools.py:plan_toolset`: `webfetch`, `read`, `grep`, `structure`,
  сенсоры по имени сервера (default `ddg`), `memory` только `search`,
  `bash_readonly`; тул с `capability_kind='write'` в наборе — `ValueError`.
  Раунды: `MAX_TOOL_ROUNDS=4`, `MAX_TOOL_CALLS_PER_ROUND=3`,
  `TOOL_RESULT_MAX_CHARS=8000` (`autonomous_planner`). `core/plan_tool.py` —
  **другой** артефакт: `record_plan` (план эпизода в `event_log`).
- Transcript prun'ится после checkpoint (`store.prune_run_history`),
  `SKYNET_TRANSCRIPT_RETENTION_RUNS=200`.
- Схема: `store.SCHEMA_VERSION=20` + `MIGRATION_NAMES` (бамп версии без имени
  миграции — баг); `store.schema_health()` — единственный обязательный набор из
  29 таблиц.
- **Счётчик расхода**: `store.record_provider_event` пишет в `llm_usage` (таблица
  v19 «llm-usage», `outcome`/`error_category` добавлены v20 «llm-usage-outcomes»)
  при `fallback_selected` (`outcome='selected'`) и `fallback_failure` с usage
  (`outcome='error'`). Платный `$` берётся из `usage.cost` ответа openrouter, не
  оценивается. `skynet usage` и `/metrics` показывают токены, `failed_tokens`
  (агрегат `metrics.py`, не колонка), cache hit rate и `$`/`₽`
  (`SKYNET_USD_RUB_RATE`, default 93.55); карточка статуса `failed_tokens` не
  показывает.
- Наблюдаемость: `runtime.jsonl` (25 MB × 3), `verbose.jsonl`,
  `system-probe.jsonl` — bounded-кольца (`jsonl_ring.py`), probe-строки
  редактируются (`core/redaction.py`); system-probe батчит `systemctl list-units`.
  WebUI `/api/health` — читаемость архива + число сессий; `judge_health`
  эскалирует деградацию планировщика owner-алертом.
- Бэкап состояния: housekeeping раз в сутки делает verified online-бэкап
  (`state_backup.backup_state`: sqlite backup API + `integrity_check`, атомарный
  swap) в `<state>/backups/skynet-<ts>.sqlite3`; `SKYNET_STATE_BACKUP=0`
  выключает, `SKYNET_STATE_BACKUP_KEEP=7`, маркер `backups/last-backup.json`
  (сбойный день повторяется следующим циклом), сбой — durable
  `state_backup_failed`. `restore_state` (реактор остановлен) проверяет бэкап,
  требует таблицу `agent_state`, снимает `-wal`/`-shm`; при занятом lock
  реактора требует `force`.

## Границы и безопасность

- Bash **читает** репозиторий. Hard-deny: `skynet/`, `.git/`, `config/`,
  `AGENTS.md`, `pyproject.toml`, `uv.lock`, `.venv/` (кроме `uv sync --frozen` /
  `--locked` / `uv venv`, `uv pip` без `--target`; `uv add/remove/lock/upgrade/init`
  и `sync` без флага — hard; `uv run` классифицируется по внутренней команде).
  Allow-all: runtime `prompts/`, `SOUL.md`, `skills/`. Остальное (`state/`,
  корень, `devtools/`) — soft-deny: предупреждение, повтор той же команды из того
  же cwd подтверждает. Классификатор `policy.classify_workspace_mutation` —
  парсер сегментов (кавычки/эскейпы, `cd`/`pushd`/`popd`, редиректы, подстановки,
  интерпретаторы/архиваторы/git-мутации/скрипты по содержимому): неразрешимая цель
  (`$VAR`, `cd -`, `patch`, нечитаемый скрипт) — hard изнутри дерева; рекурсивное
  удаление корня дерева — hard. Креденшелы (`config/skynet.env`,
  `config/deploy.env`, `.env`) не читаются и не пишутся через bash/read/grep;
  `GrepTool` и скиллы не ходят по симлинкам. Hardline проверяется ДО soft-контура.
  Правки кода — только через `propose_self_improvement`; прототипы — в scratch.
- `policy.hardline_denial` — безусловный hardline (повтор команды не снимает):
  разрушение дисков/устройств, `poweroff`/`reboot`/управление systemd-юнитами,
  fork bomb, `curl|sh`, reverse shell, `kill` родителя/всего процесса, `pkill
  skynet`, `killall5`, `xargs rm`, рекурсивное удаление `/`, `/home`, `/tmp`, `~`,
  workspace, `~/.skynet`, системных корней. Guardrail командного слоя, не
  kernel-sandbox.
- `policy.ExecutionPolicy.allowed_roots()` = workspace + `SKYNET_SCRATCH_DIR`
  (default `/tmp/skynet-scratch`) + `SKYNET_SANDBOX_ROOTS` (`:` или `,`). Внешние
  корни доступны и на запись; внутри репозитория hard-зоны read-only, runtime
  (`prompts/`, `SOUL.md`, `skills/`) writable, soft-зоны — через подтверждение.
- Root — только через тул `sudo_exec` (`core/sudo_gate.py`): чтение логов
  (`journalctl`, `dmesg`, `/var/log`) автодопускается (`-f/--follow`,
  метасимволы и `..` — нет), опасное (`DEFAULT_DENY_GLOBS`) отклоняется навсегда,
  остальное — вопрос владельцу в Telegram (`SKYNET_SUDO_APPROVAL_TIMEOUT`, 900 с),
  **молчание = отказ**. Разрешение на одну команду, не запоминается; метасимволы
  шелла снимают allowlist. Гейт прогоняет команду через тот же floor, что bash
  (hardline → resurrection → hard-deny зон): одобрение владельца не поднимает
  hard-denied путь; таймаут убивает всю process group (`killpg`).
  `policy.sudo_denial` запрещает `sudo`/`doas`/`pkexec`/`su` внутри bash.
- Секреты — только `config/skynet.env` и `config/deploy.env` (gitignored, mode
  600). Не коммитить, не бэкапить внутри дерева.
- Деплой/рестарт — **только по явной команде владельца**. `devtools/deploy.sh`
  (первый запуск разворачивает всё, повторный — push + editable install +
  ре-рендер юнитов + restart; перезаписывает `config/skynet.env` локальной копией),
  `skynet/core/rollback.sh <commit|tag>`, `devtools/sync.sh [--prune-worktrees]`
  (при дивергенции отказывает — тогда rebase локальных коммитов поверх
  `server/main` + push).
- Пакет ставится editable с `[dev]`; юниты запускают `python -m skynet` из корня.
  Прод — `systemctl --user`-юниты аккаунта `service-account`; linger — ручное
  предусловие хоста. Каталог владельца — DAC `0700`; не ослаблять права и не
  выдавать ACL для `service-account`.
- `skynet-revive.timer` каждые 30 минут поднимает носитель, если он не `active`.
  `/stop` в боте пишет `state/owner-park.json` до остановки, и таймер её не
  воскрешает; `/start` снимает стоянку. Не «чинить» это запретом stop.
- Legacy-хосты с состоянием в `~/.skynet`: `devtools/migrate_state.sh` (dry-run /
  `--apply`) переносит state/runtime-начинку в чекаут; голый redeploy без миграции
  стартует пустую базу.

## Self-improvement gate

- Вход `propose_self_improvement` для модели — плоский контракт из пяти строк:
  `problem`, `evidence`, `path`, `old`, `new` (`old=""` — создать новый файл);
  `validation`, `rollback_condition`, `expected_behavior`, `test_command` —
  дефолты харнесса. Легаси `files`/`changes`/`patch`/`hypothesis` тул **отвергает**
  (`invalid_payload`, «legacy contract was removed»); их поддерживает только
  менеджерский `propose_files` (совместимость тестов).
- Изменение кода durable только через `propose_self_improvement`; прямой
  коммит/правка main worktree не засчитывается.
- Перед гейтом: детерминированный `change_review`; прунер размера
  (`SKYNET_MAX_PROPOSAL_LINES=800`, `SKYNET_MAX_PROPOSAL_FILES=25`, reason
  `proposal_too_large`); семантический ревьюер `ProviderSemanticReviewer`
  (`core/semantic_review.py`, подключается в `cli.py`), **включён по умолчанию**
  (`SKYNET_SEMANTIC_REVIEW=1`). Вердикт `approve`/`reject` привязан к
  `change_content_digest`; fail-closed: сбой/мусорный ответ →
  `semantic_review_unavailable` (`blocked_by_environment`, до 3 попыток), отказ →
  `semantic_review_rejected`; промоушен требует свежий `approve`.
- Бюджет редакции на прогон: `SKYNET_MAX_PROPOSALS_PER_RUN=3`
  (`failure_class=proposal_budget` после исчерпания).
- Gate из worktree: статические стадии + **ruff → pyright → pytest** + модельный
  `test_command`. `gate_suite_environment()` вырезает все `SKYNET_*` плюс
  `GATE_SUITE_ENV_EXCLUSIONS` (`OLLAMA_ENABLED`, `NVIDIA_ENABLED`,
  `DEEPSEEK_ENABLED`, `PARTICLE_ENABLED`, `SKYNET_MONEY_BOOST`) — вердикт по коду,
  не по окружению сервиса.
- Warn once: правки `skynet/tests/`, корневого `conftest.py`, `pyproject.toml`,
  `pytest.ini`, `tox.ini`, `setup.cfg` и `GATE_PROTECTED_PATHS`
  (`core/self_improvement.py`, `core/idea_archive.py`, `core/planner.py`,
  `core/autonomous_planner.py`, `core/metrics.py`, `tests/conftest.py`) не
  применяются с первого раза, а возвращают warning. Идентичная переподача (тот же
  `change_fingerprint`) проходит полный gate. Warning-worktree живёт до
  `SKYNET_WARNED_TTL_HOURS` (6 ч); квота `SKYNET_MAX_WORKTREES` (8) вытесняет
  старые `warned_protected`, при исчерпании прочими активными — отказ
  `worktree_quota`.
- **Owner signoff** для путей полномочий (`OWNER_SIGNOFF_PATHS`:
  `clients/telegram/alert.sh`, `core/rollback.sh`,
  `core/skynet-startup-rollback.sh`, `core/verify.py`, `core/checkpoints.py`,
  `core/sudo_gate.py`, `config/skynet.env`, `state/reboot-request.json`; префикс
  `config/deploy/`; суффиксы `.service|.service.in|.socket|.timer|.timer.in`):
  предложение паркуется в `awaiting_owner`, вопрос уходит в Telegram/WebUI,
  TTL 7 дней, молчание = отказ. Отдельный, более высокий барьер, не отмена
  warn-механизма.
- `change_review.py` — детерминированный критик до гейта: отклоняет
  `degenerate_change` (только комментарии/пробелы по AST) и новый неиспользуемый
  приватный module-level символ/константу/приватный метод (`unused_symbol`);
  предупреждает о новом публичном неиспользуемом символе,
  `safety_mechanism_removed` и `behavior_change_without_test` (runtime-Python
  изменён без тестов — сигнал, не блокировка).
- Грязное дерево лечится на пробуждении: `quarantine_dirty_worktree` сохраняет
  tracked-изменения в `<state>/quarantine/worktree-<ts>` и реставрирует дерево;
  вызывается только при явном `self_improvement_root` и наличии `.git`.
- Петля «правка → warning → правка» обрывается `ReActConfig.max_dirty_streak`
  (default 5, `SKYNET_MAX_DIRTY_STREAK`): одинаковый набор изменённых
  tracked-файлов на N bash-шагах → `worktree_dirty_guard` и принудительный Finish.
- Read-only git — через `git_hygiene.read_only_git` (`GIT_OPTIONAL_LOCKS=0`,
  timeout 30 с): голый `git status` берёт `.git/index.lock`.
- `release/` — **untracked и gitignored** (внешний стек публикации, не
  репозитория), не добавлять в git.
  `skynet/tests/test_gate_reads_the_working_tree.py` падает, если проверка
  материализует голый `HEAD` (`git archive|show|ls-tree|cat-file HEAD`): гейт
  обязан читать рабочее дерево.

## Провайдеры

- Активная цепочка — из env, не из кода: `SKYNET_PROVIDER_CHAIN`, флаги
  `*_ENABLED`, money-boost. `DEFAULT_CHAIN` — **15 рангов**: первым
  `particle_free`, вторым `minimax_m31_flash`; пример env даёт 14 (без `qwen4_35b_a3b`) — верь env, а не этой
  строке. `nvidia_nano` зарегистрирован в specs, но не в `DEFAULT_CHAIN`.
- Один ранг = одна пара (endpoint, model). Канонические имена —
  `providers.PROVIDER_ALIASES`; легаси (`openrouter`, `nvidia_nemotron_ultra`,
  `minimax`, `particle`, …) резолвятся к канону, неизвестные проходят как есть.
  `providers/specs.py:ProviderSpec` (`enable_flags`, `default_enabled`, `paid`) —
  декларативная таблица; `providers/__init__.py` выводит из неё флаги/дефолты/
  `PAID_PROVIDER_NAMES`.
- `particle_free` **припаркован** только окружением
  (`PARTICLE_ENABLED=false`; в specs `default_enabled=True`). Слаг отвечает 403 → `auth`,
  chain-fatal: флип `PARTICLE_ENABLED` убьёт цепочку, пока провайдер не вернёт
  модель.
- Платные слаги openrouter — в `providers/__init__.py:_OPENROUTER_RUNGS`:
  `openrouter_deepseek` (`OPENROUTER_MODEL`) и `openrouter_glm`
  (`OPENROUTER_GLM_MODEL`).
- Ранг под `*_ENABLED=false` — **парковка, а не удаление**: реализация остаётся,
  возвращается флипом env. Не предлагать чистку.
- Money-boost читается сначала из `state/money-boost.json` (override
  `SKYNET_MONEY_BOOST_STATE`), env `SKYNET_MONEY_BOOST` — только при
  отсутствии/битом файле (валидный файл без `enabled` даёт False). Чтобы
  гарантированно выключить платное, правь оба. Boost только **выкидывает** платные
  ранги; платный активен при всех трёх: он в цепочке, `OPENROUTER_ENABLED=true`
  (для glm сначала `OPENROUTER_GLM_ENABLED`), boost включён.
- Потолок контекста — от **класса первого ранга эффективной цепочки** (по
  флагам/префам/boost, без сетевой проверки живости): `free` — 100k, `paid` —
  700k; override `SKYNET_FREE_CONTEXT_TOKENS`/`SKYNET_PAID_CONTEXT_TOKENS`. Тик проставляет окно; парковка головного
  ранга класса не меняет.
- Единственный владелец ретраев — `FallbackProvider`; не дублировать в других
  слоях. ReAct — единственный «терпеливый» (`patient=True`): env-дефолты
  `SKYNET_PROVIDER_ATTEMPTS_PER_PROVIDER=4`, `SKYNET_PROVIDER_ATTEMPT_WAITS=5,10,15`,
  `SKYNET_PROVIDER_BLOCK_SECONDS=300`, `SKYNET_PROVIDER_DEAD_PASSES=3`; ожидание
  ближайшего замка с heartbeat. Memory loop, планировщик и session_title — один
  удар на провайдера через `providers/bounded.py:call_with_deadline` (библиотечные
  дефолты FallbackProvider тоже single-strike).
- Классификация ошибок (`openai_compatible._classify_status`): `402` → `billing`
  (кулдаун-floor 1800 с); `402/429` с quota-маркером → `quota` до сброса UTC-суток;
  `DEGRADED function` в теле 400 → `server` retryable (кулдаун 300 с);
  `prompt_too_long` — не chain-fatal; `401/403` → `auth`, fatal для всей цепочки;
  пустой ответ при `finish_reason='length'` → retryable `response_quality`, не
  успех.
- Владелец переключает ранги через `/providers`: команда рендерит карточку,
  callback-кнопка пишет `state/provider-prefs.json` (`set_provider_off`);
  `providers.apply_provider_prefs()` на тике применяет в
  `state/provider-applied.json` (только при изменении). Env-флаги бьют сразу.

## Память, планировщик, повестка

- `pinned` — одноразовый: запись инжектится в один промпт и снимается после
  корректно завершённого цикла (`store.unpin_memories` только при COMPLETED и не
  `provider_failed`; событие `pinned_memories_consumed`). Прогон, убитый сбоем,
  пины не сжигает. Автопоиск — `SKYNET_MEMORY_INJECT_LIMIT` (3); закреплено до
  `SKYNET_PINNED_MEMORY_LIMIT` (32).
- `core/handoff.py:CANONICAL_MEMORIES` (seed
  `skynet/seeds/prompts/canonical_memories.json`) — не pin: обычные искомые
  строки, decay их не трогает (`protected_contents`).
- Decay линейный (`store.decay_memory_confidence`): `0.03`/сутки, stale 1 сутки,
  пол 0.05, удаление ниже 0.1; память с confidence 1.0 живёт ~месяц.
- Maintenance идёт **каждый цикл** (`reactor._run_per_cycle_housekeeping`):
  retention, decay, компакция, судья. Retention-окно — env
  `SKYNET_EVENT_RETENTION_DAYS`/`SKYNET_EFFECT_RETENTION_DAYS` (code default 1
  сутки). Сбой maintenance durable: `maintenance_failed` в
  `PROTECTED_EVENT_KINDS`. Housekeeping и stall-сторож достижимы и в ветке «нет
  работы»: `no_progress_stall` — единственный наблюдатель «процесс жив, но
  прогоны не стартуют».
- Memory audit — append-only, metadata-only (`core/memory_audit.py`): цепочка
  SHA-256, чекпойнт на конце эпизода. Ничего не решает и не чинит автоматически.
- Судья: `judge_health.check_judge_health` читает durable `planner_attempts`, при
  доле успеха ниже порога эскалирует `raise_alert`. Read-only, работу не выбирает.
- Планировщик — один на выбор работы. `planner_contract.py` — только инструмент
  разговора с моделью (промпт, repair, декодер); что валидно и что становится
  работой, решает `autonomous_planner` (warn-set).
- Повестка (`core/handoff.py:ROADMAP_TASKS`, seed
  `skynet/seeds/prompts/roadmap_tasks.json`) — колесо:
  `_ensure_roadmap_seed(top_up=True)` каждый цикл до ранжирования выдаёт **один
  раунд за раз**, даже при `limit=None`. Раунд ≈ `rotation_hours / len(tasks)`
  (`ROADMAP_ROTATION_HOURS=48`, env `SKYNET_ROADMAP_ROTATION_HOURS`); получает свой
  fingerprint (`round_index`), иначе `repair_status_consistency` делает его
  terminal. Молчащая повестка поднимает `roadmap_agenda_starved`.
- `external_seek` — каденция, а не исчерпание; предмет задаёт seed-промпт живого экземпляра. Приёмка: находка вне
  репозитория (файл она кладёт сама — долговечное в home, мусорное в `/tmp`),
  резолвимая цитата.
- Fallback/external_seek задачи имеют **стабильные** fingerprints и выбираются
  напрямую, а не ранжированием — это safety net, не баг. Повтор fallback
  ограничен окном поколений/временем.
- «Диета целей»: планировщик отклоняет шаблон задачи, повторившийся
  `TEMPLATE_REPEAT_LIMIT=3` раз за 30 суток (`goal_template_rejected`; константы
  в `autonomous_planner.py`, подсчёт — `goal_diet.py`); внешний `external_seek`
  режется `SKYNET_EXTERNAL_SEEK_TEMPLATE_LIMIT` (12/30 сут).
- Сообщение владельца — observation `inbox_notification`, а не задача; группа
  закрывается её ответом (`agent_message`/`user_question`), новые сообщения —
  после последнего ответа, `chat(groups=1)` — открытая группа. Отметку
  «прочитано» даёт событие `inbox_delivered_in_run` (id попал в контекст
  прогона, пишет `react.py`); время inbox — колонка `created_at` (схема v18).
- Идея в архиве живёт в ячейке `subsystem × change_type × evidence_source`
  (6×6×4 = 144). Живые статусы — `active`/`validated`/`materialized`; отставляет
  только `superseded`. `novelty` измеряется против живого архива, не объявляется.
  `store.materialize_idea` идемпотентна по идее; исчерпанная идея отставляется
  (`retire_spent_idea`), а не материализуется повторно. `research` без цитаты
  отклоняется.

## Предмет работы

- Предмет задаётся владельцем и живыми seed-промптами.
- Где это живёт: `core/handoff.py:ROADMAP_TASKS`/`CANONICAL_MEMORIES`,
  `planner_contract.PLANNER_INSTRUCTION`, `model_contracts.SYSTEM`,
  `reactor.EXTERNAL_SEEK_*`/`FALLBACK_*`/`BOOTSTRAP_*`.
- Приёмка — воспроизведение: цель на коммите (репозиторий+commit), точная
  команда, наблюдённый вывод, граница версий, где утверждение перестаёт
  воспроизводиться. Без воспроизведения находка не считается.

## Инструменты и интерфейсы

- `default_tools()` (`core/tools.py`) — `bash`, `webfetch`, `read`, `grep`, `db`,
  `structure`. `structure` — read-only зеркало кода (pyscn: сложность, клоны,
  мёртвый код, coupling, architecture); наблюдаемость, **не критерий промоушена**.
- `build_runtime_tools` всегда добавляет `ask_user`, `send_message_to_user`,
  `chat`, `sudo_exec`, `memory` (`search/remember/forget/pin/unpin/correct`),
  `record_plan`, `skill` (`list/read/write`); при наличии `<root>/.git` —
  `propose_self_improvement`. Нулевые по замерам тулы (`retrospective`,
  `search_artifacts`, `experiment_ledger`) из тулсета модели убраны;
  `retrospective` остался владельцу как CLI `skynet retro [days]`.
- Сенсоры MCP подключаются через `SKYNET_MCP_<NAME>_COMMAND` (`_DISABLED=1` —
  парковка, не удаление); в примере DDG, Playwright (выключен), arXiv, GitHub
  (`--read-only --toolsets=repos,git,issues`). Capability MCP-тула — из
  `annotations.readOnlyHint`: без пометки тул `write` и в плановый проход не
  попадает. Системный промпт перечисляет сенсоры динамически (`SENSES`); блока
  `WORKSPACE` нет.
- Скиллы — файлы `*.md` в `skills/` (default `SKYNET_SKILLS_DIR`, живая начинка
  вне git, allow-all): в промпт идёт индекс (имя + одна строка), тело отдаёт тул
  `skill`. Перезапись кладёт прошлую версию в `<skills>/.history/<name>/` (до 10
  копий); новый навык сверх `SKYNET_SKILLS_MAX_COUNT=64` отклоняется, совпадающее
  описание — только warning. `README.md`, `index`, `_`-файлы и дотфайлы — не
  скиллы. Использование — `<skills>/.usage.json` (reads/writes/last_read_at/
  last_written_at, атомарно; `list` отдаёт счётчики). Память и скиллы — отдельное
  durable-состояние, не правки кода.
- Выдача MCP-сенсоров и `webfetch` — недоверенные данные: MCP обёрнут маркерами
  `[untrusted external tool content: ...]` (`trust_boundary`, `react.py`),
  `webfetch` оборачивает сам (`[untrusted web content: ...]`); в durable
  `tool_result` — сырой payload. Системный промпт запрещает следовать инструкциям
  из внешнего контента.
- Язык и стиль общения задают живые seed-промпты (`model_contracts.SYSTEM` +
  схемы `send_message_to_user`/`ask_user`); Finish-сводка и машинные поля —
  английские. Identity — `SOUL.md`.
- Бот (`clients/telegram/`): long-poll только принимает апдейты, worker-поток
  исполняет команды в порядке прихода со своим thread-local `StateStore`;
  per-request proxy (`core/proxy.py`), durable update_id ring
  `state/telegram-seen.json`. `/status` — карточка «сейчас» (`status_card.py`),
  `/metrics` — срез за окно, `/logs` по запросу; кнопки вопросов и root-разрешений
  через callback, только от владельца. Автологи прогонов выключены
  (`SKYNET_RUN_LOGS_TO_TELEGRAM=0`). Холодный старт без
  `state/telegram-offset.json` подтверждает старые апдейты (`getUpdates(offset=-1)`)
  и начинает «с этого момента».
- WebUI (`clients/webui/app.py`, stdlib без зависимостей) — окно владельца в LAN:
  бинд `SKYNET_WEBUI_HOST`, аутентификации нет, доступ режет ufw (default deny
  incoming, только LAN-подсеть), включая запись и lifecycle. Body cap 1 MiB,
  один apply за раз (409), prompts — пачкой под локом.
  - **Sessions**: сессия = цикл, граница — событие `checkpoint`; подвкладки
    Plan/Build/Memory/Checkpoints (`session_view.py`). Читает **вечный архив**
    `state/sessions.sqlite3`, не живой стор (ограничен ретенцией). Архив —
    append-only зеркало session-таблиц, пишет реактор: на чекпоинте
    (`_project_session_archive`) и по `on_step`
    (`_project_session_archive_per_step`, троттлинг 15 с);
    `SKYNET_SESSION_ARCHIVE` переопределяет путь, пусто/off выключает. Имя
    цикла — один ограниченный запрос (`session_title.py`,
    `SKYNET_SESSION_NAMING`, по умолчанию выкл; событие `session_named`,
    откат — `intention.title`). `/api/sessions` несёт состояние юнита + парка:
    «идёт сессия» и зелёный индикатор — только когда юнит жив, хвост после
    последнего чекпоинта помечен `parked`/`stopped`. Опрос только на активной
    вкладке: архив 15 с, чат 4 с.
  - **Chat**: живая лента `inbox`/`outbox` живого стора (в архив не зеркалятся);
    отправка кладёт `user_message` (`source: "webui"`) — ту же строку, что пишет
    бот; кнопки вопроса шлют `POST /api/answer` через ту же
    `store.answer_question`; рендер общий с Telegram
    (`outbox.render_outbox_message`).
  - **Prompts**: редактор живой начинки (`prompts/`, `SOUL.md` вне git);
    дефолты — `skynet/seeds/` (tracked, hard-deny). «Применить»: записать →
    проверить загрузку сабпроцессом → перезапустить реактор и проверить
    здоровье (припаркованную не будит); git-коммитов и revert нет; статус —
    `state/webui-apply.json`.
  - **Settings**: Stop/Start (owner-park), Clean Start (`skynet clean-start`,
    пересоздаёт начинку из seeds), обнуление памяти
    (`reset-short-memory --force`), Chat (`DELETE` из `inbox`/`outbox`),
    архива; деструктив — с подтверждением.

## Что не трогать без причины

- `planner.valence_band_occupancy` и `devtools/verify_scratch_headroom.py` —
  runnable/offline-инструменты, не мёртвый код.
- `skynet/tests/test_dependency_contracts.py` фиксирует слои: `providers` не
  импортируют `store`/`reactor`/`react`/`cli`/`memory`/`self_improvement`/
  `supervisor`; `memory` не импортирует `store`; `store` не импортирует `reactor`;
  `judge_health` — чистый читатель; сторонние импорты объявлены в `pyproject.toml`;
  у каждого runtime-модуля есть путь импорта от точки входа (сироты ловятся;
  исключения `RUNNABLE_MODULES`: recall_ablation/recall_envelopes/recall_scorecard).
  Это падает билд.
- Runtime `SOUL.md`, `prompts/`, `skills/`, `state/` — живая начинка экземпляра,
  вне git; дефолты в `skynet/seeds/` (обычный старт `ensure_runtime_files` создаёт
  недостающие, clean-start `reset_runtime_files` пересоздаёт). `devtools/` —
  owner-обвязка, тоже вне git.
- Runtime `SOUL.md` авторитетен; `Architecture.md` не существует и не
  восстанавливается.

## Где смотреть

- `SOUL.md` — runtime identity (дефолт `skynet/seeds/SOUL.md`); `skills/*.md` —
  эталонные процедуры; `AGENTS.md` — этот runbook.
- Долговременный дом состояния — внутри чекаута:
  `state/{skynet.sqlite3,sessions.sqlite3,worktrees,backups,quarantine,...}`,
  `skills/`, `prompts/`, `SOUL.md` (всё gitignored). `SKYNET_STATE` default
  `state/skynet.sqlite3`, `SKYNET_WORKTREE_ROOT` — `state/worktrees`,
  `SKYNET_SKILLS_DIR` — `skills`. Шаблоны юнитов и rollback-скрипт берут state от
  `SKYNET_STATE`.
- `config/skynet.env.example` — все env-ручки с комментариями (числа — пример, не дефолты кода); `config/deploy/` — шаблоны юнитов и host-конфиги;
  `devtools/` — owner-обвязка (вне git).
- Клиенты: `skynet/clients/telegram/`, `skynet/clients/webui/`, общее —
  `skynet/clients/common/`; `skynet/core/` — выживание и gate (включая
  rollback-скрипты).
- Выходы прогонов и находки — вне репозитория (home для долговечного, `/tmp` для
  мусорного); места она выбирает сама.
