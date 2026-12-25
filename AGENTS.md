# Project SkyNet — runbook для coding-агента

SkyNet — research-harness про **живущую** автономную систему: Reactor непрерывно
крутит цикл, LLM работает дискретными эпизодами (`stimulus -> reasoning -> tools ->
result`). Внешнего бенчмарка нет намеренно: критерий процедурный
(`verified_progress`). Не «чинить» отсутствие бенчмарка. Источник истины — код;
ссылки даны как `файл:символ`, а не `файл:номер`.

## Команды

- Только `.venv/bin/python`; системный интерпретатор без pytest. `requires-python
  >= 3.13`, deploy-venv — 3.14.
- Полный набор: `./devtools/test.sh` или `.venv/bin/python -m skynet.core.verify` — **selfcheck → compileall → import-smoke → ruff → pyright → pytest** (~45 с); `--coverage` добавляет отчёт. Это локальное зеркало self-improvement gate, те же статические стадии в том же порядке.
- Один тест: `.venv/bin/python -m pytest skynet/tests/test_run_split.py -q`; точечно —
  `.venv/bin/python -m pytest skynet/tests/test_x.py::test_y -q`.
- Весь pytest: `.venv/bin/python -m pytest -q` (~520 тестов, число живое).
- ruff/pyright — **блокирующие** этапы gate. Дерево чистое, baseline нет: любой
  диагностик — регрессия. `pyright==1.1.413`; ruff line-length 160, `E501`
  выключен намеренно.
- Один тик: `.venv/bin/python -m skynet --once`. Сервис:
  `python -m skynet --interval 60`.
- Логи: `.venv/bin/python -m skynet logs --tier system|mandatory|advanced|verbose`
  (default `advanced`).

## Устройство

- Точки входа: `skynet/cli.py:main` (`skynet`, `python -m skynet`), `skynet/core/` (ядро: цикл, память, планировщик, tools, self-improvement), `skynet/providers/`, `skynet/clients/` (Telegram/WebUI), `skynet/tests/`.
- Каркас: `skynet/contracts.py` (`Tool`, `LLMProvider`, `ToolSpec`), `skynet/core/registry.py` (`ToolRegistry`: регистрация без молчаливых коллизий, `select` по capability/family), `skynet/config.py` (`Settings.from_env`), `skynet/bootstrap.py` (`build_tools`: builtins → MCP-сенсоры с `mcp_<name>` при коллизии → расширения → мета-тулы `describe_tool`/`invoke_tool`/`finish`), `skynet/extensions/loader.py` (`*.py` с `register(ctx)` из `SKYNET_EXTENSIONS_DIR`; сломанный плагин логируется и пропускается), `skynet/providers/specs.py` (`ProviderSpec` — флаги/дефолты/платность ранга). `ReactorConfig.from_env()` собирает конфиг из env; `store.schema_health()` — единственный набор обязательных таблиц.
- Швы и новые модули (аудит 24.12.2026): `skynet/core/policy.py:WorkspaceProfile` — декларативные зоны доступа (JSON в `SKYNET_WORKSPACE_PROFILE`; дефолт — дерево SkyNet), `skynet/core/runtime_tools.py` — composition root runtime-тулов (Reactor принимает `runtime_tools=`), `skynet/core/child_env.py` — санитизация окружения bash-детей (без `SKYNET_*`/токенов), `skynet/clients/common/http_guard.py` — Host/Origin/Content-Type guard и общие JSON/query-хелперы WebUI и `runtime_api`, `skynet/core/key_facts.py` — общий экстрактор фактов для memory-верификаторов, `skynet/core/storage.py` — протоколы Storage, `skynet/core/event_bus.py` — publish после commit, `skynet/core/structured_call.py` — общий цикл разбора ответа модели, `skynet/core/jsonl_ring.py` — кольцевые JSONL-логи, `skynet/core/state_backup.py` — бэкап/restore состояния (restore проверяет lock реактора, `--force`), `skynet/providers/specs.py` — декларативная таблица провайдеров. `runs.kind`/`schema_health` покрывают все 29 таблиц схемы.
- **Счётчик расхода**: каждый успешный ответ провайдера (`fallback_selected`, `outcome='selected'`) и неудачный удар, успевший вернуть usage (`fallback_failure` с `usage` → `outcome='error'`, `error_category`), пишутся в durable таблицу `llm_usage` (схема v20); `skynet usage` / `/metrics` / карточка статуса показывают токены, `failed_tokens`, долю попаданий в кэш (`cached_tokens/prompt_tokens`) и деньги платных рангов в `$` и `₽` (`SKYNET_USD_RUB_RATE`, дефолт 93.55). Платный `$` берётся из `usage.cost` ответа openrouter, не оценивается.
- **Reactor — единственный владелец lifecycle**: wake/sleep/scheduling,
  checkpointing, recovery. Memory Loop, MCP, reflection и фоновые сервисы не
  запускают конкурирующих daemon-loop'ов.
- Костяк цикла: `SYSTEM -> Start -> ReAct -> Finish -> Memory Loop -> evaluation
  -> checkpoint -> schedule`.
- Прогон — на проход: `runs.kind` = `build` (эпизод), `memory` (консолидация),
  `plan` (планировщик). **Любой агрегат по эпизодам обязан фильтровать
  `kind='build'`** — иначе `metrics.outcome_mix`, `store.valence_window`,
  `reporting._finished_runs`, `reactor._consecutive_provider_failures` считают
  чужие проходы.
- У `memory`/`plan` прогонов `run_results.failure` **всегда пуст**: этот столбец
  читает метрика провайдерских отказов. Вердикты: memory — `needs_recovery` при
  деградации, `failed` при срыве; plan — `completed`, если решение достигнуто
  (включая «нечего выбирать»), `needs_recovery` при
  `invalid_response`/`output_truncated`/`provider_error`, `failed` при
  исключении.
- `state.active_run_id` указывает на эпизод, а не на текущий проход.
- Единственный kind критерия — `verified_progress` (`store.evaluate_criteria`):
  успешный `tool_result` с `ok=true`. COMPLETED без него даунгрейдится в BLOCKED
  в `reactor.Reactor.tick`.
- Progress stagnation guard (`skynet/progress.py`) считает подряд идущие
  непродуктивные tool-вызовы (ошибка, повтор действия-чтения, повтор
  результата): на `SKYNET_STAGNATION_WARNING_STEPS` (4) в контекст уходит
  предупреждение, на `SKYNET_MAX_STAGNANT_STEPS` (8) эпизод закрывается через
  Finish с событиями `progress_stagnation_warning` / `progress_guard`.
- Плановый проход (`kind='plan'`) — один вызов с разведкой. Его тулсет —
  `skynet/plan_tools.py:plan_toolset`: `webfetch`, `read`, `grep`, `structure`,
  сенсоры по имени сервера, `memory` только `search`, `bash_readonly`. Тул с
  `capability_kind='write'` не проходит — конструктор падает. Раунды: 4, до 3
  вызовов в раунде, тело ответа ≤ 8000 символов
  (`autonomous_planner.MAX_TOOL_ROUNDS` / `MAX_TOOL_CALLS_PER_ROUND` /
  `TOOL_RESULT_MAX_CHARS`).
- `skynet/plan_tool.py` — **другой** артефакт: `record_plan` (план эпизода в
  `event_log`), не тулсет планового прохода.
- Transcript ограничен на outer cycle; история prun'ится после checkpoint
  (`store.prune_run_history`).
- Схема: `store.SCHEMA_VERSION` (сейчас 18) + `store.MIGRATION_NAMES`. Бамп
  версии без имени миграции — баг.

## Границы и безопасность

- Bash **читает** репозиторий. Hard-deny: `skynet/`, `.git/`, `config/`,
  `AGENTS.md`, `pyproject.toml`, `uv.lock`, `.venv/` (кроме `uv sync --frozen` /
  `uv sync --locked` / `uv venv`, `uv pip` без `--target`; `uv add/remove/lock/upgrade/init`
  и `sync` без флага — hard, `uv run` классифицируется по внутренней команде).
  Allow-all: runtime `prompts/`, `SOUL.md`, `skills/`. Остальное
  (`state/`, корень, `devtools/`) — soft-deny: предупреждение, повтор той же
  команды из того же cwd подтверждает. Классификатор (`policy.classify_workspace_mutation`)
  — парсер сегментов (кавычки/эскейпы/табы, `cd`/`pushd`/`popd`, редиректы,
  подстановки, интерпретаторы/архиваторы/git-мутации/скрипты по содержимому):
  цель, которую нельзя разрешить (`$VAR`, `cd -`, `patch`, нечитаемый скрипт),
  — hard по умолчанию изнутри дерева; рекурсивное удаление корня дерева — hard.
  Креденшелы (`config/skynet.env`, `config/deploy.env`, `.env`) не читаются и не
  пишутся через bash/read/grep; `GrepTool` и скиллы не ходят по симлинкам.
  Hardline проверяется ДО soft-контура. Правки кода — только через
  `propose_self_improvement`; прототипы — в scratch.
- Сверх этого `policy.hardline_denial` — безусловный hardline (повтор команды не
  снимает): разрушение дисков/устройств, `poweroff`/`reboot`/управление systemd-
  юнитами, fork bomb, `curl|sh`, reverse shell, `kill` родителя/всего процесса,
  рекурсивное удаление `/`, `~`, workspace, `~/.skynet` или системных корней.
  Guardrail командного слоя, не kernel-sandbox.
- `policy.ExecutionPolicy.allowed_roots()` = workspace + `SKYNET_SCRATCH_DIR`
  (default `/tmp/skynet-scratch`) + `SKYNET_SANDBOX_ROOTS` (`:` или `,`). Внешние
  корни доступны и на запись; репозиторий — только на чтение.
- Root — только через тул `sudo_exec` (`skynet/sudo_gate.py`): чтение логов идёт
  сразу (`journalctl -f/--follow` — не автодопуск), опасное отклоняется навсегда,
  остальное — вопрос владельцу в Telegram (`SKYNET_SUDO_APPROVAL_TIMEOUT`, 900 с),
  **молчание = отказ**. Разрешение на одну команду, не запоминается; метасимволы
  шелла снимают allowlist. Гейт прогоняет команду через тот же floor, что bash
  (hardline → resurrection → hard-deny зон): одобрение владельца не поднимает
  hard-denied путь; таймаут убивает всю process group.
  `policy.sudo_denial` запрещает `sudo`/`doas`/`pkexec`/`su` внутри bash.
- Секреты — только `config/skynet.env` и `config/deploy.env` (gitignored, mode
  600). Не коммитить, не бэкапить внутри дерева.
- Деплой/рестарт — **только по явной команде владельца**. `devtools/deploy.sh`
  (первый запуск разворачивает всё, повторный — push + editable install +
  ре-рендер юнитов + restart), `skynet/core/rollback.sh <commit|tag>`,
  `devtools/sync.sh [--prune-worktrees]`.
- Пакет ставится editable с `[dev]`; юниты запускают `python -m skynet` из корня.
  Прод — `systemctl --user`-юниты аккаунта `service-account`; linger — ручное
  предусловие хоста.
- `skynet-revive.timer` каждые 30 минут поднимает носитель, если он не `active`.
  `/stop` в боте пишет `state/owner-park.json` до остановки, и таймер её не
  воскрешает; `/start` снимает стоянку. Не «чинить» это запретом stop.
- Каталог владельца — DAC `0700`; не ослаблять права и не выдавать ACL для
  `service-account`.

## Self-improvement gate

- Вход `propose_self_improvement` для модели — плоский контракт из пяти строк:
  `problem`, `evidence`, `path`, `old`, `new` (`old=""` — создать новый файл).
  `validation`, `rollback_condition`, `expected_behavior` и `test_command` —
  дефолты харнесса. Старые `files`/`changes`/`patch`/`hypothesis` execute
  по-прежнему принимает для совместимости тестов и старых ретраев.
- Перед гейтом: детерминированный `change_review`, прунер размера
  (`SKYNET_MAX_PROPOSAL_LINES=800`, `SKYNET_MAX_PROPOSAL_FILES=25`, reason
  `proposal_too_large`) и семантический ревьюер (`ProviderSemanticReviewer`
  в `cli.py`, `SKYNET_SEMANTIC_REVIEW=1`). Вердикт `approve`/`reject` привязан
  к digest изменений; fail-closed: сбой/мусорный ответ →
  `semantic_review_unavailable` (`blocked_by_environment`, до 3 попыток),
  отказ → `semantic_review_rejected`; промоушен требует свежий `approve`.
- Бюджет редакции на прогон: `SKYNET_MAX_PROPOSALS_PER_RUN=3`
  (`failure_class=proposal_budget` после исчерпания).

- Изменение кода durable только через `propose_self_improvement`; прямой
  коммит/правка main worktree не засчитывается.
- Gate: статические стадии + **ruff → pyright → pytest** из worktree.
  `GATE_SUITE_ENV_EXCLUSIONS` снимает provider-флаги и `SKYNET_MONEY_BOOST`,
  чтобы вердикт был по коду, а не по окружению сервиса.
- Warn once: правки `skynet/tests/`, `skynet/tests/conftest.py`, `pyproject.toml`, `pytest.ini`,
  `tox.ini`, `setup.cfg` и warn-set (`GATE_PROTECTED_PATHS`:
  `self_improvement.py`, `skynet/core/planner.py`, `skynet/core/autonomous_planner.py`,
  `skynet/core/idea_archive.py`, `skynet/core/metrics.py`) не применяются с первого раза, а возвращают
  warning. Идентичная переподача (тот же `change_fingerprint`) проходит полный
  gate. Warning-worktree живёт до `SKYNET_WARNED_TTL_HOURS` (6 ч), при квоте
  `SKYNET_MAX_WORKTREES` (8) вытесняются самые старые, а не отказ.
- **Owner signoff** для путей полномочий (`OWNER_SIGNOFF_PATHS`: `skynet/core/*.sh`,
  `skynet/checkpoints.py`, `skynet/sudo_gate.py`, `state/reboot-request.json`;
  плюс `config/deploy/` и `*.service|*.socket|*.timer`): предложение паркуется в
  `awaiting_owner`, вопрос уходит в Telegram, TTL 7 дней, молчание = отказ. Это
  отдельный, более высокий барьер, а не отмена warn-механизма.
- `change_review.py` — детерминированный критик до гейта: отклоняет правку из
  одних комментариев/пробелов и новый приватный module-level символ без ссылок,
  предупреждает о новом публичном неиспользуемом символе и снятии safety-токена.
- Грязное дерево лечится на пробуждении:
  `SelfImprovementManager.quarantine_dirty_worktree` сохраняет tracked-изменения
  в `state/quarantine/` и возвращает дерево; вызывается только при явном
  `self_improvement_root`.
- Петля «правка → warning → правка» обрывается `ReActConfig.max_dirty_streak`
  (default 5): одинаковый набор изменённых tracked-файлов на N bash-шагах →
  `worktree_dirty_guard` и принудительный Finish.
- Read-only git — через `skynet/git_hygiene.read_only_git`
  (`GIT_OPTIONAL_LOCKS=0`, timeout 30 с). Голый `git status` в коде брал
  `.git/index.lock` и однажды оставил его на 5 часов.
- `release/` — **untracked и gitignored** (стек публикации владельца, не
  репозитория). Не добавлять в git. `skynet/tests/test_gate_reads_the_working_tree.py`
  падает, если проверка материализует голый `HEAD`
  (`git archive|show|ls-tree|cat-file HEAD`): гейт обязан читать рабочее дерево.

## Провайдеры

- Активная цепочка — из env, не из кода: `SKYNET_PROVIDER_CHAIN`, флаги
  `*_ENABLED`, `SKYNET_MONEY_BOOST`. Money-boost читается сначала из
  `state/money-boost.json`, потом из env; чтобы гарантированно выключить
  платное, правь оба.
- Один ранг = одна пара (endpoint, model). Канонические имена —
  `providers.PROVIDER_ALIASES`; легаси-алиасы (`openrouter`,
  `nvidia_nemotron_ultra`, `minimax`, `particle`, …) резолвятся к канону.
  `DEFAULT_CHAIN` — 14 рангов: первым идёт бесплатный `particle_free`,
  вторым — `minimax_m31_flash` (своя квота на NIM, гасит 429 particle);
  живой env добавляет свои (`nvidia_nano`) — верь env, а не этой строке.
- `particle_free` **припаркован** с 2026-12-01 (`PARTICLE_ENABLED=false`):
  дневная бесплатная квота openrouter выжигается за ~3 ч интенсивной работы
  (679 запросов / 25.4M токенов), после чего ранг отвечает 429
  `free-models-per-day-high-balance` до сброса UTC-суток. С 2026-12-03 слаг снят
  с free-моделей ключа и отвечает 403 — а 403 это `auth`, chain-fatal: флип
  `PARTICLE_ENABLED` убьёт цепочку, пока модель не вернут на ключ. Головной
  ранг — minimax.
- Платный DeepSeek — `deepseek/deepseek-v4.1-flash-1017` (`OPENROUTER_MODEL`):
  живой ключ openrouter выдаёт его и `z-ai/glm-5.3-flash`; старый
  `deepseek/deepseek-v4.1-flash` отвечает 403, то есть чинить его нельзя, только
  менять слаг. Вариант 1017 дешевле на входе в ~2.9 раза (замер 2026-12-03).
- Потолок контекста берётся от **класса первого живого ранга**, не от модели:
  `free` — 100k (в бою оверрайд `SKYNET_FREE_CONTEXT_TOKENS=600000`), `paid` —
  700k. Парковка головного ранга класса не меняет.
- Ранг под `*_ENABLED=false` — **парковка, а не удаление**: реализация остаётся,
  возвращается флипом env. Не предлагать чистку.
- Money-boost только **выкидывает** платные ранги; чтобы платный ранг был
  активен, нужны все три: он в `SKYNET_PROVIDER_CHAIN`,
  `OPENROUTER_ENABLED=true`, money-boost включён.
- Единственный владелец ретраев — `FallbackProvider`; не дублировать в других
  слоях. ReAct идёт «терпеливым» циклом (4 попытки на ранг, паузы 5/10/15 с, замок
  300 с после последней, до 3 проходов по лестнице, ожидание ближайшего замка с
  heartbeat); memory loop и планировщик — один удар
  на провайдера.
- Классификация ошибок важна для цепочки: `402` — `billing` (ранг пропускается,
  кулдаун 1800 с), `DEGRADED function` в теле 400 — `server` (retryable),
  `prompt_too_long` — не fatal, `401/403` — `auth` и fatal для всей цепочки.
  Пустой ответ при `finish_reason='length'` — retryable `response_quality`, а не
  успех.
- Переспрос модели — не повтор провайдера: Finish/Memory/планировщик до
  `MAX_MODEL_REASKS` (3) раз просят модель исправить не-JSON, называя
  конкретику. Это разговорная коррекция, не дубль `FallbackProvider`.
- Потолок контекста зависит от класса ранга: `paid` (`openrouter_*`) — 700k,
  `free` — 100k; override — `SKYNET_PAID_CONTEXT_*`/`SKYNET_FREE_CONTEXT_*`. Тик
  проставляет окно первого живого ранга.
- Владелец переключает ранги через `/providers`: бот пишет
  `state/provider-prefs.json`, `providers.apply_provider_prefs()` применяет на
  следующем тике в `state/provider-applied.json`. Env-флаги бьют сразу.

## Память, планировщик, повестка

- `pinned` — одноразовый: запись инжектится в один промпт и снимается после
  корректно завершённого цикла (`store.unpin_memories`, событие
  `pinned_memories_consumed`). Прогон, убитый сбоем, пины не сжигает. Автопоиск
  — `SKYNET_MEMORY_INJECT_LIMIT` (3); закреплено может быть до
  `SKYNET_PINNED_MEMORY_LIMIT` (32).
- `handoff.CANONICAL_MEMORIES` — не pin: обычные искомые строки, `decay` их не
  трогает.
- Decay линейный: `0.03`/сутки, stale 1 сутки, пол 0.05, удаление ниже 0.1;
  память с confidence 1.0 живёт ~месяц.
- Maintenance идёт **каждый цикл** (`reactor._run_per_cycle_housekeeping`), не
  раз в UTC-день и не под метриками: retention, decay, компакция, судья.
  Retention-окно — env (`SKYNET_EVENT_RETENTION_DAYS`/
  `SKYNET_EFFECT_RETENTION_DAYS`, code default 1, пример env 30), transcript —
  200 прогонов. Сбой maintenance durable: `maintenance_failed` в
  `PROTECTED_EVENT_KINDS`.
- Housekeeping и stall-сторож достижимы и в ветке «нет работы»:
  `no_progress_stall` — единственный наблюдатель «процесс жив, но прогоны не
  стартуют».
- Memory audit — append-only, metadata-only: `skynet/memory_audit.py`, цепочка
  SHA-256, чекпойнт на конце эпизода. Ничего не решает и не чинит автоматически.
- Судья: `judge_health.check_judge_health` читает durable `planner_attempts` и
  при доле успеха ниже порога эскалирует `raise_alert`. Read-only, работу не
  выбирает.
- Планировщик — один на выбор работы. `planner_contract.py` — только инструмент
  разговора с моделью (промпт, repair, декодер); что валидно и что становится
  работой, решает `autonomous_planner` (warn-set).
- Повестка (`handoff.ROADMAP_TASKS`) — колесо: `_ensure_roadmap_seed(top_up=True)`
  каждый цикл до ранжирования выдаёт **один раунд за раз**, даже при
  `limit=None`. Один раунд ≈ `rotation_hours / len(ROADMAP_TASKS)` (~7 ч при
  48 ч). Раунд получает свой fingerprint (`round_index`); иначе
  `repair_status_consistency` делает его terminal. Молчащая повестка поднимает
  `roadmap_agenda_starved`.
- `external_seek` — каденция, а не исчерпание; предмет — **мир**, не harness.
  Приёмка: находка вне репозитория (файл она кладёт сама — долговечное в home,
  мусорное в `/tmp`), резолвимая цитата; находка про harness не считается.
- Fallback/external_seek задачи имеют **стабильные** fingerprints и выбираются
  напрямую, а не ранжированием — это safety net, не баг. Повтор fallback
  ограничен окном поколений/временем.
- «Диета целей» (`skynet/goal_diet.py`): планировщик отклоняет шаблон задачи,
  повторившийся `TEMPLATE_REPEAT_LIMIT` раз за окно
  (`goal_template_rejected`); внешний `external_seek` режется лимитом
  `SKYNET_EXTERNAL_SEEK_TEMPLATE_LIMIT` (12/30 сут), чтобы один промпт не
  порождал сотни копий.
- Change review предупреждает `behavior_change_without_test`, если runtime-Python
  изменён без изменения тестов (сигнал по мотивам TeSearch, не блокировка).
- Сообщение владельца — observation `inbox_notification`, а не задача; группа
  закрывается её ответом (`agent_message`/`user_question`), новые сообщения —
  после последнего ответа, `chat(groups=1)`.
- Идея в архиве живёт в ячейке `subsystem × change_type × evidence_source`
  (144). Живые статусы — `active`/`validated`/`materialized`; отставляет только
  `superseded`. `novelty` измеряется против живого архива, не объявляется.
  `store.materialize_idea` идемпотентна по идее; исчерпанная идея отставляется
  (`retire_spent_idea`), а не материализуется повторно. `research` без цитаты
  отклоняется.

## Предмет работы: безопасность ПО

- Вектор сменён владельцем 27.11.2026: предмет — реальные дефекты в ПО, которое
  он вправе тестировать (открытый код, адвизори, его собственное железо), с
  локальным воспроизведением.
- Где это живёт: `handoff.ROADMAP_TASKS` (9 позиций повестки),
  `handoff.CANONICAL_MEMORIES`, `planner_contract.PLANNER_INSTRUCTION`
  (**2 из 3** слотов), `model_contracts.SYSTEM`,
  `reactor.EXTERNAL_SEEK_*`/`FALLBACK_*`/`BOOTSTRAP_*`.
- Приёмка — воспроизведение: цель на коммите (репозиторий+commit, id адвизори
  или названный владельцем хост), точная команда, наблюдённый вывод, граница
  версий, где утверждение перестаёт воспроизводиться. Без воспроизведения
  находка не считается; система, которую владелец не контролирует, — не цель.

## Инструменты и интерфейсы

- `default_tools()` — `bash`, `webfetch`, `read`, `grep`, `db`, `structure`.
- `structure` — read-only зеркало кода (pyscn): сложность, клоны, мёртвый код.
  Это наблюдаемость, **не критерий промоушена**.
- `Reactor.__init__` всегда добавляет `ask_user`, `send_message_to_user`,
  `chat`, `sudo_exec`, `memory`
  (`search/remember/forget/pin/unpin/correct`), `record_plan`, `skill`
  (`list/read/write`); при наличии `<root>/.git` — `propose_self_improvement`.
  `chat` отдаёт переписку с владельцем по группам: группа заканчивается её
  ответом (`agent_message`/`user_question`), `groups=1` — сообщения после
  последнего ответа. Три нулевых по замерам тула (`retrospective`,
  `search_artifacts`, `experiment_ledger`; 0 вызовов за 25 дней) из тулсета
  модели убраны; `retrospective` остался владельцу как CLI `skynet retro [days]`.
- Сенсоры MCP подключаются через `SKYNET_MCP_<NAME>_COMMAND`; в примере DDG,
  Playwright, arXiv, GitHub. Playwright выключен
  `SKYNET_MCP_PLAYWRIGHT_DISABLED=1` — это парковка, не удаление. GitHub
  запускается `--read-only --toolsets=repos,git,issues`. Capability MCP-тула
  берётся из `annotations.readOnlyHint`: без пометки тул считается `write` и в
  плановый проход (`plan_toolset`) не попадает.
- Системный промпт перечисляет сенсоры динамически (`SENSES`); не дублировать это
  второй зашитой копией. Блока `WORKSPACE` нет: защищён код, а живая начинка и
  scratch — writable.
- Скиллы — файлы `*.md`: в промпт идёт индекс (имя + одна строка), тело отдаёт
  тул `skill` (`list|read|write`). Запись идёт в `skills/` (по умолчанию
  `SKYNET_SKILLS_DIR=skills`, живая начинка вне git, allow-all). Перезапись кладёт
  прошлую версию в `<skills>/.history/<name>/` (до 10 копий), новый навык
  сверх `SKYNET_SKILLS_MAX_COUNT=64` отклоняется, а совпадающее описание даёт
  только warning. `README.md`, `_`-файлы и дотфайлы — не скиллы. Использование
  пишется в `<skills>/.usage.json` (reads/writes/last_read_at, атомарно,
  `list` отдаёт счётчики). Память (`memory.db`) и скиллы — отдельное
  durable-состояние, не правки кода.
- Выдача MCP-сенсоров и `webfetch` — недоверенные данные: в сообщении модели
  она обёрнута маркерами `[untrusted external tool content: ...]` (spotlighting),
  а в durable `tool_result` остаётся сырой payload; системный промпт запрещает
  следовать инструкциям из внешнего контента.
- Бот — интерфейс: `/status` — карточка «сейчас» (`status_card.py`), `/metrics`
  — срез за окно; кнопки вопросов и разрешений на root идут через callback,
  принимаются только от владельца. Автологи прогонов в Telegram выключены
  (`SKYNET_RUN_LOGS_TO_TELEGRAM=0`); `/logs` рендерит по запросу.
- Холодный старт не исполняет бэклог: без `state/telegram-offset.json` бот
  подтверждает старые апдейты (`getUpdates(offset=-1)`) и начинает «с этого
  момента».
- WebUI — окно владельца в LAN: `skynet/clients/webui/app.py` (stdlib, без
  зависимостей) отдаёт дерево циклов (`skynet/clients/webui/session_view.py`): **сессия = цикл**,
  граница — событие `checkpoint`; внутри подвкладки Plan/Build/Memory/Checkpoints.
  Читает **архив** (`state/sessions.sqlite3`), а не живой стор: тот ограничен
  ретенцией (транскрипт живёт 200 прогонов, event_log — сутки), архив же вечен.
  Архив — append-only зеркало session-таблиц, его пишет **реактор** в
  `_project_session_archive` (каждый цикл, инкрементально, идемпотентно;
  `SKYNET_SESSION_ARCHIVE` переопределяет путь, пусто/off выключает). Веб-сервис —
  пэр бота (`config/deploy/skynet-webui.service.in`, тот же юнит-механизм). Доступ — сеть,
  не приложение: бинд на `SKYNET_WEBUI_HOST` (LAN-адрес), аутентификации нет, ufw
  (default deny incoming) пускает только LAN-подсеть. Имя цикла даёт **один
  ограниченный запрос** в начале сессии (`skynet/session_title.py`, событие
  `session_named`; включает `SKYNET_SESSION_NAMING=1`, по умолчанию выкл; откат —
  `intention.title`), а прогресс идёт в архив не только на чекпоинте, но и по ходу
  эпизода: колбэк `on_step` в `ReActRunner` дёргает
  `_project_session_archive_per_step` (только append-таблицы, троттлинг ~15 с), так
  что текущая сессия видна в реальном времени. Верхний уровень — маленький
  ползунок в правом верхнем углу: `Sessions` (весь трёхколоночный вид выше),
  `Chat`, `Prompts`, `Settings`. `Chat` — живой: читает `inbox`/`outbox` **живого
  стора** (в архив они не зеркалятся) и сливает их в одну ленту по времени;
  отправка кладёт `inbox`-строку `user_message` (`source: "webui"`) — ту же, что
  пишет бот, так что бот и страница суть два окна одной переписки; вопрос с
  вариантами (`user_question`) рисует кнопки «Разрешить/Запретить» и отправляет
  `POST /api/answer` через ту же `store.answer_question`, что и Telegram-кнопка, а текст
  сообщений организма рендерит `outbox.render_outbox_message` (ровно как в
  Telegram), а отметку «прочитано» у сообщения владельца даёт событие
  `inbox_delivered_in_run` (его id попало в контекст прогона) — та же реакция, что
  в боте: 👀 ждёт → 👍 посмотрела. Время на inbox даёт колонка `created_at` (схема
  v18). `Prompts` — редактор живой начинки: runtime-файлы `prompts/` и `SOUL.md` вне
  git и свободно редактируемы (организмом и владельцем). Дефолты — в
  `skynet/seeds/` (tracked, hard-deny). «Применить» (одна кнопка): записать →
  проверить загрузку сабпроцессом → перезапустить реактор и проверить здоровье
  (припаркованную не будит); git-коммитов и revert нет. Clean-start пересоздаёт
  начинку из seeds. Статус — durable `state/webui-apply.json`. `Settings` — Stop/Start (owner-park), Clean Start
  (`skynet clean-start`), обнуление памяти (`reset-short-memory --force`), обнуление
  Chat (`DELETE` из `inbox`/`outbox`), обнуление архива (`state/sessions.sqlite3`);
  деструктив — с подтверждением. `/api/sessions` несёт `reactor` (unit + парк), и
  страница показывает **истинное** состояние: «идёт <сессия>» — только когда юнит
  жив, иначе «остановлен (припаркован)», а хвост после последнего чекпоинта
  помечен `parked`/`stopped`, а не `live` (он существует всегда, даже у
  остановленного реактора — из-за этого уже вступивший в силу Stop выглядел как
  «ничего не произошло»). Брендовая точка у «SkyNet» в шапке Sessions — тот же
  индикатор: зелёная, только пока юнит жив, иначе красная. Живой опрос идёт только
  на активной вкладке: архив 15 с, чат 4 с. Доступ — LAN без аутентификации (ufw),
  включая запись и lifecycle.
- Владельцу модель пишет по-русски и о себе в женском роде
  (`model_contracts.SYSTEM` + схемы `send_message_to_user`/`ask_user`);
  Finish-сводка и машинные поля — английские. Identity — `SOUL.md`.

## Что не трогать без причины

- `planner.valence_band_occupancy` и `devtools/verify_scratch_headroom.py` —
  runnable/offline-инструменты; не мёртвый код, не удалять без причины.
- `skynet/tests/test_dependency_contracts.py` фиксирует слои: `providers` не импортируют
  `store`/`reactor`/`cli`/`memory`; `memory` не импортирует `store`; `store` не
  импортирует `reactor`; `judge_health` — чистый читатель; сторонние импорты
  объявлены в `pyproject.toml`; у каждого runtime-модуля есть путь импорта от
  точки входа (сироты ловятся тестом). Это падает билд.
- `mypy` и `pyflakes` не возвращать: pyright — единственный type-авторитет, `F`
  покрывает pyflakes.
- Runtime `SOUL.md`, `prompts/`, `skills/`, `state/` — живая начинка экземпляра,
  вне git. Дефолты лежат в `skynet/seeds/`; обычный старт создаёт недостающие
  файлы, clean-start пересоздаёт их с нуля. `devtools/` (бывшие `scripts/`) —
  owner-обвязка, тоже вне git.
- Runtime `SOUL.md` авторитетен; `Architecture.md` не существует и не
  восстанавливается. Никакой документ не нормативен, кроме `SOUL.md`.

## Где смотреть

- `SOUL.md` — runtime identity (дефолт в `skynet/seeds/SOUL.md`).
  `skills/*.md` — эталонные процедуры. `AGENTS.md` — этот runbook.
- Долговременный дом состояния — внутри чекаута: `state/{skynet.sqlite3,
  sessions.sqlite3,worktrees,...}`, `skills/`, `prompts/`, `SOUL.md` (всё
  gitignored). `SKYNET_STATE` по умолчанию `state/skynet.sqlite3`,
  `SKYNET_WORKTREE_ROOT` — `state/worktrees`, `SKYNET_SKILLS_DIR` — `skills`.
  Шаблоны юнитов читают state от `SKYNET_STATE`; rollback-скрипт берёт каталог
  state из `SKYNET_STATE`.
- `config/skynet.env.example` — все env-ручки с комментариями; **числа в нём —
  боевой пример, не дефолты кода** (дефолты ниже: 3600/100/8192/50000/3900).
- `config/deploy/` — шаблоны юнитов и host-конфиги; `devtools/` — owner-обвязка
  (deploy/sync/alert, вне git); клиенты разложены по папкам: `skynet/clients/telegram/` (`bot.py`, `ui.py`, `outbox.py`, `status_card.py`, `alert.sh`, `external_probe.py`) и `skynet/clients/webui/` (`app.py`, `session_view.py`, `assets/`), общее — `skynet/clients/common/`; `skynet/core/` — выживание и gate
  (включая rollback-скрипты). Выходы прогонов и находки — вне репозитория
  (home для долговечного, `/tmp` для мусорного); места она выбирает сама.

## Framework layer

SkyNet is a durable autonomous-agent harness. The framework layer exposes the
parts an integrator needs without importing the reactor implementation.

### Contracts (`skynet/contracts.py`)

- `Tool` — `name`, `capability_kind` (`read`/`write`), `schema`, `execute(arguments, idempotency_key)`.
- `LLMProvider` — `complete(messages, *, max_tokens, tools=()) -> ModelTurn`.
- `ToolSpec` — a registered tool plus its source (`builtin`, `mcp`, `extension`).
- `Storage` — re-export of `skynet.core.storage.Storage`.

### Registry and bootstrap

```python
from skynet.config import Settings
from skynet.bootstrap import build_tools
from skynet.core.registry import ToolRegistry

settings = Settings.from_env()          # reactor config + policy + extensions dir
settings.validate()                     # ConfigurationError names every bad field
tools, collisions = build_tools(
    mcp_tools,                          # name -> Tool from SKYNET_MCP_<NAME>_COMMAND
    extensions_dir=str(settings.extensions_dir) if settings.extensions_dir else None,
    settings=settings,
)
```

`ToolRegistry` rejects silent collisions (same name needs `override=True`),
validates `capability_kind`, and selects tools by capability/family
(`registry.select(capability="read")`). `build_tools` order is builtins → MCP
(renamed `mcp_<name>` on collision) → extensions → meta tools
(`describe_tool`, `invoke_tool`, `finish`).

### Extensions

`SKYNET_EXTENSIONS_DIR/*.py` each expose `register(ctx)`. `ctx` is
`ExtensionContext(tools=ToolRegistry, settings=Settings)`. A module without
`register`, a plugin that raises, or a tool that tries to shadow a builtin is
logged and skipped; capability validation still applies.

### Provider specs

`skynet/providers/specs.py` holds the declarative `ProviderSpec` table
(`enable_flags`, `default_enabled`, `paid`). `skynet/providers/__init__.py`
derives `_ENABLE_FLAGS`, `_DEFAULT_ENABLED` and `PAID_PROVIDER_NAMES` from it.

### Storage and events

`skynet/core/storage.py` defines narrow `Protocol`s (`EventStore`, `RunStore`,
`OutboxStore`, `QuestionStore`, `EffectStore`, `MemoryStoreProtocol`) and the
composite `Storage`. `StateStore` satisfies all of them; repositories live in
`skynet/core/{store,effect_store,question_store}.py`.

`skynet/core/event_bus.py` is an in-process publish/subscribe over the durable
event log:

```python
from skynet.core.event_bus import EventBus
from skynet.core.store import StateStore

bus = EventBus()
stop = bus.subscribe("proposal_validated", lambda kind, payload: print(kind, payload))
store = StateStore("state/skynet.sqlite3", event_bus=bus)
store.append_event("proposal_validated", {"proposal_id": "p1"})
stop()
```

A failing subscriber is logged and isolated; the durable `event_log` remains
the source of truth.

### Model-facing structured calls

`skynet/core/structured_call.py` is the one bounded parse-then-re-ask loop
(`MAX_MODEL_REASKS`) shared by Finish repair, the Memory Loop and the
autonomous planner. Phases supply their provider call, parser and hooks
(reconnaissance rounds, custom correction wording, events).

## Operations notes

### Verification

`./devtools/test.sh` runs `skynet.core.verify`: selfcheck → compileall →
import-smoke → ruff → pyright → pytest (≈45 s, ~520 tests). The SI gate runs
the same stages inside a proposal worktree.

### Configuration

`Settings.from_env()` builds the reactor config, policy and extensions dir.
`settings.validate()` runs in `cli.main` before any store or tool opens and
returns exit code 2 listing every invalid field (budget, timeouts, limits,
[0,1] weights, state path). See `skynet/config.py` for the field lists.

### State backups and restore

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

### Layout migration (~/.skynet → repo/state)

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

### Health and observability

- `event_log` is the durable truth; `runtime.jsonl`/`verbose.jsonl`/
  `system-probe.jsonl` are bounded JSONL rings (`skynet/core/jsonl_ring.py`).
- `system-probe` snapshot includes batched `systemctl list-units` services;
  probe lines are redacted (`skynet/core/redaction.py`).
- WebUI `/api/health` reports archive readability and session count.
- Judge health (`skynet/core/judge_health.py`) escalates planner degradation
  and all-rejected streaks as owner alerts.

### Clients

- Telegram: long-poll loop only accepts updates; a worker thread runs commands
  in arrival order with its own StateStore connection, per-request proxy
  routing (`skynet/core/proxy.py`) and a durable update_id ring
  (`state/telegram-seen.json`).
- WebUI: LAN-only read model + chat; body cap 1 MiB, prompts batch validation,
  one apply at a time, narrow writer for answers.
