# Project SkyNet — runbook для coding-агента

SkyNet — research-harness про **живущую** автономную систему: Reactor непрерывно
крутит цикл, LLM работает дискретными эпизодами (`stimulus -> reasoning -> tools ->
result`). Внешнего бенчмарка нет намеренно: критерий процедурный
(`verified_progress`). Не «чинить» отсутствие бенчмарка. Источник истины — код;
ссылки даны как `файл:символ`, а не `файл:номер`.

## Команды

- Только `.venv/bin/python`; системный интерпретатор без pytest. `requires-python
  >= 3.13`, deploy-venv — 3.14.
- Полный набор: `./scripts/test.sh` — **ruff → pyright → pytest**; `--coverage`
  добавляет отчёт. Это локальное зеркало self-improvement gate.
- Один тест: `.venv/bin/python -m pytest tests/test_run_split.py -q`; точечно —
  `.venv/bin/python -m pytest tests/test_x.py::test_y -q`.
- Весь pytest: `.venv/bin/python -m pytest -q` (~1585 тестов, число живое).
- ruff/pyright — **блокирующие** этапы gate. Дерево чистое, baseline нет: любой
  диагностик — регрессия. `pyright==1.1.413`; ruff line-length 160, `E501`
  выключен намеренно.
- Один тик: `.venv/bin/python -m skynet --once`. Сервис:
  `python -m skynet --interval 60`.
- Логи: `.venv/bin/python -m skynet logs --tier system|mandatory|advanced|verbose`
  (default `advanced`).

## Устройство

- Точки входа: `skynet/cli.py:main` (`skynet`, `python -m skynet`),
  `skynet/supervisor.py`, `skynet/react.py` (ReAct-эпизод),
  `skynet/reactor.py` (lifecycle), `skynet/store.py` (SQLite + схема),
  `skynet/providers/` (провайдеры), `skynet/telegram_bot.py`.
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

- Bash **читает** репозиторий, но не пишет в него: `policy.workspace_write_denial`
  — hard deny по цели команды (redirect/`cd` внутрь workspace). Правки кода —
  только через `propose_self_improvement`; прототипы — в scratch.
- `policy.ExecutionPolicy.allowed_roots()` = workspace + `SKYNET_SCRATCH_DIR`
  (default `/tmp/skynet-scratch`) + `SKYNET_SANDBOX_ROOTS` (`:` или `,`). Внешние
  корни доступны и на запись; репозиторий — только на чтение.
- Root — только через тул `sudo_exec` (`skynet/sudo_gate.py`): чтение логов идёт
  сразу, опасное отклоняется навсегда, остальное — вопрос владельцу в Telegram
  (`SKYNET_SUDO_APPROVAL_TIMEOUT`, 900 с), **молчание = отказ**. Разрешение на
  одну команду, не запоминается; метасимволы шелла снимают allowlist.
  `policy.sudo_denial` запрещает `sudo`/`doas`/`pkexec`/`su` внутри bash.
- Секреты — только `config/skynet.env` и `config/deploy.env` (gitignored, mode
  600). Не коммитить, не бэкапить внутри дерева.
- Деплой/рестарт — **только по явной команде владельца**. `scripts/deploy.sh`
  (первый запуск разворачивает всё, повторный — push + editable install +
  ре-рендер юнитов + restart), `scripts/rollback.sh <commit|tag>`,
  `scripts/sync.sh [--prune-worktrees]`.
- Пакет ставится editable с `[dev]`; юниты запускают `python -m skynet` из корня.
  Прод — `systemctl --user`-юниты аккаунта `service-account`; linger — ручное
  предусловие хоста.
- `skynet-revive.timer` каждые 30 минут поднимает носитель, если он не `active`.
  `/stop` в боте пишет `state/owner-park.json` до остановки, и таймер её не
  воскрешает; `/start` снимает стоянку. Не «чинить» это запретом stop.
- Каталог владельца — DAC `0700`; не ослаблять права и не выдавать ACL для
  `service-account`.

## Self-improvement gate

- Изменение кода durable только через `propose_self_improvement`; прямой
  коммит/правка main worktree не засчитывается.
- Gate: статические стадии + **ruff → pyright → pytest** из worktree.
  `GATE_SUITE_ENV_EXCLUSIONS` снимает provider-флаги и `SKYNET_MONEY_BOOST`,
  чтобы вердикт был по коду, а не по окружению сервиса.
- Warn once: правки `tests/`, `conftest.py`, `pyproject.toml`, `pytest.ini`,
  `tox.ini`, `setup.cfg` и warn-set (`GATE_PROTECTED_PATHS`:
  `self_improvement.py`, `planner.py`, `autonomous_planner.py`,
  `idea_archive.py`, `metrics.py`) не применяются с первого раза, а возвращают
  warning. Идентичная переподача (тот же `change_fingerprint`) проходит полный
  gate. Warning-worktree живёт до `SKYNET_WARNED_TTL_HOURS` (6 ч), при квоте
  `SKYNET_MAX_WORKTREES` (8) вытесняются самые старые, а не отказ.
- **Owner signoff** для путей полномочий (`OWNER_SIGNOFF_PATHS`: `scripts/*`,
  `skynet/checkpoints.py`, `skynet/sudo_gate.py`, `state/reboot-request.json`;
  плюс `deploy/` и `*.service|*.socket|*.timer`): предложение паркуется в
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
  репозитория). Не добавлять в git. `tests/test_gate_reads_the_working_tree.py`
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
- Сообщение владельца — observation `inbox_notification`, а не задача; организм
  сам решает и закрывает через `acknowledge_inbox(event_id, decision)`.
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
- Где это живёт: `handoff.ROADMAP_TASKS` (7 позиций повестки),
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
  `acknowledge_inbox`, `read_inbox`, `sudo_exec`, `memory`
  (`search/remember/forget/pin/unpin/correct`), `record_plan`; при наличии
  `<root>/.git` — `propose_self_improvement`, `request_rollback`.
- Сенсоры MCP подключаются через `SKYNET_MCP_<NAME>_COMMAND`; в примере DDG,
  Playwright, arXiv, GitHub. Playwright выключен
  `SKYNET_MCP_PLAYWRIGHT_DISABLED=1` — это парковка, не удаление. GitHub
  запускается `--read-only --toolsets=repos,git,issues`.
- Системный промпт перечисляет сенсоры динамически (`SENSES`); не дублировать это
  второй зашитой копией. Блока `WORKSPACE` нет: репозиторий read-only, а работа
  идёт в корнях, которые открывает рантайм.
- Скиллы — файлы `skills/<имя>.md`: в промпт идёт индекс (имя + одна строка),
  тело отдаёт тул `skill` (`list|read`). `README.md`, `_`-файлы и дотфайлы — не
  скиллы. Длинная процедура — в файл, не в память.
- Бот — интерфейс: `/status` — карточка «сейчас» (`status_card.py`), `/metrics`
  — срез за окно; кнопки вопросов и разрешений на root идут через callback,
  принимаются только от владельца. Автологи прогонов в Telegram выключены
  (`SKYNET_RUN_LOGS_TO_TELEGRAM=0`); `/logs` рендерит по запросу.
- Холодный старт не исполняет бэклог: без `state/telegram-offset.json` бот
  подтверждает старые апдейты (`getUpdates(offset=-1)`) и начинает «с этого
  момента».
- WebUI — read-only окно владельца в LAN: `skynet/webui.py` (stdlib, без
  зависимостей) отдаёт дерево циклов (`skynet/session_view.py`): **сессия = цикл**,
  граница — событие `checkpoint`; внутри подвкладки Plan/Build/Memory/Checkpoints.
  Читает **архив** (`state/sessions.sqlite3`), а не живой стор: тот ограничен
  ретенцией (транскрипт живёт 200 прогонов, event_log — сутки), архив же вечен.
  Архив — append-only зеркало session-таблиц, его пишет **реактор** в
  `_project_session_archive` (каждый цикл, инкрементально, идемпотентно;
  `SKYNET_SESSION_ARCHIVE` переопределяет путь, пусто/off выключает). Веб-сервис —
  пэр бота (`deploy/skynet-webui.service.in`, тот же юнит-механизм). Доступ — сеть,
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
  пишет бот, так что бот и страница суть два окна одной переписки, а текст
  сообщений организма рендерит `outbox.render_outbox_message` (ровно как в
  Telegram), а отметку «прочитано» у сообщения владельца даёт событие
  `inbox_delivered_in_run` (его id попало в контекст прогона) — та же реакция, что
  в боте: 👀 ждёт → 👍 посмотрела. Время на inbox даёт колонка `created_at` (схема
  v18). `Prompts` — редактор промптов: **единственный источник — файлы `prompts/`**
  в корне (tracked; скаляры `<name>.txt`, повестка/памятки — `<name>.json`,
  `SOUL.md` — на месте). Дефолтов в коде нет: константы модулей
  (`model_contracts.SYSTEM`, `reactor.*`, `handoff.ROADMAP_TASKS/CANONICAL_MEMORIES`,
  `planner_contract.PLANNER_INSTRUCTION`) привязываются к файлам при импорте через
  `skynet/prompts.py`. «Применить» (одна кнопка, активна
  при правках): записать → **закоммитить** (`SkyNet WebUI`) → остановить реактор →
  поднять и проверить здоровье (если она была запущена; припаркованную не бужу —
  оверрайды валидируются сабпроцессом) → при провале `git revert` и откат. Статус —
  durable `state/webui-apply.json`. `Settings` — Stop/Start (owner-park), Clean Start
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

- `skynet/scheduler.py` — чистый scorer, никем не вызывается; второй планировщик
  из него делать нельзя.
- `skynet/recall_envelopes.py`, `recall_ablation.py`, `recall_scorecard.py` —
  runnable-модули (`python -m ...`), не мёртвый код: замороженный корпус и
  эталонные цифры. `planner.valence_band_occupancy` и
  `scripts/verify_scratch_headroom.py` — того же класса.
- `tests/test_dependency_contracts.py` фиксирует слои: `providers` не импортируют
  `store`/`reactor`/`cli`/`memory`; `memory` не импортирует `store`; `store` не
  импортирует `reactor`; `judge_health` — чистый читатель. Это падает билд.
- `mypy` и `pyflakes` не возвращать: pyright — единственный type-авторитет, `F`
  покрывает pyflakes.
- `SOUL.md` авторитетен; `Architecture.md` не существует и не восстанавливается.
  Никакой документ не нормативен, кроме `SOUL.md`.

## Где смотреть

- `SOUL.md` — identity. `skills/*.md` — процедуры. `AGENTS.md` — этот runbook.
- `docs/candidate_linkage_protocol.md` — дизайн-предложение по linkage новых
  memory-кандидатов.
- `config/skynet.env.example` — все env-ручки с комментариями; **числа в нём —
  боевой пример, не дефолты кода** (дефолты ниже: 3600/100/8192/50000/3900).
- `deploy/` — шаблоны юнитов; `scripts/` — деплой/откат/синк/тест;
  `state/` — runtime (gitignored). Выходы прогонов и находки — вне репозитория
  (home для долговечного, `/tmp` для мусорного); места она выбирает сама.
