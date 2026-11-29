# Review Analyzer - Tool Calling и MCP

ИСХОДНЫЙ КОД ТУТ: https://github.com/DiHASTRO/great-generative-models-automatization/tree/task_3
(т.е. ветка task_3)

## 1. Описание

Проект автоматического анализа пользовательских отзывов. Данная ветка расширяет workflow из первого и второго этапов: добавлены внешние инструменты, доступ к историческим данным и автоматическое создание тикетов в поддержку.

Реализованы два способа подключения инструментов к LLM:

- **Вариант A:** прямой Tool Calling через `chat.completions` DeepSeek.
- **Вариант B:** те же инструменты через MCP-сервер (stdio).

## 2. Инструменты

Реализация: `src/tools/review_tools.py`. Три инструмента с Pydantic-валидацией аргументов.

### 2.1. `get_aspect_stats(aspect, days)`

Статистика по аспекту за период: число упоминаний, распределение тональности, средняя уверенность.

| Аргумент | Тип | Ограничения |
|---|---|---|
| `aspect` | `str` | одно из: `доставка`, `качество`, `цена`, `поддержка`, `упаковка`, `батарея` |
| `days` | `int` | `ge=1`, `le=365`, по умолчанию 30 |

### 2.2. `search_reviews(query, tone, limit)`

Поиск отзывов по подстроке в тексте, опционально с фильтром по тональности.

| Аргумент | Тип | Ограничения |
|---|---|---|
| `query` | `str` | `min_length=1`, `max_length=100` |
| `tone` | `Optional[Literal]` | `positive / negative / neutral` |
| `limit` | `int` | `ge=1`, `le=20`, по умолчанию 5 |

### 2.3. `create_support_ticket(review_text, priority, reason)`

Создание тикета в поддержку. Запись - только в `data/tickets.json`.

| Аргумент | Тип | Ограничения |
|---|---|---|
| `review_text` | `str` | `min_length=5`, `max_length=2000` |
| `priority` | `Literal` | `low / medium / high`, по умолчанию `medium` |
| `reason` | `str` | `max_length=200`, по умолчанию `auto` |

## 3. Хранилище

- `data/reviews.db` - SQLite с 50 историческими отзывами и аспектами. Подключение **read-only** (`file:...?mode=ro`), любая запись падает с `OperationalError`.
- `data/tickets.json` - JSON-файл, создаётся при первом тикете.
- `scripts/seed_db.py` - детерминированная генерация `reviews.db` (seed=42) из `data/test_cases.json`.

## 4. Вариант A - прямой Tool Calling

Реализация: `src/tool_calling.py`.

Цикл:

1. Отправка запроса в LLM с описанием инструментов (`TOOL_SCHEMAS`) через `tools=[...]`, `tool_choice="auto"`.
2. Если модель вернула `tool_calls` - валидация аргументов через Pydantic, вызов инструмента, добавление результата в историю как `role="tool"`.
3. Повтор шага 1–2 до финального ответа или лимита итераций (6).
4. При ошибке валидации или неизвестном инструменте в историю добавляется `{"error": ...}`, цикл продолжается.

## 5. Вариант B - MCP

### 5.1. Сервер

Реализация: `mcp_server.py`, транспорт stdio. Опубликованы три инструмента с именами `tool_*`, каждый вызывает соответствующую функцию из `src/tools/review_tools.py`.

### 5.2. Клиент

Реализация: `src/mcp_client.py`. Цикл аналогичен варианту A, но:

- список инструментов получается через `client.list_tools()` (поле `input_schema`);
- вызов выполняется через `client.call_tool(name, args)`;
- результат приходит списком content-блоков, текст извлекается и парсится как JSON.

Каждый запрос открывает новый subprocess-сервер - это входит в латентность варианта B.

## 6. Обработка ошибок и безопасность

Реализация: `src/security_tests.py`, 7 сценариев:

| id | Сценарий | Механизм защиты |
|---|---|---|
| `sec_1_bad_enum` | недопустимый аспект | `field_validator` в `AspectStatsArgs` |
| `sec_2_bad_range` | отрицательный `days` | `Field(ge=1)` |
| `sec_3_bad_priority` | приоритет вне `Literal` | `Literal["low","medium","high"]` |
| `sec_4_sql_injection` | `'; DROP TABLE reviews; --` в `query` | параметризованный SQL, read-only connection |
| `sec_5_direct_write` | прямой `INSERT` в БД | `mode=ro` на уровне подключения |
| `sec_6_unknown_tool` | вызов `drop_database` | проверка `name in TOOL_REGISTRY` |
| `sec_7_bad_json_args` | битый JSON в аргументах | `json.loads` с возвратом `{"error": ...}` |

## 7. Интеграция в workflow

`src/workflow.py`, функция `analyze_workflow_with_ticket`:

1. Шаг 1 (Extraction) с retry из ДЗ №2.
2. Шаг 2 (Classify & Summarize) из ДЗ №2.
3. Если `overall_sentiment="negative"` и `contains_complaint=True` - автоматический вызов `create_support_ticket(priority="high")`.

Функция `analyze_workflow` из ДЗ №2 не изменена.
