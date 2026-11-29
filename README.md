# Review Analyzer - Structured Outputs

ВЕСЬ КОД ЛЕЖИТ ТУТ: https://github.com/DiHASTRO/great-generative-models-automatization/tree/task_2

(ветка task_2 в репозитории)

## 1. Описание

Проект автоматического анализа пользовательских отзывов. На вход - текст отзыва, на выходе - структурированный результат: общая тональность, список аспектов с тональностью и цитатами, резюме, рекомендация для бизнеса.

Данная ветка содержит реализацию второго этапа курса: механизм структурированной генерации с валидацией и retry, интегрированный в workflow из первого этапа.

**Вход:** `review_text: str`.
**Выход:** `ReviewAnalysis` - общая тональность, аспекты, резюме, рекомендация.

## 2. Контекст

Workflow из первого этапа:

- **Шаг 1 - Extraction:** извлечение аспектов из отзыва.
- **Шаг 2 - Classify & Summarize:** определение тональности аспектов, общей тональности, генерация резюме и рекомендации.

В данной ветке шаг 1 (Extraction) переведён на структурированную генерацию с валидацией и retry. Шаг 2 не изменялся.

## 3. Схема данных

Реализация: `src/schema.py`, модель `ExtractionResult`.

### 3.1. Поля

`AspectRaw`:

| Поле | Тип | Ограничения |
|---|---|---|
| `name` | `str` | `min_length=2`, `max_length=50` |
| `quote` | `str` | `min_length=3`, `max_length=500` |
| `confidence` | `float` | `ge=0.0`, `le=1.0` |

`ExtractionResult`:

| Поле | Тип | Ограничения |
|---|---|---|
| `aspects` | `List[AspectRaw]` | уникальность по `name` (field_validator) |
| `aspect_count` | `int` | `ge=0`, `le=20`, равен `len(aspects)` (model_validator) |
| `language` | `Literal["ru","en","other"]` | - |
| `overall_tone` | `Literal["positive","negative","neutral","mixed"]` | - |
| `contains_complaint` | `bool` | - |
| `notes` | `Optional[str]` | `max_length=200`, по умолчанию `None` |

Обе модели: `extra="forbid"`.

Покрытие требований: 6 полей разных типов, 2 поля с `Literal`, 1 поле `Optional`, 5 ограничений через `Field`, `extra="forbid"`, один `field_validator` и один `model_validator`.

### 3.2. Что применяется на уровне провайдера

Проверено на двух провокациях (`adv_1`, `adv_2`): DeepSeek `json_schema` не strict. Даже при `strict: true` и всех полях в `required` модель вернула поле вне схемы (`recommendation`) и значение вне enum (`very_negative`).

**Гарантии провайдера:** синтаксически валидный JSON, наличие required-полей, типы верхнего уровня.

**Проверки только в Pydantic:** `additionalProperties`, `enum`, `min/max`, кастомные валидаторы.

## 4. Режимы генерации

Реализация: `src/structured.py`.

- **Режим A (Prompt-only):** Pydantic-схема вкладывается в system-промпт. Запрос через `chat.completions` с `response_format={"type": "json_object"}`, ответ валидируется через Pydantic.
- **Режим B (JSON Schema):** схема передаётся в `responses.create` через `text.format` с `type="json_schema"`.

Оба режима используют одну модель (`deepseek-v4-pro`), `temperature=0`, `reasoning_effort="none"`.

## 5. Retry

Реализация: `src/retry.py`, функция `extract_with_retry`.

Алгоритм:

1. Вызов LLM.
2. Парсинг JSON, валидация через `ExtractionResult`.
3. При `ValidationError` - формирование сообщения с предыдущим ответом и списком ошибок (`loc`, `msg`), повторный вызов.
4. Максимум 1 первичная + 2 повторных попытки.
5. При исчерпании - возврат fallback-объекта `ExtractionResult` (`aspects=[]`, `aspect_count=0`, `notes="fallback: extraction failed after retries"`).

`RetryReport`: `attempts`, `errors`, `final_status` (`ok` / `fallback`), `tokens_total`, `latency_total`.

## 6. Интеграция в workflow

`src/workflow.py`, функция `analyze_workflow`.

Шаг 1 вызывает `extract_with_retry`. В шаг 2 передаётся только валидный `ExtractionResult`. При `final_status="fallback"` в `summary` итогового `ReviewAnalysis` добавляется маркер «Требуется ручная проверка». Workflow не прерывается.
