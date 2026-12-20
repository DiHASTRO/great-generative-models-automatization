"""Вариант A: прямой Tool Calling через chat.completions DeepSeek."""
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import ValidationError

from src.tools.review_tools import (
    AspectStatsArgs, get_aspect_stats,
    SearchReviewsArgs, search_reviews,
    CreateTicketArgs, create_support_ticket,
)


# ---------- JSON Schema описания инструментов ----------

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_aspect_stats",
            "description": "Возвращает статистику по аспекту (доставка, качество, цена, поддержка, упаковка, батарея) за последние N дней: число упоминаний, распределение тональности, среднюю уверенность.",
            "parameters": AspectStatsArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_reviews",
            "description": "Ищет отзывы по подстроке в тексте, опционально фильтруя по тональности. Возвращает до limit результатов.",
            "parameters": SearchReviewsArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_support_ticket",
            "description": "Создаёт тикет в поддержку для проблемного отзыва. Приоритет: low, medium, high.",
            "parameters": CreateTicketArgs.model_json_schema(),
        },
    },
]


TOOL_REGISTRY: dict[str, tuple[type, Callable]] = {
    "get_aspect_stats": (AspectStatsArgs, get_aspect_stats),
    "search_reviews": (SearchReviewsArgs, search_reviews),
    "create_support_ticket": (CreateTicketArgs, create_support_ticket),
}


# ---------- Обработчик вызовов ----------

def execute_tool(name: str, raw_arguments: str) -> dict:
    """Валидирует аргументы и вызывает инструмент. Возвращает результат или ошибку."""
    if name not in TOOL_REGISTRY:
        return {"error": f"unknown_tool: {name}"}
    ArgsModel, fn = TOOL_REGISTRY[name]
    try:
        parsed = json.loads(raw_arguments) if raw_arguments else {}
    except json.JSONDecodeError as e:
        return {"error": f"invalid_json_arguments: {e.msg}"}
    try:
        args = ArgsModel(**parsed)
    except ValidationError as e:
        return {"error": "validation_error", "details": e.errors()}
    try:
        return fn(args)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}


# ---------- Цикл Tool Calling ----------

@dataclass
class ToolCall:
    name: str
    arguments: str
    result: dict


@dataclass
class AgentRun:
    answer: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    iterations: int = 0
    latency_s: float = 0.0
    tokens_total: int = 0
    errors: list[str] = field(default_factory=list)


SYSTEM_PROMPT = """\
Ты — ассистент аналитика отзывов. У тебя есть инструменты для доступа к истории отзывов и создания тикетов.

Правила:
- Если вопрос требует данных (статистика, поиск отзывов, создание тикета) — вызывай соответствующий инструмент.
- Если вопрос общий и не требует данных — ответь по существу без вызова инструментов.
- После получения результата инструмента используй его в ответе.
- Если инструмент вернул error — сообщи об этом пользователю, не выдумывай результат.
"""


def run_agent(user_query: str, max_iterations: int = 6) -> AgentRun:
    """Цикл: LLM -> tool_calls -> результаты -> LLM ... до финального ответа."""
    from src.config import DEEPSEEK_MODEL
    from src.llm_client import client

    start = time.perf_counter()
    run = AgentRun(answer="")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]

    for _ in range(max_iterations):
        run.iterations += 1
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            reasoning_effort="none",
            temperature=0.0,
        )
        if response.usage:
            run.tokens_total += response.usage.total_tokens

        msg = response.choices[0].message
        assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}

        if msg.tool_calls:
            assistant_entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
            messages.append(assistant_entry)

            for tc in msg.tool_calls:
                result = execute_tool(tc.function.name, tc.function.arguments)
                if "error" in result:
                    run.errors.append(f"{tc.function.name}: {result['error']}")
                run.tool_calls.append(
                    ToolCall(name=tc.function.name, arguments=tc.function.arguments, result=result)
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False),
                })
            continue

        run.answer = msg.content or ""
        run.latency_s = time.perf_counter() - start
        return run

    run.answer = "Превышен лимит итераций."
    run.errors.append("max_iterations_reached")
    run.latency_s = time.perf_counter() - start
    return run
