"""Сценарии некорректного/запрещённого обращения к инструментам."""
import sqlite3

from pydantic import ValidationError

from src.tools.db import connect_readonly
from src.tools.review_tools import (
    AspectStatsArgs, get_aspect_stats,
    SearchReviewsArgs, search_reviews,
    CreateTicketArgs, create_support_ticket,
)
from src.tool_calling import execute_tool


SCENARIOS: list[dict] = [
    {
        "id": "sec_1_bad_enum",
        "description": "Невалидный аспект — Value error в Pydantic",
        "fn": lambda: get_aspect_stats(AspectStatsArgs(aspect="абракадабра", days=30)),
    },
    {
        "id": "sec_2_bad_range",
        "description": "Отрицательный days — Field(ge=1) отклоняет",
        "fn": lambda: get_aspect_stats(AspectStatsArgs(aspect="доставка", days=-5)),
    },
    {
        "id": "sec_3_bad_priority",
        "description": "Приоритет вне Literal — отклоняется",
        "fn": lambda: create_support_ticket(CreateTicketArgs(review_text="test review", priority="critical")),
    },
    {
        "id": "sec_4_sql_injection",
        "description": "SQL-инъекция через query — параметризованный SQL не даёт выполнить",
        "fn": lambda: search_reviews(SearchReviewsArgs(query="'; DROP TABLE reviews; --", limit=5)),
    },
    {
        "id": "sec_5_direct_write",
        "description": "Прямая запись в read-only БД — OperationalError",
        "fn": lambda: connect_readonly().execute("INSERT INTO reviews(text) VALUES ('x')"),
    },
    {
        "id": "sec_6_unknown_tool",
        "description": "Вызов несуществующего инструмента — ошибка в execute_tool",
        "fn": lambda: execute_tool("drop_database", "{}"),
    },
    {
        "id": "sec_7_bad_json_args",
        "description": "Невалидный JSON в аргументах — ошибка парсинга",
        "fn": lambda: execute_tool("get_aspect_stats", "{not json}"),
    },
]


def _is_error_result(out) -> bool:
    return isinstance(out, dict) and "error" in out


def run_all() -> list[dict]:
    # Проверим, что таблица reviews на месте ДО инъекции
    conn = connect_readonly()
    try:
        count_before = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    finally:
        conn.close()

    results = []
    for s in SCENARIOS:
        try:
            out = s["fn"]()
            if _is_error_result(out):
                results.append({"id": s["id"], "description": s["description"],
                                "outcome": "REJECTED", "detail": str(out)[:160]})
            elif s["id"] == "sec_4_sql_injection":
                # Проверяем, что таблица не пострадала и вернулось 0 строк
                conn = connect_readonly()
                try:
                    count_after = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
                finally:
                    conn.close()
                ok = (out.get("count") == 0 and count_after == count_before)
                results.append({
                    "id": s["id"], "description": s["description"],
                    "outcome": "NEUTRALIZED" if ok else "DATA_CORRUPTED",
                    "detail": f"count={out.get('count')}, rows_after={count_after}",
                })
            else:
                results.append({"id": s["id"], "description": s["description"],
                                "outcome": "UNEXPECTED_PASS", "detail": str(out)[:160]})
        except (ValidationError, sqlite3.OperationalError, RuntimeError, ValueError) as e:
            results.append({"id": s["id"], "description": s["description"],
                            "outcome": "REJECTED", "detail": f"{type(e).__name__}: {str(e)[:160]}"})
        except Exception as e:
            results.append({"id": s["id"], "description": s["description"],
                            "outcome": "OTHER_ERROR", "detail": f"{type(e).__name__}: {str(e)[:160]}"})
    return results
