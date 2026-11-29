import time
from dataclasses import dataclass, field
from typing import List, Literal, Tuple

from pydantic import ValidationError

from src.llm_client import chat_json, responses_json_schema
from src.prompts import (
    EXTRACT_FEEDBACK_TEMPLATE,
    EXTRACT_JSON_SCHEMA_SYSTEM,
    EXTRACT_USER_STRUCTURED,
    build_prompt_only_system,
)
from src.schema import ExtractionResult


FALLBACK = ExtractionResult(
    aspects=[],
    aspect_count=0,
    language="other",
    overall_tone="neutral",
    contains_complaint=False,
    notes="fallback: extraction failed after retries",
)


@dataclass
class RetryReport:
    attempts: int = 0
    errors: List[str] = field(default_factory=list)
    final_status: Literal["ok", "fallback"] = "ok"
    tokens_total: int = 0
    latency_total: float = 0.0


def _errors_to_str(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", []))
        lines.append(f"- {loc}: {err.get('msg', '')}")
    return "\n".join(lines) if lines else str(exc)


def _one_call(mode: Literal["a", "b"], user: str) -> Tuple[dict, int, str]:
    schema = ExtractionResult.model_json_schema()
    if mode == "a":
        llm = chat_json(
            build_prompt_only_system(schema), user,
            retries=0, reasoning_effort="none",
        )
    else:
        llm = responses_json_schema(
            EXTRACT_JSON_SCHEMA_SYSTEM, user, schema, "extraction",
            retries=0, reasoning_effort="none",
        )
    tokens = llm.usage["total_tokens"] if llm.usage else 0
    return llm.data, tokens, llm.raw_text


def extract_with_retry(
    review_text: str,
    *,
    mode: Literal["a", "b"] = "b",
    max_retries: int = 2,
) -> Tuple[ExtractionResult, RetryReport]:
    """1 первичная попытка + max_retries повторных. При исчерпании — FALLBACK."""
    report = RetryReport()
    t0 = time.perf_counter()
    base_user = EXTRACT_USER_STRUCTURED.format(review_text=review_text)
    user = base_user

    for attempt in range(1, max_retries + 2):
        report.attempts = attempt
        try:
            data, tokens, raw = _one_call(mode, user)
            report.tokens_total += tokens
        except RuntimeError as e:
            msg = f"attempt {attempt}: {type(e).__name__}: {str(e)[:200]}"
            report.errors.append(msg)
            user = base_user + (
                f"\n\nПредыдущая попытка завершилась ошибкой: {str(e)[:200]}\n"
                "Верни валидный JSON по схеме."
            )
            continue

        try:
            result = ExtractionResult(**data)
            report.final_status = "ok"
            report.latency_total = time.perf_counter() - t0
            return result, report
        except ValidationError as e:
            err_str = _errors_to_str(e)
            report.errors.append(f"attempt {attempt}: {err_str}")
            user = base_user + "\n\n" + EXTRACT_FEEDBACK_TEMPLATE.format(
                previous=raw[:1000], errors=err_str,
            )

    report.final_status = "fallback"
    report.latency_total = time.perf_counter() - t0
    return FALLBACK, report
