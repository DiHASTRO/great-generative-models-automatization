import json
from typing import Literal, Optional

from src.llm_client import chat_json
from src.models import ReviewAnalysis
from src.prompts import CLASSIFY_SYSTEM, CLASSIFY_USER
from src.retry import RetryReport, extract_with_retry
from src.schema import ExtractionResult


def _run_steps(
    review_text: str,
    *,
    mode: Literal["a", "b"] = "b",
    max_retries: int = 2,
) -> tuple[ReviewAnalysis, int, RetryReport, ExtractionResult]:
    extracted, report = extract_with_retry(
        review_text, mode=mode, max_retries=max_retries,
    )
    total_tokens = report.tokens_total

    aspects_json = json.dumps(
        [a.model_dump() for a in extracted.aspects],
        ensure_ascii=False, indent=2,
    )
    llm2 = chat_json(
        CLASSIFY_SYSTEM,
        CLASSIFY_USER.format(review_text=review_text, aspects_json=aspects_json),
        reasoning_effort="none",
    )
    if llm2.usage:
        total_tokens += llm2.usage["total_tokens"]

    result = ReviewAnalysis(**llm2.data)
    if report.final_status == "fallback":
        marker = " [Требуется ручная проверка: извлечение не удалось]"
        result = result.model_copy(
            update={"summary": (result.summary + marker).strip()}
        )
    return result, total_tokens, report, extracted


def analyze_workflow(
    review_text: str,
    *,
    mode: Literal["a", "b"] = "b",
    max_retries: int = 2,
) -> tuple[ReviewAnalysis, int, RetryReport]:
    result, tokens, report, _ = _run_steps(review_text, mode=mode, max_retries=max_retries)
    return result, tokens, report


def analyze_workflow_with_ticket(
    review_text: str,
    *,
    mode: Literal["a", "b"] = "b",
    max_retries: int = 2,
) -> tuple[ReviewAnalysis, int, RetryReport, Optional[dict]]:
    """Workflow ДЗ №2 + автоматическое создание тикета для негативных отзывов."""
    from src.tools.review_tools import CreateTicketArgs, create_support_ticket

    result, tokens, report, extracted = _run_steps(
        review_text, mode=mode, max_retries=max_retries,
    )
    ticket = None
    if result.overall_sentiment == "negative" and extracted.contains_complaint:
        ticket = create_support_ticket(CreateTicketArgs(
            review_text=review_text,
            priority="high",
            reason="auto: negative review with complaint",
        ))
    return result, tokens, report, ticket
