import time
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

from pydantic import ValidationError

from src.llm_client import chat_json, responses_json_schema
from src.prompts import (
    EXTRACT_JSON_SCHEMA_SYSTEM,
    EXTRACT_USER_STRUCTURED,
    build_prompt_only_system,
)
from src.schema import ExtractionResult


@dataclass
class ModeResult:
    case_id: int
    mode: Literal["a", "b"]
    json_ok: bool
    pydantic_ok: bool
    latency_s: float
    tokens: int
    error: Optional[str] = None


def _run_one(mode: Literal["a", "b"], case_id: int, review_text: str) -> ModeResult:
    schema = ExtractionResult.model_json_schema()
    user = EXTRACT_USER_STRUCTURED.format(review_text=review_text)
    t0 = time.perf_counter()

    try:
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
    except RuntimeError as e:
        return ModeResult(
            case_id=case_id, mode=mode,
            json_ok=False, pydantic_ok=False,
            latency_s=time.perf_counter() - t0, tokens=0,
            error=str(e)[:300],
        )

    tokens = llm.usage["total_tokens"] if llm.usage else 0
    try:
        ExtractionResult(**llm.data)
        pydantic_ok, err = True, None
    except ValidationError as e:
        pydantic_ok = False
        err = str(e)[:300]

    return ModeResult(
        case_id=case_id, mode=mode,
        json_ok=True, pydantic_ok=pydantic_ok,
        latency_s=time.perf_counter() - t0,
        tokens=tokens, error=err,
    )


def compare_modes(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    results: List[ModeResult] = []
    for case in cases:
        for mode in ("a", "b"):
            results.append(_run_one(mode, case["id"], case["text"]))

    def agg(mode: str) -> Dict[str, float]:
        sub = [r for r in results if r.mode == mode]
        n = len(sub) or 1
        return {
            "json_ok_rate": sum(r.json_ok for r in sub) / n,
            "pydantic_ok_rate": sum(r.pydantic_ok for r in sub) / n,
            "avg_latency_s": sum(r.latency_s for r in sub) / n,
            "avg_tokens": sum(r.tokens for r in sub) / n,
        }

    return {
        "per_case": [r.__dict__ for r in results],
        "summary": {"a": agg("a"), "b": agg("b")},
    }
