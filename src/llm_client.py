import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

from openai import OpenAI, APIError, APITimeoutError, RateLimitError

from src.config import DEEPSEEK_API_KEY, DEEPSEEK_MODEL, BASE_URL


client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=BASE_URL, max_retries=0)


@dataclass
class LLMResult:
    data: Dict[str, Any]
    usage: Optional[Dict[str, int]] = None
    raw_text: str = ""
    attempts: int = 1


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    if not text or not text.strip():
        return None
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def _usage_chat(response: Any) -> Optional[Dict[str, int]]:
    if not response.usage:
        return None
    return {
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }


def _response_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text
    parts = []
    for item in getattr(response, "output", None) or []:
        for block in getattr(item, "content", None) or []:
            if getattr(block, "type", None) in ("output_text", "text"):
                t = getattr(block, "text", None)
                if t:
                    parts.append(t)
    return "".join(parts)


def _usage_responses(response: Any) -> Optional[Dict[str, int]]:
    u = getattr(response, "usage", None)
    if u is None:
        return None
    return {
        "prompt_tokens": getattr(u, "input_tokens", 0),
        "completion_tokens": getattr(u, "output_tokens", 0),
        "total_tokens": getattr(u, "total_tokens", 0),
    }


def chat_json(
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 2000,
    temperature: float = 0.0,
    retries: int = 2,
    reasoning_effort: Optional[str] = None,
) -> LLMResult:
    last_error: Optional[Exception] = None

    for attempt in range(1, retries + 2):
        try:
            kwargs: Dict[str, Any] = dict(
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                max_tokens=max_tokens,
                temperature=temperature,
            )
            if reasoning_effort == "none":
                kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
            elif reasoning_effort is not None:
                kwargs["reasoning_effort"] = reasoning_effort
            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content or ""
            parsed = _extract_json(content)
            if parsed is None:
                raise ValueError(f"Модель вернула не-JSON: {content[:300]!r}")
            return LLMResult(
                data=parsed,
                usage=_usage_chat(response),
                raw_text=content,
                attempts=attempt,
            )
        except (APIError, APITimeoutError, RateLimitError) as e:
            last_error = e
            if attempt <= retries:
                continue
            raise RuntimeError(
                f"Ошибка DeepSeek API после {retries + 1} попыток: {type(e).__name__}"
            ) from None
        except Exception as e:
            last_error = e
            if attempt <= retries:
                continue
            raise RuntimeError(f"Не удалось получить валидный JSON: {e}") from e

    raise RuntimeError(f"Не удалось выполнить LLM-вызов: {last_error}")


def responses_json_schema(
    system_prompt: str,
    user_prompt: str,
    schema: Dict[str, Any],
    schema_name: str,
    *,
    model: Optional[str] = None,
    max_output_tokens: int = 2000,
    temperature: float = 0.0,
    retries: int = 2,
    reasoning_effort: Optional[str] = None,
) -> LLMResult:
    last_error: Optional[Exception] = None
    model = model or DEEPSEEK_MODEL

    for attempt in range(1, retries + 2):
        try:
            kwargs: Dict[str, Any] = dict(
                model=model,
                instructions=system_prompt,
                input=user_prompt,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": schema_name,
                        "schema": schema,
                    }
                },
                max_output_tokens=max_output_tokens,
                temperature=temperature,
            )
            if reasoning_effort is not None:
                kwargs["reasoning"] = {"effort": reasoning_effort}
            response = client.responses.create(**kwargs)
            content = _response_text(response)
            parsed = _extract_json(content)
            if parsed is None:
                raise ValueError(f"Модель вернула не-JSON: {content[:300]!r}")
            return LLMResult(
                data=parsed,
                usage=_usage_responses(response),
                raw_text=content,
                attempts=attempt,
            )
        except (APIError, APITimeoutError, RateLimitError) as e:
            last_error = e
            if attempt <= retries:
                continue
            raise RuntimeError(
                f"Ошибка DeepSeek API после {retries + 1} попыток: {type(e).__name__}"
            ) from None
        except Exception as e:
            last_error = e
            if attempt <= retries:
                continue
            raise RuntimeError(f"Не удалось получить валидный JSON: {e}") from e

    raise RuntimeError(f"Не удалось выполнить LLM-вызов: {last_error}")
