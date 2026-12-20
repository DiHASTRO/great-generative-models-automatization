import json
from time import perf_counter


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def generate(messages):
    from src.config import DEEPSEEK_MODEL
    from src.llm_client import client

    start = perf_counter()
    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL, messages=messages, temperature=0,
        response_format={"type": "json_object"}, max_tokens=1200,
        extra_body={"thinking": {"type": "disabled"}}, timeout=90,
    )
    content = response.choices[0].message.content or ""
    return {
        "text": content,
        "tokens": response.usage.total_tokens if response.usage else None,
        "seconds": round(perf_counter() - start, 4),
    }
