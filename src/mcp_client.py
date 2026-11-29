import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters, stdio_client

from src.config import DEEPSEEK_MODEL
from src.llm_client import client
from src.tool_calling import SYSTEM_PROMPT, ToolCall, AgentRun


ROOT = Path(__file__).resolve().parent.parent
SERVER_PARAMS = StdioServerParameters(
    command="python",
    args=[str(ROOT / "mcp_server.py")],
    cwd=str(ROOT),
)


def _mcp_tools_to_openai(mcp_tools: list) -> list[dict[str, Any]]:
    """Конвертация MCP tool list в формат OpenAI function calling."""
    out = []
    for t in mcp_tools:
        out.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.input_schema or {"type": "object", "properties": {}},
            },
        })
    return out


async def run_agent_mcp(user_query: str, max_iterations: int = 6) -> AgentRun:
    """Тот же цикл, что в tool_calling, но инструменты выполняются через MCP."""
    start = time.perf_counter()
    run = AgentRun(answer="")

    # В Jupyter на Windows sys.stderr не имеет fileno(), что ломает subprocess.Popen.
    # Передаём явный файл как errlog.
    errlog = open(ROOT / "mcp_stderr.log", "w", encoding="utf-8")
    try:
        transport = stdio_client(SERVER_PARAMS, errlog=errlog)
        async with Client(transport) as mcp_client:
            mcp_tools = await mcp_client.list_tools()
            tools = _mcp_tools_to_openai(mcp_tools.tools)

            messages: list[dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_query},
            ]

            for _ in range(max_iterations):
                run.iterations += 1
                response = client.chat.completions.create(
                    model=DEEPSEEK_MODEL,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    reasoning_effort="none",
                    temperature=0.0,
                )
                if response.usage:
                    run.tokens_total += response.usage.total_tokens

                msg = response.choices[0].message
                assistant_entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content or "",
                }

                if msg.tool_calls:
                    assistant_entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                    messages.append(assistant_entry)

                    for tc in msg.tool_calls:
                        raw = tc.function.arguments or "{}"
                        try:
                            parsed = json.loads(raw)
                        except json.JSONDecodeError as e:
                            result = {"error": f"invalid_json_arguments: {e.msg}"}
                        else:
                            try:
                                res = await mcp_client.call_tool(tc.function.name, parsed)
                                text = ""
                                for block in res.content:
                                    if hasattr(block, "text"):
                                        text += block.text
                                try:
                                    result = json.loads(text) if text else {"raw": ""}
                                except json.JSONDecodeError:
                                    result = {"raw": text}
                            except Exception as e:
                                result = {"error": f"{type(e).__name__}: {str(e)[:200]}"}

                        if "error" in result:
                            run.errors.append(f"{tc.function.name}: {result['error']}")

                        run.tool_calls.append(
                            ToolCall(name=tc.function.name, arguments=raw, result=result)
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
    finally:
        errlog.close()
