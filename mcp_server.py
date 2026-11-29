"""MCP-сервер: публикует три инструмента через stdio."""
import json

from mcp.server import MCPServer

from src.tools.review_tools import (
    AspectStatsArgs, get_aspect_stats,
    SearchReviewsArgs, search_reviews,
    CreateTicketArgs, create_support_ticket,
)

mcp = MCPServer("review-tools")


@mcp.tool()
def tool_get_aspect_stats(aspect: str, days: int = 30) -> dict:
    """Статистика по аспекту (доставка, качество, цена, поддержка, упаковка, батарея) за N дней: число упоминаний, распределение тональности, средняя уверенность."""
    args = AspectStatsArgs(aspect=aspect, days=days)
    return get_aspect_stats(args)


@mcp.tool()
def tool_search_reviews(query: str, tone: str | None = None, limit: int = 5) -> dict:
    """Поиск отзывов по подстроке в тексте. tone: positive | negative | neutral. limit: 1..20."""
    args = SearchReviewsArgs(query=query, tone=tone, limit=limit)
    return search_reviews(args)


@mcp.tool()
def tool_create_support_ticket(review_text: str, priority: str = "medium", reason: str = "auto") -> dict:
    """Создаёт тикет в поддержку. priority: low | medium | high."""
    args = CreateTicketArgs(review_text=review_text, priority=priority, reason=reason)
    return create_support_ticket(args)


if __name__ == "__main__":
    mcp.run(transport="stdio")
